"""Maru's GPU jobs on Modal: a vLLM 0.32 rollout server and Halo's trainer in one container, running this checkout.

    modal run modal_app/gpu.py::prefetch                                  # model into the HF cache, CPU only
    modal run modal_app/gpu.py::serve_smoke --gpu B200                    # vLLM up, one tool call, one plain answer
    modal run modal_app/gpu.py::train --gpu B200:2 --run-name smoke-b200 --config configs/maru/smoke-gptoss-stock.yaml
    MARU_GPU_ARCH=hopper modal run modal_app/gpu.py::train --gpu H100:4 --run-name smoke-h100 \
        --config configs/maru/smoke-gptoss-stock.yaml --overrides "--attn_implementation=eager ..."

The image is Halo's trainer image with the Python environment of Halo's vLLM image under /opt/vllm-env (its patches,
NCCL shim and gpt-oss parser plugins included), started through /usr/local/bin/vllm-serve; this checkout is mounted
at /workspace, so the checkout's Halo is the one that runs. MARU_GPU_ARCH (blackwell for B200/B300, hopper for
H100/H200) picks the trainer image when the app is built, so a run builds one image. Every GPU job has a hard timeout,
stops its processes before it and commits the maru-runs volume on its way out, failure included.
"""

import contextlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

import modal

CHECKOUT = Path(__file__).resolve().parent.parent
HALO_VERSION = "1.3.0"
GPU_ARCH = os.environ.get("MARU_GPU_ARCH", "blackwell")
ARCH_GPUS = {"blackwell": ("B200", "B300"), "hopper": ("H100", "H200")}
VLLM_IMAGE = f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_VERSION}"
VLLM_SITE = "/opt/vllm-env/lib/python3.12/site-packages"
IGNORED = [
    ".git",
    ".venv",
    ".env",
    ".claude",
    ".agents",
    "wandb",
    "checkpoints",
    "data",
    "**/__pycache__",
    "**/.pytest_cache",
    "**/.ruff_cache",
    "**/*.safetensors",
    "**/*.bin",
    "**/*.pt",
    "**/*.gguf",
    "**/*.parquet",
    "**/*.tar",
    "**/*.zip",
    "**/*.log",
]

RUNS = Path("/runs")
# Local disk: Ray keeps its sockets under TMPDIR, and the compile caches are small and latency-bound, so neither
# belongs on the network volume.
TMP = "/tmp/maru"
DEFAULT_MODEL = "unsloth/gpt-oss-20b-BF16"
VLLM_URL = "http://localhost:8000"
GPTOSS_SERVER_FLAGS = [
    "--chat-template", "/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
    "--enable-auto-tool-choice",
    "--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py",
    "--tool-call-parser", "gpt_oss_text",
    "--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py",
    "--reasoning-parser", "openai_gptoss",
]  # fmt: skip
RL_SERVER_FLAGS = [
    "--weight-transfer-config", '{"backend": "nccl"}',
    "--moe-backend", "triton",
    "--logprobs-mode", "processed_logprobs",
    "--return-tokens-as-token-ids",
    "--enable-prefix-caching",
]  # fmt: skip
CALL_TOKEN_ID = 200012  # gpt-oss <|call|>, the stop the trainer sends with every rollout turn
SERVER_START_LIMIT_S = 20 * 60
# Time left before Modal's hard timeout to stop the processes and commit the volume.
STOP_MARGIN_S = 150
POLL_S = 5
TAIL_LINES = 80

image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{GPU_ARCH}-{HALO_VERSION}")
    .entrypoint([])
    .run_commands("python3 -m venv --without-pip /opt/vllm-env")
    .dockerfile_commands(
        f"COPY --from={VLLM_IMAGE} /usr/local/lib/python3.12/dist-packages {VLLM_SITE}",
        f"COPY --from={VLLM_IMAGE} /opt/vllm_patches /opt/vllm_patches",
        f"COPY --from={VLLM_IMAGE} /opt/nccl_compat /opt/nccl_compat",
        f"COPY --from={VLLM_IMAGE} /opt/gpt_oss_text_tool_parser.py /opt/gpt_oss_reasoning_parser.py /opt/",
    )
    .add_local_file(CHECKOUT / "modal_app" / "vllm-serve", "/usr/local/bin/vllm-serve", copy=True)
    .run_commands(
        "sed -i 's/\\r$//' /usr/local/bin/vllm-serve && chmod +x /usr/local/bin/vllm-serve",
        f"mkdir -p -m 1777 {TMP}",
        "env -u PYTHONPATH /opt/vllm-env/bin/python -c 'import vllm; print(\"vllm\", vllm.__version__)'",
    )
    .env(
        {
            "MARU_GPU_ARCH": GPU_ARCH,
            "PYTHONPATH": "/workspace",
            "PYTHONUNBUFFERED": "1",
            "HF_HOME": f"{RUNS}/hf",
            "HF_DATASETS_CACHE": f"{RUNS}/hf/datasets",
            "TMPDIR": TMP,
            "HALO_DATA_ROOT": f"{TMP}/halo",
            "MARU_ALLOW_LOCAL_RUN": "1",
            "MARU_RUN_AS": "nobody",
            "DIST_NCCL_TIMEOUT_MINUTES": "60",
            # The no-fabric NCCL recipe of Halo's compose files: the sync group rides NVLink inside the container.
            "NCCL_IB_DISABLE": "1",
            "NCCL_NET": "Socket",
        }
    )
    .add_local_dir(CHECKOUT, "/workspace", ignore=IGNORED)
)
runs_volume = modal.Volume.from_name("maru-runs", create_if_missing=True, version=2)
app = modal.App("maru-gpu", image=image, secrets=[modal.Secret.from_name("maru-secrets")])
# The GPU type and the job's timeout are set per call (with_options); cpu and memory are requests, not limits.
GPU_FUNCTION = {"volumes": {str(RUNS): runs_volume}, "cpu": 8.0, "memory": 32768, "timeout": 6 * 3600}


def _say(text: str) -> None:
    sys.stdout.write(f"{text}\n")
    sys.stdout.flush()


def _now() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _log_host() -> None:
    os.makedirs(TMP, mode=0o1777, exist_ok=True)
    for cmd in ("nvidia-smi -L", f"df -h /dev/shm {TMP} {RUNS}", "nproc", "free -g"):
        subprocess.run(cmd, shell=True, check=False)


def _pump(stream, log_path: Path, prefix: str) -> None:
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        for line in stream:
            log.write(line)
            sys.stdout.write(prefix + line)


def _start(
    cmd: list[str], env: dict[str, str], log_path: Path, prefix: str = ""
) -> tuple[subprocess.Popen, threading.Thread]:
    """Starts ``cmd`` in its own session, its output appended to ``log_path`` and echoed with ``prefix``."""
    _say(f"$ {shlex.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        env=env,
        cwd="/workspace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    pump = threading.Thread(target=_pump, args=(proc.stdout, log_path, prefix), daemon=True)
    pump.start()
    return proc, pump


def _stop(proc: subprocess.Popen | None, grace_s: float = 30) -> None:
    """SIGTERM to the process's whole group, SIGKILL after ``grace_s``."""
    if proc is None or proc.poll() is not None:
        return
    for sig, wait_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 10)):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, sig)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=wait_s)
            return


def _http(path: str, body: dict | None = None, timeout: float = 600) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(VLLM_URL + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _wait_healthy(server: subprocess.Popen, deadline: float) -> float:
    """Seconds until vLLM answers /health; raises once it exits or the deadline passes."""
    start = time.monotonic()
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {server.returncode} before it was ready")
        if time.monotonic() > deadline:
            raise TimeoutError("vLLM was not ready before its start deadline")
        with contextlib.suppress(OSError), urllib.request.urlopen(f"{VLLM_URL}/health", timeout=5) as response:
            if response.status == 200:
                return round(time.monotonic() - start, 1)
        time.sleep(POLL_S)


class GpuMemory(threading.Thread):
    """Samples nvidia-smi every few seconds into a CSV and keeps each GPU's peak used memory (MiB)."""

    def __init__(self, csv_path: Path):
        super().__init__(daemon=True)
        self.csv_path = csv_path
        self.peaks: dict[int, int] = {}
        self._halt = threading.Event()

    def run(self) -> None:
        query = ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
        with self.csv_path.open("a", encoding="utf-8", buffering=1) as csv:
            csv.write("time,gpu,mem_used_mib,util_pct\n")
            while not self._halt.wait(POLL_S):
                done = subprocess.run(query, capture_output=True, text=True, check=False)
                for row in done.stdout.strip().splitlines():
                    gpu, used, util = (field.strip() for field in row.split(","))
                    if used.isdigit():
                        self.peaks[int(gpu)] = max(self.peaks.get(int(gpu), 0), int(used))
                    csv.write(f"{_now()},{gpu},{used},{util}\n")

    def halt(self) -> None:
        self._halt.set()
        self.join(timeout=2 * POLL_S)


def _server_command(model: str, gpus: int, gpu_memory_utilization: float, extra: str) -> list[str]:
    return [
        "vllm-serve", model,
        "--port", "8000",
        "--tensor-parallel-size", str(gpus),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        *RL_SERVER_FLAGS,
        *GPTOSS_SERVER_FLAGS,
        *shlex.split(extra),
    ]  # fmt: skip


def _server_env(gpus: int) -> dict[str, str]:
    return {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(gpus))), "NCCL_P2P_LEVEL": "NVL"}


def _tail(path: Path, lines: int = TAIL_LINES) -> str:
    if not path.exists():
        return ""
    with path.open(encoding="utf-8", errors="replace") as handle:
        return "".join(deque(handle, maxlen=lines))


def _served_model(config: str, overrides: list[str]) -> str:
    """The trainer's ``model_name_or_path``: the server must serve that name, the one every rollout request sends."""
    for override in overrides:
        if override.startswith("--model_name_or_path="):
            return override.split("=", 1)[1]
    text = Path("/workspace", config).read_text(encoding="utf-8")
    match = re.search(r"^model_name_or_path:\s*['\"]?([^'\"\s#]+)", text, re.MULTILINE)
    if match is None:
        raise ValueError(f"{config} sets no model_name_or_path; pass --model_name_or_path=... in --overrides")
    return match[1]


def _find_key(tree, key: str):
    """The first value stored under ``key`` anywhere in a JSON tree, or ``None``."""
    if isinstance(tree, dict):
        if key in tree:
            return tree[key]
        tree = list(tree.values())
    if isinstance(tree, list):
        for item in tree:
            if (found := _find_key(item, key)) is not None:
                return found
    return None


def _chat(model: str, messages: list[dict], **fields) -> tuple[dict, float]:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": 2048,
        "temperature": 1.0,
        "stop_token_ids": [CALL_TOKEN_ID],
        "logprobs": True,
        "chat_template_kwargs": {"reasoning_effort": "low"},
        **fields,
    }
    start = time.monotonic()
    reply = _http("/v1/chat/completions", body)
    return reply, round(time.monotonic() - start, 2)


def _describe(reply: dict, latency_s: float) -> dict:
    choice = reply["choices"][0]
    message = choice["message"]
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    logprobs = (choice.get("logprobs") or {}).get("content") or []
    return {
        "latency_s": latency_s,
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": reply.get("usage", {}).get("completion_tokens"),
        "tool_calls": [
            {"name": call["function"]["name"], "arguments": call["function"]["arguments"]}
            for call in message.get("tool_calls") or []
        ],
        "reasoning_chars": len(reasoning),
        "reasoning_head": reasoning[:160],
        "content": (message.get("content") or "")[:400],
        "token_ids_in_logprobs": bool(logprobs) and all(entry["token"].startswith("token_id:") for entry in logprobs),
    }


def _probe_server(model: str) -> dict:
    """One tool call and its follow-up turn, one plain answer and one budget-cut answer against the live server."""
    report: dict = {}
    report["halo_patches"] = _find_key(_http("/server_info"), "VLLM_HALO_PATCHES") or "missing"
    served = _http("/v1/models")["data"][0]
    report["served_model"] = {"id": served["id"], "max_model_len": served.get("max_model_len")}

    weather_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"],
            },
        },
    }
    ask = [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}]
    reply, latency = _chat(model, ask, tools=[weather_tool], tool_choice="auto")
    report["tool_turn"] = _describe(reply, latency)
    calls = reply["choices"][0]["message"].get("tool_calls") or []
    if calls:
        follow_up = [
            *ask,
            {"role": "assistant", "content": None, "tool_calls": calls[:1]},
            {"role": "tool", "tool_call_id": calls[0]["id"], "content": '{"temp_c": 18, "sky": "cloudy"}'},
        ]
        reply, latency = _chat(model, follow_up, tools=[weather_tool], tool_choice="auto")
        report["tool_result_turn"] = _describe(reply, latency)

    plain = [{"role": "user", "content": "What is 17 * 23? Answer with the number."}]
    reply, latency = _chat(model, plain)
    report["plain_turn"] = _describe(reply, latency)
    reply, latency = _chat(model, plain, thinking_token_budget=32, chat_template_kwargs={"reasoning_effort": "high"})
    report["budget_32_turn"] = _describe(reply, latency)
    return report


@app.function(**GPU_FUNCTION)
def serve_job(model: str, timeout_s: int) -> dict:
    deadline = time.monotonic() + timeout_s - STOP_MARGIN_S
    log_dir = RUNS / "serve-smoke" / _now()
    log_dir.mkdir(parents=True)
    _log_host()
    memory = GpuMemory(log_dir / "gpu_mem.csv")
    memory.start()
    report: dict = {"model": model, "gpu_arch": GPU_ARCH, "log_dir": str(log_dir)}
    server = None
    try:
        server, _ = _start(_server_command(model, 1, 0.85, ""), _server_env(1), log_dir / "vllm.log", "[vllm] ")
        report["vllm_ready_s"] = _wait_healthy(server, min(deadline, time.monotonic() + SERVER_START_LIMIT_S))
        report.update(_probe_server(model))
        report["status"] = "ok"
    except Exception as e:
        report["status"] = f"failed: {type(e).__name__}: {e}"
        if isinstance(e, urllib.error.HTTPError):
            report["http_body"] = e.read().decode(errors="replace")[:2000]
        raise
    finally:
        _stop(server)
        memory.halt()
        report["gpu_peak_mib"] = memory.peaks
        report["vllm_log_tail"] = _tail(log_dir / "vllm.log", 30)
        (log_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        _say(json.dumps(report, indent=2))
        runs_volume.commit()
    return report


def _supervise(trainer: subprocess.Popen, server: subprocess.Popen, deadline: float) -> str:
    """Waits for the trainer; stops it when the server dies or the deadline passes. Returns how the run ended."""
    while True:
        code = trainer.poll()
        if code is not None:
            return f"trainer exited {code}"
        if server.poll() is not None:
            return f"vLLM exited {server.returncode} during training"
        if time.monotonic() > deadline:
            return "timeout"
        time.sleep(POLL_S)


@app.function(**GPU_FUNCTION)
def train_job(
    gpu_count: int,
    script: str,
    config: str,
    overrides: str,
    run_name: str,
    timeout_s: int,
    vllm_gpus: int,
    vllm_args: str,
    gpu_memory_utilization: float,
) -> dict:
    started = time.monotonic()
    deadline = started + timeout_s - STOP_MARGIN_S
    trainer_gpus = gpu_count - vllm_gpus
    if trainer_gpus < 1:
        raise ValueError(f"{gpu_count} GPUs leave no trainer GPU beside {vllm_gpus} for vLLM")
    output_dir = RUNS / run_name
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} is not empty on the volume; pick a new --run-name")
    log_dir = output_dir / "log"
    log_dir.mkdir(parents=True)
    _log_host()
    extra = shlex.split(overrides)
    model = _served_model(config, extra)
    memory = GpuMemory(log_dir / "gpu_mem.csv")
    memory.start()
    summary: dict = {"run_name": run_name, "gpu_arch": GPU_ARCH, "gpus": gpu_count, "model": model}
    server = trainer = None
    pumps: list[threading.Thread] = []
    try:
        server, pump = _start(
            _server_command(model, vllm_gpus, gpu_memory_utilization, vllm_args),
            _server_env(vllm_gpus),
            log_dir / "vllm.log",
            "[vllm] ",
        )
        pumps.append(pump)
        summary["vllm_ready_s"] = _wait_healthy(server, min(deadline, time.monotonic() + SERVER_START_LIMIT_S))
        trainer_env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(vllm_gpus, gpu_count))),
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        }
        command = [
            "torchrun", "--standalone", f"--nproc_per_node={trainer_gpus}", script, config,
            f"--output_dir={output_dir}", "--report_to=none", *extra,
        ]  # fmt: skip
        trainer_started = time.monotonic()
        trainer, pump = _start(command, trainer_env, log_dir / "console.log")
        pumps.append(pump)
        summary["end"] = _supervise(trainer, server, deadline)
        summary["trainer_s"] = round(time.monotonic() - trainer_started, 1)
    except Exception as e:
        summary["end"] = f"failed: {type(e).__name__}: {e}"
        raise
    finally:
        _stop(trainer)
        _stop(server)
        for pump in pumps:
            pump.join(timeout=10)
        memory.halt()
        summary["gpu_peak_mib"] = memory.peaks
        summary["elapsed_s"] = round(time.monotonic() - started, 1)
        (log_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _say(json.dumps(summary, indent=2))
        runs_volume.commit()
    summary["console_tail"] = _tail(log_dir / "console.log")
    return summary


@app.function(volumes={str(RUNS): runs_volume}, cpu=4.0, memory=8192, timeout=3600)
def prefetch_job(model: str) -> str:
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - in the Halo image only

    path = snapshot_download(model)
    runs_volume.commit()
    return path


def _gpu_count(gpu: str) -> int:
    kind, _, count = gpu.partition(":")
    if kind.upper() not in ARCH_GPUS[GPU_ARCH]:
        other = next(arch for arch, kinds in ARCH_GPUS.items() if kind.upper() in kinds)
        raise SystemExit(f"{gpu} runs the {other} image: set MARU_GPU_ARCH={other}")
    return int(count or 1)


@app.local_entrypoint()
def prefetch(model: str = DEFAULT_MODEL):
    _say(prefetch_job.remote(model))


@app.local_entrypoint()
def serve_smoke(gpu: str = "B200", model: str = DEFAULT_MODEL, timeout_min: int = 20):
    _gpu_count(gpu)
    timeout_s = timeout_min * 60
    report = serve_job.with_options(gpu=gpu, timeout=timeout_s).remote(model, timeout_s)
    _say(json.dumps({key: value for key, value in report.items() if key != "vllm_log_tail"}, indent=2))


@app.local_entrypoint()
def train(
    config: str,
    run_name: str,
    gpu: str = "B200:2",
    script: str = "scripts/training/grpo/environmental.py",
    overrides: str = "",
    timeout_min: int = 45,
    vllm_gpus: int = 1,
    vllm_args: str = "",
    gpu_memory_utilization: float = 0.85,
):
    for path in (script, config):
        if not (CHECKOUT / path).is_file():
            raise SystemExit(f"{path} is not a file of this checkout")
    timeout_s = timeout_min * 60
    summary = train_job.with_options(gpu=gpu, timeout=timeout_s).remote(
        gpu_count=_gpu_count(gpu),
        script=script,
        config=config,
        overrides=overrides,
        run_name=run_name,
        timeout_s=timeout_s,
        vllm_gpus=vllm_gpus,
        vllm_args=vllm_args,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    _say(summary.pop("console_tail"))
    _say(json.dumps(summary, indent=2))
    if summary["end"] != "trainer exited 0":
        raise SystemExit(1)
