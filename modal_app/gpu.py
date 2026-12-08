"""Maru's GPU jobs on Modal: vLLM 0.32 rollout servers and Halo's trainer in one container, running this checkout.

    modal run modal_app/gpu.py::prefetch                                  # model into the HF cache, CPU only
    modal run modal_app/gpu.py::serve_smoke --gpu B200                    # vLLM up, tool calls, plain answers
    modal run modal_app/gpu.py::train --gpu B200:2 --run-name smoke-b200 --config configs/maru/smoke-gptoss-stock.yaml
    modal run --detach modal_app/gpu.py::train --gpu B200:2 --run-name arm-v-1 --module maru.train \
        --config configs/maru/gptoss20b-arm-v.yaml --pre "python -m maru.data.to_halo --splits train --variants B \
        --out data/maru" --timeout-min 600
    MARU_GPU_ARCH=hopper modal run modal_app/gpu.py::train --gpu H100:4 --run-name smoke-h100 \
        --config configs/maru/smoke-gptoss-stock.yaml --overrides "--attn_implementation=eager ..."
    modal run modal_app/gpu.py::app.eval --model /runs/arm-w-2/checkpoint-50 --name arm-w-2-s0 --limit 20
    modal run modal_app/gpu.py::general --model /runs/arm-w-2/checkpoint-50 --name arm-w-2-general

The image is Halo's trainer image with the Python environment of Halo's vLLM image under /opt/vllm-env (its patches,
NCCL shim and gpt-oss parser plugins included), run through /usr/local/bin/vllm and vllm-serve; this checkout is
mounted at /workspace, so the checkout's Halo is the one that runs. MARU_GPU_ARCH (blackwell for B200/B300, hopper for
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

RUNS = "/runs"  # container paths stay strings: a pathlib path renders with backslashes on Windows
# Local disk: Ray keeps its sockets under TMPDIR, and the compile caches are small and latency-bound, so neither
# belongs on the network volume.
TMP = "/tmp/maru"
DEFAULT_MODEL = "unsloth/gpt-oss-20b-BF16"
DEFAULT_SCRIPT = "scripts/training/grpo/environmental.py"
FIRST_PORT = 8000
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
R3_SERVER_FLAG = "--enable-return-routed-experts"  # what routing_replay: rollout reads off every server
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
    .add_local_file(CHECKOUT / "modal_app" / "vllm", "/usr/local/bin/vllm", copy=True)
    .run_commands(
        "sed -i 's/\\r$//' /usr/local/bin/vllm && chmod +x /usr/local/bin/vllm",
        "printf '#!/bin/bash\\nexec vllm serve \"$@\"\\n' > /usr/local/bin/vllm-serve",
        "chmod +x /usr/local/bin/vllm-serve",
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
GPU_FUNCTION = {"volumes": {RUNS: runs_volume}, "cpu": 8.0, "memory": 32768, "timeout": 24 * 3600}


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


def _url(index: int) -> str:
    return f"http://localhost:{FIRST_PORT + index}"


def _http(path: str, body: dict | None = None, timeout: float = 600) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(_url(0) + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _wait_healthy(server: subprocess.Popen, url: str, deadline: float) -> float:
    """Seconds until the server answers /health; raises once it exits or the deadline passes."""
    start = time.monotonic()
    while True:
        with contextlib.suppress(OSError), urllib.request.urlopen(f"{url}/health", timeout=5) as response:
            if response.status == 200:
                return round(time.monotonic() - start, 1)
        if server.poll() is not None:
            raise RuntimeError(f"vLLM at {url} exited with code {server.returncode} before it was ready")
        if time.monotonic() > deadline:
            raise TimeoutError(f"vLLM at {url} was not ready before its start deadline")
        time.sleep(POLL_S)


def _cpu_ticks() -> tuple[int, int]:
    """(busy, total) jiffies of all CPUs the container sees, from /proc/stat."""
    with open("/proc/stat", encoding="ascii") as stat:
        fields = [int(value) for value in stat.readline().split()[1:]]
    idle = sum(fields[3:5])  # idle + iowait
    return sum(fields) - idle, sum(fields)


class HostMonitor(threading.Thread):
    """Samples the GPUs (nvidia-smi) and the CPUs (/proc/stat, /proc/loadavg) every few seconds into CSVs, keeping
    each GPU's peak used memory (MiB) and the CPUs' busy share."""

    def __init__(self, log_dir: Path):
        super().__init__(daemon=True)
        self.log_dir = log_dir
        self.peaks: dict[int, int] = {}
        self.cpu_busy: list[float] = []
        self._halt = threading.Event()

    def run(self) -> None:
        query = ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]
        gpu_path, cpu_path = self.log_dir / "gpu_mem.csv", self.log_dir / "cpu.csv"
        with gpu_path.open("a", encoding="utf-8", buffering=1) as gpu_csv, cpu_path.open("a", buffering=1) as cpu_csv:
            gpu_csv.write("time,gpu,mem_used_mib,util_pct\n")
            cpu_csv.write(f"time,busy_pct,load1,cpus={os.cpu_count()}\n")
            ticks = _cpu_ticks()
            while not self._halt.wait(POLL_S):
                done = subprocess.run(query, capture_output=True, text=True, check=False)
                for row in done.stdout.strip().splitlines():
                    gpu, used, util = (field.strip() for field in row.split(","))
                    if used.isdigit():
                        self.peaks[int(gpu)] = max(self.peaks.get(int(gpu), 0), int(used))
                    gpu_csv.write(f"{_now()},{gpu},{used},{util}\n")
                previous, ticks = ticks, _cpu_ticks()
                busy = 100.0 * (ticks[0] - previous[0]) / max(ticks[1] - previous[1], 1)
                self.cpu_busy.append(busy)
                cpu_csv.write(f"{_now()},{busy:.1f},{os.getloadavg()[0]:.2f}\n")

    def halt(self) -> dict:
        """Stops sampling; returns the peaks and the CPU busy share (mean and 95th percentile, percent)."""
        self._halt.set()
        self.join(timeout=2 * POLL_S)
        busy = sorted(self.cpu_busy) or [0.0]
        return {
            "gpu_peak_mib": self.peaks,
            "cpu_busy_pct_mean": round(sum(busy) / len(busy), 1),
            "cpu_busy_pct_p95": round(busy[int(0.95 * (len(busy) - 1))], 1),
        }


def _start_server(
    index: int, model: str, tp: int, gpu_memory_utilization: float, extra: list[str], log_dir: Path
) -> tuple[subprocess.Popen, threading.Thread]:
    """Server ``index`` on port 8000 + index and GPUs [index * tp, (index + 1) * tp), with the gpt-oss RL flags."""
    command = [
        "vllm-serve", model,
        "--port", str(FIRST_PORT + index),
        "--tensor-parallel-size", str(tp),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        *RL_SERVER_FLAGS,
        *GPTOSS_SERVER_FLAGS,
        *extra,
    ]  # fmt: skip
    gpus = range(index * tp, (index + 1) * tp)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)), "NCCL_P2P_LEVEL": "NVL"}
    name = "vllm" if index == 0 else f"vllm{index}"
    return _start(command, env, log_dir / f"{name}.log", f"[{name}] ")


def _tail(path: Path, lines: int = TAIL_LINES) -> str:
    if not path.exists():
        return ""
    with path.open(encoding="utf-8", errors="replace") as handle:
        return "".join(deque(handle, maxlen=lines))


def _config_value(config_text: str, overrides: list[str], key: str) -> str | None:
    """A top-level scalar of the run's config, a ``--key=value`` override winning over the YAML."""
    for override in overrides:
        if override.startswith(f"--{key}="):
            return override.split("=", 1)[1]
    match = re.search(rf"^{key}:\s*['\"]?([^'\"\s#]+)", config_text, re.MULTILINE)
    return match[1] if match else None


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
    log_dir = Path(RUNS, "serve-smoke", _now())
    log_dir.mkdir(parents=True)
    _log_host()
    monitor = HostMonitor(log_dir)
    monitor.start()
    report: dict = {"model": model, "gpu_arch": GPU_ARCH, "log_dir": str(log_dir)}
    server = None
    try:
        server, _ = _start_server(0, model, 1, 0.85, [], log_dir)
        report["vllm_ready_s"] = _wait_healthy(server, _url(0), min(deadline, time.monotonic() + SERVER_START_LIMIT_S))
        report.update(_probe_server(model))
        report["status"] = "ok"
    except Exception as e:
        report["status"] = f"failed: {type(e).__name__}: {e}"
        if isinstance(e, urllib.error.HTTPError):
            report["http_body"] = e.read().decode(errors="replace")[:2000]
        raise
    finally:
        _stop(server)
        report.update(monitor.halt())
        report["vllm_log_tail"] = _tail(log_dir / "vllm.log", 30)
        (log_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        _say(json.dumps(report, indent=2))
        runs_volume.commit()
    return report


def _run_pre(pre: str, log_dir: Path, deadline: float) -> float:
    """Runs the ``--pre`` shell command in /workspace while the servers load; raises when it fails or outlives the
    job's deadline."""
    start = time.monotonic()
    proc, pump = _start(["bash", "-lc", pre], dict(os.environ), log_dir / "pre.log", "[pre] ")
    try:
        code = proc.wait(timeout=max(deadline - start, 1))
    finally:
        _stop(proc)
        pump.join(timeout=10)
    if code:
        raise RuntimeError(f"--pre exited {code}; its log is {log_dir / 'pre.log'}")
    return round(time.monotonic() - start, 1)


def _supervise(trainer: subprocess.Popen, servers: list[subprocess.Popen], deadline: float) -> str:
    """Waits for the trainer; stops it when a server dies or the deadline passes. Returns how the run ended."""
    while True:
        code = trainer.poll()
        if code is not None:
            return f"trainer exited {code}"
        for index, server in enumerate(servers):
            if server.poll() is not None:
                return f"vLLM at {_url(index)} exited {server.returncode} during training"
        if time.monotonic() > deadline:
            return "timeout"
        time.sleep(POLL_S)


@app.function(**GPU_FUNCTION)
def train_job(
    gpu_count: int,
    entry: list[str],
    config: str,
    overrides: str,
    run_name: str,
    timeout_s: int,
    pre: str,
    servers: int,
    server_tp: int,
    server_extra: str,
    gpu_memory_utilization: float,
) -> dict:
    started = time.monotonic()
    deadline = started + timeout_s - STOP_MARGIN_S
    trainer_gpus = gpu_count - servers * server_tp
    if trainer_gpus < 1:
        raise ValueError(f"{gpu_count} GPUs leave no trainer GPU beside {servers} server(s) of TP {server_tp}")
    output_dir = Path(RUNS, run_name)
    log_dir = output_dir / "log"
    if output_dir.exists() and any(path != log_dir for path in output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} holds a run on the volume; pick a new --run-name")
    log_dir.mkdir(parents=True, exist_ok=True)
    extra = shlex.split(overrides)
    config_text = Path("/workspace", config).read_text(encoding="utf-8")
    model = _config_value(config_text, extra, "model_name_or_path")
    if model is None:
        raise ValueError(f"{config} sets no model_name_or_path; pass --model_name_or_path=... in --overrides")
    if servers > 1 and not re.search(r"^rollout_server_configs:", config_text, re.MULTILINE):
        # The launcher owns the server layout, so a one-server config gets the list of the servers it starts.
        config_text = f"{config_text.rstrip()}\n\nrollout_server_configs:\n"
        config_text += "".join(f'- url: "{_url(index)}"\n' for index in range(servers))
        config = str(log_dir / "config.yaml")
        Path(config).write_text(config_text, encoding="utf-8")
    missing = [_url(index) for index in range(servers) if _url(index) not in config_text]
    if servers > 1 and missing:
        raise ValueError(f"{config} lists no rollout_server_configs entry for {missing}: each server needs one")
    server_flags = shlex.split(server_extra)
    if _config_value(config_text, extra, "routing_replay") == "rollout" and R3_SERVER_FLAG not in server_flags:
        server_flags.append(R3_SERVER_FLAG)
    _log_host()
    monitor = HostMonitor(log_dir)
    monitor.start()
    summary: dict = {"run_name": run_name, "gpu_arch": GPU_ARCH, "gpus": gpu_count, "model": model}
    procs: list[subprocess.Popen] = []
    trainer = None
    pumps: list[threading.Thread] = []
    try:
        for index in range(servers):
            proc, pump = _start_server(index, model, server_tp, gpu_memory_utilization, server_flags, log_dir)
            procs.append(proc)
            pumps.append(pump)
        if pre:
            summary["pre_s"] = _run_pre(pre, log_dir, deadline)
        server_deadline = min(deadline, started + SERVER_START_LIMIT_S)
        summary["vllm_ready_s"] = [_wait_healthy(proc, _url(i), server_deadline) for i, proc in enumerate(procs)]
        trainer_env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(servers * server_tp, gpu_count))),
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        }
        command = [
            "torchrun", "--standalone", f"--nproc_per_node={trainer_gpus}", *entry, config,
            f"--output_dir={output_dir}", "--report_to=none", *extra,
        ]  # fmt: skip
        trainer_started = time.monotonic()
        trainer, pump = _start(command, trainer_env, log_dir / "console.log")
        pumps.append(pump)
        summary["end"] = _supervise(trainer, procs, deadline)
        summary["trainer_s"] = round(time.monotonic() - trainer_started, 1)
    except Exception as e:
        summary["end"] = f"failed: {type(e).__name__}: {e}"
        raise
    finally:
        _stop(trainer)
        for proc in procs:
            _stop(proc)
        for pump in pumps:
            pump.join(timeout=10)
        summary.update(monitor.halt())
        summary["elapsed_s"] = round(time.monotonic() - started, 1)
        (log_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _say(json.dumps(summary, indent=2))
        runs_volume.commit()
    summary["console_tail"] = _tail(log_dir / "console.log")
    return summary


def _scoring_run(
    script: str, kind: str, results: str, model: str, name: str, seed: int, settings: dict[str, str], timeout_s: int
) -> dict:
    """``bash <script> <model> /runs/<kind>/<name> <seed>`` with ``settings`` in the environment, its output in
    ``<kind>.log``; stopped before the deadline, the volume committed either way. Returns the run's summary and its
    ``results`` file, when written."""
    started = time.monotonic()
    out_dir = Path(RUNS, kind, name)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty on the volume; pick a new --name")
    out_dir.mkdir(parents=True, exist_ok=True)
    _log_host()
    monitor = HostMonitor(out_dir)
    monitor.start()
    summary: dict = {"name": name, "model": model, "seed": seed, "settings": settings}
    proc = pump = None
    try:
        command = ["bash", script, model, str(out_dir), str(seed)]
        proc, pump = _start(command, {**os.environ, **settings}, out_dir / f"{kind}.log")
        try:
            summary["end"] = f"{Path(script).name} exited {proc.wait(timeout=max(timeout_s - STOP_MARGIN_S, 60))}"
        except subprocess.TimeoutExpired:
            summary["end"] = "timeout"
    finally:
        _stop(proc)
        if pump is not None:
            pump.join(timeout=10)
        summary.update(monitor.halt())
        summary["elapsed_s"] = round(time.monotonic() - started, 1)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _say(json.dumps(summary, indent=2))
        runs_volume.commit()
    path = out_dir / results
    summary["results"] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    return summary


@app.function(**GPU_FUNCTION)
def eval_job(model: str, name: str, seed: int, settings: dict[str, str], timeout_s: int) -> dict:
    """``bash maru/eval.sh <model> /runs/eval/<name> <seed>`` with ``settings`` (its MARU_EVAL_* variables); the
    summary carries its results.json."""
    return _scoring_run("maru/eval.sh", "eval", "results.json", model, name, seed, settings, timeout_s)


@app.function(**GPU_FUNCTION)
def general_job(model: str, name: str, seed: int, settings: dict[str, str], timeout_s: int) -> dict:
    """``bash maru/general_check.sh <model> /runs/general/<name> <seed>`` with ``settings`` (its MARU_GENERAL_*
    variables); the summary carries its general.json."""
    return _scoring_run("maru/general_check.sh", "general", "general.json", model, name, seed, settings, timeout_s)


@app.function(volumes={RUNS: runs_volume}, cpu=4.0, memory=8192, timeout=3600)
def prefetch_job(model: str) -> str:
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - in the Halo image only

    path = snapshot_download(model)
    runs_volume.commit()
    return path


def _gpu_count(gpu: str) -> int:
    """The count of a Modal GPU spec; ``H100!`` pins H100, which Modal otherwise may serve as H200."""
    kind, _, count = gpu.partition(":")
    kind = kind.rstrip("!").upper()
    if kind not in ARCH_GPUS[GPU_ARCH]:
        other = next(arch for arch, kinds in ARCH_GPUS.items() if kind in kinds)
        raise SystemExit(f"{gpu} runs the {other} image: set MARU_GPU_ARCH={other}")
    return int(count or 1)


def _entry(script: str, module: str) -> list[str]:
    """torchrun's program: a script of the checkout, or ``-m <module>`` run from /workspace."""
    if script and module:
        raise SystemExit("pass --script or --module, not both")
    if module:
        path = CHECKOUT.joinpath(*module.split("."))
        if not (path.with_suffix(".py").is_file() or (path / "__main__.py").is_file()):
            raise SystemExit(f"{module} is not a module of this checkout")
        return ["-m", module]
    script = script or DEFAULT_SCRIPT
    if not (CHECKOUT / script).is_file():
        raise SystemExit(f"{script} is not a file of this checkout")
    return [script]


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
    script: str = "",
    module: str = "",
    overrides: str = "",
    pre: str = "",
    timeout_min: int = 45,
    servers: int = 1,
    server_tp: int = 1,
    server_extra: str = "",
    gpu_memory_utilization: float = 0.85,
    cpu: float = 8.0,
    spawn: bool = False,
):
    """``--servers N`` starts N vLLM servers on ports 8000..; a config without rollout_server_configs runs as a copy
    that lists them (``<run>/log/config.yaml``), one that has the list must name each server.
    ``--server-extra`` appends flags to every server, which gets --enable-return-routed-experts on its own when the
    config sets routing_replay: rollout. ``--pre`` runs in /workspace while the servers load, before torchrun.
    ``--cpu`` is the container's CPU request: the environment's tool runs and Ray's actors share it.
    ``--spawn`` (with ``modal run --detach``) starts the job and returns at once: a ``.remote()`` call is
    cancelled a few minutes after its client goes away, a spawned call runs to its end. Follow it with
    ``modal app logs <app id>``; its summary lands in ``/runs/<run>/log``."""
    entry = _entry(script, module)
    if not (CHECKOUT / config).is_file():
        raise SystemExit(f"{config} is not a file of this checkout")
    timeout_s = timeout_min * 60
    job = train_job.with_options(gpu=gpu, timeout=timeout_s, cpu=cpu)
    kwargs = {
        "entry": entry,
        "config": config,
        "overrides": overrides,
        "run_name": run_name,
        "timeout_s": timeout_s,
        "pre": pre,
        "servers": servers,
        "server_tp": server_tp,
        "server_extra": server_extra,
        "gpu_memory_utilization": gpu_memory_utilization,
    }
    if spawn:
        call = job.spawn(gpu_count=_gpu_count(gpu), **kwargs)
        _say(f"spawned {run_name}: function call {call.object_id}")
        return
    summary = job.remote(gpu_count=_gpu_count(gpu), **kwargs)
    _say(summary.pop("console_tail"))
    _say(json.dumps(summary, indent=2))
    if summary["end"] != "trainer exited 0":
        raise SystemExit(1)


def _eval_settings(splits: str, variants: str, limit: int, workers: int) -> dict[str, str]:
    """maru/eval.sh's MARU_EVAL_* variables; an empty ``splits`` or ``variants`` keeps eval.sh's own default."""
    settings = {"MARU_EVAL_LIMIT": str(limit), "MARU_EVAL_WORKERS": str(workers)}
    if splits:
        settings["MARU_EVAL_SPLITS"] = splits
    if variants:
        settings["MARU_EVAL_VARIANTS"] = variants
    return settings


@app.local_entrypoint(name="eval")
def eval_model(
    model: str,
    name: str,
    seed: int = 0,
    splits: str = "",
    variants: str = "",
    limit: int = 0,
    workers: int = 64,
    gpu: str = "B200",
    cpu: float = 16.0,
    timeout_min: int = 120,
):
    """``maru/eval.sh`` on one GPU, written to ``/runs/eval/<name>``, with this client attached throughout; a long eval
    goes through ``modal_app/launch.py eval`` on the deployed app instead. ``--model`` is a Hub id or a merged
    checkpoint on the volume (``/runs/<run>/checkpoint-<step>``). ``--splits`` and ``--variants`` (space-separated)
    narrow the sets, ``--limit`` the rows per set."""
    _gpu_count(gpu)
    timeout_s = timeout_min * 60
    job = eval_job.with_options(gpu=gpu, timeout=timeout_s, cpu=cpu)
    summary = job.remote(model, name, seed, _eval_settings(splits, variants, limit, workers), timeout_s)
    _say(json.dumps(summary, indent=2))
    if summary["end"] != "eval.sh exited 0":
        raise SystemExit(1)


def _general_settings(limit: int, workers: int) -> dict[str, str]:
    """maru/general_check.sh's MARU_GENERAL_* variables."""
    return {"MARU_GENERAL_LIMIT": str(limit), "MARU_GENERAL_WORKERS": str(workers)}


@app.local_entrypoint()
def general(
    model: str,
    name: str,
    seed: int = 0,
    limit: int = 0,
    workers: int = 128,
    gpu: str = "B200",
    cpu: float = 8.0,
    timeout_min: int = 45,
):
    """``maru/general_check.sh`` (GSM8K, MMLU, IFEval, BFCL simple) on one GPU, written to ``/runs/general/<name>``,
    with this client attached throughout; ``modal_app/launch.py general`` runs it on the deployed app instead.
    ``--model`` is a Hub id or a merged checkpoint on the volume, ``--limit`` keeps each set's first items."""
    _gpu_count(gpu)
    timeout_s = timeout_min * 60
    job = general_job.with_options(gpu=gpu, timeout=timeout_s, cpu=cpu)
    summary = job.remote(model, name, seed, _general_settings(limit, workers), timeout_s)
    _say(json.dumps(summary, indent=2))
    if summary["end"] != "general_check.sh exited 0":
        raise SystemExit(1)
