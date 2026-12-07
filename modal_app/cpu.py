"""Maru's CPU jobs on Modal: one shell command in a container holding the local ``maru`` package.

    modal run modal_app/cpu.py --cmd "python -m maru.data.build --seed 0 --out /data/v1"
    modal volume get maru-data v1/build_stats.json ./build_stats.json

Dataset and model-written code runs only here (or in a Halo sandbox), never on a workstation: the image sets
MARU_ALLOW_LOCAL_RUN=1, which LocalRunner requires, and MARU_RUN_AS=nobody, so that code runs without access to the
container's secrets.
"""

import subprocess
import sys
from collections import deque
from pathlib import Path

import modal

PACKAGE_DIR = "/pkg"
DATA_DIR = "/data"
# How much of a command's output comes back to the local entrypoint (the whole of it streams in the run's log).
OUTPUT_TAIL_LINES = 40

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("datasets", "pyarrow", "pandas", "openai", "whitecircle==0.2.*", "pytest")
    .env({"MARU_ALLOW_LOCAL_RUN": "1", "MARU_RUN_AS": "nobody", "PYTHONUNBUFFERED": "1"})
    .workdir(PACKAGE_DIR)
    .add_local_dir(Path(__file__).resolve().parent.parent / "maru", f"{PACKAGE_DIR}/maru", ignore=["**/__pycache__"])
)
data_volume = modal.Volume.from_name("maru-data", create_if_missing=True)
app = modal.App("maru-cpu")


@app.function(
    image=cpu_image,
    cpu=8,
    memory=16384,
    timeout=2 * 60 * 60,
    volumes={DATA_DIR: data_volume},
    secrets=[modal.Secret.from_name("maru-secrets")],
)
def run(cmd: str) -> str:
    """Runs ``cmd`` in the package directory, streaming its output, and commits the data volume even when it fails.
    Returns the exit code line and the output's last lines."""
    tail: deque[str] = deque(maxlen=OUTPUT_TAIL_LINES)
    try:
        with subprocess.Popen(
            cmd, shell=True, cwd=PACKAGE_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as proc:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                tail.append(line)
        code = proc.returncode
    finally:
        data_volume.commit()
    return f"exit code {code}\n" + "".join(tail)


@app.local_entrypoint()
def main(cmd: str):
    output = run.remote(cmd)
    sys.stdout.write(f"{output}\n")
    if not output.startswith("exit code 0\n"):
        raise SystemExit(1)
