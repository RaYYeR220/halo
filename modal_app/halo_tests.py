"""Runs a shell command in Halo's CPU-only test setting on Modal: the hopper image with this checkout at
``/workspace``, where the image's editable install imports it from.

    modal run modal_app/halo_tests.py --cmd "pytest -m cpu tests/cpu/rewards -q"
"""

import subprocess
import sys
from pathlib import Path

import modal

CHECKOUT = Path(__file__).resolve().parent.parent
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
IGNORED = [
    ".git",
    ".venv",
    ".env",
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
]

image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "PYTHONDONTWRITEBYTECODE": "1"})
    .add_local_dir(CHECKOUT, remote_path="/workspace", ignore=IGNORED)
)

app = modal.App("halo-cpu-tests", image=image)


@app.function(cpu=4, memory=16384, timeout=3600)
def run(cmd: str) -> tuple[int, str]:
    """The command's exit code and its interleaved stdout and stderr."""
    done = subprocess.run(
        ["bash", "-lc", cmd], cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    return done.returncode, done.stdout


@app.local_entrypoint()
def main(cmd: str) -> None:
    code, output = run.remote(cmd)
    sys.stdout.write(output)
    if code:
        raise SystemExit(code)
