"""maru/general_check.sh serves the model under the eval's served name with the gpt-oss flags, then hands that server
and its settings to maru.general_check. Fake ``vllm`` and ``python`` executables record their arguments; the fake
python answers the health check at once."""

import os
import subprocess
from pathlib import Path

import pytest

GENERAL_CHECK_SH = Path(__file__).resolve().parents[1] / "general_check.sh"

pytestmark = pytest.mark.skipif(os.name != "posix", reason="runs bash scripts")

FAKE_PYTHON = """#!/bin/sh
if [ "$1" = "-c" ]; then exit 0; fi
echo "$@" > "$MARKER.python"
"""
FAKE_VLLM = """#!/bin/sh
echo "$@" > "$MARKER.vllm"
exec sleep 30
"""


def test_the_served_model_is_checked(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, text in (("python", FAKE_PYTHON), ("vllm", FAKE_VLLM)):
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    model = tmp_path / "checkpoint-40"
    model.mkdir()
    marker = tmp_path / "args"
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "MARKER": str(marker),
        "MARU_VLLM": str(bin_dir / "vllm"),
        "MARU_GENERAL_LIMIT": "5",
    }
    done = subprocess.run(
        ["bash", str(GENERAL_CHECK_SH), str(model), str(tmp_path / "out"), "3"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    vllm = Path(f"{marker}.vllm").read_text().split()
    assert vllm[:2] == ["serve", str(model)]
    assert vllm[vllm.index("--served-model-name") + 1] == "maru-eval"
    assert vllm[vllm.index("--tool-call-parser") + 1] == "gpt_oss_text"
    python = Path(f"{marker}.python").read_text().split()
    assert python == [
        "-m", "maru.general_check", "--base_url", "http://localhost:8000/v1", "--model", "maru-eval",
        "--checkpoint", str(model), "--out_dir", str(tmp_path / "out"), "--seed", "3", "--limit", "5",
        "--workers", "128",
    ]  # fmt: skip


def test_a_missing_argument_is_refused():
    done = subprocess.run(["bash", str(GENERAL_CHECK_SH), "model"], capture_output=True, text=True, check=False)
    assert done.returncode == 2 and "usage" in done.stderr
