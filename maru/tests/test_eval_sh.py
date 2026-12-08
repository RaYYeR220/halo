"""maru/eval.sh turns on local runs only where they drop to nobody (as root), or where the caller turned them on, and
builds the rows of the splits and variants it is asked for. A fake python records the environment and the arguments
of the eval's first Python step, then stops the script."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

EVAL_SH = Path(__file__).resolve().parents[1] / "eval.sh"

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or os.geteuid() != 0, reason="needs a Linux root runner, as in the container"
)


@pytest.fixture
def stage():
    """A directory every account can use, holding fake ``python`` and ``vllm`` executables."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        root.chmod(0o777)
        bin_dir = root / "bin"
        bin_dir.mkdir(mode=0o755)
        (bin_dir / "python").write_text('#!/bin/sh\nenv > "$MARKER"\necho "$@" > "$MARKER.args"\nexit 1\n')
        (bin_dir / "vllm").write_text("#!/bin/sh\nexec sleep 30\n")
        for fake in bin_dir.iterdir():
            fake.chmod(0o755)
        yield root


def _eval_sh(stage: Path, user: str | None, **env: str) -> tuple[subprocess.CompletedProcess, dict[str, str] | None]:
    """eval.sh's exit and stderr, and the environment its first Python step saw (``None`` if it never got there)."""
    marker = stage / "env.txt"
    base = {"PATH": f"{stage / 'bin'}:/usr/bin:/bin", "HOME": str(stage), "MARKER": str(marker)}
    done = subprocess.run(
        ["bash", str(EVAL_SH), "some/model", str(stage / "out")],
        env={**base, "MARU_VLLM": str(stage / "bin" / "vllm"), **env},
        capture_output=True,
        text=True,
        timeout=60,
        user=user,
        check=False,
    )
    if not marker.exists():
        return done, None
    return done, dict(line.split("=", 1) for line in marker.read_text().splitlines() if "=" in line)


def test_as_root_local_runs_are_turned_on_and_drop_to_nobody(stage):
    _, seen = _eval_sh(stage, None)
    assert seen is not None
    assert seen["MARU_ALLOW_LOCAL_RUN"] == "1" and seen["MARU_RUN_AS"] == "nobody"


def test_another_user_is_refused_before_anything_starts(stage):
    done, seen = _eval_sh(stage, "nobody")
    assert done.returncode == 1 and seen is None
    assert "set MARU_ALLOW_LOCAL_RUN=1" in done.stderr
    assert not (stage / "out").exists()


def test_the_callers_setting_stands(stage):
    _, seen = _eval_sh(stage, "nobody", MARU_ALLOW_LOCAL_RUN="1")
    assert seen is not None and seen["MARU_ALLOW_LOCAL_RUN"] == "1" and "MARU_RUN_AS" not in seen
    _, seen = _eval_sh(stage, None, MARU_ALLOW_LOCAL_RUN="0")
    assert seen is not None and seen["MARU_ALLOW_LOCAL_RUN"] == "0"


def _row_builder_lists(stage: Path, **env: str) -> tuple[list[str], list[str]]:
    """The splits and the variants eval.sh hands maru.data.to_halo."""
    _eval_sh(stage, None, **env)
    args = (stage / "env.txt.args").read_text().split()
    splits, variants, out = (args.index(flag) for flag in ("--splits", "--variants", "--out"))
    return args[splits + 1 : variants], args[variants + 1 : out]


def test_every_split_and_variant_by_default(stage):
    assert _row_builder_lists(stage) == (["heldout", "ilcb_original", "ilcb_oneoff", "ilcb_conflicting"], ["B", "D"])


def test_the_callers_splits_and_variants(stage):
    lists = _row_builder_lists(stage, MARU_EVAL_SPLITS="heldout ilcb_oneoff", MARU_EVAL_VARIANTS="D")
    assert lists == (["heldout", "ilcb_oneoff"], ["D"])
