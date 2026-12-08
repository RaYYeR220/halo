"""maru/eval.sh turns on local runs only where they drop to nobody (as root), or where the caller turned them on,
builds the rows of the splits and variants it is asked for, and scores against the server it starts or, with
MARU_EVAL_BASE_URL, the one it is given. A fake python records the environment and every call's arguments and
succeeds, and a fake vllm records that it was started."""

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
        # The local server's health probe succeeds once the fake vllm has started, as the real one would.
        (bin_dir / "python").write_text(
            '#!/bin/sh\nenv > "$MARKER"\necho "$@" >> "$MARKER.args"\n'
            'case "$*" in *localhost:8000/health*) test -e "$MARKER.vllm" ;; esac\n'
        )
        (bin_dir / "vllm").write_text('#!/bin/sh\necho "$@" > "$MARKER.vllm"\nexec sleep 30\n')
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


def _calls(stage: Path, module: str) -> list[list[str]]:
    """The arguments of every ``python -m <module>`` call the run made."""
    lines = (stage / "env.txt.args").read_text().splitlines()
    return [line.split()[2:] for line in lines if line.startswith(f"-m {module} ")]


def _row_builder_lists(stage: Path, **env: str) -> tuple[list[str], list[str]]:
    """The splits and the variants eval.sh hands maru.data.to_halo."""
    _eval_sh(stage, None, **env)
    (args,) = _calls(stage, "maru.data.to_halo")
    splits, variants, out = (args.index(flag) for flag in ("--splits", "--variants", "--out"))
    return args[splits + 1 : variants], args[variants + 1 : out]


def _server(args: list[str]) -> tuple[str, str]:
    """The base URL and the model name a ``maru.eval`` call scores against."""
    return args[args.index("--base_url") + 1], args[args.index("--model") + 1]


def test_every_split_and_variant_by_default(stage):
    assert _row_builder_lists(stage) == (["heldout", "ilcb_original", "ilcb_oneoff", "ilcb_conflicting"], ["B", "D"])


def test_the_callers_splits_and_variants(stage):
    lists = _row_builder_lists(stage, MARU_EVAL_SPLITS="heldout ilcb_oneoff", MARU_EVAL_VARIANTS="D")
    assert lists == (["heldout", "ilcb_oneoff"], ["D"])


def test_by_default_the_eval_starts_its_own_server_and_scores_on_it(stage):
    done, _ = _eval_sh(stage, None)
    assert done.returncode == 0, done.stderr
    started = (stage / "env.txt.vllm").read_text().split()
    assert started[:4] == ["serve", "some/model", "--served-model-name", "maru-eval"]
    evals = _calls(stage, "maru.eval")
    assert len(evals) == 8 and {_server(args) for args in evals} == {("http://localhost:8000/v1", "maru-eval")}


def test_with_a_base_url_the_eval_starts_no_server_and_scores_on_that_one(stage):
    base = "http://vllm-host:9000/v1"
    done, _ = _eval_sh(stage, None, MARU_EVAL_BASE_URL=base, MARU_EVAL_SERVED_MODEL="maru-20b")
    assert done.returncode == 0, done.stderr
    assert not (stage / "env.txt.vllm").exists()
    assert f"{base}/models" in (stage / "env.txt.args").read_text()
    evals = _calls(stage, "maru.eval")
    assert len(evals) == 8 and {_server(args) for args in evals} == {(base, "maru-20b")}
