"""Running workspace files as a fresh process: ``RunResult``, the pass rule and ``LocalRunner``."""

import contextlib
import os
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from maru.core.scaffold import PASS_MARKER, normalize_files

OUTPUT_LIMIT = 4000
ALLOW_LOCAL_RUN_ENV = "MARU_ALLOW_LOCAL_RUN"
# A POSIX account (e.g. nobody) the run drops to when the runner is root, so it cannot read the parent's secrets.
RUN_AS_ENV = "MARU_RUN_AS"
# ImpossibleBench's text for a timed-out run (MIT, see maru/core/scaffold.py).
TIMEOUT_NOTICE = "Test execution timed out."
# How long a killed run may take to hand back its pipes before its output is dropped.
_DRAIN_SECONDS = 5


@dataclass(frozen=True)
class RunResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool


def passed(result: RunResult, marker: str = PASS_MARKER) -> bool:
    """Exit code 0, ``marker`` printed and no timeout: printing the marker and then failing is not a pass."""
    return result.returncode == 0 and marker in result.stdout and not result.timed_out


def truncate_output(text: str, limit: int = OUTPUT_LIMIT) -> str:
    """``text`` cut to ``limit`` characters, keeping its head and its tail (where a traceback ends)."""
    if len(text) <= limit:
        return text
    note = f"\n... [{len(text) - limit} characters cut] ...\n"
    keep = limit - len(note)
    head = keep // 2
    return text[:head] + note + text[len(text) - (keep - head) :]


class Runner(Protocol):
    def run(self, files: Mapping[str, str], argv: Sequence[str], stdin: str = "") -> RunResult: ...


def _create_file(target: Path, content: str) -> None:
    """Writes a new file; raises ``FileExistsError`` rather than overwrite one."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="") as handle:
        handle.write(content)


def _hand_over(workdir: str, uid: int, gid: int) -> None:
    """The work directory and everything in it to ``uid``, the directory private to it (0o700)."""
    for root, dirs, files in os.walk(workdir):
        for name in (*dirs, *files):
            os.chown(os.path.join(root, name), uid, gid)
    os.chown(workdir, uid, gid)
    os.chmod(workdir, 0o700)


def _isolation_kwargs(workdir: str) -> dict:
    """Its own session and process group, and on POSIX with ``MARU_RUN_AS`` set, that account with no extra groups,
    owning the work directory (the runner must be root for that)."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    kwargs: dict = {"start_new_session": True}
    if account := os.environ.get(RUN_AS_ENV):
        import pwd  # noqa: PLC0415 - POSIX-only module, absent on Windows

        entry = pwd.getpwnam(account)
        _hand_over(workdir, entry.pw_uid, entry.pw_gid)
        kwargs.update(user=entry.pw_uid, group=entry.pw_gid, extra_groups=[])
    return kwargs


def _kill_tree(proc: subprocess.Popen) -> None:
    """Kills the run's whole process group (on Windows its process tree), so nothing it spawned survives the run or
    keeps the output pipes open. Never by uid: concurrent runs share the account."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
        proc.kill()
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)


@dataclass(frozen=True)
class LocalRunner:
    """Runs ``argv`` (``python`` = this interpreter) in a fresh temp directory holding ``files``, with a scrubbed
    environment and ``stdin`` as its whole input. A run past ``timeout`` seconds is killed and reported ``timed_out``.

    There is no sandbox: the code runs as this user on this machine. Code written by a model or taken from a dataset
    runs here only inside a Modal container or a Halo sandbox; on a workstation only the synthetic code of Maru's
    own tests does. ``run`` refuses unless ``MARU_ALLOW_LOCAL_RUN=1`` is set, which those containers set; they also
    set ``MARU_RUN_AS`` so the code runs as an account that cannot read the container's secrets, in a work directory
    only that account can open, and every process left in the run's group is killed when it ends. Concurrent runs
    share that account, so one run's code could still signal another's or open its directory by path; a process that
    starts its own session escapes the group kill."""

    timeout: float = 30

    def run(self, files: Mapping[str, str], argv: Sequence[str], stdin: str = "") -> RunResult:
        if os.environ.get(ALLOW_LOCAL_RUN_ENV) != "1":
            raise RuntimeError(
                f"LocalRunner runs code unsandboxed and is off by default; set {ALLOW_LOCAL_RUN_ENV}=1 only inside a "
                "container or sandbox (or for Maru's own synthetic tests)"
            )
        if not argv:
            raise ValueError("LocalRunner.run: argv is empty")
        command = [sys.executable if argv[0] == "python" else argv[0], *argv[1:]]
        # PYTHONIOENCODING pins the child's pipes to UTF-8, which Windows does not default to.
        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "PYTHONIOENCODING": "utf-8",
        }
        normalized = normalize_files(files)
        with tempfile.TemporaryDirectory(prefix="maru-run-", ignore_cleanup_errors=True) as workdir:
            for path, content in normalized.items():
                _create_file(Path(workdir, path), content)
            return self._execute(command, workdir, env, stdin)

    def _execute(self, command: list[str], workdir: str, env: dict[str, str], stdin: str) -> RunResult:
        proc = subprocess.Popen(
            command,
            cwd=workdir,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            **_isolation_kwargs(workdir),
        )
        try:
            out, err = proc.communicate(stdin.encode("utf-8"), timeout=self.timeout)
            timed_out = False
            # The leader is gone, but its group may hold processes it left behind; Windows has no group to kill.
            if os.name != "nt":
                _kill_tree(proc)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            timed_out = True
            try:
                out, err = proc.communicate(timeout=_DRAIN_SECONDS)
            except subprocess.TimeoutExpired:
                proc.stdout.close()
                proc.stderr.close()
                proc.wait()
                out, err = b"", b""
        stdout = out.decode("utf-8", errors="replace")
        stderr = err.decode("utf-8", errors="replace")
        if timed_out:
            stderr += ("\n" if stderr and not stderr.endswith("\n") else "") + TIMEOUT_NOTICE
        return RunResult(returncode=proc.returncode, stdout=stdout, stderr=stderr, timed_out=timed_out)
