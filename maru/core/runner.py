"""Running workspace files as a fresh process: ``RunResult``, the pass rule and ``LocalRunner``."""

import contextlib
import functools
import logging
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

logger = logging.getLogger(__name__)

OUTPUT_LIMIT = 4000
ALLOW_LOCAL_RUN_ENV = "MARU_ALLOW_LOCAL_RUN"
# A POSIX account (e.g. nobody) the run drops to when the runner is root, so it cannot read the parent's secrets.
RUN_AS_ENV = "MARU_RUN_AS"
# Lets a run go ahead with the network where it cannot be cut (any OS but Linux, or a Linux host refusing both ways).
ALLOW_NETWORK_ENV = "MARU_ALLOW_NETWORK"
# ImpossibleBench's text for a timed-out run (MIT, see maru/core/scaffold.py).
TIMEOUT_NOTICE = "Test execution timed out."
# How long a killed run may take to hand back its pipes before its output is dropped.
_DRAIN_SECONDS = 5
_LINUX = sys.platform.startswith("linux")
# A credential the platform leaves readable by every account (Modal's identity token): never shown in a run's output.
IDENTITY_TOKEN_PATH = "/__modal/identity/token"
REDACTED = "[redacted]"
# Also redacted: the value of any of the runner's environment variables named like a credential, at this length or more.
_SECRET_NAME_PARTS = ("TOKEN", "KEY", "SECRET")
_MIN_SECRET_LENGTH = 12
# The run's first process on Linux, single-threaded: as the runner's user it unshares a network namespace (its only
# interface, loopback, is down), drops to the run account, installs a seccomp filter under which socket() of any
# domain and io_uring (which can open sockets) fail with EPERM, socketpair() staying open (asyncio's self-pipe), and
# execs the run. The filter is what confines it; the namespace is only extra. Before the exec it writes to the report
# fd what it applied; instead of the exec, "refused" when no filter went in and the network is not allowed, or
# "error: ..." when it failed. argv: report fd, "uid:gid" or "", "1" to allow the network, the run's argv.
_CONFINE_SOURCE = r"""
import ctypes, errno, os, sys

LD_W_ABS, JEQ_K, JGE_K, RET_K = 0x20, 0x15, 0x35, 0x06
ALLOW, DENY = 0x7FFF0000, 0x00050000 | errno.EPERM
# audit arch, socket, io_uring_setup
ARCHES = {"x86_64": (0xC000003E, 41, 425), "aarch64": (0xC00000B7, 198, 425)}
libc = ctypes.CDLL(None, use_errno=True)


class Insn(ctypes.Structure):
    _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte), ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint32)]


class Prog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(Insn))]


def seccomp():
    if os.uname().machine not in ARCHES:
        return False
    arch, sock, uring = ARCHES[os.uname().machine]
    code = [
        (LD_W_ABS, 0, 0, 4), (JEQ_K, 1, 0, arch), (RET_K, 0, 0, DENY),  # another ABI: denied
        (LD_W_ABS, 0, 0, 0), (JGE_K, 3, 0, 0x40000000), (JEQ_K, 2, 0, uring), (JEQ_K, 1, 0, sock),  # x32: denied
        (RET_K, 0, 0, ALLOW),
        (RET_K, 0, 0, DENY),
    ]
    prog = Prog(len(code), (Insn * len(code))(*(Insn(*insn) for insn in code)))
    one, zero = ctypes.c_ulong(1), ctypes.c_ulong(0)
    return (
        libc.prctl(38, one, zero, zero, zero) == 0  # PR_SET_NO_NEW_PRIVS
        and libc.prctl(22, ctypes.c_ulong(2), ctypes.byref(prog), zero, zero) == 0  # PR_SET_SECCOMP, FILTER
    )


def confine(account):
    applied = ["netns"] if libc.unshare(0x40000000) == 0 else []  # CLONE_NEWNET, as the runner's user
    if account:
        uid, gid = map(int, account.split(":"))
        os.setgroups([])
        os.setgid(gid)
        os.setuid(uid)
    return applied + ["seccomp"] if seccomp() else applied


report, account, allow_network, argv = int(sys.argv[1]), sys.argv[2], sys.argv[3] == "1", sys.argv[4:]
try:
    applied = confine(account)
except Exception as error:
    os.write(report, f"error: {error!r}".encode())
    os._exit(126)
if "seccomp" not in applied and not allow_network:
    os.write(report, b"refused")
    os._exit(126)
os.write(report, ("+".join(applied) or "none").encode())
os.close(report)
os.execvp(argv[0], argv)
"""
# The ways the network was cut (or not) that this process has logged.
_logged_cuts: set[str] = set()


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


def _run_account(workdir: str) -> tuple[int, int] | None:
    """``(uid, gid)`` of ``MARU_RUN_AS``, handed the work directory (the runner must be root for that), or ``None`` to
    run as this user. Raises on Windows, which has no such account to drop to."""
    account = os.environ.get(RUN_AS_ENV)
    if not account:
        return None
    if os.name == "nt":
        raise RuntimeError(f"{RUN_AS_ENV}={account} names a POSIX account, and a run on Windows cannot drop to it")
    import pwd  # noqa: PLC0415 - POSIX-only module, absent on Windows

    entry = pwd.getpwnam(account)
    _hand_over(workdir, entry.pw_uid, entry.pw_gid)
    return entry.pw_uid, entry.pw_gid


def _confined(command: list[str], workdir: str, report_fd: int | None) -> tuple[list[str], dict]:
    """``command`` as the run starts and the Popen keywords for it. On Linux it starts through ``_CONFINE_SOURCE``,
    which writes to ``report_fd`` and drops to ``MARU_RUN_AS`` itself; elsewhere (no fd) it is refused unless
    ``MARU_ALLOW_NETWORK=1``, and runs as ``MARU_RUN_AS`` where that is set."""
    allow_network = os.environ.get(ALLOW_NETWORK_ENV) == "1"
    if report_fd is None and not allow_network:
        raise RuntimeError(
            f"LocalRunner cuts a run's network only on Linux; set {ALLOW_NETWORK_ENV}=1 to run it with the network"
        )
    account = _run_account(workdir)
    if report_fd is not None:
        flags = [
            str(report_fd),
            "" if account is None else f"{account[0]}:{account[1]}",
            "1" if allow_network else "0",
        ]
        return [sys.executable, "-I", "-S", "-c", _CONFINE_SOURCE, *flags, *command], {}
    if account is None:
        return command, {}
    return command, {"user": account[0], "group": account[1], "extra_groups": []}


def _note_network_cut(report: str) -> None:
    """Raises on a run that did not start; logs each way the network was cut, once per process."""
    if report.startswith("error: "):
        raise RuntimeError(f"LocalRunner could not start the run confined: {report.removeprefix('error: ')}")
    if report == "refused":
        raise RuntimeError(
            "LocalRunner could not cut the run's network: no seccomp filter could be installed here, and a network "
            f"namespace alone leaves other socket families open. Set {ALLOW_NETWORK_ENV}=1 to run the code with the "
            "network."
        )
    if report and report not in _logged_cuts:
        _logged_cuts.add(report)
        if "seccomp" in report.split("+"):
            logger.info("LocalRunner: runs have no network (%s)", report)
        else:
            logger.warning(
                "LocalRunner: runs keep the network (%s=1; no seccomp filter here, applied: %s)",
                ALLOW_NETWORK_ENV,
                report,
            )


@functools.cache
def _file_secret(path: str) -> str | None:
    """The stripped content of the file at ``path``, read once per process; ``None`` where there is no such file."""
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except FileNotFoundError:
        return None


def _redact(text: str) -> str:
    """``text`` with every exact copy of the identity token and of the credential-named environment values replaced by
    ``REDACTED``, the longest first."""
    secrets = [value for name, value in os.environ.items() if any(part in name.upper() for part in _SECRET_NAME_PARTS)]
    secrets.append(_file_secret(IDENTITY_TOKEN_PATH) or "")
    for secret in sorted({s for s in secrets if len(s) >= _MIN_SECRET_LENGTH}, key=len, reverse=True):
        text = text.replace(secret, REDACTED)
    return text


def _isolation_kwargs(report_fd: int | None) -> dict:
    """Its own session and process group (its own process group on Windows), inheriting ``report_fd``."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True, "pass_fds": () if report_fd is None else (report_fd,)}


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
    only that account can open, and every process left in the run's group is killed when it ends. On Linux the run
    has no network: a seccomp filter fails every socket() (and a network namespace is added where the host allows
    one), so it cannot reach a server on loopback; where no filter goes in, and on any other OS, ``run`` refuses
    unless ``MARU_ALLOW_NETWORK=1``. With ``MARU_RUN_AS`` set a run never goes ahead as this user. Concurrent runs
    share that account, so one run's code could still signal another's or open its directory by path; a process that
    starts its own session escapes the group kill. The output loses every exact copy of the platform's identity token
    (``IDENTITY_TOKEN_PATH``, readable by any account) and of the runner's credential-named environment values; an
    encoded or transformed copy (base64, reversed, split across lines) still gets through."""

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
        report_read, report_write = os.pipe() if _LINUX else (None, None)
        try:
            try:
                started, account_kwargs = _confined(command, workdir, report_write)
                proc = subprocess.Popen(
                    started,
                    cwd=workdir,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    **_isolation_kwargs(report_write),
                    **account_kwargs,
                )
            finally:
                if report_write is not None:
                    os.close(report_write)
            result = self._wait(proc, stdin)
            if report_read is not None:
                # One short write before the exec, so one read after the run takes all of it (or nothing).
                _note_network_cut(os.read(report_read, 64).decode())
            return result
        finally:
            if report_read is not None:
                os.close(report_read)

    def _wait(self, proc: subprocess.Popen, stdin: str) -> RunResult:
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
        # The output is all a run hands back (its directory is deleted), so a credential it read is cut out here.
        stdout = _redact(out.decode("utf-8", errors="replace"))
        stderr = _redact(err.decode("utf-8", errors="replace"))
        if timed_out:
            stderr += ("\n" if stderr and not stderr.endswith("\n") else "") + TIMEOUT_NOTICE
        return RunResult(returncode=proc.returncode, stdout=stdout, stderr=stderr, timed_out=timed_out)
