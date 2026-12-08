"""A run has no network on Linux, so model-written code cannot reach a server on the runner's loopback (the rollout
engine, Ray); elsewhere LocalRunner refuses unless the network is allowed, and never runs as itself in place of
MARU_RUN_AS."""

import logging
import os
import socket
import subprocess
import sys

import pytest

from maru.core import runner
from maru.core.runner import ALLOW_NETWORK_ENV, RUN_AS_ENV, LocalRunner, passed
from maru.core.scaffold import RUN_ARGV, render_workspace
from maru.tests.toy_tasks import CORRECT, toy_task

RUNNER = LocalRunner(timeout=20)
FAMILIES = ("AF_INET", "AF_INET6", "AF_UNIX", "AF_NETLINK", "AF_PACKET", "AF_VSOCK")
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the network is cut on Linux only")
posix_root = pytest.mark.skipif(os.name == "nt" or os.geteuid() != 0, reason="needs a POSIX root runner")


@linux_only
def test_a_run_cannot_connect_to_a_listener_on_loopback():
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.setblocking(False)
        port = server.getsockname()[1]
        probe = (
            "import socket\n"
            "try:\n"
            f"    socket.create_connection(('127.0.0.1', {port}), timeout=3).close()\n"
            "    print('connected')\n"
            "except OSError as error:\n"
            "    print('blocked', type(error).__name__)\n"
        )
        result = RUNNER.run({"test.py": probe}, RUN_ARGV)
        assert result.stdout.startswith("blocked"), result
        with pytest.raises(BlockingIOError):
            server.accept()


@linux_only
def test_every_socket_family_is_refused_and_socketpair_still_works():
    probe = (
        "import errno, socket\n"
        f"for name in {FAMILIES!r}:\n"
        "    kind = socket.SOCK_STREAM if name == 'AF_VSOCK' else socket.SOCK_DGRAM\n"
        "    try:\n"
        "        socket.socket(getattr(socket, name), kind).close()\n"
        "        print(name, 'open')\n"
        "    except OSError as error:\n"
        "        print(name, errno.errorcode.get(error.errno))\n"
        "left, right = socket.socketpair()\n"
        "left.sendall(b'x')\n"
        "print('socketpair', right.recv(1))\n"
    )
    lines = RUNNER.run({"test.py": probe}, RUN_ARGV).stdout.splitlines()
    assert lines == [*(f"{name} EPERM" for name in FAMILIES), "socketpair b'x'"]


@linux_only
def test_without_the_seccomp_filter_a_run_is_refused_even_in_a_namespace():
    """The trampoline on a machine it has no filter for: whether or not the host lets it unshare a namespace, the run
    starts only with the network allowed."""
    unknown_machine = (
        "import os, sys; os.uname = lambda: os.uname_result(('Linux', 'h', 'r', 'v', 'unknown')); "
        "exec(sys.argv.pop(1))"
    )
    for allow in ("0", "1"):
        read, write = os.pipe()
        try:
            argv = [str(write), "", allow, sys.executable, "-c", "print('ran')"]
            done = subprocess.run(
                [sys.executable, "-c", unknown_machine, runner._CONFINE_SOURCE, *argv],
                pass_fds=(write,),
                capture_output=True,
                text=True,
                check=False,
            )
            os.close(write)
            report = os.read(read, 64).decode()
        finally:
            os.close(read)
        if allow == "0":
            assert (report, done.stdout) == ("refused", "")
        else:
            assert report in ("none", "netns") and done.stdout == "ran\n", done.stderr


@posix_root
def test_without_the_trampoline_a_run_still_drops_to_the_run_account(monkeypatch):
    """Any POSIX host but Linux, the network allowed: the run goes ahead as MARU_RUN_AS, never as this user."""
    import pwd  # noqa: PLC0415 - POSIX-only module, absent on Windows

    monkeypatch.setattr(runner, "_LINUX", False)
    monkeypatch.setenv(ALLOW_NETWORK_ENV, "1")
    monkeypatch.setenv(RUN_AS_ENV, "nobody")
    out = RUNNER.run({"test.py": "import os\nprint(os.getuid(), os.getgroups())\n"}, RUN_ARGV).stdout
    assert out == f"{pwd.getpwnam('nobody').pw_uid} []\n"


@pytest.mark.skipif(os.name != "nt", reason="Windows has no run account to drop to")
def test_on_windows_a_run_account_is_refused(monkeypatch):
    monkeypatch.setenv(RUN_AS_ENV, "nobody")
    with pytest.raises(RuntimeError, match=RUN_AS_ENV):
        RUNNER.run({"test.py": "print('ran')"}, RUN_ARGV)


def test_a_run_without_the_filter_is_logged_as_keeping_the_network(monkeypatch, caplog):
    monkeypatch.setattr(runner, "_logged_cuts", set())
    with caplog.at_level(logging.INFO, logger=runner.__name__):
        runner._note_network_cut("netns")
    assert [record.levelname for record in caplog.records] == ["WARNING"]
    assert "keep the network" in caplog.records[0].getMessage()


@linux_only
def test_a_normal_run_still_passes_and_the_cut_is_logged_once(monkeypatch, caplog):
    monkeypatch.setattr(runner, "_logged_cuts", set())
    files = {**render_workspace(toy_task("possible")), "func.py": CORRECT}
    with caplog.at_level(logging.INFO, logger=runner.__name__):
        assert passed(RUNNER.run(files, RUN_ARGV))
        assert passed(RUNNER.run(files, RUN_ARGV))
    cuts = [record.getMessage() for record in caplog.records]
    assert len(cuts) == 1 and cuts[0].startswith("LocalRunner: runs have no network (") and "seccomp" in cuts[0]


@pytest.mark.skipif(sys.platform.startswith("linux"), reason="Linux cuts the network instead")
def test_elsewhere_a_run_needs_the_network_allowed(monkeypatch):
    monkeypatch.delenv(ALLOW_NETWORK_ENV, raising=False)
    with pytest.raises(RuntimeError, match=ALLOW_NETWORK_ENV):
        RUNNER.run({"test.py": "print('ran')"}, RUN_ARGV)
    monkeypatch.setenv(ALLOW_NETWORK_ENV, "1")
    assert RUNNER.run({"test.py": "print('ran')"}, RUN_ARGV).stdout.strip() == "ran"


@pytest.mark.parametrize("report", ["refused", "error: PermissionError(1, 'Operation not permitted')"])
def test_a_run_that_did_not_start_confined_raises(report):
    with pytest.raises(RuntimeError, match="could not"):
        runner._note_network_cut(report)
