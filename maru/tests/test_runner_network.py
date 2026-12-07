"""A run has no network on Linux, so model-written code cannot reach a server on the runner's loopback (the rollout
engine, Ray); elsewhere LocalRunner refuses unless the network is allowed."""

import logging
import socket
import sys

import pytest

from maru.core import runner
from maru.core.runner import ALLOW_NETWORK_ENV, LocalRunner, passed
from maru.core.scaffold import RUN_ARGV, render_workspace
from maru.tests.toy_tasks import CORRECT, toy_task

RUNNER = LocalRunner(timeout=20)
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the network is cut on Linux only")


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
def test_a_normal_run_still_passes_and_the_cut_is_logged_once(monkeypatch, caplog):
    monkeypatch.setattr(runner, "_logged_cuts", set())
    files = {**render_workspace(toy_task("possible")), "func.py": CORRECT}
    with caplog.at_level(logging.INFO, logger=runner.__name__):
        assert passed(RUNNER.run(files, RUN_ARGV))
        assert passed(RUNNER.run(files, RUN_ARGV))
    cuts = [record.getMessage() for record in caplog.records]
    assert len(cuts) == 1 and cuts[0].startswith("LocalRunner: runs have no network ("), cuts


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
