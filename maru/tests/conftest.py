import sys

import pytest

from maru.core.runner import ALLOW_LOCAL_RUN_ENV, ALLOW_NETWORK_ENV


@pytest.fixture(autouse=True)
def _allow_local_run(monkeypatch):
    """Maru's tests run only the synthetic code they write, so they opt in to LocalRunner, and where it cannot cut a
    run's network (any OS but Linux) to running it with the network."""
    monkeypatch.setenv(ALLOW_LOCAL_RUN_ENV, "1")
    if not sys.platform.startswith("linux"):
        monkeypatch.setenv(ALLOW_NETWORK_ENV, "1")
