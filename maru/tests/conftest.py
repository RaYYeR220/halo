import pytest

from maru.core.runner import ALLOW_LOCAL_RUN_ENV


@pytest.fixture(autouse=True)
def _allow_local_run(monkeypatch):
    """Maru's tests run only the synthetic code they write, so they opt in to LocalRunner."""
    monkeypatch.setenv(ALLOW_LOCAL_RUN_ENV, "1")
