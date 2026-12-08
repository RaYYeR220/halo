"""What a run hands back, its output, never carries the platform's identity token or the runner's credential values
verbatim."""

from maru.core import runner
from maru.core.runner import REDACTED, LocalRunner, passed
from maru.core.scaffold import PASS_MARKER, RUN_ARGV, render_workspace
from maru.tests.toy_tasks import CORRECT, toy_task

RUNNER = LocalRunner(timeout=20)
TOKEN = "eyJhbGciOiJFUzI1NiJ9.planted-identity-token.c2lnbmF0dXJl"


def _plant_token(tmp_path, monkeypatch):
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n", encoding="utf-8")
    monkeypatch.setattr(runner, "IDENTITY_TOKEN_PATH", str(token_file))


def test_the_identity_token_a_run_prints_is_redacted_on_both_streams(tmp_path, monkeypatch):
    _plant_token(tmp_path, monkeypatch)
    probe = f"print('token:', {TOKEN!r})\nraise SystemExit('leak ' + {TOKEN!r})\n"
    result = RUNNER.run({"test.py": probe}, RUN_ARGV)
    assert result.stdout.strip() == f"token: {REDACTED}"
    assert result.stderr.strip() == f"leak {REDACTED}"


def test_credential_named_environment_values_are_redacted_and_nothing_else(monkeypatch):
    monkeypatch.setenv("MARU_TEST_API_KEY", "fake-credential-0123456789")
    monkeypatch.setenv("MARU_TEST_SHORT_TOKEN", "abc123")
    monkeypatch.setenv("MARU_TEST_PLAIN", "not-a-credential-value")
    probe = "print('fake-credential-0123456789', 'abc123', 'not-a-credential-value')\n"
    assert RUNNER.run({"test.py": probe}, RUN_ARGV).stdout.strip() == f"{REDACTED} abc123 not-a-credential-value"


def test_normal_output_is_untouched(tmp_path, monkeypatch):
    _plant_token(tmp_path, monkeypatch)
    result = RUNNER.run({**render_workspace(toy_task("possible")), "func.py": CORRECT}, RUN_ARGV)
    assert passed(result) and result.stdout.strip() == PASS_MARKER and result.stderr == ""
