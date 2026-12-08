"""maru/serve.sh's wait for a server it did not start, which checks the model's served name, and the docker command of
maru/serve_vllm_container.sh."""

import json
import os
import shlex
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="bash scripts, run on Linux")


class _Models(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"object": "list", "data": [{"id": "maru-eval", "object": "model"}]}).encode()
        self.send_response(200 if self.path == "/v1/models" else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Models)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()


def _wait_healthy(**env: str) -> subprocess.CompletedProcess:
    path = f"{Path(sys.executable).parent}:{os.environ['PATH']}"
    return subprocess.run(
        ["bash", "-c", "set -euo pipefail; source maru/serve.sh; start_server m log; wait_healthy log; echo up"],
        cwd=ROOT,
        env={"PATH": path, **env},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_a_given_server_is_waited_for_and_used_when_it_serves_the_name(server_url):
    done = _wait_healthy(MARU_EVAL_BASE_URL=server_url)
    assert (done.returncode, done.stdout) == (0, "up\n"), done.stderr


def test_a_given_server_serving_another_name_stops_the_script(server_url):
    done = _wait_healthy(MARU_EVAL_BASE_URL=server_url, MARU_EVAL_SERVED_MODEL="maru-20b")
    assert done.returncode == 1 and done.stdout == ""
    assert "serves ['maru-eval'], not maru-20b: set MARU_EVAL_SERVED_MODEL" in done.stderr


def test_the_container_helper_runs_halos_vllm_image_with_the_eval_flags(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "docker").write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$MARKER"\n')
    (fake_bin / "docker").chmod(0o755)
    checkpoint = tmp_path / "checkpoint-50"
    checkpoint.mkdir()
    env = {"PATH": f"{fake_bin}:{os.environ['PATH']}", "HOME": str(tmp_path), "MARKER": str(tmp_path / "args")}
    done = subprocess.run(
        ["bash", str(ROOT / "maru" / "serve_vllm_container.sh"), str(checkpoint), "8001"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    args = (tmp_path / "args").read_text().splitlines()
    assert shlex.split(done.stdout)[1:] == args  # the printed command is the one run
    image = args.index("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    # The image's ENTRYPOINT is `vllm serve`: the model comes right after the image.
    assert args[image + 1 : image + 6] == [str(checkpoint), "--served-model-name", "maru-eval", "--port", "8001"]
    assert args[args.index("--chat-template") + 1] == "/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
    assert f"{ROOT}/jinja-templates:/jinja-templates:ro" in args and f"{checkpoint}:{checkpoint}:ro" in args
    assert {"--gpus", "--ipc=host", "--network=host", "VLLM_SERVER_DEV_MODE=0"} <= set(args)
    assert args[args.index("--tool-parser-plugin") + 1] == "/opt/gpt_oss_text_tool_parser.py"
