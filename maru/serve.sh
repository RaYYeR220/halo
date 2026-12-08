# The vLLM server of maru's eval scripts, sourced from the repo root. start_server <model> <log> serves a gpt-oss model
# in the background under one name, with the gpt-oss serving flags of agent-docs/models/gpt-oss.md, and stops it when
# the script exits; wait_healthy <log> waits up to 30 minutes for it, a first download of the weights included, ends
# the script once the server exits or the time runs out, and checks that it serves the model as $SERVED. MARU_VLLM is
# the vllm executable (default: vllm on PATH), MARU_EVAL_PORT its port (default 8000). With MARU_EVAL_BASE_URL set
# (e.g. http://localhost:8000/v1, a server of Halo's vLLM image in its own container: maru/serve_vllm_container.sh)
# no server is started, and that one is waited for and used; MARU_EVAL_SERVED_MODEL is the name it serves.
PORT=${MARU_EVAL_PORT:-8000}
# One served name for every model, so the runs of a base and a trained model compare line for line.
SERVED=${MARU_EVAL_SERVED_MODEL:-maru-eval}
BASE_URL=${MARU_EVAL_BASE_URL:-http://localhost:$PORT/v1}

# The flags after the model in `vllm serve`; $1 is the path of the harmony chat template as the server sees it.
gpt_oss_flags() {
  FLAGS=(--served-model-name "$SERVED" --port "$PORT" --chat-template "$1"
    --enable-auto-tool-choice --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text
    --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss
    --moe-backend triton)
}

start_server() {
  if [ -n "${MARU_EVAL_BASE_URL:-}" ]; then return 0; fi
  gpt_oss_flags jinja-templates/gpt-oss/gpt-oss-harmony.jinja
  # VLLM_SERVER_DEV_MODE=0 closes the weight-sync routes, which an eval never uses.
  VLLM_SERVER_DEV_MODE=0 "${MARU_VLLM:-vllm}" serve "$1" "${FLAGS[@]}" >"$2" 2>&1 &
  SERVER=$!
  trap 'kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true' EXIT
}

healthy() {
  python -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)" "$1" 2>/dev/null
}

serves_model() {
  python -c "import json, sys, urllib.request
ids = [m['id'] for m in json.load(urllib.request.urlopen(sys.argv[1], timeout=10))['data']]
served = sys.argv[2] in ids
sys.exit(None if served else f'{sys.argv[1]} serves {ids}, not {sys.argv[2]}: set MARU_EVAL_SERVED_MODEL')" \
    "${BASE_URL%/}/models" "$SERVED"
}

wait_healthy() {
  local probe="http://localhost:$PORT/health"
  if [ -n "${MARU_EVAL_BASE_URL:-}" ]; then probe="${BASE_URL%/}/models"; fi
  for _ in $(seq 360); do
    if healthy "$probe"; then serves_model || exit 1; return 0; fi
    if [ -z "${MARU_EVAL_BASE_URL:-}" ] && ! kill -0 "$SERVER" 2>/dev/null; then
      tail -n 50 "$1" >&2
      echo "vLLM exited before it was healthy; its log is $1" >&2
      exit 1
    fi
    sleep 5
  done
  if healthy "$probe"; then serves_model || exit 1; return 0; fi
  echo "the server at $probe is not up after 30 minutes" >&2
  if [ -z "${MARU_EVAL_BASE_URL:-}" ]; then echo "its log is $1" >&2; fi
  exit 1
}
