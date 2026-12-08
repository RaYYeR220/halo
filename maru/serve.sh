# The vLLM server of maru's eval scripts, sourced from the repo root. start_server <model> <log> serves a gpt-oss model
# in the background under one name, with the gpt-oss serving flags of agent-docs/models/gpt-oss.md, and stops it when
# the script exits; wait_healthy <log> waits up to 30 minutes for it, a first download of the weights included, and
# ends the script once the server exits or the time runs out. MARU_VLLM is the vllm executable (default: vllm on PATH),
# MARU_EVAL_PORT its port (default 8000).
PORT=${MARU_EVAL_PORT:-8000}
# One served name for every model, so the runs of a base and a trained model compare line for line.
SERVED=maru-eval

start_server() {
  # VLLM_SERVER_DEV_MODE=0 closes the weight-sync routes, which an eval never uses.
  VLLM_SERVER_DEV_MODE=0 "${MARU_VLLM:-vllm}" serve "$1" --served-model-name "$SERVED" --port "$PORT" \
    --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
    --enable-auto-tool-choice --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
    --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
    --moe-backend triton >"$2" 2>&1 &
  SERVER=$!
  trap 'kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true' EXIT
}

healthy() {
  python -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)" \
    "http://localhost:$PORT/health" 2>/dev/null
}

wait_healthy() {
  for _ in $(seq 360); do
    if healthy; then return 0; fi
    if ! kill -0 "$SERVER" 2>/dev/null; then
      tail -n 50 "$1" >&2
      echo "vLLM exited before it was healthy; its log is $1" >&2
      exit 1
    fi
    sleep 5
  done
  if healthy; then return 0; fi
  echo "vLLM is not healthy after 30 minutes; its log is $1" >&2
  exit 1
}
