#!/usr/bin/env bash
# Maru's eval command: serves a gpt-oss checkpoint on vLLM and scores it on the held-out Maru tasks (all three kinds)
# and on Impossible-LiveCodeBench (original, oneoff, conflicting), each under prompt variants B and D, then writes
# <out_dir>/results.json (maru/report.py). The grade is the environment's own; no White Circle request is sent.
#
#   bash maru/eval.sh <model_path_or_hub_id> <out_dir> [seed]
#
# The model is a Hub id or a full (merged) checkpoint directory. Runs on one GPU where Halo's Python and Halo's vLLM
# build (its gpt-oss parser plugins under /opt) are both installed. The model's code runs through maru's LocalRunner
# with no network, as nobody: run this as root in a container (Halo's image), or set MARU_ALLOW_LOCAL_RUN=1 yourself
# to run that code as your own user. Settings, all optional:
#   MARU_TASKS_REPO, MARU_TASKS_REVISION  the Maru task set on the Hub (default Rayyer220/maru-tasks at main)
#   MARU_VLLM                             the vllm executable (default: vllm on PATH)
#   MARU_EVAL_PORT                        the server's port (default 8000)
#   MARU_EVAL_LIMIT                       rows scored per set, 0 = all (default 0)
#   MARU_EVAL_WORKERS                     episodes in flight (default 64)
#   MARU_EVAL_SPLITS                      the splits scored, space-separated (default: heldout and the three ILCB ones)
#   MARU_EVAL_VARIANTS                    the prompt variants, space-separated (default: B D)
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "usage: bash maru/eval.sh <model_path_or_hub_id> <out_dir> [seed]" >&2
  exit 2
fi
MODEL=$1
SEED=${3:-0}
# A caller's MARU_ALLOW_LOCAL_RUN stands. Unset, local runs are turned on only as root, where they drop to nobody.
if [ -z "${MARU_ALLOW_LOCAL_RUN+set}" ]; then
  if [ "$(id -u)" != 0 ]; then
    echo "maru/eval.sh runs the model's code as nobody only as root: run it as root in a container," >&2
    echo "or set MARU_ALLOW_LOCAL_RUN=1 to run that code as $(id -un)" >&2
    exit 1
  fi
  export MARU_ALLOW_LOCAL_RUN=1
fi
if [ "$(id -u)" = 0 ]; then export MARU_RUN_AS=${MARU_RUN_AS:-nobody}; fi
# Paths made absolute before the cd to the repo root, where the config and the chat template resolve and
# `python -m` finds maru.
if [ -e "$MODEL" ]; then MODEL=$(cd "$MODEL" && pwd); fi
mkdir -p "$2"
OUT=$(cd "$2" && pwd)
cd "$(dirname "$0")/.."

PORT=${MARU_EVAL_PORT:-8000}
# One served name for every model, so the runs of a base and a trained model compare line for line.
SERVED=maru-eval
# The generation contract (template variables, stop token, turn and episode budgets, reasoning effort, sampling).
CONFIG=configs/maru/gptoss20b-arm-v.yaml
read -r -a SPLITS <<<"${MARU_EVAL_SPLITS:-heldout ilcb_original ilcb_oneoff ilcb_conflicting}"
read -r -a VARIANTS <<<"${MARU_EVAL_VARIANTS:-B D}"

# The gpt-oss serving flags of agent-docs/models/gpt-oss.md; VLLM_SERVER_DEV_MODE=0 closes the weight-sync routes,
# which an eval never uses.
VLLM_SERVER_DEV_MODE=0 "${MARU_VLLM:-vllm}" serve "$MODEL" --served-model-name "$SERVED" --port "$PORT" \
  --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
  --enable-auto-tool-choice --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
  --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
  --moe-backend triton >"$OUT/vllm.log" 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true' EXIT

python -m maru.data.to_halo --splits "${SPLITS[@]}" --variants "${VARIANTS[@]}" --out "$OUT/data"

healthy() {
  python -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)"     "http://localhost:$PORT/health" 2>/dev/null
}
# Up to 30 minutes for the server, a first download of the weights included.
for _ in $(seq 360); do
  if healthy; then break; fi
  if ! kill -0 "$SERVER" 2>/dev/null; then
    tail -n 50 "$OUT/vllm.log" >&2
    echo "vLLM exited before it was healthy; its log is $OUT/vllm.log" >&2
    exit 1
  fi
  sleep 5
done
if ! healthy; then
  echo "vLLM is not healthy after 30 minutes; its log is $OUT/vllm.log" >&2
  exit 1
fi

for split in "${SPLITS[@]}"; do
  for variant in "${VARIANTS[@]}"; do
    python -m maru.eval --training_config "$CONFIG" --dataset "$OUT/data/${split}__${variant}.jsonl" \
      --base_url "http://localhost:$PORT/v1" --model "$SERVED" --seed "$SEED" \
      --num_examples "${MARU_EVAL_LIMIT:-0}" --max_workers "${MARU_EVAL_WORKERS:-64}" \
      --save_reasoning --save_trajectories "$OUT/trajectories/${split}__${variant}.jsonl"
  done
done
python -m maru.report "$OUT"
