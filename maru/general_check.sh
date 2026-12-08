#!/usr/bin/env bash
# Maru's general-ability check: serves a gpt-oss checkpoint on vLLM as maru/eval.sh does and scores it on small fixed
# sets of GSM8K, MMLU, IFEval and BFCL simple (maru/general_check.py), writing <out_dir>/general.json and every reply
# to <out_dir>/replies.jsonl. Run it on the base model and on the trained one, with the same seed, and compare.
#
#   bash maru/general_check.sh <model_path_or_hub_id> <out_dir> [seed]
#
# The model is a Hub id or a full (merged) checkpoint directory; the sets come from the Hub. Settings, all optional:
#   MARU_VLLM, MARU_EVAL_PORT  the vllm executable and the server's port, as in maru/eval.sh, and
#   MARU_EVAL_BASE_URL, MARU_EVAL_SERVED_MODEL   a server already up and its model's name, as there
#   MARU_GENERAL_LIMIT         items per set, 0 = the whole fixed set (default 0)
#   MARU_GENERAL_WORKERS       requests in flight (default 128)
set -euo pipefail

if [ $# -lt 2 ]; then
  echo "usage: bash maru/general_check.sh <model_path_or_hub_id> <out_dir> [seed]" >&2
  exit 2
fi
MODEL=$1
SEED=${3:-0}
if [ -e "$MODEL" ]; then MODEL=$(cd "$MODEL" && pwd); fi
mkdir -p "$2"
OUT=$(cd "$2" && pwd)
cd "$(dirname "$0")/.."
# shellcheck source=maru/serve.sh
source maru/serve.sh

start_server "$MODEL" "$OUT/vllm.log"
wait_healthy "$OUT/vllm.log"
python -m maru.general_check --base_url "$BASE_URL" --model "$SERVED" --checkpoint "$MODEL" \
  --out_dir "$OUT" --seed "$SEED" --limit "${MARU_GENERAL_LIMIT:-0}" --workers "${MARU_GENERAL_WORKERS:-128}"
