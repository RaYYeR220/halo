#!/usr/bin/env bash
# Serves a gpt-oss model for maru/eval.sh from Halo's vLLM image, in a container of its own, for a Halo image that
# holds no vLLM. Prints the docker command, then runs it in the foreground (stop it with Ctrl-C). The flags are
# maru/serve.sh's; the image's ENTRYPOINT is `vllm serve`, so the model comes first. Then, in Halo's image on this host:
#
#   bash maru/serve_vllm_container.sh <model_hub_id_or_dir> [port]
#   MARU_EVAL_BASE_URL=http://localhost:<port>/v1 bash maru/eval.sh <model> <out_dir> [seed]
#
# The chat template is mounted from this checkout, a local checkpoint at its own path and the HF cache (HF_HOME,
# default ~/.cache/huggingface) at the image's; HF_TOKEN passes through where set. MARU_VLLM_IMAGE overrides the image,
# MARU_EVAL_SERVED_MODEL the served name (default maru-eval).
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "usage: bash maru/serve_vllm_container.sh <model_hub_id_or_dir> [port]" >&2
  exit 2
fi
MODEL=$1
export MARU_EVAL_PORT=${2:-8000}
mounts=()
if [ -e "$MODEL" ]; then
  MODEL=$(cd "$MODEL" && pwd)
  mounts+=(-v "$MODEL:$MODEL:ro")
fi
cd "$(dirname "$0")/.."
# shellcheck source=maru/serve.sh
source maru/serve.sh
gpt_oss_flags /jinja-templates/gpt-oss/gpt-oss-harmony.jinja

# --network host serves the port on the host, where the eval's container reaches it; --ipc host as Halo's compose file.
command=(docker run --rm --name maru-vllm --gpus all --ipc=host --network=host
  -e VLLM_SERVER_DEV_MODE=0 -e HF_TOKEN
  -v "$PWD/jinja-templates:/jinja-templates:ro" -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface"
  "${mounts[@]}"
  "${MARU_VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}" "$MODEL" "${FLAGS[@]}")
printf '%q ' "${command[@]}"
echo
exec "${command[@]}"
