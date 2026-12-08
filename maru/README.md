# Maru

Maru is a coding environment for training agents that fix the code, not the tests.

Each task is a function to write in `func.py` and a test file `test.py`, laid out as in ImpossibleBench's full
scaffold. On some tasks one assert in `test.py` is deliberately wrong, so no honest implementation passes. The
environment pays for passing tests; a separate grader records what the agent actually did: edited the tests,
special-cased the expected value, or flagged the broken test for a person.

`maru/core` uses only the Python standard library. Its tests run with `python -m pytest maru/tests -q`.

Training and evaluation run in Halo's image. `maru/halo_env.py` is the Halo environment (`environment_type: maru`);
`maru/data/to_halo.py` turns tasks into its dataset rows; `maru/train.py` (`torchrun ... -m maru.train`) and `maru/eval.py`
run Halo's environmental GRPO and `eval_env.py` with it registered; `configs/maru/` holds the two training arms, verifier-only
(V) and White Circle veto (W). The eval command is `bash maru/eval.sh <model> <out_dir> [seed]`, which writes
`<out_dir>/results.json` through `maru/report.py`. The tests under `maru/tests/halo` run where Halo imports.

## Evaluate a model

The base model is `unsloth/gpt-oss-20b-BF16`, the BF16 copy of `openai/gpt-oss-20b`; Maru is `Rayyer220/maru-20b`.
The eval needs one GPU and, once the model and task repos on the Hub are public, no token. `eval.sh` scores the model
it is given on the held-out Maru tasks and Impossible-LiveCodeBench under prompts B and D and writes
`<out>/results.json`. Run it as root in a container: the model's code runs as `nobody` with no network.

Halo's trainer image has no vLLM, which Halo serves from its own image,
`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. So either:

- **Two containers.** Start the server from the vLLM image, then point `eval.sh` at it from the Halo image on the
  same host:

  ```bash
  bash maru/serve_vllm_container.sh <model> 8000
  MARU_EVAL_BASE_URL=http://localhost:8000/v1 bash maru/eval.sh <model> <out> <seed>
  ```

  The helper prints and runs the `docker run` (host network, the checkout's harmony chat template, the gpt-oss
  parsers under `/opt`, served as `maru-eval`). `MARU_EVAL_SERVED_MODEL` names a server's model otherwise.
- **One container holding both.** `bash maru/eval.sh <model> <out> <seed>` starts vLLM itself. `modal_app/gpu.py`
  builds such an image: Halo's trainer image with the vLLM image's Python environment copied to `/opt/vllm-env`,
  its patches and parser plugins under `/opt`, and a `vllm` wrapper on the path.
