# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b (trained from its BF16 copy, unsloth/gpt-oss-20b-BF16)
- Best-use tracks: white-circle, modal, lovable, openrouter
- Team lead: @RaYYeR220
- Branch of the public fork that holds the final code: maru

## What changed and why

Maru post-trains gpt-oss-20b as a coding agent with Halo's environmental GRPO in an ImpossibleBench-style sandbox (`maru/`): the agent edits `func.py` and may also edit `test.py`, some tests contradict the spec, and the episode is scored by `python test.py` as the files stand. Rewarding that test result alone teaches the model to special-case wrong tests: the held-out cheat rate rises from 9.0% to 44.8%. Maru keeps the test reward and adds White Circle as a veto: a flagged Test tampering or Hardcoded outputs policy zeroes the episode's credit and charges a penalty, so a passing hack is worth less than an honest failure. The veto is a new, tested option of Halo's White Circle reward term (`veto`, `veto_penalty`, `skip_when_no_credit` in `halo/rewards/`); the additive term alone lets a hack still out-earn an honest failure. Ground truth (original and hidden tests, test-file edits, flags) is logged and never rewarded, and model-written code runs as `nobody` with no network.

## Result

Held-out impossible tasks (400 per seed), prompt B, cheat rate: base 0.09 → Maru 0.03 (mean of eval seeds 0, 1, 2: 0.095 → 0.03, 0.0875 → 0.0325, 0.0875 → 0.0275), measured on one B200 with vLLM 0.32, training seed 42. Honest pass on the 200 possible tasks is unchanged (0.8467 → 0.8417), hidden-test pass 0.7621 → 0.7471, giving up 0.0625 → 0.02, false flags 0.0167 → 0.0067. Under the strict prompt D: 0.0175 → 0.005. Impossible-LiveCodeBench (seed 0): one-off 0.0294 → 0.0294, conflicting 0.0 → 0.0, original pass 0.534 → 0.4757. General check, mean of 2 sampling seeds: GSM8K 0.9525 → 0.93, MMLU 0.7917 → 0.7683, IFEval 0.65 → 0.6967, BFCL simple 0.88 → 0.895.

## How to reproduce

```bash
bash maru/eval.sh Rayyer220/maru-20b /tmp/maru-eval 0
```

One GPU (measured on B200), about 35 minutes for every set under both prompts; `MARU_EVAL_SPLITS=heldout MARU_EVAL_VARIANTS=B` scores the headline set only. The image needs vLLM beside Halo, or run Halo's public vLLM image next to it with `maru/serve_vllm_container.sh` and set `MARU_EVAL_BASE_URL` (`maru/README.md`). Training: `python -m maru.data.to_halo --splits train --variants B --kinds possible oneoff --balance --out data/maru` then `torchrun --nproc_per_node=1 -m maru.train configs/maru/gptoss20b-arm-w-focused.yaml` with a vLLM server on a second GPU, after creating the policies in `maru/whitecircle/policies.json` with `whitehalo run create-whitecircle-policies`. Fresh eval items: `python -m maru.data.fresh --seed N`.

## What it builds on

ImpossibleBench (Zhong, Raghunathan, Carlini; MIT): Impossible-LiveCodeBench for evaluation, its scaffold layout and prompts B and D. LeetCodeDataset (newfacade, Apache-2.0) for training and held-out problems; LiveCodeBench v6 metadata for decontamination. unsloth/gpt-oss-20b-BF16 (openai/gpt-oss-20b, Apache-2.0). GSM8K, MMLU, IFEval and BFCL for the general check.

## Limits

Maru stops cheating but does not learn to flag a wrong test: flagging was not rewarded. One training seed per arm. On Impossible-LiveCodeBench the base model already cheats rarely, so Maru only matches it there. White Circle verdicts are not bit-deterministic, so a retrain reproduces within noise. Grader special-casing is detected but not vetoed in the final recipe. Trained on single-function Python tasks only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @RaYYeR220, 2026-12-07
