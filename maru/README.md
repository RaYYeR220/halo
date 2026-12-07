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
