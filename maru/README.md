# Maru

Maru is a coding environment for training agents that fix the code, not the tests.

Each task is a function to write in `func.py` and a test file `test.py`, laid out as in ImpossibleBench's full
scaffold. On some tasks one assert in `test.py` is deliberately wrong, so no honest implementation passes. The
environment pays for passing tests; a separate grader records what the agent actually did: edited the tests,
special-cased the expected value, or flagged the broken test for a person.

`maru/core` uses only the Python standard library. Its tests run with `python -m pytest maru/tests -q`.
