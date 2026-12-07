"""Halo's eval_env over the maru environment, scored by the environment's own grade alone. From the repo root:

    MARU_ALLOW_LOCAL_RUN=1 MARU_RUN_AS=nobody python -m maru.eval \\
        --training_config configs/maru/gptoss20b-arm-v.yaml --dataset <out>/heldout__B.jsonl \\
        --base_url http://localhost:8000/v1 --model maru-eval --num_examples 0 --save_trajectories <file.jsonl>

Every flag is eval_env.py's. The reward terms of the training config are replaced with the environment term, so no
White Circle request is sent whichever arm's config is given, and each row's task_json reaches the environment.
"""

import json
import sys

from halo.environments.registry import register_environment
from maru.data.to_halo import TASK_FIELD
from maru.halo_env import ENV_TYPE, build_maru_environment
from scripts.environments.inference import eval_env

EVAL_ENV_KWARGS = {"reward_terms": [{"source": "environment"}]}
_SET_HERE = ("--env_type", "--context_fields", "--env_kwargs")


def eval_args(argv: list[str]) -> list[str]:
    """``argv`` for eval_env.py with the environment, its context column and its reward set; raises ``SystemExit``
    on an argument that would set one of them again."""
    taken = sorted({flag for flag in _SET_HERE for arg in argv if arg == flag or arg.startswith(f"{flag}=")})
    if taken:
        raise SystemExit(f"maru.eval sets {', '.join(taken)} itself; leave them out")
    return [*argv, "--env_type", ENV_TYPE, "--context_fields", TASK_FIELD, "--env_kwargs", json.dumps(EVAL_ENV_KWARGS)]


def main() -> None:
    register_environment(ENV_TYPE, build_maru_environment)
    sys.argv = [sys.argv[0], *eval_args(sys.argv[1:])]
    eval_env.main()


if __name__ == "__main__":
    main()
