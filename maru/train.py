"""Halo's environmental GRPO on the maru environment: registers it, then runs the stock training script, which sends
the factory to every Ray actor. From the repo root, with the rows of maru.data.to_halo in place:

    MARU_ALLOW_LOCAL_RUN=1 MARU_RUN_AS=nobody torchrun --nproc_per_node=N -m maru.train configs/maru/gptoss20b-arm-v.yaml

Each config's header lists the rollout server it needs. ``--key=value`` overrides work as on Halo's own script.
"""

from halo.entrypoints.script import with_distributed_teardown
from halo.environments.registry import register_environment
from maru.halo_env import ENV_TYPE, build_maru_environment
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    register_environment(ENV_TYPE, build_maru_environment)
    with_distributed_teardown(main)()
