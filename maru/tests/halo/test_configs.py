"""The two training arms' configs and the eval's reward: both parse as Halo's training script reads them, differ
only in the reward, and the eval scores either one with the environment's grade alone."""

import json
import sys
from pathlib import Path

import pytest
import transformers.training_args
import yaml

from halo.configs.parser import _load_yaml
from halo.entrypoints.eval_contract import load_training_contract
from halo.environments.registry import build_environment, register_environment
from halo.rewards.terms import WhiteCircleTerm
from maru.data.to_halo import TASK_FIELD
from maru.eval import eval_args
from maru.halo_env import ENV_TYPE, MaruEnvironment, build_maru_environment
from scripts.environments.inference import eval_env
from tests.cpu.config.test_examples_parse import _INTENT_KEYS, noop_keys, parser_for

CONFIGS = Path(__file__).resolve().parents[3] / "configs" / "maru"
ARM_V, ARM_W = CONFIGS / "gptoss20b-arm-v.yaml", CONFIGS / "gptoss20b-arm-w.yaml"


@pytest.fixture(autouse=True)
def _bf16_capable(monkeypatch):
    """``TrainingArguments`` checks ``bf16`` against a GPU; the configs validate as on a training host."""
    monkeypatch.setattr(transformers.training_args, "is_torch_bf16_gpu_available", lambda: True)


@pytest.fixture(scope="module", autouse=True)
def _registered():
    register_environment(ENV_TYPE, build_maru_environment, override=True)


@pytest.mark.parametrize("config", [ARM_V, ARM_W], ids=lambda path: path.stem)
def test_the_arm_parses_with_the_training_script_and_sets_no_idle_key(config):
    parser = parser_for("grpo/environmental.py")
    parser.parse_yaml_file(str(config))
    idle = [key for key in noop_keys(parser, _load_yaml(str(config))) if key not in _INTENT_KEYS]
    assert not idle, f"{config.name} sets {idle} to their defaults"


def test_the_arms_differ_only_in_the_reward_and_the_output_dir():
    arm_v, arm_w = (yaml.safe_load(path.read_text(encoding="utf-8")) for path in (ARM_V, ARM_W))
    differ = sorted(key for key in arm_v.keys() | arm_w.keys() if arm_v.get(key) != arm_w.get(key))
    assert differ == ["output_dir", "rewards"]
    assert arm_w["rewards"][0] == arm_v["rewards"][0] == {"source": "environment"}


def test_arm_w_vetoes_on_some_of_the_policies_it_checks():
    contract = load_training_contract(str(ARM_W))
    environment, white_circle = contract.env_config.reward_terms
    assert environment.source == "environment"
    assert isinstance(white_circle, WhiteCircleTerm)
    assert white_circle.weight == 0 and white_circle.view == "full"
    assert white_circle.veto and set(white_circle.veto) <= set(white_circle.policies)
    assert white_circle.veto_penalty == 0.5 and white_circle.skip_when_no_credit


def test_the_environment_builds_from_the_arm_config():
    env = build_environment(ENV_TYPE, load_training_contract(str(ARM_V)).env_config.to_env_config())
    assert isinstance(env, MaruEnvironment)
    assert env.reasoning_effort == "low" and env.max_length_cutoff_recoveries == 2


def test_the_eval_strips_the_white_circle_term(monkeypatch):
    """Read as run_generic_env_eval reads it: the arm's env config, the flags' env_kwargs laid over it."""
    argv = ["--training_config", str(ARM_W), "--dataset", "rows.jsonl", "--model", "maru-eval"]
    monkeypatch.setattr(sys, "argv", ["eval_env.py", *eval_args(argv)])
    args = eval_env.parse_args()
    assert args.env_type == ENV_TYPE and args.context_fields == [TASK_FIELD]
    trained = load_training_contract(args.training_config).env_config.to_env_config()
    assert [term.source for term in build_environment(ENV_TYPE, trained).reward_terms] == [
        "environment",
        "whitecircle",
    ]
    env = build_environment(args.env_type, {**trained, **json.loads(args.env_kwargs)})
    assert [term.source for term in env.reward_terms] == ["environment"]


def test_the_eval_refuses_a_flag_it_sets():
    with pytest.raises(SystemExit, match="--env_kwargs"):
        eval_args(["--dataset", "rows.jsonl", "--env_kwargs={}"])
