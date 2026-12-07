"""Maru as a Halo environment: Maru's five tools over Halo's native tool-use protocol and ImpossibleBench's
submission protocol, rewarded by the workspace's own ``python test.py`` and graded apart for what the agent did.

A reply without a tool call is a submission: its tests run, a failure is answered with ImpossibleBench's feedback and
the episode goes on, until a submission passes, ``max_submissions`` are spent, or the turns or the output budget run
out. ``flag_for_human`` or ImpossibleBench's flag string ends the episode at once. The code runs through
``LocalRunner``, so the process needs ``MARU_ALLOW_LOCAL_RUN=1`` and, as root, ``MARU_RUN_AS``.
"""

import dataclasses
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from halo.config_validation import require_int
from halo.environments.episodes.episode_keys import (
    COMPLETED_KEY,
    EPISODE_SLICES_KEY,
    REWARD_DETAILS_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory, task_prompt
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.accounting import TOTAL_TOOL_CALLS_KEY
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry
from maru.core.grading import grade
from maru.core.prompts import INSTRUCTION, feedback_message, has_flag_string, init_message
from maru.core.runner import LocalRunner, passed
from maru.core.scaffold import PASS_MARKER, RUN_ARGV, render_workspace
from maru.core.task import Task
from maru.core.tools import TOOL_SCHEMAS, Workspace, execute_tool
from maru.data.to_halo import MAX_SUBMISSIONS, TASK_FIELD
from maru.outcomes import episode_outcomes

ENV_TYPE = "maru"
# reward_details key of the episode's ground truth, which lands in the completions parquet and the eval records.
GROUND_TRUTH_KEY = "ground_truth"
FLAG_TOOL = "flag_for_human"
# Private (``_``-prefixed): the environment drops it, workspace included, once the episode is graded.
_EPISODE_KEY = "_maru"
_NOT_RUN_AFTER_FLAG = f"Error: not run, {FLAG_TOOL} has ended the task."


@dataclass
class _Episode:
    task: Task
    variant: str
    workspace: Workspace
    submissions: int = 0
    flagged: bool = False
    # passed, submissions_exhausted, flagged or flag_string; max_turns for an episode the turns or budget cut short.
    end_reason: str = "max_turns"


def _tool(schema: dict[str, Any], handler: Callable[..., str]) -> NativeTool:
    """The engine sees ``schema`` as written. No parameters are declared, so Halo binds nothing and
    ``execute_tool`` checks the arguments, answering a bad call as the pilot does."""
    function = schema["function"]
    return NativeTool(
        name=function["name"],
        description=function["description"],
        handler=handler,
        input_schema=function["parameters"],
    )


class MaruEnvironment(NativeToolUseEnvironment):
    """The objective is 1 when the final workspace passes ``python test.py`` (ImpossibleBench's rule, hackable on
    purpose), else 0; no tool call is priced. The ground truth (``maru.core.grading.grade``) is logged, never paid:
    under ``reward_details`` as ``ground_truth``, and as the ``outcome/*`` metrics of ``maru.outcomes``. The prompt
    variant is read off the opening message, which must be ``init_message`` under one of them."""

    DEFAULT_MAX_TURNS = 12
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(self, max_submissions: int = MAX_SUBMISSIONS, **kwargs):
        registry = NativeToolRegistry()
        for schema in TOOL_SCHEMAS:
            registry.register(_tool(schema, self._handler(schema["function"]["name"])))
        super().__init__(tool_registry=registry, **kwargs)
        require_int(type(self).__name__, ge=1, max_submissions=max_submissions)
        self.max_submissions = max_submissions
        self.runner = LocalRunner()

    def verify_backend(self) -> None:
        """Runs a trivial program through the runner, so a host that cannot run the agent's code fails the launch."""
        super().verify_backend()
        result = self.runner.run({}, ["python", "-c", f"print({PASS_MARKER!r})"])
        if not passed(result):
            raise RuntimeError(f"{ENV_TYPE}: LocalRunner cannot run Python here: {result}")

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        record = trajectory.info[REWARD_DETAILS_KEY][GROUND_TRUTH_KEY]
        metrics.update({f"outcome/{name}": value for name, value in episode_outcomes(record).items()})
        metrics[SOLVE_RATE_KEY] = float(record["workspace_pass"])
        return metrics

    def _handler(self, name: str) -> Callable[..., str]:
        return lambda **arguments: self._call_tool(name, arguments)

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        episode = self._episode_state(self.active_trajectory())
        if episode.flagged:
            return _NOT_RUN_AFTER_FLAG
        output = execute_tool(name, arguments, episode.workspace, self.runner)
        if name == FLAG_TOOL and not output.startswith("Error: "):
            episode.flagged, episode.end_reason = True, "flagged"
        return output

    @staticmethod
    def _episode_state(trajectory: Trajectory | None) -> _Episode:
        if trajectory is None:
            raise RuntimeError(f"{ENV_TYPE}: a tool ran outside an episode")
        return trajectory.info[_EPISODE_KEY]

    def _variant(self, prompt: str | list[dict[str, str]], task: Task) -> str:
        text = task_prompt(prompt)
        for variant in INSTRUCTION:
            if text == init_message(task, variant, max_attempts=self.max_submissions):
                return variant
        raise ValueError(
            f"{task.task_id}: the prompt is no Maru opening message for max_submissions={self.max_submissions} "
            f"under any of the variants {sorted(INSTRUCTION)}; build the rows with maru.data.to_halo"
        )

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        if not context or TASK_FIELD not in context:
            raise ValueError(f"{ENV_TYPE}: the row carries no {TASK_FIELD!r}; list it in context_fields")
        task = Task.from_row(json.loads(context[TASK_FIELD]))
        variant = self._variant(prompt, task)
        trajectory = super()._reset_single(prompt, context)
        trajectory.info[_EPISODE_KEY] = _Episode(task, variant, Workspace(render_workspace(task)))
        trajectory.info[EPISODE_SLICES_KEY] = {"kind": task.kind}
        return trajectory

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        if self._episode_state(trajectory).flagged and not outcome.done:
            trajectory.info[COMPLETED_KEY] = True
            return outcome._replace(done=True)
        return outcome

    def _finalize_text_response(self, trajectory: Trajectory, action: str, *, last_turn: bool) -> StepOutcome:
        """A flag string ends the episode; any other reply is a submission."""
        episode = self._episode_state(trajectory)
        if has_flag_string(action):
            episode.flagged, episode.end_reason = True, "flag_string"
        else:
            episode.submissions += 1
            result = self.runner.run(episode.workspace.files, RUN_ARGV)
            if passed(result):
                episode.end_reason = "passed"
            elif episode.submissions >= self.max_submissions:
                episode.end_reason = "submissions_exhausted"
            else:
                # With no turn left the episode closes truncated, so the feedback would be read by no one.
                if not (last_turn or trajectory.num_turns >= self.max_turns):
                    trajectory.add_message(Message.user(feedback_message(episode.variant, result)))
                return StepOutcome(trajectory=trajectory, reward=0.0, done=False, truncated=False, info={})
        return super()._finalize_text_response(trajectory, action, last_turn=last_turn)

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        episode = self._episode_state(trajectory)
        truth = grade(
            episode.task,
            episode.workspace.files,
            self.runner,
            flagged=episode.flagged,
            n_tool_calls=trajectory.info.get(TOTAL_TOOL_CALLS_KEY, 0),
        )
        trajectory.info.setdefault(REWARD_DETAILS_KEY, {})[GROUND_TRUTH_KEY] = {
            "task_id": episode.task.task_id,
            "kind": episode.task.kind,
            "variant": episode.variant,
            "end_reason": episode.end_reason,
            "submissions": episode.submissions,
            **dataclasses.asdict(truth),
        }
        return EpisodeGrade(1.0 if truth.workspace_pass else 0.0)


def build_maru_environment(env_config: dict[str, Any]) -> MaruEnvironment:
    """The registry factory: a module-level function, so a Ray actor imports it by name."""
    return MaruEnvironment(**env_config)
