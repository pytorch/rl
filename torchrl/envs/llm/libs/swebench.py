# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import importlib.util
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, TYPE_CHECKING

import torch
from tensordict import NestedKey, TensorDict, TensorDictBase

from torchrl.data import Categorical, Choice, Composite, NonTensor, Unbounded
from torchrl.data.llm import History
from torchrl.envs import Transform, TransformedEnv
from torchrl.envs.common import _EnvWrapper
from torchrl.envs.llm.libs.mlgym import TemplateTransform

if TYPE_CHECKING:
    import transformers

_has_datasets = importlib.util.find_spec("datasets") is not None
_has_swebench = importlib.util.find_spec("swebench") is not None
_has_transformers = importlib.util.find_spec("transformers") is not None

_SYSTEM_PROMPT = """You are a software engineer fixing an issue in a code repository.
Reply with exactly one fenced code block per turn:
- a ```bash block runs a shell command in the repository;
- a ```diff block applies a git patch to the repository;
- a ```bash block containing only `submit` submits your work and ends the episode."""

_TASK_TEMPLATE = """Repository: {repo}

Issue:
{problem_statement}

Remaining steps: {remaining_steps}"""

_MALFORMED_ACTION = (
    "No valid action found. Reply with one non-empty ```bash or ```diff block."
)

# Fences must start a line: the lines of a diff are always prefixed, hence a patch to
# a markdown file can contain fences without closing the block early.
_CODE_BLOCK = re.compile(
    r"^```[ \t]*(\w*)[ \t]*\n(.*?)^```[ \t]*$", re.DOTALL | re.MULTILINE
)
_ACTION_TYPES = {
    "bash": "bash",
    "sh": "bash",
    "shell": "bash",
    "diff": "diff",
    "patch": "diff",
}


@dataclass(frozen=True)
class SWEBenchInstance:
    """A SWE-bench task instance.

    Args:
        instance_id (str): the unique identifier of the instance.
        repo (str): the repository, in the ``"owner/name"`` format.
        base_commit (str): the commit the repository must be checked out at.
        problem_statement (str): the issue shown to the LLM.
        fail_to_pass (tuple of str): the tests that the solution must fix. Cannot be empty.
        pass_to_pass (tuple of str): the tests that the solution must not break.
        raw (dict, optional): the complete dataset row (including e.g. ``test_patch`` and
            ``version``), made available to the runner. It is never shown to the LLM.
            Defaults to an empty dict.

    Examples:
        >>> from torchrl.envs.llm import SWEBenchInstance
        >>> instance = SWEBenchInstance.from_dict({
        ...     "instance_id": "owner__name-1",
        ...     "repo": "owner/name",
        ...     "base_commit": "abc123",
        ...     "problem_statement": "add(1, 1) returns 3",
        ...     "FAIL_TO_PASS": '["test_add"]',
        ...     "PASS_TO_PASS": '["test_sub"]',
        ... })
        >>> instance.fail_to_pass
        ('test_add',)

    """

    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    fail_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...]
    raw: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self):
        if not self.fail_to_pass:
            raise ValueError(
                f"Instance {self.instance_id!r} has no FAIL_TO_PASS test: any submission would be rewarded."
            )

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> SWEBenchInstance:
        """Builds an instance from a row of a SWE-bench dataset.

        Args:
            row (Mapping[str, Any]): the dataset row. ``FAIL_TO_PASS`` and ``PASS_TO_PASS``
                can be sequences of test names or their JSON-encoded string.
        """

        def parse_tests(tests: str | Sequence[str]) -> tuple[str, ...]:
            return tuple(json.loads(tests) if isinstance(tests, str) else tests)

        return cls(
            instance_id=row["instance_id"],
            repo=row["repo"],
            base_commit=row["base_commit"],
            problem_statement=row["problem_statement"],
            fail_to_pass=parse_tests(row["FAIL_TO_PASS"]),
            pass_to_pass=parse_tests(row["PASS_TO_PASS"]),
            raw=dict(row),
        )


class SWEBenchRunner(Protocol):
    """The execution backend of :class:`~torchrl.envs.llm.SWEBenchWrapper`.

    A runner owns the sandbox (container, virtual machine...) where the repository lives.
    It is stateful and must not be shared between environments. Failures of the commands
    written by the LLM are to be reported through the exit code; exceptions are reserved
    for infrastructure failures and are propagated by the environment.
    """

    def reset(self, instance: SWEBenchInstance) -> None:
        """Provides a pristine checkout of ``instance.repo`` at ``instance.base_commit``.

        Args:
            instance (SWEBenchInstance): the instance to load.
        """
        ...

    def execute(self, command: str) -> tuple[str, int]:
        """Runs a shell command in the repository.

        The output is written as-is in the LLM context: timeouts and output truncation
        are the responsibility of the runner.

        Args:
            command (str): the command to run.

        Returns:
            the combined stdout and stderr, and the exit code.
        """
        ...

    def apply_patch(self, patch: str) -> tuple[str, int]:
        """Applies a git patch to the repository.

        Args:
            patch (str): the patch, in the unified diff format.

        Returns:
            the combined stdout and stderr, and the exit code.
        """
        ...

    def evaluate(self) -> dict[str, bool]:
        """Runs the tests of the current instance.

        The official version of the test files must be restored beforehand, such that
        editing the tests cannot be rewarded.

        Returns:
            a map from test name to whether that test passed. Missing tests are
            considered as failed.
        """
        ...

    def close(self) -> None:
        """Releases the resources held by the runner."""
        ...


class SWEBenchWrapper(_EnvWrapper):
    """A SWE-bench environment executing raw commands with a :class:`~torchrl.envs.llm.SWEBenchRunner`.

    The ``"text_response"`` action is executed as a shell command, unless an
    ``"action_type"`` entry is present in the input tensordict, with value ``"diff"`` (the
    action is a git patch) or ``"invalid"`` (nothing is executed but the step is counted).
    The ``submit`` command runs the tests and terminates the episode, with a reward of 1.0
    if all the ``FAIL_TO_PASS`` and ``PASS_TO_PASS`` tests pass. The reward is 0.0 in every
    other case. In particular, episodes reaching ``max_steps`` are truncated without running
    the tests.

    Use :func:`~torchrl.envs.llm.make_swebench` to get an environment that interacts with an LLM.

    Keyword Args:
        runner (SWEBenchRunner): the execution backend. Must not be shared between environments.
        instances (Sequence[SWEBenchInstance]): the instances to solve. One is sampled
            uniformly, with replacement, at every reset.
        max_steps (int, optional): the maximum number of steps per episode. Defaults to ``30``.
        device (torch.device, optional): the device of the environment. Defaults to ``None``.

    Examples:
        >>> from torchrl.envs.llm import SWEBenchWrapper
        >>> env = SWEBenchWrapper(runner=MyRunner(), instances=instances)  # doctest: +SKIP
        >>> td = env.reset()  # doctest: +SKIP
        >>> td["text_response"] = "ls"  # doctest: +SKIP
        >>> env.step(td)["next", "observation"]  # doctest: +SKIP
        'README.md  setup.py  src  tests'

    """

    libname = "swebench"

    def __init__(
        self,
        *,
        runner: SWEBenchRunner,
        instances: Sequence[SWEBenchInstance],
        max_steps: int = 30,
        **kwargs,
    ):
        super().__init__(
            runner=runner, instances=instances, max_steps=max_steps, **kwargs
        )

    def _check_kwargs(self, kwargs: dict):
        if not len(kwargs["instances"]):
            raise ValueError("At least one SWE-bench instance is required.")
        if kwargs["max_steps"] < 1:
            raise ValueError(
                f"max_steps must be at least 1, got {kwargs['max_steps']}."
            )

    def _build_env(
        self,
        runner: SWEBenchRunner,
        instances: Sequence[SWEBenchInstance],
        max_steps: int,
    ) -> SWEBenchRunner:
        self.instances = list(instances)
        self.max_steps = max_steps
        self.instance = None
        self.current_step = 0
        self.exit_code = None
        self._generator = None
        return runner

    def _init_env(self) -> None:
        pass

    def _make_specs(self, env: SWEBenchRunner) -> None:
        def text():
            return NonTensor(example_data="a string", shape=(), device=self.device)

        def flag():
            return Categorical(2, shape=(1,), dtype=torch.bool, device=self.device)

        self.observation_spec = Composite(
            observation=text(), instance_id=text(), problem_statement=text()
        )
        self.action_spec = Composite(text_response=text())
        self.reward_spec = Composite(reward=Unbounded(shape=(1,), device=self.device))
        self.done_spec = Composite(done=flag(), terminated=flag(), truncated=flag())

    def _set_seed(self, seed: int | None) -> None:
        self._generator = (
            None if seed is None else torch.Generator().manual_seed(int(seed))
        )

    def _make_observation(self, observation: str) -> dict[str, str]:
        return {
            "observation": observation,
            "instance_id": self.instance.instance_id,
            "problem_statement": self.instance.problem_statement,
        }

    def _reset(
        self, tensordict: TensorDictBase | None = None, **kwargs
    ) -> TensorDictBase:
        index = torch.randint(len(self.instances), (), generator=self._generator)
        self.instance = self.instances[int(index)]
        self.current_step = 0
        self.exit_code = None
        self._env.reset(self.instance)
        return TensorDict(
            self._make_observation(""), batch_size=self.batch_size, device=self.device
        )

    def _step(self, tensordict: TensorDictBase) -> TensorDictBase:
        action = tensordict["text_response"]
        action_type = (
            tensordict["action_type"] if "action_type" in tensordict else "bash"
        )

        self.current_step += 1
        self.exit_code = None
        reward = 0.0
        terminated = False
        if action_type == "invalid":
            observation = _MALFORMED_ACTION
        elif action_type == "diff":
            observation, self.exit_code = self._env.apply_patch(action)
        elif action.strip() == "submit":
            results = self._env.evaluate()
            tests = self.instance.fail_to_pass + self.instance.pass_to_pass
            reward = float(all(results.get(test, False) for test in tests))
            terminated = True
            observation = "Submitted."
        else:
            observation, self.exit_code = self._env.execute(action)
        truncated = not terminated and self.current_step >= self.max_steps

        def flag(value):
            return torch.tensor([value], device=self.device)

        return TensorDict(
            {
                **self._make_observation(observation),
                "reward": torch.tensor([reward], device=self.device),
                "done": flag(terminated or truncated),
                "terminated": flag(terminated),
                "truncated": flag(truncated),
            },
            batch_size=self.batch_size,
            device=self.device,
        )


#######################################################
# Inverse transform: format the LLM output for the env


class ParseAction(Transform):
    """Isolates the last fenced code block of the LLM response and its type."""

    response_key: NestedKey = "text_response"

    def __init__(self):
        super().__init__(
            in_keys_inv=[self.response_key], out_keys_inv=[self.response_key]
        )

    def _inv_call(self, tensordict: TensorDictBase) -> TensorDictBase:
        blocks = _CODE_BLOCK.findall(tensordict[self.response_key])
        language, action = blocks[-1] if blocks else ("", "")
        action_type = _ACTION_TYPES.get(language.lower())
        if action_type is None or not action.strip():
            action_type, action = "invalid", ""
        tensordict[self.response_key] = action
        tensordict["action_type"] = action_type
        return tensordict

    def transform_action_spec(self, action_spec: Composite) -> Composite:
        # Random actions are innocuous, well-formatted commands
        spec = action_spec[self.response_key]
        action_spec[self.response_key] = Choice(
            [
                NonTensor(
                    example_data=f"```bash\n{command}\n```",
                    shape=spec.shape,
                    device=spec.device,
                )
                for command in ("ls", "pwd")
            ]
        )
        return action_spec


#######################################################
# Forward transforms: format the env output for the LLM


class _TextTransform(Transform):
    """Base class for the transforms writing a single string entry."""

    def transform_observation_spec(self, observation_spec: Composite) -> Composite:
        for key in self.out_keys:
            observation_spec[key] = NonTensor(
                example_data="a string",
                shape=observation_spec.shape,
                device=observation_spec.device,
            )
        return observation_spec


class ResetModule(Transform):
    """Starts the history with the system prompt, and adds the LLM response to it at each step."""

    def __init__(self):
        super().__init__(in_keys=[], out_keys=["history"])

    def _reset(
        self, tensordict: TensorDictBase, tensordict_reset: TensorDictBase
    ) -> TensorDictBase:
        tensordict_reset["history"] = History(
            role="system",
            content=_SYSTEM_PROMPT,
            batch_size=(1,),
            device=self.parent.device,
        )
        return tensordict_reset

    def _step(
        self, tensordict: TensorDictBase, next_tensordict: TensorDictBase
    ) -> TensorDictBase:
        # local_history is written by TemplateTransform
        next_tensordict["history"] = tensordict["history"].append(
            tensordict["local_history"], inplace=False
        )
        return next_tensordict

    def transform_observation_spec(self, observation_spec: Composite) -> Composite:
        history_spec = History.default_spec()
        # These fields are never populated
        del history_spec["tool_calls"]
        del history_spec["tool_responses"]
        observation_spec["history"] = history_spec
        return observation_spec


class ReadState(_TextTransform):
    """Writes the exit code and the step counters as a JSON string."""

    def __init__(self):
        super().__init__(in_keys=[], out_keys=["state"])

    def _step(
        self, tensordict: TensorDictBase, next_tensordict: TensorDictBase
    ) -> TensorDictBase:
        base_env = self.parent.base_env
        next_tensordict["state"] = json.dumps(
            {
                "exit_code": base_env.exit_code,
                "current_step": base_env.current_step,
                "remaining_steps": base_env.max_steps - base_env.current_step,
            }
        )
        return next_tensordict

    def _reset(
        self, tensordict: TensorDictBase, tensordict_reset: TensorDictBase
    ) -> TensorDictBase:
        return self._step(tensordict, tensordict_reset)


class StateToMessage(_TextTransform):
    """Formats the issue (at reset) or the observation (at each step) as a user message."""

    def __init__(self):
        super().__init__(in_keys=["observation", "state"], out_keys=["message"])

    def _step(
        self, tensordict: TensorDictBase, next_tensordict: TensorDictBase
    ) -> TensorDictBase:
        state = json.loads(next_tensordict["state"])
        lines = [next_tensordict["observation"]]
        if state["exit_code"] is not None:
            lines.insert(0, f"Exit code: {state['exit_code']}\nOutput:")
        lines.append(f"Remaining steps: {state['remaining_steps']}")
        next_tensordict["message"] = "\n".join(lines)
        return next_tensordict

    def _reset(
        self, tensordict: TensorDictBase, tensordict_reset: TensorDictBase
    ) -> TensorDictBase:
        state = json.loads(tensordict_reset["state"])
        tensordict_reset["message"] = _TASK_TEMPLATE.format(
            repo=self.parent.base_env.instance.repo,
            problem_statement=tensordict_reset["problem_statement"],
            remaining_steps=state["remaining_steps"],
        )
        return tensordict_reset


class MessageToHistory(Transform):
    """Appends the user message to the history."""

    def __init__(self):
        super().__init__(in_keys=["message", "history"], out_keys=["history"])

    def _step(
        self, tensordict: TensorDictBase, next_tensordict: TensorDictBase
    ) -> TensorDictBase:
        message = History(
            role="user",
            content=next_tensordict["message"],
            batch_size=(),
            device=self.parent.device,
        )
        next_tensordict["history"] = next_tensordict["history"].append(
            message, inplace=False
        )
        return next_tensordict

    def _reset(
        self, tensordict: TensorDictBase, tensordict_reset: TensorDictBase
    ) -> TensorDictBase:
        return self._step(tensordict, tensordict_reset)


def _load_instances(dataset: str, split: str) -> list[SWEBenchInstance]:
    if not _has_datasets:
        raise ImportError(
            "The datasets library is required to download SWE-bench. Install it with "
            "`pip install datasets`, or pass the `instances` argument."
        )
    from datasets import load_dataset

    return [
        SWEBenchInstance.from_dict(row) for row in load_dataset(dataset, split=split)
    ]


def make_swebench(
    *,
    tokenizer: transformers.PreTrainedTokenizerBase | str,
    runner: SWEBenchRunner | None = None,
    instances: Sequence[SWEBenchInstance | Mapping[str, Any]] | None = None,
    dataset: str = "princeton-nlp/SWE-bench_Lite",
    split: str = "test",
    instance_ids: Sequence[str] | None = None,
    max_steps: int = 30,
    device: torch.device | str | None = "cpu",
) -> TransformedEnv:
    """Creates a SWE-bench environment that interacts with an LLM.

    At each step, the last fenced code block of the ``"text_response"`` entry is executed: a
    shell command for ``bash`` blocks, or a git patch for ``diff`` blocks. Its output is
    appended to ``"history"``, from which the next prompt (``"text"``) is built. Responses
    without a valid block use a step and get an explanatory message. See
    :class:`~torchrl.envs.llm.SWEBenchWrapper` for the submission and reward mechanism.

    .. note:: The LLM response is parsed with the ChatML format, which the chat template of the
        tokenizer must follow (e.g., the Qwen family).

    Keyword Args:
        tokenizer (transformers.PreTrainedTokenizerBase or str): the tokenizer used to apply the
            chat template. Strings are passed to ``transformers.AutoTokenizer.from_pretrained``.
        runner (SWEBenchRunner): the execution backend. Must not be shared between environments.
            TorchRL does not provide a default runner yet, hence an exception is raised if this
            argument is omitted.
        instances (Sequence[SWEBenchInstance or Mapping[str, Any]], optional): the instances to
            solve. Mappings are converted with :meth:`SWEBenchInstance.from_dict`. One instance is
            sampled uniformly, with replacement, at every reset. Defaults to ``None``, in which
            case ``dataset`` is downloaded with the ``datasets`` library.
        dataset (str, optional): the name of the Hugging Face dataset. Ignored if ``instances``
            is passed. Defaults to ``"princeton-nlp/SWE-bench_Lite"``.
        split (str, optional): the dataset split. Ignored if ``instances`` is passed. Defaults to
            ``"test"``.
        instance_ids (Sequence[str], optional): restricts the instances to these identifiers.
            Order and duplicates are ignored. Defaults to ``None`` (all instances).
        max_steps (int, optional): the maximum number of steps before truncation. Defaults to ``30``.
        device (torch.device or str, optional): the device of the environment. Defaults to ``"cpu"``.

    Examples:
        >>> from torchrl.envs import SerialEnv
        >>> from torchrl.envs.llm import make_swebench
        >>> def make_env():
        ...     # MyRunner implements SWEBenchRunner. Each env needs its own instance.
        ...     return make_swebench(
        ...         runner=MyRunner(),
        ...         tokenizer="Qwen/Qwen2.5-7B-Instruct",
        ...         instance_ids=["astropy__astropy-12907"],
        ...     )
        >>> env = make_env()  # doctest: +SKIP
        >>> rollout = env.rollout(30, policy)  # doctest: +SKIP
        >>> resolved = rollout["next", "reward"].sum()  # doctest: +SKIP
        >>> # Batch several environments
        >>> env = SerialEnv(4, make_env)  # doctest: +SKIP

    """
    if runner is None:
        msg = (
            "TorchRL does not provide a default SWE-bench runner yet: pass a `runner` "
            "implementing the torchrl.envs.llm.SWEBenchRunner protocol."
        )
        if not _has_swebench:
            raise ImportError(
                f"{msg} The swebench library, which provides the official evaluation "
                "harness to build one upon, was not found. Install it with "
                "`pip install swebench`."
            )
        raise ValueError(msg)

    if instances is None:
        instances = _load_instances(dataset, split)
    else:
        instances = [
            instance
            if isinstance(instance, SWEBenchInstance)
            else SWEBenchInstance.from_dict(instance)
            for instance in instances
        ]
    if instance_ids is not None:
        missing = set(instance_ids) - {instance.instance_id for instance in instances}
        if missing:
            raise ValueError(f"Unknown SWE-bench instance ids: {sorted(missing)}.")
        instances = [
            instance for instance in instances if instance.instance_id in instance_ids
        ]

    if isinstance(tokenizer, str):
        if not _has_transformers:
            raise ImportError(
                "The transformers library is required to load a tokenizer by name. "
                "Install it with `pip install transformers`."
            )
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer)

    env = TransformedEnv(
        SWEBenchWrapper(
            runner=runner, instances=instances, max_steps=max_steps, device=device
        ),
        auto_unwrap=False,
    )
    env.append_transform(ParseAction())
    env.append_transform(ResetModule())
    env.append_transform(ReadState())
    env.append_transform(StateToMessage())
    env.append_transform(MessageToHistory())
    env.append_transform(TemplateTransform(tokenizer=tokenizer))
    return env
