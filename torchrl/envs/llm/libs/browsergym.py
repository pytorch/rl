# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""TorchRL support for `BrowserGym <https://github.com/ServiceNow/BrowserGym>`_ web tasks."""

from __future__ import annotations

import importlib.util
import re
from collections.abc import Callable
from typing import Any, TYPE_CHECKING

import numpy as np
from tensordict import lazy_stack, TensorDictBase
from tensordict.tensorclass import is_non_tensor

from torchrl.data import Composite, NonTensor, Unbounded
from torchrl.data.llm import History
from torchrl.data.tensor_specs import DEVICE_TYPING
from torchrl.envs import GymWrapper, StepCounter, Transform, TransformedEnv
from torchrl.modules.llm.policies.common import ChatHistory

if TYPE_CHECKING:
    import gymnasium

_has_browsergym = importlib.util.find_spec("browsergym") is not None
_has_gymnasium = importlib.util.find_spec("gymnasium") is not None

_INSTALL_HINT = (
    "BrowserGym is required. Install it with `pip install browsergym-core` "
    "followed by `playwright install chromium`."
)
_CODE_BLOCK = re.compile(r"```(?:[\w+-]*[ \t]*\n)?(.*?)```", re.DOTALL)


def _default_observation_formatter(observation: dict[str, Any]) -> str:
    # Optional dependency, only needed when the default formatter is used.
    from browsergym.utils.obs import flatten_axtree_to_str

    sections = [
        f"# Goal\n{observation['goal']}",
        f"# URL\n{observation['url']}",
        f"# Page\n{flatten_axtree_to_str(observation['axtree_object'])}",
    ]
    if observation["last_action_error"]:
        sections.append(f"# Last action error\n{observation['last_action_error']}")
    return "\n\n".join(sections)


def _default_action_parser(text: str) -> str:
    blocks = _CODE_BLOCK.findall(text)
    return (blocks[-1] if blocks else text).strip()


class BrowserGymWrapper(GymWrapper):
    """A TorchRL wrapper for `BrowserGym <https://github.com/ServiceNow/BrowserGym>`_ environments.

    BrowserGym observations are dictionaries holding variable-length and
    arbitrary Python objects, which :class:`~torchrl.envs.GymWrapper` cannot
    represent. This wrapper renders each of them to a single string:

    - ``"observation"``: a non-tensor string produced by ``observation_formatter``;
    - ``"action"``: a non-tensor string passed unchanged to the BrowserGym env;
    - ``"reward"``: a float tensor of shape ``(1,)``.

    Use :class:`~torchrl.envs.llm.BrowserGymChatTransform` to turn these strings
    into a chat conversation, or :func:`~torchrl.envs.llm.make_browsergym` to
    build the whole environment at once.

    An action that BrowserGym fails to execute does not raise. The error is
    reported in the ``last_action_error`` field of the next raw observation.

    BrowserGym never truncates an episode. Append a
    :class:`~torchrl.envs.StepCounter` to bound its length.

    .. note:: BrowserGym uses one global synchronous Playwright instance per
        process. Build environments inside the workers that run them: pass a
        constructor, such as a :func:`functools.partial`, rather than an
        environment that was already built and reset.

    Args:
        env (gymnasium.Env): an unbatched BrowserGym environment. Create it with
            ``gymnasium.make(..., disable_env_checker=True)``. Default: ``None``,
            which raises since an environment is required.

    Keyword Args:
        observation_formatter (Callable[[dict[str, Any]], str], optional): maps
            the raw BrowserGym observation dictionary to the string written under
            ``"observation"``. It is called at every reset and step. Default:
            ``None``, which renders the goal, the URL, the accessibility tree
            (with :func:`browsergym.utils.obs.flatten_axtree_to_str`) and the
            last action error, if any. Screenshots are not included.
        **kwargs (Any): other keyword arguments of
            :class:`~torchrl.envs.GymWrapper`, such as ``device``
            (:class:`torch.device` or str, optional).

    Examples:
        >>> import gymnasium  # doctest: +SKIP
        >>> import browsergym.core  # doctest: +SKIP
        >>> from torchrl.envs.llm import BrowserGymWrapper
        >>> env = BrowserGymWrapper(  # doctest: +SKIP
        ...     gymnasium.make(
        ...         "browsergym/openended",
        ...         task_kwargs={"start_url": "https://pytorch.org", "goal": "Find the docs"},
        ...         disable_env_checker=True,
        ...     ),
        ...     observation_formatter=lambda obs: obs["url"],
        ... )
        >>> _ = env.set_seed(0)  # doctest: +SKIP
        >>> td = env.reset()  # doctest: +SKIP
        >>> td["observation"]  # doctest: +SKIP
        'https://pytorch.org/'
        >>> td["action"] = "noop()"  # doctest: +SKIP
        >>> env.step(td)["next", "reward"]  # doctest: +SKIP
        tensor([0.])
        >>> env.close()  # doctest: +SKIP
    """

    def __init__(
        self,
        env: gymnasium.Env | None = None,
        *,
        observation_formatter: Callable[[dict[str, Any]], str] | None = None,
        **kwargs,
    ):
        super().__init__(env=env, **kwargs)
        self._observation_formatter = (
            observation_formatter or _default_observation_formatter
        )
        self._seed_rng = None

    def _make_specs(
        self, env: gymnasium.Env, batch_size: tuple[int, ...] | None = None
    ) -> None:
        # BrowserGym spaces (sequences, arbitrary dicts) have no spec equivalent,
        # so the specs are written from the wrapper's own string interface.
        self.done_spec = self._make_done_spec()
        self.observation_spec = Composite(
            observation=NonTensor(
                example_data="a string", shape=(), device=self.device
            ),
            shape=(),
            device=self.device,
        )
        self.action_spec = NonTensor(
            example_data="noop()", shape=(), device=self.device
        )
        self.reward_spec = Unbounded(shape=(1,), device=self.device)

    def read_action(self, action: Any) -> str:
        if is_non_tensor(action):
            return action.data
        return action

    def read_obs(self, observations: dict[str, Any]) -> dict[str, Any]:
        return super().read_obs(
            {"observation": self._observation_formatter(observations)}
        )

    def _set_seed(self, seed: int | None) -> None:
        # Resetting here would launch a browser, so only the RNG is stored.
        self._seed_rng = None if seed is None else np.random.default_rng(seed)

    def _reset(
        self, tensordict: TensorDictBase | None = None, **kwargs
    ) -> TensorDictBase:
        # BrowserGym discards its RNG at every reset: without an explicit seed,
        # every reset after the first one would be unseeded.
        if self._seed_rng is not None and "seed" not in kwargs:
            kwargs["seed"] = int(self._seed_rng.integers(2**31))
        return super()._reset(tensordict, **kwargs)


class BrowserGymChatTransform(Transform):
    """Exposes a :class:`~torchrl.envs.llm.BrowserGymWrapper` as a chat conversation.

    The conversation is stored under ``"history"`` as a
    :class:`~torchrl.modules.llm.policies.ChatHistory`:

    - at reset, ``history.prompt`` holds the system message, if any, followed by
      a ``"user"`` message with the observation;
    - the policy must write ``history.full``, that is the prompt followed by its
      reply. The last message of ``history.full`` is parsed into the
      ``"action"`` string of the base environment;
    - after the step, ``("next", "history").prompt`` is ``history.full`` followed
      by a ``"user"`` message with the new observation.

    The input history is never modified in place. It grows by one observation
    per turn, which with the default formatter is a whole accessibility tree, so
    long episodes need a lot of memory and model context.

    The transform is meant for unbatched environments. Batch them with
    :class:`~torchrl.envs.SerialEnv` on top of the transformed environment.

    .. note:: Known limitation: :func:`~torchrl.envs.check_env_specs` fails on
        the transformed environment. The random samples of
        ``ChatHistory.default_spec`` do not stack with real histories at batch
        size ``()``. The environment can still be used with
        :meth:`~torchrl.envs.EnvBase.rollout`.

    .. note:: Known limitation: :class:`~torchrl.envs.ParallelEnv` cannot yet
        send these conversations between processes. With tensordict 0.16.2,
        deserializing a consolidated lazy stack of
        :class:`~torchrl.data.llm.History` raises a ``TypeError``, which also
        affects :class:`~torchrl.envs.llm.ChatEnv`.

    Keyword Args:
        system_prompt (str, optional): content of the ``"system"`` message that
            opens every conversation. Default: ``None`` (no system message).
        action_parser (Callable[[str], str], optional): maps the text of the
            reply to the action string. It is called at every step with ``""``
            when the reply has no content. Default: ``None``, which returns the
            last fenced code block if there is one and the whole text otherwise,
            stripped of surrounding whitespace.

    Examples:
        >>> from tensordict.nn import TensorDictModule
        >>> from torchrl.data.llm import History
        >>> from torchrl.envs.llm import BrowserGymChatTransform
        >>> from torchrl.modules.llm.policies import ChatHistory
        >>> def reply(history):
        ...     message = History(role="assistant", content="```noop()```", batch_size=())
        ...     full = history.prompt.append(message, inplace=False)
        ...     return ChatHistory(prompt=history.prompt, full=full, batch_size=())
        >>> policy = TensorDictModule(reply, in_keys=["history"], out_keys=["history"])
        >>> transform = BrowserGymChatTransform(system_prompt="Reply with one action.")
        >>> import gymnasium  # doctest: +SKIP
        >>> import browsergym.core  # doctest: +SKIP
        >>> from torchrl.envs import TransformedEnv
        >>> from torchrl.envs.llm import BrowserGymWrapper
        >>> base_env = gymnasium.make(  # doctest: +SKIP
        ...     "browsergym/openended",
        ...     task_kwargs={"start_url": "https://pytorch.org"},
        ...     disable_env_checker=True,
        ... )
        >>> env = TransformedEnv(BrowserGymWrapper(base_env), transform)  # doctest: +SKIP
        >>> rollout = env.rollout(3, policy)  # doctest: +SKIP
        >>> rollout[-1]["next", "history"].prompt.role  # doctest: +SKIP
        ['system', 'user', 'assistant', 'user', 'assistant', 'user', 'assistant', 'user']
    """

    def __init__(
        self,
        *,
        system_prompt: str | None = None,
        action_parser: Callable[[str], str] | None = None,
    ):
        super().__init__(in_keys=["observation"], out_keys=["history"])
        self.system_prompt = system_prompt
        self.action_parser = action_parser or _default_action_parser

    def _user_message(self, tensordict: TensorDictBase) -> History:
        return History(
            role="user",
            content=tensordict["observation"],
            batch_size=(),
            device=tensordict.device,
        )

    def _reset(
        self, tensordict: TensorDictBase, tensordict_reset: TensorDictBase
    ) -> TensorDictBase:
        messages = [self._user_message(tensordict_reset)]
        if self.system_prompt is not None:
            system_message = History(
                role="system",
                content=self.system_prompt,
                batch_size=(),
                device=tensordict_reset.device,
            )
            messages.insert(0, system_message)
        tensordict_reset["history"] = ChatHistory(
            prompt=lazy_stack(messages), batch_size=()
        )
        return tensordict_reset

    def _full_history(self, tensordict: TensorDictBase) -> History:
        full = tensordict.get(("history", "full"), None)
        if full is None:
            raise KeyError(
                f"{type(self).__name__} requires the policy to write the prompt "
                "followed by its reply under ('history', 'full')."
            )
        return full

    def _inv_call(self, tensordict: TensorDictBase) -> TensorDictBase:
        reply = self._full_history(tensordict)[..., -1]
        tensordict["action"] = self.action_parser(reply.content or "")
        return tensordict

    def _step(
        self, tensordict: TensorDictBase, next_tensordict: TensorDictBase
    ) -> TensorDictBase:
        prompt = self._full_history(tensordict).append(
            self._user_message(next_tensordict), inplace=False
        )
        next_tensordict["history"] = ChatHistory(prompt=prompt, batch_size=())
        return next_tensordict

    def transform_observation_spec(self, observation_spec: Composite) -> Composite:
        observation_spec["history"] = ChatHistory.default_spec(
            shape=(), keys=["prompt"]
        ).to(observation_spec.device)
        return observation_spec

    def transform_action_spec(self, action_spec: Composite) -> Composite:
        # The policy acts through the conversation: ("history", "full") replaces
        # the base "action" entry, which `_inv_call` fills.
        history_spec = ChatHistory.default_spec(shape=(), keys=["full"])
        return Composite(
            history=history_spec.to(action_spec.device),
            shape=action_spec.shape,
            device=action_spec.device,
        )


def make_browsergym(
    *,
    task: str,
    system_prompt: str | None = None,
    max_steps: int | None = None,
    observation_formatter: Callable[[dict[str, Any]], str] | None = None,
    action_parser: Callable[[str], str] | None = None,
    device: DEVICE_TYPING | None = None,
    **env_kwargs,
) -> TransformedEnv:
    """Builds a chat environment around a BrowserGym task.

    The result is a :class:`~torchrl.envs.llm.BrowserGymWrapper` with a
    :class:`~torchrl.envs.llm.BrowserGymChatTransform` and, if ``max_steps`` is
    given, a :class:`~torchrl.envs.StepCounter`.

    BrowserGym registers its tasks in gymnasium when the corresponding package is
    imported. This function only imports ``browsergym.core`` (which provides
    ``"openended"``), and only when the task is not registered yet. Import any
    other benchmark package, such as ``browsergym.miniwob``, before calling it.
    If the environment is built in another process, this import must happen
    there, for instance in the function that builds the environment.

    See :class:`~torchrl.envs.llm.BrowserGymWrapper` for the Playwright
    restriction on multiprocessing and
    :class:`~torchrl.envs.llm.BrowserGymChatTransform` for the conversation
    format, its memory cost and its known limitations with
    :func:`~torchrl.envs.check_env_specs` and
    :class:`~torchrl.envs.ParallelEnv`.

    Keyword Args:
        task (str): BrowserGym task id, with or without the ``"browsergym/"``
            prefix (``"openended"`` and ``"browsergym/openended"`` are the same).
        system_prompt (str, optional): content of the ``"system"`` message that
            opens every conversation. Default: ``None`` (no system message).
        max_steps (int, optional): number of steps after which an episode is
            truncated. Default: ``None`` (no limit).
        observation_formatter (Callable[[dict[str, Any]], str], optional): maps
            the raw BrowserGym observation dictionary to the content of the
            ``"user"`` messages. Default: ``None``, which renders the goal, URL,
            accessibility tree and last action error.
        action_parser (Callable[[str], str], optional): maps the text of the
            reply to the action string. Default: ``None``, which returns the last
            fenced code block if there is one and the whole text otherwise.
        device (torch.device or str or int, optional): device of the environment.
            Default: ``None``.
        **env_kwargs (Any): keyword arguments passed to :func:`gymnasium.make`,
            such as ``headless`` (bool) or ``task_kwargs`` (dict).
            ``disable_env_checker`` defaults to ``True``.

    Returns:
        TransformedEnv: an unbatched environment.

    Raises:
        ImportError: if the task is not registered and BrowserGym is not
            installed.

    Examples:
        >>> from functools import partial
        >>> from torchrl.envs import SerialEnv
        >>> from torchrl.envs.llm import make_browsergym
        >>> make_env = partial(  # doctest: +SKIP
        ...     make_browsergym,
        ...     task="openended",
        ...     task_kwargs={"start_url": "https://pytorch.org", "goal": "Find the docs"},
        ...     system_prompt="Reply with one action, such as ```click('12')```.",
        ...     max_steps=10,
        ... )
        >>> env = make_env()  # doctest: +SKIP
        >>> _ = env.set_seed(0)  # doctest: +SKIP
        >>> td = env.reset()  # doctest: +SKIP
        >>> td["history"].prompt.role  # doctest: +SKIP
        ['system', 'user']
        >>> batched_env = SerialEnv(2, make_env)  # doctest: +SKIP
    """
    task_id = task if task.startswith("browsergym/") else f"browsergym/{task}"
    if not _has_gymnasium:
        raise ImportError(_INSTALL_HINT)
    import gymnasium

    if task_id not in gymnasium.registry:
        if not _has_browsergym:
            raise ImportError(_INSTALL_HINT)
        import browsergym.core  # noqa: F401  # registers the core tasks

    env_kwargs.setdefault("disable_env_checker", True)
    env = TransformedEnv(
        BrowserGymWrapper(
            gymnasium.make(task_id, **env_kwargs),
            observation_formatter=observation_formatter,
            device=device,
        )
    )
    env.append_transform(
        BrowserGymChatTransform(
            system_prompt=system_prompt, action_parser=action_parser
        )
    )
    if max_steps is not None:
        env.append_transform(StepCounter(max_steps=max_steps))
    return env
