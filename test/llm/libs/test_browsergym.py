# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Tests for the BrowserGym integration, run against a fake browser env."""
from __future__ import annotations

import argparse
import sys
import types
from functools import partial

import pytest
from tensordict import lazy_stack, TensorDictBase
from tensordict.nn import TensorDictModuleBase

from torchrl.data.llm import History
from torchrl.envs import check_env_specs, SerialEnv
from torchrl.envs.llm import BrowserGymWrapper, make_browsergym

gymnasium = pytest.importorskip("gymnasium")


class _Unicode(gymnasium.Space):
    def contains(self, x):
        return isinstance(x, str)


class _AnyDict(gymnasium.Space):
    def contains(self, x):
        return isinstance(x, dict)


class FakeBrowserEnv(gymnasium.Env):
    """``click('1')`` solves the task, any other action is reported as an error."""

    def __init__(self):
        self.action_space = _Unicode()
        self.observation_space = gymnasium.spaces.Dict(
            goal=_Unicode(),
            url=_Unicode(),
            axtree_object=_AnyDict(),
            last_action_error=_Unicode(),
            open_pages_urls=gymnasium.spaces.Sequence(_Unicode()),
        )
        self.seeds = []
        self.actions = []
        self.closed = False

    def _observation(self, error=""):
        return {
            "goal": "press the button",
            "url": "http://fake",
            "axtree_object": {"nodes": []},
            "last_action_error": error,
            "open_pages_urls": ("http://fake",),
        }

    def reset(self, seed=None, options=None):
        self.seeds.append(seed)
        return self._observation(), {}

    def step(self, action):
        self.actions.append(action)
        solved = action == "click('1')"
        error = "" if solved else f"ValueError: {action}"
        return self._observation(error), float(solved), solved, False, {}

    def close(self):
        self.closed = True


gymnasium.register("browsergym/fake-v0", entry_point=FakeBrowserEnv)


class ScriptedPolicy(TensorDictModuleBase):
    """Replies with the given texts, in order."""

    in_keys = ["history"]
    out_keys = ["history"]

    def __init__(self, *replies):
        super().__init__()
        self.replies = list(replies)

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        message = History(role="assistant", content=self.replies.pop(0), batch_size=())
        history = tensordict["history"]
        if tensordict.batch_dims:
            history.full = lazy_stack(
                [p.append(message, inplace=False) for p in history.prompt.unbind(0)]
            )
        else:
            history.full = history.prompt.append(message, inplace=False)
        tensordict["history"] = history
        return tensordict


def _formatter(observation):
    return f"{observation['goal']}|{observation['last_action_error']}"


_make_env = partial(
    make_browsergym, task="browsergym/fake-v0", observation_formatter=_formatter
)


def test_wrapper_specs():
    env = BrowserGymWrapper(
        gymnasium.make("browsergym/fake-v0", disable_env_checker=True),
        observation_formatter=_formatter,
    )
    check_env_specs(env)


def test_conversation_rollout():
    env = _make_env(task="fake-v0", system_prompt="sys")
    rollout = env.rollout(5, ScriptedPolicy("bad", "click('1')"))

    assert rollout.shape == (2,)
    assert rollout[0]["history"].prompt.role == ["system", "user"]
    prompt = rollout[-1]["next", "history"].prompt
    assert prompt.role == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
    ]
    assert prompt.content == [
        "sys",
        "press the button|",
        "bad",
        "press the button|ValueError: bad",
        "click('1')",
        "press the button|",
    ]
    assert rollout["next", "reward"].squeeze(-1).tolist() == [0.0, 1.0]
    assert rollout["next", "terminated"].squeeze(-1).tolist() == [False, True]


def test_action_parsing():
    env = _make_env()
    replies = [
        "I will click.\n```python\nclick('2')\n```",
        "Not ```click('3')``` but\n```\nclick('4')\n```",
        "  click('5')\n",
        "",
    ]
    env.rollout(len(replies), ScriptedPolicy(*replies))

    assert env.base_env.unwrapped.actions == [
        "click('2')",
        "click('4')",
        "click('5')",
        "",
    ]


def test_max_steps_truncates():
    env = _make_env(max_steps=2)
    rollout = env.rollout(5, ScriptedPolicy("bad", "bad"))

    assert rollout.shape == (2,)
    assert rollout["next", "truncated"].squeeze(-1).tolist() == [False, True]
    assert not rollout["next", "terminated"].any()


def test_seeding():
    def reset_seeds():
        env = _make_env()
        env.set_seed(0)
        seeds = env.base_env.unwrapped.seeds
        # seeding must not reset: with BrowserGym this would launch a browser
        assert seeds == []
        env.reset()
        env.reset()
        return seeds

    first = reset_seeds()
    assert first == reset_seeds()
    assert first[0] != first[1]
    assert None not in first


def test_history_clears_after_auto_reset():
    env = _make_env()
    policy = ScriptedPolicy("click('1')", "bad", "bad", "bad")
    rollout = env.rollout(4, policy, break_when_any_done=False)

    assert [len(td["history"].prompt.role) for td in rollout.unbind(0)] == [1, 1, 3, 5]


def test_serial_env():
    fake_envs = []

    def make_env():
        env = _make_env()
        fake_envs.append(env.base_env.unwrapped)
        return env

    env = SerialEnv(2, make_env)
    rollout = env.rollout(5, ScriptedPolicy("bad", "click('1')"))
    env.close()

    assert rollout.shape == (2, 2)
    assert rollout["next", "reward"].squeeze(-1).tolist() == [[0.0, 1.0]] * 2
    for final in rollout[:, -1]["next", "history"].unbind(0):
        assert final.prompt.content == [
            "press the button|",
            "bad",
            "press the button|ValueError: bad",
            "click('1')",
            "press the button|",
        ]
    assert all(fake_env.closed for fake_env in fake_envs)


def test_missing_browsergym(monkeypatch):
    # forced off so that the test also runs where browsergym is installed
    monkeypatch.setattr("torchrl.envs.llm.libs.browsergym._has_browsergym", False)
    with pytest.raises(ImportError, match="pip install browsergym-core"):
        make_browsergym(task="unregistered-v0")


def test_default_observation_formatter(monkeypatch):
    obs_module = types.ModuleType("browsergym.utils.obs")
    obs_module.flatten_axtree_to_str = lambda tree: f"TREE {tree['nodes']}"
    for name in ("browsergym", "browsergym.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "browsergym.utils.obs", obs_module)

    env = make_browsergym(task="fake-v0", max_steps=1)
    rollout = env.rollout(1, ScriptedPolicy("bad"))

    expected = "# Goal\npress the button\n\n# URL\nhttp://fake\n\n# Page\nTREE []"
    assert rollout[0]["observation"] == expected
    assert (
        rollout[0]["next", "observation"]
        == f"{expected}\n\n# Last action error\nValueError: bad"
    )


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
