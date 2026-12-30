# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import importlib.util

import numpy as np
import torch
from experts import EXPERTS, OBS_KEYS
from tensordict.nn import TensorDictModule, TensorDictSequential
from torch import nn
from torchrl.data import Binary
from torchrl.envs.libs.gym import default_info_dict_reader, GymWrapper
from torchrl.envs.transforms import Compose, DoubleToFloat, StepCounter, TransformedEnv
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import Actor, DAggerIntervener, InterventionModule, MLP

_has_robosuite = importlib.util.find_spec("robosuite") is not None
_has_gymnasium = importlib.util.find_spec("gymnasium") is not None


# ====================================================================
# Environment
# -----------


def _gym_success_wrapper():
    import gymnasium

    class SuccessInfo(gymnasium.Wrapper):
        """Adds the simulator's success check to ``info`` so TorchRL can read it."""

        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            info["success"] = np.array([self.unwrapped._check_success()], dtype=bool)
            return obs, reward, terminated, truncated, info

    return SuccessInfo


def make_env(cfg, device="cpu", *, seed: int | None = None):
    """A robosuite task with a flat state observation and episodes of ``max_steps`` steps."""
    if not _has_robosuite:
        raise ImportError("The DAgger recipe needs robosuite (pip install robosuite).")
    if not _has_gymnasium:
        raise ImportError("The DAgger recipe needs gymnasium (pip install gymnasium).")
    import robosuite
    from robosuite.wrappers import GymWrapper as SuiteGymWrapper

    suite_env = robosuite.make(
        cfg.env.task,
        robots=cfg.env.robot,
        seed=cfg.env.seed if seed is None else seed,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        use_object_obs=True,
        reward_shaping=False,
        ignore_done=True,
        control_freq=cfg.env.control_freq,
        horizon=10**9,
    )
    gym_env = _gym_success_wrapper()(SuiteGymWrapper(suite_env, keys=list(OBS_KEYS)))
    env = GymWrapper(gym_env, device=device)
    env.set_info_dict_reader(
        default_info_dict_reader(
            ["success"], spec={"success": Binary(n=1, shape=(1,), dtype=torch.bool)}
        )
    )
    return TransformedEnv(
        env, Compose(DoubleToFloat(), StepCounter(max_steps=cfg.env.max_steps))
    )


# ====================================================================
# Expert
# ------


def make_expert(cfg) -> TensorDictModule:
    return TensorDictModule(
        EXPERTS[cfg.env.task](), in_keys=["observation"], out_keys=["action"]
    )


# ====================================================================
# Policy
# ------


def make_actor(cfg, env, device) -> Actor:
    net = MLP(
        out_features=env.action_spec_unbatched.shape[-1],
        num_cells=list(cfg.network.hidden_sizes),
        activation_class=nn.Tanh,
        device=device,
    )
    with torch.no_grad():
        net(env.fake_tensordict().get("observation").to(device))
    # no projection onto the action spec: its clamp would hide out-of-bound
    # predictions from the loss, and robosuite clips the actions itself
    return Actor(net, in_keys=["observation"])


def make_policy(cfg, actor, env) -> tuple[TensorDictSequential, DAggerIntervener]:
    """The actor followed by the expert, which drives with probability beta."""
    intervener = DAggerIntervener(
        make_expert(cfg),
        beta_init=cfg.dagger.beta_init,
        beta_end=cfg.dagger.beta_end,
        annealing_rounds=cfg.dagger.annealing_rounds,
    )
    policy = TensorDictSequential(
        actor, InterventionModule(intervener, spec=env.action_spec_unbatched)
    )
    return policy, intervener


# ====================================================================
# Evaluation
# ----------


def evaluate(env, actor, episodes: int, max_steps: int) -> float:
    """The fraction of deterministic episodes of the actor alone that reach a success."""
    successes = 0
    with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
        for _ in range(episodes):
            rollout = env.rollout(max_steps, actor, auto_cast_to_device=True)
            successes += rollout["next", "success"].any().item()
    return successes / episodes
