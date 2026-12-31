# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import functools
import importlib.util
import json
import os
from collections.abc import Callable, Sequence
from contextlib import closing, nullcontext
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from tensordict import TensorDict, TensorDictBase
from tensordict.nn import InteractionType, TensorDictModule, TensorDictSequential
from tensordict.nn.distributions import NormalParamExtractor
from torch import nn, optim
from torchrl._utils import logger as torchrl_logger
from torchrl.collectors import AsyncCollector, Collector
from torchrl.data import (
    Binary,
    Bounded,
    LazyTensorStorage,
    ReplayBufferEnsemble,
    TensorDictReplayBuffer,
    TensorDictRoundRobinWriter,
    Unbounded,
)
from torchrl.envs import EnvBase
from torchrl.envs.libs.gym import default_info_dict_reader, GymWrapper
from torchrl.envs.transforms import (
    CatTensors,
    Compose,
    DoubleToFloat,
    InitTracker,
    ModuleTransform,
    RenameTransform,
    RewardSum,
    StepCounter,
    SuccessReward,
    TerminateTransform,
    Transform,
    TransformedEnv,
)
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import (
    export_onnx_policy,
    InterventionModule,
    MLP,
    ProbabilisticActor,
    TanhNormal,
    ValueOperator,
)
from torchrl.objectives import SACLoss, SoftUpdate
from torchrl.trainers.reward_feedback import BOUNDARY_KEY, CHECKED_KEY, LabelProvenance

_has_robosuite = importlib.util.find_spec("robosuite") is not None
_has_h5py = importlib.util.find_spec("h5py") is not None
_has_gymnasium = importlib.util.find_spec("gymnasium") is not None
_has_torchvision = importlib.util.find_spec("torchvision") is not None
_has_mujoco = importlib.util.find_spec("mujoco") is not None

OBS_KEYS = ("object-state", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
DEMO_OBS_KEYS = ("object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
CUBE_POS = slice(0, 3)
EEF_POS = slice(10, 13)
GRIPPER_QPOS = slice(17, 19)

ORACLE_KEYS = (("next", "success"),)


def _gym_success_wrapper():
    if not _has_gymnasium:
        raise ImportError("The HIL-SERL recipe needs gymnasium.")
    import gymnasium

    class LiftSuccessInfo(gymnasium.Wrapper):
        """Adds the simulator's success check to ``info`` so TorchRL can read it."""

        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            info["success"] = np.array([self.unwrapped._check_success()], dtype=bool)
            return obs, reward, terminated, truncated, info

    return LiftSuccessInfo


def make_base_env(cfg, device="cpu", *, seed: int | None = None):
    """Robosuite Lift with the four observation groups the robomimic demos store.

    Importing robosuite sets MUJOCO_GL to egl; the original value is restored
    so collector worker processes start with the same backend.
    """
    if not _has_robosuite:
        raise ImportError(
            "The HIL-SERL recipe needs robosuite (pip install robosuite)."
        )
    if not _has_gymnasium:
        raise ImportError(
            "The HIL-SERL recipe needs gymnasium (pip install gymnasium)."
        )
    gl_backend = os.environ.get("MUJOCO_GL")
    import robosuite
    from robosuite.wrappers import GymWrapper as SuiteGymWrapper

    if gl_backend is not None:
        os.environ["MUJOCO_GL"] = gl_backend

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
        hard_reset=cfg.env.hard_reset,
    )
    gym_env = _gym_success_wrapper()(SuiteGymWrapper(suite_env, keys=list(OBS_KEYS)))
    env = GymWrapper(gym_env, device=device)
    env.set_info_dict_reader(
        default_info_dict_reader(
            ["success"], spec={"success": Binary(n=1, shape=(1,), dtype=torch.bool)}
        )
    )
    return env


class EpisodeSuccess(Transform):
    """Records whether the simulator reported a success at any step of the episode."""

    def __init__(self):
        super().__init__(in_keys=["success"], out_keys=["episode_success"])

    def _reset(self, tensordict, tensordict_reset):
        tensordict_reset.set(
            "episode_success", self.parent.full_observation_spec["success"].zero()
        )
        return tensordict_reset

    def _step(self, tensordict, next_tensordict):
        next_tensordict.set(
            "episode_success",
            tensordict.get("episode_success") | next_tensordict.get("success"),
        )
        return next_tensordict

    def transform_observation_spec(self, observation_spec):
        observation_spec["episode_success"] = observation_spec["success"].clone()
        return observation_spec


class SceneCamera:
    """Renders one camera of a robosuite env with a single MuJoCo renderer.

    robosuite's offscreen renderer leaks a GL context at every hard reset, so
    this one is replaced only when a hard reset loads a new model.
    """

    def __init__(self, camera: str = "agentview", size: int = 84):
        if not _has_mujoco:
            raise ImportError("SceneCamera needs mujoco.")
        import mujoco

        self._mujoco = mujoco
        self.camera = camera
        self.size = size
        self._renderer = None
        self._model = None
        self._option = mujoco.MjvOption()
        self._option.geomgroup[0] = 0
        self._option.geomgroup[1] = 1

    def __call__(self, suite_env) -> torch.Tensor:
        """One upright uint8 image of shape ``[size, size, 3]``."""
        model = suite_env.sim.model._model
        if model is not self._model:
            self.close()
            self._renderer = self._mujoco.Renderer(model, self.size, self.size)
            self._model = model
        self._renderer.update_scene(
            suite_env.sim.data._data, camera=self.camera, scene_option=self._option
        )
        return torch.as_tensor(self._renderer.render().copy())

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
        self._renderer = None
        self._model = None


class RenderCamera(Transform):
    """Adds a camera image as ``"pixels"`` at reset and after each step, for a pixel success classifier."""

    def __init__(self, camera: str = "agentview", size: int = 84):
        super().__init__(in_keys=[], out_keys=["pixels"])
        self.camera = camera
        self.size = size
        self._scene_camera = SceneCamera(camera, size)

    def _render(self) -> torch.Tensor:
        return self._scene_camera(_suite_env(self.parent))

    def _reset(self, tensordict, tensordict_reset):
        tensordict_reset.set("pixels", self._render())
        return tensordict_reset

    def _step(self, tensordict, next_tensordict):
        next_tensordict.set("pixels", self._render())
        return next_tensordict

    def close(self):
        self._scene_camera.close()
        super().close()

    def transform_observation_spec(self, observation_spec):
        observation_spec["pixels"] = Bounded(
            0,
            255,
            shape=(*observation_spec.shape, self.size, self.size, 3),
            dtype=torch.uint8,
            device=observation_spec.device,
        )
        return observation_spec


def _suite_env(env):
    while isinstance(env, TransformedEnv):
        env = env.base_env
    return env._env.unwrapped


class SuccessClassifier(nn.Module):
    """Predicts task success from the state: an MLP and a threshold."""

    in_key = "observation"

    def __init__(self, obs_dim: int, hidden: int = 256, threshold: float = 0.5):
        super().__init__()
        self.net = MLP(
            in_features=obs_dim,
            out_features=1,
            num_cells=[hidden, hidden],
            activation_class=nn.ReLU,
        )
        self.register_buffer("threshold", torch.tensor(float(threshold)))
        self.register_buffer("temperature", torch.tensor(1.0))

    def logits(self, observation):
        return self.net(observation.to(self.net[0].weight.device))

    def forward(self, observation):
        prob = torch.sigmoid(self.logits(observation) / self.temperature)
        prob = prob.to(observation.device)
        return prob, prob > self.threshold.to(observation.device)


class PixelSuccessClassifier(nn.Module):
    """Predicts task success from ``"pixels"``: a frozen ResNet-18, an MLP head and a threshold.

    Images are moved to the classifier's device and its outputs back, so an env
    on the CPU can use a classifier on the GPU.
    """

    in_key = "pixels"

    def __init__(
        self,
        camera: str = "agentview",
        size: int = 84,
        hidden: int = 256,
        threshold: float = 0.5,
        pretrained: bool = True,
    ):
        super().__init__()
        if not _has_torchvision:
            raise ImportError("PixelSuccessClassifier needs torchvision.")
        import torchvision

        self.camera = camera
        self.size = size
        encoder = torchvision.models.resnet18(
            weights="IMAGENET1K_V1" if pretrained else None
        )
        encoder.fc = nn.Identity()
        self.encoder = encoder.requires_grad_(False).eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1))
        self.net = MLP(
            in_features=512,
            out_features=1,
            num_cells=[hidden],
            activation_class=nn.ReLU,
        )
        self.register_buffer("threshold", torch.tensor(float(threshold)))
        self.register_buffer("temperature", torch.tensor(1.0))

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def features(self, observation):
        image = observation.to(self.mean.device).float().div(255.0).movedim(-1, -3)
        image = (image - self.mean) / self.std
        batch = image.shape[:-3]
        with torch.no_grad():
            features = self.encoder(image.reshape(-1, *image.shape[-3:]))
        return features.reshape(*batch, -1)

    def logits(self, observation):
        return self.net(self.features(observation))

    def forward(self, observation):
        prob = torch.sigmoid(self.logits(observation) / self.temperature)
        prob = prob.to(observation.device)
        return prob, prob > self.threshold.to(observation.device)


def classifier_module(
    classifier: SuccessClassifier | PixelSuccessClassifier,
) -> TensorDictModule:
    """Wraps the classifier so an env can call it without owning it.

    Moving the env then leaves the classifier on the device it is trained on.
    """
    return TensorDictModule(
        classifier.__call__,
        in_keys=[classifier.in_key],
        out_keys=["success_prob", "success_pred"],
    )


def _add_classifier_specs(spec):
    spec = spec.clone()
    spec["success_prob"] = Unbounded(shape=(*spec.shape, 1))
    spec["success_pred"] = Binary(n=1, shape=(*spec.shape, 1), dtype=torch.bool)
    return spec


class _ConfirmSuccess(Transform):
    """Require consecutive classifier decisions, optionally with Lift motion evidence."""

    def __init__(self, steps: int, verify_lift: bool, horizon: int | None = None):
        super().__init__(in_keys=["success_pred"], out_keys=["success_pred"])
        self.steps = steps
        self.verify_lift = verify_lift
        self.horizon = horizon
        for name in ("streak", "start_height", "lowest"):
            self.register_buffer(name, None, persistent=False)

    def _reset(self, tensordict, tensordict_reset):
        self.streak = self.start_height = self.lowest = None
        return tensordict_reset.set(
            "success_pred", torch.zeros_like(tensordict_reset["success"])
        )

    def _eligible(self, td, *, online):
        p = td["success_prob"]
        mask = td["success_pred"] & (p >= 0) & (p <= 1)
        if not self.verify_lift:
            return mask
        # Use the first post-action state for both collection and recorded episodes.
        x = td["observation"]
        if x.size(-1) != 19:
            raise ValueError("Lift verification requires the 19-component Lift state.")
        z, ee = x[..., 2:3], x[..., 12:13]
        near = x[..., 7:10].norm(dim=-1, keepdim=True) <= 0.05
        height = torch.where(near, ee, torch.inf)
        if online:
            if self.start_height is None:
                self.start_height = z.clone()
                self.lowest = height
            self.lowest = torch.minimum(self.lowest, height)
            start, low = self.start_height, self.lowest
        else:
            start, low = z[:1], height.cummin(0).values
        return (
            mask
            & near
            & (z - start >= 0.022)
            & (ee - low >= 0.015)
            & x.isfinite().all(-1, keepdim=True)
        )

    def _step(self, tensordict, next_tensordict):
        valid = self._eligible(next_tensordict, online=True)
        if self.streak is None:
            self.streak = torch.zeros_like(valid, dtype=torch.long)
        self.streak = torch.where(valid, self.streak + 1, 0)
        confirmed = self.streak >= self.steps
        if self.horizon is not None:
            # StepCounter counts completed steps in the incoming state.
            confirmed = confirmed & (tensordict["step_count"] == self.horizon - 1)
        return next_tensordict.set("success_pred", confirmed)

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Score one time-ordered episode without affecting online state."""
        valid = self._eligible(tensordict, online=False)
        out = torch.zeros_like(valid)
        if len(valid) >= self.steps:
            out[self.steps - 1 :] = valid.unfold(0, self.steps, 1).all(-1)
        if self.horizon is not None:
            out &= (
                torch.arange(len(valid), device=valid.device) == self.horizon - 1
            ).unsqueeze(-1)
        return tensordict.set("success_pred", out)


def _confirmation(cfg: DictConfig, *, custom: bool = False) -> _ConfirmSuccess | None:
    steps = cfg.reward.get("confirmation_steps", 1)
    lift = cfg.reward.get("verify_lift", False)
    if type(steps) is not int or not 1 <= steps <= cfg.env.max_steps:
        raise ValueError(
            "reward.confirmation_steps must be an integer in [1, env.max_steps]."
        )
    horizon = cfg.env.max_steps if cfg.reward.get("terminal_only", False) else None
    if steps == 1 and not lift and horizon is None:
        return None
    if cfg.reward.source != "classifier":
        raise ValueError("Reward confirmation requires reward.source=classifier.")
    if lift and (
        custom or cfg.env.get("factory") is not None or cfg.env.task != "Lift"
    ):
        raise ValueError("reward.verify_lift is specific to robosuite Lift.")
    if cfg.reward_model.refit_every or (
        cfg.feedback.query_rule != "none" and cfg.feedback.write_back
    ):
        raise ValueError(
            "Frame-wise replay updates cannot reconstruct confirmed episodes. Freeze the classifier and disable feedback write-back."
        )
    return _ConfirmSuccess(steps, lift, horizon)


def _predict_episode(episode, classifier, confirmation):
    prob, pred = classifier(episode[classifier.in_key])
    if confirmation is not None:
        td = (
            episode.select("observation")
            .set("success_pred", pred)
            .set("success_prob", prob)
        )
        pred = confirmation(td)["success_pred"]
    return prob, pred


def make_env(
    cfg: DictConfig,
    classifier: SuccessClassifier | PixelSuccessClassifier | None = None,
    device: str | torch.device = "cpu",
    terminate_on_success: bool = True,
    *,
    seed: int | None = None,
    env_factory: Callable[[], EnvBase] | None = None,
) -> TransformedEnv:
    """Build a fresh environment for collection or evaluation.

    A zero-argument factory overrides the Hydra factory. Custom environments
    supply a vector observation, a boolean success flag and bounded continuous
    actions. Native terminations still apply during full-horizon evaluation.

    Args:
        cfg (DictConfig): recipe settings, including the optional Hydra factory.
        classifier (SuccessClassifier or PixelSuccessClassifier, optional): reward
            model. Defaults to None, using the environment success signal.
        device (str or torch.device, optional): robosuite wrapper device. Defaults
            to "cpu". A custom factory owns the placement of its environment.
        terminate_on_success (bool, optional): add a success termination to
            the base environment. Defaults to True.

    Keyword Args:
        seed (int, optional): environment seed. Defaults to the configured seed.
        env_factory (Callable[[], EnvBase], optional): construct a new environment
            per call. Defaults to None, using the configuration or robosuite.
    """
    custom = env_factory is not None or cfg.env.get("factory") is not None
    transforms = []
    if custom:
        if cfg.env.camera is not None:
            raise ValueError("The built-in camera renderer requires robosuite.")
        observation, success, action = (
            key if isinstance(key, str) else tuple(key)
            for key in (
                cfg.env.observation_key,
                cfg.env.success_key,
                cfg.env.action_key,
            )
        )
        if observation != "observation":
            transforms.append(CatTensors([observation], out_key="observation"))
        if success != "success":
            transforms.append(RenameTransform([success], ["success"]))
        if action != "action":
            transforms.append(RenameTransform([], [], [action], ["action"]))
    transforms.extend([DoubleToFloat(), InitTracker()])
    if cfg.env.camera is not None:
        transforms.append(RenderCamera(cfg.env.camera, cfg.env.image_size))
    if classifier is not None and classifier.in_key == "pixels":
        if cfg.env.camera != classifier.camera:
            raise ValueError(
                f"The classifier reads the {classifier.camera!r} camera; "
                f"set env.camera={classifier.camera}."
            )
    if classifier is None:
        success_key = "success"
    else:
        success_key = "success_pred"
        transforms.append(
            ModuleTransform(
                module=classifier_module(classifier),
                no_grad=True,
                observation_spec_transform=_add_classifier_specs,
            )
        )
        confirmation = _confirmation(cfg, custom=custom)
        if confirmation is not None:
            transforms.append(confirmation)
    transforms += [
        SuccessReward(success_key=success_key),
        EpisodeSuccess(),
    ]
    if terminate_on_success:
        transforms.append(TerminateTransform(lambda next_td: next_td.get(success_key)))
    transforms += [StepCounter(max_steps=cfg.env.max_steps), RewardSum()]
    if not custom:
        return TransformedEnv(
            make_base_env(cfg, device=device, seed=seed), Compose(*transforms)
        )
    base = env_factory() if env_factory is not None else instantiate(cfg.env.factory)
    if not isinstance(base, EnvBase):
        raise TypeError("env.factory must construct a TorchRL EnvBase.")
    try:
        base.set_seed(cfg.env.seed if seed is None else seed, static_seed=True)
        env = TransformedEnv(base, Compose(*transforms))
        spec = env.observation_spec
        if (
            env.batch_size
            or spec["observation"].ndim != 1
            or spec["observation"].dtype != torch.float32
            or spec["success"].shape != (1,)
            or spec["success"].dtype != torch.bool
            or env.action_key != "action"
            or not isinstance(env.action_spec, Bounded)
            or env.action_spec.ndim != 1
            or env.action_spec.dtype != torch.float32
        ):
            raise ValueError(
                "Expected an unbatched env with a vector observation, boolean "
                "success of shape (1,) and a bounded continuous action vector."
            )
        return env
    except Exception:
        base.close()
        raise


class ScriptedLiftController(nn.Module):
    """A hand-written Lift controller: move above the cube, go down, close, lift.

    Returns the seven robosuite action components with zero rotation.
    """

    def __init__(
        self,
        gain: float = 20.0,
        hover: float = 0.06,
        lift: float = 0.2,
        near: float = 0.02,
        closed_width: float = 0.032,
        in_hand: float = 0.03,
        min_width: float = 0.01,
        grasp_depth: float = 0.01,
    ):
        super().__init__()
        self.gain = gain
        self.hover = hover
        self.lift = lift
        self.near = near
        self.closed_width = closed_width
        self.in_hand = in_hand
        self.min_width = min_width
        self.grasp_depth = grasp_depth

    def forward(self, observation):
        cube = observation[..., CUBE_POS]
        eef = observation[..., EEF_POS]
        offset = cube - eef
        xy_far = offset[..., :2].norm(dim=-1, keepdim=True) > 0.015
        near = offset.norm(dim=-1, keepdim=True) < self.near
        width = observation[..., GRIPPER_QPOS][..., :1]
        closed = (width < self.closed_width) & (width > self.min_width)
        in_hand = (eef[..., 2:] - cube[..., 2:]) < self.in_hand
        holding = closed & ~xy_far & in_hand
        grasping = near & ~xy_far & ~holding
        hover_target = cube + cube.new_tensor([0.0, 0.0, self.hover])
        lift_target = eef + eef.new_tensor([0.0, 0.0, self.lift])
        target = torch.where(
            xy_far,
            hover_target,
            torch.where(
                holding,
                lift_target,
                torch.where(
                    grasping, eef, cube - cube.new_tensor([0.0, 0.0, self.grasp_depth])
                ),
            ),
        )
        move = ((target - eef) * self.gain).clamp(-1.0, 1.0)
        grip = torch.where(grasping | holding, 1.0, -1.0)
        return torch.cat([move, torch.zeros_like(move), grip], -1)


class StallIntervener(nn.Module):
    """A simulated human who takes over when the policy stalls or wanders off.

    A takeover starts when the gripper barely moves for stall_steps steps or is
    more than workspace_radius from the cube, and lasts at most max_takeover
    steps. The takeover state is kept out of the module's buffers so collector
    weight updates never copy it.
    """

    def __init__(
        self,
        controller: nn.Module,
        *,
        stall_steps: int = 10,
        stall_speed: float = 0.002,
        workspace_radius: float = 0.35,
        max_takeover: int = 20,
        noise_std: float = 0.1,
        enabled: bool = True,
    ):
        super().__init__()
        self.controller = controller
        self.stall_steps = stall_steps
        self.stall_speed = stall_speed
        self.workspace_radius = workspace_radius
        self.max_takeover = max_takeover
        self.noise_std = noise_std
        self.enabled = enabled
        self.last_eef = None
        self.stalled = None
        self.takeover_left = None

    def forward(self, observation, is_init):
        eef = observation[..., EEF_POS]
        batch = observation.shape[:-1]
        if (
            self.last_eef is None
            or self.last_eef.shape != eef.shape
            or self.last_eef.device != eef.device
        ):
            self.last_eef = eef.clone()
            self.stalled = torch.zeros(batch, dtype=torch.long, device=eef.device)
            self.takeover_left = torch.zeros_like(self.stalled)
        reset = is_init.reshape(batch)
        speed = (eef - self.last_eef).norm(dim=-1)
        self.stalled = torch.where(
            reset | (speed >= self.stall_speed), 0, self.stalled + 1
        )
        outside = (observation[..., CUBE_POS] - eef).norm(
            dim=-1
        ) > self.workspace_radius
        trigger = (self.stalled >= self.stall_steps) | outside
        start = (self.takeover_left == 0) & trigger
        self.takeover_left = torch.where(
            reset,
            0,
            torch.where(
                start,
                self.max_takeover,
                (self.takeover_left - 1).clamp_min(0),
            ),
        )
        active = self.takeover_left > 0
        if not self.enabled:
            active = torch.zeros_like(active)
        self.stalled = torch.where(active, 0, self.stalled)
        self.last_eef = eef.clone()
        action = self.controller(observation)
        action = (action + self.noise_std * torch.randn_like(action)).clamp(-1.0, 1.0)
        return action, active


def make_intervener(cfg) -> TensorDictModule:
    icfg = cfg.intervention
    if not icfg.enabled:
        return TensorDictModule(
            lambda action: (
                action,
                action.new_zeros((*action.shape[:-1], 1), dtype=torch.bool),
            ),
            in_keys=["action"],
            out_keys=[("intervener", "action"), ("intervener", "active")],
        )
    if icfg.get("factory") is not None:
        return instantiate(icfg.factory)
    if cfg.env.get("factory") is not None:
        raise ValueError(
            "Set intervention.enabled=false or provide intervention.factory."
        )
    return TensorDictModule(
        StallIntervener(
            ScriptedLiftController(),
            stall_steps=icfg.stall_steps,
            stall_speed=icfg.stall_speed,
            workspace_radius=icfg.workspace_radius,
            max_takeover=icfg.max_takeover,
            noise_std=icfg.noise_std,
            enabled=icfg.enabled,
        ),
        in_keys=["observation", "is_init"],
        out_keys=[("intervener", "action"), ("intervener", "active")],
    )


def make_sac_agent(cfg, env, device):
    """Builds the SAC actor and critic, with LayerNorm as in the HIL-SERL code."""
    action_spec = env.action_spec_unbatched.to(device)
    hidden = list(cfg.network.hidden_sizes)
    if len(set(hidden)) != 1:
        raise ValueError("LayerNorm MLPs here expect equal hidden sizes.")
    actor_net = nn.Sequential(
        MLP(
            num_cells=hidden,
            out_features=2 * action_spec.shape[-1],
            activation_class=nn.ReLU,
            norm_class=nn.LayerNorm,
            norm_kwargs={"normalized_shape": hidden[0]},
            device=device,
        ),
        NormalParamExtractor(scale_mapping="biased_softplus_1.0", scale_lb=1e-4),
    )
    actor = ProbabilisticActor(
        spec=action_spec,
        in_keys=["loc", "scale"],
        module=TensorDictModule(
            actor_net, in_keys=["observation"], out_keys=["loc", "scale"]
        ),
        distribution_class=TanhNormal,
        distribution_kwargs={
            "low": action_spec.space.low,
            "high": action_spec.space.high,
            "tanh_loc": False,
        },
        default_interaction_type=InteractionType.RANDOM,
        return_log_prob=False,
    )
    qvalue = ValueOperator(
        in_keys=["action", "observation"],
        module=MLP(
            num_cells=hidden,
            out_features=1,
            activation_class=nn.ReLU,
            norm_class=nn.LayerNorm,
            norm_kwargs={"normalized_shape": hidden[0]},
            device=device,
        ),
    )
    with torch.no_grad(), set_exploration_type(ExplorationType.RANDOM):
        td = env.fake_tensordict().to(device)
        actor(td)
        qvalue(td)
    return actor, qvalue


def make_loss(cfg, actor, qvalue):
    """Builds the SAC loss and its target updater.

    The target entropy is read here so its buffer exists before the update is
    compiled.
    """
    loss = SACLoss(
        actor_network=actor,
        qvalue_network=qvalue,
        num_qvalue_nets=cfg.optim.num_qvalue_nets,
        loss_function="l2",
        delay_actor=False,
        delay_qvalue=True,
        alpha_init=cfg.optim.alpha_init,
        backup_entropy=cfg.optim.backup_entropy,
    )
    loss.make_value_estimator(gamma=cfg.optim.gamma)
    loss.target_entropy
    leaked = [key for key in ORACLE_KEYS if key in loss.in_keys]
    if leaked:
        raise RuntimeError(f"The loss reads oracle keys {leaked}.")
    return loss, SoftUpdate(loss, tau=cfg.optim.tau)


def make_optimizers(cfg, loss):
    critic = optim.Adam(
        loss.qvalue_network_params.flatten_keys().values(), lr=cfg.optim.lr
    )
    actor = optim.Adam(
        loss.actor_network_params.flatten_keys().values(), lr=cfg.optim.lr
    )
    alpha = optim.Adam([loss.log_alpha], lr=cfg.optim.lr)
    return critic, actor, alpha


def make_collector(
    cfg,
    policy,
    device,
    classifier: SuccessClassifier | PixelSuccessClassifier | None = None,
):
    """A collector in this process, or in its own process with collector.async_collection."""
    kwargs = {
        "frames_per_batch": cfg.collector.frames_per_batch,
        "total_frames": cfg.collector.total_frames,
    }
    if cfg.collector.async_collection:
        collector = AsyncCollector(
            functools.partial(make_env, cfg, classifier),
            policy,
            device=device,
            env_device=torch.device("cpu"),
            **kwargs,
        )
        collector.set_seed(cfg.env.seed, static_seed=True)
        return collector
    return Collector(
        make_env(cfg, classifier=classifier), policy, policy_device=device, **kwargs
    )


def make_policy(actor, cfg) -> TensorDictSequential:
    return TensorDictSequential(actor, InterventionModule(make_intervener(cfg)))


@torch.no_grad()
def _export_actor(
    actor: ProbabilisticActor,
    env: EnvBase,
    device: torch.device | str,
    path: Path,
    format: Literal["torch_export", "onnx"],
) -> None:
    """Save deterministic, single-step inference and its input and output contract."""
    path = Path(path)
    suffix = {"torch_export": ".pt2", "onnx": ".onnx"}.get(format)
    if suffix is None or path.suffix != suffix:
        raise ValueError("Use torch_export with a .pt2 path or onnx with a .onnx path.")
    obs = env.observation_spec["observation"]
    action = env.action_spec_unbatched
    example = TensorDict(
        observation=torch.zeros(obs.shape, dtype=obs.dtype, device=device),
        batch_size=[],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    graph = TensorDictSequential(actor, selected_out_keys=["action"])
    training = actor.training
    try:
        graph.eval()
        with set_exploration_type(ExplorationType.DETERMINISTIC):
            if format == "onnx":
                export_onnx_policy(graph, path, example)
            else:
                program = torch.export.export(
                    graph,
                    args=(),
                    kwargs={"observation": example["observation"]},
                    strict=False,
                )
                torch.export.save(program, path)
    finally:
        actor.train(training)
    specs = {
        "observation": {"shape": list(obs.shape), "dtype": str(obs.dtype)},
        "action": {
            "shape": list(action.shape),
            "dtype": str(action.dtype),
            "low": action.space.low.tolist(),
            "high": action.space.high.tolist(),
        },
    }
    path.with_suffix(path.suffix + ".json").write_text(json.dumps(specs, indent=2))


def make_replay_buffer(cfg, device="cpu") -> ReplayBufferEnsemble:
    """A demo buffer and an online buffer, sampled in fixed shares.

    Both writers track generations so stored rows can be patched with
    update_if_present. Prefetching is off on MPS, where sampling from a
    background thread aborts the process.
    """
    rcfg = cfg.replay
    prefetch = rcfg.prefetch
    if prefetch and torch.device(device).type == "mps":
        torchrl_logger.warning("replay.prefetch is not supported on MPS; using 0.")
        prefetch = 0
    demo = TensorDictReplayBuffer(
        storage=LazyTensorStorage(rcfg.demo_capacity, device=device),
        writer=TensorDictRoundRobinWriter(track_generations=True),
    )
    online = TensorDictReplayBuffer(
        storage=LazyTensorStorage(rcfg.online_capacity, device=device),
        writer=TensorDictRoundRobinWriter(track_generations=True),
    )
    replay = ReplayBufferEnsemble(
        demo,
        online,
        routing_key="route",
        routing_mode="mask",
        fractions=[rcfg.demo_fraction, 1.0 - rcfg.demo_fraction],
        batch_size=cfg.optim.batch_size,
        prefetch=prefetch or None,
    )
    demo.set_rng(torch.Generator(device=device).manual_seed(cfg.env.seed))
    online.set_rng(torch.Generator(device=device).manual_seed(cfg.env.seed + 1))
    return replay


@torch.no_grad()
def _prepare_demo(
    episode: TensorDictBase,
    trajectory_id: int,
    classifier: SuccessClassifier | PixelSuccessClassifier | None,
    cut: Literal["simulator", "classifier"],
    confirmation: _ConfirmSuccess | None = None,
) -> TensorDictBase:
    """Cut one demonstration and mark its final transition before adding it to replay."""
    success = episode["next", "success"]
    if classifier is None:
        if cut == "classifier":
            raise ValueError("demos.cut=classifier needs reward.source=classifier.")
        prob, pred = success.float(), success
    else:
        if (
            confirmation is not None
            and confirmation.horizon is not None
            and len(episode) < confirmation.horizon
        ):
            raise ValueError(
                "Terminal-only scoring needs a full-horizon demo or verified labels."
            )
        prob, pred = _predict_episode(episode["next"], classifier, confirmation)
    if cut not in ("simulator", "classifier"):
        raise ValueError(f"Unknown demo cut {cut!r}.")
    stops = (pred if cut == "classifier" else success).reshape(-1).nonzero()
    if stops.numel():
        end = int(stops[0, 0]) + 1
        episode, prob, pred = episode[:end], prob[:end], pred[:end]

    # The recording can end while the reward model still predicts failure.
    # Mark that boundary as a truncation so SAC can bootstrap from its last state.
    truncated = episode.get(("next", "truncated"), torch.zeros_like(pred)).clone()
    truncated[-1] |= ~pred[-1]
    episode["next"].update(
        {
            "success_prob": prob,
            "reward": pred.float(),
            "terminated": pred.clone(),
            "truncated": truncated,
            "done": pred | truncated,
        }
    )
    LabelProvenance()(episode)
    # A predicted success before the cut can be corrected without ending the recording.
    episode[BOUNDARY_KEY][:-1] = False
    episode.set("policy_action", episode["action"])
    episode.set("intervention", torch.ones_like(pred))
    episode.set(
        "step_count", torch.arange(len(episode), device=pred.device).unsqueeze(-1)
    )
    episode.set(
        ("collector", "traj_ids"),
        torch.full((len(episode),), trajectory_id, device=pred.device),
    )
    return episode


@torch.no_grad()
def render_demo(suite_env, demo, scene_camera: SceneCamera) -> torch.Tensor:
    """Renders the camera after each step of a robomimic demo from its saved simulator states.

    The last step's result is not saved, so it is replayed from the last saved
    state.
    """
    suite_env.reset_from_xml_string(suite_env.edit_model_xml(demo.attrs["model_file"]))
    suite_env.sim.reset()
    states = demo["states"][()]
    frames = []
    for state in states[1:]:
        suite_env.sim.set_state_from_flattened(state)
        suite_env.sim.forward()
        frames.append(scene_camera(suite_env))
    suite_env.sim.set_state_from_flattened(states[-1])
    suite_env.sim.forward()
    suite_env.step(demo["actions"][-1])
    frames.append(scene_camera(suite_env))
    return torch.stack(frames)


def _demo_names(data) -> list[str]:
    """The demo names in recorded order: demo_0, demo_1, ..., demo_10."""
    return sorted(data.keys(), key=lambda name: int(name.split("_")[-1]))


def _demo_success(demo) -> torch.Tensor:
    """Read the same binary Lift labels for replay and classifier training."""
    rewards = torch.as_tensor(demo["rewards"][()])
    if rewards.ndim == 2 and rewards.shape[1] == 1:
        rewards = rewards.squeeze(-1)
    if rewards.ndim != 1 or not rewards.numel():
        raise ValueError(f"{demo.name}/rewards must contain one value per step.")
    if not ((rewards == 0) | (rewards == 1)).all():
        raise ValueError(f"{demo.name}/rewards must contain only binary labels 0 or 1.")
    return rewards.bool()


def _demo_observations(group, steps: int) -> torch.Tensor:
    """Validate each Lift state component before concatenating it in policy order."""
    parts = []
    for key, width in zip(DEMO_OBS_KEYS, (10, 3, 4, 2)):
        values = torch.as_tensor(group[key][()]).float()
        if values.shape != (steps, width) or not values.isfinite().all():
            raise ValueError(
                f"{group.name}/{key} must contain finite values of shape ({steps}, {width})."
            )
        parts.append(values)
    return torch.cat(parts, dim=-1)


def load_demos(
    path: str,
    num_demos: int,
    *,
    classifier: SuccessClassifier | PixelSuccessClassifier | None = None,
    cut: Literal["simulator", "classifier"] = "simulator",
    camera: str | None = None,
    image_size: int = 84,
    render_env=None,
    confirmation: _ConfirmSuccess | None = None,
):
    """Loads robomimic Lift demos, each cut at its first success.

    Optional confirmation filters the predictions before selecting the cut.

    ``cut`` picks who decides the first success, the simulator or the
    classifier. A successful prediction terminates a transition. A demo that
    ends without a rewarded success is truncated. With a camera, ``render_env``
    supplies ``("next", "pixels")``. Demo trajectory IDs are negative to keep
    them distinct from online trajectories.
    """
    if not _has_h5py:
        raise ImportError("Loading robomimic demos needs h5py.")
    import h5py

    episodes = []
    renderer = (
        closing(SceneCamera(camera, image_size))
        if camera is not None
        else nullcontext()
    )
    with renderer as scene_camera, h5py.File(path, "r") as f:
        data = f["data"]
        for k, name in enumerate(_demo_names(data)[:num_demos]):
            demo = data[name]
            success = _demo_success(demo).unsqueeze(-1)
            steps = len(success)
            obs = _demo_observations(demo["obs"], steps)
            next_obs = _demo_observations(demo["next_obs"], steps)
            action = torch.as_tensor(demo["actions"][()]).float()
            if action.shape != (steps, 7) or not (action.abs() <= 1).all():
                raise ValueError(
                    f"{demo.name}/actions must have shape ({steps}, 7) "
                    "and finite values in [-1, 1]."
                )
            episode = TensorDict(
                {
                    "observation": obs,
                    "action": action,
                    ("next", "observation"): next_obs,
                    ("next", "success"): success,
                },
                batch_size=[len(action)],
            )
            if scene_camera is not None:
                episode["next", "pixels"] = render_demo(render_env, demo, scene_camera)
            episodes.append(
                _prepare_demo(episode, -(k + 1), classifier, cut, confirmation)
            )
    return torch.cat(episodes)


@torch.no_grad()
def collect_scripted_demos(
    cfg,
    num_demos: int,
    *,
    classifier: SuccessClassifier | PixelSuccessClassifier | None = None,
):
    """Records demos with the scripted controller, in the same format as load_demos.

    Used when no robomimic file is given, for example in CI.
    """
    env = make_env(
        cfg, terminate_on_success=cfg.demos.cut != "classifier", seed=cfg.env.seed + 2
    )
    policy = TensorDictModule(
        ScriptedLiftController(),
        in_keys=["observation"],
        out_keys=["action"],
    )
    episodes = []
    try:
        for k in range(num_demos):
            rollout = env.rollout(cfg.env.max_steps, policy, break_when_any_done=True)
            episode = rollout.select(
                "observation",
                "action",
                ("next", "observation"),
                ("next", "success"),
                ("next", "truncated"),
                ("next", "pixels"),
                strict=False,
            )
            episodes.append(
                _prepare_demo(
                    episode, -(k + 1), classifier, cfg.demos.cut, _confirmation(cfg)
                )
            )
    finally:
        env.close()
    return torch.cat(episodes)


def make_demos(
    cfg: DictConfig,
    classifier: SuccessClassifier | PixelSuccessClassifier | None = None,
    *,
    episodes: Sequence[TensorDictBase] | TensorDictBase | None = None,
    env: EnvBase | None = None,
) -> TensorDictBase:
    """Prepare demonstrations, optionally preserving supplied success labels across refits.

    Args:
        cfg (DictConfig): recipe settings including the number and source of demos.
        classifier (SuccessClassifier or PixelSuccessClassifier, optional): model
            for untrusted demonstrations. Defaults to None, using supplied success.

    Keyword Args:
        episodes (TensorDictBase or sequence of TensorDictBase, optional): one
            time sequence, an episode-by-time batch or ordered sequences. Takes
            the first configured number, including duplicates. Defaults to None,
            using the configured source.
        env (EnvBase, optional): validate TensorDict shapes, dtypes and action
            limits against this environment. Defaults to None, skipping spec checks.
    """
    trusted = cfg.demos.get("trust_success", False)
    if _confirmation(cfg) is not None and not trusted and cfg.demos.cut == "simulator":
        raise ValueError(
            "Confirmation needs complete episodes. Use demos.cut=classifier or explicitly trust verified simulator labels."
        )
    if trusted and cfg.demos.cut != "simulator":
        raise ValueError("demos.trust_success requires demos.cut=simulator.")
    data = _load_demos(cfg, None if trusted else classifier, episodes, env)
    if trusted:
        data[CHECKED_KEY].fill_(True)
    return data


def _load_demos(cfg, classifier, episodes, env):
    """Read canonical TensorDict episodes or use the original Lift demo sources."""
    if episodes is None and cfg.demos.get("format", "robomimic") == "tensordict":
        if not cfg.demos.path:
            raise ValueError(
                "demos.format=tensordict needs a saved TensorDict directory."
            )
        episodes = TensorDict.load_memmap(cfg.demos.path)
    if episodes is not None:
        if isinstance(episodes, TensorDictBase) and episodes.ndim == 1:
            episodes = (episodes,)
        if not len(episodes) or cfg.demos.num_demos < 1:
            raise ValueError("Provide at least one demonstration.")
        prepared = []
        for k, source in enumerate(episodes[: cfg.demos.num_demos]):
            if source.ndim != 1 or not len(source):
                raise ValueError("Each demonstration must have a non-empty time axis.")
            keys = [
                "observation",
                "action",
                ("next", "observation"),
                ("next", "success"),
            ]
            if cfg.env.camera is not None or (
                classifier is not None and classifier.in_key == "pixels"
            ):
                keys.append(("next", "pixels"))
            done = source.get(("next", "done"), None)
            if done is not None and done[:-1].any():
                raise ValueError(
                    "Split demonstrations at episode boundaries before loading."
                )
            episode = source.select(*keys).clone()
            success = episode["next", "success"]
            if success.shape != (len(source), 1) or success.dtype != torch.bool:
                raise ValueError("Expected boolean next/success of shape [time, 1].")
            for key in keys[:3]:
                value = episode[key]
                if value.ndim != 2 or not value.isfinite().all():
                    raise ValueError(f"Invalid {key} in demo {k}.")
                if env is not None:
                    spec = (
                        env.action_spec
                        if key == "action"
                        else env.observation_spec["observation"]
                    )
                    if value.shape[1:] != spec.shape or value.dtype != spec.dtype:
                        raise ValueError(
                            f"Demo {k} {key} does not match the environment spec."
                        )
            if env is not None and not env.action_spec.is_in(episode["action"]):
                raise ValueError(f"Demo {k} actions outside the environment bounds.")
            prepared.append(
                _prepare_demo(
                    episode, -(k + 1), classifier, cfg.demos.cut, _confirmation(cfg)
                )
            )
        return torch.cat(prepared)
    if cfg.demos.get("format", "robomimic") != "robomimic":
        raise ValueError("Expected demos.format=robomimic or tensordict.")
    if cfg.env.get("factory") is not None:
        raise ValueError(
            "Custom environments require demos.format=tensordict and demos.path."
        )
    if cfg.demos.path is None:
        return collect_scripted_demos(cfg, cfg.demos.num_demos, classifier=classifier)
    check_obs_alignment(cfg, cfg.demos.path)
    render_env = make_base_env(cfg) if cfg.env.camera is not None else None
    try:
        return load_demos(
            cfg.demos.path,
            cfg.demos.num_demos,
            classifier=classifier,
            cut=cfg.demos.cut,
            camera=cfg.env.camera,
            image_size=cfg.env.image_size,
            render_env=_suite_env(render_env) if render_env is not None else None,
            confirmation=_confirmation(cfg),
        )
    finally:
        if render_env is not None:
            render_env.close()


@torch.no_grad()
def evaluate(
    env,
    actor,
    episodes: int,
    max_steps: int,
    classifier: SuccessClassifier | PixelSuccessClassifier | None = None,
    *,
    confirmation: _ConfirmSuccess | None = None,
) -> TensorDictBase:
    """Runs deterministic episodes and averages their true success, predicted success and length.

    When supplied, confirmation applies the same consecutive-frame and task
    checks used for collection to each complete evaluation rollout.
    Run through the horizon so a late classifier claim still counts towards
    ``predicted_success``. The length counts steps to the first true success or
    the horizon. All rates use all episodes as their denominator.

    ``success_at_first_claim`` requires simulator success on the first claimed
    frame. ``premature_termination`` means the classifier would have stopped
    the episode before any true success. Both are zero without a claim. With
    simulator rewards, truth supplies the claims. ``sustained_success`` requires
    ten consecutive true frames (0.5 seconds at 20 Hz) anywhere in the episode.
    ``terminal_success`` checks only the final frame. A correct first claim followed
    by a negative final frame counts as a lost lift.
    """
    results = []
    for _ in range(episodes):
        with set_exploration_type(ExplorationType.DETERMINISTIC):
            rollout = env.rollout(
                max_steps, actor, break_when_any_done=True, auto_cast_to_device=True
            )
        success = rollout["next", "success"].reshape(-1)
        if classifier is None:
            predicted = success
        else:
            with torch.no_grad():
                _, predicted = _predict_episode(
                    rollout["next"], classifier, confirmation
                )
        predicted = predicted.reshape(-1)
        claimed = predicted.any()
        first_claim = predicted.float().argmax()
        length = torch.where(
            success.any(), success.float().argmax() + 1, success.numel()
        )
        sustained = (
            success.unfold(0, 10, 1).all(-1).any()
            if success.numel() >= 10
            else success.new_zeros(())
        )
        results.append(
            TensorDict(
                {
                    "success": success.any().float(),
                    "length": length.float(),
                    "predicted_success": claimed.float(),
                    "success_at_first_claim": (claimed & success[first_claim]).float(),
                    "premature_termination": (
                        claimed & (success.cumsum(0)[first_claim] == 0)
                    ).float(),
                    "sustained_success": sustained.float(),
                    "terminal_success": success[-1].float(),
                    "lost_after_claim": (
                        claimed & success[first_claim] & ~success[-1]
                    ).float(),
                },
                [],
            )
        )
    return torch.stack(results).mean()


def check_obs_alignment(
    cfg, path: str, num_demos: int = 3, atol: float = 1e-6
) -> float:
    """Checks that the simulator reproduces the demos' recorded observations."""
    if not _has_h5py:
        raise ImportError("Checking demo alignment needs h5py.")
    import h5py

    worst = 0.0
    with closing(make_base_env(cfg)) as env, h5py.File(path, "r") as f:
        suite = _suite_env(env)
        data = f["data"]
        for name in _demo_names(data)[:num_demos]:
            demo = data[name]
            demo_obs = _demo_observations(demo["obs"], len(_demo_success(demo)))[0]
            suite.reset_from_xml_string(suite.edit_model_xml(demo.attrs["model_file"]))
            suite.sim.reset()
            suite.sim.set_state_from_flattened(demo["states"][0])
            suite.sim.forward()
            obs = suite._get_observations(force_update=True)
            env_obs = torch.cat([torch.as_tensor(obs[key]) for key in OBS_KEYS])
            if not env_obs.isfinite().all():
                raise RuntimeError(
                    f"{name} produced a non-finite simulator observation."
                )
            worst = max(worst, float((env_obs - demo_obs).abs().max()))
    if worst > atol:
        raise RuntimeError(
            f"Demo and environment observations differ by {worst}; check the "
            "robosuite version and observation keys."
        )
    return worst
