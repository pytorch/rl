# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import functools
import importlib.util
import os
from typing import Literal

import numpy as np
import torch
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
from torchrl.envs.libs.gym import default_info_dict_reader, GymWrapper
from torchrl.envs.transforms import (
    Compose,
    DoubleToFloat,
    InitTracker,
    ModuleTransform,
    RewardSum,
    StepCounter,
    SuccessReward,
    TerminateTransform,
    Transform,
    TransformedEnv,
)
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import (
    InterventionModule,
    MLP,
    ProbabilisticActor,
    TanhNormal,
    ValueOperator,
)
from torchrl.objectives import SACLoss, SoftUpdate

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


def make_base_env(cfg, device="cpu"):
    """Robosuite Lift with the same four observation groups the robomimic demos store.

    Importing robosuite switches MUJOCO_GL to egl; the original value is put
    back so that collector worker processes start with the same backend.
    Camera images come from SceneCamera, not from robosuite's renderer.
    """
    if not _has_robosuite:
        raise ImportError(
            "The HIL-SERL recipe needs robosuite (pip install robosuite)."
        )
    gl_backend = os.environ.get("MUJOCO_GL")
    import robosuite
    from robosuite.wrappers import GymWrapper as SuiteGymWrapper

    if gl_backend is not None:
        os.environ["MUJOCO_GL"] = gl_backend

    suite_env = robosuite.make(
        cfg.env.task,
        robots=cfg.env.robot,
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
    if cfg.env.position_only:
        env = TransformedEnv(env, PositionGripperActions())
    return env


class PositionGripperActions(Transform):
    """Gives the policy a 4-D action: a position change and a gripper command.

    Rotation is held at zero. Lift does not need rotation, and HIL-SERL also
    narrows the action space per task. The robot still receives the full
    7-D action.
    """

    def __init__(self):
        super().__init__(in_keys_inv=["action"], out_keys_inv=["action"])

    def _inv_apply_transform(self, action: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [action[..., :3], action.new_zeros(*action.shape[:-1], 3), action[..., 3:]],
            -1,
        )

    def transform_input_spec(self, input_spec):
        input_spec = input_spec.clone()
        spec = input_spec["full_action_spec", "action"]
        input_spec["full_action_spec", "action"] = Bounded(
            -1.0,
            1.0,
            shape=(*spec.shape[:-1], 4),
            dtype=spec.dtype,
            device=spec.device,
        )
        return input_spec


class EpisodeSuccess(Transform):
    """Records whether the simulator reported a success at any step of the episode.

    The training success rate reads it at the end of each episode, so it
    counts the same thing as the evaluation even when a classifier ends the
    episode before or without a true success.
    """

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
    """Renders one camera of a robosuite env with its own MuJoCo renderer.

    robosuite's offscreen renderer opens a new GL context at every hard reset
    and never frees the old one, so a long run leaks memory. This keeps a
    single renderer, replaced (and the old one closed) only when a hard reset
    loads a new model. Collision meshes are hidden, as in robosuite's images.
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
    """Adds a camera image of the scene as ``"pixels"``, at reset and after each step.

    The policy keeps reading the state; the image is for a success classifier
    that reads pixels, as HIL-SERL's classifiers do.
    """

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
    """Predicts task success from the state: an MLP and a threshold.

    Observations are moved to the classifier's device, and its outputs back
    to theirs, as with PixelSuccessClassifier.
    """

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
    """Predicts task success from a camera image: a frozen ResNet-18, an MLP head and a threshold.

    HIL-SERL's classifiers put a small head on a frozen ImageNet-pretrained
    ResNet; train_reward_classifier.py adds random shifts while training the
    head. It reads ``"pixels"`` (see RenderCamera), uint8 images of shape
    ``[..., size, size, 3]``, and keeps the camera it was trained on. Images
    are moved to the classifier's device, and its outputs back to theirs, so
    an env on the CPU can use a classifier on the GPU.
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


def classifier_module(classifier: SuccessClassifier) -> TensorDictModule:
    """The classifier as a module an env can run without owning it.

    The module calls the classifier instead of registering it, so moving the
    env, which TorchRL also does each time a transform reads its parent,
    leaves the classifier on the device the reward-model hook trains it on.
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


def make_env(
    cfg,
    classifier: SuccessClassifier | None = None,
    device="cpu",
    terminate_on_success: bool = True,
):
    """Lift with a success reward from the simulator or from a classifier.

    The success source, the classifier when given and the simulator otherwise,
    decides the reward and ends the episode unless terminate_on_success is
    False. The simulator's own success flag is always kept in the data, for
    evaluation and for finding the classifier's false positives.
    """
    transforms = [DoubleToFloat(), InitTracker()]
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
    transforms += [
        SuccessReward(success_key=success_key),
        EpisodeSuccess(),
    ]
    if terminate_on_success:
        transforms.append(TerminateTransform(lambda next_td: next_td.get(success_key)))
    transforms += [StepCounter(max_steps=cfg.env.max_steps), RewardSum()]
    env = TransformedEnv(make_base_env(cfg, device=device), Compose(*transforms))
    env.set_seed(cfg.env.seed)
    return env


class ScriptedLiftController(nn.Module):
    """A hand-written Lift controller: move above the cube, go down, close, lift.

    It returns a position change and a gripper command between -1 and 1, or the
    full 7-D action with zero rotation when full_pose is True. The arm holds
    still while the fingers close, and lifts while they still hold the cube.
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
        full_pose: bool = False,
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
        self.full_pose = full_pose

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
        if self.full_pose:
            return torch.cat([move, torch.zeros_like(move), grip], -1)
        return torch.cat([move, grip], -1)


class StallIntervener(nn.Module):
    """A simulated human who takes over when the policy gets stuck or wanders off.

    The policy is stuck when the gripper barely moves for stall_steps steps in a
    row, and has wandered off when the gripper is more than workspace_radius
    from the cube. A takeover starts as soon as either happens and lasts at
    most max_takeover steps. Noise is added to the
    controller's actions so the help is imperfect. The takeover state resets at
    the start of each episode, and is rebuilt if the batch shape or device
    changes. It is kept out of the module's buffers so collector weight
    updates never copy it.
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
    return TensorDictModule(
        StallIntervener(
            ScriptedLiftController(full_pose=not cfg.env.position_only),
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

    The loss creates its target-entropy buffer on first use; it is read here
    so the buffer exists before the update is compiled.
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


def make_collector(cfg, policy, device, classifier: SuccessClassifier | None = None):
    """A collector in this process, or in a separate one with collector.async_collection.

    The separate process steps the simulator while this one trains, like
    HIL-SERL's asynchronous actor and learner. Call update_policy_weights_
    after training to send it the new weights.
    """
    kwargs = {
        "frames_per_batch": cfg.collector.frames_per_batch,
        "total_frames": cfg.collector.total_frames,
    }
    if cfg.collector.async_collection:
        return AsyncCollector(
            functools.partial(make_env, cfg, classifier),
            policy,
            device=device,
            env_device=torch.device("cpu"),
            **kwargs,
        )
    return Collector(
        make_env(cfg, classifier=classifier), policy, policy_device=device, **kwargs
    )


def make_policy(actor, cfg) -> TensorDictSequential:
    return TensorDictSequential(actor, InterventionModule(make_intervener(cfg)))


def make_replay_buffer(cfg, device="cpu") -> ReplayBufferEnsemble:
    """A demo buffer and an online buffer. Each batch is half from each.

    Each buffer samples with its own generator seeded from env.seed. Both
    writers track generations, so stored rows can be patched by address with
    update_if_present. Prefetching is turned off on MPS, where sampling from a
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


def demo_length(
    success: torch.Tensor,
    next_data: TensorDictBase,
    classifier: SuccessClassifier | None,
    cut: Literal["simulator", "classifier"],
) -> int:
    """Steps up to the first success, as the simulator or the classifier sees it.

    ``next_data`` holds the observations after each step, read by the
    classifier through its ``in_key``. HIL-SERL ends and labels demos with its
    classifier, so the demos and the online data share one notion of success.
    A demo the chosen source never calls a success is kept whole.
    """
    if cut == "classifier":
        if classifier is None:
            raise ValueError("demos.cut=classifier needs reward.source=classifier.")
        with torch.no_grad():
            _, success = classifier(next_data.get(classifier.in_key))
        success = success.cpu()
    elif cut != "simulator":
        raise ValueError(f"Unknown demo cut {cut!r}.")
    success = success.reshape(-1)
    return int(success.nonzero()[0]) + 1 if success.any() else success.numel()


@torch.no_grad()
def render_demo(suite_env, demo, scene_camera: SceneCamera) -> torch.Tensor:
    """Renders the camera after each step of a robomimic demo, from its saved simulator states.

    The state after step t is the saved state t + 1; the last step, whose
    result is not saved, is replayed from the last saved state.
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


def load_demos(
    path: str,
    num_demos: int,
    *,
    classifier: SuccessClassifier | None = None,
    position_only: bool = False,
    cut: Literal["simulator", "classifier"] = "simulator",
    camera: str | None = None,
    image_size: int = 84,
    render_env=None,
):
    """Loads robomimic Lift demos, each cut at its first success.

    ``cut`` picks who decides the first success: the simulator, or the
    classifier as in HIL-SERL. Rewards and episode ends are then set by the
    same source as the online data: the simulator when no classifier is given,
    the classifier otherwise. With a classifier and the simulator's cut, a
    demo whose states the classifier never calls a success has no reward at
    all. With ``camera`` set, each demo is rendered from its saved simulator
    states in ``render_env`` (the robosuite env the demos were recorded in) and
    stores ``("next", "pixels")``. Demo trajectory ids are negative so they
    never clash with collected ones.
    """
    if not _has_h5py:
        raise ImportError("Loading robomimic demos needs h5py.")
    import h5py

    episodes = []
    scene_camera = SceneCamera(camera, image_size) if camera is not None else None
    with h5py.File(path, "r") as f:
        data = f["data"]
        for k, name in enumerate(_demo_names(data)[:num_demos]):
            demo = data[name]
            obs = torch.cat(
                [torch.as_tensor(demo["obs"][key][()]) for key in DEMO_OBS_KEYS], -1
            ).float()
            next_obs = torch.cat(
                [torch.as_tensor(demo["next_obs"][key][()]) for key in DEMO_OBS_KEYS],
                -1,
            ).float()
            action = torch.as_tensor(demo["actions"][()]).float()
            if position_only:
                action = action[..., [0, 1, 2, 6]]
            success = torch.as_tensor(demo["rewards"][()]).bool().unsqueeze(-1)
            next_data = TensorDict(observation=next_obs, batch_size=[len(next_obs)])
            if camera is not None:
                next_data.set("pixels", render_demo(render_env, demo, scene_camera))
            T = demo_length(success, next_data, classifier, cut)
            episode = TensorDict(
                {
                    "observation": obs[:T],
                    "action": action[:T],
                    "policy_action": action[:T],
                    "intervention": torch.ones(T, 1, dtype=torch.bool),
                    "step_count": torch.arange(T).unsqueeze(-1),
                    ("collector", "traj_ids"): torch.full((T,), -(k + 1)),
                    ("next", "observation"): next_obs[:T],
                    ("next", "success"): success[:T],
                },
                [T],
            )
            if camera is not None:
                episode.set(("next", "pixels"), next_data.get("pixels")[:T])
            episodes.append(episode)
    if scene_camera is not None:
        scene_camera.close()
    demos = torch.cat(episodes)
    return relabel(demos, classifier)


@torch.no_grad()
def collect_scripted_demos(
    cfg, num_demos: int, *, classifier: SuccessClassifier | None = None
):
    """Records demos with the scripted controller, in the same format as load_demos.

    Used when no robomimic file is given, for example in CI. With
    ``demos.cut=classifier`` the episode keeps running after the simulator's
    success, so the classifier can end the demo later than the simulator.
    """
    env = make_env(cfg, terminate_on_success=cfg.demos.cut != "classifier")
    policy = TensorDictModule(
        ScriptedLiftController(full_pose=not cfg.env.position_only),
        in_keys=["observation"],
        out_keys=["action"],
    )
    episodes = []
    for k in range(num_demos):
        rollout = env.rollout(cfg.env.max_steps, policy, break_when_any_done=True)
        T = demo_length(
            rollout["next", "success"], rollout["next"], classifier, cfg.demos.cut
        )
        rollout = rollout[:T]
        episodes.append(
            TensorDict(
                {
                    "observation": rollout["observation"],
                    "action": rollout["action"],
                    "policy_action": rollout["action"],
                    "intervention": torch.ones(T, 1, dtype=torch.bool),
                    "step_count": torch.arange(T).unsqueeze(-1),
                    ("collector", "traj_ids"): torch.full((T,), -(k + 1)),
                    ("next", "observation"): rollout["next", "observation"],
                    ("next", "success"): rollout["next", "success"],
                    ("next", "truncated"): rollout["next", "truncated"],
                },
                [T],
            )
        )
        if cfg.env.camera is not None:
            episodes[-1].set(("next", "pixels"), rollout["next", "pixels"])
    env.close()
    return relabel(torch.cat(episodes), classifier)


def make_demos(cfg, classifier: SuccessClassifier | None = None):
    """Loads robomimic demos if a path is set, and records scripted demos otherwise."""
    if cfg.demos.path is None:
        return collect_scripted_demos(cfg, cfg.demos.num_demos, classifier=classifier)
    check_obs_alignment(cfg, cfg.demos.path)
    render_env = make_base_env(cfg) if cfg.env.camera is not None else None
    try:
        return load_demos(
            cfg.demos.path,
            cfg.demos.num_demos,
            classifier=classifier,
            position_only=cfg.env.position_only,
            cut=cfg.demos.cut,
            camera=cfg.env.camera,
            image_size=cfg.env.image_size,
            render_env=_suite_env(render_env) if render_env is not None else None,
        )
    finally:
        if render_env is not None:
            render_env.close()


@torch.no_grad()
def relabel(data: TensorDictBase, classifier: SuccessClassifier | None):
    """Sets the reward and episode-end flags from the chosen success source."""
    if classifier is None:
        pred = data.get(("next", "success"))
        prob = pred.float()
    else:
        prob, pred = classifier(data.get(("next", classifier.in_key)))
    data.set(("next", "success_prob"), prob)
    data.set(("next", "reward"), pred.float())
    data.set(("next", "terminated"), pred.clone())
    truncated = data.get(("next", "truncated"), torch.zeros_like(pred))
    data.set(("next", "truncated"), truncated)
    data.set(("next", "done"), pred | truncated)
    return data


@torch.no_grad()
def evaluate(
    env,
    actor,
    episodes: int,
    max_steps: int,
    classifier: SuccessClassifier | None = None,
) -> TensorDictBase:
    """Runs deterministic episodes and averages their true success and length.

    The env must not end episodes at a success, so that a classifier that
    fires a few frames after the simulator still gets to. The predicted success
    is whether the classifier fires during the episode when one is given, and
    the simulator's verdict otherwise. The length counts the steps up to the
    first true success, or the whole episode without one.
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
                _, predicted = classifier(rollout["next", classifier.in_key])
        length = torch.where(
            success.any(), success.float().argmax() + 1, success.numel()
        )
        results.append(
            TensorDict(
                {
                    "success": success.any().float(),
                    "length": length.float(),
                    "predicted_success": predicted.any().float(),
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

    env = make_base_env(cfg)
    suite = _suite_env(env)
    worst = 0.0
    with h5py.File(path, "r") as f:
        data = f["data"]
        for name in _demo_names(data)[:num_demos]:
            demo = data[name]
            suite.reset_from_xml_string(suite.edit_model_xml(demo.attrs["model_file"]))
            suite.sim.reset()
            suite.sim.set_state_from_flattened(demo["states"][0])
            suite.sim.forward()
            obs = suite._get_observations(force_update=True)
            env_obs = torch.cat([torch.as_tensor(obs[key]) for key in OBS_KEYS])
            demo_obs = torch.cat(
                [torch.as_tensor(demo["obs"][key][0]) for key in DEMO_OBS_KEYS]
            )
            worst = max(worst, float((env_obs - demo_obs).abs().max()))
    env.close()
    if worst > atol:
        raise RuntimeError(
            f"Demo and environment observations differ by {worst}; check the "
            "robosuite version and observation keys."
        )
    return worst
