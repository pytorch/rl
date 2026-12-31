# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TYPE_CHECKING

import torch

from tensordict.nn import TensorDictModuleBase
from torchrl.collectors import BaseCollector
from torchrl.data import Categorical, Composite, OneHot
from torchrl.modules import TdMpc2Planner
from torchrl.objectives import TdMpc2Loss
from torchrl.objectives.common import LossModule
from torchrl.objectives.utils import TargetNetUpdater
from torchrl.objectives.value.advantages import GAE
from torchrl.trainers import OptimizationStepper, TrainerHookBase
from torchrl.trainers.algorithms.a2c import A2CTrainer
from torchrl.trainers.algorithms.configs.common import _normalize_hydra_key, ConfigBase
from torchrl.trainers.algorithms.cql import CQLTrainer
from torchrl.trainers.algorithms.ddpg import DDPGTrainer
from torchrl.trainers.algorithms.dqn import DQNTrainer
from torchrl.trainers.algorithms.fql import FQLTrainer
from torchrl.trainers.algorithms.grpo import GRPOTrainer
from torchrl.trainers.algorithms.iql import IQLTrainer
from torchrl.trainers.algorithms.offline_to_online import OfflineToOnlineTrainer
from torchrl.trainers.algorithms.ppo import PPOTrainer
from torchrl.trainers.algorithms.reinforce import ReinforceTrainer
from torchrl.trainers.algorithms.sac import SACOptimizationStepper, SACTrainer
from torchrl.trainers.algorithms.td3 import TD3Trainer
from torchrl.trainers.algorithms.tdmpc2 import TdMpc2OptimizationStepper, TdMpc2Trainer

if TYPE_CHECKING:
    _LearnerBackend = Literal["local", "ray"]
    _Telemetry = Literal["minimal", "standard"]
else:
    # OmegaConf structured configs do not support Literal on all supported versions.
    _LearnerBackend = str
    _Telemetry = str


@dataclass
class TrainerConfig(ConfigBase):
    """Base configuration class for trainers."""

    def __post_init__(self) -> None:
        """Post-initialization hook for trainer configurations."""


@dataclass
class FQLTrainerConfig(TrainerConfig):
    """Hydra configuration for :class:`~torchrl.trainers.algorithms.FQLTrainer`.

    Optimizer and target updater configurations should be partials: they receive
    the instantiated loss parameters and loss module, respectively.
    """

    loss_module: Any
    optimizer: Any
    replay_buffer: Any
    target_net_updater: Any
    offline_steps: int
    collector: Any = None
    total_frames: int = 0
    device: str | None = None
    batch_size: int | None = None
    compile_loss: bool = False
    logger: Any = None
    clip_grad_norm: bool = True
    clip_norm: float | None = None
    progress_bar: bool = False
    seed: int | None = None
    save_trainer_interval: int = 10000
    log_interval: int = 10000
    save_trainer_file: Any = None
    checkpoint: Any = None
    checkpoint_rotation: Any = None
    checkpoint_metadata: Any = None
    log_timings: bool = False
    auto_log_optim_steps: bool = True
    hooks: list[Any] | None = None
    _target_: str = "torchrl.trainers.algorithms.configs.trainers.make_fql_trainer"


def make_fql_trainer(
    *, loss_module, optimizer, target_net_updater, hooks=None, **kwargs
) -> FQLTrainer:
    """Connect FQL optimizer and target updater partials to their shared loss."""
    if not isinstance(optimizer, torch.optim.Optimizer):
        optimizer = optimizer(params=loss_module.parameters())
    if not isinstance(target_net_updater, TargetNetUpdater):
        target_net_updater = target_net_updater(loss_module)
    trainer = FQLTrainer(
        loss_module=loss_module,
        optimizer=optimizer,
        target_net_updater=target_net_updater,
        **kwargs,
    )
    _register_trainer_hooks(trainer, hooks)
    return trainer


def _register_trainer_hooks(trainer: Any, hooks: list[Any] | None) -> None:
    if hooks is None:
        return
    for index, hook in enumerate(hooks):
        if not isinstance(hook, TrainerHookBase):
            raise TypeError(
                "trainer hooks must be TrainerHookBase instances with a "
                f"register(trainer) method, got {type(hook)} at index {index}."
            )
        hook.register(trainer)


@dataclass
class SACTrainerConfig(TrainerConfig):
    """Hydra configuration for :class:`~torchrl.trainers.algorithms.SACTrainer`.

    Exposes the trainer's constructor arguments. Setting ``actor_update_interval``
    or ``optimizer_critic``, ``optimizer_actor`` or ``optimizer_alpha`` builds a
    :class:`~torchrl.trainers.algorithms.SACOptimizationStepper`. Each optimizer
    factory receives parameters from the instantiated loss; ``optimizer`` is the
    fallback factory. Critics include SAC v1's value network, and a temperature
    optimizer is built only for trainable ``log_alpha``. Alternatively, supply
    ``optimization_stepper`` without any optimizer fields or interval.

    ``collector_policy`` accepts a module sharing the loss's actor parameters or
    a factory called with that actor, such as a Hydra ``_partial_`` that wraps it
    in an exploration policy.
    """

    collector: Any
    total_frames: int
    optim_steps_per_batch: int | None
    loss_module: Any
    optimizer: Any
    logger: Any
    save_trainer_file: Any
    replay_buffer: Any
    frame_skip: int = 1
    clip_grad_norm: bool = True
    clip_norm: float | None = None
    progress_bar: bool = True
    seed: int | None = None
    save_trainer_interval: int = 10000
    log_interval: int = 10000
    create_env_fn: Any = None
    actor_network: Any = None
    critic_network: Any = None
    target_net_updater: Any = None
    async_collection: bool = False
    log_timings: bool = False
    auto_log_optim_steps: bool = True
    batch_size: int | None = None
    learner_backend: _LearnerBackend = "local"
    learner_backend_options: dict[str, Any] | None = None
    learner_poll_interval: float = 0.05
    enable_logging: bool = True
    log_rewards: bool = True
    log_actions: bool = True
    log_observations: bool = False
    done_key: Any = "done"
    terminated_key: Any = "terminated"
    reward_key: Any = "reward"
    episode_reward_key: Any = "reward_sum"
    action_key: Any = "action"
    observation_key: Any = "observation"
    hooks: list[Any] | None = None
    checkpoint: Any = None
    checkpoint_rotation: Any = None
    checkpoint_metadata: Any = None
    optimization_stepper: Any = None
    collector_policy: Any = None
    optimizer_critic: Any = None
    optimizer_actor: Any = None
    optimizer_alpha: Any = None
    actor_update_interval: int | None = None

    _target_: str = "torchrl.trainers.algorithms.configs.trainers._make_sac_trainer"

    def __post_init__(self) -> None:
        """Post-initialization hook for SAC trainer configuration."""
        super().__post_init__()


def _sac_optimizer(
    factory: Any, params: list[torch.nn.Parameter], name: str
) -> torch.optim.Optimizer:
    if factory is None or isinstance(factory, torch.optim.Optimizer):
        raise TypeError(
            f"{name} must be an optimizer partial taking params to build the SAC "
            f"stepper from the loss module, got {type(factory)}."
        )
    return factory(params=params)


def _make_sac_optimization(
    loss_module: LossModule,
    *,
    optimizer: Any,
    optimizer_critic: Any,
    optimizer_actor: Any,
    optimizer_alpha: Any,
    actor_update_interval: int | None,
    optimization_stepper: OptimizationStepper | None,
) -> tuple[torch.optim.Optimizer | None, OptimizationStepper | None]:
    """Return the SAC optimizer or stepper, with every optimizer bound to ``loss_module``."""
    stepper_fields = (
        optimizer_critic,
        optimizer_actor,
        optimizer_alpha,
        actor_update_interval,
    )
    if optimization_stepper is not None:
        if optimizer is not None or any(f is not None for f in stepper_fields):
            raise ValueError(
                "Provide optimization_stepper or optimizer, optimizer_critic, "
                "optimizer_actor, optimizer_alpha and actor_update_interval, not both."
            )
        if isinstance(optimization_stepper, SACOptimizationStepper):
            loss_params = {id(p) for p in loss_module.parameters()}
            optimizers = (
                optimization_stepper.critic_optimizer,
                optimization_stepper.actor_optimizer,
                optimization_stepper.alpha_optimizer,
            )
            if any(
                id(p) not in loss_params
                for opt in optimizers
                if opt is not None
                for group in opt.param_groups
                for p in group["params"]
            ):
                raise ValueError(
                    "optimization_stepper has optimizers over parameters that are "
                    "not in the trainer's loss_module. Set actor_update_interval "
                    "to build the stepper from the loss module instead."
                )
        return None, optimization_stepper
    if all(f is None for f in stepper_fields):
        if optimizer is not None and not isinstance(optimizer, torch.optim.Optimizer):
            optimizer = optimizer(params=loss_module.parameters())
        return optimizer, None
    critic_params = list(loss_module.qvalue_network_params.flatten_keys().values())
    value_params = getattr(loss_module, "value_network_params", None)
    if value_params is not None:
        critic_params += list(value_params.flatten_keys().values())
    critic_optimizer = _sac_optimizer(
        optimizer if optimizer_critic is None else optimizer_critic,
        critic_params,
        "optimizer_critic",
    )
    actor_optimizer = _sac_optimizer(
        optimizer if optimizer_actor is None else optimizer_actor,
        list(loss_module.actor_network_params.flatten_keys().values()),
        "optimizer_actor",
    )
    alpha_optimizer = None
    if loss_module.log_alpha.requires_grad:
        alpha_optimizer = _sac_optimizer(
            optimizer if optimizer_alpha is None else optimizer_alpha,
            [loss_module.log_alpha],
            "optimizer_alpha",
        )
    if actor_update_interval is None:
        actor_update_interval = 1
    return None, SACOptimizationStepper(
        critic_optimizer,
        actor_optimizer,
        alpha_optimizer,
        actor_update_interval=actor_update_interval,
    )


def _make_collector_policy(
    collector_policy: Any, loss_module: LossModule
) -> torch.nn.Module | None:
    """Return the collector policy, calling a factory with the loss module's actor."""
    if collector_policy is None or isinstance(collector_policy, torch.nn.Module):
        return collector_policy
    return collector_policy(loss_module.actor_network)


def _make_sac_trainer(*args, **kwargs) -> SACTrainer:
    from torchrl.trainers.trainers import Logger

    collector = kwargs.pop("collector")
    total_frames = kwargs.pop("total_frames")
    if total_frames is None:
        total_frames = collector.total_frames
    frame_skip = kwargs.pop("frame_skip", 1)
    optim_steps_per_batch = kwargs.pop("optim_steps_per_batch", 1)
    loss_module = kwargs.pop("loss_module")
    optimizer = kwargs.pop("optimizer")
    logger = kwargs.pop("logger")
    clip_grad_norm = kwargs.pop("clip_grad_norm", True)
    clip_norm = kwargs.pop("clip_norm")
    progress_bar = kwargs.pop("progress_bar", True)
    replay_buffer = kwargs.pop("replay_buffer")
    save_trainer_interval = kwargs.pop("save_trainer_interval", 10000)
    log_interval = kwargs.pop("log_interval", 10000)
    save_trainer_file = kwargs.pop("save_trainer_file")
    checkpoint = kwargs.pop("checkpoint", None)
    checkpoint_rotation = kwargs.pop("checkpoint_rotation", None)
    checkpoint_metadata = kwargs.pop("checkpoint_metadata", None)
    seed = kwargs.pop("seed")
    actor_network = kwargs.pop("actor_network")
    critic_network = kwargs.pop("critic_network")
    kwargs.pop("create_env_fn")
    target_net_updater = kwargs.pop("target_net_updater")
    async_collection = kwargs.pop("async_collection", False)
    log_timings = kwargs.pop("log_timings", False)
    auto_log_optim_steps = kwargs.pop("auto_log_optim_steps", True)
    batch_size = kwargs.pop("batch_size", None)
    learner_backend = kwargs.pop("learner_backend", "local")
    learner_backend_options = kwargs.pop("learner_backend_options", None)
    learner_poll_interval = kwargs.pop("learner_poll_interval", 0.05)
    enable_logging = kwargs.pop("enable_logging", True)
    log_rewards = kwargs.pop("log_rewards", True)
    log_actions = kwargs.pop("log_actions", True)
    log_observations = kwargs.pop("log_observations", False)
    done_key = _normalize_hydra_key(kwargs.pop("done_key", "done"))
    terminated_key = _normalize_hydra_key(kwargs.pop("terminated_key", "terminated"))
    reward_key = _normalize_hydra_key(kwargs.pop("reward_key", "reward"))
    episode_reward_key = _normalize_hydra_key(
        kwargs.pop("episode_reward_key", "reward_sum")
    )
    action_key = _normalize_hydra_key(kwargs.pop("action_key", "action"))
    observation_key = _normalize_hydra_key(kwargs.pop("observation_key", "observation"))
    hooks = kwargs.pop("hooks", None)
    optimization_stepper = kwargs.pop("optimization_stepper", None)
    collector_policy = kwargs.pop("collector_policy", None)
    optimizer_critic = kwargs.pop("optimizer_critic", None)
    optimizer_actor = kwargs.pop("optimizer_actor", None)
    optimizer_alpha = kwargs.pop("optimizer_alpha", None)
    actor_update_interval = kwargs.pop("actor_update_interval", None)

    # Instantiate networks first
    if actor_network is not None and not isinstance(actor_network, torch.nn.Module):
        actor_network = actor_network()
    if critic_network is not None and not isinstance(critic_network, torch.nn.Module):
        critic_network = critic_network()

    if not isinstance(collector, BaseCollector):
        # then it's a partial config
        if not async_collection:
            collector = collector()
        elif replay_buffer is not None:
            collector = collector(replay_buffer=replay_buffer)
    elif getattr(collector, "replay_buffer", None) is None:
        if async_collection and (
            collector.replay_buffer is None or replay_buffer is None
        ):
            raise ValueError(
                "replay_buffer must be provided when async_collection is True"
            )

    if not isinstance(loss_module, LossModule):
        # then it's a partial config
        loss_module = loss_module(
            actor_network=actor_network, critic_network=critic_network
        )
    if target_net_updater is None:
        raise ValueError("SACTrainerConfig requires target_net_updater.")
    if not isinstance(target_net_updater, TargetNetUpdater):
        # target_net_updater must be a partial taking the loss as input
        target_net_updater = target_net_updater(loss_module)
    optimizer, optimization_stepper = _make_sac_optimization(
        loss_module,
        optimizer=optimizer,
        optimizer_critic=optimizer_critic,
        optimizer_actor=optimizer_actor,
        optimizer_alpha=optimizer_alpha,
        actor_update_interval=actor_update_interval,
        optimization_stepper=optimization_stepper,
    )
    collector_policy = _make_collector_policy(collector_policy, loss_module)

    # Quick instance checks
    if not isinstance(collector, BaseCollector):
        raise ValueError(f"collector must be a BaseCollector, got {type(collector)}")
    if not isinstance(loss_module, LossModule):
        raise ValueError(f"loss_module must be a LossModule, got {type(loss_module)}")
    if optimization_stepper is None and not isinstance(
        optimizer, torch.optim.Optimizer
    ):
        raise ValueError(
            f"optimizer must be a torch.optim.Optimizer, got {type(optimizer)}"
        )
    if not isinstance(logger, Logger) and logger is not None:
        raise ValueError(f"logger must be a Logger, got {type(logger)}")

    trainer = SACTrainer(
        collector=collector,
        total_frames=total_frames,
        frame_skip=frame_skip,
        optim_steps_per_batch=optim_steps_per_batch,
        loss_module=loss_module,
        optimizer=optimizer,
        optimization_stepper=optimization_stepper,
        collector_policy=collector_policy,
        logger=logger,
        clip_grad_norm=clip_grad_norm,
        clip_norm=clip_norm,
        progress_bar=progress_bar,
        seed=seed,
        save_trainer_interval=save_trainer_interval,
        log_interval=log_interval,
        save_trainer_file=save_trainer_file,
        checkpoint=checkpoint,
        checkpoint_rotation=checkpoint_rotation,
        checkpoint_metadata=checkpoint_metadata,
        replay_buffer=replay_buffer,
        batch_size=batch_size,
        learner_backend=learner_backend,
        learner_backend_options=learner_backend_options,
        learner_poll_interval=learner_poll_interval,
        enable_logging=enable_logging,
        log_rewards=log_rewards,
        log_actions=log_actions,
        log_observations=log_observations,
        target_net_updater=target_net_updater,
        async_collection=async_collection,
        log_timings=log_timings,
        auto_log_optim_steps=auto_log_optim_steps,
        done_key=done_key,
        terminated_key=terminated_key,
        reward_key=reward_key,
        episode_reward_key=episode_reward_key,
        action_key=action_key,
        observation_key=observation_key,
    )
    _register_trainer_hooks(trainer, hooks)
    return trainer


@dataclass
class OfflineToOnlineTrainerConfig(SACTrainerConfig):
    """Hydra configuration for :class:`~torchrl.trainers.algorithms.OfflineToOnlineTrainer`.

    Every kwarg accepted by ``OfflineToOnlineTrainer.__init__`` is exposed as a
    field here, with SAC network-construction helper fields inherited from
    :class:`SACTrainerConfig`.
    """

    anneal_frames: int | None = None
    offline_steps: int = 0
    device: str | None = None
    compile_loss: bool = False
    offline_copy_key: Any = None

    _target_: str = (
        "torchrl.trainers.algorithms.configs.trainers._make_offline_to_online_trainer"
    )

    def __post_init__(self) -> None:
        """Post-initialization hook for offline-to-online trainer configuration."""
        super().__post_init__()


def _make_offline_to_online_trainer(*args, **kwargs) -> OfflineToOnlineTrainer:
    from torchrl.trainers.trainers import Logger

    collector = kwargs.pop("collector")
    total_frames = kwargs.pop("total_frames")
    if total_frames is None:
        total_frames = collector.total_frames
    frame_skip = kwargs.pop("frame_skip", 1)
    optim_steps_per_batch = kwargs.pop("optim_steps_per_batch", 1)
    loss_module = kwargs.pop("loss_module")
    optimizer = kwargs.pop("optimizer")
    logger = kwargs.pop("logger")
    clip_grad_norm = kwargs.pop("clip_grad_norm", True)
    clip_norm = kwargs.pop("clip_norm")
    progress_bar = kwargs.pop("progress_bar", True)
    replay_buffer = kwargs.pop("replay_buffer")
    save_trainer_interval = kwargs.pop("save_trainer_interval", 10000)
    log_interval = kwargs.pop("log_interval", 10000)
    save_trainer_file = kwargs.pop("save_trainer_file")
    checkpoint = kwargs.pop("checkpoint", None)
    checkpoint_rotation = kwargs.pop("checkpoint_rotation", None)
    checkpoint_metadata = kwargs.pop("checkpoint_metadata", None)
    seed = kwargs.pop("seed")
    actor_network = kwargs.pop("actor_network")
    critic_network = kwargs.pop("critic_network")
    kwargs.pop("create_env_fn")
    target_net_updater = kwargs.pop("target_net_updater")
    async_collection = kwargs.pop("async_collection", False)
    if async_collection:
        raise ValueError("OfflineToOnlineTrainer does not support async_collection.")
    log_timings = kwargs.pop("log_timings", False)
    auto_log_optim_steps = kwargs.pop("auto_log_optim_steps", True)
    batch_size = kwargs.pop("batch_size", None)
    anneal_frames = kwargs.pop("anneal_frames", None)
    offline_steps = kwargs.pop("offline_steps", 0)
    device = kwargs.pop("device", None)
    compile_loss = kwargs.pop("compile_loss", False)
    offline_copy_key = kwargs.pop("offline_copy_key", None)
    if offline_copy_key is not None:
        offline_copy_key = _normalize_hydra_key(offline_copy_key)
    enable_logging = kwargs.pop("enable_logging", True)
    log_rewards = kwargs.pop("log_rewards", True)
    log_actions = kwargs.pop("log_actions", True)
    log_observations = kwargs.pop("log_observations", False)
    done_key = _normalize_hydra_key(kwargs.pop("done_key", "done"))
    terminated_key = _normalize_hydra_key(kwargs.pop("terminated_key", "terminated"))
    reward_key = _normalize_hydra_key(kwargs.pop("reward_key", "reward"))
    episode_reward_key = _normalize_hydra_key(
        kwargs.pop("episode_reward_key", "reward_sum")
    )
    action_key = _normalize_hydra_key(kwargs.pop("action_key", "action"))
    observation_key = _normalize_hydra_key(kwargs.pop("observation_key", "observation"))
    hooks = kwargs.pop("hooks", None)
    optimization_stepper = kwargs.pop("optimization_stepper", None)
    collector_policy = kwargs.pop("collector_policy", None)
    optimizer_critic = kwargs.pop("optimizer_critic", None)
    optimizer_actor = kwargs.pop("optimizer_actor", None)
    optimizer_alpha = kwargs.pop("optimizer_alpha", None)
    actor_update_interval = kwargs.pop("actor_update_interval", None)

    # Instantiate networks first
    if actor_network is not None and not isinstance(actor_network, torch.nn.Module):
        actor_network = actor_network()
    if critic_network is not None and not isinstance(critic_network, torch.nn.Module):
        critic_network = critic_network()

    if (
        collector is not None
        and not isinstance(collector, BaseCollector)
        and not offline_steps
    ):
        collector = collector()

    if not isinstance(loss_module, LossModule):
        # then it's a partial config
        loss_module = loss_module(
            actor_network=actor_network, critic_network=critic_network
        )
    if target_net_updater is not None and not isinstance(
        target_net_updater, TargetNetUpdater
    ):
        # target_net_updater must be a partial taking the loss as input
        target_net_updater = target_net_updater(loss_module)
    optimizer, optimization_stepper = _make_sac_optimization(
        loss_module,
        optimizer=optimizer,
        optimizer_critic=optimizer_critic,
        optimizer_actor=optimizer_actor,
        optimizer_alpha=optimizer_alpha,
        actor_update_interval=actor_update_interval,
        optimization_stepper=optimization_stepper,
    )
    collector_policy = _make_collector_policy(collector_policy, loss_module)

    # Quick instance checks
    if (
        collector is not None
        and not isinstance(collector, BaseCollector)
        and not callable(collector)
    ):
        raise ValueError(
            f"collector must be a BaseCollector or factory, got {type(collector)}"
        )
    if not isinstance(loss_module, LossModule):
        raise ValueError(f"loss_module must be a LossModule, got {type(loss_module)}")
    if optimization_stepper is None and not isinstance(
        optimizer, torch.optim.Optimizer
    ):
        raise ValueError(
            f"optimizer must be a torch.optim.Optimizer, got {type(optimizer)}"
        )
    if not isinstance(logger, Logger) and logger is not None:
        raise ValueError(f"logger must be a Logger, got {type(logger)}")

    trainer = OfflineToOnlineTrainer(
        collector=collector,
        total_frames=total_frames,
        frame_skip=frame_skip,
        optim_steps_per_batch=optim_steps_per_batch,
        loss_module=loss_module,
        replay_buffer=replay_buffer,
        anneal_frames=anneal_frames,
        offline_steps=offline_steps,
        device=device,
        compile_loss=compile_loss,
        batch_size=batch_size,
        offline_copy_key=offline_copy_key,
        optimizer=optimizer,
        optimization_stepper=optimization_stepper,
        collector_policy=collector_policy,
        logger=logger,
        clip_grad_norm=clip_grad_norm,
        clip_norm=clip_norm,
        progress_bar=progress_bar,
        seed=seed,
        save_trainer_interval=save_trainer_interval,
        log_interval=log_interval,
        save_trainer_file=save_trainer_file,
        checkpoint=checkpoint,
        checkpoint_rotation=checkpoint_rotation,
        checkpoint_metadata=checkpoint_metadata,
        enable_logging=enable_logging,
        log_rewards=log_rewards,
        log_actions=log_actions,
        log_observations=log_observations,
        target_net_updater=target_net_updater,
        async_collection=async_collection,
        log_timings=log_timings,
        auto_log_optim_steps=auto_log_optim_steps,
        done_key=done_key,
        terminated_key=terminated_key,
        reward_key=reward_key,
        episode_reward_key=episode_reward_key,
        action_key=action_key,
        observation_key=observation_key,
    )
    _register_trainer_hooks(trainer, hooks)
    return trainer


@dataclass
class OnPolicyTrainerConfig(TrainerConfig):
    """Base Hydra configuration for on-policy trainers.

    Exposes every kwarg accepted by
    :class:`~torchrl.trainers.algorithms.OnPolicyTrainer` as a field. Algorithm
    configs (:class:`PPOTrainerConfig`, :class:`A2CTrainerConfig`,
    :class:`ReinforceTrainerConfig`) subclass it, overriding only the
    algorithm-specific defaults and the factory ``_target_``.

    Args:
        collector: The data collector for gathering training data.
        total_frames: Total number of frames to train for.
        optim_steps_per_batch: Number of optimization steps per batch.
        loss_module: The loss module for computing policy and value losses.
        optimizer: The optimizer for training.
        logger: Logger for tracking training metrics.
        save_trainer_file: File path for saving trainer state.
        replay_buffer: Replay buffer for storing data.
        frame_skip: Frame skip value for the environment. Default: 1.
        clip_grad_norm: Whether to clip gradient norms. Default: True.
        clip_norm: Maximum gradient norm value.
        progress_bar: Whether to show a progress bar. Default: True.
        seed: Random seed for reproducibility.
        save_trainer_interval: Interval for saving trainer state. Default: 10000.
        log_interval: Interval for logging metrics. Default: 10000.
        create_env_fn: Environment creation function.
        actor_network: Actor network configuration.
        critic_network: Critic network configuration.
        num_epochs: Number of epochs per batch.
        async_collection: Whether to use async collection. Default: False.
        add_gae: Whether to add GAE computation. Default: True.
        gae: Custom GAE module configuration.
        lr_scheduler: Learning-rate scheduler (or a partial configuration taking
            the optimizer as input), stepped once per collected batch via
            :class:`~torchrl.trainers.LRSchedulerHook`.
        target_net_updater: Target-parameter updater (or a partial configuration
            taking the loss module as input, e.g. ``SoftUpdateConfig``), stepped
            after every optimizer step. Pair it with ``PPOLossConfig(delay_actor=True)``
            for PPO-EWMA.
        weight_update_map: Mapping from collector destination paths to trainer source paths.
            Required if collector has weight_sync_schemes configured.
            Example: ``{"policy": "loss_module.actor_network", "replay_buffer.transforms[0]": "loss_module.critic_network"}``.
        log_timings: Whether to automatically log timing information for all hooks.
            If True, timing metrics will be logged to the logger (e.g., wandb, tensorboard)
            with prefix "time/" (e.g., "time/hook/UpdateWeights"). Default: False.
        auto_log_optim_steps: Whether to log the number of optimization steps after
            each optimization loop. Default: True.
        batch_size: Unused by on-policy trainers; set the batch size on the replay
            buffer instead.
        gamma: Discount factor for the default GAE module. Default: 0.99.
        lmbda: Lambda parameter for the default GAE module. Default: 0.95.
        enable_logging: Whether to enable logging. Default: True.
        log_rewards: Whether to log rewards. Default: True.
        log_actions: Whether to log actions. Default: True.
        log_observations: Whether to log observations. Default: False.
        done_key: Done key used by GAE, losses, and logging. Default: "done".
        terminated_key: Terminated key used by GAE, losses, and logging. Default: "terminated".
        reward_key: Reward key used by GAE, losses, and logging. Default: "reward".
        episode_reward_key: Episode reward key used for cumulative reward logging. Default: "reward".
        action_key: Action key used by losses and logging. Default: "action".
        observation_key: Observation key used for logging. Default: "observation".
        telemetry: Diagnostic telemetry level. ``"minimal"`` preserves the
            legacy metric set and overhead; ``"standard"`` adds namespaced
            training diagnostics. Default: ``"standard"``.
        hooks: List of :class:`~torchrl.trainers.TrainerHookBase` instances to
            register on the trainer after construction.
    """

    collector: Any
    total_frames: int
    optim_steps_per_batch: int | None
    loss_module: Any
    optimizer: Any
    logger: Any
    save_trainer_file: Any
    replay_buffer: Any
    frame_skip: int = 1
    clip_grad_norm: bool = True
    clip_norm: float | None = None
    progress_bar: bool = True
    seed: int | None = None
    save_trainer_interval: int = 10000
    log_interval: int = 10000
    create_env_fn: Any = None
    actor_network: Any = None
    critic_network: Any = None
    num_epochs: int = 1
    async_collection: bool = False
    add_gae: bool = True
    gae: Any = None
    lr_scheduler: Any = None
    target_net_updater: Any = None
    # ``Any`` rather than ``dict[str, str] | None``: OmegaConf cannot merge a
    # mapping into a typed optional-dict field whose default is ``None``
    weight_update_map: Any = None
    log_timings: bool = False
    auto_log_optim_steps: bool = True
    batch_size: int | None = None
    gamma: float = 0.99
    lmbda: float = 0.95
    enable_logging: bool = True
    log_rewards: bool = True
    log_actions: bool = True
    log_observations: bool = False
    done_key: Any = "done"
    terminated_key: Any = "terminated"
    reward_key: Any = "reward"
    episode_reward_key: Any = "reward"
    action_key: Any = "action"
    observation_key: Any = "observation"
    telemetry: _Telemetry = "standard"
    hooks: list[Any] | None = None
    checkpoint: Any = None
    checkpoint_rotation: Any = None
    checkpoint_metadata: Any = None

    def __post_init__(self) -> None:
        """Post-initialization hook for on-policy trainer configurations."""
        super().__post_init__()


@dataclass
class PPOTrainerConfig(OnPolicyTrainerConfig):
    """Hydra configuration for :class:`~torchrl.trainers.algorithms.PPOTrainer`.

    Every kwarg accepted by ``PPOTrainer.__init__`` is exposed as a field here;
    see :class:`OnPolicyTrainerConfig` for the full field list. PPO defaults to
    4 optimization epochs per collected batch.
    """

    num_epochs: int = 4

    _target_: str = "torchrl.trainers.algorithms.configs.trainers._make_ppo_trainer"


@dataclass
class A2CTrainerConfig(OnPolicyTrainerConfig):
    """Hydra configuration for :class:`~torchrl.trainers.algorithms.A2CTrainer`.

    Every kwarg accepted by ``A2CTrainer.__init__`` is exposed as a field here;
    see :class:`OnPolicyTrainerConfig` for the full field list. A2C performs a
    single optimization pass over each collected batch (``num_epochs=1``).
    """

    _target_: str = "torchrl.trainers.algorithms.configs.trainers._make_a2c_trainer"


@dataclass
class ReinforceTrainerConfig(OnPolicyTrainerConfig):
    """Hydra configuration for :class:`~torchrl.trainers.algorithms.ReinforceTrainer`.

    Every kwarg accepted by ``ReinforceTrainer.__init__`` is exposed as a field
    here; see :class:`OnPolicyTrainerConfig` for the full field list. REINFORCE
    performs a single optimization pass over each collected batch
    (``num_epochs=1``).
    """

    _target_: str = (
        "torchrl.trainers.algorithms.configs.trainers._make_reinforce_trainer"
    )


def _make_onpolicy_trainer(trainer_cls, *args, **kwargs):
    from torchrl.trainers.trainers import Logger

    collector = kwargs.pop("collector")
    total_frames = kwargs.pop("total_frames")
    if total_frames is None:
        total_frames = collector.total_frames
    frame_skip = kwargs.pop("frame_skip", 1)
    optim_steps_per_batch = kwargs.pop("optim_steps_per_batch", 1)
    loss_module = kwargs.pop("loss_module")
    optimizer = kwargs.pop("optimizer")
    logger = kwargs.pop("logger", None)
    clip_grad_norm = kwargs.pop("clip_grad_norm", True)
    clip_norm = kwargs.pop("clip_norm", None)
    progress_bar = kwargs.pop("progress_bar", True)
    replay_buffer = kwargs.pop("replay_buffer", None)
    save_trainer_interval = kwargs.pop("save_trainer_interval", 10000)
    log_interval = kwargs.pop("log_interval", 10000)
    save_trainer_file = kwargs.pop("save_trainer_file", None)
    checkpoint = kwargs.pop("checkpoint", None)
    checkpoint_rotation = kwargs.pop("checkpoint_rotation", None)
    checkpoint_metadata = kwargs.pop("checkpoint_metadata", None)
    seed = kwargs.pop("seed", None)
    actor_network = kwargs.pop("actor_network", None)
    critic_network = kwargs.pop("critic_network", None)
    add_gae = kwargs.pop("add_gae", True)
    gae = kwargs.pop("gae", None)
    kwargs.pop("create_env_fn", None)
    lr_scheduler = kwargs.pop("lr_scheduler", None)
    target_net_updater = kwargs.pop("target_net_updater", None)
    weight_update_map = kwargs.pop("weight_update_map", None)
    log_timings = kwargs.pop("log_timings", False)
    auto_log_optim_steps = kwargs.pop("auto_log_optim_steps", True)
    batch_size = kwargs.pop("batch_size", None)
    gamma = kwargs.pop("gamma", 0.99)
    lmbda = kwargs.pop("lmbda", 0.95)
    enable_logging = kwargs.pop("enable_logging", True)
    log_rewards = kwargs.pop("log_rewards", True)
    log_actions = kwargs.pop("log_actions", True)
    log_observations = kwargs.pop("log_observations", False)
    telemetry = kwargs.pop("telemetry", "standard")
    done_key = _normalize_hydra_key(kwargs.pop("done_key", "done"))
    terminated_key = _normalize_hydra_key(kwargs.pop("terminated_key", "terminated"))
    reward_key = _normalize_hydra_key(kwargs.pop("reward_key", "reward"))
    episode_reward_key = _normalize_hydra_key(
        kwargs.pop("episode_reward_key", "reward")
    )
    action_key = _normalize_hydra_key(kwargs.pop("action_key", "action"))
    observation_key = _normalize_hydra_key(kwargs.pop("observation_key", "observation"))
    hooks = kwargs.pop("hooks", None)
    num_epochs = kwargs.pop("num_epochs", None)
    async_collection = kwargs.pop("async_collection", False)

    # Instantiate networks first
    if actor_network is not None and not isinstance(actor_network, torch.nn.Module):
        actor_network = actor_network()
    if isinstance(loss_module, LossModule):
        # The loss is already built, so its critic is the one being trained.
        critic_network = getattr(loss_module, "critic_network", None)
    elif critic_network is not None and not isinstance(critic_network, torch.nn.Module):
        critic_network = critic_network()

    # Ensure GAE in replay buffer uses the same value network instance as loss module
    # This fixes the issue where Hydra instantiates separate instances of value_model
    if (
        critic_network is not None
        and replay_buffer is not None
        and hasattr(replay_buffer, "_transform")
        and len(replay_buffer._transform) > 1
        and hasattr(replay_buffer._transform[1], "module")
        and hasattr(replay_buffer._transform[1].module, "value_network")
    ):
        replay_buffer._transform[1].module.value_network = critic_network

    # a collector built here is shut down if the trainer cannot be built, so
    # its worker processes do not outlive the error
    owns_collector = not isinstance(collector, BaseCollector)
    if owns_collector:
        # then it's a partial config
        if not async_collection:
            collector = collector()
        else:
            collector = collector(replay_buffer=replay_buffer)
    elif async_collection and getattr(collector, "replay_buffer", None) is None:
        raise RuntimeError(
            "replay_buffer must be provided when async_collection is True"
        )
    if not isinstance(loss_module, LossModule):
        # then it's a partial config
        loss_module = loss_module(
            actor_network=actor_network, critic_network=critic_network
        )
    if not isinstance(optimizer, torch.optim.Optimizer):
        # then it's a partial config
        optimizer = optimizer(params=loss_module.parameters())
    if lr_scheduler is not None and not isinstance(
        lr_scheduler, torch.optim.lr_scheduler.LRScheduler
    ):
        # then it's a partial config taking the optimizer as input
        lr_scheduler = lr_scheduler(optimizer)
    if target_net_updater is not None and not isinstance(
        target_net_updater, TargetNetUpdater
    ):
        # then it's a partial config taking the loss module as input
        target_net_updater = target_net_updater(loss_module)

    # Quick instance checks
    if not isinstance(collector, BaseCollector):
        raise ValueError(f"collector must be a BaseCollector, got {type(collector)}")
    if not isinstance(loss_module, LossModule):
        raise ValueError(f"loss_module must be a LossModule, got {type(loss_module)}")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise ValueError(
            f"optimizer must be a torch.optim.Optimizer, got {type(optimizer)}"
        )
    if not isinstance(logger, Logger) and logger is not None:
        raise ValueError(f"logger must be a Logger, got {type(logger)}")
    # instantiate gae if it is a partial config
    if not isinstance(gae, (GAE, TensorDictModuleBase)) and gae is not None:
        gae = gae()

    try:
        trainer = trainer_cls(
            collector=collector,
            total_frames=total_frames,
            frame_skip=frame_skip,
            optim_steps_per_batch=optim_steps_per_batch,
            loss_module=loss_module,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            target_net_updater=target_net_updater,
            logger=logger,
            clip_grad_norm=clip_grad_norm,
            clip_norm=clip_norm,
            progress_bar=progress_bar,
            seed=seed,
            save_trainer_interval=save_trainer_interval,
            log_interval=log_interval,
            save_trainer_file=save_trainer_file,
            checkpoint=checkpoint,
            checkpoint_rotation=checkpoint_rotation,
            checkpoint_metadata=checkpoint_metadata,
            replay_buffer=replay_buffer,
            batch_size=batch_size,
            gamma=gamma,
            lmbda=lmbda,
            enable_logging=enable_logging,
            log_rewards=log_rewards,
            log_actions=log_actions,
            log_observations=log_observations,
            num_epochs=num_epochs,
            async_collection=async_collection,
            add_gae=add_gae,
            gae=gae,
            weight_update_map=weight_update_map,
            log_timings=log_timings,
            auto_log_optim_steps=auto_log_optim_steps,
            done_key=done_key,
            terminated_key=terminated_key,
            reward_key=reward_key,
            episode_reward_key=episode_reward_key,
            action_key=action_key,
            observation_key=observation_key,
            telemetry=telemetry,
        )
    except Exception:
        if owns_collector:
            collector.shutdown()
        raise
    _register_trainer_hooks(trainer, hooks)
    return trainer


def _make_ppo_trainer(*args, **kwargs) -> PPOTrainer:
    return _make_onpolicy_trainer(PPOTrainer, *args, **kwargs)


def _make_a2c_trainer(*args, **kwargs) -> A2CTrainer:
    return _make_onpolicy_trainer(A2CTrainer, *args, **kwargs)


def _make_reinforce_trainer(*args, **kwargs) -> ReinforceTrainer:
    return _make_onpolicy_trainer(ReinforceTrainer, *args, **kwargs)


@dataclass
class DQNTrainerConfig(TrainerConfig):
    """Hydra configuration for :class:`~torchrl.trainers.algorithms.DQNTrainer`.

    Every kwarg accepted by ``DQNTrainer.__init__`` is exposed as a field here.
    """

    collector: Any
    total_frames: int
    optim_steps_per_batch: int | None
    loss_module: Any
    optimizer: Any
    logger: Any
    save_trainer_file: Any
    replay_buffer: Any
    batch_size: int | None = None
    learner_backend: _LearnerBackend = "local"
    learner_backend_options: dict[str, Any] | None = None
    learner_poll_interval: float = 0.05
    frame_skip: int = 1
    clip_grad_norm: bool = True
    clip_norm: float | None = None
    progress_bar: bool = True
    seed: int | None = None
    save_trainer_interval: int = 10000
    log_interval: int = 10000
    create_env_fn: Any = None
    value_network: Any = None
    target_net_updater: Any = None
    greedy_module: Any = None
    eps_init: float = 1.0
    eps_end: float = 0.05
    annealing_num_steps: int = 250_000
    async_collection: bool = False
    log_timings: bool = False
    auto_log_optim_steps: bool = True
    enable_logging: bool = True
    log_rewards: bool = True
    log_observations: bool = False
    hooks: list[Any] | None = None
    checkpoint: Any = None
    checkpoint_rotation: Any = None
    checkpoint_metadata: Any = None
    mixing_strategy: str | None = None
    done_key: Any = "done"
    terminated_key: Any = "terminated"
    reward_key: Any = "reward"
    episode_reward_key: Any = "reward_sum"
    aggregated_reward_key: Any = None
    aggregated_episode_reward_key: Any = None
    action_key: Any = "action"
    observation_key: Any = "observation"

    _target_: str = "torchrl.trainers.algorithms.configs.trainers._make_dqn_trainer"

    def __post_init__(self) -> None:
        super().__post_init__()


def _make_dqn_trainer(*args, **kwargs) -> DQNTrainer:
    from tensordict.nn import TensorDictSequential
    from torchrl.modules import EGreedyModule
    from torchrl.trainers.trainers import Logger

    collector = kwargs.pop("collector")
    total_frames = kwargs.pop("total_frames")
    if total_frames is None:
        total_frames = collector.total_frames
    frame_skip = kwargs.pop("frame_skip", 1)
    optim_steps_per_batch = kwargs.pop("optim_steps_per_batch", 1)
    loss_module = kwargs.pop("loss_module")
    optimizer = kwargs.pop("optimizer")
    logger = kwargs.pop("logger")
    clip_grad_norm = kwargs.pop("clip_grad_norm", True)
    clip_norm = kwargs.pop("clip_norm")
    progress_bar = kwargs.pop("progress_bar", True)
    replay_buffer = kwargs.pop("replay_buffer")
    batch_size = kwargs.pop("batch_size", None)
    learner_backend = kwargs.pop("learner_backend", "local")
    learner_backend_options = kwargs.pop("learner_backend_options", None)
    learner_poll_interval = kwargs.pop("learner_poll_interval", 0.05)
    save_trainer_interval = kwargs.pop("save_trainer_interval", 10000)
    log_interval = kwargs.pop("log_interval", 10000)
    save_trainer_file = kwargs.pop("save_trainer_file")
    checkpoint = kwargs.pop("checkpoint", None)
    checkpoint_rotation = kwargs.pop("checkpoint_rotation", None)
    checkpoint_metadata = kwargs.pop("checkpoint_metadata", None)
    seed = kwargs.pop("seed")
    value_network = kwargs.pop("value_network")
    kwargs.pop("create_env_fn", None)
    target_net_updater = kwargs.pop("target_net_updater")
    greedy_module = kwargs.pop("greedy_module", None)
    eps_init = kwargs.pop("eps_init", 1.0)
    eps_end = kwargs.pop("eps_end", 0.05)
    annealing_num_steps = kwargs.pop("annealing_num_steps", 250_000)
    async_collection = kwargs.pop("async_collection", False)
    log_timings = kwargs.pop("log_timings", False)
    auto_log_optim_steps = kwargs.pop("auto_log_optim_steps", True)
    enable_logging = kwargs.pop("enable_logging", True)
    log_rewards = kwargs.pop("log_rewards", True)
    log_observations = kwargs.pop("log_observations", False)
    hooks = kwargs.pop("hooks", None)
    mixing_strategy = kwargs.pop("mixing_strategy", None)
    done_key = _normalize_hydra_key(kwargs.pop("done_key", "done"))
    terminated_key = _normalize_hydra_key(kwargs.pop("terminated_key", "terminated"))
    reward_key = _normalize_hydra_key(kwargs.pop("reward_key", "reward"))
    episode_reward_key = _normalize_hydra_key(
        kwargs.pop("episode_reward_key", "reward_sum")
    )
    aggregated_reward_key = _normalize_hydra_key(
        kwargs.pop("aggregated_reward_key", None)
    )
    aggregated_episode_reward_key = _normalize_hydra_key(
        kwargs.pop("aggregated_episode_reward_key", None)
    )
    action_key = _normalize_hydra_key(kwargs.pop("action_key", "action"))
    observation_key = _normalize_hydra_key(kwargs.pop("observation_key", "observation"))

    if value_network is not None and not isinstance(value_network, torch.nn.Module):
        value_network = value_network()

    action_spec = value_network.spec.get(action_key, default=None)
    if action_spec is None:
        net = value_network.module[0]
        n_actions = (
            net.n_agent_outputs if hasattr(net, "n_agent_outputs") else net.out_features
        )
        if getattr(value_network, "action_space", None) == "categorical":
            action_spec = Categorical(n=n_actions)
        else:
            action_spec = OneHot(n=n_actions)
    spec = Composite({action_key: action_spec})

    if greedy_module is None:
        greedy_module = EGreedyModule(
            annealing_num_steps=annealing_num_steps,
            eps_init=eps_init,
            eps_end=eps_end,
            spec=spec,
            action_key=action_key,
        )
    elif not isinstance(greedy_module, torch.nn.Module):
        greedy_module = greedy_module(spec=spec, action_key=action_key)
    exploration_policy = TensorDictSequential(value_network, greedy_module)

    if not isinstance(collector, BaseCollector):
        collector_kwargs = {"policy": exploration_policy}
        if not async_collection:
            collector = collector(**collector_kwargs)
        elif replay_buffer is not None:
            collector = collector(replay_buffer=replay_buffer, **collector_kwargs)

    if not isinstance(loss_module, LossModule):
        if mixing_strategy in (None, "iql"):
            loss_module = loss_module(value_network=value_network)
        elif mixing_strategy in ("qmix", "vdn"):
            loss_module = loss_module(local_value_network=value_network)
        else:
            raise ValueError(
                "mixing_strategy must be one of None, 'iql', 'qmix', or 'vdn', "
                f"got {mixing_strategy}."
            )

    if target_net_updater is None:
        raise ValueError("DQNTrainerConfig requires target_net_updater.")
    if not isinstance(target_net_updater, TargetNetUpdater):
        target_net_updater = target_net_updater(loss_module)
    if not isinstance(optimizer, torch.optim.Optimizer):
        optimizer = optimizer(params=loss_module.parameters())

    if not isinstance(collector, BaseCollector):
        raise ValueError(f"collector must be a BaseCollector, got {type(collector)}")
    if not isinstance(loss_module, LossModule):
        raise ValueError(f"loss_module must be a LossModule, got {type(loss_module)}")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise ValueError(
            f"optimizer must be a torch.optim.Optimizer, got {type(optimizer)}"
        )
    if not isinstance(logger, Logger) and logger is not None:
        raise ValueError(f"logger must be a Logger, got {type(logger)}")

    trainer = DQNTrainer(
        collector=collector,
        total_frames=total_frames,
        frame_skip=frame_skip,
        optim_steps_per_batch=optim_steps_per_batch,
        loss_module=loss_module,
        optimizer=optimizer,
        logger=logger,
        clip_grad_norm=clip_grad_norm,
        clip_norm=clip_norm,
        progress_bar=progress_bar,
        seed=seed,
        save_trainer_interval=save_trainer_interval,
        log_interval=log_interval,
        save_trainer_file=save_trainer_file,
        checkpoint=checkpoint,
        checkpoint_rotation=checkpoint_rotation,
        checkpoint_metadata=checkpoint_metadata,
        replay_buffer=replay_buffer,
        batch_size=batch_size,
        learner_backend=learner_backend,
        learner_backend_options=learner_backend_options,
        learner_poll_interval=learner_poll_interval,
        enable_logging=enable_logging,
        log_rewards=log_rewards,
        log_observations=log_observations,
        target_net_updater=target_net_updater,
        greedy_module=greedy_module,
        mixing_strategy=mixing_strategy,
        done_key=done_key,
        terminated_key=terminated_key,
        reward_key=reward_key,
        episode_reward_key=episode_reward_key,
        aggregated_reward_key=aggregated_reward_key,
        aggregated_episode_reward_key=aggregated_episode_reward_key,
        action_key=action_key,
        observation_key=observation_key,
        async_collection=async_collection,
        log_timings=log_timings,
        auto_log_optim_steps=auto_log_optim_steps,
    )
    _register_trainer_hooks(trainer, hooks)
    return trainer


@dataclass
class DDPGTrainerConfig(TrainerConfig):
    """Hydra configuration for :class:`~torchrl.trainers.algorithms.DDPGTrainer`.

    Every kwarg accepted by ``DDPGTrainer.__init__`` is exposed as a field here.
    """

    collector: Any
    total_frames: int
    optim_steps_per_batch: int | None
    loss_module: Any
    optimizer: Any
    logger: Any
    save_trainer_file: Any
    replay_buffer: Any
    batch_size: int | None = None
    learner_backend: _LearnerBackend = "local"
    learner_backend_options: dict[str, Any] | None = None
    learner_poll_interval: float = 0.05
    frame_skip: int = 1
    clip_grad_norm: bool = True
    clip_norm: float | None = None
    progress_bar: bool = True
    seed: int | None = None
    save_trainer_interval: int = 10000
    log_interval: int = 10000
    create_env_fn: Any = None
    actor_network: Any = None
    critic_network: Any = None
    target_net_updater: Any = None
    async_collection: bool = False
    log_timings: bool = False
    auto_log_optim_steps: bool = True
    enable_logging: bool = True
    log_rewards: bool = True
    log_actions: bool = True
    log_observations: bool = False
    done_key: Any = "done"
    terminated_key: Any = "terminated"
    reward_key: Any = "reward"
    episode_reward_key: Any = "reward_sum"
    action_key: Any = "action"
    observation_key: Any = "observation"
    hooks: list[Any] | None = None
    checkpoint: Any = None
    checkpoint_rotation: Any = None
    checkpoint_metadata: Any = None

    _target_: str = "torchrl.trainers.algorithms.configs.trainers._make_ddpg_trainer"

    def __post_init__(self) -> None:
        super().__post_init__()


def _make_ddpg_trainer(*args, **kwargs) -> DDPGTrainer:
    from torchrl.trainers.trainers import Logger

    collector = kwargs.pop("collector")
    total_frames = kwargs.pop("total_frames")
    if total_frames is None:
        total_frames = collector.total_frames
    frame_skip = kwargs.pop("frame_skip", 1)
    optim_steps_per_batch = kwargs.pop("optim_steps_per_batch", 1)
    loss_module = kwargs.pop("loss_module")
    optimizer = kwargs.pop("optimizer")
    logger = kwargs.pop("logger")
    clip_grad_norm = kwargs.pop("clip_grad_norm", True)
    clip_norm = kwargs.pop("clip_norm")
    progress_bar = kwargs.pop("progress_bar", True)
    replay_buffer = kwargs.pop("replay_buffer")
    batch_size = kwargs.pop("batch_size", None)
    learner_backend = kwargs.pop("learner_backend", "local")
    learner_backend_options = kwargs.pop("learner_backend_options", None)
    learner_poll_interval = kwargs.pop("learner_poll_interval", 0.05)
    save_trainer_interval = kwargs.pop("save_trainer_interval", 10000)
    log_interval = kwargs.pop("log_interval", 10000)
    save_trainer_file = kwargs.pop("save_trainer_file")
    checkpoint = kwargs.pop("checkpoint", None)
    checkpoint_rotation = kwargs.pop("checkpoint_rotation", None)
    checkpoint_metadata = kwargs.pop("checkpoint_metadata", None)
    seed = kwargs.pop("seed")
    actor_network = kwargs.pop("actor_network")
    critic_network = kwargs.pop("critic_network")
    kwargs.pop("create_env_fn", None)
    target_net_updater = kwargs.pop("target_net_updater")
    async_collection = kwargs.pop("async_collection", False)
    log_timings = kwargs.pop("log_timings", False)
    auto_log_optim_steps = kwargs.pop("auto_log_optim_steps", True)
    enable_logging = kwargs.pop("enable_logging", True)
    log_rewards = kwargs.pop("log_rewards", True)
    log_actions = kwargs.pop("log_actions", True)
    log_observations = kwargs.pop("log_observations", False)
    done_key = _normalize_hydra_key(kwargs.pop("done_key", "done"))
    terminated_key = _normalize_hydra_key(kwargs.pop("terminated_key", "terminated"))
    reward_key = _normalize_hydra_key(kwargs.pop("reward_key", "reward"))
    episode_reward_key = _normalize_hydra_key(
        kwargs.pop("episode_reward_key", "reward_sum")
    )
    action_key = _normalize_hydra_key(kwargs.pop("action_key", "action"))
    observation_key = _normalize_hydra_key(kwargs.pop("observation_key", "observation"))
    hooks = kwargs.pop("hooks", None)

    if actor_network is not None and not isinstance(actor_network, torch.nn.Module):
        actor_network = actor_network()
    if critic_network is not None and not isinstance(critic_network, torch.nn.Module):
        critic_network = critic_network()
    if not isinstance(collector, BaseCollector):
        if not async_collection:
            collector = collector()
        elif replay_buffer is not None:
            collector = collector(replay_buffer=replay_buffer)

    if not isinstance(loss_module, LossModule):
        loss_module = loss_module(
            actor_network=actor_network, value_network=critic_network
        )
    if target_net_updater is None:
        raise ValueError("DDPGTrainerConfig requires target_net_updater.")
    if not isinstance(target_net_updater, TargetNetUpdater):
        target_net_updater = target_net_updater(loss_module)
    if not isinstance(optimizer, torch.optim.Optimizer):
        optimizer = optimizer(params=loss_module.parameters())

    if not isinstance(collector, BaseCollector):
        raise ValueError(f"collector must be a BaseCollector, got {type(collector)}")
    if not isinstance(loss_module, LossModule):
        raise ValueError(f"loss_module must be a LossModule, got {type(loss_module)}")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise ValueError(
            f"optimizer must be a torch.optim.Optimizer, got {type(optimizer)}"
        )
    if not isinstance(logger, Logger) and logger is not None:
        raise ValueError(f"logger must be a Logger, got {type(logger)}")

    trainer = DDPGTrainer(
        collector=collector,
        total_frames=total_frames,
        frame_skip=frame_skip,
        optim_steps_per_batch=optim_steps_per_batch,
        loss_module=loss_module,
        optimizer=optimizer,
        logger=logger,
        clip_grad_norm=clip_grad_norm,
        clip_norm=clip_norm,
        progress_bar=progress_bar,
        seed=seed,
        save_trainer_interval=save_trainer_interval,
        log_interval=log_interval,
        save_trainer_file=save_trainer_file,
        checkpoint=checkpoint,
        checkpoint_rotation=checkpoint_rotation,
        checkpoint_metadata=checkpoint_metadata,
        replay_buffer=replay_buffer,
        batch_size=batch_size,
        learner_backend=learner_backend,
        learner_backend_options=learner_backend_options,
        learner_poll_interval=learner_poll_interval,
        enable_logging=enable_logging,
        log_rewards=log_rewards,
        log_actions=log_actions,
        log_observations=log_observations,
        target_net_updater=target_net_updater,
        async_collection=async_collection,
        log_timings=log_timings,
        auto_log_optim_steps=auto_log_optim_steps,
        done_key=done_key,
        terminated_key=terminated_key,
        reward_key=reward_key,
        episode_reward_key=episode_reward_key,
        action_key=action_key,
        observation_key=observation_key,
    )
    _register_trainer_hooks(trainer, hooks)
    return trainer


@dataclass
class IQLTrainerConfig(TrainerConfig):
    """Hydra configuration for :class:`~torchrl.trainers.algorithms.IQLTrainer`.

    Every kwarg accepted by ``IQLTrainer.__init__`` is exposed as a field here.
    """

    collector: Any
    total_frames: int
    optim_steps_per_batch: int | None
    loss_module: Any
    optimizer: Any
    logger: Any
    save_trainer_file: Any
    replay_buffer: Any
    frame_skip: int = 1
    clip_grad_norm: bool = True
    clip_norm: float | None = None
    progress_bar: bool = True
    seed: int | None = None
    save_trainer_interval: int = 10000
    log_interval: int = 10000
    create_env_fn: Any = None
    actor_network: Any = None
    qvalue_network: Any = None
    value_network: Any = None
    target_net_updater: Any = None
    async_collection: bool = False
    log_timings: bool = False
    auto_log_optim_steps: bool = True
    enable_logging: bool = True
    log_rewards: bool = True
    log_actions: bool = True
    log_observations: bool = False
    hooks: list[Any] | None = None
    checkpoint: Any = None
    checkpoint_rotation: Any = None
    checkpoint_metadata: Any = None

    _target_: str = "torchrl.trainers.algorithms.configs.trainers._make_iql_trainer"

    def __post_init__(self) -> None:
        super().__post_init__()


def _make_iql_trainer(*args, **kwargs) -> IQLTrainer:
    from torchrl.trainers.trainers import Logger

    collector = kwargs.pop("collector")
    total_frames = kwargs.pop("total_frames")
    if total_frames is None:
        total_frames = collector.total_frames
    frame_skip = kwargs.pop("frame_skip", 1)
    optim_steps_per_batch = kwargs.pop("optim_steps_per_batch", 1)
    loss_module = kwargs.pop("loss_module")
    optimizer = kwargs.pop("optimizer")
    logger = kwargs.pop("logger")
    clip_grad_norm = kwargs.pop("clip_grad_norm", True)
    clip_norm = kwargs.pop("clip_norm")
    progress_bar = kwargs.pop("progress_bar", True)
    replay_buffer = kwargs.pop("replay_buffer")
    save_trainer_interval = kwargs.pop("save_trainer_interval", 10000)
    log_interval = kwargs.pop("log_interval", 10000)
    save_trainer_file = kwargs.pop("save_trainer_file")
    checkpoint = kwargs.pop("checkpoint", None)
    checkpoint_rotation = kwargs.pop("checkpoint_rotation", None)
    checkpoint_metadata = kwargs.pop("checkpoint_metadata", None)
    seed = kwargs.pop("seed")
    actor_network = kwargs.pop("actor_network")
    qvalue_network = kwargs.pop("qvalue_network")
    value_network = kwargs.pop("value_network")
    kwargs.pop("create_env_fn", None)
    target_net_updater = kwargs.pop("target_net_updater")
    async_collection = kwargs.pop("async_collection", False)
    log_timings = kwargs.pop("log_timings", False)
    auto_log_optim_steps = kwargs.pop("auto_log_optim_steps", True)
    enable_logging = kwargs.pop("enable_logging", True)
    log_rewards = kwargs.pop("log_rewards", True)
    log_actions = kwargs.pop("log_actions", True)
    log_observations = kwargs.pop("log_observations", False)
    hooks = kwargs.pop("hooks", None)

    if actor_network is not None and not isinstance(actor_network, torch.nn.Module):
        actor_network = actor_network()
    if qvalue_network is not None and not isinstance(qvalue_network, torch.nn.Module):
        qvalue_network = qvalue_network()
    if value_network is not None and not isinstance(value_network, torch.nn.Module):
        value_network = value_network()

    if not isinstance(collector, BaseCollector):
        if not async_collection:
            collector = collector()
        elif replay_buffer is not None:
            collector = collector(replay_buffer=replay_buffer)

    if not isinstance(loss_module, LossModule):
        loss_module = loss_module(
            actor_network=actor_network,
            qvalue_network=qvalue_network,
            value_network=value_network,
        )
    if not isinstance(target_net_updater, TargetNetUpdater):
        target_net_updater = target_net_updater(loss_module)
    if not isinstance(optimizer, torch.optim.Optimizer):
        optimizer = optimizer(params=loss_module.parameters())

    if not isinstance(collector, BaseCollector):
        raise ValueError(f"collector must be a BaseCollector, got {type(collector)}")
    if not isinstance(loss_module, LossModule):
        raise ValueError(f"loss_module must be a LossModule, got {type(loss_module)}")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise ValueError(
            f"optimizer must be a torch.optim.Optimizer, got {type(optimizer)}"
        )
    if not isinstance(logger, Logger) and logger is not None:
        raise ValueError(f"logger must be a Logger, got {type(logger)}")

    trainer = IQLTrainer(
        collector=collector,
        total_frames=total_frames,
        frame_skip=frame_skip,
        optim_steps_per_batch=optim_steps_per_batch,
        loss_module=loss_module,
        optimizer=optimizer,
        logger=logger,
        clip_grad_norm=clip_grad_norm,
        clip_norm=clip_norm,
        progress_bar=progress_bar,
        seed=seed,
        save_trainer_interval=save_trainer_interval,
        log_interval=log_interval,
        save_trainer_file=save_trainer_file,
        checkpoint=checkpoint,
        checkpoint_rotation=checkpoint_rotation,
        checkpoint_metadata=checkpoint_metadata,
        replay_buffer=replay_buffer,
        enable_logging=enable_logging,
        log_rewards=log_rewards,
        log_actions=log_actions,
        log_observations=log_observations,
        target_net_updater=target_net_updater,
        async_collection=async_collection,
        log_timings=log_timings,
        auto_log_optim_steps=auto_log_optim_steps,
    )
    _register_trainer_hooks(trainer, hooks)
    return trainer


@dataclass
class CQLTrainerConfig(TrainerConfig):
    """Hydra configuration for :class:`~torchrl.trainers.algorithms.CQLTrainer`.

    Every kwarg accepted by ``CQLTrainer.__init__`` is exposed as a field here.
    """

    collector: Any
    total_frames: int
    optim_steps_per_batch: int | None
    loss_module: Any
    optimizer: Any
    logger: Any
    save_trainer_file: Any
    replay_buffer: Any
    frame_skip: int = 1
    clip_grad_norm: bool = True
    clip_norm: float | None = None
    progress_bar: bool = True
    seed: int | None = None
    save_trainer_interval: int = 10000
    log_interval: int = 10000
    create_env_fn: Any = None
    actor_network: Any = None
    qvalue_network: Any = None
    target_net_updater: Any = None
    async_collection: bool = False
    log_timings: bool = False
    auto_log_optim_steps: bool = True
    enable_logging: bool = True
    log_rewards: bool = True
    log_actions: bool = True
    log_observations: bool = False
    hooks: list[Any] | None = None
    checkpoint: Any = None
    checkpoint_rotation: Any = None
    checkpoint_metadata: Any = None

    _target_: str = "torchrl.trainers.algorithms.configs.trainers._make_cql_trainer"

    def __post_init__(self) -> None:
        super().__post_init__()


def _make_cql_trainer(*args, **kwargs) -> CQLTrainer:
    from torchrl.trainers.trainers import Logger

    collector = kwargs.pop("collector")
    total_frames = kwargs.pop("total_frames")
    if total_frames is None:
        total_frames = collector.total_frames
    frame_skip = kwargs.pop("frame_skip", 1)
    optim_steps_per_batch = kwargs.pop("optim_steps_per_batch", 1)
    loss_module = kwargs.pop("loss_module")
    optimizer = kwargs.pop("optimizer")
    logger = kwargs.pop("logger")
    clip_grad_norm = kwargs.pop("clip_grad_norm", True)
    clip_norm = kwargs.pop("clip_norm")
    progress_bar = kwargs.pop("progress_bar", True)
    replay_buffer = kwargs.pop("replay_buffer")
    save_trainer_interval = kwargs.pop("save_trainer_interval", 10000)
    log_interval = kwargs.pop("log_interval", 10000)
    save_trainer_file = kwargs.pop("save_trainer_file")
    checkpoint = kwargs.pop("checkpoint", None)
    checkpoint_rotation = kwargs.pop("checkpoint_rotation", None)
    checkpoint_metadata = kwargs.pop("checkpoint_metadata", None)
    seed = kwargs.pop("seed")
    actor_network = kwargs.pop("actor_network")
    qvalue_network = kwargs.pop("qvalue_network")
    kwargs.pop("create_env_fn", None)
    target_net_updater = kwargs.pop("target_net_updater")
    async_collection = kwargs.pop("async_collection", False)
    log_timings = kwargs.pop("log_timings", False)
    auto_log_optim_steps = kwargs.pop("auto_log_optim_steps", True)
    enable_logging = kwargs.pop("enable_logging", True)
    log_rewards = kwargs.pop("log_rewards", True)
    log_actions = kwargs.pop("log_actions", True)
    log_observations = kwargs.pop("log_observations", False)
    hooks = kwargs.pop("hooks", None)

    if actor_network is not None and not isinstance(actor_network, torch.nn.Module):
        actor_network = actor_network()
    if qvalue_network is not None and not isinstance(qvalue_network, torch.nn.Module):
        qvalue_network = qvalue_network()

    if not isinstance(collector, BaseCollector):
        if not async_collection:
            collector = collector()
        elif replay_buffer is not None:
            collector = collector(replay_buffer=replay_buffer)

    if not isinstance(loss_module, LossModule):
        loss_module = loss_module(
            actor_network=actor_network, qvalue_network=qvalue_network
        )
    if not isinstance(target_net_updater, TargetNetUpdater):
        target_net_updater = target_net_updater(loss_module)
    if not isinstance(optimizer, torch.optim.Optimizer):
        optimizer = optimizer(params=loss_module.parameters())

    if not isinstance(collector, BaseCollector):
        raise ValueError(f"collector must be a BaseCollector, got {type(collector)}")
    if not isinstance(loss_module, LossModule):
        raise ValueError(f"loss_module must be a LossModule, got {type(loss_module)}")
    if not isinstance(optimizer, torch.optim.Optimizer):
        raise ValueError(
            f"optimizer must be a torch.optim.Optimizer, got {type(optimizer)}"
        )
    if not isinstance(logger, Logger) and logger is not None:
        raise ValueError(f"logger must be a Logger, got {type(logger)}")

    trainer = CQLTrainer(
        collector=collector,
        total_frames=total_frames,
        frame_skip=frame_skip,
        optim_steps_per_batch=optim_steps_per_batch,
        loss_module=loss_module,
        optimizer=optimizer,
        logger=logger,
        clip_grad_norm=clip_grad_norm,
        clip_norm=clip_norm,
        progress_bar=progress_bar,
        seed=seed,
        save_trainer_interval=save_trainer_interval,
        log_interval=log_interval,
        save_trainer_file=save_trainer_file,
        checkpoint=checkpoint,
        checkpoint_rotation=checkpoint_rotation,
        checkpoint_metadata=checkpoint_metadata,
        replay_buffer=replay_buffer,
        enable_logging=enable_logging,
        log_rewards=log_rewards,
        log_actions=log_actions,
        log_observations=log_observations,
        target_net_updater=target_net_updater,
        async_collection=async_collection,
        log_timings=log_timings,
        auto_log_optim_steps=auto_log_optim_steps,
    )
    _register_trainer_hooks(trainer, hooks)
    return trainer


@dataclass
class TD3TrainerConfig(TrainerConfig):
    """Hydra configuration for :class:`~torchrl.trainers.algorithms.TD3Trainer`.

    Every kwarg accepted by ``TD3Trainer.__init__`` is exposed as a field here.
    """

    collector: Any
    total_frames: int
    loss_module: Any
    logger: Any
    replay_buffer: Any
    save_trainer_file: Any
    optim_steps_per_batch: int | None = 1
    optimizer: Any | None = None
    optimizer_actor: Any | None = None
    optimizer_critic: Any | None = None
    optimization_stepper: Any | None = None
    batch_size: int | None = None
    learner_backend: _LearnerBackend = "local"
    learner_backend_options: dict[str, Any] | None = None
    learner_poll_interval: float = 0.05
    actor_network: Any = None
    qvalue_network: Any = None
    exploration_module: Any = None
    seed: int | None = None
    clip_grad_norm: bool = True
    clip_norm: float | None = None
    frame_skip: int = 1
    progress_bar: bool = True
    save_trainer_interval: int = 10000
    log_interval: int = 10000
    num_epochs: int = 1
    async_collection: bool = False
    log_timings: bool = False
    auto_log_optim_steps: bool = True
    enable_logging: bool = True
    log_rewards: bool = True
    log_actions: bool = True
    log_observations: bool = False
    create_env_fn: Any = None
    target_net_updater: Any = None
    policy_update_delay: int = 2
    value_estimator_gamma: float | None = None
    hooks: list[Any] | None = None
    checkpoint: Any = None
    checkpoint_rotation: Any = None
    checkpoint_metadata: Any = None
    _target_: str = "torchrl.trainers.algorithms.configs.trainers._make_td3_trainer"

    def __post_init__(self) -> None:
        super().__post_init__()


def _make_td3_trainer(*args, **kwargs) -> TD3Trainer:
    from tensordict.nn import TensorDictSequential
    from torchrl.objectives.utils import TargetNetUpdater
    from torchrl.trainers.algorithms.td3 import TD3OptimizationStepper
    from torchrl.trainers.trainers import Logger

    collector = kwargs.pop("collector")
    total_frames = kwargs.pop("total_frames")
    if total_frames is None:
        total_frames = collector.total_frames
    frame_skip = kwargs.pop("frame_skip", 1)
    optim_steps_per_batch = kwargs.pop("optim_steps_per_batch", 1)
    loss_module = kwargs.pop("loss_module")
    optimizer = kwargs.pop("optimizer", None)
    optimizer_actor = kwargs.pop("optimizer_actor", None)
    optimizer_critic = kwargs.pop("optimizer_critic", None)
    optimization_stepper = kwargs.pop("optimization_stepper", None)
    logger = kwargs.pop("logger")
    clip_grad_norm = kwargs.pop("clip_grad_norm", True)
    clip_norm = kwargs.pop("clip_norm")
    progress_bar = kwargs.pop("progress_bar", True)
    replay_buffer = kwargs.pop("replay_buffer")
    batch_size = kwargs.pop("batch_size", None)
    learner_backend = kwargs.pop("learner_backend", "local")
    learner_backend_options = kwargs.pop("learner_backend_options", None)
    learner_poll_interval = kwargs.pop("learner_poll_interval", 0.05)
    save_trainer_interval = kwargs.pop("save_trainer_interval", 10000)
    log_interval = kwargs.pop("log_interval", 10000)
    save_trainer_file = kwargs.pop("save_trainer_file")
    checkpoint = kwargs.pop("checkpoint", None)
    checkpoint_rotation = kwargs.pop("checkpoint_rotation", None)
    checkpoint_metadata = kwargs.pop("checkpoint_metadata", None)
    seed = kwargs.pop("seed")
    num_epochs = kwargs.pop("num_epochs", 1)
    async_collection = kwargs.pop("async_collection", False)
    log_timings = kwargs.pop("log_timings", False)
    auto_log_optim_steps = kwargs.pop("auto_log_optim_steps", True)
    enable_logging = kwargs.pop("enable_logging", True)
    log_rewards = kwargs.pop("log_rewards", True)
    log_actions = kwargs.pop("log_actions", True)
    log_observations = kwargs.pop("log_observations", False)
    actor_network = kwargs.pop("actor_network", None)
    qvalue_network = kwargs.pop("qvalue_network", None)
    exploration_module = kwargs.pop("exploration_module", None)
    kwargs.pop("create_env_fn")
    target_net_updater = kwargs.pop("target_net_updater", None)
    policy_update_delay = kwargs.pop("policy_update_delay", 2)
    value_estimator_gamma = kwargs.pop("value_estimator_gamma", None)
    hooks = kwargs.pop("hooks", None)

    if actor_network is not None and not isinstance(actor_network, torch.nn.Module):
        actor_network = actor_network()

    if qvalue_network is not None and not isinstance(qvalue_network, torch.nn.Module):
        qvalue_network = qvalue_network()

    if exploration_module is not None and not isinstance(
        exploration_module, torch.nn.Module
    ):
        exploration_module = exploration_module()

    exploration_policy = (
        actor_network
        if exploration_module is None
        else TensorDictSequential(actor_network, exploration_module)
    )

    if not isinstance(collector, BaseCollector):
        collector_kwargs = {"policy": exploration_policy}
        if not async_collection:
            collector = collector(**collector_kwargs)
        elif replay_buffer is not None:
            collector = collector(replay_buffer=replay_buffer, **collector_kwargs)

    if not callable(loss_module):
        # TD3Loss currently requires real action bounds from the environment. Therefore, we
        # require it to be a partial for now.
        raise TypeError(
            "TD3Trainer currently expects loss_module to be a Hydra partial/callable. "
            "Provide a partial loss config (e.g. loss._partial_=true) and let the "
            "trainer inject actor_network, qvalue_network, and action_spec."
        )
    else:
        loss_kwargs = {
            "actor_network": actor_network,
            "qvalue_network": qvalue_network,
        }
        partial_kwargs = getattr(loss_module, "keywords", None) or {}
        has_action_domain = any(
            partial_kwargs.get(key) is not None for key in ("action_spec", "bounds")
        )
        if not has_action_domain and hasattr(collector, "env"):
            env = collector.env
            action_spec = getattr(env, "action_spec_unbatched", None) or env.action_spec
            if hasattr(action_spec, "get"):
                nested_action_spec = action_spec.get("action", default=None)
                if nested_action_spec is not None:
                    action_spec = nested_action_spec
            loss_kwargs["action_spec"] = action_spec
        loss_module = loss_module(**loss_kwargs)

    if value_estimator_gamma is not None:
        loss_module.make_value_estimator(gamma=value_estimator_gamma)

    if target_net_updater is None:
        raise ValueError("TD3TrainerConfig requires target_net_updater.")
    if not isinstance(target_net_updater, TargetNetUpdater):
        target_net_updater = target_net_updater(loss_module)

    if optimizer_actor is None and optimizer_critic is None:
        optimizer_actor = optimizer
        optimizer_critic = optimizer
    elif optimizer_actor is None or optimizer_critic is None:
        raise TypeError(
            "TD3Trainer requires both optimizer_actor and optimizer_critic when overriding optimizer."
        )

    actor_params = list(loss_module.actor_network_params.flatten_keys().values())
    critic_params = list(loss_module.qvalue_network_params.flatten_keys().values())

    if not isinstance(optimizer_actor, torch.optim.Optimizer):
        optimizer_actor = optimizer_actor(params=actor_params)
    if not isinstance(optimizer_critic, torch.optim.Optimizer):
        optimizer_critic = optimizer_critic(params=critic_params)

    if optimization_stepper is None:
        optimization_stepper = TD3OptimizationStepper(
            optimizer_actor=optimizer_actor,
            optimizer_critic=optimizer_critic,
            policy_update_delay=policy_update_delay,
            zero_grad_set_to_none=True,
        )

    if not isinstance(collector, BaseCollector):
        raise TypeError(f"collector must be a BaseCollector, got {type(collector)}")
    if not isinstance(loss_module, LossModule):
        raise TypeError(f"loss_module must be a LossModule, got {type(loss_module)}")
    if optimizer_actor is None or optimizer_critic is None:
        raise TypeError("TD3Trainer requires optimizer configuration.")
    if not isinstance(optimizer_actor, torch.optim.Optimizer):
        raise TypeError(
            f"TD3Trainer requires optimizer_actor to be a torch.optim.Optimizer, got {type(optimizer)}"
        )
    if not isinstance(optimizer_critic, torch.optim.Optimizer):
        raise TypeError(
            f"TD3Trainer requires optimizer_critic to be a torch.optim.Optimizer, got {type(optimizer)}"
        )
    if not isinstance(logger, Logger) and logger is not None:
        raise TypeError(f"logger must be a Logger or None, got {type(logger)}")

    trainer = TD3Trainer(
        collector=collector,
        total_frames=total_frames,
        frame_skip=frame_skip,
        optim_steps_per_batch=optim_steps_per_batch,
        loss_module=loss_module,
        optimizer=None,
        optimization_stepper=optimization_stepper,
        logger=logger,
        clip_grad_norm=clip_grad_norm,
        clip_norm=clip_norm,
        progress_bar=progress_bar,
        seed=seed,
        save_trainer_interval=save_trainer_interval,
        log_interval=log_interval,
        save_trainer_file=save_trainer_file,
        checkpoint=checkpoint,
        checkpoint_rotation=checkpoint_rotation,
        checkpoint_metadata=checkpoint_metadata,
        num_epochs=num_epochs,
        replay_buffer=replay_buffer,
        batch_size=batch_size,
        learner_backend=learner_backend,
        learner_backend_options=learner_backend_options,
        learner_poll_interval=learner_poll_interval,
        enable_logging=enable_logging,
        log_rewards=log_rewards,
        log_actions=log_actions,
        log_observations=log_observations,
        async_collection=async_collection,
        log_timings=log_timings,
        auto_log_optim_steps=auto_log_optim_steps,
        target_net_updater=target_net_updater,
        exploration_module=exploration_module,
    )
    _register_trainer_hooks(trainer, hooks)
    return trainer


@dataclass
class TdMpc2TrainerConfig(TrainerConfig):
    """Hydra configuration for :class:`~torchrl.trainers.algorithms.TdMpc2Trainer`.

    .. seealso:: :class:`~torchrl.trainers.algorithms.TdMpc2Trainer`
    """

    collector: Any
    total_frames: int | None
    loss_module: Any = None
    world_model: Any = None
    policy_prior: Any = None
    q_ensemble: Any = None
    planner: Any = None
    optimizer_model: Any | None = None
    optimizer_actor: Any | None = None
    optimization_stepper: Any | None = None
    replay_buffer: Any = None
    batch_size: int | None = None
    logger: Any = None
    save_trainer_file: Any = None
    optim_steps_per_batch: int = 1
    frame_skip: int = 1
    seed_pretrain_steps: int = 0
    clip_grad_norm: bool = True
    clip_norm: float | None = 20.0
    progress_bar: bool = True
    seed: int | None = None
    save_trainer_interval: int = 10000
    log_interval: int = 10000
    num_epochs: int = 1
    async_collection: bool = False
    log_timings: bool = False
    auto_log_optim_steps: bool = True
    learner_backend: _LearnerBackend = "local"
    learner_backend_options: dict[str, Any] | None = None
    learner_poll_interval: float = 0.05
    lr: float = 3e-4
    encoder_lr_scale: float = 0.3
    actor_eps: float = 1e-5
    weight_decay: float = 0.0
    capturable: bool | None = None
    target_tau: float = 0.01
    zero_grad_set_to_none: bool = True
    hooks: list[Any] | None = None
    checkpoint: Any = None
    checkpoint_rotation: Any = None
    checkpoint_metadata: Any = None

    _target_: str = "torchrl.trainers.algorithms.configs.trainers._make_tdmpc2_trainer"

    def __post_init__(self) -> None:
        super().__post_init__()


def _make_tdmpc2_trainer(*args, **kwargs) -> TdMpc2Trainer:
    collector = kwargs.pop("collector")
    total_frames = kwargs.pop("total_frames")
    loss_module = kwargs.pop("loss_module")
    world_model = kwargs.pop("world_model")
    policy_prior = kwargs.pop("policy_prior")
    q_ensemble = kwargs.pop("q_ensemble")
    planner = kwargs.pop("planner", None)

    if not isinstance(loss_module, TdMpc2Loss):
        loss_module = loss_module(
            world_model=world_model,
            policy_prior=policy_prior,
            q_ensemble=q_ensemble,
        )

    if planner is None:
        planner = TdMpc2Planner
    if not isinstance(planner, TdMpc2Planner):
        planner = planner(
            world_model=loss_module.world_model,
            policy_prior=loss_module.policy_prior,
            q_ensemble=loss_module.q_ensemble,
            horizon=loss_module.horizon,
            discount=loss_module.discount.item(),
        )

    if not isinstance(collector, BaseCollector) and callable(collector):
        collector = collector(
            policy=planner,
            auto_register_policy_transforms=True,
        )

    optimizer_model = kwargs.pop("optimizer_model", None)
    optimizer_actor = kwargs.pop("optimizer_actor", None)
    optimization_stepper = kwargs.pop("optimization_stepper", None)
    lr = kwargs.pop("lr", 3e-4)
    encoder_lr_scale = kwargs.pop("encoder_lr_scale", 0.3)
    actor_eps = kwargs.pop("actor_eps", 1e-5)
    weight_decay = kwargs.pop("weight_decay", 0.0)
    capturable = kwargs.pop("capturable", None)
    target_tau = kwargs.pop("target_tau", 0.01)
    zero_grad_set_to_none = kwargs.pop("zero_grad_set_to_none", True)
    hooks = kwargs.pop("hooks", None)

    if optimization_stepper is not None and (
        optimizer_model is not None or optimizer_actor is not None
    ):
        raise ValueError(
            "Pass optimizers directly or provide optimization_stepper, not both."
        )

    if optimization_stepper is None:
        capturable_kwargs = {} if capturable is None else {"capturable": capturable}
        model_params = [
            *loss_module.world_model.encoder.parameters(),
            *loss_module.world_model.dynamics.parameters(),
            *loss_module.world_model.reward_head.parameters(),
            *loss_module.q_ensemble.q_params.parameters(),
        ]
        if optimizer_model is None:
            encoder_params = list(loss_module.world_model.encoder.parameters())
            other_params = [
                *loss_module.world_model.dynamics.parameters(),
                *loss_module.world_model.reward_head.parameters(),
                *loss_module.q_ensemble.q_params.parameters(),
            ]
            optimizer_model = torch.optim.Adam(
                [
                    {"params": encoder_params, "lr": lr * encoder_lr_scale},
                    {"params": other_params, "lr": lr},
                ],
                lr=lr,
                weight_decay=weight_decay,
                **capturable_kwargs,
            )
        elif not isinstance(optimizer_model, torch.optim.Optimizer):
            optimizer_model = optimizer_model(params=model_params)

        if optimizer_actor is None:
            optimizer_actor = torch.optim.Adam(
                loss_module.policy_prior.parameters(),
                lr=lr,
                eps=actor_eps,
                weight_decay=weight_decay,
                **capturable_kwargs,
            )
        elif not isinstance(optimizer_actor, torch.optim.Optimizer):
            optimizer_actor = optimizer_actor(
                params=list(loss_module.policy_prior.parameters())
            )
        optimization_stepper = TdMpc2OptimizationStepper(
            loss_module,
            optimizer_model,
            optimizer_actor,
            target_tau=target_tau,
            zero_grad_set_to_none=zero_grad_set_to_none,
        )
    trainer = TdMpc2Trainer(
        collector=collector,
        total_frames=total_frames,
        loss_module=loss_module,
        planner=planner,
        optimization_stepper=optimization_stepper,
        **kwargs,
    )
    _register_trainer_hooks(trainer, hooks)
    return trainer


@dataclass
class GRPOTrainerConfig(TrainerConfig):
    """Hydra configuration for :class:`~torchrl.trainers.algorithms.GRPOTrainer`.

    Every kwarg accepted by ``GRPOTrainer.__init__`` is exposed as a field
    here. ``autocast_dtype`` is a dtype name (e.g. ``"bfloat16"``); ``None``
    keeps the trainer default (``torch.bfloat16``).
    """

    collector: Any
    total_frames: int
    loss_module: Any
    optim_steps_per_batch: int | None = None
    optimizer: Any | None = None
    optimization_stepper: Any | None = None
    # LLM-specific
    weight_sync_sender: Any | None = None
    weight_update_frequency: int = 1
    empty_replay_buffer_on_weight_update: bool = False
    # Replay buffer
    replay_buffer: Any | None = None
    batch_size: int | None = None
    device: Any = None
    # Mixed precision / gradient accumulation
    mixed_precision: bool = False
    autocast_dtype: str | None = None
    gradient_accumulation_steps: int = 1
    # Standard trainer args
    logger: Any | None = None
    clip_norm: float | None = 1.0
    progress_bar: bool = True
    seed: int | None = None
    save_trainer_interval: int = 10000
    log_interval: int = 10000
    save_trainer_file: Any | None = None
    checkpoint: Any | None = None
    checkpoint_rotation: Any | None = None
    checkpoint_metadata: Any | None = None
    num_epochs: int = 1
    async_collection: bool = False
    log_timings: bool = False
    auto_log_optim_steps: bool = True
    # Logging toggles
    log_rewards: bool = True
    log_kl: bool = True
    frame_skip: int = 1
    hooks: list[Any] | None = None
    _target_: str = "torchrl.trainers.algorithms.configs.trainers._make_grpo_trainer"

    def __post_init__(self) -> None:
        super().__post_init__()


def _make_grpo_trainer(**kwargs) -> GRPOTrainer:
    from torchrl.trainers.trainers import Logger

    collector = kwargs.pop("collector")
    total_frames = kwargs.pop("total_frames")
    if total_frames is None:
        total_frames = collector.total_frames
    loss_module = kwargs.pop("loss_module")
    optimizer = kwargs.pop("optimizer", None)
    replay_buffer = kwargs.pop("replay_buffer", None)
    async_collection = kwargs.pop("async_collection", False)
    autocast_dtype = kwargs.pop("autocast_dtype", None)
    logger = kwargs.pop("logger", None)
    hooks = kwargs.pop("hooks", None)

    # Instantiate partial configs, mirroring the other trainer factories
    if not isinstance(collector, BaseCollector):
        if not async_collection:
            collector = collector()
        else:
            collector = collector(replay_buffer=replay_buffer)
    if not isinstance(loss_module, torch.nn.Module):
        loss_module = loss_module()
    if optimizer is not None and not isinstance(optimizer, torch.optim.Optimizer):
        optimizer = optimizer(params=loss_module.parameters())

    if logger is not None and not isinstance(logger, Logger):
        raise TypeError(f"logger must be a Logger or None, got {type(logger)}")

    if autocast_dtype is not None:
        if not hasattr(torch, autocast_dtype) or not isinstance(
            getattr(torch, autocast_dtype), torch.dtype
        ):
            raise ValueError(f"Unknown dtype name: {autocast_dtype!r}")
        kwargs["autocast_dtype"] = getattr(torch, autocast_dtype)

    trainer = GRPOTrainer(
        collector=collector,
        total_frames=total_frames,
        loss_module=loss_module,
        optimizer=optimizer,
        replay_buffer=replay_buffer,
        async_collection=async_collection,
        logger=logger,
        **kwargs,
    )
    _register_trainer_hooks(trainer, hooks)
    return trainer
