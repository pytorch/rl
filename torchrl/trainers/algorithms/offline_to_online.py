# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import pathlib

from collections.abc import Callable, Iterator, Mapping
from typing import Any

import torch
from tensordict import TensorDict, TensorDictBase

from tensordict.nn import TensorDictModuleBase
from tensordict.nn.utils import _set_dispatch_td_nn_modules
from tensordict.utils import NestedKey, unravel_key
from torch import optim

from torchrl.checkpoint import Checkpoint, CheckpointRotation
from torchrl.collectors import BaseCollector
from torchrl.data import ReplayBuffer, ReplayBufferEnsemble
from torchrl.data.replay_buffers.offline_to_online import OfflineToOnlineReplayBuffer
from torchrl.data.utils import DEVICE_TYPING
from torchrl.objectives.common import LossModule
from torchrl.objectives.utils import TargetNetUpdater
from torchrl.record.loggers import Logger
from torchrl.trainers.algorithms.sac import SACTrainer
from torchrl.trainers.trainers import OptimizationStepper, Trainer, TrainerHookBase

__all__ = [
    "OfflineToOnlineReplayBufferHook",
    "OfflineToOnlineAnnealHook",
    "OfflineToOnlineTrainer",
]


class OfflineToOnlineReplayBufferHook(TrainerHookBase):
    """Store collected transitions and sample offline/online training batches.

    Writes on ``pre_epoch``, samples on ``process_optim_batch``, and updates
    priorities after each loss when the buffer supports it. Collected
    data keeps the offline dataset's keys by default, allowing concatenation.
    Ensembles require offline then online members. Before online data arrives,
    sampling uses the offline member and applies the ensemble transform once.

    ``offline_copy_key`` copies selected transitions to offline storage; mask
    ensembles also return ``address_key`` for feedback updates. HIL-SERL uses
    this for interventions (Luo et al., https://arxiv.org/abs/2410.21845).

    For :class:`~torchrl.data.OfflineToOnlineReplayBuffer`, checkpoints save
    online data and appended offline copies. Restore with the original offline
    dataset already loaded. If copies have overwritten original rows, the full
    offline buffer is saved instead.

    Args:
        replay_buffer (ReplayBuffer, OfflineToOnlineReplayBuffer or ReplayBufferEnsemble):
            replay storage; an ensemble must contain offline and online members.

    Keyword Args:
        batch_size (int, optional): sample size. Defaults to ``None``, using
            the buffer's configured batch size.
        device (device, optional): destination for sampled batches. Defaults to
            ``None`` (keep the sampled device).
        align_to_offline_keys (bool, optional): project stored online
            transitions onto the offline schema (default ``True``).
        offline_copy_key (NestedKey, optional): boolean entry of the collected
            batch, one value per transition, marking transitions written to the
            offline member too. Requires a two-member ensemble in mask routing
            mode or an :class:`~torchrl.data.OfflineToOnlineReplayBuffer`. The
            copies use offline storage capacity and may overwrite old rows.
            Defaults to ``None`` (online buffer only).
        address_key (NestedKey, optional): entry of the returned batch holding the
            ensemble's write addresses. Defaults to ``"replay_address"``.
    """

    def __init__(
        self,
        replay_buffer: ReplayBuffer
        | OfflineToOnlineReplayBuffer
        | ReplayBufferEnsemble,
        *,
        batch_size: int | None = None,
        device: DEVICE_TYPING | None = None,
        align_to_offline_keys: bool = True,
        offline_copy_key: NestedKey | None = None,
        address_key: NestedKey = "replay_address",
    ) -> None:
        ensemble = isinstance(replay_buffer, ReplayBufferEnsemble)
        if ensemble and len(replay_buffer._rbs) != 2:
            raise ValueError(
                "An ensemble replay buffer must hold an offline and an online member, "
                f"got {len(replay_buffer._rbs)} members."
            )
        if offline_copy_key is not None:
            if ensemble and replay_buffer.routing_mode != "mask":
                raise ValueError(
                    "offline_copy_key requires an ensemble with routing_mode='mask'."
                )
            if not ensemble and not isinstance(
                replay_buffer, OfflineToOnlineReplayBuffer
            ):
                raise TypeError(
                    "offline_copy_key requires a ReplayBufferEnsemble or an "
                    "OfflineToOnlineReplayBuffer."
                )
            offline_copy_key = unravel_key(offline_copy_key)
        self.replay_buffer = replay_buffer
        self.batch_size = batch_size
        self.device = device
        self.align_to_offline_keys = align_to_offline_keys
        self.offline_copy_key = offline_copy_key
        self.address_key = unravel_key(address_key)
        self._offline_keys = None
        self._copy_base = 0
        self._copy_count = 0

    def _offline_member(self) -> ReplayBuffer:
        if isinstance(self.replay_buffer, OfflineToOnlineReplayBuffer):
            return self.replay_buffer.offline_buffer
        if isinstance(self.replay_buffer, ReplayBufferEnsemble):
            return self.replay_buffer[0]
        return self.replay_buffer

    def aligned_keys(self) -> list | None:
        if not self.align_to_offline_keys:
            return None
        if self._offline_keys is None:
            offline = self._offline_member()
            if not len(offline):
                return None
            probe = offline[0]
            self._offline_keys = [
                key for key in probe.keys(True, True) if key != "index"
            ]
        return self._offline_keys

    def extend(self, batch: TensorDictBase | None) -> TensorDictBase | None:
        if batch is None:
            return None
        if ("collector", "mask") in batch.keys(True):
            batch = batch[batch.get(("collector", "mask"))]
        else:
            batch = batch.reshape(-1)
        copy = None
        if self.offline_copy_key is not None:
            copy = batch.get(self.offline_copy_key).reshape(-1).bool().cpu()
        keys = self.aligned_keys()
        if keys is not None:
            batch = batch.select(*keys, strict=False)
        elif "collector" in batch.keys():
            batch = batch.exclude("collector")
        batch = batch.cpu()
        if isinstance(self.replay_buffer, ReplayBufferEnsemble):
            if self.replay_buffer.routing_mode == "mask":
                online = torch.ones(batch.shape[0], dtype=torch.bool)
                offline = copy if copy is not None else torch.zeros_like(online)
                routed = batch.clone(False)
                routed.set(
                    self.replay_buffer.routing_key, torch.stack([offline, online], -1)
                )
                addresses = self.replay_buffer.extend(routed)
            else:
                addresses = self.replay_buffer[1].extend(batch)
            if isinstance(addresses, TensorDictBase):
                addresses = addresses.refine_names(
                    *batch.names, *addresses.names[batch.ndim :]
                )
                batch.set(self.address_key, addresses)
            return batch
        self.replay_buffer.extend(batch)
        if copy is not None and copy.any():
            offline = self.replay_buffer.offline_buffer
            if not self._copy_count:
                self._copy_base = len(offline)
            offline.extend(batch[copy])
            self._copy_count += int(copy.sum())
        return batch

    def sample(self, batch: TensorDictBase) -> TensorDictBase:
        replay = self.replay_buffer
        if isinstance(replay, ReplayBufferEnsemble) and not len(replay[1]):
            sample = self._offline_only_sample(replay)
        else:
            sample = replay.sample(self.batch_size)
        return sample.to(self.device) if self.device is not None else sample

    def _offline_only_sample(self, replay: ReplayBufferEnsemble) -> TensorDictBase:
        """Samples the offline member, with an index the ensemble can route back.

        The ensemble's own transform is applied after the member's, as
        :meth:`~torchrl.data.ReplayBufferEnsemble.sample` does. The member's
        ``"index"`` is wrapped with ``"buffer_ids"`` set to the offline member,
        so priority updates through the ensemble reach it.
        """
        sample, info = replay[0].sample(
            self.batch_size or replay.batch_size, return_info=True
        )
        transform = replay.transform
        if transform is not None and len(transform):
            with sample.unlock_(), _set_dispatch_td_nn_modules(True):
                sample = transform(sample)
        index = info["index"]
        if isinstance(index, torch.Tensor):
            leading = sample.batch_size
            sample.set(
                "index",
                TensorDict(
                    {
                        "buffer_ids": torch.zeros(
                            leading, dtype=torch.long, device=index.device
                        ),
                        "index": index,
                    },
                    batch_size=leading,
                ),
            )
        return sample

    def _copies_state(self) -> dict:
        offline = self.replay_buffer.offline_buffer
        state = {"base": self._copy_base, "count": self._copy_count}
        if len(offline) == self._copy_base + self._copy_count:
            rows = offline.storage.get(torch.arange(self._copy_base, len(offline)))
            if isinstance(rows, TensorDictBase):
                state["rows"] = rows.cpu().to_dict()
                return state
        state["offline_buffer"] = offline.state_dict()
        return state

    def _load_copies(self, state: dict) -> None:
        offline = self.replay_buffer.offline_buffer
        if "offline_buffer" in state:
            offline.load_state_dict(state["offline_buffer"])
        else:
            if len(offline) != state["base"]:
                raise ValueError(
                    f"The checkpoint holds {state['count']} transitions copied to "
                    f"the offline buffer after its first {state['base']} rows, but "
                    f"the offline buffer holds {len(offline)} rows. Load it into an "
                    "offline buffer holding only the offline dataset."
                )
            offline.extend(TensorDict(state["rows"], batch_size=[state["count"]]))
        self._copy_base = state["base"]
        self._copy_count = state["count"]

    def state_dict(self) -> dict:
        if not isinstance(self.replay_buffer, OfflineToOnlineReplayBuffer):
            return self.replay_buffer.state_dict()
        state = {
            "online_buffer": self.replay_buffer.online_buffer.state_dict(),
            "offline_fraction": self.replay_buffer._offline_fraction,
            "base_offline_fraction": self.replay_buffer._base_offline_fraction,
        }
        if self._copy_count:
            state["offline_copies"] = self._copies_state()
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        if not isinstance(self.replay_buffer, OfflineToOnlineReplayBuffer):
            self.replay_buffer.load_state_dict(state_dict)
            return
        self.replay_buffer.online_buffer.load_state_dict(state_dict["online_buffer"])
        if "offline_copies" in state_dict:
            self._load_copies(state_dict["offline_copies"])
        self.replay_buffer._offline_fraction = state_dict.get(
            "offline_fraction", self.replay_buffer._offline_fraction
        )
        self.replay_buffer._base_offline_fraction = state_dict.get(
            "base_offline_fraction", self.replay_buffer._base_offline_fraction
        )

    def register(self, trainer, name: str = "replay_buffer") -> None:
        trainer.register_op("pre_epoch", self.extend)
        trainer.register_op("process_optim_batch", self.sample)
        update_priority = getattr(
            self.replay_buffer, "update_tensordict_priority", None
        )
        if update_priority is not None:
            trainer.register_op("post_loss", update_priority)
        trainer.register_module(name, self)


class OfflineToOnlineAnnealHook(TrainerHookBase):
    """Linearly decays the buffer's offline sampling fraction during training.

    Once per collected batch (``post_steps``) it calls
    :meth:`OfflineToOnlineReplayBuffer.anneal` with the trainer's current
    ``collected_frames``, so sampling shifts from offline-dominant to purely
    online over ``anneal_frames`` frames.
    """

    def __init__(
        self,
        trainer,
        replay_buffer: OfflineToOnlineReplayBuffer,
        anneal_frames: int,
    ) -> None:
        self.trainer = trainer
        self.replay_buffer = replay_buffer
        self.anneal_frames = anneal_frames

    def __call__(self) -> None:
        self.replay_buffer.anneal(self.trainer.collected_frames, self.anneal_frames)

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state_dict: dict) -> None:
        pass

    def register(self, trainer, name: str = "offline_to_online_anneal") -> None:
        trainer.register_op("post_steps", self)
        trainer.register_module(name, self)


class OfflinePretrainingCollector:
    """Run offline updates before online collection, deferring collector creation."""

    def __init__(
        self,
        trainer: OfflineToOnlineTrainer,
        collector: BaseCollector | Callable[[], BaseCollector] | None,
    ) -> None:
        self.trainer = trainer
        self.collector = collector if isinstance(collector, BaseCollector) else None
        self.factory = collector if self.collector is None else None
        self.seed = None

    @property
    def init_random_frames(self) -> int:
        return self.collector.init_random_frames

    def __iter__(self) -> Iterator[TensorDictBase]:
        trainer = self.trainer
        while (
            trainer.completed_steps < trainer.offline_steps
            and not trainer._stop_training
        ):
            trainer.update()
            if (
                trainer.completed_steps < trainer.offline_steps
                and not trainer._stop_training
                and trainer.completed_steps % max(trainer.save_trainer_interval, 1) == 0
            ):
                trainer.save_trainer(force_save=True)
        trainer.save_trainer(force_save=True)
        if trainer._stop_training or trainer.collected_frames >= trainer.total_frames:
            return
        collector = self.get_collector()
        collector.update_policy_weights_(
            TensorDict.from_module(trainer.collector_policy)
        )
        for batch in collector:
            if ("collector", "mask") in batch.keys(True):
                batch = batch[batch["collector", "mask"]]
            if batch.batch_size.numel():
                yield batch

    def get_collector(self) -> BaseCollector:
        """Create the collector when collection or environment metadata requires it."""
        if self.collector is None:
            self.collector = self.factory()
            if self.seed is not None:
                seed, kwargs = self.seed
                self.collector.set_seed(seed, **kwargs)
        return self.collector

    def update_policy_weights_(self, weights: TensorDictBase | None = None) -> None:
        if self.collector is not None:
            if weights is None:
                weights = TensorDict.from_module(self.trainer.collector_policy)
            self.collector.update_policy_weights_(weights)

    def set_seed(self, seed: int, **kwargs) -> int:
        if self.collector is not None:
            return self.collector.set_seed(seed, **kwargs)
        self.seed = seed, kwargs
        return seed

    def getattr_env(self, name: str) -> Any:
        return self.get_collector().getattr_env(name)

    def shutdown(self) -> None:
        if self.collector is not None:
            self.collector.shutdown()

    def state_dict(self) -> dict[str, Any]:
        return {
            "collector": self.collector.state_dict()
            if self.collector is not None
            else None,
            "seed": self.seed,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.seed = state.get("seed", self.seed)
        if state["collector"] is not None:
            self.get_collector().load_state_dict(state["collector"])


class OfflineToOnlineTrainer(SACTrainer):
    """Train from offline replay before optional online fine-tuning.

    See also :class:`~torchrl.trainers.algorithms.configs.OfflineToOnlineTrainerConfig`
    for the Hydra configuration counterpart.

    Builds on :class:`~torchrl.trainers.algorithms.SACTrainer` target updates,
    collector weight synchronization and logging. Offline updates precede online
    collection within the standard Trainer lifecycle. With a mixed buffer,
    online collection anneals the offline sampling fraction over ``anneal_frames``.

    Args:
        collector (BaseCollector or callable, optional): online collector or a
            factory called after offline training, unless loss initialization
            requires environment metadata first. Defaults to ``None``.
        total_frames (int): online frames to collect. Defaults to zero.
        frame_skip (int): frames skipped between policy updates. Defaults to one.
        optim_steps_per_batch (int): updates per collected batch. Defaults to one.
        loss_module (LossModule): actor-critic objective with an ``actor_network``.
        replay_buffer (ReplayBuffer, OfflineToOnlineReplayBuffer or ReplayBufferEnsemble):
            regular replay storage, independently sampled offline and online
            buffers, or an ensemble of an offline and an online member sampled
            in fixed fractions.

    Keyword Args:
        anneal_frames (int, optional): frames over which ``offline_fraction``
            decays to 0. Defaults to ``total_frames``; pass ``<= 0`` to keep the
            fraction fixed.
        batch_size (int, optional): replay-buffer sampling batch size.
        offline_copy_key (NestedKey, optional): boolean entry marking collected
            transitions that are stored in the offline buffer as well, such as
            human interventions. See :class:`OfflineToOnlineReplayBufferHook`.
            Defaults to ``None``.

        optimization_stepper (OptimizationStepper, optional): runs each update in
            place of ``optimizer``, e.g.
            :class:`~torchrl.trainers.algorithms.sac.SACOptimizationStepper`.
            Defaults to ``None``.
        collector_policy (TensorDictModuleBase, optional): policy synchronized
            before online collection and after updates. Must share the loss's
            actor parameters, including when wrapped for exploration. Defaults
            to ``loss_module.actor_network``; requires the local learner backend.
        offline_steps (int): gradient updates before online collection (default zero).
        device (device, optional): device for sampled training batches.
        compile_loss (bool): compile the loss module, retaining its checkpoint keys.

    A regular replay buffer retains offline and online transitions together. A
    mixed offline-to-online buffer instead controls their sampling fractions.
    The collector may be omitted for offline-only training or supplied as a
    factory, created when collection or environment metadata requires it.
    Losses are logged by update count
    during pretraining and by collected frames during online training.

    See :class:`~torchrl.trainers.algorithms.SACTrainer` for the remaining
    keyword arguments.

    .. note:: Experimental/prototype feature; the API may change.
    """

    def __init__(
        self,
        *,
        collector: BaseCollector | Callable[[], BaseCollector] | None = None,
        total_frames: int = 0,
        frame_skip: int = 1,
        optim_steps_per_batch: int = 1,
        loss_module: LossModule | Callable[[TensorDictBase], TensorDictBase],
        replay_buffer: ReplayBuffer
        | OfflineToOnlineReplayBuffer
        | ReplayBufferEnsemble,
        offline_steps: int = 0,
        device: DEVICE_TYPING | None = None,
        compile_loss: bool = False,
        anneal_frames: int | None = None,
        batch_size: int | None = None,
        offline_copy_key: NestedKey | None = None,
        optimizer: optim.Optimizer | None = None,
        optimization_stepper: OptimizationStepper | None = None,
        collector_policy: TensorDictModuleBase | None = None,
        logger: Logger | None = None,
        clip_grad_norm: bool = True,
        clip_norm: float | None = None,
        progress_bar: bool = True,
        seed: int | None = None,
        save_trainer_interval: int = 10000,
        log_interval: int = 10000,
        save_trainer_file: str | pathlib.Path | None = None,
        checkpoint: Checkpoint | None = None,
        checkpoint_rotation: CheckpointRotation | None = None,
        checkpoint_metadata: Callable[[Trainer], Mapping[str, Any]] | None = None,
        enable_logging: bool = True,
        log_rewards: bool = True,
        log_actions: bool = True,
        log_observations: bool = False,
        target_net_updater: TargetNetUpdater | None = None,
        async_collection: bool = False,
        log_timings: bool = False,
        auto_log_optim_steps: bool = True,
        done_key: NestedKey = "done",
        terminated_key: NestedKey = "terminated",
        reward_key: NestedKey = "reward",
        episode_reward_key: NestedKey = "reward_sum",
        action_key: NestedKey = "action",
        observation_key: NestedKey = "observation",
    ) -> None:
        if offline_steps < 0 or total_frames < 0:
            raise ValueError("Training budgets must be nonnegative.")
        if total_frames and collector is None:
            raise ValueError("Online training requires a collector.")
        self.offline_steps = offline_steps
        if (
            offline_steps
            or total_frames == 0
            or not isinstance(collector, BaseCollector)
        ):
            collector = OfflinePretrainingCollector(self, collector)
        if async_collection:
            raise ValueError(
                "OfflineToOnlineTrainer does not support async_collection."
            )

        super().__init__(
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
            replay_buffer=None,
            enable_logging=enable_logging,
            log_rewards=log_rewards,
            log_actions=log_actions,
            log_observations=log_observations,
            target_net_updater=target_net_updater,
            async_collection=False,
            log_timings=log_timings,
            auto_log_optim_steps=auto_log_optim_steps,
            done_key=done_key,
            terminated_key=terminated_key,
            reward_key=reward_key,
            episode_reward_key=episode_reward_key,
            action_key=action_key,
            observation_key=observation_key,
        )

        self.replay_buffer = replay_buffer
        self.anneal_frames = total_frames if anneal_frames is None else anneal_frames

        if device is None and isinstance(replay_buffer, OfflineToOnlineReplayBuffer):
            device = getattr(replay_buffer.online_buffer.storage, "device", "cpu")
        self.device = device
        self.batch_size = batch_size
        self.replay_hook = OfflineToOnlineReplayBufferHook(
            replay_buffer,
            batch_size=batch_size,
            device=device,
            offline_copy_key=offline_copy_key,
        )
        self.replay_hook.register(self)

        if (
            isinstance(replay_buffer, OfflineToOnlineReplayBuffer)
            and self.anneal_frames > 0
        ):
            OfflineToOnlineAnnealHook(self, replay_buffer, self.anneal_frames).register(
                self
            )

        self.register_module("target_net_updater", target_net_updater)
        self.register_op("post_optim_complete_log", self.record_update)
        if compile_loss:
            self.loss_module.compile(fullgraph=True)

    @property
    def completed_steps(self) -> int:
        """Number of completed offline and online updates."""
        return self._optim_count

    @property
    def checkpoint_step(self) -> int:
        """Use update counts across both phases when pretraining is configured."""
        return self.completed_steps if self.offline_steps else super().checkpoint_step

    def record_update(self, step: int, losses: TensorDictBase) -> None:
        self.metrics = losses.detach()
        if (
            self.auto_log_optim_steps
            and self.collected_frames == 0
            and self.logger is not None
        ):
            if step % max(self._log_interval, 1) == 0:
                for key, value in self.metrics.items():
                    if value.ndim == 0:
                        self.logger.log_scalar(key, value.item(), step=step)

    def update(self) -> TensorDictBase:
        """Run one replay update through the standard optimization hooks."""
        self.optim_steps(None, optim_steps_per_batch=1)
        return self.metrics

    def shutdown(self) -> None:
        """Release the online collector, if it was initialized."""
        self.collector.shutdown()
