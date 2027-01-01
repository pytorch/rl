# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import inspect
import os
import shutil
import signal
import sys
import tempfile
import warnings
from argparse import Namespace
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from copy import deepcopy
from functools import partial
from operator import attrgetter
from os import path, walk
from time import sleep
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

_has_tb = importlib.util.find_spec("tensorboard") is not None
_has_hydra = importlib.util.find_spec("hydra") is not None

from tensordict import LazyStackedTensorDict, TensorDict, UnbatchedTensor
from tensordict.nn import (
    NormalParamExtractor,
    ProbabilisticTensorDictModule,
    ProbabilisticTensorDictSequential,
    TensorDictModule,
    TensorDictSequential,
)
from torchrl.checkpoint import Checkpoint, CheckpointError, CheckpointRotation
from torchrl.collectors import BaseCollector, Collector
from torchrl.data import (
    Bounded,
    Composite,
    LazyMemmapStorage,
    LazyTensorStorage,
    ListStorage,
    OfflineToOnlineReplayBuffer,
    ReplayBuffer,
    ReplayBufferEnsemble,
    SamplerWithoutReplacement,
    TensorDictPrioritizedReplayBuffer,
    TensorDictReplayBuffer,
    TensorDictRoundRobinWriter,
)
from torchrl.envs import (
    Compose,
    GymEnv,
    ParallelEnv,
    RenameTransform,
    RewardScaling,
    SerialEnv,
    StepCounter,
    TransformedEnv,
)
from torchrl.envs.libs.gym import _has_gym
from torchrl.modules import (
    AdditiveGaussianModule,
    EGreedyModule,
    FlowMatchingPolicy,
    GRUModule,
    MLP,
    OneStepPolicy,
    ProbabilisticActor,
    QValueActor,
    TanhNormal,
    TdMpc2Planner,
    ValueOperator,
)
from torchrl.objectives import (
    ClipPPOLoss,
    CQLLoss,
    DQNLoss,
    FQLLoss,
    HardUpdate,
    LossModule,
    SACLoss,
    SoftUpdate,
    TdMpc2Loss,
)
from torchrl.record import CSVLogger, VideoRecorder
from torchrl.record.loggers.common import PrefixLogger
from torchrl.testing import PONG_VERSIONED
from torchrl.testing.mocking_classes import (
    AddPixelsTransform,
    ContinuousActionVecMockEnv,
    CountingEnv,
    CountingEnvCountPolicy,
    DiscreteActionVecMockEnv,
)
from torchrl.trainers import EvaluatorHook, LogValidationReward, Trainer
from torchrl.trainers._execution import _Learner
from torchrl.trainers.algorithms import FQLTrainer
from torchrl.trainers.algorithms.a2c import A2CTrainer
from torchrl.trainers.algorithms.cql import CQLTrainer
from torchrl.trainers.algorithms.ddpg import DDPGTrainer
from torchrl.trainers.algorithms.dqn import DQNTrainer
from torchrl.trainers.algorithms.grpo import GRPOTrainer
from torchrl.trainers.algorithms.iql import IQLTrainer
from torchrl.trainers.algorithms.offline_to_online import (
    OfflineToOnlineReplayBufferHook,
    OfflineToOnlineTrainer,
)
from torchrl.trainers.algorithms.ppo import PPOTrainer
from torchrl.trainers.algorithms.reinforce import ReinforceTrainer
from torchrl.trainers.algorithms.sac import SACOptimizationStepper, SACTrainer
from torchrl.trainers.algorithms.td3 import TD3Trainer
from torchrl.trainers.algorithms.tdmpc2 import TdMpc2OptimizationStepper, TdMpc2Trainer
from torchrl.trainers.helpers import transformed_env_constructor
from torchrl.trainers.reward_feedback import (
    ClaimedPositives,
    HumanFeedbackLogger,
    LabelProvenance,
    OracleAnswerer,
    RewardFeedbackHook,
    RewardModelHook,
    TopConfidence,
)
from torchrl.trainers.trainers import (
    _has_tqdm,
    _has_ts,
    _torch_load_defaults,
    BatchSubSampler,
    CountFramesLog,
    DefaultOptimizationStepper,
    EarlyStopping,
    LogScalar,
    LRSchedulerHook,
    mask_batch,
    MixedPrecisionOptimizationStepper,
    OptimizationStepper,
    OptimizerHook,
    ReplayBufferTrainer,
    REWARD_KEY,
    RewardNormalizer,
    SelectKeys,
    TargetNetUpdaterHook,
    UpdateWeights,
    ValueEstimatorHook,
)

_has_ale = importlib.util.find_spec("ale_py") is not None


def _fun_checker(fun, checker):
    def new_fun(*args, **kwargs):
        checker[0] = True
        return fun(*args, **kwargs)

    return new_fun, fun


class MockingOptim:
    param_groups = [{"params": []}]


class MockingCollector:
    called_update_policy_weights_ = False

    def __init__(self, source_policy=None):
        self.source_policy = source_policy
        self.policy = deepcopy(source_policy) if source_policy is not None else None
        self.called_update_policy_weights_ = False

    def set_seed(self, seed, **kwargs):
        return seed

    def update_policy_weights_(self, policy=None):
        self.called_update_policy_weights_ = True
        policy = self.source_policy if policy is None else policy
        if policy is not None:
            self.policy.load_state_dict(policy.state_dict())

    def shutdown(self):
        pass

    def state_dict(self):
        if self.policy is None:
            return {}
        return {"policy": self.policy.state_dict()}

    def load_state_dict(self, state_dict):
        if self.policy is not None:
            self.policy.load_state_dict(state_dict["policy"])


class MockingIterableCollector(MockingCollector):
    def __init__(self, batches):
        super().__init__()
        self._batches = batches
        self.init_random_frames = 10**9
        self.shutdown_calls = 0

    def __iter__(self):
        return iter(self._batches)

    def shutdown(self):
        self.shutdown_calls += 1


class ActionSpecCollector(MockingCollector):
    def __init__(self, source_policy, action_spec):
        super().__init__(source_policy)
        self.action_spec = action_spec
        self.action_spec_queries = 0

    def getattr_env(self, name):
        assert name == "full_action_spec_unbatched"
        self.action_spec_queries += 1
        return Composite(action=self.action_spec)


class MockingLossModule(nn.Module):
    pass


class TestEntropyTrainerActionSpec:
    @staticmethod
    def _make_loss(loss_cls, *, target_entropy, actor_has_spec):
        action_spec = Bounded(-torch.ones(2), torch.ones(2), (2,))
        actor_module = TensorDictModule(
            nn.Sequential(nn.Linear(3, 4), NormalParamExtractor()),
            in_keys=["observation"],
            out_keys=["loc", "scale"],
        )
        actor = ProbabilisticActor(
            module=actor_module,
            in_keys=["loc", "scale"],
            out_keys=["action"],
            distribution_class=TanhNormal,
            spec=action_spec if actor_has_spec else None,
        )

        class QValue(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(5, 1)

            def forward(self, observation, action):
                return self.linear(torch.cat([observation, action], -1))

        qvalue = ValueOperator(QValue(), in_keys=["observation", "action"])
        loss = loss_cls(actor, qvalue, target_entropy=target_entropy)
        return loss, action_spec

    @staticmethod
    def _make_trainer(trainer_cls, loss, collector):
        with pytest.warns(UserWarning, match="experimental/prototype"):
            return trainer_cls(
                collector=collector,
                total_frames=1,
                frame_skip=1,
                optim_steps_per_batch=1,
                loss_module=loss,
                optimizer=None,
                target_net_updater=SoftUpdate(loss, eps=0.99),
                progress_bar=False,
                enable_logging=False,
            )

    @pytest.mark.parametrize(
        "trainer_cls,loss_cls", [(SACTrainer, SACLoss), (CQLTrainer, CQLLoss)]
    )
    @pytest.mark.parametrize(
        "target_entropy,actor_has_spec,expected_target_entropy",
        [(0.0, False, 0.0), ("auto", True, -2.0)],
    )
    def test_resolved_target_entropy_does_not_require_collector_env(
        self,
        trainer_cls,
        loss_cls,
        target_entropy,
        actor_has_spec,
        expected_target_entropy,
    ):
        loss, _ = self._make_loss(
            loss_cls,
            target_entropy=target_entropy,
            actor_has_spec=actor_has_spec,
        )
        collector = MockingCollector(source_policy=loss.actor_network)

        trainer = self._make_trainer(trainer_cls, loss, collector)

        torch.testing.assert_close(
            trainer.loss_module.target_entropy,
            torch.tensor(expected_target_entropy),
        )

    def test_sac_uses_collector_spec_when_target_entropy_cannot_be_resolved(self):
        loss, action_spec = self._make_loss(
            SACLoss, target_entropy="auto", actor_has_spec=False
        )
        collector = ActionSpecCollector(loss.actor_network, action_spec)

        trainer = self._make_trainer(SACTrainer, loss, collector)

        torch.testing.assert_close(
            trainer.loss_module.target_entropy, torch.tensor(-2.0)
        )
        assert collector.action_spec_queries == 1


class MockingLogger:
    def __init__(self):
        self.value = 0

    def state_dict(self):
        return {"value": self.value}

    def load_state_dict(self, state_dict):
        self.value = state_dict["value"]


class MockingReplayBufferHook:
    def __init__(self, fraction=0.0):
        self.replay_buffer = object()
        self.fraction = fraction

    def state_dict(self):
        return {"fraction": self.fraction}

    def load_state_dict(self, state_dict):
        self.fraction = state_dict["fraction"]


_mocking_optim = MockingOptim()


def mocking_trainer(
    file=None,
    optimizer=_mocking_optim,
    optimization_stepper=None,
    checkpoint=None,
    checkpoint_rotation=None,
    checkpoint_metadata=None,
    logger=None,
    with_policy=False,
) -> Trainer:
    loss_module = MockingLossModule()
    if with_policy:
        loss_module.actor_network = nn.Linear(2, 2)
    collector = MockingCollector(getattr(loss_module, "actor_network", None))
    trainer = Trainer(
        collector=collector,
        total_frames=None,
        frame_skip=None,
        optim_steps_per_batch=None,
        loss_module=loss_module,
        optimizer=optimizer,
        optimization_stepper=optimization_stepper,
        logger=logger,
        save_trainer_file=file,
        checkpoint=checkpoint,
        checkpoint_rotation=checkpoint_rotation,
        checkpoint_metadata=checkpoint_metadata,
    )
    trainer._pbar_str = OrderedDict()
    return trainer


@pytest.mark.parametrize("format", ["directory", "archive"])
def test_unified_trainer_checkpoint(tmp_path, format):
    path = tmp_path / "trainer-checkpoint"
    trainer = mocking_trainer(
        file=path,
        checkpoint=Checkpoint(format=format),
    )
    assert {"collector", "loss_module", "trainer_state"}.issubset(
        trainer.checkpoint.components
    )
    trainer.collected_frames = 41
    trainer._optim_count = 7
    trainer.save_trainer(force_save=True)
    manifest = Checkpoint.manifest(path)
    assert {"collector", "loss_module", "trainer_state"}.issubset(
        manifest["components"]
    )

    restored = mocking_trainer(checkpoint=Checkpoint())
    restored.load_from_file(path)
    assert restored.collected_frames == 41
    assert restored._optim_count == 7


@pytest.mark.parametrize("format", ["directory", "archive"])
def test_unified_trainer_resyncs_collector_policy_after_load(tmp_path, format):
    path = tmp_path / "trainer-checkpoint"
    source = mocking_trainer(
        file=path,
        checkpoint=Checkpoint(format=format),
        with_policy=True,
    )
    with torch.no_grad():
        for parameter in source.loss_module.actor_network.parameters():
            parameter.fill_(3.0)
    assert any(
        not torch.equal(source.collector.policy.state_dict()[key], value)
        for key, value in source.loss_module.actor_network.state_dict().items()
    )
    source.save_trainer(force_save=True)

    restored = mocking_trainer(checkpoint=Checkpoint(), with_policy=True)
    restored.load_from_file(path)

    assert restored.collector.called_update_policy_weights_
    for key, value in restored.loss_module.actor_network.state_dict().items():
        torch.testing.assert_close(restored.collector.policy.state_dict()[key], value)


def test_unified_trainer_default_component_selection(tmp_path):
    path = tmp_path / "trainer-checkpoint"
    trainer = mocking_trainer(
        file=path,
        checkpoint=Checkpoint(save_components={"trainer_state"}),
    )
    trainer.save_trainer(force_save=True)
    assert set(Checkpoint.manifest(path)["components"]) == {"trainer_state"}


def test_unified_trainer_checkpoint_rotation(tmp_path):
    score = {"value": 1.0}
    rotation = CheckpointRotation(
        tmp_path / "checkpoints",
        keep_last=1,
        keep_best=("eval_reward", "max"),
    )
    trainer = mocking_trainer(
        checkpoint=Checkpoint(),
        checkpoint_rotation=rotation,
        checkpoint_metadata=lambda trainer: {"eval_reward": score["value"]},
    )

    for frames, reward in ((10, 1.0), (20, 5.0), (30, 2.0)):
        trainer.collected_frames = frames
        trainer._optim_count = frames // 2
        score["value"] = reward
        trainer.save_trainer(force_save=True)

    paths = rotation.checkpoints()
    assert [path.name for path in paths] == [
        "checkpoint-000000000020",
        "checkpoint-000000000030",
    ]
    assert rotation.best() == paths[0]
    assert rotation.latest() == paths[1]
    assert Checkpoint.manifest(paths[1])["metadata"] == {
        "collected_frames": 30,
        "eval_reward": 2.0,
        "optim_steps": 15,
    }

    restored = mocking_trainer(checkpoint=Checkpoint())
    restored.load_from_file(rotation.latest())
    assert restored.collected_frames == 30
    assert restored._optim_count == 15


class _RNGConsumingModule:
    """Trainer module whose restore draws a random number."""

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict):
        torch.rand(())


class _PausableCollector(MockingIterableCollector):
    def __init__(self):
        super().__init__(batches=[])
        self.pause_calls = 0
        self.paused = False

    @contextlib.contextmanager
    def pause(self):
        self.pause_calls += 1
        self.paused = True
        try:
            yield
        finally:
            self.paused = False


class _UnpausableCollector(MockingIterableCollector):
    def __init__(self):
        super().__init__(batches=[])

    @contextlib.contextmanager
    def pause(self):
        # Mirrors BaseCollector.pause, which raises without yielding.
        raise NotImplementedError("pause() is not implemented.")


class _PauseProbe:
    def __init__(self, collector):
        self.collector = collector
        self.paused_at_save = []

    def state_dict(self):
        self.paused_at_save.append(self.collector.paused)
        return {}

    def load_state_dict(self, state_dict):
        pass


def _loop_trainer(collector, path=None, **kwargs):
    return Trainer(
        collector=collector,
        total_frames=100,
        frame_skip=1,
        optim_steps_per_batch=1,
        loss_module=MockingLossModule(),
        optimizer=None,
        progress_bar=False,
        save_trainer_file=path,
        checkpoint=Checkpoint() if path is not None else None,
        **kwargs,
    )


class TestTrainerResume:
    def test_rng_last(self, tmp_path):
        path = tmp_path / "trainer-checkpoint"
        trainer = mocking_trainer(file=path, checkpoint=Checkpoint(), with_policy=True)
        # Sorts after "rng": a single load pass would consume random numbers
        # after the RNG state had been restored.
        trainer.register_module("zz_consumer", _RNGConsumingModule())
        assert "rng" in trainer.checkpoint.components
        torch.manual_seed(0)
        trainer.save_trainer(force_save=True)
        expected = torch.rand(3)

        torch.manual_seed(1)
        restored = mocking_trainer(checkpoint=Checkpoint(), with_policy=True)
        restored.register_module("zz_consumer", _RNGConsumingModule())
        restored.load_from_file(path)
        assert restored.collector.called_update_policy_weights_
        torch.testing.assert_close(torch.rand(3), expected)

    def test_no_rng(self, tmp_path):
        # Checkpoints written before "rng" was registered load under
        # strict="error" and leave the process RNG untouched.
        path = tmp_path / "trainer-checkpoint"
        trainer = mocking_trainer(checkpoint=Checkpoint())
        trainer.collected_frames = 5
        trainer.checkpoint.save(
            path, components=set(trainer.checkpoint.components) - {"rng"}
        )
        torch.manual_seed(3)
        expected = torch.rand(2)
        torch.manual_seed(3)
        restored = mocking_trainer(checkpoint=Checkpoint(strict="error"))
        restored.load_from_file(path)
        assert restored.collected_frames == 5
        torch.testing.assert_close(torch.rand(2), expected)

    def test_rotation_dir(self, tmp_path):
        directory = tmp_path / "checkpoints"
        rotation = CheckpointRotation(directory, keep_last=2)
        trainer = mocking_trainer(checkpoint=Checkpoint(), checkpoint_rotation=rotation)
        for frames in (10, 20):
            trainer.collected_frames = frames
            trainer.save_trainer(force_save=True)

        restored = mocking_trainer(checkpoint=Checkpoint())
        restored.load_from_file(directory)
        assert restored.collected_frames == 20

        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(FileNotFoundError, match="No checkpoint"):
            mocking_trainer(checkpoint=Checkpoint()).load_from_file(empty)

    def test_async_pause(self, tmp_path):
        collector = _PausableCollector()
        trainer = _loop_trainer(
            collector, tmp_path / "checkpoint", async_collection=True
        )
        probe = _PauseProbe(collector)
        trainer.checkpoint.register("probe", probe)
        trainer.collected_frames = 5
        trainer._save_trainer_at_boundary()
        assert collector.pause_calls == 0
        trainer._save_trainer_at_boundary(force_save=True)
        assert collector.pause_calls == 1
        assert probe.paused_at_save == [True]
        assert not collector.paused
        assert Checkpoint.is_checkpoint(tmp_path / "checkpoint")

        trainer.async_collection = False
        trainer._save_trainer_at_boundary(force_save=True)
        assert collector.pause_calls == 1

        trainer = _loop_trainer(
            _UnpausableCollector(), tmp_path / "unpausable", async_collection=True
        )
        trainer._save_trainer_at_boundary(force_save=True)
        assert Checkpoint.is_checkpoint(tmp_path / "unpausable")
        assert "collector.pause" in trainer._checkpoint_skip_warnings

    def test_shutdown_on_error(self):
        batch = TensorDict({("next", "reward"): torch.tensor([1.0])}, [1])
        collector = MockingIterableCollector(batches=[batch])
        trainer = _loop_trainer(collector)

        def fail(batch):
            raise RuntimeError("hook failure")

        trainer.register_op("batch_process", fail)
        with pytest.raises(RuntimeError, match="hook failure"):
            trainer.train()
        assert collector.shutdown_calls == 1


def _reward_batches(count):
    return [
        TensorDict({("next", "reward"): torch.tensor([1.0])}, [1]) for _ in range(count)
    ]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal delivery")
class TestStopOnSignal:
    def test_saves_and_stops(self, tmp_path):
        collector = MockingIterableCollector(batches=_reward_batches(5))
        trainer = _loop_trainer(collector, tmp_path / "checkpoint")

        def interrupt(batch):
            # Delivered while the second batch is processed: the loop finishes
            # that batch, saves and stops instead of running the remaining three.
            if trainer.collected_frames == 1:
                signal.raise_signal(signal.SIGINT)

        trainer.register_op("batch_process", interrupt)
        previous = signal.getsignal(signal.SIGINT)
        with trainer.stop_on_signal() as stop:
            trainer.train()
        assert signal.getsignal(signal.SIGINT) is previous
        assert stop.requested
        assert trainer._stop_reason == "received SIGINT"
        assert trainer.collected_frames == 2
        assert collector.shutdown_calls == 1

        restored = _loop_trainer(
            MockingIterableCollector(batches=[]), tmp_path / "checkpoint"
        )
        restored.load_from_file(tmp_path / "checkpoint")
        assert restored.collected_frames == 2

    def test_second_signal(self):
        collector = MockingIterableCollector(batches=_reward_batches(5))
        trainer = _loop_trainer(collector)

        def interrupt(batch):
            signal.raise_signal(signal.SIGINT)
            signal.raise_signal(signal.SIGINT)

        trainer.register_op("batch_process", interrupt)
        with pytest.raises(KeyboardInterrupt), trainer.stop_on_signal():
            trainer.train()
        assert collector.shutdown_calls == 1


def test_checkpoint_rotation_is_a_save_destination(tmp_path):
    rotation = CheckpointRotation(tmp_path / "checkpoints", keep_last=1)
    trainer = mocking_trainer(
        checkpoint=Checkpoint(),
        checkpoint_rotation=rotation,
    )
    trainer.save_trainer_interval = 10
    trainer.collected_frames = 11

    trainer.save_trainer()

    assert rotation.latest() is not None


def test_checkpoint_rotation_requires_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="requires checkpoint"):
        mocking_trainer(
            checkpoint_rotation=CheckpointRotation(tmp_path, keep_last=1),
        )


def test_checkpoint_rotation_rejects_save_trainer_file(tmp_path):
    with pytest.raises(ValueError, match="cannot both be set"):
        mocking_trainer(
            file=tmp_path / "checkpoint",
            checkpoint=Checkpoint(),
            checkpoint_rotation=CheckpointRotation(tmp_path / "rotation", keep_last=1),
        )


def test_checkpoint_metadata_requires_rotation():
    with pytest.raises(ValueError, match="requires checkpoint_rotation"):
        mocking_trainer(
            checkpoint=Checkpoint(),
            checkpoint_metadata=lambda trainer: {},
        )


def test_checkpoint_metadata_must_return_mapping(tmp_path):
    trainer = mocking_trainer(
        checkpoint=Checkpoint(),
        checkpoint_rotation=CheckpointRotation(tmp_path, keep_last=1),
        checkpoint_metadata=lambda trainer: None,
    )

    with pytest.raises(TypeError, match="must return a mapping"):
        trainer.save_trainer(force_save=True)


class TestSelectKeys:
    def test_selectkeys(self):
        trainer = mocking_trainer()
        key1 = "first key"
        key2 = "second key"
        td = TensorDict(
            {
                key1: torch.randn(3),
                key2: torch.randn(3),
            },
            [],
        )
        trainer.register_op("batch_process", SelectKeys([key1]))
        td_out = trainer._process_batch_hook(td)
        assert key1 in td_out.keys()
        assert key2 not in td_out.keys()

    def test_selectkeys_statedict(self):
        if not _has_ts:
            os.environ["CKPT_BACKEND"] = "torch"
        trainer = mocking_trainer()
        key1 = "first key"
        key2 = "second key"
        td = TensorDict(
            {
                key1: torch.randn(3),
                key2: torch.randn(3),
            },
            [],
        )
        hook = SelectKeys([key1])
        hook.register(trainer)
        trainer._process_batch_hook(td)

        trainer2 = mocking_trainer()
        hook2 = SelectKeys([key1])
        hook2.register(trainer2)
        sd = trainer.state_dict()
        assert not len(sd["select_keys"])
        trainer2.load_state_dict(sd)

    @pytest.mark.parametrize("backend", ["torchsnapshot", "torch", "memmap"])
    def test_selectkeys_save(self, backend):
        if not _has_ts and backend == "torchsnapshot":
            pytest.skip("torchsnapshot not found")
        # we overwrite the method to make sure that load_state_dict and state_dict are being called
        state_dict_has_been_called = [False]
        load_state_dict_has_been_called = [False]
        SelectKeys.state_dict, SelectKeys_state_dict = _fun_checker(
            SelectKeys.state_dict, state_dict_has_been_called
        )
        SelectKeys.load_state_dict, SelectKeys_load_state_dict = _fun_checker(
            SelectKeys.load_state_dict, load_state_dict_has_been_called
        )

        os.environ["CKPT_BACKEND"] = backend

        with tempfile.TemporaryDirectory() as tmpdirname:
            if backend == "torch":
                file = path.join(tmpdirname, "file.pt")
            elif backend == "torchsnapshot":
                file = tmpdirname
            elif backend == "memmap":
                file = path.join(tmpdirname, "ckpt")
            else:
                raise NotImplementedError
            trainer = mocking_trainer(file=file)
            key1 = "first key"
            key2 = "second key"
            td = TensorDict(
                {
                    key1: torch.randn(3),
                    key2: torch.randn(3),
                },
                [],
            )
            select_keys = SelectKeys([key1])
            select_keys.register(trainer)
            trainer._process_batch_hook(td)
            trainer.save_trainer(force_save=True)
            assert state_dict_has_been_called[0]

            trainer2 = mocking_trainer()
            select_keys2 = SelectKeys([key1])
            select_keys2.register(trainer2)

            trainer2.load_from_file(file)
            assert state_dict_has_been_called[0]
            assert load_state_dict_has_been_called[0]

        SelectKeys.state_dict = SelectKeys_state_dict
        SelectKeys.load_state_dict = SelectKeys_load_state_dict


class TestLoadFromFile:
    def test_unified_load_options_strictness_and_save_format(
        self, tmp_path, monkeypatch
    ):
        file = tmp_path / "unified"
        source = mocking_trainer(file=file, checkpoint=Checkpoint())
        source.collected_frames = 11
        source.save_trainer(force_save=True)

        captured = []
        true_load = torch.load

        def spy_load(*args, **kwargs):
            captured.append(kwargs.copy())
            return true_load(*args, **kwargs)

        monkeypatch.setattr(torch, "load", spy_load)
        restored_default = mocking_trainer()
        restored_default.load_from_file(file)
        assert restored_default.collected_frames == 11
        assert restored_default.checkpoint is None
        assert not captured

        captured.clear()
        restored = mocking_trainer(logger=MockingLogger())
        restored.load_from_file(
            file,
            strict="ignore",
            map_location="cpu",
            weights_only=True,
            mmap=False,
        )
        assert restored.collected_frames == 11
        assert restored.checkpoint is None
        assert not captured

    @pytest.mark.parametrize("format", ["directory", "archive"])
    def test_unified_hook_replay_buffer_roundtrip(self, tmp_path, format):
        file = tmp_path / "unified"
        source = mocking_trainer(file=file, checkpoint=Checkpoint(format=format))
        replay_buffer = TensorDictReplayBuffer(storage=LazyTensorStorage(10))
        ReplayBufferTrainer(replay_buffer=replay_buffer, batch_size=2).register(source)
        data = TensorDict({"obs": torch.randn(6, 4)}, [6])
        replay_buffer.extend(data)
        source.save_trainer(force_save=True)
        assert "replay_buffer" in Checkpoint.manifest(file)["components"]

        restored = mocking_trainer(checkpoint=Checkpoint())
        restored_replay_buffer = TensorDictReplayBuffer(storage=LazyTensorStorage(10))
        ReplayBufferTrainer(
            replay_buffer=restored_replay_buffer, batch_size=2
        ).register(restored)
        restored.load_from_file(file)
        torch.testing.assert_close(restored_replay_buffer[:]["obs"], data["obs"])

    def test_unified_hook_owned_replay_buffer_state(self, tmp_path):
        file = tmp_path / "unified"
        source = mocking_trainer(file=file, checkpoint=Checkpoint())
        source_hook = MockingReplayBufferHook(0.75)
        source.register_module("replay_buffer", source_hook)
        assert source.checkpoint.components["replay_buffer"] is source_hook
        source.save_trainer(force_save=True)

        restored = mocking_trainer(checkpoint=Checkpoint())
        restored_hook = MockingReplayBufferHook()
        restored.register_module("replay_buffer", restored_hook)
        restored.load_from_file(file)
        assert restored_hook.fraction == 0.75

    def test_legacy_save_warning_categories(self, tmp_path, monkeypatch):
        monkeypatch.setenv("CKPT_BACKEND", "torch")
        trainer = mocking_trainer(file=tmp_path / "legacy.pt")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            trainer.save_trainer(force_save=True)
        assert any(
            item.category is FutureWarning and "v0.16" in str(item.message)
            for item in caught
        )
        assert any(
            item.category is DeprecationWarning and "v0.16" in str(item.message)
            for item in caught
        )

    def test_torch_backend_mmap_default(self, monkeypatch):
        monkeypatch.setenv("CKPT_BACKEND", "torch")
        captured = {}
        true_load = torch.load

        def spy_load(*args, **kwargs):
            captured.update(kwargs)
            return true_load(*args, **kwargs)

        monkeypatch.setattr(torch, "load", spy_load)
        with tempfile.TemporaryDirectory() as tmpdirname:
            file = path.join(tmpdirname, "file.pt")
            trainer = mocking_trainer(file=file)
            trainer.save_trainer(force_save=True)

            trainer2 = mocking_trainer()
            trainer2.load_from_file(file)
            # mmap defaults to False on Windows (a mapped checkpoint locks the
            # file) and weights_only to False on torch < 2.4 (its weights-only
            # unpickler rejects torch.device).
            defaults = _torch_load_defaults()
            assert captured["mmap"] is defaults["mmap"]
            assert captured["weights_only"] is defaults["weights_only"]

            captured.clear()
            trainer2.load_from_file(file, mmap=False)
            assert captured["mmap"] is False

    def test_resume_and_resave_replay_buffer(self, monkeypatch):
        # Resuming with mmap=True leaves the replay buffer storage backed by
        # the checkpoint file; re-saving to the same path must not corrupt it.
        monkeypatch.setenv("CKPT_BACKEND", "torch")

        def make_trainer(file=None):
            trainer = mocking_trainer(file=file)
            replay_buffer = TensorDictReplayBuffer(storage=LazyTensorStorage(10))
            ReplayBufferTrainer(replay_buffer=replay_buffer, batch_size=2).register(
                trainer
            )
            return trainer, replay_buffer

        with tempfile.TemporaryDirectory() as tmpdirname:
            file = path.join(tmpdirname, "file.pt")
            data = TensorDict({"obs": torch.randn(10, 4)}, [10])

            trainer, replay_buffer = make_trainer(file=file)
            replay_buffer.extend(data)
            trainer.save_trainer(force_save=True)

            trainer2, replay_buffer2 = make_trainer(file=file)
            trainer2.load_from_file(file)
            trainer2.save_trainer(force_save=True)

            trainer3, replay_buffer3 = make_trainer()
            trainer3.load_from_file(file)
            torch.testing.assert_close(replay_buffer3[:]["obs"], data["obs"])

    def test_torch_backend_save_is_atomic(self, monkeypatch):
        monkeypatch.setenv("CKPT_BACKEND", "torch")
        true_save = torch.save

        def failing_save(*args, **kwargs):
            true_save(*args, **kwargs)
            raise RuntimeError("interrupted save")

        with tempfile.TemporaryDirectory() as tmpdirname:
            file = path.join(tmpdirname, "file.pt")
            trainer = mocking_trainer(file=file)
            trainer.save_trainer(force_save=True)
            reference = torch.load(file, weights_only=True, mmap=False)

            trainer.collected_frames = 42
            monkeypatch.setattr(torch, "save", failing_save)
            with pytest.raises(RuntimeError, match="interrupted save"):
                trainer.save_trainer(force_save=True)

            # the previous checkpoint is intact and no temp file is left over
            loaded = torch.load(file, weights_only=True, mmap=False)
            assert (
                loaded["state"]["collected_frames"]
                == reference["state"]["collected_frames"]
            )
            assert os.listdir(tmpdirname) == ["file.pt"]


@pytest.mark.parametrize("prioritized", [False, True])
class TestRB:
    def test_rb_trainer(self, prioritized):
        torch.manual_seed(0)
        trainer = mocking_trainer()
        S = 100
        storage = ListStorage(S)
        if prioritized:
            replay_buffer = TensorDictPrioritizedReplayBuffer(
                alpha=1.1, beta=0.9, storage=storage
            )
        else:
            replay_buffer = TensorDictReplayBuffer(storage=storage)

        N = 9
        rb_trainer = ReplayBufferTrainer(replay_buffer=replay_buffer, batch_size=N)

        rb_trainer.register(trainer)

        key1 = "first key"
        key2 = "second key"
        batch = 101
        td = TensorDict(
            {
                key1: torch.randn(batch, 3),
                key2: torch.randn(batch, 3),
            },
            [batch],
        )
        td_out = trainer._process_batch_hook(td)
        # The ReplayBufferTrainer.extend method calls .cpu() which creates a new TensorDict
        # so we can't expect the same object identity, but the content should be the same
        assert td_out.shape == td.shape
        assert td_out.device == torch.device("cpu")
        assert td.device is None or td.device == torch.device("cpu")

        td_out = trainer._process_optim_batch_hook(td)
        assert td_out is not td
        assert td_out.shape[0] == N

        if prioritized:
            td_out.set(replay_buffer.priority_key, torch.rand(N))

        td_out = trainer._post_loss_hook(td_out)
        if prioritized:
            for idx in range(min(S, batch)):
                if idx in td_out.get("index"):
                    assert replay_buffer._sampler._sum_tree[idx] != 1.0
                else:
                    assert replay_buffer._sampler._sum_tree[idx] == 1.0

    @pytest.mark.parametrize(
        "storage_type",
        [
            "memmap",
            "list",
        ],
    )
    def test_rb_trainer_state_dict(self, prioritized, storage_type):
        torch.manual_seed(0)
        trainer = mocking_trainer()
        S = 100
        if storage_type == "list":
            storage = ListStorage(S)
        elif storage_type == "memmap":
            storage = LazyMemmapStorage(S)
        else:
            raise NotImplementedError

        if prioritized:
            replay_buffer = TensorDictPrioritizedReplayBuffer(
                alpha=1.1,
                beta=0.9,
                storage=storage,
            )
        else:
            replay_buffer = TensorDictReplayBuffer(
                storage=storage,
            )

        N = 9
        rb_trainer = ReplayBufferTrainer(replay_buffer=replay_buffer, batch_size=N)

        rb_trainer.register(trainer)

        key1 = "first key"
        key2 = "second key"
        batch = 101
        td = TensorDict(
            {
                key1: torch.randn(batch, 3),
                key2: torch.randn(batch, 3),
            },
            [batch],
        )
        trainer._process_batch_hook(td)
        td_out = trainer._process_optim_batch_hook(td)
        if prioritized:
            td_out.unlock_().set(replay_buffer.priority_key, torch.rand(N))
        trainer._post_loss_hook(td_out)

        trainer2 = mocking_trainer()
        if prioritized:
            replay_buffer2 = TensorDictPrioritizedReplayBuffer(
                alpha=1.1, beta=0.9, storage=storage
            )
        else:
            replay_buffer2 = TensorDictReplayBuffer(storage=storage)
        N = 9
        rb_trainer2 = ReplayBufferTrainer(replay_buffer=replay_buffer2, batch_size=N)
        rb_trainer2.register(trainer2)
        sd = trainer.state_dict()
        trainer2.load_state_dict(sd)

        assert rb_trainer2.replay_buffer._writer._cursor > 0
        assert (
            rb_trainer2.replay_buffer._writer._cursor
            == rb_trainer.replay_buffer._writer._cursor
        )

        if storage_type == "list":
            assert len(rb_trainer2.replay_buffer._storage._storage) > 0
            assert len(rb_trainer2.replay_buffer._storage._storage) == len(
                rb_trainer.replay_buffer._storage._storage
            )
            for i, s in enumerate(rb_trainer2.replay_buffer._storage._storage):
                assert (s == rb_trainer.replay_buffer._storage._storage[i]).all()
        elif storage_type == "memmap":
            assert rb_trainer2.replay_buffer._storage._len > 0
            assert (
                rb_trainer2.replay_buffer._storage._storage
                == rb_trainer.replay_buffer._storage._storage
            ).all()

    @pytest.mark.parametrize(
        "storage_type",
        [
            "memmap",
            "list",
            "tensor",
        ],
    )
    @pytest.mark.parametrize(
        "backend",
        [
            "torchsnapshot",
            "torch",
        ],
    )
    @pytest.mark.parametrize(
        "re_init",
        [
            False,
            True,
        ],
    )
    def test_rb_trainer_save(
        self, prioritized, storage_type, backend, re_init, S=10, batch=11, N=3
    ):
        if not _has_ts and backend == "torchsnapshot":
            pytest.skip("torchsnapshot not found")

        torch.manual_seed(0)
        # we overwrite the method to make sure that load_state_dict and state_dict are being called
        state_dict_has_been_called = [False]
        load_state_dict_has_been_called = [False]
        state_dict_has_been_called_td = [False]
        load_state_dict_has_been_called_td = [False]
        ReplayBufferTrainer.state_dict, ReplayBufferTrainer_state_dict = _fun_checker(
            ReplayBufferTrainer.state_dict, state_dict_has_been_called
        )
        (
            ReplayBufferTrainer.load_state_dict,
            ReplayBufferTrainer_load_state_dict,
        ) = _fun_checker(
            ReplayBufferTrainer.load_state_dict, load_state_dict_has_been_called
        )
        TensorDict.state_dict, TensorDict_state_dict = _fun_checker(
            TensorDict.state_dict, state_dict_has_been_called_td
        )
        TensorDict.load_state_dict, TensorDict_load_state_dict = _fun_checker(
            TensorDict.load_state_dict, load_state_dict_has_been_called_td
        )

        os.environ["CKPT_BACKEND"] = backend

        def make_storage():
            if storage_type == "list":
                storage = ListStorage(S)
            elif storage_type == "tensor":
                storage = LazyTensorStorage(S)
            elif storage_type == "memmap":
                storage = LazyMemmapStorage(S)
            else:
                raise NotImplementedError
            return storage

        with tempfile.TemporaryDirectory() as tmpdirname:
            if backend == "torch":
                file = path.join(tmpdirname, "file.pt")
            elif backend == "torchsnapshot":
                file = tmpdirname
            else:
                raise NotImplementedError
            trainer = mocking_trainer(file)

            storage = make_storage()
            if prioritized:
                replay_buffer = TensorDictPrioritizedReplayBuffer(
                    alpha=1.1,
                    beta=0.9,
                    storage=storage,
                )
            else:
                replay_buffer = TensorDictReplayBuffer(
                    storage=storage,
                )

            rb_trainer = ReplayBufferTrainer(replay_buffer=replay_buffer, batch_size=N)
            rb_trainer.register(trainer)
            key1 = "first key"
            key2 = "second key"
            td = TensorDict(
                {
                    key1: torch.randn(batch, 3),
                    key2: torch.randn(batch, 3),
                },
                [batch],
            )
            trainer._process_batch_hook(td)
            # sample from rb
            td_out = trainer._process_optim_batch_hook(td)
            if prioritized:
                td_out.unlock_().set(replay_buffer.priority_key, torch.rand(N))
            trainer._post_loss_hook(td_out)
            trainer.save_trainer(True)

            trainer2 = mocking_trainer()
            storage2 = make_storage()
            if prioritized:
                replay_buffer2 = TensorDictPrioritizedReplayBuffer(
                    alpha=1.1,
                    beta=0.9,
                    storage=storage2,
                )
            else:
                replay_buffer2 = TensorDictReplayBuffer(
                    storage=storage2,
                )
            N = 9
            rb_trainer2 = ReplayBufferTrainer(
                replay_buffer=replay_buffer2, batch_size=N
            )
            rb_trainer2.register(trainer2)
            if re_init:
                trainer2._process_batch_hook(td.to_tensordict().zero_())
            trainer2.load_from_file(file, weights_only=False)
            assert state_dict_has_been_called[0]
            assert load_state_dict_has_been_called[0]
            assert state_dict_has_been_called_td[0]
            if re_init:
                assert load_state_dict_has_been_called_td[0]
            if backend != "torch":
                td1 = (
                    storage._storage
                )  # trainer.app_state["state"]["replay_buffer.replay_buffer._storage._storage"]
                td2 = trainer2._modules["replay_buffer"].replay_buffer._storage._storage
                if storage_type == "list":
                    assert all((_td1 == _td2).all() for _td1, _td2 in zip(td1, td2))
                    assert all((_td1 is not _td2) for _td1, _td2 in zip(td1, td2))
                    assert storage2._storage is td2
                else:
                    assert (td1 == td2).all()
                    assert td1 is not td2
                    if storage_type == "memmap":
                        assert td2.is_memmap()
                    assert storage2._storage is td2

        ReplayBufferTrainer.state_dict = ReplayBufferTrainer_state_dict
        ReplayBufferTrainer.load_state_dict = ReplayBufferTrainer_load_state_dict
        TensorDict.state_dict = TensorDict_state_dict
        TensorDict.load_state_dict = TensorDict_load_state_dict


class TestOptimizer:
    @staticmethod
    def _setup():
        torch.manual_seed(0)
        x = torch.randn(5, 10)
        model1 = nn.Linear(10, 20)
        model2 = nn.Linear(10, 20)
        td = TensorDict(
            {
                "loss_1": model1(x).sum(),
                "loss_2": model2(x).sum(),
            },
            batch_size=[],
        )
        model1_params = list(model1.parameters())
        model2_params = list(model2.parameters())
        all_params = model1_params + model2_params
        return model1_params, model2_params, all_params, td

    def test_optimizer_set_as_argument(self):
        _, _, all_params, td = self._setup()

        optimizer = torch.optim.SGD(all_params, lr=1e-3)
        trainer = mocking_trainer(optimizer=optimizer)

        params_before = [torch.clone(p) for p in all_params]
        td_out = trainer._optimizer_hook(td)
        params_after = all_params

        assert "grad_norm_0" in td_out.keys()
        assert all(
            not torch.equal(p_before, p_after)
            for p_before, p_after in zip(params_before, params_after)
        )

    def test_optimizer_set_as_hook(self):
        _, _, all_params, td = self._setup()

        optimizer = torch.optim.SGD(all_params, lr=1e-3)
        trainer = mocking_trainer(optimizer=None)
        hook = OptimizerHook(optimizer)
        hook.register(trainer)

        params_before = [torch.clone(p) for p in all_params]
        td_out = trainer._optimizer_hook(td)
        params_after = all_params

        assert "grad_norm_0" in td_out.keys()
        assert all(
            not torch.equal(p_before, p_after)
            for p_before, p_after in zip(params_before, params_after)
        )

    def test_optimizer_no_optimizer(self):
        _, _, all_params, td = self._setup()

        trainer = mocking_trainer(optimizer=None)

        params_before = [torch.clone(p) for p in all_params]
        td_out = trainer._optimizer_hook(td)
        params_after = all_params

        assert not [key for key in td_out.keys() if key.startswith("grad_norm_")]
        assert all(
            torch.equal(p_before, p_after)
            for p_before, p_after in zip(params_before, params_after)
        )

    def test_optimizer_hook_loss_components_empty(self):
        model = nn.Linear(10, 20)
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
        with pytest.raises(ValueError, match="loss_components list cannot be empty"):
            OptimizerHook(optimizer, loss_components=[])

    def test_optimizer_hook_loss_components_partial(self):
        model1_params, model2_params, all_params, td = self._setup()

        optimizer = torch.optim.SGD(all_params, lr=1e-3)
        trainer = mocking_trainer(optimizer=None)
        hook = OptimizerHook(optimizer, loss_components=["loss_1"])
        hook.register(trainer)

        model1_params_before = [torch.clone(p) for p in model1_params]
        model2_params_before = [torch.clone(p) for p in model2_params]
        td_out = trainer._optimizer_hook(td)
        model1_params_after = model1_params
        model2_params_after = model2_params

        assert "grad_norm_0" in td_out.keys()
        assert all(
            not torch.equal(p_before, p_after)
            for p_before, p_after in zip(model1_params_before, model1_params_after)
        )
        assert all(
            torch.equal(p_before, p_after)
            for p_before, p_after in zip(model2_params_before, model2_params_after)
        )

    def test_optimizer_hook_loss_components_none(self):
        model1_params, model2_params, all_params, td = self._setup()

        optimizer = torch.optim.SGD(all_params, lr=1e-3)
        trainer = mocking_trainer(optimizer=None)
        hook = OptimizerHook(optimizer, loss_components=None)
        hook.register(trainer)

        model1_params_before = [torch.clone(p) for p in model1_params]
        model2_params_before = [torch.clone(p) for p in model2_params]
        td_out = trainer._optimizer_hook(td)
        model1_params_after = model1_params
        model2_params_after = model2_params

        assert "grad_norm_0" in td_out.keys()
        assert all(
            not torch.equal(p_before, p_after)
            for p_before, p_after in zip(model1_params_before, model1_params_after)
        )
        assert all(
            not torch.equal(p_before, p_after)
            for p_before, p_after in zip(model2_params_before, model2_params_after)
        )

    def test_optimizer_multiple_hooks(self):
        model1_params, model2_params, _, td = self._setup()

        trainer = mocking_trainer(optimizer=None)

        optimizer1 = torch.optim.SGD(model1_params, lr=1e-3)
        hook1 = OptimizerHook(optimizer1, loss_components=["loss_1"])
        hook1.register(trainer, name="optimizer1")

        optimizer2 = torch.optim.Adam(model2_params, lr=1e-4)
        hook2 = OptimizerHook(optimizer2, loss_components=["loss_2"])
        hook2.register(trainer, name="optimizer2")

        model1_params_before = [torch.clone(p) for p in model1_params]
        model2_params_before = [torch.clone(p) for p in model2_params]
        td_out = trainer._optimizer_hook(td)
        model1_params_after = model1_params
        model2_params_after = model2_params

        assert "grad_norm_0" in td_out.keys()
        assert "grad_norm_1" in td_out.keys()
        assert all(
            not torch.equal(p_before, p_after)
            for p_before, p_after in zip(model1_params_before, model1_params_after)
        )
        assert all(
            not torch.equal(p_before, p_after)
            for p_before, p_after in zip(model2_params_before, model2_params_after)
        )


class TestLogReward:
    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_log_reward_normalizes_hydra_nested_key(self):
        from omegaconf import ListConfig
        from torchrl.trainers.algorithms.configs.hooks import _make_log_scalar

        log_reward = _make_log_scalar(ListConfig(["next", "reward"]), "reward")
        assert log_reward.key == ("next", "reward")
        td = TensorDict({("next", "reward"): torch.ones(3)}, [3])
        assert log_reward(td)["reward"] == 1.0

    @pytest.mark.parametrize("logname", ["a", "b"])
    @pytest.mark.parametrize("pbar", [True, False])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
    def test_log_reward(self, logname, pbar, dtype):
        trainer = mocking_trainer()
        trainer.collected_frames = 0

        log_reward = LogScalar(REWARD_KEY, logname, log_pbar=pbar)
        trainer.register_op("pre_steps_log", log_reward)
        td = TensorDict({REWARD_KEY: torch.arange(3, dtype=dtype)}, [3])
        trainer._pre_steps_log_hook(td)
        if _has_tqdm and pbar:
            assert trainer._pbar_str[logname] == 1
        else:
            assert logname not in trainer._pbar_str
        assert trainer._log_dict[logname][-1] == 1
        assert trainer._log_dict[f"{logname}_std"][-1] == 1

    @pytest.mark.parametrize("logname", ["a", "b"])
    @pytest.mark.parametrize("pbar", [True, False])
    def test_log_reward_register(self, logname, pbar):
        trainer = mocking_trainer()
        trainer.collected_frames = 0

        log_reward = LogScalar(REWARD_KEY, logname, log_pbar=pbar)
        log_reward.register(trainer)
        td = TensorDict({REWARD_KEY: torch.ones(3)}, [3])
        trainer._pre_steps_log_hook(td)
        if _has_tqdm and pbar:
            assert trainer._pbar_str[logname] == 1
        else:
            assert logname not in trainer._pbar_str
        assert trainer._log_dict[logname][-1] == 1


class TestRewardNorm:
    def test_reward_norm(self):
        torch.manual_seed(0)
        trainer = mocking_trainer()

        reward_normalizer = RewardNormalizer()
        reward_normalizer.register(trainer)

        batch = 10
        reward = torch.randn(batch, 1)
        td = TensorDict({REWARD_KEY: reward.clone()}, [batch])
        td_out = trainer._process_batch_hook(td)
        assert (td_out.get(REWARD_KEY) == reward).all()
        assert not reward_normalizer._normalize_has_been_called

        td_norm = trainer._process_optim_batch_hook(td)
        assert reward_normalizer._normalize_has_been_called
        torch.testing.assert_close(td_norm.get(REWARD_KEY).mean(), torch.zeros([]))
        torch.testing.assert_close(td_norm.get(REWARD_KEY).std(), torch.ones([]))

    def test_reward_norm_state_dict(self):
        torch.manual_seed(0)
        trainer = mocking_trainer()

        reward_normalizer = RewardNormalizer()
        reward_normalizer.register(trainer)

        batch = 10
        reward = torch.randn(batch, 1)
        td = TensorDict({REWARD_KEY: reward.clone()}, [batch])
        trainer._process_batch_hook(td)
        trainer._process_optim_batch_hook(td)
        state_dict = trainer.state_dict()

        trainer2 = mocking_trainer()

        reward_normalizer2 = RewardNormalizer()
        reward_normalizer2.register(trainer2)
        trainer2.load_state_dict(state_dict)
        for key, item in reward_normalizer._reward_stats.items():
            assert item == reward_normalizer2._reward_stats[key]

    def test_reward_norm_load_state_dict_decouples_from_source(self):
        # loading a state dict must clone the incoming tensors so that
        # mutating the source afterwards does not corrupt the normalizer
        # stats (e.g. tensors mmap-backed by torch.load(mmap=True))
        torch.manual_seed(0)
        reward_normalizer = RewardNormalizer()
        batch = 10
        reward = torch.randn(batch, 1)
        td = TensorDict({REWARD_KEY: reward.clone()}, [batch])
        reward_normalizer.update_reward_stats(td)
        state_dict = reward_normalizer.state_dict()

        reward_normalizer2 = RewardNormalizer()
        reward_normalizer2.load_state_dict(state_dict)
        before = {
            key: item.clone() if isinstance(item, torch.Tensor) else item
            for key, item in reward_normalizer2._reward_stats.items()
        }
        for item in state_dict["_reward_stats"].values():
            if isinstance(item, torch.Tensor):
                item.fill_(1e9)
        for key, item in before.items():
            assert reward_normalizer2._reward_stats[key] == item

    @pytest.mark.parametrize(
        "backend",
        [
            "torchsnapshot",
            "torch",
            "memmap",
        ],
    )
    def test_reward_norm_save(self, backend):
        if not _has_ts and backend == "torchsnapshot":
            pytest.skip("torchsnapshot not found")

        os.environ["CKPT_BACKEND"] = backend

        state_dict_has_been_called = [False]
        load_state_dict_has_been_called = [False]
        RewardNormalizer.state_dict, RewardNormalizer_state_dict = _fun_checker(
            RewardNormalizer.state_dict, state_dict_has_been_called
        )
        (
            RewardNormalizer.load_state_dict,
            RewardNormalizer_load_state_dict,
        ) = _fun_checker(
            RewardNormalizer.load_state_dict, load_state_dict_has_been_called
        )

        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmpdirname:
            if backend == "torch":
                file = path.join(tmpdirname, "file.pt")
            elif backend == "torchsnapshot":
                file = tmpdirname
            elif backend == "memmap":
                file = path.join(tmpdirname, "ckpt")
            else:
                raise NotImplementedError
            trainer = mocking_trainer(file)
            reward_normalizer = RewardNormalizer()
            reward_normalizer.register(trainer)

            batch = 10
            reward = torch.randn(batch, 1)
            td = TensorDict({REWARD_KEY: reward.clone()}, [batch])
            trainer._process_batch_hook(td)
            trainer._process_optim_batch_hook(td)
            trainer.save_trainer(True)

            trainer2 = mocking_trainer()
            reward_normalizer2 = RewardNormalizer()
            reward_normalizer2.register(trainer2)
            trainer2.load_from_file(file)
            assert state_dict_has_been_called[0]
            assert load_state_dict_has_been_called[0]

        RewardNormalizer.state_dict = RewardNormalizer_state_dict
        RewardNormalizer.load_state_dict = RewardNormalizer_load_state_dict

    @pytest.mark.filterwarnings(
        "error:TensorDict.load_memmap is loading a pickled:FutureWarning"
    )
    def test_reward_norm_save_memmap_pickled_state(self, tmp_path, monkeypatch):
        # The reward stats are a dict of tensors and floats, which is not
        # JSON-serializable, so the memmap backend pickles them.
        monkeypatch.setenv("CKPT_BACKEND", "memmap")
        torch.manual_seed(0)
        file = tmp_path / "ckpt"
        trainer = mocking_trainer(str(file))
        reward_normalizer = RewardNormalizer()
        reward_normalizer.register(trainer)
        td = TensorDict({REWARD_KEY: torch.randn(10, 1)}, [10])
        trainer._process_batch_hook(td)
        trainer._process_optim_batch_hook(td)
        trainer.save_trainer(True)

        trainer2 = mocking_trainer()
        reward_normalizer2 = RewardNormalizer()
        reward_normalizer2.register(trainer2)
        trainer2.load_from_file(file)
        torch.testing.assert_close(
            reward_normalizer2.state_dict(), reward_normalizer.state_dict()
        )


def test_masking():
    torch.manual_seed(0)
    trainer = mocking_trainer()

    trainer.register_op("batch_process", mask_batch)
    batch = 10
    td = TensorDict(
        {
            ("collector", "mask"): torch.zeros(batch, dtype=torch.bool).bernoulli_(),
            "tensor": torch.randn(batch, 51),
        },
        [batch],
    )
    td_out = trainer._process_batch_hook(td)
    assert td_out.shape[0] == td.get(("collector", "mask")).sum()
    assert (td["tensor"][td[("collector", "mask")]] == td_out["tensor"]).all()


class TestSubSampler:
    @pytest.mark.parametrize("batch_shape", [(2,), (2, 1), (1, 2, 1)])
    def test_subsampler(self, batch_shape):
        torch.manual_seed(0)
        trainer = mocking_trainer()

        batch_size = 10
        sub_traj_len = 5

        key1 = "key1"
        key2 = "key2"

        subsampler = BatchSubSampler(batch_size=batch_size, sub_traj_len=sub_traj_len)
        subsampler.register(trainer)

        td = TensorDict(
            {
                key1: torch.stack([torch.arange(0, 10), torch.arange(10, 20)], 0),
                key2: torch.stack([torch.arange(0, 10), torch.arange(10, 20)], 0),
            },
            [2, 10],
        )

        td = td.reshape(*batch_shape, 10)
        td_out = trainer._process_optim_batch_hook(td)
        assert td_out.shape == torch.Size([batch_size // sub_traj_len, sub_traj_len])
        assert (td_out.get(key1) == td_out.get(key2)).all()
        # Every sampled window advances in time within a single trajectory.
        assert (td_out[key1].diff(dim=-1) == 1).all()
        assert (td_out[key1] // 10 == td_out[key1][..., :1] // 10).all()

    @pytest.mark.parametrize("use_mask", [False, True])
    def test_subsampler_samples_every_window(self, use_mask):
        td = TensorDict({"t": torch.arange(5).expand(8, 5)}, [8, 5])
        td["row"] = torch.arange(8)[:, None].expand(8, 5)
        # A lazy field must agree with the dense row and timestep selection.
        ids = TensorDict({"id": torch.arange(40).view(8, 5)}, [8, 5])
        td["next"] = LazyStackedTensorDict.lazy_stack(ids.unbind(0))
        if use_mask:
            mask = torch.tensor([True, True, True, True, False]).expand(8, 5)
            td.set(("collector", "mask"), mask)
        subsampler = BatchSubSampler(batch_size=1000, sub_traj_len=2)
        torch.manual_seed(0)
        td_out = subsampler(td)
        expected_starts = {0, 1, 2} if use_mask else {0, 1, 2, 3}
        assert set(td_out["t"][:, 0].tolist()) == expected_starts
        assert td_out["row"][:, 0].unique().numel() > 1
        torch.testing.assert_close(
            td_out["next", "id"], 5 * td_out["row"] + td_out["t"]
        )

    @pytest.mark.parametrize("nested", [False, True])
    def test_subsampler_lazy_eligible_trajectory(self, nested):
        # Only the second trajectory fits. Its fields and feature widths differ.
        data = LazyStackedTensorDict(
            TensorDict({"obs": torch.zeros(4, 3)}, [4]),
            TensorDict({"obs": torch.ones(4, 2), "extra": torch.arange(4)}, [4]),
            stack_dim=0,
        )
        batch = TensorDict({"next": data}, [2, 4]) if nested else data
        batch["step"] = torch.arange(8).view(2, 4)
        batch["scale"] = UnbatchedTensor(torch.ones(2))
        batch["collector", "mask"] = torch.arange(4) < torch.tensor([[1], [2]])
        sampler = BatchSubSampler(batch_size=4, sub_traj_len=2, min_sub_traj_len=2)
        sample = sampler(batch)
        torch.testing.assert_close(sample["step"], torch.tensor([[4, 5], [4, 5]]))
        result = sample["next"] if nested else sample
        torch.testing.assert_close(result["obs"], torch.ones(2, 2, 2))
        torch.testing.assert_close(result["extra"], torch.tensor([[0, 1], [0, 1]]))
        sample["scale"].zero_()
        torch.testing.assert_close(batch["scale"], torch.ones(2))

    @pytest.mark.parametrize("window", [2, 5])
    def test_subsampler_repeated_windows(self, window):
        obs = torch.arange(10.0).view(2, 5).T.unsqueeze(0).requires_grad_()
        td = TensorDict({("next", "obs"): obs}, [1, 5], names=["env", "time"])
        td["collector", "mask"] = torch.arange(5)[None] < window
        td.set_non_tensor("metadata", ["original"])

        # Both samples must come from the same window.
        sample = BatchSubSampler(batch_size=2 * window, sub_traj_len=window)(td)
        assert sample.names == [None, None]
        result = sample["next", "obs"]
        torch.testing.assert_close(result, obs[:, :window].expand(2, -1, -1))
        result.sum().backward()
        expected = torch.zeros_like(obs)
        expected[:, :window] = 2
        torch.testing.assert_close(obs.grad, expected)

        result[0].detach().zero_()
        torch.testing.assert_close(result[1], obs[0, :window])
        assert obs[0, 0, 1] == 5
        sample["metadata"].append("sample")
        assert td["metadata"] == ["original"]

    def test_subsampler_state_dict(self):
        trainer = mocking_trainer()

        batch_size = 10
        sub_traj_len = 5

        key1 = "key1"
        key2 = "key2"

        subsampler = BatchSubSampler(batch_size=batch_size, sub_traj_len=sub_traj_len)
        subsampler.register(trainer)

        td = TensorDict(
            {
                key1: torch.stack([torch.arange(0, 10), torch.arange(10, 20)], 0),
                key2: torch.stack([torch.arange(0, 10), torch.arange(10, 20)], 0),
            },
            [2, 10],
        )

        torch.manual_seed(0)
        td0 = trainer._process_optim_batch_hook(td)
        trainer2 = mocking_trainer()
        subsampler2 = BatchSubSampler(batch_size=batch_size, sub_traj_len=sub_traj_len)
        subsampler2.register(trainer2)
        trainer2.load_state_dict(trainer.state_dict())
        torch.manual_seed(0)
        td1 = trainer2._process_optim_batch_hook(td)
        assert (td0 == td1).all()


class TestTrainerCheckpointComponents:
    def test_torch_checkpoint_roundtrips_optimizer_state(self, tmp_path, monkeypatch):
        monkeypatch.setenv("CKPT_BACKEND", "torch")
        checkpoint = tmp_path / "trainer.pt"
        model = nn.Linear(2, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.25)
        trainer = mocking_trainer(
            file=checkpoint,
            optimizer=optimizer,
            optimization_stepper=DefaultOptimizationStepper(),
        )
        model.weight.grad = torch.ones_like(model.weight)
        model.bias.grad = torch.ones_like(model.bias)
        optimizer.step()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            trainer.save_trainer(force_save=True)

        model2 = nn.Linear(2, 1)
        optimizer2 = torch.optim.Adam(model2.parameters(), lr=0.01)
        trainer2 = mocking_trainer(
            optimizer=optimizer2,
            optimization_stepper=DefaultOptimizationStepper(),
        )
        trainer2.load_from_file(checkpoint)
        torch.testing.assert_close(optimizer2.state_dict(), optimizer.state_dict())

    def test_load_state_dict_accepts_checkpoint_without_optimizer(self):
        trainer = mocking_trainer(
            optimizer=torch.optim.Adam(nn.Linear(2, 1).parameters()),
            optimization_stepper=DefaultOptimizationStepper(),
        )
        state = trainer.state_dict()
        del state["optimizer"]

        optimizer = torch.optim.Adam(nn.Linear(2, 1).parameters(), lr=0.01)
        expected_state = deepcopy(optimizer.state_dict())
        trainer2 = mocking_trainer(
            optimizer=optimizer,
            optimization_stepper=DefaultOptimizationStepper(),
        )
        trainer2.load_state_dict(state)

        torch.testing.assert_close(optimizer.state_dict(), expected_state)

    @pytest.mark.parametrize("empty", [False, True])
    def test_resume_warns_when_reusing_optimizer_state(self, empty):
        model = nn.Linear(2, 1)
        optimizer = torch.optim.Adam(model.parameters())
        trainer = mocking_trainer(
            optimizer=optimizer, optimization_stepper=DefaultOptimizationStepper()
        )
        state = mocking_trainer(optimizer=None).state_dict()
        if empty:
            state["optimizer"] = {}

        model(torch.ones(2)).sum().backward()
        optimizer.step()
        expected = deepcopy(optimizer.state_dict())
        with pytest.warns(UserWarning, match="keep the existing optimizer state"):
            trainer.load_state_dict(state)
        torch.testing.assert_close(optimizer.state_dict(), expected)

    def test_optimizer_hook_roundtrips_optimizer_state(self):
        model = nn.Linear(2, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.25)
        trainer = mocking_trainer(optimizer=None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            hook = OptimizerHook(optimizer)
        hook.register(trainer)
        model.weight.grad = torch.ones_like(model.weight)
        model.bias.grad = torch.ones_like(model.bias)
        optimizer.step()
        state = trainer.state_dict()

        model2 = nn.Linear(2, 1)
        optimizer2 = torch.optim.Adam(model2.parameters(), lr=0.01)
        trainer2 = mocking_trainer(optimizer=None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            hook2 = OptimizerHook(optimizer2)
        hook2.register(trainer2)
        trainer2.load_state_dict(state)
        torch.testing.assert_close(optimizer2.state_dict(), optimizer.state_dict())

    def test_checkpoint_registers_optimizer(self):
        model = nn.Linear(2, 1)
        trainer = mocking_trainer(
            optimizer=torch.optim.Adam(model.parameters()),
            checkpoint=Checkpoint(),
        )
        assert "optimizer" in trainer.checkpoint.components


@pytest.mark.parametrize("record_frames", [None, 3, 6])
@pytest.mark.parametrize("record_episodes", [1, 3])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("truncated", [False, True])
def test_recorder_episodes(record_frames, record_episodes, batched, truncated):
    def make_env(length):
        env = TransformedEnv(
            CountingEnv(max_steps=100 if truncated else length - 1),
            RewardScaling(loc=1.0, scale=1.0),
        )
        if truncated:
            env.append_transform(StepCounter(max_steps=length))
        return env

    if batched:
        environment = TransformedEnv(
            SerialEnv(2, [lambda: make_env(2), lambda: make_env(4)])
        )
    else:
        environment = make_env(2)
    policy = TensorDictModule(torch.ones_like, ["observation"], ["action"])
    recorder = LogValidationReward(
        record_interval=2,
        record_episodes=record_episodes,
        record_frames=record_frames,
        frame_skip=2,
        policy_exploration=policy,
        environment=environment,
        log_keys=[("next", "reward"), ("next", "done")],
    )
    result = recorder(None)
    finished = 2 if batched and record_frames != 3 else 1
    assert result[("next", "done")].sum() == record_episodes * finished
    assert result["r_evaluation"] == 0.5
    expected_total = (2.5 if record_frames == 3 else 3.0) if batched else 2.0
    assert result["total_r_evaluation"] == expected_total


@pytest.mark.parametrize("batched", [False, True])
def test_recorder_episodes_nonterminating(batched):
    def make_env(max_steps):
        return TransformedEnv(
            CountingEnv(max_steps=max_steps), RewardScaling(loc=1.0, scale=1.0)
        )

    environment = (
        TransformedEnv(
            SerialEnv(2, [lambda: make_env(1), lambda: make_env(float("inf"))])
        )
        if batched
        else make_env(float("inf"))
    )
    calls = 0

    def policy(td):
        nonlocal calls
        calls += 1
        assert calls <= 6, "Evaluation exceeded the per-episode step cap"
        return td.set("action", torch.ones_like(td["observation"]))

    recorder = LogValidationReward(
        record_interval=1,
        record_episodes=2,
        record_frames=3,
        policy_exploration=policy,
        environment=environment,
        log_keys=[("next", "reward"), ("next", "done")],
    )
    result = recorder(None)
    assert calls == 6
    assert result[("next", "done")].sum() == (2 if batched else 0)
    assert result["r_evaluation"] == 1.0
    assert result["total_r_evaluation"] == (2.5 if batched else 3.0)


def _make_validation_recorder(env, *, record_interval=1):
    return LogValidationReward(
        record_interval=record_interval,
        record_frames=3,
        policy_exploration=CountingEnvCountPolicy(env.action_spec),
        environment=env,
        suffix="validation",
    )


def test_recorder_direct_transform(tmp_path):
    class RecordingEnv(CountingEnv):
        def _step(self, td):
            data = super()._step(td)
            data["pixels"] = data["observation"].expand(3, 8, 8)
            self.transform(data)
            return data.exclude("pixels")

    env = RecordingEnv()
    env.transform = VideoRecorder(
        CSVLogger("eval", log_dir=str(tmp_path)), tag="custom", skip=1, make_grid=False
    )
    recorder = _make_validation_recorder(env)
    recorder(None)
    video = tmp_path / "eval" / "videos" / "custom_validation_0.pt"
    frames = torch.load(video, weights_only=True)
    assert frames[0, :, 0, 0, 0].tolist() == [1, 2, 3]


@pytest.mark.parametrize(
    "make_env",
    [
        CountingEnv,
        pytest.param(partial(SerialEnv, 2, CountingEnv), id="serial"),
        pytest.param(partial(ParallelEnv, 2, CountingEnv), id="parallel"),
    ],
)
def test_recorder_env_without_transforms(make_env):
    recorder = _make_validation_recorder(make_env(), record_interval=2)
    result = recorder(None)
    assert result["r_evaluation"] == 0
    assert result["total_r_evaluation"] == 0
    assert recorder(None) is None  # Skipping must not close the environment twice.
    assert recorder(None) == result


@pytest.mark.parametrize(
    "env_cls",
    [
        SerialEnv,
        ParallelEnv,
        pytest.param(partial(ParallelEnv, use_buffers=False), id="parallel-direct"),
    ],
)
def test_recorder_worker_videos(env_cls, tmp_path):
    def make_env(tag):
        logger = CSVLogger("eval", log_dir=str(tmp_path))
        video = VideoRecorder(logger, tag=tag, skip=1, make_grid=False)
        return TransformedEnv(CountingEnv(), Compose(AddPixelsTransform(), video))

    tags = ("a", "b")
    env = env_cls(len(tags), [partial(make_env, tag) for tag in tags])
    recorder = _make_validation_recorder(env)
    recorder(None)
    for tag in tags:
        video = tmp_path / "eval" / "videos" / f"{tag}_validation_0.pt"
        frames = torch.load(video, weights_only=True)
        # One reset frame and three steps per worker.
        torch.testing.assert_close(
            frames, torch.zeros(1, 4, 3, 8, 8, dtype=torch.uint8)
        )


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"record_frames": 0, "record_episodes": 1}, {"record_episodes": 0}],
)
def test_recorder_recording_mode(kwargs):
    with pytest.raises(ValueError, match="record_frames|record_episodes"):
        LogValidationReward(record_interval=1, policy_exploration=None, **kwargs)


@pytest.mark.skipif(not _has_gym, reason="No gym library")
@pytest.mark.skipif(not _has_tb, reason="No tensorboard library")
@pytest.mark.skipif(
    not _has_ale,
    reason="ALE not available (missing ale_py); skipping Atari gym tests.",
)
class TestRecorder:
    def _get_args(self):
        args = Namespace()
        args.env_name = PONG_VERSIONED()
        args.env_task = ""
        args.grayscale = True
        args.env_library = "gym"
        args.frame_skip = 1
        args.center_crop = []
        args.from_pixels = True
        args.vecnorm = False
        args.norm_rewards = False
        args.reward_scaling = 1.0
        args.reward_loc = 0.0
        args.noops = 0
        args.record_frames = 24 // args.frame_skip
        args.record_interval = 2
        args.catframes = 4
        args.image_size = 84
        args.collector_device = ["cpu"]
        args.categorical_action_encoding = False
        return args

    def test_recorder(self, N=8):
        from tensorboard.backend.event_processing import event_accumulator
        from torchrl.record.loggers.tensorboard import TensorboardLogger

        args = self._get_args()
        with tempfile.TemporaryDirectory() as folder:
            logger = TensorboardLogger(exp_name=folder)

            environment = transformed_env_constructor(
                args,
                video_tag="tmp",
                norm_obs_only=True,
                stats={"loc": 0, "scale": 1},
                logger=logger,
            )()

            recorder = LogValidationReward(
                record_frames=args.record_frames,
                frame_skip=args.frame_skip,
                policy_exploration=None,
                environment=environment,
                record_interval=args.record_interval,
            )
            trainer = mocking_trainer()
            recorder.register(trainer)

            for _ in range(N):
                recorder(None)

            for _, _, filenames in walk(folder):
                filename = filenames[0]
                break

            for _ in range(3):
                ea = event_accumulator.EventAccumulator(
                    path.join(folder, filename),
                    size_guidance={
                        event_accumulator.IMAGES: 0,
                    },
                )
                ea.Reload()
                img = ea.Images(f"tmp_{PONG_VERSIONED()}_video")
                try:
                    assert len(img) == N // args.record_interval
                    break
                except AssertionError:
                    sleep(0.1)

    @pytest.mark.parametrize(
        "backend",
        [
            "torchsnapshot",
            "torch",
            "memmap",
        ],
    )
    def test_recorder_load(self, backend, N=8):
        from torchrl.record.loggers.tensorboard import TensorboardLogger

        if not _has_ts and backend == "torchsnapshot":
            pytest.skip("torchsnapshot not found")

        os.environ["CKPT_BACKEND"] = backend
        state_dict_has_been_called = [False]
        load_state_dict_has_been_called = [False]
        LogValidationReward.state_dict, Recorder_state_dict = _fun_checker(
            LogValidationReward.state_dict, state_dict_has_been_called
        )
        (LogValidationReward.load_state_dict, Recorder_load_state_dict,) = _fun_checker(
            LogValidationReward.load_state_dict, load_state_dict_has_been_called
        )

        args = self._get_args()

        def _make_recorder_and_trainer(tmpdirname):
            logger = TensorboardLogger(exp_name=f"{tmpdirname}/tb")
            if backend == "torch":
                file = path.join(tmpdirname, "file.pt")
            elif backend == "torchsnapshot":
                file = tmpdirname
            elif backend == "memmap":
                file = path.join(tmpdirname, "ckpt")
            else:
                raise NotImplementedError
            trainer = mocking_trainer(file)

            environment = transformed_env_constructor(
                args,
                video_tag="tmp",
                norm_obs_only=True,
                stats={"loc": 0, "scale": 1},
                logger=logger,
            )()
            environment.rollout(2)

            recorder = LogValidationReward(
                record_frames=args.record_frames,
                frame_skip=args.frame_skip,
                policy_exploration=None,
                environment=environment,
                record_interval=args.record_interval,
            )
            recorder.register(trainer)
            return trainer, recorder, file

        with tempfile.TemporaryDirectory() as tmpdirname:
            trainer, recorder, file = _make_recorder_and_trainer(tmpdirname)
            for _ in range(N):
                recorder(None)
            trainer.save_trainer(True)
            with tempfile.TemporaryDirectory() as tmpdirname2:
                trainer2, recorder2, _ = _make_recorder_and_trainer(tmpdirname2)
                trainer2.load_from_file(file)
            assert recorder2._count == 8
            assert state_dict_has_been_called[0]
            assert load_state_dict_has_been_called[0]
        LogValidationReward.state_dict = Recorder_state_dict
        LogValidationReward.load_state_dict = Recorder_load_state_dict


def test_updateweights():
    torch.manual_seed(0)
    trainer = mocking_trainer()

    T = 5
    update_weights = UpdateWeights(trainer.collector, T)
    update_weights.register(trainer)
    for t in range(T):
        trainer._post_steps_hook()
        assert trainer.collector.called_update_policy_weights_ is (t == T - 1)
    assert trainer.collector.called_update_policy_weights_


@pytest.mark.parametrize("format", ["directory", "archive"])
def test_updateweights_checkpoint_counter(tmp_path, format):
    checkpoint_path = tmp_path / "trainer-checkpoint"
    trainer = mocking_trainer(
        file=checkpoint_path, checkpoint=Checkpoint(format=format)
    )
    update_weights = UpdateWeights(trainer.collector, 5)
    update_weights.register(trainer)
    for _ in range(3):
        trainer._post_steps_hook()
    trainer.save_trainer(force_save=True)

    restored = mocking_trainer(checkpoint=Checkpoint())
    restored_update_weights = UpdateWeights(restored.collector, 5)
    restored_update_weights.register(restored)
    restored.load_from_file(checkpoint_path)

    assert restored_update_weights.counter == 3
    restored._post_steps_hook()
    assert not restored.collector.called_update_policy_weights_
    restored._post_steps_hook()
    assert restored.collector.called_update_policy_weights_


@pytest.mark.parametrize("unified", [True, False])
def test_dqn_trainer_resume_epsilon(tmp_path, monkeypatch, unified):
    monkeypatch.setenv("CKPT_BACKEND", "torch")
    path = tmp_path / "trainer-checkpoint"

    def make_trainer(total_frames):
        env = DiscreteActionVecMockEnv()
        actor = QValueActor(
            nn.Linear(7, 7), in_keys=["observation"], spec=env.action_spec
        )
        greedy = EGreedyModule(
            env.action_spec, eps_init=1.0, eps_end=0.1, annealing_num_steps=1000
        )
        loss = DQNLoss(actor, action_space=env.action_spec, delay_value=True)
        return DQNTrainer(
            collector=Collector(
                env,
                TensorDictSequential(actor, greedy),
                frames_per_batch=50,
                total_frames=total_frames,
            ),
            total_frames=total_frames,
            frame_skip=1,
            optim_steps_per_batch=1,
            loss_module=loss,
            optimizer=torch.optim.Adam(loss.parameters()),
            replay_buffer=TensorDictReplayBuffer(
                storage=LazyTensorStorage(400), batch_size=8
            ),
            target_net_updater=SoftUpdate(loss, tau=0.01),
            greedy_module=greedy,
            checkpoint=Checkpoint() if unified else None,
            save_trainer_file=path,
            progress_bar=False,
            enable_logging=False,
        )

    make_trainer(200).train()
    resumed = make_trainer(400)
    resumed.load_from_file(path)
    resumed.train()
    assert resumed.collected_frames == 400
    # 400 of the 1000 annealing steps, as in a run that was never interrupted
    assert resumed.greedy_module.eps.item() == pytest.approx(1 - 0.9 * 0.4, abs=1e-4)


class TestCountFrames:
    def test_countframes(self):
        torch.manual_seed(0)
        trainer = mocking_trainer()

        frame_skip = 3
        batch = 10
        count_frames = CountFramesLog(frame_skip=frame_skip)
        count_frames.register(trainer)
        td = TensorDict(
            {("collector", "mask"): torch.zeros(batch, dtype=torch.bool).bernoulli_()},
            [batch],
        )
        trainer._pre_steps_log_hook(td)
        assert (
            count_frames.frame_count == td.get(("collector", "mask")).sum() * frame_skip
        )

    @pytest.mark.parametrize(
        "backend",
        [
            "torchsnapshot",
            "torch",
            "memmap",
        ],
    )
    def test_countframes_load(self, backend):
        if not _has_ts and backend == "torchsnapshot":
            pytest.skip("torchsnapshot not found")

        os.environ["CKPT_BACKEND"] = backend
        state_dict_has_been_called = [False]
        load_state_dict_has_been_called = [False]
        CountFramesLog.state_dict, CountFramesLog_state_dict = _fun_checker(
            CountFramesLog.state_dict, state_dict_has_been_called
        )
        (
            CountFramesLog.load_state_dict,
            CountFramesLog_load_state_dict,
        ) = _fun_checker(
            CountFramesLog.load_state_dict, load_state_dict_has_been_called
        )

        def _make_countframe_and_trainer(tmpdirname):
            if backend == "torch":
                file = path.join(tmpdirname, "file.pt")
            elif backend == "torchsnapshot":
                file = tmpdirname
            elif backend == "memmap":
                file = path.join(tmpdirname, "ckpt")
            else:
                raise NotImplementedError
            trainer = mocking_trainer(file)
            count_frames = CountFramesLog(frame_skip=frame_skip)
            count_frames.register(trainer)
            return trainer, count_frames, file

        torch.manual_seed(0)

        frame_skip = 3
        batch = 10
        with (
            tempfile.TemporaryDirectory() as tmpdirname,
            tempfile.TemporaryDirectory() as tmpdirname2,
        ):
            trainer, count_frames, file = _make_countframe_and_trainer(tmpdirname)
            td = TensorDict(
                {
                    ("collector", "mask"): torch.zeros(
                        batch, dtype=torch.bool
                    ).bernoulli_()
                },
                [batch],
            )
            trainer._pre_steps_log_hook(td)
            trainer.save_trainer(True)
            trainer2, count_frames2, _ = _make_countframe_and_trainer(tmpdirname2)
            trainer2.load_from_file(file)
            assert (
                count_frames2.frame_count
                == td.get(("collector", "mask")).sum() * frame_skip
            )
            assert state_dict_has_been_called[0]
            assert load_state_dict_has_been_called[0]
        CountFramesLog.state_dict = CountFramesLog_state_dict
        CountFramesLog.load_state_dict = CountFramesLog_load_state_dict


class _CountingLossModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.forward_calls = 0

    def forward(self, td: TensorDict):
        self.forward_calls += 1
        return TensorDict({"loss": torch.zeros(())}, [])


class _CountingStepper(OptimizationStepper):
    def __init__(self):
        self.calls = 0

    def step(self, trainer: Trainer, sub_batch: TensorDict) -> TensorDict:
        self.calls += 1
        return TensorDict({"loss": torch.zeros(())}, [])

    def state_dict(self):
        return {"calls": self.calls}

    def load_state_dict(self, state_dict):
        self.calls = state_dict["calls"]


class _IncreasingLossStepper(_CountingStepper):
    """Returns 1.0, 2.0, 3.0, ... as the loss of successive steps."""

    def step(self, trainer: Trainer, sub_batch: TensorDict) -> TensorDict:
        self.calls += 1
        return TensorDict({"loss": torch.tensor(float(self.calls))}, [])


class TestOptimizationStepper:
    def _make_trainer(self, loss_module, optimization_stepper=None, optimizer=None):
        trainer = Trainer(
            collector=MockingCollector(),
            total_frames=None,
            frame_skip=None,
            optim_steps_per_batch=1,
            loss_module=loss_module,
            optimizer=optimizer,
            optimization_stepper=optimization_stepper,
        )
        trainer._pbar_str = OrderedDict()
        return trainer

    def test_custom_stepper_used(self):
        loss_module = _CountingLossModule()
        stepper = _CountingStepper()
        trainer = self._make_trainer(
            loss_module=loss_module,
            optimization_stepper=stepper,
        )
        td = TensorDict({"x": torch.randn(3)}, [])
        trainer.optim_steps(td)
        assert stepper.calls == 1
        assert loss_module.forward_calls == 0

    def test_per_call_optimization_overrides_do_not_change_configuration(self):
        stepper = _CountingStepper()
        trainer = self._make_trainer(
            loss_module=_CountingLossModule(),
            optimization_stepper=stepper,
        )
        trainer.num_epochs = 2
        td = TensorDict({"x": torch.randn(3)}, [])

        trainer.optim_steps(td, optim_steps_per_batch=3, num_epochs=1)

        assert stepper.calls == 3
        assert trainer.optim_steps_per_batch == 1
        assert trainer.num_epochs == 2

    @pytest.mark.parametrize("unified", [False, True])
    def test_resume_without_stepper_state(self, tmp_path, monkeypatch, unified):
        monkeypatch.setenv("CKPT_BACKEND", "torch")
        path = tmp_path / "trainer"

        def make_trainer(stepper):
            loss = TensorDictModule(nn.Linear(2, 1), ["x"], ["loss"], inplace=False)
            return Trainer(
                collector=MockingCollector(),
                total_frames=10,
                frame_skip=1,
                optim_steps_per_batch=1,
                loss_module=loss,
                optimizer=torch.optim.Adam(loss.parameters()),
                optimization_stepper=stepper,
                checkpoint=Checkpoint() if unified else None,
                save_trainer_file=path,
            )

        source = make_trainer(None)
        source.collected_frames = 5
        source.optim_steps(TensorDict({"x": torch.tensor([1.0, 0.0])}, []))
        source.save_trainer(force_save=True)

        resumed = make_trainer(DefaultOptimizationStepper(compile={"backend": "eager"}))
        resumed.load_from_file(path)
        assert resumed.collected_frames == source.collected_frames
        batch = TensorDict({"x": torch.tensor([0.0, 1.0])}, [])
        source.optim_steps(batch)
        resumed.optim_steps(batch)
        torch.testing.assert_close(
            resumed.loss_module.state_dict(), source.loss_module.state_dict()
        )
        torch.testing.assert_close(
            resumed.optimizer.state_dict(), source.optimizer.state_dict()
        )

        with pytest.raises(
            CheckpointError if unified else KeyError, match="optimization_stepper"
        ):
            make_trainer(_CountingStepper()).load_from_file(path)

    def test_stepper_checkpoint_roundtrip(self, tmp_path):
        """Stepper state survives save/load via Trainer checkpointing."""
        os.environ["CKPT_BACKEND"] = "torch"

        loss_module = _CountingLossModule()
        stepper = _CountingStepper()
        trainer1 = self._make_trainer(
            loss_module=loss_module,
            optimization_stepper=stepper,
            optimizer=None,
        )
        stepper.calls = 5

        file = str(tmp_path / "trainer.pt")
        trainer1.save_trainer_file = file
        trainer1.save_trainer(force_save=True)

        stepper2 = _CountingStepper()
        trainer2 = self._make_trainer(
            loss_module=_CountingLossModule(),
            optimization_stepper=stepper2,
            optimizer=None,
        )
        trainer2.load_from_file(file)

        assert stepper2.calls == 5
        sd = torch.load(file)
        assert "optimization_stepper" in sd

    @pytest.mark.parametrize("updates_replay_priority", [False, True])
    def test_stepper_updates_replay_priority(self, updates_replay_priority):
        """post_loss ops (e.g. priority updates) run after a stepper's step,
        unless the stepper updates the replay priorities itself."""

        class TDErrorStepper(_CountingStepper):
            def step(self, trainer: Trainer, sub_batch: TensorDict) -> TensorDict:
                self.index = sub_batch.get("index").clone()
                sub_batch.set("td_error", torch.full(sub_batch.shape, 2.0))
                return super().step(trainer, sub_batch)

        stepper = TDErrorStepper()
        stepper.updates_replay_priority = updates_replay_priority
        trainer = self._make_trainer(
            loss_module=_CountingLossModule(),
            optimization_stepper=stepper,
        )
        S = 8
        replay_buffer = TensorDictPrioritizedReplayBuffer(
            alpha=0.7, beta=0.5, storage=ListStorage(S)
        )
        replay_buffer.extend(TensorDict({"x": torch.randn(S, 3)}, [S]))
        ReplayBufferTrainer(replay_buffer=replay_buffer, batch_size=4).register(trainer)

        trainer.optim_steps(TensorDict())

        assert stepper.calls == 1
        for idx in range(S):
            updated = not updates_replay_priority and idx in stepper.index
            assert (replay_buffer._sampler._sum_tree[idx] != 1.0) == updated


class TestPostOptimCompleteLog:
    def _make_trainer(
        self,
        loss_module,
        optimization_stepper=None,
        optimizer=None,
        auto_log_optim_steps=True,
    ):
        trainer = Trainer(
            collector=MockingCollector(),
            total_frames=None,
            frame_skip=None,
            optim_steps_per_batch=1,
            loss_module=loss_module,
            optimizer=optimizer,
            optimization_stepper=optimization_stepper,
            auto_log_optim_steps=auto_log_optim_steps,
        )
        trainer._pbar_str = OrderedDict()
        return trainer

    def test_hook_receives_optim_steps_and_averaged_losses(self):
        captured = {}

        def capture_hook(optim_steps, average_losses):
            captured["optim_steps"] = optim_steps
            captured["average_losses"] = average_losses
            return None

        stepper = _CountingStepper()
        loss_module = _CountingLossModule()
        trainer = self._make_trainer(
            loss_module=loss_module,
            optimization_stepper=stepper,
        )
        trainer.register_op("post_optim_complete_log", capture_hook)
        td = TensorDict({"x": torch.randn(3)}, [])
        trainer.optim_steps(td)

        assert stepper.calls == 1
        assert captured["optim_steps"] == trainer._optim_count
        assert "loss" in captured["average_losses"].keys()
        assert "optim_steps" in trainer._log_dict
        assert "loss" in trainer._log_dict
        assert trainer._log_dict["optim_steps"][-1] == trainer._optim_count

    def test_hook_return_logs_extra_metric(self):
        def extra_metric_hook(optim_steps, average_losses):
            return {"custom_metric": 1.0}

        stepper = _CountingStepper()
        trainer = self._make_trainer(
            loss_module=_CountingLossModule(),
            optimization_stepper=stepper,
        )
        trainer.register_op("post_optim_complete_log", extra_metric_hook)
        td = TensorDict({"x": torch.randn(3)}, [])
        trainer.optim_steps(td)

        assert "custom_metric" in trainer._log_dict
        assert trainer._log_dict["custom_metric"][-1] == 1.0
        assert "optim_steps" in trainer._log_dict
        assert "loss" in trainer._log_dict

    def test_auto_log_optim_steps_disabled(self):
        captured = {}

        def capture_hook(optim_steps, average_losses):
            captured["optim_steps"] = optim_steps
            captured["average_losses"] = average_losses
            return None

        stepper = _CountingStepper()
        trainer = self._make_trainer(
            loss_module=_CountingLossModule(),
            optimization_stepper=stepper,
            auto_log_optim_steps=False,
        )
        trainer.register_op("post_optim_complete_log", capture_hook)
        td = TensorDict({"x": torch.randn(3)}, [])
        trainer.optim_steps(td)

        # Hook still fires and sees the values
        assert captured["optim_steps"] == trainer._optim_count
        assert "loss" in captured["average_losses"].keys()
        # but the trainer doesn't auto-log them
        assert "optim_steps" not in trainer._log_dict
        assert "loss" not in trainer._log_dict

    def test_average_losses_span_all_epochs(self):
        captured = {}

        def capture_hook(optim_steps, average_losses):
            captured["average_losses"] = average_losses.clone()

        trainer = self._make_trainer(
            loss_module=_CountingLossModule(),
            optimization_stepper=_IncreasingLossStepper(),
        )
        trainer.register_op("post_optim_complete_log", capture_hook)
        td = TensorDict({"x": torch.randn(3)}, [])
        # 3 epochs x 2 steps: losses 1, 2, ..., 6
        trainer.optim_steps(td, optim_steps_per_batch=2, num_epochs=3)

        torch.testing.assert_close(
            captured["average_losses"]["loss"], torch.tensor(3.5)
        )

    def test_average_losses_do_not_overflow_float16(self):
        class _Float16LossStepper(_CountingStepper):
            def step(self, trainer, sub_batch):
                self.calls += 1
                return TensorDict({"loss": torch.tensor(1024.0, dtype=torch.float16)})

        captured = {}

        def capture_hook(optim_steps, average_losses):
            captured["average_losses"] = average_losses.clone()

        trainer = self._make_trainer(
            loss_module=_CountingLossModule(),
            optimization_stepper=_Float16LossStepper(),
        )
        trainer.register_op("post_optim_complete_log", capture_hook)
        # 2 epochs x 40 steps: 1024 * (num_steps - 1) passes the float16 max
        # (65504) at num_steps = 65.
        trainer.optim_steps(TensorDict(), optim_steps_per_batch=40, num_epochs=2)

        torch.testing.assert_close(
            captured["average_losses"]["loss"],
            torch.tensor(1024.0, dtype=torch.float16),
        )

    def test_average_losses_nested_keys(self):
        class _NestedMetricsStepper(_CountingStepper):
            def step(self, trainer, sub_batch):
                self.calls += 1
                metrics = {"a": torch.tensor(float(self.calls))}
                # Only the even steps report the nested "b".
                if self.calls % 2 == 0:
                    metrics["b"] = torch.tensor(10.0 * self.calls)
                return TensorDict({"loss": torch.tensor(1.0), "metrics": metrics})

        captured = {}

        def capture_hook(optim_steps, average_losses):
            captured["average_losses"] = average_losses.clone()

        trainer = self._make_trainer(
            loss_module=_CountingLossModule(),
            optimization_stepper=_NestedMetricsStepper(),
        )
        trainer.register_op("post_optim_complete_log", capture_hook)
        trainer.optim_steps(TensorDict(), optim_steps_per_batch=4)

        average_losses = captured["average_losses"]
        # "a" is reported on steps 1-4, "b" on steps 2 and 4 only.
        torch.testing.assert_close(average_losses["metrics", "a"], torch.tensor(2.5))
        torch.testing.assert_close(average_losses["metrics", "b"], torch.tensor(30.0))
        torch.testing.assert_close(average_losses["loss"], torch.tensor(1.0))

    def test_exhausted_sampler_does_not_count_a_step(self):
        # PPO-style schedule: each epoch iterates the buffer until the sampler
        # is exhausted (optim_steps_per_batch=None).
        captured = {}

        def capture_hook(optim_steps, average_losses):
            captured["optim_steps"] = optim_steps

        stepper = _CountingStepper()
        trainer = self._make_trainer(
            loss_module=_CountingLossModule(),
            optimization_stepper=stepper,
        )
        replay_buffer = TensorDictReplayBuffer(
            storage=LazyTensorStorage(4),
            sampler=SamplerWithoutReplacement(),
            batch_size=2,
        )
        rb_trainer = ReplayBufferTrainer(replay_buffer, iterate=True)
        trainer.register_op("pre_epoch", rb_trainer.extend)
        trainer.register_op("process_optim_batch", rb_trainer.sample)
        trainer.register_op("post_optim_complete_log", capture_hook)
        td = TensorDict({"x": torch.randn(4, 3)}, [4])
        # 3 epochs x (4 items / batch of 2) = 6 optimizer steps
        trainer.optim_steps(td, optim_steps_per_batch=None, num_epochs=3)

        assert stepper.calls == 6
        assert captured["optim_steps"] == 6

    @pytest.mark.parametrize(
        "trainer_cls",
        [
            SACTrainer,
            PPOTrainer,
            DQNTrainer,
            DDPGTrainer,
            IQLTrainer,
            CQLTrainer,
            TD3Trainer,
        ],
    )
    def test_subclass_exposes_auto_log_optim_steps(self, trainer_cls):
        """Every Trainer subclass must surface auto_log_optim_steps in its __init__."""
        sig = inspect.signature(trainer_cls.__init__)
        assert (
            "auto_log_optim_steps" in sig.parameters
        ), f"{trainer_cls.__name__}.__init__ must accept auto_log_optim_steps"
        assert sig.parameters["auto_log_optim_steps"].default is True

    @pytest.mark.parametrize(
        "trainer_cls",
        [
            A2CTrainer,
            CQLTrainer,
            DDPGTrainer,
            DQNTrainer,
            IQLTrainer,
            OfflineToOnlineTrainer,
            PPOTrainer,
            ReinforceTrainer,
            SACTrainer,
            TD3Trainer,
        ],
    )
    @pytest.mark.parametrize(
        "parameter_name",
        ["checkpoint", "checkpoint_rotation", "checkpoint_metadata"],
    )
    def test_subclass_exposes_checkpoint(self, trainer_cls, parameter_name):
        parameter = inspect.signature(trainer_cls.__init__).parameters[parameter_name]
        assert parameter.default is None


class TestDefaultOptimizationStepper:
    @staticmethod
    def _trainer(device, **options):
        class Loss(nn.Module):
            def __init__(self):
                super().__init__()
                self.actor_network = nn.Linear(2, 1, device=device)
                self.register_buffer("count", torch.zeros((), device=device))

            def forward(self, td):
                self.count.add_(1)
                pred = self.actor_network(td["agent", "x"])
                return TensorDict(
                    {
                        "loss_actor": pred.square().mean(),
                        "loss_aux": pred.mean(),
                        "count": self.count.clone(),
                        "random": torch.rand((), device=device),
                    },
                    [],
                )

        loss = Loss()
        optimizer = torch.optim.Adam(loss.parameters(), lr=0.01)
        return PPOTrainer(
            collector=MockingCollector(),
            total_frames=12,
            frame_skip=1,
            optim_steps_per_batch=1,
            loss_module=loss,
            optimizer=optimizer,
            optimization_stepper=DefaultOptimizationStepper(["loss_actor"], **options),
            add_gae=False,
            clip_norm=0.1,
            enable_logging=False,
        )

    def _check_updates(self, device, **options):
        eager = self._trainer(device)
        fast = self._trainer(device, **options)
        fast.loss_module.load_state_dict(eager.loss_module.state_dict())
        for index in range(4):
            if index == 2:
                checkpoint = deepcopy(fast.state_dict())
                fast.optimizer.zero_grad(set_to_none=True)
                fast.load_state_dict(checkpoint)
            data = TensorDict({("agent", "x"): torch.randn(4, 2, device=device)}, [4])
            torch.manual_seed(10 + index)
            expected = eager.optimization_stepper.step(eager, data)
            torch.manual_seed(10 + index)
            actual = fast.optimization_stepper.step(fast, data)
            assert expected["grad_norm"].device.type == "cpu"
            assert expected["grad_norm"].dtype == torch.get_default_dtype()
            assert actual["grad_norm"].device == data["agent", "x"].device
            for key, value in expected.items():
                if key == "grad_norm":
                    value = value.to(actual[key].device)
                torch.testing.assert_close(actual[key], value)
                assert not actual[key].requires_grad
            torch.testing.assert_close(
                fast.loss_module.state_dict(), eager.loss_module.state_dict()
            )
            torch.testing.assert_close(
                fast.optimizer.state_dict(), eager.optimizer.state_dict()
            )
            if index == 0:
                first = actual
                saved = actual.clone()
        for key in saved.keys():
            torch.testing.assert_close(first[key], saved[key])
        return fast

    @pytest.mark.parametrize("compile", [False, {"backend": "eager"}])
    @pytest.mark.parametrize(
        "dtype,magnitude,by_norm,limit,expected_grad",
        [
            (torch.float16, 512.0, True, None, 512.0),
            (torch.float16, 512.0, False, 5.0, 5.0),
            (torch.float16, 512.0, True, 256.0, 1.0),
            (torch.float32, 2.0**60, True, 256.0, 1.0),
            (torch.float32, 2.0**122, True, 256.0, 1.0),
        ],
    )
    def test_large_gradients(
        self, compile, dtype, magnitude, by_norm, limit, expected_grad
    ):
        module = TensorDictModule(
            nn.Linear(65536, 1, bias=False, dtype=dtype), ["x"], ["loss"]
        )
        optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
        compute = DefaultOptimizationStepper(compile=compile).make_forward_backward(
            module, optimizer, clip_grad_norm=by_norm, clip_norm=limit
        )
        metrics = compute(
            TensorDict({"x": torch.full((65536,), magnitude, dtype=dtype)}, [])
        )
        torch.testing.assert_close(metrics["grad_norm"], torch.tensor(256 * magnitude))
        grad = module.module.weight.grad
        torch.testing.assert_close(grad, torch.full_like(grad, expected_grad))

    def test_eager_grad_norm_uses_default_dtype(self):
        trainer = self._trainer("cpu")
        trainer.loss_module.double()
        data = TensorDict({("agent", "x"): torch.ones(4, 2, dtype=torch.double)}, [4])
        metrics = trainer.optimization_stepper.step(trainer, data)
        assert metrics["grad_norm"].dtype == torch.get_default_dtype()

    def test_compiled_ppo_stepper(self):
        trainer = self._check_updates("cpu", compile={"backend": "eager"})
        scheduler = torch.optim.lr_scheduler.StepLR(
            trainer.optimizer, step_size=1, gamma=0.5
        )
        LRSchedulerHook(scheduler, interval="optim").register(trainer)
        trainer.optim_steps(
            TensorDict({("agent", "x"): torch.randn(4, 2)}, [4]),
            optim_steps_per_batch=1,
            num_epochs=1,
        )
        assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(0.005)

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    @pytest.mark.parametrize("compile", [False, {"backend": "eager"}])
    def test_cudagraph_updates(self, compile):
        trainer = self._check_updates(
            "cuda", cudagraph=True, compile=compile, warmup_steps=2
        )
        changed = TensorDict({("agent", "x"): torch.randn(3, 2, device="cuda")}, [3])
        with pytest.raises(ValueError, match="must stay fixed"):
            trainer.optimization_stepper.step(trainer, changed)

        if compile:
            grad = next(trainer.loss_module.parameters()).grad
            grad.set_(torch.zeros_like(grad))
        else:
            trainer.optimizer.zero_grad(set_to_none=True)
        with pytest.raises(RuntimeError, match="gradient buffers changed"):
            trainer.optimization_stepper.step(
                trainer,
                TensorDict({("agent", "x"): torch.randn(4, 2, device="cuda")}, [4]),
            )

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_capture_rejects_batch_writeback(self):
        trainer = self._trainer("cuda", cudagraph=True)
        data = TensorDict({("agent", "x"): torch.randn(4, 2, device="cuda")}, [4])

        def write_priority(module, args, output):
            args[0].set("td_error", args[0]["agent", "x"].sum(-1))

        trainer.loss_module.register_forward_hook(write_priority)
        rng = torch.cuda.get_rng_state()
        with pytest.raises(RuntimeError, match="must not modify"):
            trainer.optimization_stepper.step(trainer, data)
        assert "td_error" not in data.keys()
        assert not trainer.optimizer.state
        assert trainer.loss_module.count.item() == 0
        assert torch.equal(torch.cuda.get_rng_state(), rng)

    def test_standalone_update(self):
        self._check_standalone("cpu", compile={"backend": "eager"})

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_standalone_capture(self):
        self._check_standalone("cuda", cudagraph=True)

    def _check_standalone(self, device, **options):
        trainer = self._trainer(device)
        module = deepcopy(trainer.loss_module)
        optimizer = torch.optim.Adam(module.parameters(), lr=0.01)
        stepper = DefaultOptimizationStepper(["loss_actor"], **options)
        compute = stepper.make_forward_backward(module, optimizer, clip_norm=0.1)
        batch = TensorDict({("agent", "x"): torch.ones(8, 2, device=device)}, [8])
        for lr in (0.1, 0.01):
            metrics = compute(batch)
            assert not metrics["loss_actor"].requires_grad
            torch.testing.assert_close(
                optimizer.state_dict(), trainer.optimizer.state_dict()
            )
            trainer.optimizer.param_groups[0]["lr"] = optimizer.param_groups[0][
                "lr"
            ] = lr
            optimizer.step()
            trainer.optimization_stepper.step(trainer, batch)
            torch.testing.assert_close(
                module.state_dict(), trainer.loss_module.state_dict()
            )
            torch.testing.assert_close(
                optimizer.state_dict(), trainer.optimizer.state_dict()
            )
        if options.get("cudagraph"):
            module.actor_network.eval()
            with pytest.raises(ValueError, match="training modes"):
                compute(batch)
            module.actor_network.train()
            module.count = module.count.clone()
            with pytest.raises(RuntimeError, match="parameters or buffers changed"):
                compute(batch)

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_capture_expanded_buffer_and_grad_layout(self):
        trainer = self._trainer("cuda", cudagraph=True, warmup_steps=2)
        module = trainer.loss_module
        module.register_buffer("expanded", torch.ones(1, device="cuda").expand(4))
        batch = TensorDict({("agent", "x"): torch.ones(4, 2, device="cuda")}, [4])
        trainer.optimization_stepper.step(trainer, batch)
        torch.testing.assert_close(module.count, module.count.new_ones(()))
        torch.testing.assert_close(module.expanded, torch.ones_like(module.expanded))
        module.actor_network.weight.grad.t_()
        with pytest.raises(RuntimeError, match="gradient buffers changed"):
            trainer.optimization_stepper.step(trainer, batch)

    def test_capture_requirements(self):
        with pytest.raises(ValueError, match="warmup_steps"):
            DefaultOptimizationStepper(warmup_steps=0)
        with pytest.raises(ValueError, match="compiler CUDA graphs"):
            DefaultOptimizationStepper(
                cudagraph=True, compile={"mode": "reduce-overhead"}
            )
        trainer = self._trainer("cpu", cudagraph=True)
        with pytest.raises(ValueError, match="detached CUDA tensors"):
            trainer.optimization_stepper.step(
                trainer, TensorDict({"x": torch.ones(2)}, [2])
            )

    def test_returns_detached_metrics(self):
        model = nn.Linear(1, 1, bias=False)

        class LossWithMetric(nn.Module):
            def forward(self, td):
                prediction = model(td["x"])
                return TensorDict(
                    {
                        "loss": prediction.square().mean(),
                        "metric": prediction.mean(),
                    },
                    [],
                )

        stepper = DefaultOptimizationStepper()
        trainer = Trainer(
            collector=MockingCollector(),
            total_frames=None,
            frame_skip=None,
            optim_steps_per_batch=None,
            loss_module=LossWithMetric(),
            optimizer=torch.optim.SGD(model.parameters(), lr=1e-3),
            optimization_stepper=stepper,
        )
        trainer._pbar_str = OrderedDict()

        metrics = stepper.step(trainer, TensorDict({"x": torch.ones(2, 1)}, []))

        assert not metrics["loss"].requires_grad
        assert not metrics["metric"].requires_grad

    def test_loss_components_partial(self):
        torch.manual_seed(0)
        x = torch.randn(5, 10)
        model1 = nn.Linear(10, 20)
        model2 = nn.Linear(10, 20)
        all_params = list(model1.parameters()) + list(model2.parameters())
        optimizer = torch.optim.SGD(all_params, lr=1e-3)

        class TwoLossModule(nn.Module):
            def forward(self, td):
                return TensorDict(
                    {
                        "loss_actor": model1(x).sum(),
                        "loss_critic": model2(x).sum(),
                    },
                    [],
                )

        loss_module = TwoLossModule()
        stepper = DefaultOptimizationStepper(loss_components=["loss_actor"])

        trainer = Trainer(
            collector=MockingCollector(),
            total_frames=None,
            frame_skip=None,
            optim_steps_per_batch=None,
            loss_module=loss_module,
            optimizer=optimizer,
            optimization_stepper=stepper,
        )
        trainer._pbar_str = OrderedDict()

        model1_before = [p.clone() for p in model1.parameters()]
        model2_before = [p.clone() for p in model2.parameters()]

        td = TensorDict({"x": torch.randn(3)}, [])
        losses = stepper.step(trainer, td)

        assert "grad_norm" in losses.keys()
        assert all(
            not torch.equal(b, a) for b, a in zip(model1_before, model1.parameters())
        )
        assert all(
            torch.equal(b, a) for b, a in zip(model2_before, model2.parameters())
        )


def test_private_learner_uses_ordinary_replay_api():
    class ScalarLoss(LossModule):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(()))

        def forward(self, td):
            return TensorDict({"loss": self.weight * td["value"].mean()}, [])

    replay = TensorDictReplayBuffer(storage=LazyTensorStorage(8), batch_size=4)
    replay.extend(TensorDict({"value": torch.ones(8, 1)}, [8]))
    loss = ScalarLoss()
    learner = _Learner(
        loss_module=loss,
        replay_buffer=replay,
        local_batch_size=4,
        optimizer=torch.optim.SGD(loss.parameters(), lr=0.1),
        optimization_stepper=None,
        target_net_updater=None,
    ).initialize()

    result = learner.step(num_steps=2, round_id=1)

    assert result.round_id == 1
    assert result.model_version == 2
    torch.testing.assert_close(loss.weight, torch.tensor(0.8))
    weights = learner.get_weights(expected_version=2)
    assert weights["weight"].data_ptr() != loss.weight.data_ptr()
    weights["weight"].zero_()
    torch.testing.assert_close(loss.weight, torch.tensor(0.8))
    learner.close()


class TestLRSchedulerHook:
    def test_scheduler_steps_on_call(self):
        net = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(net.parameters(), lr=1.0)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        hook = LRSchedulerHook(scheduler)

        hook()
        assert optimizer.param_groups[0]["lr"] == 0.5
        hook()
        assert optimizer.param_groups[0]["lr"] == 0.25

    def test_invalid_interval_raises(self):
        net = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(net.parameters(), lr=1.0)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
        with pytest.raises(ValueError, match="interval must be"):
            LRSchedulerHook(scheduler, interval="epoch")

    def test_state_dict_roundtrip(self):
        net = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(net.parameters(), lr=1.0)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        hook = LRSchedulerHook(scheduler)
        hook()
        hook()
        state = hook.state_dict()

        net2 = torch.nn.Linear(2, 2)
        optimizer2 = torch.optim.SGD(net2.parameters(), lr=1.0)
        scheduler2 = torch.optim.lr_scheduler.StepLR(optimizer2, step_size=1, gamma=0.5)
        hook2 = LRSchedulerHook(scheduler2)
        hook2.load_state_dict(state)

        assert scheduler2.state_dict() == scheduler.state_dict()

    @pytest.mark.parametrize("interval", ["batch", "optim"])
    def test_register(self, interval):
        trainer = mocking_trainer()
        net = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(net.parameters(), lr=1.0)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        hook = LRSchedulerHook(scheduler, interval=interval)
        hook.register(trainer)

        dest = "post_optim" if interval == "optim" else "post_steps"
        ops = getattr(trainer, f"_{dest}_ops")
        assert any(getattr(op, "__wrapped__", None) is hook for op, _ in ops)
        assert trainer._modules["lr_scheduler"] is hook

    def test_no_step_without_optimization(self):
        # once registered, the hook must not decay the learning rate while no
        # optimization step has run (e.g. during init_random_frames warmup)
        trainer = mocking_trainer()
        net = torch.nn.Linear(2, 2)
        optimizer = torch.optim.SGD(net.parameters(), lr=1.0)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        hook = LRSchedulerHook(scheduler)
        hook.register(trainer)

        hook()
        assert optimizer.param_groups[0]["lr"] == 1.0

        trainer._optim_count += 1
        hook()
        assert optimizer.param_groups[0]["lr"] == 0.5

        # no new optimization step: the scheduler must not advance
        hook()
        assert optimizer.param_groups[0]["lr"] == 0.5


class TestPPOFromEnv:
    @pytest.mark.parametrize("recurrent", [False, True])
    @pytest.mark.parametrize("nested", [False, True])
    def test_training_and_checkpoint_resume(self, recurrent, nested, tmp_path):
        torch.manual_seed(0)
        obs_key = ("agent", "observation") if nested else "observation"
        action_key = ("agent", "command") if nested else "action"
        value_key = ("agent", "value") if nested else "state_value"

        def build(total_frames):
            env = SerialEnv(2, ContinuousActionVecMockEnv)
            if nested:
                env = TransformedEnv(
                    env,
                    Compose(
                        RenameTransform(
                            in_keys=["observation", "reward", "done", "terminated"],
                            out_keys=[
                                ("agent", key)
                                for key in (
                                    "observation",
                                    "reward",
                                    "done",
                                    "terminated",
                                )
                            ],
                        ),
                        RenameTransform(
                            in_keys=[],
                            out_keys=[],
                            in_keys_inv=["action"],
                            out_keys_inv=[action_key],
                        ),
                    ),
                )
            obs_dim = env.observation_spec[obs_key].shape[-1]
            action_dim = env.full_action_spec[action_key].shape[-1]
            modules = []
            if recurrent and nested:
                modules.append(
                    RenameTransform(
                        in_keys=[("agent", "is_init")], out_keys=["is_init"]
                    )
                )
            if recurrent:
                modules.append(
                    GRUModule(
                        input_size=obs_dim,
                        hidden_size=8,
                        in_keys=[obs_key, "hidden", "is_init"],
                        out_keys=["features", ("next", "hidden")],
                    )
                )
            modules.append(
                TensorDictModule(
                    nn.Sequential(
                        nn.Linear(8 if recurrent else obs_dim, 2 * action_dim),
                        NormalParamExtractor(),
                    ),
                    in_keys=["features" if recurrent else obs_key],
                    out_keys=["loc", "scale"],
                )
            )
            actor = ProbabilisticActor(
                TensorDictSequential(*modules),
                in_keys=["loc", "scale"],
                out_keys=[action_key],
                distribution_class=TanhNormal,
                return_log_prob=True,
            )
            critic = TensorDictModule(
                nn.Linear(obs_dim, 1), in_keys=[obs_key], out_keys=[value_key]
            )
            trainer = PPOTrainer.from_env(
                env,
                actor=actor,
                critic=critic,
                value_key=value_key,
                total_frames=total_frames,
                frames_per_batch=32,
                minibatch_size=16,
                sub_traj_len=4 if recurrent else None,
                num_epochs=2,
                progress_bar=False,
                loss_kwargs={"entropy_coeff": 0.01},
                checkpoint=Checkpoint(),
                save_trainer_file=tmp_path / "trainer",
            )
            return trainer, actor, critic

        trainer, actor, critic = build(32)
        if recurrent:
            assert not trainer._modules["value_estimator"].value_estimator.shifted
        actor_before = [p.detach().clone() for p in actor.parameters()]
        critic_before = [p.detach().clone() for p in critic.parameters()]
        trainer.train()
        assert any(
            not torch.equal(x, y) for x, y in zip(actor_before, actor.parameters())
        )
        assert any(
            not torch.equal(x, y) for x, y in zip(critic_before, critic.parameters())
        )
        if recurrent:
            # The GRU participates in the actor update, not just its output head.
            assert not torch.equal(actor_before[0], next(actor.parameters()))
        assert all(torch.isfinite(p).all() for p in actor.parameters())

        restored, restored_actor, _ = build(64)
        restored.load_from_file(tmp_path / "trainer")
        before_resume = [p.detach().clone() for p in restored_actor.parameters()]
        for expected, actual in zip(actor.parameters(), before_resume):
            torch.testing.assert_close(expected, actual)
        restored.train()
        assert restored.collected_frames == 64
        assert any(
            not torch.equal(x, y)
            for x, y in zip(before_resume, restored_actor.parameters())
        )

    def test_sub_traj_len_rejected_on_unbatched_env(self):
        # Without a batch dim the collector returns 1-D batches and
        # BatchSubSampler would fall back to shuffling transitions, silently
        # breaking recurrent-mode GAE. Reject before constructing the trainer.
        env = ContinuousActionVecMockEnv()
        assert env.batch_dims == 0
        actor = ProbabilisticActor(
            TensorDictModule(
                nn.Sequential(
                    nn.Linear(env.observation_spec["observation"].shape[-1], 8),
                    NormalParamExtractor(),
                ),
                in_keys=["observation"],
                out_keys=["loc", "scale"],
            ),
            in_keys=["loc", "scale"],
            distribution_class=TanhNormal,
            return_log_prob=True,
        )
        critic = TensorDictModule(
            nn.Linear(env.observation_spec["observation"].shape[-1], 1),
            in_keys=["observation"],
            out_keys=["state_value"],
        )
        with pytest.raises(ValueError, match="sub_traj_len requires a batched"):
            PPOTrainer.from_env(
                env,
                actor=actor,
                critic=critic,
                total_frames=64,
                frames_per_batch=32,
                minibatch_size=16,
                sub_traj_len=4,
            )


class TestOnPolicyTargetNetUpdater:
    # OnPolicyTrainer(target_net_updater=...) must step the updater after every
    # optimizer step: this is what keeps the proximal policy of a
    # ClipPPOLoss(delay_actor=True) an EWMA of the policy (PPO-EWMA)

    @staticmethod
    def _make_trainer(updater_cls, **updater_kwargs):
        torch.manual_seed(0)
        actor = ProbabilisticTensorDictSequential(
            TensorDictModule(
                nn.Sequential(nn.Linear(3, 8), NormalParamExtractor()),
                in_keys=["observation"],
                out_keys=["loc", "scale"],
            ),
            ProbabilisticTensorDictModule(
                in_keys=["loc", "scale"],
                out_keys=["action"],
                distribution_class=TanhNormal,
                return_log_prob=True,
            ),
        )
        critic = TensorDictModule(
            nn.Linear(3, 1), in_keys=["observation"], out_keys=["state_value"]
        )
        loss_module = ClipPPOLoss(actor, critic, delay_actor=True, entropy_bonus=False)
        updater = updater_cls(loss_module, **updater_kwargs)
        with warnings.catch_warnings():
            # the on-policy trainers warn that they are experimental
            warnings.simplefilter("ignore", UserWarning)
            trainer = PPOTrainer(
                collector=MockingCollector(),
                total_frames=None,
                frame_skip=1,
                optim_steps_per_batch=3,
                loss_module=loss_module,
                optimizer=torch.optim.SGD(loss_module.parameters(), lr=0.1),
                target_net_updater=updater,
                num_epochs=1,
                add_gae=False,
                progress_bar=False,
                enable_logging=False,
            )
        trainer._pbar_str = OrderedDict()
        batch = TensorDict(
            {
                "observation": torch.randn(8, 3),
                "action": torch.rand(8, 4) * 1.8 - 0.9,
                loss_module.tensor_keys.sample_log_prob: torch.randn(8),
                "advantage": torch.randn(8, 1),
                "value_target": torch.randn(8, 1),
            },
            [8],
        )
        return trainer, loss_module, updater, batch

    def test_updater_steps_once_per_optim_step(self):
        trainer, loss_module, updater, batch = self._make_trainer(
            HardUpdate, value_network_update_interval=100
        )
        before = {
            key: value.clone()
            for key, value in loss_module.target_actor_network_params.items(True, True)
        }
        trainer.optim_steps(batch)
        assert trainer._optim_count == 3
        # one updater step per optimizer step, none of which reached the
        # hard-update interval: the proximal policy is still the snapshot
        assert updater.counter == 3
        after = loss_module.target_actor_network_params
        for key, value in before.items():
            torch.testing.assert_close(after.get(key), value)

    def test_soft_update_moves_proximal_policy(self):
        trainer, loss_module, updater, batch = self._make_trainer(SoftUpdate, eps=0.5)
        before = {
            key: value.clone()
            for key, value in loss_module.target_actor_network_params.items(True, True)
        }
        trainer.optim_steps(batch)
        after = loss_module.target_actor_network_params
        current = loss_module.actor_network_params
        # the proximal policy followed the policy without copying it
        assert any(
            not torch.allclose(after.get(key), value) for key, value in before.items()
        )
        assert any(
            not torch.allclose(after.get(key), current.get(key)) for key in before
        )


class TestTrainerHookRegistration:
    def test_target_net_updater_steps_after_every_optim_step(self):
        loss_module = DQNLoss(
            TensorDictModule(nn.Linear(3, 2), ["observation"], ["action_value"]),
            action_space="one-hot",
            delay_value=True,
        )
        updater = HardUpdate(loss_module, value_network_update_interval=100)
        trainer = Trainer(
            collector=MockingCollector(),
            total_frames=None,
            frame_skip=None,
            optim_steps_per_batch=3,
            loss_module=loss_module,
            optimization_stepper=_CountingStepper(),
        )
        trainer._pbar_str = OrderedDict()
        hook = TargetNetUpdaterHook(updater)
        with pytest.warns(UserWarning, match="registers the hook at 'post_optim'"):
            hook.register(trainer, "target_net_updater")

        trainer.optim_steps(TensorDict())

        assert updater.counter == 3


class TestValueEstimatorHook:
    class _RecordingEstimator:
        def __init__(self):
            self.calls = 0

        def __call__(self, batch):
            self.calls += 1
            batch.set("advantage", torch.ones(batch.shape))
            return batch

    def test_estimator_applied_to_batch(self):
        estimator = self._RecordingEstimator()
        hook = ValueEstimatorHook(estimator)
        batch = TensorDict({"observation": torch.randn(5, 3)}, [5])
        out = hook(batch)
        assert estimator.calls == 1
        assert "advantage" in out.keys()

    def test_none_batch_passthrough(self):
        # async collection hands the pre_epoch stage a None batch: the hook
        # must pass it through without calling the estimator
        estimator = self._RecordingEstimator()
        hook = ValueEstimatorHook(estimator)
        assert hook(None) is None
        assert estimator.calls == 0

    def test_state_dict_plain_callable(self):
        hook = ValueEstimatorHook(self._RecordingEstimator())
        assert hook.state_dict() == {}
        hook.load_state_dict({})

    def test_state_dict_module_delegation(self):
        module = torch.nn.Linear(3, 1)
        hook = ValueEstimatorHook(module)
        state = hook.state_dict()
        assert "value_estimator" in state

        module2 = torch.nn.Linear(3, 1)
        hook2 = ValueEstimatorHook(module2)
        hook2.load_state_dict(state)
        assert torch.equal(module2.weight, module.weight)

    def test_register(self):
        trainer = mocking_trainer()
        hook = ValueEstimatorHook(self._RecordingEstimator())
        hook.register(trainer)
        ops = trainer._pre_epoch_ops
        assert any(getattr(op, "__wrapped__", None) is hook for op, _ in ops)
        assert trainer._modules["value_estimator"] is hook


class TestProcessLossHook:
    @pytest.mark.parametrize("factor", [0.5, 2.0, 10.0])
    def test_scale_loss(self, factor):
        trainer = mocking_trainer()
        td_loss = TensorDict({"loss_a": torch.tensor(1.0)}, [])
        td_sub_batch = TensorDict({"sub_batch": torch.tensor(1.0)}, [])

        class ScaleLoss:
            def __init__(self, scale):
                self.scale = scale

            def __call__(self, sub_batch, losses):
                return losses.apply(lambda t: t * self.scale)

        scale_hook = ScaleLoss(factor)
        trainer.register_op("process_loss", scale_hook)
        td_out = trainer._process_loss_hook(td_sub_batch.clone(), td_loss.clone())
        assert torch.allclose(td_out["loss_a"], torch.tensor(factor))

    def test_chained_hooks(self):
        """Test that multiple process_loss hooks are applied in order."""
        trainer = mocking_trainer()
        td_loss = TensorDict({"loss_a": torch.tensor(2.0)}, [])
        td_sub_batch = TensorDict()

        call_order = []

        class AddOne:
            def __call__(self, sub_batch, losses):
                call_order.append("add")
                losses = losses.clone()
                losses["loss_a"] = losses["loss_a"] + 1
                return losses

        class MultiplyTwo:
            def __call__(self, sub_batch, losses):
                call_order.append("mul")
                losses = losses.clone()
                losses["loss_a"] = losses["loss_a"] * 2
                return losses

        trainer.register_op("process_loss", AddOne())
        trainer.register_op("process_loss", MultiplyTwo())

        td_out = trainer._process_loss_hook(td_sub_batch, td_loss.clone())
        # (2 + 1) * 2 = 6
        assert torch.allclose(td_out["loss_a"], torch.tensor(6.0))
        assert call_order == ["add", "mul"]

    def test_hook_receives_sub_batch(self):
        """Test that the hook can use information from the sub_batch."""
        trainer = mocking_trainer()
        td_loss = TensorDict({"loss_a": torch.tensor(1.0)}, [])
        td_sub_batch = TensorDict({"importance_weight": torch.tensor(0.5)}, [])

        class WeightedLoss:
            def __call__(self, sub_batch, losses):
                weight = sub_batch.get("importance_weight")
                losses = losses.clone()
                losses["loss_a"] = losses["loss_a"] * weight
                return losses

        trainer.register_op("process_loss", WeightedLoss())
        td_out = trainer._process_loss_hook(td_sub_batch, td_loss.clone())
        assert torch.allclose(td_out["loss_a"], torch.tensor(0.5))


class TestSetupShutdownHooks:
    @staticmethod
    def _make_trainer(collector):
        trainer = Trainer(
            collector=collector,
            total_frames=2,
            frame_skip=1,
            optim_steps_per_batch=1,
            loss_module=MockingLossModule(),
            optimizer=None,
            progress_bar=False,
        )
        trainer._pbar_str = OrderedDict()
        return trainer

    def test_setup_and_shutdown_hooks_order(self):
        batches = [
            TensorDict({"x": torch.zeros(1)}, [1]),
            TensorDict({"x": torch.ones(1)}, [1]),
        ]
        collector = MockingIterableCollector(batches)
        trainer = self._make_trainer(collector)

        call_order = []

        def setup_hook():
            call_order.append("setup")

        def pre_steps_hook(_batch):
            call_order.append("pre_steps")

        def shutdown_hook():
            call_order.append("shutdown")

        trainer.register_op("setup", setup_hook)
        trainer.register_op("pre_steps_log", pre_steps_hook)
        trainer.register_op("shutdown", shutdown_hook)

        trainer.train()

        assert call_order == ["setup", "pre_steps", "pre_steps", "shutdown"]
        assert collector.shutdown_calls == 1


class _HookEvaluator:
    def __init__(self, *, auto_complete=False, wait_error=None, shutdown_error=None):
        self.auto_complete = auto_complete
        self.wait_error = wait_error
        self.shutdown_error = shutdown_error
        self.pending = False
        self.triggers = []
        self.results = []
        self.shutdown_calls = 0
        self.wait_timeout = None

    def trigger_eval(self, weights, step):
        self.triggers.append((step, weights.clone()))
        self.pending = True
        if self.auto_complete:
            self.complete()
        return True

    def complete(self):
        step = self.triggers[-1][0]
        self.pending = False
        self.results.append({"eval/reward": float(step), "eval/step": step})

    def poll(self):
        if self.results:
            return self.results.pop(0)
        return None

    def wait(self, timeout=None):
        self.wait_timeout = timeout
        if self.wait_error is not None:
            raise self.wait_error
        if self.pending:
            self.complete()
        return self.poll()

    def shutdown(self):
        self.shutdown_calls += 1
        if self.shutdown_error is not None:
            raise self.shutdown_error


class _HookLogger:
    def __init__(self):
        self.metrics = []
        self.videos = []

    def log_metrics(self, metrics, step):
        self.metrics.append((step, dict(metrics)))

    def log_video(self, name, video, step):
        self.videos.append((name, video, step))


class TestEvaluatorHook:
    def test_cadence_coalescing_logging_and_no_duplicate_final(self):
        evaluator = _HookEvaluator(auto_complete=True)
        logger = _HookLogger()
        trainer = mocking_trainer(optimizer=None, logger=logger, with_policy=True)
        hook = EvaluatorHook(
            evaluator, every_frames=10, run_at_start=True, run_at_end=True
        )
        hook.register(trainer)

        trainer._setup_hook()
        for frames in (5, 10, 35):
            trainer.collected_frames = frames
            trainer._post_steps_hook()
        trainer._shutdown_hook()

        assert [step for step, _ in evaluator.triggers] == [0, 10, 35]
        assert hook._next_due_frame == 40
        assert [step for step, _ in logger.metrics] == [0, 10, 35]
        assert all(
            set(metrics) == {"evaluation/reward", "evaluation/step"}
            for _, metrics in logger.metrics
        )
        assert evaluator.shutdown_calls == 1

    def test_busy_intervals_coalesce_to_latest_policy(self):
        evaluator = _HookEvaluator()
        trainer = mocking_trainer(optimizer=None, with_policy=True)
        hook = EvaluatorHook(evaluator, every_frames=10)
        hook.register(trainer)

        trainer.collected_frames = 10
        trainer._post_steps_hook()
        trainer.collected_frames = 25
        trainer._post_steps_hook()
        assert [step for step, _ in evaluator.triggers] == [10]
        assert hook._next_due_frame == 10

        evaluator.complete()
        trainer.collected_frames = 30
        trainer._post_steps_hook()
        assert [step for step, _ in evaluator.triggers] == [10, 30]
        assert hook._next_due_frame == 20

    def test_final_evaluation_uses_latest_callable_policy(self):
        evaluator = _HookEvaluator()
        trainer = mocking_trainer(optimizer=None, with_policy=True)
        hook = EvaluatorHook(
            evaluator,
            every_frames=10,
            policy=attrgetter("loss_module.actor_network"),
        )
        hook.register(trainer)

        trainer.collected_frames = 10
        trainer._post_steps_hook()
        with torch.no_grad():
            trainer.loss_module.actor_network.weight.fill_(3)
        trainer.collected_frames = 15
        trainer._shutdown_hook()

        assert [step for step, _ in evaluator.triggers] == [10, 15]
        torch.testing.assert_close(
            evaluator.triggers[-1][1]["weight"],
            torch.full_like(evaluator.triggers[-1][1]["weight"], 3),
        )

    def test_resume_keeps_only_completed_schedule_state(self):
        evaluator = _HookEvaluator()
        trainer = mocking_trainer(optimizer=None, with_policy=True)
        hook = EvaluatorHook(evaluator, every_frames=10)
        hook.register(trainer)
        trainer.collected_frames = 10
        trainer._post_steps_hook()

        state = hook.state_dict()
        assert state == {"next_due_frame": 10, "last_completed_frame": None}
        evaluator.complete()
        trainer.collected_frames = 15
        trainer._post_steps_hook()
        assert hook.state_dict() == {
            "next_due_frame": 20,
            "last_completed_frame": 10,
        }

        restored_evaluator = _HookEvaluator(auto_complete=True)
        restored_trainer = mocking_trainer(optimizer=None, with_policy=True)
        restored = EvaluatorHook(restored_evaluator, every_frames=10)
        restored.register(restored_trainer)
        restored.load_state_dict(state)
        restored_trainer.collected_frames = 15
        restored_trainer._setup_hook()

        assert [step for step, _ in restored_evaluator.triggers] == [15]

    def test_shutdown_cleans_up_when_wait_fails(self):
        evaluator = _HookEvaluator(wait_error=RuntimeError("evaluation failed"))
        trainer = mocking_trainer(optimizer=None, with_policy=True)
        hook = EvaluatorHook(evaluator, every_frames=10)
        hook.register(trainer)
        trainer.collected_frames = 10
        trainer._post_steps_hook()

        with pytest.raises(RuntimeError, match="evaluation failed"):
            trainer._shutdown_hook()
        assert evaluator.wait_timeout == 60.0
        assert evaluator.shutdown_calls == 1


class TestEarlyStopping:
    @pytest.mark.parametrize(
        "monitor,values,hook_kwargs,expected_stops,expected_reason",
        [
            (
                "r_training",
                [1.0, 1.1, 1.09, 1.08],
                {"patience": 2, "wait_for": 0},
                [False, False, False, True],
                "did not improve",
            ),
            (
                "score",
                [1.0, 0.0, -1.0, -2.0],
                {"patience": 1, "wait_for": 3},
                [False, False, False, True],
                "did not improve",
            ),
            (
                "validation_loss",
                [1.0, 0.85, 0.8],
                {"mode": "min", "min_delta": 0.1, "patience": 1, "wait_for": 0},
                [False, False, True],
                "did not improve",
            ),
            (
                "score",
                [1.0, 1.2, 1.25],
                {"mode": "max", "min_delta": 0.1, "patience": 1, "wait_for": 0},
                [False, False, True],
                "did not improve",
            ),
            (
                "score",
                [1.0, float("nan")],
                {"wait_for": 0, "check_finite": True, "patience": 10},
                [False, True],
                "non-finite",
            ),
        ],
    )
    def test_early_stopping_params(
        self, monitor, values, hook_kwargs, expected_stops, expected_reason
    ):
        trainer = mocking_trainer(optimizer=None)
        early_stopping = EarlyStopping(
            monitor=monitor,
            **hook_kwargs,
        )
        early_stopping.register(trainer)

        td = TensorDict()
        for value, should_stop in zip(values, expected_stops):
            trainer._log(**{monitor: value})
            trainer.collected_frames += 1
            trainer._post_steps_log_hook(td)
            assert trainer._stop_training == should_stop

        assert trainer._stop_training
        assert expected_reason in early_stopping.stop_reason

    def test_missing_monitor_raises(self):
        trainer = mocking_trainer(optimizer=None)
        early_stopping = EarlyStopping(
            monitor="missing",
        )
        early_stopping.register(trainer)

        with pytest.raises(RuntimeError, match="could not find monitored metric"):
            trainer._post_steps_log_hook(TensorDict())

    def test_train_stops_early(self):
        rewards = [1.0, 2.0, 2.0, 2.0, 2.0]
        batches = [
            TensorDict({("next", "reward"): torch.tensor([reward])}, [1])
            for reward in rewards
        ]
        collector = MockingIterableCollector(batches=batches)
        trainer = Trainer(
            collector=collector,
            total_frames=100,
            frame_skip=1,
            optim_steps_per_batch=1,
            loss_module=MockingLossModule(),
            optimizer=None,
            progress_bar=False,
        )

        trainer.register_op("pre_steps_log", LogScalar(REWARD_KEY, "r_training"))
        EarlyStopping(monitor="r_training", patience=1, wait_for=0).register(trainer)

        trainer.train()
        assert trainer.collected_frames < trainer.total_frames
        assert trainer._stop_training
        assert collector.shutdown_calls == 1


class _GRPORegressionLoss(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, batch):
        prediction = self.model(batch["input"])
        loss = nn.functional.mse_loss(prediction, batch["target"])
        return TensorDict(
            {
                "loss_objective": loss,
                "kl_to_ref": loss.new_tensor(0.25),
                "kl_to_inference": loss.new_tensor(0.5),
            },
            [],
        )


class _RecordingLogger:
    def __init__(self):
        self.records = {}

    def log_scalar(self, name, value, step):
        if isinstance(value, torch.Tensor):
            value = value.item()
        self.records.setdefault(name, []).append((step, value))

    def log_metrics(self, metrics, step=None, **kwargs):
        for name, value in metrics.items():
            self.log_scalar(name, value, step)
        return metrics

    def with_prefix(self, prefix):
        return PrefixLogger(self, prefix)


class TestOnPolicyTelemetry:
    @staticmethod
    def _make_trainer(
        *,
        telemetry="standard",
        collector=None,
        log_rewards=True,
        replay_buffer=None,
        async_collection=False,
    ):
        torch.manual_seed(0)
        actor = ProbabilisticTensorDictSequential(
            TensorDictModule(
                nn.Sequential(nn.Linear(3, 8), NormalParamExtractor()),
                in_keys=["observation"],
                out_keys=["loc", "scale"],
            ),
            ProbabilisticTensorDictModule(
                in_keys=["loc", "scale"],
                out_keys=["action"],
                distribution_class=TanhNormal,
                return_log_prob=True,
            ),
        )
        critic = TensorDictModule(
            nn.Linear(3, 1), in_keys=["observation"], out_keys=["state_value"]
        )
        loss_module = ClipPPOLoss(actor, critic, entropy_bonus=False)
        logger = _RecordingLogger()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            trainer = PPOTrainer(
                collector=collector or MockingCollector(),
                total_frames=8,
                frame_skip=1,
                optim_steps_per_batch=1,
                loss_module=loss_module,
                optimizer=torch.optim.SGD(loss_module.parameters(), lr=0.1),
                logger=logger,
                replay_buffer=replay_buffer,
                async_collection=async_collection,
                num_epochs=1,
                add_gae=False,
                progress_bar=False,
                log_interval=0,
                log_rewards=log_rewards,
                log_actions=False,
                done_key=("agents", "done"),
                terminated_key=("agents", "terminated"),
                reward_key=("agents", "reward"),
                episode_reward_key=("agents", "reward"),
                telemetry=telemetry,
            )
        return trainer, loss_module, logger

    @staticmethod
    def _batch(loss_module):
        done = torch.zeros(8, 1, dtype=torch.bool)
        done[[3, 7]] = True
        terminated = torch.zeros_like(done)
        terminated[3] = True
        truncated = torch.zeros_like(done)
        truncated[7] = True
        is_init = torch.zeros_like(done)
        is_init[[0, 4]] = True
        return TensorDict(
            {
                "observation": torch.randn(8, 3),
                "action": torch.rand(8, 4) * 1.8 - 0.9,
                loss_module.tensor_keys.sample_log_prob: torch.randn(8),
                "advantage": torch.randn(8, 1),
                "value_target": torch.randn(8, 1),
                "is_init": is_init,
                ("collector", "traj_ids"): torch.zeros(8, dtype=torch.long),
                ("next", "agents", "reward"): torch.arange(1.0, 9.0).view(8, 1),
                ("next", "agents", "done"): done,
                ("next", "agents", "terminated"): terminated,
                ("next", "agents", "truncated"): truncated,
            },
            [8],
        )

    def test_standard_telemetry_for_finite_ppo_update_with_nested_keys(self):
        trainer, loss_module, logger = self._make_trainer()
        trainer.optimizer.add_param_group(
            {"params": [nn.Parameter(torch.zeros(()))], "lr": 0.2}
        )
        batch = self._batch(loss_module)

        trainer._setup_hook()
        trainer.collected_frames = batch.numel()
        trainer._pre_steps_log_hook(batch)
        trainer.optim_steps(batch)

        expected = {
            "training/frames/collected",
            "training/frames/batch",
            "training/episodes/completed",
            "training/terminals/done_rate",
            "training/terminals/terminated_rate",
            "training/terminals/truncated_rate",
            "training/rewards/min",
            "training/rewards/mean",
            "training/rewards/std",
            "training/rewards/max",
            "training/episodes/return/mean",
            "training/episodes/length/mean",
            "training/optimizer/learning_rate",
            "training/optimizer/learning_rate/group_0",
            "training/optimizer/learning_rate/group_1",
            "training/optimizer/gradient_norm",
            "training/throughput/collection_frames_per_second",
            "training/throughput/optimizer_updates_per_second",
        }
        assert expected <= logger.records.keys()
        assert not {
            "done_percentage",
            "r_training",
            "r_training_std",
            "r_max",
            "r_total",
        }.intersection(logger.records)
        for name in expected:
            assert torch.isfinite(torch.as_tensor(logger.records[name][-1][1]))
        assert logger.records["training/episodes/completed"][-1][1] == 2
        assert logger.records["training/episodes/return/mean"][-1][1] == 18.0
        assert logger.records["training/episodes/length/mean"][-1][1] == 4.0
        assert logger.records["training/rewards/mean"][-1][1] == 4.5
        assert logger.records["training/optimizer/learning_rate"][-1][1] == 0.1
        assert logger.records["training/optimizer/learning_rate/group_1"][-1][1] == 0.2

    @pytest.mark.parametrize("log_rewards", [False, True])
    def test_async_rewards_from_masked_replay_sample(self, log_rewards):
        replay_buffer = TensorDictReplayBuffer(
            storage=LazyTensorStorage(8),
            sampler=SamplerWithoutReplacement(),
            batch_size=8,
        )
        trainer, loss_module, logger = self._make_trainer(
            async_collection=True,
            replay_buffer=replay_buffer,
            log_rewards=log_rewards,
        )
        batch = self._batch(loss_module)
        batch["collector", "mask"] = torch.arange(8) < 4
        batch["next", "agents", "reward"][4:] = 999
        replay_buffer.extend(batch)

        trainer._setup_hook()
        trainer.collected_frames = batch.numel()
        trainer._pre_steps_log_hook(None)
        trainer.optim_steps(None)

        rewards = {
            key: values[-1][1]
            for key, values in logger.records.items()
            if key.startswith("training/rewards/")
        }
        assert rewards == (
            {
                "training/rewards/min": 1.0,
                "training/rewards/mean": 2.5,
                "training/rewards/std": pytest.approx(1.25**0.5),
                "training/rewards/max": 4.0,
            }
            if log_rewards
            else {}
        )
        assert not {
            "done_percentage",
            "r_training",
            "r_training_std",
            "r_max",
            "r_total",
        }.intersection(logger.records)
        assert not any(
            key.startswith(("training/episodes/", "training/terminals/"))
            for key in logger.records
        )

    @pytest.mark.parametrize("log_rewards", [False, True])
    def test_minimal_avoids_standard_collection_work(self, log_rewards):
        class FailingStatsCollector(MockingCollector):
            def stats(self):
                raise AssertionError("minimal telemetry must not query stats")

        trainer, loss_module, logger = self._make_trainer(
            telemetry="minimal",
            collector=FailingStatsCollector(),
            log_rewards=log_rewards,
        )
        batch = self._batch(loss_module).exclude(
            ("collector", "traj_ids"),
            ("next", "agents", "terminated"),
            ("next", "agents", "truncated"),
        )
        trainer.collected_frames = batch.numel()
        trainer._pre_steps_log_hook(batch)

        expected = {"done_percentage"}
        if log_rewards:
            expected.update({"r_training", "r_training_std", "r_max", "r_total"})
            assert logger.records["r_training"][-1][1] == 4.5
        assert logger.records.keys() == expected
        assert not hasattr(trainer, "_standard_telemetry")
        assert not any(key.startswith("training/") for key in trainer._log_dict)

    def test_standard_logs_runtime_stats_and_omits_unavailable_batch_metrics(self):
        class StatsCollector(MockingCollector):
            def stats(self):
                return {"frames": 4}

        replay_buffer = TensorDictReplayBuffer(
            storage=LazyTensorStorage(16),
            sampler=SamplerWithoutReplacement(),
        )
        replay_buffer.extend(TensorDict({"value": torch.ones(4, 1)}, [4]))
        trainer, loss_module, logger = self._make_trainer(
            collector=StatsCollector(),
            log_rewards=False,
            replay_buffer=replay_buffer,
        )
        batch = self._batch(loss_module).exclude(
            ("collector", "traj_ids"),
            ("next", "agents", "reward"),
            ("next", "agents", "terminated"),
            ("next", "agents", "truncated"),
        )
        trainer.collected_frames = batch.numel()
        trainer._pre_steps_log_hook(batch)

        assert "training/collector/frames" in logger.records
        assert logger.records["training/replay/size"][-1][1] == 4
        assert logger.records["training/replay/capacity"][-1][1] == 16
        assert not any("rewards/" in key for key in logger.records)
        assert not any("episodes/return" in key for key in logger.records)


class _CountingWeightSender:
    def __init__(self):
        self.update_calls = 0

    def update_weights(self):
        self.update_calls += 1


def _make_grpo_batch(reward_offset=0.0):
    return TensorDict(
        {
            "input": torch.tensor([[1.0], [2.0]]),
            "target": torch.tensor([[2.0], [4.0]]),
            ("next", "reward"): torch.tensor(
                [1.0 + reward_offset, 3.0 + reward_offset]
            ),
        },
        [2],
    )


class _BufferWritingCollector:
    """Mimics an LLM collector created with a replay_buffer: it writes each
    collected batch to the buffer directly and yields None."""

    def __init__(self, batches, replay_buffer):
        self._batches = batches
        self.replay_buffer = replay_buffer
        self.init_random_frames = 0
        self.shutdown_calls = 0

    def __iter__(self):
        for batch in self._batches:
            self.replay_buffer.extend(batch)
            yield None

    def shutdown(self):
        self.shutdown_calls += 1


class TestGRPOTrainer:
    def test_train_updates_policy_syncs_weights_and_logs_metrics(self):
        model = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(model.weight)
        initial_weight = model.weight.detach().clone()
        collector = MockingIterableCollector(
            [_make_grpo_batch(reward_offset=float(i)) for i in range(4)]
        )
        collector.init_random_frames = 0
        logger = _RecordingLogger()
        sender = _CountingWeightSender()

        with pytest.warns(UserWarning, match="experimental"):
            trainer = GRPOTrainer(
                collector=collector,
                total_frames=8,
                frame_skip=1,
                optim_steps_per_batch=1,
                loss_module=_GRPORegressionLoss(model),
                optimizer=torch.optim.SGD(model.parameters(), lr=0.05),
                weight_sync_sender=sender,
                gradient_accumulation_steps=2,
                logger=logger,
                log_interval=0,
                progress_bar=False,
            )

        trainer.train()

        assert not torch.equal(model.weight, initial_weight)
        # Sync mode pushes weights once per collected batch.
        assert sender.update_calls == 4
        assert collector.shutdown_calls == 1
        assert logger.records["reward_mean"] == [
            (2, 2.0),
            (4, 3.0),
            (6, 4.0),
            (8, 5.0),
        ]
        assert logger.records["kl_to_ref"][-1] == (8, pytest.approx(0.25))
        assert logger.records["kl_to_inference"][-1] == (8, pytest.approx(0.5))

    def test_update_weights_optim_step_cadence(self):
        # UpdateWeights with interval_unit="optim_steps" fires at the
        # post_optim stage every `update_weights_interval` optimizer steps,
        # discounting gradient-accumulation micro-steps.
        model = nn.Linear(1, 1, bias=False)
        stepper = MixedPrecisionOptimizationStepper(
            torch.optim.SGD(model.parameters(), lr=0.05),
            gradient_accumulation_steps=2,
        )
        collector = MockingIterableCollector([_make_grpo_batch() for _ in range(4)])
        collector.init_random_frames = 0
        sender = _CountingWeightSender()
        trainer = Trainer(
            collector=collector,
            total_frames=8,
            frame_skip=1,
            optim_steps_per_batch=1,
            loss_module=_GRPORegressionLoss(model),
            optimization_stepper=stepper,
            progress_bar=False,
        )
        UpdateWeights(
            update_weights_interval=2,
            trainer=trainer,
            sender=sender,
            interval_unit="optim_steps",
        ).register(trainer)

        trainer.train()

        # 4 micro-steps with accumulation 2 -> 2 optimizer steps -> 1 push.
        assert stepper.optimizer_step_count == 2
        assert sender.update_calls == 1

    @pytest.mark.parametrize(
        "micro_steps, expected_loss, expected_norm, expected_weight",
        [(2, 10.0, 10.0, 0.05), (4, 9.753125, 9.875, 0.1)],
    )
    def test_gradient_accumulation_within_a_batch(
        self, micro_steps, expected_loss, expected_norm, expected_weight
    ):
        # Every second micro-step steps the optimizer and reports grad_norm; the
        # others don't report it. Four micro-steps report two different norms
        # (10 and 9.75), so they also check that each key is averaged over the
        # steps that reported it.
        model = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(model.weight)
        collector = MockingIterableCollector([_make_grpo_batch()])
        collector.init_random_frames = 0
        with pytest.warns(UserWarning, match="experimental"):
            trainer = GRPOTrainer(
                collector=collector,
                total_frames=2,
                frame_skip=1,
                optim_steps_per_batch=micro_steps,
                loss_module=_GRPORegressionLoss(model),
                optimizer=torch.optim.SGD(model.parameters(), lr=0.05),
                gradient_accumulation_steps=2,
                progress_bar=False,
            )
        reported = {}

        def capture(optim_steps, average_losses):
            reported.update(average_losses.to_dict())

        trainer.register_op("post_optim_complete_log", capture)

        trainer.train()

        assert trainer.optimization_stepper.optimizer_step_count == micro_steps // 2
        assert reported["loss_objective"] == pytest.approx(expected_loss)
        assert reported["grad_norm"] == pytest.approx(expected_norm)
        assert model.weight.item() == pytest.approx(expected_weight)

    def test_buffer_writing_collector_trains_from_replay_buffer(self):
        # LLM collectors created with a replay_buffer write to it directly and
        # yield None; the trainer must sample from the buffer and track frames
        # via its write count.
        model = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(model.weight)
        initial_weight = model.weight.detach().clone()
        replay_buffer = TensorDictReplayBuffer(
            storage=LazyTensorStorage(100),
            sampler=SamplerWithoutReplacement(),
            batch_size=2,
        )
        collector = _BufferWritingCollector(
            [_make_grpo_batch(reward_offset=float(i)) for i in range(4)],
            replay_buffer,
        )
        logger = _RecordingLogger()

        with pytest.warns(UserWarning, match="experimental"):
            trainer = GRPOTrainer(
                collector=collector,
                total_frames=8,
                frame_skip=1,
                optim_steps_per_batch=None,
                loss_module=_GRPORegressionLoss(model),
                optimizer=torch.optim.SGD(model.parameters(), lr=0.05),
                replay_buffer=replay_buffer,
                logger=logger,
                log_interval=0,
                progress_bar=False,
            )

        trainer.train()

        assert not torch.equal(model.weight, initial_weight)
        assert collector.shutdown_calls == 1
        assert trainer.collected_frames == 8
        # Rewards are logged from the optimization sub-batches, at the
        # write-count steps of each collection iteration.
        assert [step for step, _ in logger.records["reward_mean"]] == [2, 4, 6, 8]

    def test_gradient_accumulation_matches_a_full_batch_update(self):
        accumulated_model = nn.Linear(1, 1, bias=False)
        full_batch_model = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(accumulated_model.weight)
        full_batch_model.load_state_dict(accumulated_model.state_dict())

        accumulated_stepper = MixedPrecisionOptimizationStepper(
            torch.optim.SGD(accumulated_model.parameters(), lr=0.1),
            gradient_accumulation_steps=2,
        )
        accumulated_trainer = Trainer(
            collector=MockingCollector(),
            total_frames=2,
            frame_skip=1,
            optim_steps_per_batch=1,
            loss_module=_GRPORegressionLoss(accumulated_model),
            optimization_stepper=accumulated_stepper,
            progress_bar=False,
        )
        full_batch_stepper = MixedPrecisionOptimizationStepper(
            torch.optim.SGD(full_batch_model.parameters(), lr=0.1)
        )
        full_batch_trainer = Trainer(
            collector=MockingCollector(),
            total_frames=2,
            frame_skip=1,
            optim_steps_per_batch=1,
            loss_module=_GRPORegressionLoss(full_batch_model),
            optimization_stepper=full_batch_stepper,
            progress_bar=False,
        )
        batch = _make_grpo_batch()
        micro_batches = batch.unbind(0)
        initial_weight = accumulated_model.weight.detach().clone()

        accumulated_stepper.step(accumulated_trainer, micro_batches[0])
        assert torch.equal(accumulated_model.weight, initial_weight)

        accumulated_stepper.step(accumulated_trainer, micro_batches[1])
        full_batch_stepper.step(full_batch_trainer, batch)

        torch.testing.assert_close(
            accumulated_model.weight,
            full_batch_model.weight,
        )

    def test_nonfinite_loss_skips_the_accumulation_window(self):
        model = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(model.weight)
        initial_weight = model.weight.detach().clone()
        stepper = MixedPrecisionOptimizationStepper(
            torch.optim.SGD(model.parameters(), lr=0.1),
            gradient_accumulation_steps=2,
        )
        trainer = Trainer(
            collector=MockingCollector(),
            total_frames=2,
            frame_skip=1,
            optim_steps_per_batch=1,
            loss_module=_GRPORegressionLoss(model),
            optimization_stepper=stepper,
            progress_bar=False,
        )
        batch = _make_grpo_batch()

        stepper.step(trainer, batch)
        bad_batch = batch.clone()
        bad_batch["target"] = bad_batch["target"] * float("inf")
        stepper.step(trainer, bad_batch)

        # The non-finite micro-batch drops the accumulated gradients and
        # restarts the accumulation window: no optimizer step has happened.
        assert stepper.optimizer_step_count == 0
        assert stepper._skipped_nonfinite_steps == 1
        assert torch.equal(model.weight, initial_weight)
        assert all(p.grad is None for p in model.parameters())

    def test_nonfinite_grad_norm_skips_the_optimizer_step(self):
        model = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(model.weight)
        initial_weight = model.weight.detach().clone()
        model.weight.register_hook(lambda grad: grad * float("inf"))
        stepper = MixedPrecisionOptimizationStepper(
            torch.optim.SGD(model.parameters(), lr=0.1),
        )
        trainer = Trainer(
            collector=MockingCollector(),
            total_frames=1,
            frame_skip=1,
            optim_steps_per_batch=1,
            loss_module=_GRPORegressionLoss(model),
            optimization_stepper=stepper,
            progress_bar=False,
        )

        metrics = stepper.step(trainer, _make_grpo_batch())

        assert stepper.optimizer_step_count == 0
        assert stepper._skipped_nonfinite_steps == 1
        assert torch.equal(model.weight, initial_weight)
        assert metrics["grad_norm"] == 0.0

    @pytest.mark.parametrize("gradient_accumulation_steps", [0, -1])
    def test_rejects_invalid_gradient_accumulation(self, gradient_accumulation_steps):
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        with pytest.raises(ValueError, match="must be >= 1"):
            MixedPrecisionOptimizationStepper(
                optimizer,
                gradient_accumulation_steps=gradient_accumulation_steps,
            )

    def test_rejects_loss_outputs_without_an_optimization_objective(self):
        model = nn.Linear(1, 1)
        stepper = MixedPrecisionOptimizationStepper(
            torch.optim.SGD(model.parameters(), lr=0.1)
        )
        trainer = Trainer(
            collector=MockingCollector(),
            total_frames=1,
            frame_skip=1,
            optim_steps_per_batch=1,
            loss_module=nn.Identity(),
            optimization_stepper=stepper,
            progress_bar=False,
        )

        with pytest.raises(RuntimeError, match="no 'loss_\\*' keys"):
            stepper.step(trainer, _make_grpo_batch())


def _make_tdmpc2_loss_for_stepper():
    from hydra.utils import instantiate

    from torchrl.trainers.algorithms.configs import (
        TdMpc2PolicyPriorConfig,
        TdMpc2QEnsembleConfig,
        TdMpc2WorldModelConfig,
    )

    world_model = instantiate(
        TdMpc2WorldModelConfig(
            observation_dim=5,
            action_dim=2,
            latent_dim=8,
            encoder_dim=12,
            mlp_dim=16,
            simnorm_dim=4,
            num_bins=5,
        )
    )
    policy_prior = instantiate(
        TdMpc2PolicyPriorConfig(latent_dim=8, action_dim=2, mlp_dim=16)
    )
    q_ensemble = instantiate(
        TdMpc2QEnsembleConfig(
            latent_dim=8,
            action_dim=2,
            mlp_dim=16,
            num_q=2,
            num_bins=5,
            dropout=0.0,
        )
    )
    return TdMpc2Loss(world_model, policy_prior, q_ensemble, horizon=3)


@pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
class TestTdMpc2OptimizationStepper:
    def test_step(self):
        loss = _make_tdmpc2_loss_for_stepper()
        optimizer_model = torch.optim.Adam(
            [*loss.world_model.parameters(), *loss.q_ensemble.q_params.parameters()],
            lr=1e-3,
        )
        optimizer_actor = torch.optim.Adam(loss.policy_prior.parameters(), lr=1e-3)
        stepper = TdMpc2OptimizationStepper(
            loss,
            optimizer_model,
            optimizer_actor,
            target_tau=0.5,
        )
        batch_size = [2, loss.horizon]
        sample = TensorDict(
            {
                "observation": torch.randn(*batch_size, 5),
                "action": torch.randn(*batch_size, 2).tanh(),
                ("next", "observation"): torch.randn(*batch_size, 5),
                ("next", "reward"): torch.randn(*batch_size, 1),
                ("next", "terminated"): torch.zeros(*batch_size, 1),
            },
            batch_size=batch_size,
        )

        world_model_before = [
            parameter.detach().clone() for parameter in loss.world_model.parameters()
        ]
        q_before = [
            parameter.detach().clone()
            for parameter in loss.q_ensemble.q_params.parameters()
        ]
        actor_before = [
            parameter.detach().clone() for parameter in loss.policy_prior.parameters()
        ]
        target_before = [
            parameter.detach().clone()
            for parameter in loss.q_ensemble.target_q_params.parameters()
        ]
        trainer = Namespace(
            loss_module=loss,
            process_group=None,
            target_net_updater=None,
            clip_grad_norm=True,
            clip_norm=20.0,
        )
        loss.eval()
        metrics = stepper.step(trainer, sample)

        assert stepper.update_count == 1
        assert not loss.training
        assert metrics["pi_entropy"].ndim == 0
        assert metrics["pi_scaled_entropy"].ndim == 0
        assert any(
            not torch.equal(before, after)
            for before, after in zip(world_model_before, loss.world_model.parameters())
        )
        assert any(
            not torch.equal(before, after)
            for before, after in zip(q_before, loss.q_ensemble.q_params.parameters())
        )
        assert any(
            not torch.equal(before, after)
            for before, after in zip(actor_before, loss.policy_prior.parameters())
        )
        for before, target, online in zip(
            target_before,
            loss.q_ensemble.target_q_params.parameters(),
            loss.q_ensemble.q_params.parameters(),
        ):
            torch.testing.assert_close(target, before.lerp(online, 0.5))
        torch.testing.assert_close(
            metrics["loss_model"],
            metrics["loss_consistency"]
            + metrics["loss_reward"]
            + metrics["loss_value"],
        )


_TDMPC2_OBSERVATION_DIM = 5
_TDMPC2_ACTION_DIM = 2
_TDMPC2_LATENT_DIM = 8
_TDMPC2_HORIZON = 3


class _TdMpc2Collector:
    total_frames = 100
    init_random_frames = 0

    def update_policy_weights_(self, weights=None):
        del weights

    def set_seed(self, seed, **kwargs):
        return seed

    def shutdown(self):
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict):
        del state_dict


class _TdMpc2BatchCollector(_TdMpc2Collector):
    init_random_frames = 32

    def __init__(self, batches):
        self.batches = batches
        self.shutdown_called = False

    def __iter__(self):
        return iter(self.batches)

    def shutdown(self):
        self.shutdown_called = True


class _TdMpc2FactoryCollector(_TdMpc2Collector):
    def __init__(self, policy, total_frames=100, auto_register_policy_transforms=False):
        self.policy = policy
        self.total_frames = total_frames
        self.auto_register_policy_transforms = auto_register_policy_transforms


def _tdmpc2_make_factory_collector(*, policy, total_frames=100, **kwargs):
    return _TdMpc2FactoryCollector(policy, total_frames=total_frames, **kwargs)


def _tdmpc2_make_loss():
    from hydra.utils import instantiate

    from torchrl.trainers.algorithms.configs import (
        TdMpc2PolicyPriorConfig,
        TdMpc2QEnsembleConfig,
        TdMpc2WorldModelConfig,
    )

    world_model = instantiate(
        TdMpc2WorldModelConfig(
            observation_dim=_TDMPC2_OBSERVATION_DIM,
            action_dim=_TDMPC2_ACTION_DIM,
            latent_dim=_TDMPC2_LATENT_DIM,
            encoder_dim=12,
            mlp_dim=16,
            simnorm_dim=4,
            num_bins=5,
        )
    )
    policy_prior = instantiate(
        TdMpc2PolicyPriorConfig(
            latent_dim=_TDMPC2_LATENT_DIM,
            action_dim=_TDMPC2_ACTION_DIM,
            mlp_dim=16,
        )
    )
    q_ensemble = instantiate(
        TdMpc2QEnsembleConfig(
            latent_dim=_TDMPC2_LATENT_DIM,
            action_dim=_TDMPC2_ACTION_DIM,
            mlp_dim=16,
            num_q=2,
            num_bins=5,
            dropout=0.0,
        )
    )
    return TdMpc2Loss(
        world_model,
        policy_prior,
        q_ensemble,
        horizon=_TDMPC2_HORIZON,
        discount=0.97,
        rho=0.5,
    )


def _tdmpc2_make_planner(loss):
    return TdMpc2Planner(
        loss.world_model,
        loss.policy_prior,
        loss.q_ensemble,
        horizon=loss.horizon,
        discount=loss.discount.item(),
        num_samples=4,
        num_elites=2,
        num_pi_trajs=1,
        iterations=1,
    )


def _tdmpc2_make_raw_batch(num_episodes=4):
    num_items = num_episodes * _TDMPC2_HORIZON
    terminated = torch.zeros(num_items, dtype=torch.bool)
    terminated[_TDMPC2_HORIZON - 1 :: _TDMPC2_HORIZON] = True
    truncated = torch.zeros_like(terminated)
    return TensorDict(
        {
            "observation": torch.randn(num_items, _TDMPC2_OBSERVATION_DIM),
            "action": torch.randn(num_items, _TDMPC2_ACTION_DIM),
            ("next", "observation"): torch.randn(num_items, _TDMPC2_OBSERVATION_DIM),
            ("next", "reward"): torch.randn(num_items, 1),
            ("next", "terminated"): terminated.unsqueeze(-1),
            ("next", "truncated"): truncated.unsqueeze(-1),
            ("next", "done"): terminated.unsqueeze(-1),
            "episode": torch.arange(num_episodes).repeat_interleave(_TDMPC2_HORIZON),
        },
        batch_size=[num_items],
    )


def _tdmpc2_make_replay_buffer(num_episodes=4, batch_size=2, strict_length=True):
    from torchrl.data import LazyTensorStorage, ReplayBuffer, SliceSampler

    return ReplayBuffer(
        storage=LazyTensorStorage(num_episodes * _TDMPC2_HORIZON),
        sampler=SliceSampler(
            slice_len=_TDMPC2_HORIZON,
            output_layout="batch_time",
            end_key=("next", "done"),
            truncated_key=("next", "truncated"),
            strict_length=strict_length,
            init_key=None,
        ),
        batch_size=batch_size * _TDMPC2_HORIZON,
    )


@pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
class TestTdMpc2Trainer:
    def test_replay_optimization(self):
        loss = _tdmpc2_make_loss()
        replay_buffer = _tdmpc2_make_replay_buffer()
        trainer = TdMpc2Trainer(
            collector=_TdMpc2Collector(),
            total_frames=100,
            loss_module=loss,
            planner=_tdmpc2_make_planner(loss),
            optimizer_model=torch.optim.SGD(
                [
                    *loss.world_model.parameters(),
                    *loss.q_ensemble.q_params.parameters(),
                ],
                lr=1e-3,
            ),
            optimizer_actor=torch.optim.SGD(loss.policy_prior.parameters(), lr=1e-3),
            replay_buffer=replay_buffer,
            batch_size=2,
            progress_bar=False,
        )

        batch = _tdmpc2_make_raw_batch()
        trainer._process_batch_hook(batch)
        trainer.optim_steps(batch)

        assert trainer.optimization_stepper.update_count == 1
        assert trainer._tdmpc2_replay_buffer is not None
        sampled = trainer._tdmpc2_replay_buffer.replay_buffer.sample()
        assert sampled.batch_size == torch.Size([2, _TDMPC2_HORIZON])
        assert torch.isfinite(sampled["next", "reward"]).all()

    def test_seed_schedule(self):
        loss = _tdmpc2_make_loss()
        batches = []
        for index in range(3):
            batch = _tdmpc2_make_raw_batch()
            batch["episode"] += index * 4
            batch.set(
                ("collector", "mask"),
                torch.ones(batch.batch_size[0], dtype=torch.bool),
            )
            batches.append(batch)
        collector = _TdMpc2BatchCollector(batches)
        trainer = TdMpc2Trainer(
            collector=collector,
            total_frames=36,
            loss_module=loss,
            planner=_tdmpc2_make_planner(loss),
            optimizer_model=torch.optim.SGD(
                [
                    *loss.world_model.parameters(),
                    *loss.q_ensemble.q_params.parameters(),
                ],
                lr=1e-3,
            ),
            optimizer_actor=torch.optim.SGD(loss.policy_prior.parameters(), lr=1e-3),
            replay_buffer=_tdmpc2_make_replay_buffer(num_episodes=12),
            batch_size=2,
            seed_pretrain_steps=3,
            progress_bar=False,
        )

        trainer.train()

        assert trainer.collected_frames == 36
        assert trainer._optim_count == 3
        assert trainer.optimization_stepper.update_count == 3
        assert trainer.collector.shutdown_called

    def test_checkpoint_roundtrip(self, tmp_path):
        path = tmp_path / "tdmpc2-checkpoint"
        source_loss = _tdmpc2_make_loss()
        source = TdMpc2Trainer(
            collector=_TdMpc2Collector(),
            total_frames=100,
            loss_module=source_loss,
            planner=_tdmpc2_make_planner(source_loss),
            optimizer_model=torch.optim.Adam(
                [
                    *source_loss.world_model.parameters(),
                    *source_loss.q_ensemble.q_params.parameters(),
                ],
                lr=1e-3,
            ),
            optimizer_actor=torch.optim.Adam(
                source_loss.policy_prior.parameters(), lr=1e-3
            ),
            replay_buffer=_tdmpc2_make_replay_buffer(),
            batch_size=2,
            progress_bar=False,
            seed_pretrain_steps=3,
            checkpoint=Checkpoint(format="directory"),
            save_trainer_file=path,
        )
        batch = _tdmpc2_make_raw_batch()
        source._process_batch_hook(batch)
        source.collected_frames = 4
        source.optim_steps(batch)
        source.collected_frames = 7
        source.save_trainer(force_save=True)

        restored_loss = _tdmpc2_make_loss()
        restored = TdMpc2Trainer(
            collector=_TdMpc2Collector(),
            total_frames=100,
            loss_module=restored_loss,
            planner=_tdmpc2_make_planner(restored_loss),
            optimizer_model=torch.optim.Adam(
                [
                    *restored_loss.world_model.parameters(),
                    *restored_loss.q_ensemble.q_params.parameters(),
                ],
                lr=1e-3,
            ),
            optimizer_actor=torch.optim.Adam(
                restored_loss.policy_prior.parameters(), lr=1e-3
            ),
            replay_buffer=_tdmpc2_make_replay_buffer(),
            batch_size=2,
            progress_bar=False,
            seed_pretrain_steps=3,
            checkpoint=Checkpoint(),
        )
        restored.load_from_file(path)

        assert restored.collected_frames == 7
        assert restored._optim_count == source._optim_count == 3
        assert restored.optimization_stepper.update_count == 3
        assert not restored._seed_pretraining_pending()
        assert len(restored._tdmpc2_replay_buffer.replay_buffer) == len(
            source._tdmpc2_replay_buffer.replay_buffer
        )
        for parameter, restored_parameter in zip(
            source.loss_module.parameters(), restored.loss_module.parameters()
        ):
            torch.testing.assert_close(parameter, restored_parameter)

        torch.manual_seed(2718)
        source.optim_steps(batch)
        torch.manual_seed(2718)
        restored.optim_steps(batch)

        assert (
            restored.optimization_stepper.update_count
            == source.optimization_stepper.update_count
        )
        assert restored._optim_count == source._optim_count
        torch.testing.assert_close(
            source.loss_module.state_dict(),
            restored.loss_module.state_dict(),
            atol=1e-6,
            rtol=1e-6,
        )
        torch.testing.assert_close(
            source.optimization_stepper.state_dict(),
            restored.optimization_stepper.state_dict(),
            atol=1e-6,
            rtol=1e-6,
        )

    @pytest.mark.parametrize("with_collector_mask", [False, True])
    def test_timeout_flags(self, with_collector_mask):
        loss = _tdmpc2_make_loss()
        replay_buffer = _tdmpc2_make_replay_buffer(num_episodes=1, batch_size=1)
        trainer = TdMpc2Trainer(
            collector=_TdMpc2Collector(),
            total_frames=100,
            loss_module=loss,
            planner=_tdmpc2_make_planner(loss),
            optimizer_model=torch.optim.SGD(
                [
                    *loss.world_model.parameters(),
                    *loss.q_ensemble.q_params.parameters(),
                ],
                lr=1e-3,
            ),
            optimizer_actor=torch.optim.SGD(loss.policy_prior.parameters(), lr=1e-3),
            replay_buffer=replay_buffer,
            batch_size=1,
            progress_bar=False,
        )
        truncated = torch.zeros(_TDMPC2_HORIZON, 1, dtype=torch.bool)
        truncated[-1] = True
        batch = TensorDict(
            {
                "observation": torch.randn(_TDMPC2_HORIZON, 1, _TDMPC2_OBSERVATION_DIM),
                "action": torch.randn(_TDMPC2_HORIZON, 1, _TDMPC2_ACTION_DIM),
                "episode": torch.zeros(_TDMPC2_HORIZON, 1, dtype=torch.long),
                ("next", "observation"): torch.randn(
                    _TDMPC2_HORIZON, 1, _TDMPC2_OBSERVATION_DIM
                ),
                ("next", "reward"): torch.randn(_TDMPC2_HORIZON, 1, 1),
                ("next", "terminated"): torch.zeros(
                    _TDMPC2_HORIZON, 1, 1, dtype=torch.bool
                ),
                ("next", "truncated"): truncated,
                ("next", "done"): truncated,
            },
            batch_size=[_TDMPC2_HORIZON, 1],
        )
        if with_collector_mask:
            batch.set(
                ("collector", "mask"),
                torch.ones(_TDMPC2_HORIZON, 1, dtype=torch.bool),
            )

        trainer._process_batch_hook(batch)
        sample = replay_buffer.sample()

        assert sample.batch_size == torch.Size([1, _TDMPC2_HORIZON])
        assert not sample["next", "truncated"][..., :-1].any()
        assert sample["next", "truncated"][..., -1].all()
        assert not sample["next", "terminated"][..., -1].any()
        assert sample["next", "done"][..., -1].all()

    @pytest.mark.parametrize(
        "sampler_kwargs, error",
        [
            ({"slice_len": _TDMPC2_HORIZON - 1}, "slice_len"),
            ({"slice_len": _TDMPC2_HORIZON, "output_layout": "flat"}, "output_layout"),
            (
                {
                    "slice_len": _TDMPC2_HORIZON,
                    "strict_length": False,
                    "output_layout": "batch_time",
                },
                "strict_length",
            ),
            (
                {
                    "slice_len": _TDMPC2_HORIZON,
                    "strict_length": False,
                    "pad_output": True,
                    "output_layout": "batch_time",
                },
                "strict_length",
            ),
            ({"num_slices": 2, "output_layout": "batch_time"}, "slice_len"),
        ],
    )
    def test_replay_validation(self, sampler_kwargs, error):
        from torchrl.data import LazyTensorStorage, ReplayBuffer, SliceSampler

        loss = _tdmpc2_make_loss()
        replay_buffer = ReplayBuffer(
            storage=LazyTensorStorage(16),
            sampler=SliceSampler(
                end_key=("next", "done"),
                truncated_key=("next", "truncated"),
                init_key=None,
                **sampler_kwargs,
            ),
            batch_size=2 * _TDMPC2_HORIZON,
        )
        with pytest.raises((TypeError, ValueError), match=error):
            TdMpc2Trainer(
                collector=_TdMpc2Collector(),
                total_frames=100,
                loss_module=loss,
                planner=_tdmpc2_make_planner(loss),
                optimizer_model=torch.optim.SGD(
                    [
                        *loss.world_model.parameters(),
                        *loss.q_ensemble.q_params.parameters(),
                    ],
                    lr=1e-3,
                ),
                optimizer_actor=torch.optim.SGD(
                    loss.policy_prior.parameters(), lr=1e-3
                ),
                replay_buffer=replay_buffer,
                batch_size=2,
                progress_bar=False,
            )


def _feedback_ensemble(capacity: int = 16) -> ReplayBufferEnsemble:
    members = [
        TensorDictReplayBuffer(
            storage=LazyTensorStorage(capacity),
            writer=TensorDictRoundRobinWriter(track_generations=True),
        )
        for _ in range(2)
    ]
    return ReplayBufferEnsemble(
        *members, routing_key="route", routing_mode="mask", fractions=[0.5, 0.5]
    )


def _feedback_batch(reward, success, observation=None, terminated=None, truncated=None):
    n = len(reward)
    reward = torch.tensor(reward, dtype=torch.bool).unsqueeze(-1)
    terminated = (
        reward.clone() if terminated is None else torch.tensor(terminated).unsqueeze(-1)
    )
    truncated = (
        torch.zeros(n, 1, dtype=torch.bool)
        if truncated is None
        else torch.tensor(truncated).unsqueeze(-1)
    )
    data = TensorDict(
        {
            ("next", "observation"): observation
            if observation is not None
            else torch.arange(n, dtype=torch.float).unsqueeze(-1),
            ("next", "reward"): reward.float(),
            ("next", "done"): terminated | truncated,
            ("next", "terminated"): terminated,
            ("next", "truncated"): truncated,
            ("next", "success"): torch.tensor(success, dtype=torch.bool).unsqueeze(-1),
            ("next", "success_prob"): reward.float(),
        },
        [n],
    )
    return LabelProvenance()(data)


def _write(replay, data, copy):
    data = data.clone()
    data.set("intervention", torch.tensor(copy).unsqueeze(-1))
    hook = OfflineToOnlineReplayBufferHook(replay, offline_copy_key="intervention")
    return hook.extend(data)


def _stored(member, key):
    return member.storage.get(torch.arange(len(member))).get(key).reshape(-1).tolist()


class _ThresholdClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    def logits(self, observation):
        return self.scale * (observation[..., :1] - 2.5)

    def forward(self, observation):
        prob = torch.sigmoid(self.logits(observation))
        return prob, prob > 0.5


def _feedback_trainer(replay):
    loss = make_fql_loss()
    return OfflineToOnlineTrainer(
        loss_module=loss,
        optimizer=torch.optim.Adam(loss.parameters(), lr=1e-3),
        replay_buffer=replay,
        target_net_updater=SoftUpdate(loss, tau=0.1),
        offline_copy_key="intervention",
        enable_logging=False,
        progress_bar=False,
    )


def _collect(trainer, data, intervention=None):
    data = data.clone()
    if intervention is None:
        intervention = [False] * data.shape[0]
    data.set("intervention", torch.tensor(intervention).unsqueeze(-1))
    trainer.optim_steps(data, optim_steps_per_batch=0)


class TestRewardFeedback:
    def test_answers_keep_observations_from_the_checked_generation(self, monkeypatch):
        replay = _feedback_ensemble(capacity=1)
        batch = _write(
            replay,
            _feedback_batch([1], [0], observation=torch.tensor([[4.0]])),
            [False],
        )
        replacement = _feedback_batch([1], [1], observation=torch.tensor([[8.0]]))
        hook = RewardFeedbackHook(
            replay,
            TensorDictModule(
                nn.Identity(), in_keys=[("next", "observation")], out_keys=["score"]
            ),
            OracleAnswerer(),
            rate=1000.0,
        )
        member = replay[1]
        generations_of = member.writer.generations_of
        with ThreadPoolExecutor(max_workers=1) as executor:
            overwrites = []

            def overwrite_after_generation_read(index):
                generation = generations_of(index)
                if not overwrites:
                    overwrites.append(executor.submit(member.extend, replacement))
                    try:
                        overwrites[0].result(timeout=0.1)
                    except FuturesTimeoutError:
                        pass  # A consistent read holds the writer out until it finishes.
                return generation

            monkeypatch.setattr(
                member.writer, "generations_of", overwrite_after_generation_read
            )
            hook(batch)
            overwrites[0].result(timeout=10)

        assert hook.questions == 1
        assert hook.answers["observation"].tolist() == [[4.0]]
        assert hook.answers["label"].tolist() == [False]
        assert _stored(member, ("next", "observation")) == [8.0]
        assert _stored(member, ("next", "reward")) == [1.0]

    @pytest.mark.parametrize("write_back", [True, False])
    def test_answers_and_optional_writeback(self, write_back):
        replay = _feedback_ensemble()
        batch = _write(
            replay,
            _feedback_batch([1, 0, 1, 1], [0, 0, 1, 0]),
            [True, False, False, True],
        )
        hook = RewardFeedbackHook(
            replay,
            ClaimedPositives(),
            OracleAnswerer(),
            rate=750.0,
            write_back=write_back,
        )
        hook(batch)
        # More credit must not cause an answered transition to be queried again.
        hook(_write(replay, _feedback_batch([0, 0], [0, 0]), [False, False]))
        online, demo = replay[1], replay[0]
        rewards = (
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
            if write_back
            else [1.0, 0.0, 1.0, 1.0, 0.0, 0.0]
        )
        checked = [True, False, True, True, False, False] if write_back else [False] * 6
        truncated = (
            [True, False, False, True, False, False] if write_back else [False] * 6
        )
        assert _stored(online, ("next", "reward")) == rewards
        assert _stored(online, ("next", "truncated")) == truncated
        assert _stored(online, ("next", "done")) == [
            True,
            False,
            True,
            True,
            False,
            False,
        ]
        assert _stored(online, ("label", "checked")) == checked
        assert _stored(demo, ("next", "reward")) == [float(not write_back)] * 2
        assert _stored(demo, ("label", "checked")) == [write_back] * 2
        assert hook.questions == 3
        assert hook.corrected == hook.false_positives == 2
        assert sorted(hook.answers.get("label").tolist()) == [False, False, True]

    def test_restored_candidates_and_fractional_budget(self):
        replay = _feedback_ensemble()
        first = _write(replay, _feedback_batch([1, 0, 0], [0, 0, 0]), [False] * 3)
        hook = RewardFeedbackHook(
            replay, ClaimedPositives(), OracleAnswerer(), rate=250.0
        )
        hook(first)
        assert hook.questions == 0  # Three frames earn three quarters of a question.
        restored = RewardFeedbackHook(
            replay, ClaimedPositives(), OracleAnswerer(), rate=250.0
        )
        restored.load_state_dict(hook.state_dict())
        restored(_write(replay, _feedback_batch([0], [0]), [False]))
        assert restored.questions == 1
        assert _stored(replay[1], ("next", "reward")) == [0.0] * 4
        assert _stored(replay[1], ("label", "checked")) == [True, False, False, False]

    @pytest.mark.parametrize(
        "rule,expected",
        [
            (ClaimedPositives(), [4.0, 0.0, 1.0]),
            (ClaimedPositives(order="newest"), [0.25, 0.0, 1.0]),
            (TopConfidence(prob_key=("model", "prob")), [0.2, 0.8, 0.5]),
        ],
    )
    def test_query_rules_rank_candidates(self, rule, expected):
        data = TensorDict(
            {
                ("next", "reward"): torch.tensor([1.0, 0.0, 1.0]),
                "age": torch.tensor([3, 2, 0]),
                ("model", "prob"): torch.tensor([0.2, 0.8, 0.5]),
            },
            [3],
        )
        torch.testing.assert_close(
            rule(data)["score"], torch.tensor(expected), atol=2e-6, rtol=0
        )

    def test_reward_model_skips_records_overwritten_during_inference(self):
        replay = _feedback_ensemble(capacity=2)
        observation = torch.full((2, 1), 4.0)
        batch = _write(
            replay,
            _feedback_batch([0, 0], [1, 1], observation=observation),
            [False, False],
        )
        classifier = _ThresholdClassifier()
        model = RewardModelHook(
            classifier,
            replay,
            LabelProvenance(),
            labelled=TensorDict(
                observation=observation,
                label=torch.ones(2, dtype=torch.bool),
                batch_size=[2],
            ),
            steps=0,
            assumed_negatives=0,
        )
        replacement = _feedback_batch([0], [0], observation=torch.zeros(1, 1))
        with ThreadPoolExecutor(max_workers=1) as executor:

            def overwrite_during_inference(module, inputs):
                executor.submit(_write, replay, replacement, [False]).result(timeout=10)
                # Inference must retain the observations it was asked to classify.
                torch.testing.assert_close(inputs[0], observation)

            handle = classifier.register_forward_pre_hook(overwrite_during_inference)
            try:
                model(batch)
            finally:
                handle.remove()

        online = replay[1]
        assert _stored(online, ("next", "observation")) == [0.0, 4.0]
        assert _stored(online, ("next", "reward")) == [0.0, 1.0]
        assert _stored(online, ("next", "terminated")) == [False, True]
        assert _stored(online, ("label", "version")) == [0, 1]
        assert _stored(online, ("next", "success_prob"))[0] == 0.0
        assert model.relabelled == 1

    @pytest.mark.parametrize("shared", [False, True])
    def test_reward_model_preserves_answers_received_during_inference(self, shared):
        replay = _feedback_ensemble()
        for member_id in range(2):
            replay[member_id].share(shared)
        observation = torch.full((2, 1), 4.0)
        batch = _write(
            replay,
            _feedback_batch([1, 0], [0, 1], observation=observation),
            [True, False],
        )
        feedback = RewardFeedbackHook(
            replay, ClaimedPositives(), OracleAnswerer(), rate=1000.0
        )
        classifier = _ThresholdClassifier()
        model = RewardModelHook(
            classifier,
            replay,
            LabelProvenance(),
            labelled=TensorDict(
                observation=observation,
                label=torch.ones(2, dtype=torch.bool),
                batch_size=[2],
            ),
            steps=0,
        )
        with ThreadPoolExecutor(max_workers=1) as executor:

            def answer_during_inference(module, inputs):
                executor.submit(feedback, batch).result(timeout=10)
                assert _stored(replay[1], ("next", "reward")) == [0.0, 0.0]

            handle = classifier.register_forward_pre_hook(answer_during_inference)
            try:
                model(batch)
            finally:
                handle.remove()

        assert _stored(replay[1], ("next", "reward")) == [0.0, 1.0]
        assert _stored(replay[1], ("next", "terminated")) == [False, True]
        assert _stored(replay[1], ("label", "checked")) == [True, False]
        assert _stored(replay[1], ("label", "version")) == [0, 1]
        assert _stored(replay[0], ("next", "reward")) == [0.0]
        assert model.relabelled == 1

    @pytest.mark.parametrize("label", [False, True])
    def test_reward_model_learns_from_single_class_answers(self, label):
        replay = _feedback_ensemble()
        observation = torch.full((4, 1), 0.0 if label else 4.0)
        batch = _write(
            replay,
            _feedback_batch([not label] * 4, [label] * 4, observation=observation),
            [False] * 4,
        )
        classifier = _ThresholdClassifier()
        model = RewardModelHook(
            classifier,
            replay,
            LabelProvenance(),
            labelled=TensorDict(
                observation=observation,
                label=torch.full((4,), label, dtype=torch.bool),
                batch_size=[4],
            ),
            steps=40,
            lr=0.1,
        )
        model(batch)
        assert (classifier(observation)[1] == label).all()
        assert _stored(replay[1], ("next", "reward")) == [float(label)] * 4

    def test_logger_reports_false_claims_and_refreshes_replay_audit(self):
        replay = _feedback_ensemble()
        data = _feedback_batch([1, 1, 0, 0], [1, 0, 0, 1])
        data.set("intervention", torch.tensor([[True], [False], [False], [False]]))
        _write(replay, data, [False] * 4)
        logger = HumanFeedbackLogger(
            control_freq=2.0,
            oracle_key=("next", "success"),
            replay_buffer=replay,
            audit_every=1,
        )
        out = logger(data)
        assert out["human/intervention_rate"] == 0.25
        assert out["human/seconds"] == 0.5
        assert out["reward/claims"] == 2.0
        assert out["reward/false_claims"] == 1.0
        assert out["reward/false_claim_rate"] == 0.5
        assert out["reward/missed"] == 1.0
        assert out["replay/label_error_online"] == 0.5
        assert out["replay/false_positive_rows_online"] == 1.0
        # A second audit must reflect corrections made since the first one.
        corrected = data.clone().set(
            ("next", "reward"), data["next", "success"].float()
        )
        replay[1].empty()
        replay[1].extend(corrected)
        assert logger(data)["replay/label_error_online"] == 0.0

    def test_questions_follow_rewards_relabelled_since_collection(self):
        replay = _feedback_ensemble()
        trainer = _feedback_trainer(replay)
        provenance = LabelProvenance()
        feedback = RewardFeedbackHook(
            replay, ClaimedPositives(), OracleAnswerer(), rate=200.0
        )
        feedback.register(trainer)
        RewardModelHook(
            _ThresholdClassifier(),
            replay,
            provenance,
            labelled=TensorDict(
                observation=torch.zeros(1, 1), label=torch.zeros(1, dtype=torch.bool)
            ).auto_batch_size_(),
            refit_every=1,
            steps=0,
        ).register(trainer)
        _collect(trainer, _feedback_batch([1, 0, 0], [0, 0, 0]))
        assert _stored(replay[1], ("next", "reward")) == [0.0, 0.0, 0.0]
        _collect(trainer, _feedback_batch([0, 0, 0], [0, 0, 0]))
        assert feedback.questions == 0
        assert feedback.corrected == 0
        assert feedback.false_positives == 0

    def test_reward_model_keeps_offline_rewards(self):
        replay = _feedback_ensemble()
        demos = _feedback_batch([1, 1], [1, 1], observation=torch.zeros(2, 1))
        demos.set("intervention", torch.zeros(2, 1, dtype=torch.bool))
        replay[0].extend(demos)
        trainer = _feedback_trainer(replay)
        model = RewardModelHook(
            _ThresholdClassifier(),
            replay,
            LabelProvenance(),
            labelled=TensorDict(
                observation=torch.zeros(1, 1), label=torch.zeros(1, dtype=torch.bool)
            ).auto_batch_size_(),
            refit_every=1,
            steps=0,
        )
        model.register(trainer)
        _collect(
            trainer,
            _feedback_batch([0, 0, 0, 0], [0, 0, 0, 0]),
            intervention=[True, False, False, False],
        )
        assert _stored(replay[0], ("next", "reward")) == [1.0, 1.0, 0.0]
        assert _stored(replay[1], ("next", "reward")) == [0.0, 0.0, 0.0, 1.0]

    def test_offline_data_without_provenance(self):
        replay = _feedback_ensemble()
        demos = _feedback_batch([1, 1], [1, 1]).exclude("label")
        demos.set("intervention", torch.zeros(2, 1, dtype=torch.bool))
        replay[0].extend(demos)
        trainer = _feedback_trainer(replay)
        feedback = RewardFeedbackHook(
            replay, ClaimedPositives(), OracleAnswerer(), rate=500.0, write_back=False
        )
        feedback.register(trainer)
        _collect(trainer, _feedback_batch([1, 0], [0, 0]))
        assert feedback.questions == 1
        assert feedback.false_positives == 1
        batch = _feedback_batch([1], [0])
        batch.set("intervention", torch.zeros(1, 1, dtype=torch.bool))
        stored = trainer.replay_hook.extend(batch)
        with pytest.raises(ValueError, match="LabelProvenance"):
            RewardFeedbackHook(
                replay, ClaimedPositives(), OracleAnswerer(), rate=500.0
            )(stored)

    def test_feedback_rejects_buffers_without_write_addresses(self):
        replay = _feedback_ensemble()
        with pytest.raises(ValueError, match="routing_mode='mask'"):
            RewardFeedbackHook(
                ReplayBufferEnsemble(replay[0], replay[1], routing_key="route"),
                ClaimedPositives(),
                OracleAnswerer(),
                rate=1.0,
            )
        offline = ReplayBuffer(storage=LazyTensorStorage(4))
        offline.extend(_feedback_batch([0], [0]))
        with pytest.raises(TypeError, match="ReplayBufferEnsemble"):
            RewardFeedbackHook(
                OfflineToOnlineReplayBuffer(offline_dataset=offline, online_capacity=4),
                ClaimedPositives(),
                OracleAnswerer(),
                rate=1.0,
            )

    def test_reward_key_is_read_and_written(self):
        key = ("next", "task", "reward")
        claimed = torch.tensor([[1.0], [0.0], [1.0]])
        data = TensorDict(
            {
                ("next", "observation"): torch.tensor([[0.0], [3.0], [1.0]]),
                ("next", "reward"): torch.zeros(3, 1),
                ("next", "done"): torch.zeros(3, 1, dtype=torch.bool),
                ("next", "terminated"): torch.zeros(3, 1, dtype=torch.bool),
                ("next", "truncated"): torch.zeros(3, 1, dtype=torch.bool),
                ("next", "task", "reward"): claimed,
                ("next", "task", "done"): claimed.bool(),
                ("next", "task", "terminated"): claimed.bool(),
                ("next", "task", "truncated"): torch.zeros(3, 1, dtype=torch.bool),
                ("next", "success"): torch.tensor([[False], [False], [True]]),
                ("next", "success_prob"): claimed.clone(),
            },
            [3],
        )
        provenance = LabelProvenance(reward_key=key)
        data = provenance(data)
        replay = _feedback_ensemble()
        batch = _write(replay, data, [False] * 3)
        feedback = RewardFeedbackHook(
            replay,
            ClaimedPositives(reward_key=key),
            OracleAnswerer(),
            rate=1000.0,
            reward_key=key,
        )
        model = RewardModelHook(
            _ThresholdClassifier(),
            replay,
            provenance,
            feedback=feedback,
            refit_every=1,
            steps=0,
            reward_key=key,
        )
        logger = HumanFeedbackLogger(control_freq=1.0, reward_key=key)

        model(feedback(batch))
        out = logger(data)

        online = replay[1]
        assert feedback.questions == 2
        assert feedback.false_positives == 1
        assert _stored(online, key) == [0.0, 1.0, 1.0]
        assert _stored(online, ("label", "checked")) == [True, False, True]
        assert _stored(online, ("label", "version")) == [0, 1, 0]
        assert provenance.version == 1
        assert model.relabelled == 1
        assert _stored(online, ("next", "task", "terminated")) == [False, True, True]
        assert _stored(online, ("next", "task", "truncated")) == [True, False, False]
        assert _stored(online, ("next", "reward")) == [0.0, 0.0, 0.0]
        assert _stored(online, ("next", "done")) == [False, False, False]
        assert out["reward/claims"] == 2.0
        assert out["human/intervention_rate"] == 0.0

    def test_relabelling_keeps_failure_terminations(self):
        replay = _feedback_ensemble()
        data = _feedback_batch(
            [0, 1, 0, 0],
            [0, 0, 0, 0],
            observation=torch.zeros(4, 1),
            terminated=[True, True, False, False],
            truncated=[False, False, True, False],
        )
        batch = _write(replay, data, [False] * 4)
        RewardModelHook(
            _ThresholdClassifier(),
            replay,
            LabelProvenance(),
            labelled=TensorDict(
                observation=torch.zeros(1, 1), label=torch.zeros(1, dtype=torch.bool)
            ).auto_batch_size_(),
            refit_every=1,
            steps=0,
        )(batch)
        online = replay[1]
        assert _stored(online, ("next", "reward")) == [0.0, 0.0, 0.0, 0.0]
        assert _stored(online, ("next", "terminated")) == [True, False, False, False]
        assert _stored(online, ("next", "truncated")) == [False, True, True, False]
        assert _stored(online, ("next", "done")) == [True, True, True, False]

    def test_overwritten_candidates_are_never_asked(self):
        replay = _feedback_ensemble(capacity=2)
        first = _write(replay, _feedback_batch([1, 1], [0, 0]), [False, False])
        second = _write(replay, _feedback_batch([1, 1], [1, 1]), [False, False])
        hook = RewardFeedbackHook(
            replay, ClaimedPositives(), OracleAnswerer(), rate=1000.0
        )
        hook(first)
        hook(second)
        assert hook.questions == 2
        assert hook.false_positives == 0
        assert _stored(replay[1], ("label", "checked")) == [True, True]

    def test_reward_model_state_dict_roundtrip(self):
        def make(replay):
            return RewardModelHook(
                _ThresholdClassifier(),
                replay,
                LabelProvenance(),
                labelled=TensorDict(
                    observation=torch.arange(4.0).unsqueeze(-1),
                    label=torch.tensor([True, False, True, False]),
                ).auto_batch_size_(),
                refit_every=2,
                steps=3,
                batch_size=2,
                seed=1,
            )

        replay = _feedback_ensemble()
        batch = _write(replay, _feedback_batch([0], [0]), [False])
        model = make(replay)
        model(batch)
        restored = make(replay)
        restored.load_state_dict(model.state_dict())
        for hook in (model, restored):
            hook(batch)
            hook(batch)
        assert restored.provenance.version == model.provenance.version == 2
        assert restored.refits == model.refits == 2
        torch.testing.assert_close(
            restored.classifier.state_dict(), model.classifier.state_dict()
        )


def _small_sac_loss(
    obs_dim: int = 3, act_dim: int = 2, value_network: bool = False
) -> SACLoss:
    actor = ProbabilisticActor(
        TensorDictModule(
            nn.Sequential(nn.Linear(obs_dim, 2 * act_dim), NormalParamExtractor()),
            in_keys=["observation"],
            out_keys=["loc", "scale"],
        ),
        in_keys=["loc", "scale"],
        distribution_class=TanhNormal,
        spec=Bounded(-1.0, 1.0, (act_dim,)),
    )
    qvalue = ValueOperator(
        MLP(in_features=obs_dim + act_dim, out_features=1, num_cells=[8]),
        in_keys=["observation", "action"],
    )
    value = None
    if value_network:
        value = ValueOperator(
            MLP(in_features=obs_dim, out_features=1, num_cells=[8]),
            in_keys=["observation"],
        )
    loss = SACLoss(actor, qvalue, value_network=value, num_qvalue_nets=2)
    loss.make_value_estimator(gamma=0.9)
    return loss


def _sac_batch(n: int = 8, obs_dim: int = 3, act_dim: int = 2) -> TensorDict:
    return TensorDict(
        {
            "observation": torch.randn(n, obs_dim),
            "action": torch.rand(n, act_dim) * 2 - 1,
            ("next", "observation"): torch.randn(n, obs_dim),
            ("next", "reward"): torch.randn(n, 1),
            ("next", "done"): torch.zeros(n, 1, dtype=torch.bool),
            ("next", "terminated"): torch.zeros(n, 1, dtype=torch.bool),
        },
        [n],
    )


def _sac_stepper(
    loss: SACLoss, interval: int, alpha: bool = True
) -> SACOptimizationStepper:
    return SACOptimizationStepper(
        torch.optim.SGD(loss.qvalue_network_params.flatten_keys().values(), lr=0.1),
        torch.optim.SGD(loss.actor_network_params.flatten_keys().values(), lr=0.1),
        torch.optim.SGD([loss.log_alpha], lr=0.1) if alpha else None,
        actor_update_interval=interval,
    )


class TestSACOptimizationStepper:
    def _make(self, interval, alpha=True):
        loss = _small_sac_loss()
        stepper = _sac_stepper(loss, interval, alpha)
        trainer = Trainer(
            collector=MockingCollector(),
            total_frames=None,
            frame_skip=None,
            optim_steps_per_batch=None,
            loss_module=loss,
            optimization_stepper=stepper,
        )
        return loss, stepper, trainer

    @staticmethod
    def _moved(loss, stepper, trainer, batch):
        actor = loss.actor_network_params.detach().clone()
        critic = loss.qvalue_network_params.detach().clone()
        alpha = loss.log_alpha.detach().clone()
        stepper.step(trainer, batch)
        assert all(p.grad is None for p in loss.parameters())
        return (
            not (loss.actor_network_params == actor).all(),
            not (loss.qvalue_network_params == critic).all(),
            not torch.equal(loss.log_alpha.detach(), alpha),
        )

    def test_actor_and_temperature_update_every_interval(self):
        torch.manual_seed(0)
        loss, stepper, trainer = self._make(interval=3)
        batch = _sac_batch()
        moved = [self._moved(loss, stepper, trainer, batch) for _ in range(6)]
        assert [actor for actor, _, _ in moved] == [True, False, False] * 2
        assert [alpha for _, _, alpha in moved] == [True, False, False] * 2
        assert all(critic for _, critic, _ in moved)

    def test_state_dict_resumes_schedule_and_optimizer_state(self):
        torch.manual_seed(0)
        loss, stepper, trainer = self._make(interval=2)
        stepper.critic_optimizer.param_groups[0]["momentum"] = 0.9
        batch = _sac_batch()
        stepper.step(trainer, batch)
        state = deepcopy(stepper.state_dict())
        loss_b, stepper_b, trainer_b = self._make(interval=2)
        loss_b.load_state_dict(loss.state_dict())
        stepper_b.load_state_dict(state)
        for update_actor in (False, True):
            torch.manual_seed(1)
            stepper.step(trainer, batch)
            torch.manual_seed(1)
            assert self._moved(loss_b, stepper_b, trainer_b, batch)[0] == update_actor
            torch.testing.assert_close(loss_b.state_dict(), loss.state_dict())

    def test_fixed_temperature_receives_no_gradient(self):
        torch.manual_seed(0)
        loss, stepper, trainer = self._make(interval=1, alpha=False)
        alpha = loss.log_alpha.detach().clone()
        for _ in range(3):
            stepper.step(trainer, _sac_batch())
        assert loss.log_alpha.grad is None
        assert torch.equal(loss.log_alpha.detach(), alpha)

    def test_parameters_outside_every_optimizer_raise(self):
        loss = _small_sac_loss(value_network=True)
        stepper = _sac_stepper(loss, interval=2)
        trainer = Trainer(
            collector=MockingCollector(),
            total_frames=None,
            frame_skip=None,
            optim_steps_per_batch=None,
            loss_module=loss,
            optimization_stepper=stepper,
        )
        with pytest.raises(ValueError, match="value_network_params"):
            stepper.step(trainer, _sac_batch())

    def test_state_dict_rejects_mismatched_temperature_optimizer(self):
        _, with_alpha, _ = self._make(interval=2)
        _, without_alpha, _ = self._make(interval=2, alpha=False)
        with pytest.raises(ValueError, match="optimizers"):
            without_alpha.load_state_dict(with_alpha.state_dict())
        with pytest.raises(ValueError, match="optimizers"):
            with_alpha.load_state_dict(without_alpha.state_dict())


class TestSACTrainerOptimizationStepper:
    obs_dim = act_dim = 7

    def _make(self):
        torch.manual_seed(0)
        loss = _small_sac_loss(self.obs_dim, self.act_dim)
        policy = TensorDictSequential(
            loss.actor_network,
            AdditiveGaussianModule(Bounded(-1.0, 1.0, (self.act_dim,)), sigma_init=0.1),
        )
        remote_policy = deepcopy(policy)
        collector = Collector(
            ContinuousActionVecMockEnv(),
            remote_policy,
            frames_per_batch=4,
            total_frames=8,
            auto_register_policy_transforms=True,
        )
        with pytest.warns(UserWarning, match="experimental/prototype"):
            trainer = SACTrainer(
                collector=collector,
                total_frames=8,
                frame_skip=1,
                optim_steps_per_batch=2,
                loss_module=loss,
                optimization_stepper=_sac_stepper(loss, interval=2),
                collector_policy=policy,
                replay_buffer=TensorDictReplayBuffer(
                    storage=LazyTensorStorage(16), batch_size=4
                ),
                target_net_updater=SoftUpdate(loss, eps=0.99),
                progress_bar=False,
                enable_logging=False,
            )
        return trainer, policy, remote_policy

    def test_scheduled_updates_sync_collector_policy(self):
        trainer, policy, remote_policy = self._make()
        initial = deepcopy(policy.state_dict())
        actor = trainer.loss_module.actor_network_params
        snapshots = [actor.detach().clone()]
        trainer.register_op(
            "post_optim", lambda: snapshots.append(actor.detach().clone())
        )
        trainer.train()
        moved = [not (a == b).all() for a, b in zip(snapshots, snapshots[1:])]
        assert moved == [True, False, True, False]
        assert any(
            not torch.equal(value, initial[key])
            for key, value in policy.state_dict().items()
        )
        torch.testing.assert_close(remote_policy.state_dict(), policy.state_dict())

    def test_collector_policy_copy_rejected(self):
        loss = _small_sac_loss()
        with pytest.raises(ValueError, match="not a copy"):
            SACTrainer(
                collector=MockingCollector(),
                total_frames=1,
                frame_skip=1,
                optim_steps_per_batch=1,
                loss_module=loss,
                collector_policy=deepcopy(TensorDictSequential(loss.actor_network)),
                target_net_updater=SoftUpdate(loss, eps=0.99),
                progress_bar=False,
                enable_logging=False,
            )

    def test_collector_policy_rejected_with_ray_learner(self):
        loss = _small_sac_loss()
        with pytest.raises(ValueError, match="collector_policy"):
            SACTrainer(
                collector=MockingCollector(),
                total_frames=1,
                frame_skip=1,
                optim_steps_per_batch=1,
                loss_module=loss,
                collector_policy=TensorDictSequential(loss.actor_network),
                target_net_updater=SoftUpdate(loss, eps=0.99),
                learner_backend="ray",
                progress_bar=False,
                enable_logging=False,
            )


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)


def make_fql_loss(device="cpu", action_dim=2):
    loss = FQLLoss(
        FlowMatchingPolicy(
            MLP(4 + action_dim, action_dim, num_cells=[8], device=device),
            action_dim,
            num_steps=2,
        ),
        OneStepPolicy(
            MLP(3 + action_dim, action_dim, num_cells=[8], device=device), action_dim
        ),
        [
            ValueOperator(
                MLP(3 + action_dim, 1, num_cells=[8], device=device),
                in_keys=["observation", "action"],
            )
            for _ in range(2)
        ],
    )
    loss.make_value_estimator(gamma=0.9)
    return loss


def make_fql_replay(action_dim=2):
    batch = TensorDict(
        {
            "observation": torch.randn(8, 3),
            "action": torch.randn(8, action_dim).tanh(),
            ("next", "observation"): torch.randn(8, 3),
            ("next", "reward"): torch.randn(8, 1),
            ("next", "done"): torch.zeros(8, 1, dtype=torch.bool),
            ("next", "terminated"): torch.zeros(8, 1, dtype=torch.bool),
            ("next", "truncated"): torch.zeros(8, 1, dtype=torch.bool),
        },
        [8],
    )
    replay = TensorDictReplayBuffer(storage=LazyTensorStorage(16), batch_size=4)
    replay.extend(batch)
    return replay


def make_fql_trainer(
    device="cpu",
    action_dim=2,
    updater=None,
    replay_buffer=None,
    offline_steps=3,
    **kwargs,
):
    loss = make_fql_loss(device, action_dim)
    if updater is None:
        updater = partial(SoftUpdate, tau=0.1)
    return FQLTrainer(
        loss_module=loss,
        optimizer=torch.optim.Adam(loss.parameters(), lr=1e-3),
        replay_buffer=make_fql_replay(action_dim)
        if replay_buffer is None
        else replay_buffer,
        target_net_updater=updater(loss),
        offline_steps=offline_steps,
        device=device,
        **kwargs,
    )


@pytest.fixture
def fql_matmul_precision():
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA is unavailable"
                ),
            ],
        ),
    ],
)
@pytest.mark.parametrize(
    "compile_loss",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                sys.platform == "win32" and shutil.which("cl") is None,
                reason="Inductor needs the MSVC compiler (cl) on Windows.",
            ),
        ),
    ],
)
def test_fql_update_matches_recipe(
    device, compile_loss, monkeypatch, fql_matmul_precision
):
    torch.manual_seed(0)
    if compile_loss:
        monkeypatch.setattr(torch, "randn_like", lambda x: torch.full_like(x, 0.2))
        monkeypatch.setattr(torch, "rand_like", lambda x: torch.full_like(x, 0.3))
        monkeypatch.setattr(torch.Tensor, "normal_", lambda x: x.fill_(0.2))
    trainer = make_fql_trainer(
        device=device, compile_loss=compile_loss, auto_log_optim_steps=False
    )
    reference = make_fql_loss(device)
    reference.load_state_dict(trainer.loss_module.state_dict())
    optimizer = torch.optim.Adam(reference.parameters(), lr=1e-3)
    updater = SoftUpdate(reference, tau=0.1)
    for seed in range(3):
        torch.manual_seed(seed)
        expected = reference(trainer.replay_buffer.sample().to(device))
        optimizer.zero_grad(set_to_none=True)
        sum(expected[key] for key in reference.out_keys).backward()
        optimizer.step()
        updater.step()
        torch.manual_seed(seed)
        actual = trainer.update()
        torch.testing.assert_close(
            actual.select(*reference.out_keys), expected.select(*reference.out_keys)
        )
        torch.testing.assert_close(
            trainer.optimizer.state_dict(), optimizer.state_dict()
        )
        for key, value in reference.state_dict().items():
            torch.testing.assert_close(trainer.loss_module.state_dict()[key], value)
    assert trainer.completed_steps == 3
    assert all(not value.requires_grad for value in actual.values())
    assert not trainer._log_dict


def test_fql_offline_lifecycle():
    trainer = make_fql_trainer()
    events = []
    trainer.register_op("setup", lambda: events.append("setup"))
    trainer.register_op("shutdown", lambda: events.append("shutdown"))
    trainer.register_op(
        "post_optim_complete_log", lambda step, losses: events.append(step)
    )
    trainer.train()
    assert events == ["setup", 1, 2, 3, "shutdown"]
    assert trainer.collected_frames == 0
    assert len(trainer.replay_buffer) == 8


@pytest.mark.parametrize("lazy", [False, True])
def test_fql_online_retains_dataset_and_syncs(lazy):
    collector = MagicMock(spec=BaseCollector)
    collector.init_random_frames = 0
    trainer = make_fql_trainer(collector=collector, total_frames=2)
    original = trainer.replay_buffer.storage[:8].clone()
    transition = original[:1].clone().exclude("index")
    transition["observation"] += 10
    transition["policy_aux"] = torch.ones(1, 2)
    collector.__iter__.return_value = iter([transition, transition])
    collector.update_policy_weights_.side_effect = lambda policy: syncs.append(
        trainer.completed_steps
    )
    syncs = []

    def make_collector():
        assert trainer.completed_steps == 3
        return collector

    if lazy:
        trainer.collector.collector = None
        trainer.collector.factory = make_collector
    trainer.train()
    assert trainer.completed_steps == 5
    assert trainer.collected_frames == 2
    assert syncs == [3, 4, 5]
    assert len(trainer.replay_buffer) == 10
    torch.testing.assert_close(trainer.replay_buffer.storage[:8], original)
    torch.testing.assert_close(
        trainer.replay_buffer.storage[8:10]["observation"],
        transition["observation"].expand(2, 3),
    )
    collector.shutdown.assert_called_once()


def test_fql_shutdown_on_failure():
    trainer = make_fql_trainer()
    stopped = []
    trainer.register_op("shutdown", lambda: stopped.append(True))

    def fail(step, losses):
        raise RuntimeError("evaluation failed")

    trainer.register_op("post_optim_complete_log", fail)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        trainer.train()
    assert stopped == [True]


@pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
@pytest.mark.parametrize("critic_list", [False, True])
def test_fql_hydra_configs(critic_list):
    from hydra.core.config_store import ConfigStore
    from hydra.utils import instantiate

    from torchrl.trainers.algorithms.configs import FQLLossConfig, FQLTrainerConfig

    original = make_fql_loss()
    loss = instantiate(
        FQLLossConfig(gamma=0.95, alpha=4),
        flow_policy=original.flow_policy,
        actor_network=original.actor_network,
        qvalue_network=(
            [deepcopy(original.qvalue_network) for _ in range(2)]
            if critic_list
            else original.qvalue_network
        ),
    )
    assert loss.alpha == 4
    assert loss.value_estimator.gamma == pytest.approx(0.95)
    trainer = instantiate(
        FQLTrainerConfig(
            loss_module=None,
            optimizer={"_target_": "torch.optim.Adam", "_partial_": True, "lr": 1e-3},
            replay_buffer=None,
            target_net_updater={
                "_target_": "torchrl.objectives.SoftUpdate",
                "_partial_": True,
                "tau": 0.1,
            },
            offline_steps=2,
        ),
        loss_module=loss,
        replay_buffer=make_fql_replay(),
    )
    trainer.train()
    assert trainer.completed_steps == 2
    optimizer_params = trainer.optimizer.param_groups[0]["params"]
    assert {id(p) for p in optimizer_params} == {id(p) for p in loss.parameters()}
    store = ConfigStore.instance()
    assert store.load("loss/fql.yaml").node._target_ == FQLLossConfig()._target_
    assert "fql.yaml" in store.list("trainer")


@pytest.mark.parametrize("offline_steps,total_frames", [(-1, 0), (0, -1)])
def test_fql_negative_budget(offline_steps, total_frames):
    trainer = make_fql_trainer()
    with pytest.raises(ValueError, match="nonnegative"):
        FQLTrainer(
            loss_module=trainer.loss_module,
            optimizer=trainer.optimizer,
            replay_buffer=trainer.replay_buffer,
            target_net_updater=trainer.target_net_updater,
            offline_steps=offline_steps,
            total_frames=total_frames,
        )


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("offline_steps", [0, 3])
def test_fql_zero_online_budget_does_not_collect(lazy, offline_steps):
    collector = MagicMock(spec=BaseCollector)
    collector.init_random_frames = 0
    factory = MagicMock(return_value=collector)
    trainer = make_fql_trainer(
        collector=factory if lazy else collector, offline_steps=offline_steps
    )
    trainer.train()
    collector.__iter__.assert_not_called()
    factory.assert_not_called()
    assert trainer.completed_steps == offline_steps


@pytest.mark.parametrize("lazy", [False, True])
def test_fql_shutdown_without_collector(lazy):
    factory = MagicMock()
    trainer = make_fql_trainer(collector=factory if lazy else None)
    trainer.shutdown()
    trainer.train()
    trainer.shutdown()
    factory.assert_not_called()


def test_fql_online_shutdown_on_failure():
    collector = MagicMock(spec=BaseCollector)
    collector.init_random_frames = 0
    trainer = make_fql_trainer(collector=collector, total_frames=1)
    collector.__iter__.return_value = iter([trainer.replay_buffer.storage[:1].clone()])

    def fail(step, losses):
        if step > trainer.offline_steps:
            raise RuntimeError("evaluation failed")

    trainer.register_op("post_optim_complete_log", fail)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        trainer.train()
    collector.shutdown.assert_called_once()


def test_fql_offline_state_roundtrip():
    trainer = make_fql_trainer()
    trainer.update()
    restored = make_fql_trainer()
    restored.load_state_dict(trainer.state_dict())
    assert restored.collector.collector is None
    assert restored.completed_steps == 1
    torch.testing.assert_close(
        restored.loss_module.state_dict(), trainer.loss_module.state_dict()
    )
    torch.testing.assert_close(
        restored.optimizer.state_dict(), trainer.optimizer.state_dict()
    )
    restored.train()
    assert restored.completed_steps == 3


@pytest.mark.parametrize("valid", [0, 2])
def test_fql_online_ignores_padding(valid):
    collector = MagicMock(spec=BaseCollector)
    collector.init_random_frames = 0
    trainer = make_fql_trainer(collector=collector, total_frames=2)
    batch = trainer.replay_buffer.storage[:3].clone()
    batch["collector", "mask"] = torch.arange(3) < valid
    batch["observation"][valid:] = 777
    collector.__iter__.return_value = iter([batch])
    trainer.train()
    assert trainer.collected_frames == valid
    assert trainer.completed_steps == 3 + bool(valid)
    assert len(trainer.replay_buffer) == 8 + valid
    assert not (trainer.replay_buffer.storage[:]["observation"] == 777).any()


def test_fql_online_syncs_independent_policy():
    pytest.importorskip("gymnasium")
    trainer = make_fql_trainer(action_dim=1)
    learner_policy = trainer.loss_module.actor_network
    collector_policy = deepcopy(learner_policy)
    initial_policy = deepcopy(learner_policy.state_dict())
    trainer.collector.collector = Collector(
        GymEnv("Pendulum-v1"),
        collector_policy,
        frames_per_batch=1,
        total_frames=1,
        auto_register_policy_transforms=True,
    )
    trainer.total_frames = 1
    trainer.train()
    assert any(
        not torch.equal(value, initial_policy[key])
        for key, value in learner_policy.state_dict().items()
    )
    torch.testing.assert_close(
        collector_policy.state_dict(), learner_policy.state_dict()
    )


def test_fql_online_state_roundtrip():
    collector = MagicMock(spec=BaseCollector)
    collector.init_random_frames = 0
    collector.state_dict.return_value = {"frames": 1}
    trainer = make_fql_trainer(collector=lambda: collector, total_frames=1)
    transition = trainer.replay_buffer.storage[:1].clone()
    transition["observation"] += 10
    collector.__iter__.return_value = iter([transition])
    trainer.train()

    restored_collector = MagicMock(spec=BaseCollector)
    restored_collector.init_random_frames = 0
    factory = MagicMock(return_value=restored_collector)
    restored = make_fql_trainer(collector=factory, total_frames=2)
    restored.load_state_dict(trainer.state_dict())
    factory.assert_called_once_with()
    restored_collector.load_state_dict.assert_called_once_with({"frames": 1})
    assert restored.completed_steps == 4
    assert restored.collected_frames == 1
    torch.testing.assert_close(
        restored.replay_buffer.storage[:], trainer.replay_buffer.storage[:]
    )
    restored_collector.__iter__.return_value = iter([transition])
    restored.train()
    factory.assert_called_once_with()
    assert restored.completed_steps == 5
    assert restored.collected_frames == 2
    assert len(restored.replay_buffer) == 10


def test_fql_target_updater_state_roundtrip():
    updater = partial(HardUpdate, value_network_update_interval=3)
    trainer = make_fql_trainer(updater=updater)
    trainer.update()
    restored = make_fql_trainer(updater=updater)
    restored.load_state_dict(trainer.state_dict())
    assert restored.target_net_updater.counter == trainer.target_net_updater.counter


def test_fql_empty_replay_online():
    replay = TensorDictReplayBuffer(storage=LazyTensorStorage(16), batch_size=4)
    collector = MagicMock(spec=BaseCollector)
    collector.init_random_frames = 0
    collector.__iter__.return_value = iter([make_fql_replay().storage[:4].clone()])
    trainer = make_fql_trainer(
        replay_buffer=replay, offline_steps=0, collector=collector, total_frames=4
    )
    assert len(replay) == 0
    trainer.train()
    assert len(replay) == 4
    assert trainer.completed_steps == 1


def test_fql_logger_checkpoint(tmp_path):
    logger = MagicMock()
    checkpoint = Checkpoint()
    trainer = make_fql_trainer(
        logger=logger,
        log_interval=1,
        checkpoint=checkpoint,
        save_trainer_file=tmp_path / "fql",
        save_trainer_interval=2,
    )
    trainer.train()
    assert {call.kwargs["step"] for call in logger.log_scalar.call_args_list} == {
        1,
        2,
        3,
    }
    restored = make_fql_trainer(checkpoint=Checkpoint())
    restored.load_from_file(tmp_path / "fql")
    assert restored.completed_steps == 3
    torch.testing.assert_close(
        restored.loss_module.state_dict(), trainer.loss_module.state_dict()
    )


@pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
def test_fql_config_constructor_parity():
    from dataclasses import fields

    from torchrl.trainers.algorithms.configs import FQLTrainerConfig

    config = {field.name: field for field in fields(FQLTrainerConfig)}
    for name, parameter in inspect.signature(FQLTrainer).parameters.items():
        assert name in config
        if parameter.default is not inspect.Parameter.empty:
            assert config[name].default == parameter.default
    assert FQLTrainer.train is Trainer.train
    assert issubclass(FQLTrainer, OfflineToOnlineTrainer)
