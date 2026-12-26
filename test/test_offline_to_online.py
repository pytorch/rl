# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import importlib.util
import inspect
from copy import deepcopy

import pytest
import torch
from tensordict import TensorDict
from tensordict.nn import NormalParamExtractor, TensorDictModule, TensorDictSequential

from torchrl.collectors import Collector
from torchrl.data import (
    Bounded,
    LazyTensorStorage,
    ListStorage,
    OfflineToOnlineReplayBuffer,
    PrioritizedSampler,
    ReplayBuffer,
    ReplayBufferEnsemble,
    TensorDictMaxValueWriter,
    TensorDictReplayBuffer,
    TensorDictRoundRobinWriter,
)
from torchrl.data.datasets import utils as dataset_utils
from torchrl.data.datasets.utils import load_dataset, register_dataset
from torchrl.data.replay_buffers.offline_to_online import prefill_replay_buffer
from torchrl.data.replay_buffers.samplers import ConsumingSampler, SliceSampler
from torchrl.envs import RewardScaling
from torchrl.envs.libs.gym import _has_gym

from torchrl.modules import (
    AdditiveGaussianModule,
    FlowMatchingPolicy,
    MLP,
    OneStepPolicy,
    ProbabilisticActor,
    TanhNormal,
    ValueOperator,
)
from torchrl.objectives import FQLLoss, SACLoss, SoftUpdate
from torchrl.testing.gym_helpers import PENDULUM_VERSIONED
from torchrl.testing.mocking_classes import ContinuousActionVecMockEnv
from torchrl.trainers.algorithms.offline_to_online import (
    OfflineToOnlineReplayBufferHook,
    OfflineToOnlineTrainer,
)
from torchrl.trainers.algorithms.sac import SACOptimizationStepper

# Running a SAC loss requires a tensordict new enough to support
# ``to_module(preserve_module_state=...)``; the offline-to-online wiring itself
# does not.
_LOSS_RUNNABLE = (
    "preserve_module_state" in inspect.signature(TensorDict.to_module).parameters
)
_CONFIGS_AVAILABLE = (
    importlib.util.find_spec("hydra") is not None
    and importlib.util.find_spec("omegaconf") is not None
)


def _make_offline_buffer(n: int = 1000, obs_dim: int = 4, action_dim: int = 2):
    """A plain ReplayBuffer standing in for an offline dataset (no Minari/D4RL needed)."""
    rb = ReplayBuffer(storage=LazyTensorStorage(n))
    rb.extend(
        TensorDict(
            {
                "observation": torch.randn(n, obs_dim),
                "action": torch.randn(n, action_dim),
                ("next", "reward"): torch.randn(n, 1),
            },
            batch_size=[n],
        )
    )
    return rb


def _make_online_data(n: int = 50, obs_dim: int = 4, action_dim: int = 2):
    return TensorDict(
        {
            "observation": torch.randn(n, obs_dim),
            "action": torch.randn(n, action_dim),
            ("next", "reward"): torch.randn(n, 1),
        },
        batch_size=[n],
    )


class TestOfflineToOnlineReplayBuffer:
    def test_mounted_dataset(self):
        rows = TensorDict({"obs": torch.zeros(4)}, [4])
        rb = OfflineToOnlineReplayBuffer(
            ReplayBuffer.from_dataset(rows), online_capacity=4, offline_fraction=0.25
        )
        assert not rb.sample(8)["obs"].any()
        rb.extend(TensorDict({"obs": torch.ones(4)}, [4]))
        assert rb.sample(8)["obs"].sum() == 6
        assert not rows["obs"].any()

    def test_construction_with_capacity(self):
        offline = _make_offline_buffer()
        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=offline,
            online_capacity=500,
            offline_fraction=0.5,
            batch_size=32,
        )
        assert rb.offline_buffer is offline
        assert isinstance(rb.online_buffer, ReplayBuffer)
        assert len(rb.online_buffer) == 0

    def test_construction_with_storage(self):
        offline = _make_offline_buffer()
        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=offline,
            online_storage=LazyTensorStorage(500),
            batch_size=32,
        )
        assert isinstance(rb.online_buffer, ReplayBuffer)

    def test_construction_requires_exactly_one_online_arg(self):
        offline = _make_offline_buffer()
        with pytest.raises(ValueError, match="not both"):
            OfflineToOnlineReplayBuffer(
                offline_dataset=offline,
                online_capacity=500,
                online_storage=LazyTensorStorage(500),
            )
        with pytest.raises(ValueError, match="one of"):
            OfflineToOnlineReplayBuffer(offline_dataset=offline)

    @pytest.mark.parametrize("fraction", [-0.1, 0.0, 1.0, 1.5])
    def test_invalid_offline_fraction(self, fraction):
        offline = _make_offline_buffer()
        with pytest.raises(ValueError, match="offline_fraction"):
            OfflineToOnlineReplayBuffer(
                offline_dataset=offline,
                online_capacity=500,
                offline_fraction=fraction,
            )

    def test_dataset_kwargs_rejected_for_object(self):
        offline = _make_offline_buffer()
        with pytest.raises(ValueError, match="only forwarded when"):
            OfflineToOnlineReplayBuffer(
                offline_dataset=offline,
                online_capacity=500,
                split_trajs=True,  # stray dataset kwarg
            )

    def test_extend_routes_to_online_only(self):
        offline = _make_offline_buffer(n=1000)
        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=offline,
            online_capacity=500,
            batch_size=32,
        )
        offline_len_before = len(rb.offline_buffer)
        rb.extend(_make_online_data(50))
        assert len(rb.online_buffer) == 50
        # offline is untouched
        assert len(rb.offline_buffer) == offline_len_before

    def test_sample_falls_back_to_offline_when_online_empty(self):
        offline = _make_offline_buffer()
        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=offline,
            online_capacity=500,
            batch_size=32,
        )
        batch = rb.sample(32)
        assert batch.batch_size == torch.Size([32])

    def test_sample_returns_flat_batch(self):
        offline = _make_offline_buffer()
        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=offline,
            online_capacity=500,
            batch_size=32,
        )
        rb.extend(_make_online_data(50))
        batch = rb.sample(64)
        # Flat [64], NOT [2, 32]
        assert batch.batch_size == torch.Size([64])

    def test_sample_drops_offline_sample_metadata(self):
        # TensorDictReplayBuffer (the base class of the Minari/D4RL datasets)
        # writes "index" into its samples; the online samples don't have it.
        offline = TensorDictReplayBuffer(storage=LazyTensorStorage(100))
        offline.extend(_make_online_data(100))
        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=offline,
            online_capacity=500,
            batch_size=32,
        )
        rb.extend(_make_online_data(50))
        batch = rb.sample(32)
        assert batch.batch_size == torch.Size([32])
        assert "index" not in batch.keys()

    @pytest.mark.parametrize("offline_cls", [ReplayBuffer, TensorDictReplayBuffer])
    def test_sample_keeps_data_keys_reported_by_sampler(self, offline_cls):
        # SliceSampler reports the done keys in its info; they are part of the
        # data and must stay in the mixed sample.
        done = torch.zeros(100, 1, dtype=torch.bool)
        done[9::10] = True
        data = TensorDict(
            {
                "observation": torch.randn(100, 4),
                "episode": torch.arange(100) // 10,
                "next": {
                    "done": done,
                    "terminated": done.clone(),
                    "truncated": torch.zeros_like(done),
                },
            },
            batch_size=[100],
        )
        offline = offline_cls(
            storage=LazyTensorStorage(100),
            sampler=SliceSampler(slice_len=4, traj_key="episode"),
            batch_size=16,
        )
        offline.extend(data)
        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=offline,
            online_capacity=500,
            batch_size=32,
        )
        rb.extend(data)
        batch = rb.sample()
        assert batch.batch_size == torch.Size([32])
        assert set(batch.keys(True, True)) == set(data.keys(True, True))

    def test_write_count_and_batch_size(self):
        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=_make_offline_buffer(),
            online_capacity=500,
            batch_size=32,
        )
        assert rb.batch_size == 32
        assert rb.write_count == 0
        rb.extend(_make_online_data(50))
        # Only online writes count: the offline dataset is never written to.
        assert rb.write_count == 50

    def test_sample_uses_default_batch_size(self):
        offline = _make_offline_buffer()
        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=offline,
            online_capacity=500,
            batch_size=16,
        )
        rb.extend(_make_online_data(50))
        batch = rb.sample()
        assert batch.batch_size == torch.Size([16])

    def test_sample_without_batch_size_raises(self):
        offline = _make_offline_buffer()
        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=offline,
            online_capacity=500,
        )
        rb.extend(_make_online_data(50))
        with pytest.raises(ValueError, match="batch_size must be provided"):
            rb.sample()

    def test_string_dataset_requires_batch_size(self):
        with pytest.raises(ValueError, match="batch_size must be provided"):
            OfflineToOnlineReplayBuffer(
                "d4rl:halfcheetah-medium-v2",
                online_capacity=500,
            )

    @pytest.mark.parametrize("fraction", [0.25, 0.5, 0.75])
    def test_offline_fraction_respected_exactly(self, fraction):
        # Tag offline source=0, online source=1 so we can count exactly.
        offline = ReplayBuffer(storage=LazyTensorStorage(2000))
        offline.extend(
            TensorDict(
                {
                    "observation": torch.randn(2000, 4),
                    "source": torch.zeros(2000, dtype=torch.long),
                },
                [2000],
            )
        )
        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=offline,
            online_capacity=2000,
            offline_fraction=fraction,
            batch_size=32,
        )
        rb.extend(
            TensorDict(
                {
                    "observation": torch.randn(500, 4),
                    "source": torch.ones(500, dtype=torch.long),
                },
                [500],
            )
        )
        batch = rb.sample(100)
        offline_count = (batch["source"] == 0).sum().item()
        # Deterministic: exactly round(fraction * batch_size) offline samples.
        assert offline_count == round(fraction * 100)

    def test_anneal_reduces_offline_fraction(self):
        offline = _make_offline_buffer()
        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=offline,
            online_capacity=500,
            offline_fraction=0.8,
            batch_size=32,
        )
        # halfway: 0.8 * (1 - 0.5) = 0.4
        rb.anneal(step=50, total_steps=100)
        assert abs(rb.offline_fraction - 0.4) < 1e-6
        # fully annealed: offline fraction -> 0
        rb.anneal(step=100, total_steps=100)
        assert rb.offline_fraction == 0.0

    def test_anneal_clamps_past_total_steps(self):
        offline = _make_offline_buffer()
        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=offline,
            online_capacity=500,
            offline_fraction=0.5,
            batch_size=32,
        )
        rb.anneal(step=200, total_steps=100)
        assert rb.offline_fraction == 0.0  # does not go negative

    def test_fully_annealed_samples_online_only(self):
        offline = ReplayBuffer(storage=LazyTensorStorage(1000))
        offline.extend(
            TensorDict(
                {
                    "observation": torch.randn(1000, 4),
                    "source": torch.zeros(1000, dtype=torch.long),
                },
                [1000],
            )
        )
        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=offline,
            online_capacity=1000,
            offline_fraction=0.5,
            batch_size=32,
        )
        rb.extend(
            TensorDict(
                {
                    "observation": torch.randn(500, 4),
                    "source": torch.ones(500, dtype=torch.long),
                },
                [500],
            )
        )
        rb.anneal(step=100, total_steps=100)
        batch = rb.sample(64)
        assert (batch["source"] == 1).all()  # all online

    def test_len(self):
        offline = _make_offline_buffer(n=1000)
        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=offline,
            online_capacity=500,
            batch_size=32,
        )
        rb.extend(_make_online_data(50))
        assert len(rb) == 1050


class TestPrefillReplayBuffer:
    def test_prefill_exact_n_samples(self):
        offline = _make_offline_buffer(n=1000)
        target = ReplayBuffer(storage=LazyTensorStorage(10_000))
        prefill_replay_buffer(target, offline, n_samples=200)
        assert len(target) == 200

    def test_prefill_full_dataset(self):
        offline = _make_offline_buffer(n=300)
        target = ReplayBuffer(storage=LazyTensorStorage(10_000))
        prefill_replay_buffer(target, offline)
        assert len(target) == 300

    def test_prefill_caps_at_dataset_size(self):
        offline = _make_offline_buffer(n=100)
        target = ReplayBuffer(storage=LazyTensorStorage(10_000))
        prefill_replay_buffer(target, offline, n_samples=500)
        # cannot copy more than the dataset holds
        assert len(target) == 100

    def test_prefill_returns_buffer_for_chaining(self):
        offline = _make_offline_buffer(n=300)
        target = ReplayBuffer(storage=LazyTensorStorage(10_000))
        result = prefill_replay_buffer(target, offline, n_samples=50)
        assert result is target

    @pytest.mark.parametrize("n_samples", [None, 120])
    @pytest.mark.parametrize("slice_sampler", [False, True])
    def test_prefill_copies_each_transition_once_in_order(
        self, n_samples, slice_sampler
    ):
        """The prefix of the dataset is copied once each, in storage order.

        Before the fix the copy was drawn with ``dataset.sample``, which
        samples with replacement: transitions were duplicated or missing and
        trajectories were shuffled. A dataset built with a slice sampler, as
        offline datasets often are, is copied the same way.
        """
        sampler = (
            SliceSampler(num_slices=2, traj_key="episode") if slice_sampler else None
        )
        offline = ReplayBuffer(storage=LazyTensorStorage(300), sampler=sampler)
        offline.extend(
            TensorDict(
                {"step": torch.arange(300), "episode": torch.arange(300) // 50},
                batch_size=[300],
            )
        )
        target = ReplayBuffer(storage=LazyTensorStorage(1000))
        prefill_replay_buffer(target, offline, n_samples=n_samples, chunk_size=37)
        expected = torch.arange(300 if n_samples is None else n_samples)
        assert torch.equal(target[:]["step"], expected)

    @pytest.mark.parametrize("layout", ["tensor", "list", "reloaded"])
    def test_prefill_wrapped_dataset_copies_oldest_first(self, layout):
        """A circular dataset that wrapped is copied from its oldest transition.

        The oldest slot comes from the round-robin writer's cursor, which list
        storages use too and which survives ``load_state_dict``.
        """
        make_storage = ListStorage if layout == "list" else LazyTensorStorage
        offline = ReplayBuffer(storage=make_storage(100))
        offline.extend(TensorDict({"step": torch.arange(150)}, batch_size=[150]))
        if layout == "reloaded":
            reloaded = ReplayBuffer(storage=LazyTensorStorage(100))
            reloaded.load_state_dict(offline.state_dict())
            offline = reloaded
        target = ReplayBuffer(storage=LazyTensorStorage(1000))
        prefill_replay_buffer(target, offline, n_samples=60, chunk_size=25)
        assert torch.equal(target[:]["step"], torch.arange(50, 110))

    def test_prefill_non_round_robin_dataset_keeps_storage_order(self):
        """A full dataset whose writer is not round-robin is copied in storage order.

        A max-value writer replaces the lowest-ranked slot, so the last write
        position says nothing about which transition is oldest.
        """
        offline = TensorDictReplayBuffer(
            storage=LazyTensorStorage(10),
            writer=TensorDictMaxValueWriter(rank_key="score"),
        )
        for step in range(15):
            offline.extend(
                TensorDict(
                    {
                        "step": torch.tensor([step]),
                        "score": torch.tensor([float(step * 7 % 15)]),
                    },
                    batch_size=[1],
                )
            )
        target = ReplayBuffer(storage=LazyTensorStorage(100))
        prefill_replay_buffer(target, offline)
        assert torch.equal(target[:]["step"], offline[:]["step"])

    def test_prefill_consuming_sampler_skips_consumed_transitions(self):
        """A dataset with a ``ConsumingSampler`` only hands over unconsumed transitions."""
        offline = ReplayBuffer(
            storage=LazyTensorStorage(10), sampler=ConsumingSampler()
        )
        offline.extend(TensorDict({"step": torch.arange(10)}, batch_size=[10]))
        consumed = set(offline.sample(4)["step"].tolist())
        target = ReplayBuffer(storage=LazyTensorStorage(100))
        prefill_replay_buffer(target, offline)
        copied = target[:]["step"].tolist()
        assert sorted(copied) == sorted(set(range(10)) - consumed)

    def test_prefill_multidim_storage_is_sampled(self):
        """A multi-dimensional dataset storage is still drawn with ``dataset.sample()``.

        Under a fixed seed the copy matches the dataset's own draws of 16, 16
        and 8 transitions, the chunks ``n_samples=40`` and ``chunk_size=16``
        ask for.
        """
        offline = ReplayBuffer(storage=LazyTensorStorage(150, ndim=2))
        offline.extend(
            TensorDict({"step": torch.arange(150).reshape(50, 3)}, batch_size=[50, 3])
        )
        torch.manual_seed(0)
        expected = torch.cat([offline.sample(n)["step"] for n in (16, 16, 8)])
        target = ReplayBuffer(storage=LazyTensorStorage(1000))
        torch.manual_seed(0)
        prefill_replay_buffer(target, offline, n_samples=40, chunk_size=16)
        assert torch.equal(target[:]["step"], expected)

    def test_prefill_respects_chunk_size(self, monkeypatch):
        offline = _make_offline_buffer(n=1000)
        target = ReplayBuffer(storage=LazyTensorStorage(10_000))
        chunk_sizes = []
        extend = target.extend

        def record_extend(data):
            chunk_sizes.append(data.batch_size[0])
            return extend(data)

        monkeypatch.setattr(target, "extend", record_extend)
        prefill_replay_buffer(target, offline, n_samples=250, chunk_size=37)

        assert chunk_sizes == [37, 37, 37, 37, 37, 37, 28]
        assert len(target) == 250

    def test_prefill_string_dataset_uses_chunk_size_as_dataset_batch_size(
        self, monkeypatch
    ):
        offline = _make_offline_buffer(n=100)
        captured = {}

        def fake_d4rl(dataset_id, **kwargs):
            captured["dataset_id"] = dataset_id
            captured["kwargs"] = kwargs
            return offline

        import torchrl.data.datasets.d4rl as d4rl_mod

        monkeypatch.setattr(d4rl_mod, "D4RLExperienceReplay", fake_d4rl)
        target = ReplayBuffer(storage=LazyTensorStorage(1000))
        prefill_replay_buffer(
            target,
            "d4rl:halfcheetah-medium-v2",
            n_samples=20,
            chunk_size=7,
        )
        assert captured["dataset_id"] == "halfcheetah-medium-v2"
        assert captured["kwargs"] == {"batch_size": 7}
        assert len(target) == 20


class TestLoadDataset:
    def test_missing_prefix_raises(self):
        with pytest.raises(ValueError, match="must be prefixed"):
            load_dataset("halfcheetah-medium-v2")

    def test_unknown_prefix_raises(self):
        with pytest.raises(ValueError, match="Unknown dataset source"):
            load_dataset("mujoco:hopper-v0")

    def test_registry_includes_existing_dataset_backends(self):
        expected = {
            "atari",
            "atari_dqn",
            "d4rl",
            "gen_dgrl",
            "lerobot",
            "minari",
            "openml",
            "openx",
            "roboset",
            "vd4rl",
        }
        assert expected.issubset(dataset_utils._DATASET_REGISTRY)

    def test_register_dataset_routes_custom_factory(self):
        captured = {}

        class FakeDataset:
            def __init__(self, dataset_id, **kwargs):
                captured["dataset_id"] = dataset_id
                captured["kwargs"] = kwargs

        prefix = "test_backend"
        dataset_utils._DATASET_REGISTRY.pop(prefix, None)
        try:
            register_dataset(prefix, FakeDataset)
            dataset = load_dataset(f"{prefix}:demo-dataset", batch_size=11)
        finally:
            dataset_utils._DATASET_REGISTRY.pop(prefix, None)
        assert isinstance(dataset, FakeDataset)
        assert captured["dataset_id"] == "demo-dataset"
        assert captured["kwargs"] == {"batch_size": 11}

    def test_registry_routes_non_d4rl_builtin_prefix(self, monkeypatch):
        captured = {}

        class FakeOpenML:
            def __init__(self, dataset_id, **kwargs):
                captured["dataset_id"] = dataset_id
                captured["kwargs"] = kwargs

        class FakeModule:
            OpenMLExperienceReplay = FakeOpenML

        def import_module(name):
            assert name == "torchrl.data.datasets.openml"
            return FakeModule

        monkeypatch.setattr(dataset_utils.importlib, "import_module", import_module)
        load_dataset("openml:iris", batch_size=16)
        assert captured["dataset_id"] == "iris"
        assert captured["kwargs"] == {"batch_size": 16}

    def test_minari_prefix_routes_to_minari(self, monkeypatch):
        captured = {}

        class FakeMinari:
            def __init__(self, dataset_id, **kwargs):
                captured["dataset_id"] = dataset_id
                captured["kwargs"] = kwargs

        import torchrl.data.datasets.minari_data as minari_mod

        monkeypatch.setattr(minari_mod, "MinariExperienceReplay", FakeMinari)
        load_dataset("minari:mujoco/hopper/expert-v0", batch_size=256)
        assert captured["dataset_id"] == "mujoco/hopper/expert-v0"
        assert captured["kwargs"] == {"batch_size": 256}

    def test_d4rl_prefix_routes_to_d4rl(self, monkeypatch):
        captured = {}

        class FakeD4RL:
            def __init__(self, dataset_id, **kwargs):
                captured["dataset_id"] = dataset_id
                captured["kwargs"] = kwargs

        import torchrl.data.datasets.d4rl as d4rl_mod

        monkeypatch.setattr(d4rl_mod, "D4RLExperienceReplay", FakeD4RL)
        load_dataset("d4rl:halfcheetah-medium-v2", split_trajs=True)
        assert captured["dataset_id"] == "halfcheetah-medium-v2"
        assert captured["kwargs"] == {"split_trajs": True}

    def test_string_construction_through_buffer(self, monkeypatch):
        """OfflineToOnlineReplayBuffer resolves string datasets via load_dataset."""
        offline = _make_offline_buffer()

        import torchrl.data.datasets.d4rl as d4rl_mod

        monkeypatch.setattr(
            d4rl_mod, "D4RLExperienceReplay", lambda dataset_id, **kw: offline
        )
        rb = OfflineToOnlineReplayBuffer(
            "d4rl:halfcheetah-medium-v2",
            online_capacity=500,
            batch_size=32,
        )
        assert rb.offline_buffer is offline

    def test_string_construction_forwards_batch_size_to_dataset(self, monkeypatch):
        captured = {}
        offline = _make_offline_buffer()

        def fake_d4rl(dataset_id, **kwargs):
            captured["dataset_id"] = dataset_id
            captured["kwargs"] = kwargs
            return offline

        import torchrl.data.datasets.d4rl as d4rl_mod

        monkeypatch.setattr(d4rl_mod, "D4RLExperienceReplay", fake_d4rl)
        rb = OfflineToOnlineReplayBuffer(
            "d4rl:halfcheetah-medium-v2",
            online_capacity=500,
            batch_size=32,
        )
        assert rb.offline_buffer is offline
        assert captured["dataset_id"] == "halfcheetah-medium-v2"
        assert captured["kwargs"] == {"batch_size": 32}


class _StubTrainer:
    """Minimal stand-in exposing the ``collected_frames`` the anneal hook reads."""

    def __init__(self, collected_frames: int = 0):
        self.collected_frames = collected_frames


class TestOfflineToOnlineReplayBufferHook:
    def test_mixed_replay_aligns_transformed_offline_keys(self):
        from torchrl.envs import RenameTransform
        from torchrl.trainers.algorithms.offline_to_online import (
            OfflineToOnlineReplayBufferHook,
        )

        offline = ReplayBuffer(storage=LazyTensorStorage(4))
        batch = _make_online_data(4)
        batch["observation"].zero_()
        offline.extend(batch.rename_key_("observation", "raw_observation"))
        offline.append_transform(
            RenameTransform(in_keys=["raw_observation"], out_keys=["observation"])
        )
        replay = OfflineToOnlineReplayBuffer(
            offline_dataset=offline,
            online_capacity=4,
            offline_fraction=0.5,
            batch_size=4,
        )
        hook = OfflineToOnlineReplayBufferHook(replay)
        online = _make_online_data(4)
        online["observation"].fill_(1)
        rng = torch.get_rng_state()
        hook.extend(online)
        torch.testing.assert_close(torch.get_rng_state(), rng)
        assert "raw_observation" in offline.storage[0].keys()
        sample = hook.sample(None)
        assert "raw_observation" not in sample.keys()
        torch.testing.assert_close(sample["observation"][:2], torch.zeros(2, 4))
        torch.testing.assert_close(sample["observation"][2:], torch.ones(2, 4))

    @pytest.mark.parametrize("preloaded", [False, True])
    @pytest.mark.parametrize("transformed", [False, True])
    def test_regular_replay_schema_is_deferred(self, preloaded, transformed):
        from torchrl.envs import RenameTransform
        from torchrl.trainers.algorithms.offline_to_online import (
            OfflineToOnlineReplayBufferHook,
        )

        def make_replay():
            return ReplayBuffer(
                storage=LazyTensorStorage(16),
                batch_size=2,
                transform=RenameTransform(
                    in_keys=["raw_observation"],
                    out_keys=["observation"],
                    in_keys_inv=["raw_observation"],
                    out_keys_inv=["observation"],
                )
                if transformed
                else None,
            )

        replay = make_replay()
        batch = _make_online_data(2)
        if preloaded:
            replay.extend(batch)
        rng = torch.get_rng_state()
        hook = OfflineToOnlineReplayBufferHook(replay)
        assert hook.extend(None) is None
        hook.extend(batch)
        hook.extend(batch.clone().set("policy_aux", torch.ones(2, 1)))
        torch.testing.assert_close(torch.get_rng_state(), rng)
        assert len(replay) == 4 + 2 * preloaded
        assert "policy_aux" not in hook.sample(None).keys()
        assert ("raw_observation" in replay.storage[0].keys()) == transformed
        torch.testing.assert_close(replay[:2], batch)

        restored = make_replay()
        OfflineToOnlineReplayBufferHook(restored).load_state_dict(hook.state_dict())
        torch.testing.assert_close(restored.storage[:], replay.storage[:])
        torch.testing.assert_close(restored[:2], batch)

    def test_extend_uses_collector_mask(self):
        from torchrl.trainers.algorithms.offline_to_online import (
            OfflineToOnlineReplayBufferHook,
        )

        offline = _make_offline_buffer()
        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=offline, online_capacity=500, batch_size=16
        )
        hook = OfflineToOnlineReplayBufferHook(rb)
        mask = torch.ones(2, 5, dtype=torch.bool)
        mask[0, 3:] = False  # 2 invalid rows -> 8 valid
        data = TensorDict(
            {
                "observation": torch.randn(2, 5, 4),
                ("collector", "mask"): mask,
            },
            batch_size=[2, 5],
        )
        hook.extend(data)
        assert len(rb.online_buffer) == 8
        # collector bookkeeping is not stored
        assert "collector" not in rb.online_buffer.sample(4).keys()

    def test_state_dict_roundtrip(self):
        from torchrl.trainers.algorithms.offline_to_online import (
            OfflineToOnlineReplayBufferHook,
        )

        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=_make_offline_buffer(), online_capacity=500, batch_size=16
        )
        hook = OfflineToOnlineReplayBufferHook(rb)
        hook.extend(_make_online_data(20))
        rb.anneal(step=50, total_steps=100)

        rb2 = OfflineToOnlineReplayBuffer(
            offline_dataset=_make_offline_buffer(),
            online_capacity=500,
            offline_fraction=0.8,
            batch_size=16,
        )
        hook2 = OfflineToOnlineReplayBufferHook(rb2)
        hook2.load_state_dict(hook.state_dict())
        assert len(rb2.online_buffer) == 20
        assert rb2.offline_fraction == pytest.approx(0.25)

        rb2.anneal(step=50, total_steps=100)
        assert rb2.offline_fraction == pytest.approx(0.25)

    def test_offline_copy_key_writes_flagged_transitions_to_both_members(self):
        members = [
            TensorDictReplayBuffer(
                storage=LazyTensorStorage(16),
                writer=TensorDictRoundRobinWriter(track_generations=True),
            )
            for _ in range(2)
        ]
        replay = ReplayBufferEnsemble(
            *members, routing_key="route", routing_mode="mask", fractions=[0.5, 0.5]
        )
        replay[0].extend(_make_online_data(2))
        hook = OfflineToOnlineReplayBufferHook(replay, offline_copy_key="intervention")
        batch = _make_online_data(4).refine_names("time")
        batch["observation"] = torch.arange(4.0).unsqueeze(-1).expand(4, 4)
        batch.set("intervention", torch.tensor([[True], [False], [True], [False]]))
        batch.set("loc", torch.zeros(4, 2))
        out = hook.extend(batch)
        assert out.names == ["time"]
        assert out["replay_address"].names == ["time", None]
        assert len(replay[1]) == 4
        assert len(replay[0]) == 4
        assert replay[0][2:4]["observation"][:, 0].tolist() == [0.0, 2.0]
        assert out["replay_address", "present"].tolist() == [
            [True, True],
            [False, True],
            [True, True],
            [False, True],
        ]
        assert "loc" not in replay[1][0].keys()

    def test_offline_copies_and_state_dict(self):
        def make_replay(dataset):
            offline = ReplayBuffer(storage=LazyTensorStorage(8))
            offline.extend(dataset)
            return OfflineToOnlineReplayBuffer(
                offline_dataset=offline, online_capacity=8, batch_size=4
            )

        dataset = _make_online_data(4)
        replay = make_replay(dataset)
        hook = OfflineToOnlineReplayBufferHook(
            replay, offline_copy_key=("collector", "human")
        )
        batch = _make_online_data(3)
        batch.set(("collector", "human"), torch.tensor([True, False, True]))
        hook.extend(batch)
        assert len(replay.online_buffer) == 3
        assert len(replay.offline_buffer) == 6
        torch.testing.assert_close(
            replay.offline_buffer[4:]["observation"], batch[[0, 2]]["observation"]
        )
        restored = make_replay(dataset)
        OfflineToOnlineReplayBufferHook(
            restored, offline_copy_key=("collector", "human")
        ).load_state_dict(hook.state_dict())
        torch.testing.assert_close(restored.offline_buffer[:], replay.offline_buffer[:])

    def test_offline_copy_key_requires_mask_routing(self):
        members = [
            TensorDictReplayBuffer(storage=LazyTensorStorage(4)) for _ in range(2)
        ]
        with pytest.raises(ValueError, match="routing_mode='mask'"):
            OfflineToOnlineReplayBufferHook(
                ReplayBufferEnsemble(*members, routing_key="route"),
                offline_copy_key="intervention",
            )


class TestOfflineToOnlineAnnealHook:
    def test_anneal_decays_fraction(self):
        from torchrl.trainers.algorithms.offline_to_online import (
            OfflineToOnlineAnnealHook,
        )

        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=_make_offline_buffer(),
            online_capacity=500,
            offline_fraction=0.8,
            batch_size=16,
        )
        stub = _StubTrainer()
        hook = OfflineToOnlineAnnealHook(stub, rb, anneal_frames=100)

        stub.collected_frames = 0
        hook()
        assert rb.offline_fraction == pytest.approx(0.8)

        stub.collected_frames = 50
        hook()
        assert rb.offline_fraction == pytest.approx(0.4)

        stub.collected_frames = 100
        hook()
        assert rb.offline_fraction == pytest.approx(0.0)

        # clamps at 0 past anneal_frames
        stub.collected_frames = 200
        hook()
        assert rb.offline_fraction == 0.0


class TestOfflineToOnlineTrainer:
    @pytest.mark.parametrize("target_entropy", ["auto", -1.0])
    def test_lazy_collector_supplies_required_action_spec(self, target_entropy):
        from unittest.mock import MagicMock

        from tensordict.nn import NormalParamExtractor, TensorDictModule
        from torchrl.collectors import Collector
        from torchrl.data import Bounded, Composite
        from torchrl.modules import MLP, ProbabilisticActor, TanhNormal, ValueOperator
        from torchrl.objectives import SACLoss, SoftUpdate
        from torchrl.trainers.algorithms.offline_to_online import OfflineToOnlineTrainer

        actor = ProbabilisticActor(
            TensorDictModule(
                torch.nn.Sequential(torch.nn.Linear(3, 4), NormalParamExtractor()),
                in_keys=["observation"],
                out_keys=["loc", "scale"],
            ),
            in_keys=["loc", "scale"],
            distribution_class=TanhNormal,
        )
        loss = SACLoss(
            actor,
            ValueOperator(MLP(5, 1, num_cells=[8]), in_keys=["observation", "action"]),
            target_entropy=target_entropy,
        )
        collector = MagicMock(spec=Collector)
        collector.getattr_env.return_value = Composite(action=Bounded(-1, 1, (2,)))
        factory = MagicMock(return_value=collector)
        trainer = OfflineToOnlineTrainer(
            collector=factory,
            loss_module=loss,
            replay_buffer=ReplayBuffer(storage=LazyTensorStorage(4)),
            target_net_updater=SoftUpdate(loss, tau=0.1),
            enable_logging=False,
        )
        if target_entropy == "auto":
            assert loss.target_entropy == -2
            factory.assert_called_once_with()
            collector.getattr_env.assert_called_once_with("full_action_spec_unbatched")
        else:
            factory.assert_not_called()
        trainer.shutdown()

    def test_lazy_collector_restores_pending_seed(self, tmp_path):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        from torchrl.checkpoint import Checkpoint
        from torchrl.collectors import BaseCollector
        from torchrl.trainers.algorithms.offline_to_online import (
            OfflinePretrainingCollector,
        )

        trainer = SimpleNamespace(
            completed_steps=0,
            offline_steps=0,
            _stop_training=False,
            collected_frames=0,
            total_frames=1,
            save_trainer=MagicMock(),
            collector_policy=torch.nn.Linear(1, 1),
        )
        collector = MagicMock(spec=BaseCollector)
        collector.__iter__.return_value = iter(())
        source_factory = MagicMock()
        source = OfflinePretrainingCollector(trainer, source_factory)
        source.set_seed(23, static_seed=True)
        factory = MagicMock(return_value=collector)
        restored = OfflinePretrainingCollector(trainer, factory)
        checkpoint = Checkpoint()
        checkpoint.register("collector", source)
        checkpoint.save(tmp_path / "pending")
        checkpoint = Checkpoint()
        checkpoint.register("collector", restored)
        checkpoint.load(tmp_path / "pending")
        factory.assert_not_called()
        assert list(restored) == []
        collector.set_seed.assert_called_once_with(23, static_seed=True)
        factory.assert_called_once_with()
        source_factory.assert_not_called()

    @pytest.mark.parametrize("preloaded", [False, True])
    @pytest.mark.parametrize("save_interval", [1, 2])
    @pytest.mark.parametrize("stop_step", [None, 2])
    def test_offline_updates_and_checkpoint_rotation(
        self, tmp_path, preloaded, save_interval, stop_step
    ):
        from torchrl.checkpoint import Checkpoint, CheckpointRotation
        from torchrl.modules import (
            FlowMatchingPolicy,
            MLP,
            OneStepPolicy,
            ValueOperator,
        )
        from torchrl.objectives import FQLLoss, SoftUpdate
        from torchrl.trainers.algorithms.offline_to_online import OfflineToOnlineTrainer

        saved_steps = []

        def metadata(trainer):
            saved_steps.append(trainer.completed_steps)
            return {}

        def make_trainer(offline_steps):
            loss = FQLLoss(
                FlowMatchingPolicy(MLP(6, 2, num_cells=[8]), 2, num_steps=2),
                OneStepPolicy(MLP(5, 2, num_cells=[8]), 2),
                ValueOperator(
                    MLP(5, 1, num_cells=[8]), in_keys=["observation", "action"]
                ),
            )
            replay = ReplayBuffer(storage=LazyTensorStorage(16), batch_size=4)
            batch = _make_online_data(8, obs_dim=3)
            batch["next", "observation"] = torch.randn(8, 3)
            batch["next", "done"] = torch.zeros(8, 1, dtype=torch.bool)
            batch["next", "terminated"] = torch.zeros(8, 1, dtype=torch.bool)
            if preloaded:
                replay.extend(batch)
            trainer = OfflineToOnlineTrainer(
                loss_module=loss,
                optimizer=torch.optim.Adam(loss.parameters(), lr=1e-3),
                replay_buffer=replay,
                target_net_updater=SoftUpdate(loss, tau=0.1),
                offline_steps=offline_steps,
                checkpoint=Checkpoint(),
                checkpoint_rotation=CheckpointRotation(tmp_path, keep_last=2),
                checkpoint_metadata=metadata,
                save_trainer_interval=save_interval,
                enable_logging=False,
                progress_bar=False,
            )
            if not preloaded:
                replay.extend(batch)
            return trainer

        trainer = make_trainer(3)

        def stop_early(step, losses):
            if step == stop_step:
                trainer.request_stop()

        trainer.register_op("post_optim_complete_log", stop_early)
        trainer.train()
        completed = stop_step or 3
        expected_steps = list(range(save_interval, completed, save_interval)) + [
            completed
        ]
        assert saved_steps == expected_steps
        assert trainer.completed_steps == completed
        assert trainer.collected_frames == 0
        assert [
            Checkpoint.manifest(path)["metadata"]["optim_steps"]
            for path in trainer.checkpoint_rotation.checkpoints()
        ] == expected_steps[-2:]
        restored = make_trainer(4)
        restored.load_from_file(tmp_path)
        torch.testing.assert_close(
            restored.loss_module.state_dict(), trainer.loss_module.state_dict()
        )
        restored.train()
        assert restored.completed_steps == 4
        assert saved_steps == expected_steps + [
            step for step in range(completed + 1, 4) if step % save_interval == 0
        ] + [4]

    def test_offline_steps_sample_the_offline_member_of_an_ensemble(self):
        members = [
            TensorDictReplayBuffer(storage=LazyTensorStorage(16)) for _ in range(2)
        ]
        replay = ReplayBufferEnsemble(
            *members,
            routing_key="route",
            routing_mode="mask",
            fractions=[0.5, 0.5],
            batch_size=4,
        )
        batch = _make_online_data(8, obs_dim=3)
        batch["next", "observation"] = torch.randn(8, 3)
        batch["next", "done"] = torch.zeros(8, 1, dtype=torch.bool)
        batch["next", "terminated"] = torch.zeros(8, 1, dtype=torch.bool)
        replay[0].extend(batch)
        loss = FQLLoss(
            FlowMatchingPolicy(MLP(6, 2, num_cells=[8]), 2, num_steps=2),
            OneStepPolicy(MLP(5, 2, num_cells=[8]), 2),
            ValueOperator(MLP(5, 1, num_cells=[8]), in_keys=["observation", "action"]),
        )
        trainer = OfflineToOnlineTrainer(
            loss_module=loss,
            optimizer=torch.optim.Adam(loss.parameters(), lr=1e-3),
            replay_buffer=replay,
            target_net_updater=SoftUpdate(loss, tau=0.1),
            offline_steps=2,
            enable_logging=False,
            progress_bar=False,
        )
        trainer.train()
        assert trainer.completed_steps == 2
        assert len(replay[1]) == 0

    @pytest.mark.skipif(not _LOSS_RUNNABLE, reason="needs a compatible tensordict")
    @pytest.mark.parametrize(
        "buffer_type,has_online",
        [
            (TensorDictReplayBuffer, False),
            (TensorDictReplayBuffer, True),
            (ReplayBuffer, False),
        ],
    )
    def test_training_updates_replay_priorities(self, buffer_type, has_online):
        torch.manual_seed(0)
        actor = ProbabilisticActor(
            TensorDictModule(
                torch.nn.Sequential(torch.nn.Linear(2, 2), NormalParamExtractor()),
                in_keys=["observation"],
                out_keys=["loc", "scale"],
            ),
            in_keys=["loc", "scale"],
            distribution_class=TanhNormal,
            spec=Bounded(-1.0, 1.0, (1,)),
        )
        qvalue = MLP(3, 1, num_cells=[])
        for parameter in qvalue.parameters():
            torch.nn.init.zeros_(parameter)
        loss = SACLoss(
            actor,
            ValueOperator(qvalue, in_keys=["observation", "action"]),
            target_entropy=-1.0,
        )
        demo, online = (
            buffer_type(
                storage=LazyTensorStorage(2),
                sampler=PrioritizedSampler(2, alpha=1.0, beta=1.0),
            )
            for _ in range(2)
        )
        data = TensorDict(
            {
                "observation": torch.zeros(2, 2),
                "action": torch.zeros(2, 1),
                ("next", "observation"): torch.zeros(2, 2),
                ("next", "reward"): torch.tensor([[1.0], [100.0]]),
                ("next", "done"): torch.ones(2, 1, dtype=torch.bool),
                ("next", "terminated"): torch.ones(2, 1, dtype=torch.bool),
            },
            [2],
        )
        demo.extend(data)
        if has_online:
            online.extend(data)
        replay = ReplayBufferEnsemble(
            demo,
            online,
            routing_key="route",
            routing_mode="mask",
            fractions=[0.5, 0.5],
            batch_size=32,
        )
        trainer = OfflineToOnlineTrainer(
            loss_module=loss,
            optimizer=torch.optim.Adam(loss.parameters(), lr=1e-3),
            replay_buffer=replay,
            target_net_updater=SoftUpdate(loss, tau=0.1),
            offline_steps=1,
            enable_logging=False,
            progress_bar=False,
        )
        trainer.train()
        # With zero Q-values and terminal transitions, reward determines TD error.
        for member in (demo, online) if has_online else (demo,):
            index = member.sample(1024, return_info=True)[1]["index"]
            assert (index == 1).float().mean() > 0.95

    def test_offline_only_sample_applies_ensemble_transform(self):
        replay = ReplayBufferEnsemble(
            TensorDictReplayBuffer(storage=LazyTensorStorage(16)),
            TensorDictReplayBuffer(storage=LazyTensorStorage(16)),
            routing_key="route",
            routing_mode="mask",
            fractions=[0.5, 0.5],
            batch_size=4,
            transform=RewardScaling(loc=0.0, scale=10.0, in_keys=["reward"]),
        )
        replay[0].extend(TensorDict(reward=torch.ones(8, 1), batch_size=[8]))
        hook = OfflineToOnlineReplayBufferHook(replay)

        offline_only = hook.sample(None)
        replay[1].extend(TensorDict(reward=torch.ones(8, 1), batch_size=[8]))
        mixed = hook.sample(None)

        assert offline_only["reward"].reshape(-1).tolist() == [10.0] * 4
        assert mixed["reward"].reshape(-1).tolist() == [10.0] * 4

    def test_online_requires_collector(self):
        from torchrl.trainers.algorithms.offline_to_online import OfflineToOnlineTrainer

        plain = ReplayBuffer(storage=LazyTensorStorage(100))
        with pytest.raises(ValueError, match="Online training requires a collector"):
            OfflineToOnlineTrainer(
                collector=None,
                total_frames=1,
                frame_skip=1,
                optim_steps_per_batch=1,
                loss_module=None,
                replay_buffer=plain,
            )

    def test_constructor_exposes_sac_key_and_logging_kwargs(self):
        from torchrl.trainers.algorithms.offline_to_online import OfflineToOnlineTrainer

        parameters = inspect.signature(OfflineToOnlineTrainer).parameters
        for name in (
            "log_rewards",
            "log_actions",
            "log_observations",
            "log_timings",
            "auto_log_optim_steps",
            "done_key",
            "terminated_key",
            "reward_key",
            "episode_reward_key",
            "action_key",
            "observation_key",
        ):
            assert name in parameters

    @pytest.mark.skipif(
        not _CONFIGS_AVAILABLE,
        reason="Config system requires hydra-core and omegaconf",
    )
    def test_config_registered(self):
        from torchrl.trainers.algorithms.configs import OfflineToOnlineTrainerConfig

        assert OfflineToOnlineTrainerConfig._target_.endswith(
            "_make_offline_to_online_trainer"
        )

    def test_hooks_drive_offline_online_flow(self):
        """The three hooks together grow the online buffer, keep the mixed batch
        flat, and anneal the offline fraction -- the data path the trainer runs,
        exercised without a loss so it is independent of the SAC/tensordict
        version."""
        from torchrl.trainers.algorithms.offline_to_online import (
            OfflineToOnlineAnnealHook,
            OfflineToOnlineReplayBufferHook,
        )

        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=_make_offline_buffer(),
            online_capacity=500,
            offline_fraction=0.5,
            batch_size=16,
        )
        rb_hook = OfflineToOnlineReplayBufferHook(rb, batch_size=16, device="cpu")
        stub = _StubTrainer()
        anneal = OfflineToOnlineAnnealHook(stub, rb, anneal_frames=100)

        for step in (20, 40, 60, 80, 100):
            rb_hook.extend(_make_online_data(20))  # pre_epoch
            sample = rb_hook.sample(None)  # process_optim_batch
            assert sample.batch_size == torch.Size([16])
            stub.collected_frames = step
            anneal()  # post_steps

        assert len(rb.online_buffer) == 100
        assert rb.offline_fraction == pytest.approx(0.0)

    @pytest.mark.skipif(
        not (_has_gym and _LOSS_RUNNABLE),
        reason="needs gym and a tensordict supporting to_module(preserve_module_state)",
    )
    @pytest.mark.parametrize(
        "offline_cls, enable_logging",
        [(ReplayBuffer, False), (TensorDictReplayBuffer, True)],
    )
    @pytest.mark.parametrize("offline_schema", ["env", "dataset"])
    def test_train_grows_online_and_anneals(
        self, tmp_path, offline_cls, enable_logging, offline_schema
    ):
        import warnings

        from tensordict.nn import NormalParamExtractor, TensorDictModule
        from torch import nn

        from torchrl.collectors import Collector
        from torchrl.envs import SelectTransform
        from torchrl.envs.libs.gym import GymEnv
        from torchrl.modules import MLP, ProbabilisticActor, TanhNormal, ValueOperator
        from torchrl.objectives import SACLoss, SoftUpdate
        from torchrl.trainers.algorithms.offline_to_online import OfflineToOnlineTrainer

        torch.manual_seed(0)
        env = GymEnv(PENDULUM_VERSIONED())
        obs_dim = env.observation_spec["observation"].shape[-1]
        action_dim = env.action_spec.shape[-1]

        actor_net = nn.Sequential(
            MLP(in_features=obs_dim, out_features=2 * action_dim, num_cells=[32, 32]),
            NormalParamExtractor(),
        )
        actor_module = TensorDictModule(
            actor_net, in_keys=["observation"], out_keys=["loc", "scale"]
        )
        actor = ProbabilisticActor(
            module=actor_module,
            in_keys=["loc", "scale"],
            spec=env.action_spec,
            distribution_class=TanhNormal,
            distribution_kwargs={
                "low": env.action_spec.space.low,
                "high": env.action_spec.space.high,
            },
            return_log_prob=True,
        )
        qvalue = ValueOperator(
            MLP(in_features=obs_dim + action_dim, out_features=1, num_cells=[32, 32]),
            in_keys=["observation", "action"],
            out_keys=["state_action_value"],
        )

        loss = SACLoss(actor_network=actor, qvalue_network=qvalue)
        loss.make_value_estimator(gamma=0.99)
        target_updater = SoftUpdate(loss, eps=0.99)

        total_frames = 60
        frames_per_batch = 20
        collector = Collector(
            env,
            actor,
            frames_per_batch=frames_per_batch,
            total_frames=total_frames,
            init_random_frames=0,
        )

        # Seed an offline dataset from the same env (no Minari/D4RL required).
        # "env" stores the online transition keys only. "dataset" also stores
        # fields the online rollouts lack, as Minari/D4RL do, and selects the
        # transition fields SAC reads, as the example does.
        data = env.rollout(50).reshape(-1).exclude("collector")
        offline = offline_cls(storage=LazyTensorStorage(200))
        if offline_schema == "dataset":
            data["episode"] = torch.zeros(data.shape, dtype=torch.long)
            data["info", "qpos"] = torch.randn(*data.shape, 3)
        offline.extend(data)
        if offline_schema == "dataset":
            offline.append_transform(
                SelectTransform(
                    "observation",
                    "action",
                    ("next", "observation"),
                    ("next", "reward"),
                    ("next", "done"),
                    ("next", "terminated"),
                    keep_rewards=False,
                    keep_dones=False,
                )
            )

        rb = OfflineToOnlineReplayBuffer(
            offline_dataset=offline,
            online_capacity=200,
            offline_fraction=0.5,
            batch_size=16,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            trainer = OfflineToOnlineTrainer(
                collector=collector,
                total_frames=total_frames,
                frame_skip=1,
                optim_steps_per_batch=1,
                loss_module=loss,
                replay_buffer=rb,
                anneal_frames=total_frames,
                optimizer=torch.optim.Adam(loss.parameters(), lr=1e-3),
                target_net_updater=target_updater,
                progress_bar=False,
                enable_logging=enable_logging,
                # This env has no RewardSum, so there is no episode return.
                log_rewards=False,
            )
            # extend (pre_epoch), sample (process_optim_batch), anneal (post_steps)
            assert len(trainer._pre_epoch_ops) >= 1
            assert len(trainer._process_optim_batch_ops) >= 1
            assert len(trainer._post_steps_ops) >= 1

            trainer.train()

        # Online experience accumulated and the offline fraction annealed away.
        assert len(rb.online_buffer) > 0
        assert rb.offline_fraction < 0.5

    @pytest.mark.skipif(
        not _LOSS_RUNNABLE,
        reason="needs a tensordict supporting to_module(preserve_module_state)",
    )
    def test_scheduled_updates_sync_collector_after_offline_steps(self):
        torch.manual_seed(0)
        dim = 7
        actor = ProbabilisticActor(
            TensorDictModule(
                torch.nn.Sequential(
                    torch.nn.Linear(dim, 2 * dim), NormalParamExtractor()
                ),
                in_keys=["observation"],
                out_keys=["loc", "scale"],
            ),
            in_keys=["loc", "scale"],
            distribution_class=TanhNormal,
            spec=Bounded(-1.0, 1.0, (dim,)),
        )
        loss = SACLoss(
            actor,
            ValueOperator(
                MLP(2 * dim, 1, num_cells=[8]), in_keys=["observation", "action"]
            ),
        )
        loss.make_value_estimator(gamma=0.9)
        policy = TensorDictSequential(
            actor, AdditiveGaussianModule(Bounded(-1.0, 1.0, (dim,)), sigma_init=0.1)
        )
        replay = TensorDictReplayBuffer(storage=LazyTensorStorage(64), batch_size=4)
        for data in Collector(
            ContinuousActionVecMockEnv(),
            deepcopy(policy),
            frames_per_batch=8,
            total_frames=8,
            auto_register_policy_transforms=True,
        ):
            replay.extend(data.reshape(-1))
        remote_policy = deepcopy(policy)
        trainer = OfflineToOnlineTrainer(
            collector=Collector(
                ContinuousActionVecMockEnv(),
                remote_policy,
                frames_per_batch=4,
                total_frames=8,
                auto_register_policy_transforms=True,
            ),
            total_frames=8,
            loss_module=loss,
            replay_buffer=replay,
            optimization_stepper=SACOptimizationStepper(
                torch.optim.SGD(
                    loss.qvalue_network_params.flatten_keys().values(), lr=0.1
                ),
                torch.optim.SGD(
                    loss.actor_network_params.flatten_keys().values(), lr=0.1
                ),
                actor_update_interval=2,
            ),
            collector_policy=policy,
            target_net_updater=SoftUpdate(loss, tau=0.1),
            offline_steps=2,
            batch_size=4,
            enable_logging=False,
            progress_bar=False,
        )
        initial = deepcopy(policy.state_dict())
        params = loss.actor_network_params
        snapshots = [params.detach().clone()]
        trainer.register_op(
            "post_optim", lambda: snapshots.append(params.detach().clone())
        )
        trainer.train()
        assert [not (a == b).all() for a, b in zip(snapshots, snapshots[1:])] == [
            True,
            False,
            True,
            False,
        ]
        assert any(
            not torch.equal(value, initial[key])
            for key, value in policy.state_dict().items()
        )
        torch.testing.assert_close(remote_policy.state_dict(), policy.state_dict())


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
