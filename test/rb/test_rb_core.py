# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import contextlib
import doctest
import functools
import json
import math
import pickle
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from unittest.mock import Mock

import pytest
import torch
import torchrl
from _rb_common import (
    _episode_data,
    _ReplayRowsExporter,
    OLD_TORCH,
    ReplayBufferRNG,
    TensorDictReplayBufferRNG,
)
from tensordict import assert_allclose_td, TensorDict, TensorDictBase
from torch import multiprocessing as mp
from torch.utils.data import ConcatDataset, DataLoader
from torchrl._utils import rl_warnings
from torchrl.data import (
    PrioritizedReplayBuffer,
    RateLimitedReplayBuffer,
    ReplayBuffer,
    ReplayBufferEnsemble,
    Sequence,
    StorageDataset,
    SubgoalTriplet,
    tensordict_collate,
    TensorDictPrioritizedReplayBuffer,
    TensorDictReplayBuffer,
)
from torchrl.data.replay_buffers.sample_units import SampleUnit, Transition
from torchrl.data.replay_buffers.samplers import (
    ConsumingSampler,
    PrioritizedSampler,
    RandomSampler,
    SamplerEnsemble,
    SamplerWithoutReplacement,
    SliceSampler,
)
from torchrl.data.replay_buffers.storages import (
    LazyMemmapStorage,
    LazyTensorStorage,
    ListStorage,
    TensorStorage,
)
from torchrl.data.replay_buffers.writers import (
    ImmutableDatasetWriter,
    RoundRobinWriter,
    TensorDictRoundRobinWriter,
)
from torchrl.envs.transforms.transforms import RenameTransform, Transform
from torchrl.objectives.llm import MCAdvantage


class _UnshareableWriteStateTransform(Transform):
    requires_shared_write_state = True

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        return tensordict

    def _inv_call(self, tensordict: TensorDictBase) -> TensorDictBase:
        return tensordict


def test_replay_buffer_direct_service_client_is_identity():
    replay_buffer = ReplayBuffer(storage=ListStorage(4), service_backend="direct")
    assert replay_buffer.client() is replay_buffer
    assert replay_buffer.start() is replay_buffer
    assert replay_buffer.service_backend == "direct"
    assert replay_buffer.is_alive
    replay_buffer.shutdown()
    assert not replay_buffer.is_alive
    replay_buffer.shutdown()


def test_replay_buffer_read_write_all_in_order():
    rb = TensorDictReplayBuffer(storage=LazyTensorStorage(6))
    rb_slice = TensorDictReplayBuffer(storage=LazyTensorStorage(6))
    data = TensorDict({"obs": torch.arange(6), "reward": torch.zeros(6)}, [6])
    rb.extend(data)
    rb_slice.extend(data.clone())

    all_data = rb.read_all_in_order()
    assert_allclose_td(all_data, rb[:])
    assert all_data["obs"].tolist() == list(range(6))
    all_data["value_target"] = all_data["obs"] + 1
    rb.write_all(all_data)
    rb_slice[:] = all_data.clone()

    updated = rb.read_all_in_order()
    assert_allclose_td(updated, rb[:])
    assert_allclose_td(updated, rb_slice[:])
    assert updated["value_target"].tolist() == list(range(1, 7))


def test_replay_buffer_read_write_all_in_order_with_end():
    rb = TensorDictReplayBuffer(storage=LazyTensorStorage(10))
    rb_slice = TensorDictReplayBuffer(storage=LazyTensorStorage(10))
    rb.extend(TensorDict({"obs": torch.arange(6)}, [6]))
    rb_slice.extend(TensorDict({"obs": torch.arange(6)}, [6]))

    partial = rb.read_all_in_order(end=3)
    assert_allclose_td(partial, rb[:3])
    partial["obs"] = partial["obs"] + 10
    rb.write_all(partial, end=3)
    rb_slice[:3] = partial.clone()

    updated = rb.read_all_in_order()
    assert_allclose_td(updated, rb_slice[:])
    assert updated["obs"].tolist() == [10, 11, 12, 3, 4, 5]


def test_storage_mutation_revision_for_buffer_write_paths():
    rb = TensorDictReplayBuffer(storage=LazyTensorStorage(8))
    assert rb.storage._mutation_revision == 0

    rb.extend(TensorDict({"obs": torch.arange(4)}, [4]))
    revision = rb.storage._mutation_revision
    assert revision == 1

    rb[0] = TensorDict({"obs": torch.tensor(10)}, [])
    assert rb.storage._mutation_revision == revision + 1
    revision += 1

    rb.set_at_("obs", torch.tensor([11]), torch.tensor([1]))
    assert rb.storage._mutation_revision == revision + 1
    revision += 1

    rb.set_("obs", torch.arange(4) + 20)
    assert rb.storage._mutation_revision == revision + 1
    revision += 1

    rb.update_(TensorDict({"obs": torch.arange(4) + 30}, [4]))
    assert rb.storage._mutation_revision == revision + 1
    revision += 1

    state = rb.state_dict()
    rb.load_state_dict(state)
    assert rb.storage._mutation_revision == revision + 1
    revision += 1

    rb.empty()
    assert rb.storage._mutation_revision == revision + 1


def test_replay_buffer_read_write_all_in_order_matches_full_slice_ndim2():
    rb = TensorDictReplayBuffer(storage=LazyTensorStorage(6, ndim=2))
    rb_slice = TensorDictReplayBuffer(storage=LazyTensorStorage(6, ndim=2))
    data = TensorDict(
        {"obs": torch.arange(6).reshape(2, 3), "reward": torch.zeros(2, 3)},
        [2, 3],
    )
    rb.extend(data)
    rb_slice.extend(data.clone())

    all_data = rb.read_all_in_order()
    assert_allclose_td(all_data, rb[:])
    all_data["value_target"] = all_data["obs"] + 1
    rb.write_all(all_data)
    rb_slice[:] = all_data.clone()

    assert_allclose_td(rb.read_all_in_order(), rb[:])
    assert_allclose_td(rb.read_all_in_order(), rb_slice[:])


def test_replay_buffer_share_auto_shares_write_stateful_transform():
    transform = MCAdvantage(grpo_size=2, prompt_key="group_id", trajectory_return="sum")
    rb = ReplayBuffer(storage=ListStorage(10))
    rb.append_transform(transform)
    assert not transform.is_shared
    rb.share()
    assert transform.is_shared


def test_replay_buffer_append_transform_shares_when_buffer_is_shared():
    transform = MCAdvantage(grpo_size=2, prompt_key="group_id", trajectory_return="sum")
    rb = ReplayBuffer(storage=ListStorage(10), shared=True)
    rb.append_transform(transform)
    assert transform.is_shared


def test_replay_buffer_insert_transform_shares_when_buffer_is_shared():
    transform = MCAdvantage(grpo_size=2, prompt_key="group_id", trajectory_return="sum")
    rb = ReplayBuffer(storage=ListStorage(10), shared=True)
    rb.insert_transform(0, transform)
    assert transform.is_shared


def test_replay_buffer_share_rejects_unshareable_write_stateful_transform():
    transform = _UnshareableWriteStateTransform()
    rb = ReplayBuffer(storage=ListStorage(10))
    rb.append_transform(transform)
    with pytest.raises(RuntimeError, match="write state"):
        rb.share()


def test_replay_buffer_append_transform_rejects_unshareable_when_shared():
    transform = _UnshareableWriteStateTransform()
    rb = ReplayBuffer(storage=ListStorage(10), shared=True)
    with pytest.raises(RuntimeError, match="write state"):
        rb.append_transform(transform)


def test_replay_buffer_insert_transform_rejects_unshareable_when_shared():
    transform = _UnshareableWriteStateTransform()
    rb = ReplayBuffer(storage=ListStorage(10), shared=True)
    with pytest.raises(RuntimeError, match="write state"):
        rb.insert_transform(0, transform)


def _sample_in_child(rb, queue):
    queue.put(rb.sample().tolist())


def _sample_batches_in_child(rb, queue):
    queue.put([rb.sample().tolist() for _ in range(3)])


class _SlowGetStorage(LazyTensorStorage):
    def get(self, index):
        time.sleep(1.0)
        return super().get(index)


class TestRNG:
    def test_generator_state_survives_spawn(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(100),
            batch_size=8,
            generator=torch.Generator().manual_seed(0),
        )
        rb.extend(torch.arange(100))
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        process = ctx.Process(target=_sample_in_child, args=(rb, queue))
        process.start()
        try:
            assert queue.get(timeout=120) == rb.sample().tolist()
        finally:
            process.join()

    def test_prefetch_queue_is_not_copied_to_spawned_process(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(1000),
            batch_size=8,
            prefetch=3,
            generator=torch.Generator().manual_seed(0),
        )
        rb.extend(torch.arange(1000))
        rb.sample()
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        process = ctx.Process(target=_sample_batches_in_child, args=(rb, queue))
        process.start()
        try:
            child = queue.get(timeout=120)
        finally:
            process.join()
        queued = [rb.sample().tolist() for _ in range(3)]
        assert len(child) == 3
        assert child != queued

    def test_rb_rng(self):
        state = torch.random.get_rng_state()
        rb = ReplayBufferRNG(
            sampler=RandomSampler(), storage=LazyTensorStorage(100), delayed_init=False
        )
        assert rb.initialized
        rb.extend(torch.arange(100))
        rb._rng.set_state(state)
        a = rb.sample(32)
        rb._rng.set_state(state)
        b = rb.sample(32)
        assert (a == b).all()
        c = rb.sample(32)
        assert (a != c).any()

    def test_prb_rng(self):
        state = torch.random.get_rng_state()
        rb = ReplayBuffer(
            sampler=PrioritizedSampler(100, 1.0, 1.0),
            storage=LazyTensorStorage(100),
            generator=torch.Generator(),
        )
        rb.extend(torch.arange(100))
        rb.update_priority(index=torch.arange(100), priority=torch.arange(1, 101))

        rb._rng.set_state(state)
        a = rb.sample(32)

        rb._rng.set_state(state)
        b = rb.sample(32)
        assert (a == b).all()

        c = rb.sample(32)
        assert (a != c).any()

    def test_slice_rng(self):
        state = torch.random.get_rng_state()
        rb = ReplayBuffer(
            sampler=SliceSampler(num_slices=4),
            storage=LazyTensorStorage(100),
            generator=torch.Generator(),
        )
        done = torch.zeros(100, 1, dtype=torch.bool)
        done[49] = 1
        done[-1] = 1
        data = TensorDict(
            {
                "data": torch.arange(100),
                ("next", "done"): done,
            },
            batch_size=[100],
        )
        rb.extend(data)

        rb._rng.set_state(state)
        a = rb.sample(32)

        rb._rng.set_state(state)
        b = rb.sample(32)
        assert (a == b).all()

        c = rb.sample(32)
        assert (a != c).any()

    def test_rng_state_dict(self):
        state = torch.random.get_rng_state()
        rb = ReplayBufferRNG(sampler=RandomSampler(), storage=LazyTensorStorage(100))
        rb.extend(torch.arange(100))
        rb._rng.set_state(state)
        sd = rb.state_dict()
        assert sd.get("_rng") is not None
        a = rb.sample(32)

        rb.load_state_dict(sd)
        b = rb.sample(32)
        assert (a == b).all()
        c = rb.sample(32)
        assert (a != c).any()

    def test_rng_dumps(self, tmpdir):
        state = torch.random.get_rng_state()
        rb = ReplayBufferRNG(sampler=RandomSampler(), storage=LazyTensorStorage(100))
        rb.extend(torch.arange(100))
        rb._rng.set_state(state)
        rb.dumps(tmpdir)
        a = rb.sample(32)

        rb.loads(tmpdir)
        b = rb.sample(32)
        assert (a == b).all()
        c = rb.sample(32)
        assert (a != c).any()


@pytest.mark.parametrize(
    "rbtype,storage",
    [
        (ReplayBuffer, None),
        (ReplayBuffer, ListStorage),
        (ReplayBufferRNG, None),
        (ReplayBufferRNG, ListStorage),
        (PrioritizedReplayBuffer, None),
        (PrioritizedReplayBuffer, ListStorage),
        (TensorDictReplayBuffer, None),
        (TensorDictReplayBuffer, ListStorage),
        (TensorDictReplayBuffer, LazyTensorStorage),
        (TensorDictReplayBuffer, LazyMemmapStorage),
        (TensorDictReplayBufferRNG, None),
        (TensorDictReplayBufferRNG, ListStorage),
        (TensorDictReplayBufferRNG, LazyTensorStorage),
        (TensorDictReplayBufferRNG, LazyMemmapStorage),
        (TensorDictPrioritizedReplayBuffer, None),
        (TensorDictPrioritizedReplayBuffer, ListStorage),
        (TensorDictPrioritizedReplayBuffer, LazyTensorStorage),
        (TensorDictPrioritizedReplayBuffer, LazyMemmapStorage),
    ],
)
@pytest.mark.parametrize("size", [3, 5, 100])
@pytest.mark.parametrize("prefetch", [0])
class TestBuffers:
    default_constr = {
        ReplayBuffer: ReplayBuffer,
        PrioritizedReplayBuffer: functools.partial(
            PrioritizedReplayBuffer, alpha=0.8, beta=0.9
        ),
        TensorDictReplayBuffer: TensorDictReplayBuffer,
        TensorDictPrioritizedReplayBuffer: functools.partial(
            TensorDictPrioritizedReplayBuffer, alpha=0.8, beta=0.9
        ),
        TensorDictReplayBufferRNG: TensorDictReplayBufferRNG,
        ReplayBufferRNG: ReplayBufferRNG,
    }

    def _get_rb(self, rbtype, size, storage, prefetch):
        if storage is not None:
            storage = storage(size)
        rb = self.default_constr[rbtype](
            storage=storage, prefetch=prefetch, batch_size=3
        )
        return rb

    def _get_datum(self, rbtype):
        if rbtype in (ReplayBuffer, ReplayBufferRNG):
            data = torch.randint(100, (1,))
        elif rbtype is PrioritizedReplayBuffer:
            data = torch.randint(100, (1,))
        elif rbtype in (TensorDictReplayBuffer, TensorDictReplayBufferRNG):
            data = TensorDict({"a": torch.randint(100, (1,))}, [])
        elif rbtype is TensorDictPrioritizedReplayBuffer:
            data = TensorDict({"a": torch.randint(100, (1,))}, [])
        else:
            raise NotImplementedError(rbtype)
        return data

    def _get_data(self, rbtype, size):
        if rbtype in (ReplayBuffer, ReplayBufferRNG):
            data = [torch.randint(100, (1,)) for _ in range(size)]
        elif rbtype is PrioritizedReplayBuffer:
            data = [torch.randint(100, (1,)) for _ in range(size)]
        elif rbtype in (TensorDictReplayBuffer, TensorDictReplayBufferRNG):
            data = TensorDict(
                {
                    "a": torch.randint(100, (size,)),
                    "b": TensorDict({"c": torch.randint(100, (size,))}, [size]),
                },
                [size],
            )
        elif rbtype is TensorDictPrioritizedReplayBuffer:
            data = TensorDict(
                {
                    "a": torch.randint(100, (size,)),
                    "b": TensorDict({"c": torch.randint(100, (size,))}, [size]),
                },
                [size],
            )
        else:
            raise NotImplementedError(rbtype)
        return data

    def test_cursor_position2(self, rbtype, storage, size, prefetch):
        torch.manual_seed(0)
        rb = self._get_rb(rbtype, storage=storage, size=size, prefetch=prefetch)
        batch1 = self._get_data(rbtype, size=5)
        cond = (
            OLD_TORCH and size < len(batch1) and isinstance(rb.storage, TensorStorage)
        )
        with (
            pytest.warns(
                UserWarning,
                match="A cursor of length superior to the storage capacity was provided",
            )
            if cond
            else contextlib.nullcontext()
        ):
            rb.extend(batch1)

        # Added fewer data than storage max size
        if size > 5 or storage is None:
            assert rb.writer._cursor == 5
        # Added more data than storage max size
        elif size < 5:
            assert rb.writer._cursor == 5 - size
        # Added as data as storage max size
        else:
            assert rb.writer._cursor == 0
            batch2 = self._get_data(rbtype, size=size - 1)
            rb.extend(batch2)
            assert rb.writer._cursor == size - 1

    def test_add(self, rbtype, storage, size, prefetch):
        torch.manual_seed(0)
        rb = self._get_rb(rbtype, storage=storage, size=size, prefetch=prefetch)
        data = self._get_datum(rbtype)
        rb.add(data)
        s = rb.sample(1)[0]
        if isinstance(s, TensorDictBase):
            s = s.select(*data.keys(True), strict=False)
            data = data.select(*s.keys(True), strict=False)
            assert (s == data).all()
            assert list(s.keys(True, True))
        else:
            assert (s == data).all()

    def test_empty(self, rbtype, storage, size, prefetch):
        torch.manual_seed(0)
        rb = self._get_rb(rbtype, storage=storage, size=size, prefetch=prefetch)
        data = self._get_datum(rbtype)
        for _ in range(2):
            rb.add(data)
            s = rb.sample(1)[0]
            if isinstance(s, TensorDictBase):
                s = s.select(*data.keys(True), strict=False)
                data = data.select(*s.keys(True), strict=False)
                assert (s == data).all()
                assert list(s.keys(True, True))
            else:
                assert (s == data).all()
            rb.empty()
            with pytest.raises(
                RuntimeError, match="Cannot sample from an empty storage"
            ):
                rb.sample()

    def test_extend(self, rbtype, storage, size, prefetch):
        torch.manual_seed(0)
        rb = self._get_rb(rbtype, storage=storage, size=size, prefetch=prefetch)
        data = self._get_data(rbtype, size=5)
        cond = OLD_TORCH and size < len(data) and isinstance(rb.storage, TensorStorage)
        with (
            pytest.warns(
                UserWarning,
                match="A cursor of length superior to the storage capacity was provided",
            )
            if cond
            else contextlib.nullcontext()
        ):
            rb.extend(data)
        length = len(rb)
        for d in data[-length:]:
            for b in rb.storage:
                if isinstance(b, TensorDictBase):
                    keys = set(d.keys()).intersection(b.keys())
                    b = b.exclude("index").select(*keys, strict=False)
                    keys = set(d.keys()).intersection(b.keys())
                    d = d.select(*keys, strict=False)

                value = b == d
                if isinstance(value, (torch.Tensor, TensorDictBase)):
                    value = value.all()
                if value:
                    break
            else:
                raise RuntimeError("did not find match")

    def test_sample(self, rbtype, storage, size, prefetch):
        torch.manual_seed(0)
        rb = self._get_rb(rbtype, storage=storage, size=size, prefetch=prefetch)
        data = self._get_data(rbtype, size=5)
        cond = OLD_TORCH and size < len(data) and isinstance(rb.storage, TensorStorage)
        with (
            pytest.warns(
                UserWarning,
                match="A cursor of length superior to the storage capacity was provided",
            )
            if cond
            else contextlib.nullcontext()
        ):
            rb.extend(data)
        new_data = rb.sample()
        if not isinstance(new_data, (torch.Tensor, TensorDictBase)):
            new_data = new_data[0]

        for d in new_data:
            for b in data:
                if isinstance(b, TensorDictBase):
                    keys = set(d.keys()).intersection(b.keys())
                    b = b.exclude("index").select(*keys, strict=False)
                    keys = set(d.keys()).intersection(b.keys())
                    d = d.select(*keys, strict=False)

                value = b == d
                if isinstance(value, (torch.Tensor, TensorDictBase)):
                    value = value.all()
                if value:
                    break
            else:
                raise RuntimeError("did not find matching value")

    def test_index(self, rbtype, storage, size, prefetch):
        torch.manual_seed(0)
        rb = self._get_rb(rbtype, storage=storage, size=size, prefetch=prefetch)
        data = self._get_data(rbtype, size=5)
        cond = OLD_TORCH and size < len(data) and isinstance(rb.storage, TensorStorage)
        with (
            pytest.warns(
                UserWarning,
                match="A cursor of length superior to the storage capacity was provided",
            )
            if cond
            else contextlib.nullcontext()
        ):
            rb.extend(data)
        d1 = rb[2]
        d2 = rb.storage[2]
        if type(d1) is not type(d2):
            d1 = d1[0]
        b = d1 == d2
        if not isinstance(b, bool):
            b = b.all()
        assert b

    def test_index_nonfull(self, rbtype, storage, size, prefetch):
        # checks that indexing the buffer before it's full gives the accurate view of the data
        rb = self._get_rb(rbtype, storage=storage, size=size, prefetch=prefetch)
        data = self._get_data(rbtype, size=size - 1)
        rb.extend(data)
        assert len(rb[: size - 1]) == size - 1
        assert len(rb[size - 2 :]) == 1


def test_replay_buffer_set_at_():
    """Tests that set_at_ writes through to storage in-place."""
    rb = ReplayBuffer(
        storage=LazyTensorStorage(10),
        batch_size=5,
    )
    data = TensorDict({"a": torch.zeros(10), "b": torch.ones(10)}, batch_size=[10])
    rb.extend(data)
    # Modify key "a" at indices [2, 5]
    rb.set_at_("a", torch.tensor([99.0, 99.0]), torch.tensor([2, 5]))
    assert rb["a"][2] == 99.0
    assert rb["a"][5] == 99.0
    assert rb["a"][0] == 0.0  # unchanged
    assert rb["b"][2] == 1.0  # other key unchanged


def test_replay_buffer_set_():
    """Tests that set_ writes through to storage in-place."""
    rb = ReplayBuffer(
        storage=LazyTensorStorage(10),
        batch_size=5,
    )
    data = TensorDict({"a": torch.zeros(10), "b": torch.ones(10)}, batch_size=[10])
    rb.extend(data)
    rb.set_("a", torch.full((10,), 42.0))
    assert (rb["a"] == 42.0).all()
    assert (rb["b"] == 1.0).all()  # other key unchanged


def test_replay_buffer_update_():
    """Tests that update_ writes through to storage in-place."""
    rb = ReplayBuffer(
        storage=LazyTensorStorage(10),
        batch_size=5,
    )
    data = TensorDict({"a": torch.zeros(10), "b": torch.ones(10)}, batch_size=[10])
    rb.extend(data)
    update = TensorDict(
        {"a": torch.full((10,), 7.0), "b": torch.full((10,), 8.0)},
        batch_size=[10],
    )
    rb.update_(update)
    assert (rb["a"] == 7.0).all()
    assert (rb["b"] == 8.0).all()


def test_multi_loops():
    """Tests that one can iterate multiple times over a buffer without rep."""
    rb = ReplayBuffer(
        batch_size=5, storage=ListStorage(10), sampler=SamplerWithoutReplacement()
    )
    rb.extend(torch.zeros(10))
    for i, d in enumerate(rb):  # noqa: B007
        assert (d == 0).all()
    assert i == 1
    for i, d in enumerate(rb):  # noqa: B007
        assert (d == 0).all()
    assert i == 1


def test_batch_errors():
    """Tests error messages related to batch-size"""
    rb = ReplayBuffer(
        storage=ListStorage(10), sampler=SamplerWithoutReplacement(drop_last=False)
    )
    rb.extend(torch.zeros(10))
    rb.sample(3)  # that works
    with pytest.raises(
        RuntimeError,
        match="Cannot iterate over the replay buffer. Batch_size was not specified",
    ):
        for _ in rb:
            pass
    with pytest.raises(RuntimeError, match="batch_size not specified"):
        rb.sample()
    with pytest.raises(ValueError, match="Samplers with drop_last=True"):
        ReplayBuffer(
            storage=ListStorage(10), sampler=SamplerWithoutReplacement(drop_last=True)
        )
    # that works
    ReplayBuffer(
        storage=ListStorage(10),
    )
    rb = ReplayBuffer(
        storage=ListStorage(10),
        sampler=SamplerWithoutReplacement(drop_last=False),
        batch_size=3,
    )
    rb.extend(torch.zeros(10))
    for _ in rb:
        pass
    rb.sample()


@pytest.mark.skipif(not torchrl._utils.RL_WARNINGS, reason="RL_WARNINGS is not set")
def test_add_warning():
    if not rl_warnings():
        return
    rb = ReplayBuffer(storage=ListStorage(10), batch_size=3)
    with pytest.warns(
        UserWarning,
        match=r"Using `add\(\)` with a TensorDict that has batch_size",
    ):
        rb.add(TensorDict(batch_size=[1]))


def test_sample_batch_size_conflict_warns_once():
    rb = ReplayBuffer(storage=ListStorage(10), batch_size=2)
    rb.extend(torch.arange(10))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rb.sample(3)
        rb.sample(4)

    conflicts = [
        warning
        for warning in caught
        if "Got conflicting batch_sizes" in str(warning.message)
    ]
    assert len(conflicts) == 1


@pytest.mark.parametrize("stack", [False, True])
@pytest.mark.parametrize("reduction", ["min", "max", "mean", "median"])
def test_rb_trajectories(stack, reduction):
    priorities = torch.tensor(
        [[1.0, 2.0, 4.0, 8.0], [2.0, 5.0, 6.0, 9.0], [3.0, 7.0, 10.0, 20.0]]
    )
    traj_td = TensorDict(
        {"obs": torch.randn(3, 4, 5), "actions": torch.randn(3, 4, 2)},
        batch_size=[3, 4],
    )
    if stack:
        traj_td = torch.stack([td.to_tensordict() for td in traj_td], 0)

    rb = TensorDictPrioritizedReplayBuffer(
        alpha=1.0,
        beta=1.0,
        priority_key="td_error",
        storage=ListStorage(5),
        batch_size=24,
        reduction=reduction,
        generator=torch.Generator().manual_seed(0),
    )
    rb.extend(traj_td)
    update = traj_td.clone().set("index", torch.arange(3).view(3, 1).expand(3, 4))
    update.set("td_error", priorities)
    rb.update_tensordict_priority(update)

    reduced_priorities = {
        "min": priorities.min(-1).values,
        "max": priorities.max(-1).values,
        "mean": priorities.mean(-1),
        "median": priorities.median(-1).values,
    }[reduction]
    expected_weights = (reduced_priorities / reduced_priorities.min()).pow(-1)
    sampled_td = rb.sample()
    indices = sampled_td["index"][:, 0]
    assert indices.unique().numel() == 3
    torch.testing.assert_close(
        sampled_td["priority_weight"],
        expected_weights[indices]
        .unsqueeze(-1)
        .expand_as(sampled_td["priority_weight"]),
    )


def test_shared_storage_prioritized_sampler():
    n = 100

    storage = LazyMemmapStorage(n)
    writer = RoundRobinWriter()
    sampler0 = RandomSampler()
    sampler1 = PrioritizedSampler(max_capacity=n, alpha=0.7, beta=1.1)

    rb0 = ReplayBuffer(storage=storage, writer=writer, sampler=sampler0, batch_size=10)
    rb1 = ReplayBuffer(storage=storage, writer=writer, sampler=sampler1, batch_size=10)

    data = TensorDict({"a": torch.arange(50)}, [50])

    # Extend rb0. rb1 should be aware of changes to storage.
    rb0.extend(data)

    assert len(rb0) == 50
    assert len(storage) == 50
    assert len(rb1) == 50

    rb0.sample()
    rb1.sample()

    assert rb1._sampler._sum_tree.query(0, 10) == 10
    assert rb1._sampler._sum_tree.query(0, 50) == 50
    assert rb1._sampler._sum_tree.query(0, 70) == 50


class TestReplayBufferConsumption:
    def test_replay_buffer_consume_after_one_list_storage(self):
        torch.manual_seed(0)
        data = [torch.tensor(i) for i in range(5)]
        rb = ReplayBuffer(
            storage=ListStorage(5),
            batch_size=3,
            consume_after_n_samples=1,
        )
        rb.extend(data)

        sample, info = rb.sample(return_info=True)

        assert len(sample) == 3
        assert len(rb) == 2
        assert set(sample.tolist()) == set(info["index"].tolist())

        sample = rb.sample()
        assert len(sample) == 2
        assert len(rb) == 0
        with pytest.raises(RuntimeError, match="Cannot sample from an empty storage"):
            rb.sample()

    def test_replay_buffer_consume_after_two_list_storage(self):
        torch.manual_seed(0)
        data = [torch.tensor(i) for i in range(4)]
        rb = ReplayBuffer(
            storage=ListStorage(4),
            batch_size=4,
            consume_after_n_samples=2,
        )
        rb.extend(data)

        first = rb.sample()
        assert set(first.tolist()) == set(range(4))
        assert len(rb) == 4

        second = rb.sample()
        assert set(second.tolist()) == set(range(4))
        assert len(rb) == 0

    def test_replay_buffer_consume_add_extend_after_exhaustion(self):
        torch.manual_seed(0)
        rb = ReplayBuffer(
            storage=ListStorage(10),
            consume_after_n_samples=1,
        )
        rb.extend([torch.tensor(0), torch.tensor(1)])
        assert set(rb.sample(2).tolist()) == {0, 1}
        assert len(rb) == 0

        rb.add(torch.tensor(2))
        assert len(rb) == 1
        assert rb.sample(1).item() == 2
        assert len(rb) == 0

        rb.extend([torch.tensor(3), torch.tensor(4), torch.tensor(5)])
        assert len(rb) == 3
        assert set(rb.sample(10).tolist()) == {3, 4, 5}
        assert len(rb) == 0

    def test_replay_buffer_consume_interleaved_writes(self):
        torch.manual_seed(0)
        rb = ReplayBuffer(
            storage=ListStorage(10),
            consume_after_n_samples=1,
        )
        rb.extend([torch.tensor(0), torch.tensor(1), torch.tensor(2)])
        first = set(rb.sample(2).tolist())
        assert len(first) == 2
        assert len(rb) == 1

        rb.extend([torch.tensor(3), torch.tensor(4)])
        second = set(rb.sample(10).tolist())
        assert second == set(range(5)) - first
        assert len(rb) == 0

    def test_replay_buffer_consume_reuses_consumed_slots_before_cursor(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(100),
            consume_after_n_samples=1,
        )
        rb.extend(torch.arange(100))
        rb._writer._cursor = 99

        consumed_index = torch.tensor([10, 20, 30, 40])
        rb._sampler._sample_count[consumed_index] = 1
        rb._sampler._live_mask[consumed_index] = False
        rb._sampler._append_free_indices(consumed_index)

        write_index = rb.extend(torch.arange(1000, 1004))

        assert write_index.tolist() == consumed_index.tolist()
        assert rb._writer._cursor == 99
        assert len(rb) == 100
        assert rb.storage.get(consumed_index).tolist() == [1000, 1001, 1002, 1003]

    def test_replay_buffer_consume_reuses_slots_then_cursor(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(100),
            consume_after_n_samples=1,
        )
        rb.extend(torch.arange(100))
        rb._writer._cursor = 99

        consumed_index = torch.tensor([10, 20])
        rb._sampler._sample_count[consumed_index] = 1
        rb._sampler._live_mask[consumed_index] = False
        rb._sampler._append_free_indices(consumed_index)

        write_index = rb.extend(torch.arange(1000, 1004))

        assert write_index.tolist() == [10, 20, 99, 0]
        assert rb._writer._cursor == 1
        assert len(rb) == 100
        assert rb.storage.get(torch.tensor([10, 20, 99, 0])).tolist() == [
            1000,
            1001,
            1002,
            1003,
        ]

    def test_replay_buffer_consume_reuses_slots_then_wraparound_cursor(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(100),
            consume_after_n_samples=1,
        )
        rb.extend(torch.arange(100))
        rb._writer._cursor = 99

        consumed_index = torch.tensor([10, 20, 30, 40])
        rb._sampler._sample_count[consumed_index] = 1
        rb._sampler._live_mask[consumed_index] = False
        rb._sampler._append_free_indices(consumed_index)

        write_index = rb.extend(torch.arange(1000, 1008))

        expected_index = torch.tensor([10, 20, 30, 40, 99, 0, 1, 2])
        assert write_index.tolist() == expected_index.tolist()
        assert rb._writer._cursor == 3
        assert len(rb) == 100
        assert rb.storage.get(expected_index).tolist() == list(range(1000, 1008))

    def test_replay_buffer_consume_skips_reused_slots_after_wraparound(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(100),
            consume_after_n_samples=1,
        )
        rb.extend(torch.arange(100))
        rb._writer._cursor = 0

        consumed_index = torch.tensor([10, 20, 30, 40])
        rb._sampler._sample_count[consumed_index] = 1
        rb._sampler._live_mask[consumed_index] = False
        rb._sampler._append_free_indices(consumed_index)

        write_index = rb.extend(torch.arange(1000, 1015))

        expected_index = torch.tensor(
            [10, 20, 30, 40, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11]
        )
        assert write_index.tolist() == expected_index.tolist()
        assert rb._writer._cursor == 12
        assert len(rb) == 100
        assert rb.storage.get(expected_index).tolist() == list(range(1000, 1015))

    def test_replay_buffer_consume_skips_reused_slots_when_advancing_cursor(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(8),
            consume_after_n_samples=1,
        )
        rb.extend(torch.arange(8))
        rb._writer._cursor = 0

        consumed_index = torch.tensor([1, 2])
        rb._sampler._sample_count[consumed_index] = 1
        rb._sampler._live_mask[consumed_index] = False
        rb._sampler._append_free_indices(consumed_index)

        write_index = rb.extend(torch.arange(100, 106))

        assert write_index.tolist() == [1, 2, 0, 3, 4, 5]
        assert rb._writer._cursor == 6
        assert rb.storage.get(write_index).tolist() == [100, 101, 102, 103, 104, 105]

    def test_replay_buffer_consume_reuse_and_append_keeps_tensor_storage_len(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(10),
            consume_after_n_samples=1,
        )
        rb.extend(torch.arange(5))

        consumed_index = torch.tensor([1, 2])
        rb._sampler._sample_count[consumed_index] = 1
        rb._sampler._live_mask[consumed_index] = False
        rb._sampler._append_free_indices(consumed_index)

        write_index = rb.extend(torch.arange(100, 104))

        assert write_index.tolist() == [1, 2, 5, 6]
        assert len(rb.storage) == 7
        assert len(rb) == 7
        assert rb.storage.get(write_index).tolist() == [100, 101, 102, 103]

    def test_replay_buffer_consume_iterates_until_exhausted(self):
        torch.manual_seed(0)
        rb = ReplayBuffer(
            storage=ListStorage(5),
            batch_size=2,
            sampler=ConsumingSampler(),
        )
        rb.extend([torch.tensor(i) for i in range(5)])

        samples = []
        for i, batch in enumerate(rb):
            if i == 5:
                raise RuntimeError("Iteration didn't terminate")
            samples.extend(batch.tolist())

        assert set(samples) == set(range(5))
        assert len(samples) == 5
        assert len(rb) == 0

    def test_replay_buffer_consume_state_dict_roundtrip(self):
        torch.manual_seed(0)
        data = [torch.tensor(i) for i in range(5)]
        rb = ReplayBuffer(
            storage=ListStorage(5),
            batch_size=5,
            consume_after_n_samples=2,
        )
        rb.extend(data)
        assert set(rb.sample().tolist()) == set(range(5))
        assert len(rb) == 5

        rb2 = ReplayBuffer(
            storage=ListStorage(5),
            batch_size=5,
            consume_after_n_samples=2,
        )
        rb2.load_state_dict(rb.state_dict())

        assert len(rb2) == 5
        assert set(rb2.sample().tolist()) == set(range(5))
        assert len(rb2) == 0

    def test_replay_buffer_consume_state_dict_preserves_free_slots(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(5),
            batch_size=2,
            consume_after_n_samples=1,
        )
        rb.extend(torch.arange(5))
        consumed = rb.sample(return_info=True)[1]["index"]

        rb2 = ReplayBuffer(
            storage=LazyTensorStorage(5),
            batch_size=2,
            consume_after_n_samples=1,
        )
        rb2.load_state_dict(rb.state_dict())

        write_index = rb2.extend(torch.arange(100, 102))

        assert write_index.tolist() == consumed.tolist()
        assert rb2.storage.get(write_index).tolist() == [100, 101]

    def test_replay_buffer_consume_load_state_dict_decouples_from_source(self):
        # loading a state dict must clone the incoming tensors so that
        # mutating the source afterwards does not corrupt the sampler state
        # (e.g. tensors mmap-backed by torch.load(mmap=True))
        rb = ReplayBuffer(
            storage=LazyTensorStorage(5),
            batch_size=2,
            consume_after_n_samples=1,
        )
        rb.extend(torch.arange(5))
        rb.sample()

        sampler_sd = rb.sampler.state_dict()
        sampler2 = ConsumingSampler()
        sampler2.load_state_dict(sampler_sd)

        before_count = sampler2._sample_count.clone()
        before_mask = sampler2._live_mask.clone()
        sampler_sd["_sample_count"].fill_(42)
        sampler_sd["_live_mask"].fill_(False)
        assert (sampler2._sample_count == before_count).all()
        assert (sampler2._live_mask == before_mask).all()
        if sampler_sd["_free_indices"] is not None:
            before_free = sampler2._free_indices.clone()
            sampler_sd["_free_indices"].fill_(-1)
            assert (sampler2._free_indices == before_free).all()

    def test_replay_buffer_consume_dumps_loads(self, tmpdir):
        torch.manual_seed(0)
        rb = ReplayBuffer(
            storage=LazyTensorStorage(5),
            batch_size=5,
            consume_after_n_samples=2,
        )
        rb.extend(torch.arange(5))
        assert set(rb.sample().tolist()) == set(range(5))

        rb2 = ReplayBuffer(
            storage=LazyTensorStorage(5),
            batch_size=5,
            consume_after_n_samples=2,
        )
        rb2.extend(torch.zeros(5, dtype=torch.long))
        rb.dumps(tmpdir)
        rb2.loads(tmpdir)

        assert len(rb2) == 5
        assert set(rb2.sample().tolist()) == set(range(5))
        assert len(rb2) == 0

    def test_replay_buffer_consume_tensor_storage_prepopulated(self):
        torch.manual_seed(0)
        rb = ReplayBuffer(
            storage=TensorStorage(torch.arange(5)),
            batch_size=3,
            consume_after_n_samples=1,
        )

        assert len(rb) == 5
        assert len(rb.sample()) == 3
        assert len(rb) == 2
        assert len(rb.sample()) == 2
        assert len(rb) == 0

    def test_tensordict_replay_buffer_consume_lazy_tensor_storage(self):
        torch.manual_seed(0)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(5),
            consume_after_n_samples=1,
        )
        rb.extend(TensorDict({"a": torch.arange(4)}, [4]))

        sample = rb.sample(2)
        assert sample["index"].numel() == 2
        assert sample["index"].unique().numel() == 2
        assert len(rb) == 2

        sample = rb.sample(10)
        assert sample["index"].numel() == 2
        assert len(rb) == 0

    def test_tensordict_replay_buffer_consume_lazy_memmap_storage(self, tmpdir):
        torch.manual_seed(0)
        rb = TensorDictReplayBuffer(
            storage=LazyMemmapStorage(5, scratch_dir=tmpdir),
            consume_after_n_samples=1,
        )
        rb.extend(TensorDict({"a": torch.arange(4)}, [4]))

        assert rb.sample(2)["index"].numel() == 2
        assert len(rb) == 2
        assert rb.sample(10)["index"].numel() == 2
        assert len(rb) == 0

    def test_replay_buffer_consume_unsupported_modes(self):
        with pytest.raises(ValueError, match="Prefetching is not supported"):
            ReplayBuffer(
                storage=ListStorage(10),
                batch_size=2,
                consume_after_n_samples=1,
                prefetch=1,
            )

        with pytest.raises(ValueError, match="Prefetching is not supported"):
            ReplayBuffer(
                storage=ListStorage(10),
                sampler=ConsumingSampler(),
                batch_size=2,
                prefetch=1,
            )

        with pytest.raises(ValueError, match="only supports the default RandomSampler"):
            ReplayBuffer(
                storage=ListStorage(10),
                sampler=SamplerWithoutReplacement(),
                consume_after_n_samples=1,
            )

        try:
            prioritized_sampler = PrioritizedSampler(10, 1.0, 1.0)
        except RuntimeError as err:
            if "SumSegmentTree" not in str(err):
                raise
        else:
            with pytest.raises(
                ValueError, match="only supports the default RandomSampler"
            ):
                ReplayBuffer(
                    storage=ListStorage(10),
                    sampler=prioritized_sampler,
                    consume_after_n_samples=1,
                )

        with pytest.raises(ValueError, match="1-dimensional storages"):
            ReplayBuffer(
                storage=LazyTensorStorage(10, ndim=2),
                sampler=ConsumingSampler(),
            )

    def test_replay_buffer_consume_requires_write_at_writer(self):
        class WriterWithoutWriteAt(RoundRobinWriter):
            write_at = None

        with pytest.raises(TypeError, match="requires a writer with a callable"):
            ReplayBuffer(
                storage=ListStorage(10),
                writer=WriterWithoutWriteAt(),
                consume_after_n_samples=1,
            )


@pytest.mark.parametrize("size", [10, 15, 20])
@pytest.mark.parametrize("drop_last", [True, False])
def test_replay_buffer_iter(size, drop_last):
    torch.manual_seed(0)
    storage = ListStorage(size)
    sampler = SamplerWithoutReplacement(drop_last=drop_last)
    writer = RoundRobinWriter()

    rb = ReplayBuffer(storage=storage, sampler=sampler, writer=writer, batch_size=3)
    rb.extend([torch.randint(100, (1,)) for _ in range(size)])

    for i, _ in enumerate(rb):
        if i == 20:
            # guard against infinite loop if error is introduced
            raise RuntimeError("Iteration didn't terminate")

    if drop_last:
        assert i == size // 3 - 1
    else:
        assert i == (size - 1) // 3


def test_replay_buffer_prefetch_queue_length():
    """Test that the prefetch queue maintains the correct length.

    This test verifies that after sampling from a replay buffer with prefetching
    enabled, the prefetch queue has exactly `prefetch` items computing in the
    background (no off-by-one error).
    """
    torch.manual_seed(0)

    rb = ReplayBuffer(storage=ListStorage(max_size=100), batch_size=2, prefetch=2)

    rb.extend(torch.arange(100))

    _ = rb.sample()

    assert (
        len(rb._prefetch_queue) == 2
    ), f"Expected prefetch queue to have 2 items, but got {len(rb._prefetch_queue)}."


def _make_prefetch_replay_buffer(
    *, prefetch=2, batch_size=3, size=20, sampler=None, seed=0, storage=None
):
    generator = torch.Generator().manual_seed(seed)
    replay_buffer = ReplayBuffer(
        storage=ListStorage(size) if storage is None else storage,
        sampler=sampler,
        batch_size=batch_size,
        prefetch=prefetch,
        generator=generator,
    )
    replay_buffer.extend(torch.arange(size))
    return replay_buffer


def _settle_prefetch_queue(replay_buffer):
    for future in replay_buffer._prefetch_queue:
        future.result()


def _assert_prefetch_samples_equal(expected, actual):
    expected_data, expected_info = expected
    actual_data, actual_info = actual
    assert torch.equal(expected_data, actual_data)
    assert torch.equal(expected_info["index"], actual_info["index"])


class _BlockingPrefetchCollate:
    def __init__(self):
        self._calls = 0
        self._lock = threading.Lock()
        self.prefetch_started = threading.Event()
        self.release_prefetch = threading.Event()

    def __call__(self, data):
        with self._lock:
            self._calls += 1
            call = self._calls
        if call > 1:
            self.prefetch_started.set()
            if not self.release_prefetch.wait(timeout=5):
                raise RuntimeError("Timed out waiting to release prefetched samples.")
        return torch.stack(data)


class _OrderedUpdateReplayBuffer(TensorDictReplayBuffer):
    def __init__(self, **kwargs):
        self.events = []
        self.prefetch_started = threading.Event()
        self.release_prefetch = threading.Event()
        self.update_started = threading.Event()
        self.release_update = threading.Event()
        self.sample_after_update_started = threading.Event()
        self.sample_after_update = None
        self._sample_calls = 0
        self._sample_calls_lock = threading.Lock()
        super().__init__(**kwargs)

    def _sample(self, batch_size):
        with self._sample_calls_lock:
            self._sample_calls += 1
            call = self._sample_calls
        self.events.append(f"sample-{call}-start")
        if call in (2, 3):
            if call == 3:
                self.prefetch_started.set()
            if not self.release_prefetch.wait(timeout=5):
                raise RuntimeError("Timed out waiting to release prefetched samples.")
        elif call >= 4:
            self.sample_after_update_started.set()
        result = super()._sample(batch_size)
        if call >= 4:
            self.sample_after_update = result[0]
        self.events.append(f"sample-{call}-end")
        return result

    def update_if_present(self, **kwargs):
        self.events.append("update-start")
        self.update_started.set()
        if not self.release_update.wait(timeout=5):
            raise RuntimeError("Timed out waiting to release the update.")
        result = super().update_if_present(**kwargs)
        self.events.append("update-end")
        return result


def _make_replay_buffer_with_blocked_prefetch(seed=0):
    collate = _BlockingPrefetchCollate()
    replay_buffer = ReplayBuffer(
        storage=ListStorage(20),
        collate_fn=collate,
        batch_size=3,
        prefetch=2,
        generator=torch.Generator().manual_seed(seed),
    )
    replay_buffer.extend(torch.arange(20))
    replay_buffer.sample()
    assert collate.prefetch_started.wait(timeout=5)
    return replay_buffer, collate


@pytest.mark.parametrize(
    ("key", "overwrite"), [("obs", False), (("latent", "state"), True)]
)
def test_replay_buffer_orders_submitted_updates_with_prefetch(key, overwrite):
    replay_buffer = _OrderedUpdateReplayBuffer(
        storage=LazyTensorStorage(8),
        writer=TensorDictRoundRobinWriter(track_generations=True),
        batch_size=8,
        prefetch=2,
    )
    index = replay_buffer.extend(TensorDict({key: torch.zeros(8)}, batch_size=[8]))
    generation = replay_buffer.writer.generations_of(index)
    replay_buffer.sample()
    assert replay_buffer.prefetch_started.wait(timeout=5)

    future = replay_buffer.submit_update_if_present(
        index=index,
        generation=generation,
        patch={key: torch.ones(8)},
    )
    assert not replay_buffer.update_started.wait(timeout=0.05)
    replay_buffer.release_prefetch.set()
    assert replay_buffer.update_started.wait(timeout=5)

    # Consume the two samples that preceded the update. Their replacements
    # have been submitted but must wait for the update barrier.
    replay_buffer.sample()
    replay_buffer.sample()
    sample_thread = threading.Thread(target=replay_buffer.sample)
    sample_thread.start()
    assert not replay_buffer.sample_after_update_started.wait(timeout=0.05)

    if overwrite:
        replay_buffer.extend(TensorDict({key: torch.full((8,), 3.0)}, batch_size=[8]))
    replay_buffer.release_update.set()
    sample_thread.join(timeout=5)
    assert not sample_thread.is_alive()
    assert future.result(timeout=5).updated_count == (0 if overwrite else 8)
    assert (replay_buffer.sample_after_update[key] == (3 if overwrite else 1)).all()
    assert max(
        replay_buffer.events.index("sample-2-end"),
        replay_buffer.events.index("sample-3-end"),
    ) < replay_buffer.events.index("update-start")
    assert replay_buffer.events.index("update-end") < replay_buffer.events.index(
        "sample-4-start"
    )
    replay_buffer.shutdown()


def test_replay_buffer_synchronize_keeps_prefetched_results_and_checkpoints_updates():
    replay_buffer = TensorDictReplayBuffer(
        storage=LazyTensorStorage(8),
        writer=TensorDictRoundRobinWriter(track_generations=True),
        batch_size=4,
        prefetch=2,
        generator=torch.Generator().manual_seed(0),
    )
    index = replay_buffer.extend(TensorDict({"obs": torch.zeros(8)}, batch_size=[8]))
    generation = replay_buffer.writer.generations_of(index)
    replay_buffer.sample()
    queued = len(replay_buffer._prefetch_queue)
    prefetched = []
    for queued_future in replay_buffer._prefetch_queue:
        queued_data, queued_info = queued_future.result()
        prefetched.append((queued_data.clone(), queued_info["index"].clone()))
    future = replay_buffer.submit_update_if_present(
        index=index,
        generation=generation,
        patch={"obs": torch.ones(8)},
    )

    replay_buffer.synchronize()
    assert future.result().updated_count == 8
    assert len(replay_buffer._prefetch_queue) == queued
    for expected_data, expected_index in prefetched:
        actual_data, actual_info = replay_buffer.sample(return_info=True)
        assert_allclose_td(actual_data.select("obs"), expected_data.select("obs"))
        assert torch.equal(actual_info["index"], expected_index)

    second = replay_buffer.submit_update_if_present(
        index=index,
        generation=generation,
        patch={"obs": torch.full((8,), 2.0)},
    )
    state = replay_buffer.state_dict()
    assert second.done()

    restored = TensorDictReplayBuffer(
        storage=LazyTensorStorage(8),
        writer=TensorDictRoundRobinWriter(track_generations=True),
        batch_size=4,
        prefetch=2,
    )
    restored.load_state_dict(state)
    assert (restored[:]["obs"] == 2).all()
    assert len(restored._prefetch_queue) == queued
    replay_buffer.shutdown()
    restored.shutdown()


def test_replay_buffer_shutdown_propagates_update_errors_and_is_idempotent():
    replay_buffer = TensorDictReplayBuffer(
        storage=LazyTensorStorage(4),
        writer=TensorDictRoundRobinWriter(track_generations=True),
    )
    index = replay_buffer.extend(TensorDict({"obs": torch.zeros(4)}, batch_size=[4]))
    generation = replay_buffer.writer.generations_of(index)
    future = replay_buffer.submit_update_if_present(
        index=index,
        generation=generation,
        patch={"missing": torch.ones(4)},
    )

    with pytest.raises(KeyError, match="missing"):
        replay_buffer.shutdown()
    assert future.done()
    assert not replay_buffer.is_alive
    replay_buffer.shutdown()
    with pytest.raises(RuntimeError, match="cannot accept updates"):
        replay_buffer.submit_update_if_present(
            index=index, generation=generation, patch={"obs": torch.ones(4)}
        )
    with pytest.raises(RuntimeError, match="cannot be sampled"):
        replay_buffer.sample(1)


class _RecordingUpdateReplayBuffer(TensorDictReplayBuffer):
    def __init__(self, **kwargs):
        self.seen = []
        super().__init__(**kwargs)

    def update_if_present(self, **kwargs):
        self.seen.append(kwargs)
        return super().update_if_present(**kwargs)


def test_submit_update_if_present_passes_cpu_inputs_through():
    replay_buffer = _RecordingUpdateReplayBuffer(
        storage=LazyTensorStorage(4),
        writer=TensorDictRoundRobinWriter(track_generations=True),
    )
    index = replay_buffer.extend(TensorDict({"obs": torch.zeros(4)}, batch_size=[4]))
    generation = replay_buffer.writer.generations_of(index)
    patch = {"obs": torch.arange(4.0)}
    try:
        result = replay_buffer.submit_update_if_present(
            index=index, generation=generation, patch=patch
        ).result(timeout=5)
        assert result.updated_count == 4
        (seen,) = replay_buffer.seen
        assert seen["index"] is index
        assert seen["generation"] is generation
        assert seen["patch"]["obs"] is patch["obs"]
        assert torch.equal(replay_buffer[:]["obs"], patch["obs"])
    finally:
        replay_buffer.shutdown()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("patch_type", ["dict", "tensordict"])
def test_submit_update_if_present_stages_cuda_inputs_for_cpu_storage(patch_type):
    replay_buffer = _RecordingUpdateReplayBuffer(
        storage=LazyTensorStorage(4),
        writer=TensorDictRoundRobinWriter(track_generations=True),
    )
    index = replay_buffer.extend(
        TensorDict({"obs": torch.zeros(4), "aux": torch.zeros(4, 2)}, batch_size=[4])
    )
    generation = replay_buffer.writer.generations_of(index)
    obs = torch.arange(4.0, device="cuda")
    aux = torch.arange(8.0, device="cuda").reshape(4, 2)
    if patch_type == "dict":
        patch = {"obs": obs, "aux": aux}
    else:
        patch = TensorDict({"obs": obs, "aux": aux}, batch_size=[4])
    try:
        # Work enqueued after submission must not be able to change what the
        # update writes: the staged copies were ordered before it.
        future = replay_buffer.submit_update_if_present(
            index=index.cuda(), generation=generation.cuda(), patch=patch
        )
        obs.add_(100)
        aux.add_(100)
        assert future.result(timeout=5).updated_count == 4
        (seen,) = replay_buffer.seen
        staged = [seen["index"], seen["generation"]]
        staged.extend(
            seen["patch"].values()
            if patch_type == "dict"
            else seen["patch"].values(True, True)
        )
        for value in staged:
            assert value.device.type == "cpu"
            assert value.is_pinned()
        assert torch.equal(replay_buffer[:]["obs"], torch.arange(4.0))
        assert torch.equal(replay_buffer[:]["aux"], torch.arange(8.0).reshape(4, 2))
    finally:
        replay_buffer.shutdown()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_submit_update_if_present_keeps_cuda_inputs_for_cuda_storage():
    replay_buffer = _RecordingUpdateReplayBuffer(
        storage=LazyTensorStorage(4, device="cuda"),
        writer=TensorDictRoundRobinWriter(track_generations=True),
    )
    index = replay_buffer.extend(
        TensorDict({"obs": torch.zeros(4, device="cuda")}, batch_size=[4])
    )
    generation = replay_buffer.writer.generations_of(index)
    patch = {"obs": torch.arange(4.0, device="cuda")}
    try:
        result = replay_buffer.submit_update_if_present(
            index=index, generation=generation, patch=patch
        ).result(timeout=5)
        assert result.updated_count == 4
        (seen,) = replay_buffer.seen
        assert seen["patch"]["obs"] is patch["obs"]
        assert torch.equal(replay_buffer[:]["obs"], patch["obs"])
    finally:
        replay_buffer.shutdown()


def _release_prefetch_when_futures_lock_is_held(
    replay_buffer, collate, operation_started, errors
):
    try:
        if not operation_started.wait(timeout=5):
            raise RuntimeError("Timed out waiting for the checkpoint operation.")
        poll_delay = threading.Event()
        for _ in range(1000):
            if not replay_buffer._futures_lock.acquire(blocking=False):
                return
            replay_buffer._futures_lock.release()
            poll_delay.wait(timeout=0.001)
        raise RuntimeError("The checkpoint operation did not acquire the futures lock.")
    except Exception as error:
        errors.append(error)
    finally:
        collate.release_prefetch.set()


def test_replay_buffer_prefetch_state_dict_roundtrip():
    source = _make_prefetch_replay_buffer()
    source.sample()
    state = source.state_dict()

    restored = _make_prefetch_replay_buffer(seed=1)
    restored.sample()
    restored.load_state_dict(state)

    for _ in range(source._prefetch_cap):
        _assert_prefetch_samples_equal(
            source.sample(return_info=True), restored.sample(return_info=True)
        )


def test_replay_buffer_prefetch_state_dict_waits_for_in_flight_samples():
    source, collate = _make_replay_buffer_with_blocked_prefetch()
    operation_started = threading.Event()
    release_errors = []
    release_thread = threading.Thread(
        target=_release_prefetch_when_futures_lock_is_held,
        args=(source, collate, operation_started, release_errors),
        daemon=True,
    )
    release_thread.start()
    operation_started.set()
    state = source.state_dict()
    release_thread.join(timeout=5)
    assert not release_thread.is_alive()
    assert not release_errors

    restored = _make_prefetch_replay_buffer(seed=1)
    restored.load_state_dict(state)
    for _ in range(source._prefetch_cap):
        _assert_prefetch_samples_equal(
            source.sample(return_info=True), restored.sample(return_info=True)
        )


def test_replay_buffer_load_state_dict_waits_for_in_flight_samples():
    source = _make_prefetch_replay_buffer()
    source.sample()
    state = source.state_dict()

    restored, collate = _make_replay_buffer_with_blocked_prefetch(seed=1)
    operation_started = threading.Event()
    release_errors = []
    release_thread = threading.Thread(
        target=_release_prefetch_when_futures_lock_is_held,
        args=(restored, collate, operation_started, release_errors),
        daemon=True,
    )
    release_thread.start()
    operation_started.set()
    restored.load_state_dict(state)
    release_thread.join(timeout=5)
    assert not release_thread.is_alive()
    assert not release_errors

    for _ in range(source._prefetch_cap):
        _assert_prefetch_samples_equal(
            source.sample(return_info=True), restored.sample(return_info=True)
        )


def test_replay_buffer_prefetch_state_dict_legacy():
    source = _make_prefetch_replay_buffer()
    source.sample()
    _settle_prefetch_queue(source)
    state = source.state_dict()
    state.pop("_prefetch_state")

    restored = _make_prefetch_replay_buffer()
    restored.sample()
    restored.load_state_dict(state)

    assert not restored._prefetch_queue


def test_replay_buffer_prefetch_state_dict_capacity_mismatch():
    source = _make_prefetch_replay_buffer(prefetch=2)
    source.sample()

    restored = _make_prefetch_replay_buffer(prefetch=1)
    restored.sample()
    queue_before_load = tuple(restored._prefetch_queue)
    with pytest.raises(RuntimeError, match="prefetch queue with capacity 2"):
        restored.load_state_dict(source.state_dict())
    assert tuple(restored._prefetch_queue) == queue_before_load


def test_replay_buffer_prefetch_state_dict_does_not_alias_queue():
    source = _make_prefetch_replay_buffer()
    source.sample()
    _settle_prefetch_queue(source)
    state = source.state_dict()

    saved_data = state["_prefetch_state"]["queue"][0][0]
    queued_data = source._prefetch_queue[0].result()[0]
    saved_data.fill_(-1)

    assert not torch.equal(saved_data, queued_data)


def test_replay_buffer_prefetch_dumps_roundtrip(tmp_path):
    source = _make_prefetch_replay_buffer(storage=LazyTensorStorage(20))
    source.sample()
    source.dumps(tmp_path)

    restored = _make_prefetch_replay_buffer(seed=1, storage=LazyTensorStorage(20))
    restored.sample()
    restored.loads(tmp_path)

    for _ in range(source._prefetch_cap):
        _assert_prefetch_samples_equal(
            source.sample(return_info=True), restored.sample(return_info=True)
        )


def test_replay_buffer_prefetch_pickle_roundtrip():
    source = _make_prefetch_replay_buffer()
    source.sample()

    restored = pickle.loads(pickle.dumps(source))

    for _ in range(source._prefetch_cap):
        _assert_prefetch_samples_equal(
            source.sample(return_info=True), restored.sample(return_info=True)
        )


@pytest.mark.parametrize("checkpoint", ["state_dict", "pickle"])
@pytest.mark.parametrize("tensordict", [False, True])
def test_replay_buffer_prefetch_autograd_roundtrip(checkpoint, tensordict):
    replay_buffer_cls = TensorDictReplayBuffer if tensordict else ReplayBuffer

    def make_replay_buffer(seed):
        replay_buffer = replay_buffer_cls(
            storage=ListStorage(20),
            batch_size=3,
            prefetch=2,
            generator=torch.Generator().manual_seed(seed),
        )
        values = torch.arange(20.0, requires_grad=True) * 2
        if tensordict:
            values = TensorDict({"value": values}, [20])
        replay_buffer.extend(values)
        return replay_buffer

    source = make_replay_buffer(seed=0)
    source.sample()

    if checkpoint == "state_dict":
        restored = make_replay_buffer(seed=1)
        restored.load_state_dict(source.state_dict())
    else:
        restored = pickle.loads(pickle.dumps(source))

    queued_data = restored._prefetch_queue[0].result()[0]
    if tensordict:
        queued_data = queued_data["value"]
    assert queued_data.is_leaf
    assert queued_data.requires_grad

    # Only the queued batches are part of the checkpoint. Once they are
    # consumed, independent worker pools may assign later RNG draws to futures
    # in a different order.
    for _ in range(source._prefetch_cap):
        expected_data, expected_info = source.sample(return_info=True)
        actual_data, actual_info = restored.sample(return_info=True)
        if tensordict:
            assert_allclose_td(expected_data, actual_data)
        else:
            assert torch.equal(expected_data, actual_data)
        assert torch.equal(expected_info["index"], actual_info["index"])


@pytest.mark.parametrize("checkpoint", [None, "state_dict", "disk", "pickle"])
@pytest.mark.parametrize("drop_last", [False, True])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="requires CUDA"
                ),
            ],
        ),
    ],
)
def test_replay_buffer_resume_prefetched_epoch(checkpoint, drop_last, device, tmp_path):
    def make_buffer():
        return ReplayBuffer(
            storage=LazyTensorStorage(7, device=device),
            sampler=SamplerWithoutReplacement(shuffle=False, drop_last=drop_last),
            batch_size=3,
            prefetch=1,
        )

    source = make_buffer()
    restored = None
    try:
        source.extend(
            TensorDict({("agent", "observation"): torch.arange(7, device=device)}, [7])
        )
        num_batches = 2 if drop_last else 3
        for _ in range(num_batches - 1):
            source.sample()
        source.synchronize()

        if checkpoint == "state_dict":
            restored = make_buffer()
            restored.load_state_dict(source.state_dict())
        elif checkpoint == "disk":
            source.dumps(tmp_path)
            restored = make_buffer()
            restored.loads(tmp_path)
        elif checkpoint == "pickle":
            restored = pickle.loads(pickle.dumps(source))
        buffer = source if restored is None else restored

        # The last batch has been produced, but has not yet been consumed.
        remaining = list(buffer)
        assert len(remaining) == 1
        expected = (
            torch.arange(3, 6, device=device)
            if drop_last
            else torch.arange(6, 7, device=device)
        )
        torch.testing.assert_close(remaining[0]["agent", "observation"], expected)

        # Draining the old epoch must still allow a complete new epoch.
        next_epoch = list(buffer)
        assert len(next_epoch) == num_batches
        expected = torch.arange(6 if drop_last else 7, device=device)
        torch.testing.assert_close(
            torch.cat(next_epoch)["agent", "observation"], expected
        )
    finally:
        if restored is not None:
            restored.shutdown()
        source.shutdown()


def test_replay_buffer_prefetch_without_replacement_roundtrip():
    source = _make_prefetch_replay_buffer(
        size=10,
        sampler=SamplerWithoutReplacement(drop_last=False),
    )
    first = source.sample()
    _settle_prefetch_queue(source)
    state = source.state_dict()

    restored = _make_prefetch_replay_buffer(
        size=10,
        sampler=SamplerWithoutReplacement(drop_last=False),
    )
    restored.load_state_dict(state)
    expected = list(source)
    actual = list(restored)

    assert len(expected) == len(actual)
    for expected_batch, actual_batch in zip(expected, actual):
        assert torch.equal(expected_batch, actual_batch)
    samples = torch.cat([first, *expected])
    assert torch.equal(samples.sort().values, torch.arange(10))


class TestBufferStats:
    def test_stats_tracks_writes(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(10), batch_size=2)
        stats = rb.stats()
        assert stats["size"] == 0
        assert stats["storage_size"] == 0
        assert stats["sampleable_size"] == 0
        assert stats["write_count"] == 0
        assert stats["sample_calls"] == 0
        assert stats["samples_returned"] == 0
        assert stats["capacity"] == 10
        assert stats["utilization"] == 0.0
        assert stats["prefetch_queue_size"] == 0
        assert stats["initialized"]
        rb.extend(torch.arange(15))
        stats = rb.stats()
        assert stats["size"] == 10
        assert stats["storage_size"] == 10
        assert stats["sampleable_size"] == 10
        assert stats["write_count"] == 15
        assert stats["utilization"] == 1.0

    def test_stats_supports_64_bit_write_counts(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(10))
        rb.writer._write_count = 2**31 + 1

        assert rb.stats()["write_count"] == 2**31 + 1

    def test_stats_is_side_effect_free(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(10), batch_size=2)
        rb.extend(torch.arange(4))
        before = rb.stats()
        assert rb.stats() == before
        rb.sample()
        after = rb.stats()
        assert after["sample_calls"] == 1
        assert after["samples_returned"] == 2
        for key in before.keys() - {"sample_calls", "samples_returned"}:
            assert after[key] == before[key]

    def test_stats_separates_storage_and_sampleable_sizes(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(10),
            batch_size=2,
            consume_after_n_samples=1,
        )
        rb.extend(torch.arange(4))
        rb.sample()

        stats = rb.stats()
        assert stats["size"] == stats["sampleable_size"] == 2
        assert stats["storage_size"] == 4
        assert stats["utilization"] == 0.4

    @pytest.mark.parametrize("checkpoint", ["state_dict", "dumps", "pickle"])
    def test_stats_counters_checkpoint_roundtrip(self, checkpoint, tmp_path):
        source = ReplayBuffer(storage=LazyTensorStorage(10), batch_size=2)
        source.extend(torch.arange(4))
        source.sample()

        if checkpoint == "pickle":
            restored = pickle.loads(pickle.dumps(source))
        else:
            restored = ReplayBuffer(storage=LazyTensorStorage(10), batch_size=2)
            if checkpoint == "state_dict":
                restored.load_state_dict(source.state_dict())
            else:
                source.dumps(tmp_path)
                # Materialize the lazy destination storage before loading it.
                restored.extend(torch.zeros(1))
                restored.loads(tmp_path)

        assert restored.stats()["sample_calls"] == 1
        assert restored.stats()["samples_returned"] == 2

    def test_stats_does_not_initialize_buffer(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(10), delayed_init=True)
        stats = rb.stats()
        assert stats["initialized"] is False
        assert stats["size"] == 0
        assert stats["storage_size"] == 0
        assert stats["sampleable_size"] == 0
        assert stats["capacity"] == 10
        assert stats["utilization"] == 0.0
        assert not rb.initialized
        rb.extend(torch.arange(3))
        stats = rb.stats()
        assert stats["initialized"] is True
        assert stats["size"] == 3

    def test_stats_after_empty(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(10))
        rb.extend(torch.arange(6))
        rb.empty(empty_write_count=False)
        stats = rb.stats()
        assert stats["size"] == 0
        assert stats["write_count"] == 6
        rb.empty()
        stats = rb.stats()
        assert stats["write_count"] == 0

    def test_stats_is_serializable(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(10))
        rb.extend(torch.arange(4))
        deserialized = json.loads(json.dumps(rb.stats()))
        assert deserialized["size"] == 4

    def test_stats_with_non_counting_writer(self):
        # dataset buffers use ImmutableDatasetWriter, which has no _write_count
        storage = LazyTensorStorage(10)
        rb = ReplayBuffer(storage=storage, writer=ImmutableDatasetWriter())
        storage.set(torch.arange(10), torch.zeros(10))
        stats = rb.stats()
        assert stats["size"] == 10
        assert stats["write_count"] == 0
        assert stats["capacity"] == 10


class TestReplayBufferReadiness:
    def test_wait_until_sampleable_unblocks_on_write(self):
        rb = ReplayBuffer(storage=ListStorage(10), batch_size=2)
        started = threading.Event()
        completed = threading.Event()
        results = []

        def wait_for_replay():
            started.set()
            results.append(rb.wait_until_sampleable(timeout=5))
            completed.set()

        thread = threading.Thread(target=wait_for_replay)
        thread.start()
        assert started.wait(timeout=1)
        assert not completed.wait(timeout=0.05)
        rb.extend(torch.arange(2))
        assert completed.wait(timeout=1)
        thread.join(timeout=1)
        assert results == [True]

    def test_sample_wait_timeout_and_cancellation(self):
        rb = ReplayBuffer(storage=ListStorage(10), batch_size=2)
        with pytest.raises(TimeoutError, match="did not become sampleable"):
            rb.sample(wait=True, timeout=0)

        cancel_event = threading.Event()
        cancel_event.set()
        with pytest.raises(RuntimeError, match="cancelled"):
            rb.sample(wait=True, cancel_event=cancel_event)

    def test_tensordict_sample_wait_forwards_readiness_options(self):
        rb = TensorDictReplayBuffer(storage=LazyTensorStorage(4), batch_size=2)
        rb.extend(TensorDict({"value": torch.arange(2)}, batch_size=[2]))

        sample = rb.sample(wait=True, timeout=1.0)

        assert sample.batch_size == torch.Size([2])

    def test_shutdown_wakes_waiters(self):
        rb = ReplayBuffer(storage=ListStorage(10), batch_size=2)
        started = threading.Event()
        completed = threading.Event()
        errors = []

        def wait_for_replay():
            started.set()
            try:
                rb.wait_until_sampleable()
            except RuntimeError as error:
                errors.append(str(error))
            completed.set()

        thread = threading.Thread(target=wait_for_replay)
        thread.start()
        assert started.wait(timeout=1)
        rb.shutdown()
        assert completed.wait(timeout=1)
        thread.join(timeout=1)
        assert errors and "shut down" in errors[0]


class TestRateLimitedReplayBuffer:
    def test_ratio_uses_cumulative_counts_after_circular_wrap(self):
        rb = RateLimitedReplayBuffer(
            storage=LazyTensorStorage(4),
            batch_size=2,
            samples_per_insert=0.5,
        )
        rb.extend(torch.arange(8))

        rb.sample(wait=True, timeout=1)
        rb.sample(wait=True, timeout=1)
        with pytest.raises(TimeoutError, match="sample-ratio budget"):
            rb.sample(wait=True, timeout=0)

        stats = rb.stats()
        assert stats["write_count"] == 8
        assert stats["samples_returned"] == 4
        assert stats["samples_per_insert"] == 0.5
        assert stats["sample_budget"] == 0
        assert rb.stats()["storage_size"] == 4

    def test_concurrent_samples_reserve_ratio_budget_atomically(self):
        rb = RateLimitedReplayBuffer(
            storage=LazyTensorStorage(4),
            batch_size=2,
            samples_per_insert=1.0,
        )
        rb.extend(torch.arange(2))
        barrier = threading.Barrier(3)
        cancel_event = threading.Event()
        sampled = threading.Event()
        results = []

        def sample():
            barrier.wait()
            try:
                results.append(rb.sample(wait=True, cancel_event=cancel_event))
                sampled.set()
            except RuntimeError as error:
                results.append(str(error))

        threads = [threading.Thread(target=sample) for _ in range(2)]
        for thread in threads:
            thread.start()
        barrier.wait()
        assert sampled.wait(timeout=1)
        cancel_event.set()
        for thread in threads:
            thread.join(timeout=1)

        assert sum(isinstance(result, torch.Tensor) for result in results) == 1
        assert (
            sum("cancelled" in result for result in results if isinstance(result, str))
            == 1
        )
        assert rb.stats()["samples_returned"] == 2

    def test_timeout_cancellation_and_shutdown_release_waiters(self):
        rb = RateLimitedReplayBuffer(
            storage=LazyTensorStorage(4),
            batch_size=2,
            samples_per_insert=0.5,
        )
        rb.extend(torch.arange(2))
        with pytest.raises(TimeoutError, match="sample-ratio budget"):
            rb.sample(wait=True, timeout=0)

        cancel_event = threading.Event()
        cancel_event.set()
        with pytest.raises(RuntimeError, match="cancelled"):
            rb.sample(wait=True, cancel_event=cancel_event)

        started = threading.Event()
        completed = threading.Event()
        errors = []

        def sample():
            started.set()
            try:
                rb.sample(wait=True)
            except RuntimeError as error:
                errors.append(str(error))
            completed.set()

        thread = threading.Thread(target=sample)
        thread.start()
        assert started.wait(timeout=1)
        deadline = time.monotonic() + 5
        while rb.stats()["sample_wait_count"] < 2 and time.monotonic() < deadline:
            time.sleep(0.001)
        rb.shutdown()
        assert completed.wait(timeout=1)
        thread.join(timeout=1)
        assert errors and "shut down" in errors[0]
        assert rb.stats()["sample_wait_count"] == 2

    def test_prefetch_rejected_and_checkpoint_roundtrip(self):
        with pytest.raises(ValueError, match="prefetching"):
            RateLimitedReplayBuffer(
                storage=LazyTensorStorage(8),
                samples_per_insert=1.0,
                prefetch=1,
                batch_size=2,
            )

        rb = RateLimitedReplayBuffer(
            storage=LazyTensorStorage(8),
            batch_size=2,
            samples_per_insert=1.0,
        )
        rb.extend(torch.arange(4))
        rb.sample()
        state = rb.state_dict()

        restored = RateLimitedReplayBuffer(
            storage=LazyTensorStorage(8),
            batch_size=2,
            samples_per_insert=2.0,
        )
        restored.load_state_dict(state)
        stats = restored.stats()
        assert stats["target_samples_per_insert"] == 1.0
        assert stats["write_count"] == 4
        assert stats["samples_returned"] == 2
        assert stats["sample_budget"] == 2


class _RepeatTwiceUnit(SampleUnit):
    """Toy unit doubling every anchor and recording per-record provenance."""

    def expand(self, index, info, storage):
        index = torch.as_tensor(index).repeat_interleave(2)
        info = dict(info)
        info["unit_repeat"] = torch.arange(index.numel()) % 2
        return index, info


class TestSampleUnit:
    """Executable spec for the SampleUnit composition point (#4039, PR 1).

    Contract pinned by this class:

    - ``sample_unit=None`` (default) and ``sample_unit=Transition()`` are
      behaviorally identical: same sampled data under the same generator
      state, same info entries.
    - A unit's ``expand`` runs after the anchor sampler and before storage
      read and index bookkeeping, so ``info["index"]`` reports the expanded
      indices and the returned batch is built from them.
    - Metadata a unit adds to ``info`` flows into ``sample(return_info=True)``
      and becomes keys of TensorDict samples.
    - ``sample_unit`` must be a ``SampleUnit`` instance; anything else raises
      ``TypeError`` at construction.
    """

    def test_default_and_transition_are_identical(self):
        data = torch.arange(20)
        samples = {}
        for name, unit in (("default", None), ("transition", Transition())):
            generator = torch.Generator()
            generator.manual_seed(0)
            rb = ReplayBuffer(
                storage=LazyTensorStorage(20),
                batch_size=4,
                generator=generator,
                sample_unit=unit,
            )
            rb.extend(data)
            samples[name] = rb.sample(return_info=True)
        default_sample, default_info = samples["default"]
        transition_sample, transition_info = samples["transition"]
        torch.testing.assert_close(default_sample, transition_sample)
        assert set(default_info) == set(transition_info)
        torch.testing.assert_close(
            torch.as_tensor(default_info["index"]),
            torch.as_tensor(transition_info["index"]),
        )

    def test_transition_adds_no_info_keys(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(10), batch_size=4, sample_unit=Transition()
        )
        rb.extend(torch.arange(10))
        _, info = rb.sample(return_info=True)
        assert "unit_repeat" not in info

    def test_custom_unit_expands_batch_and_metadata(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(10),
            batch_size=4,
            sample_unit=_RepeatTwiceUnit(),
        )
        rb.extend(torch.arange(10, dtype=torch.float32))
        sample, info = rb.sample(return_info=True)
        assert sample.shape[0] == 8
        torch.testing.assert_close(sample[0::2], sample[1::2])
        index = torch.as_tensor(info["index"])
        assert index.numel() == 8
        assert (index[0::2] == index[1::2]).all()
        assert info["unit_repeat"].numel() == 8

    def test_tensordict_buffer_carries_unit_metadata(self):
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(10),
            batch_size=4,
            sample_unit=_RepeatTwiceUnit(),
        )
        rb.extend(TensorDict({"obs": torch.randn(10, 3)}, batch_size=[10]))
        sample = rb.sample()
        assert sample.batch_size[0] == 8
        assert "unit_repeat" in sample.keys()
        torch.testing.assert_close(sample["obs"][0::2], sample["obs"][1::2])

    def test_invalid_sample_unit_raises(self):
        with pytest.raises(TypeError, match="sample_unit"):
            ReplayBuffer(storage=LazyTensorStorage(10), sample_unit=object())

    def test_prioritized_buffer_with_transition_unit(self):
        rb = TensorDictPrioritizedReplayBuffer(
            alpha=0.7,
            beta=0.9,
            storage=LazyTensorStorage(10),
            batch_size=4,
            sample_unit=Transition(),
        )
        rb.extend(TensorDict({"obs": torch.randn(10, 3)}, batch_size=[10]))
        sample = rb.sample()
        assert sample.batch_size[0] == 4
        rb.update_tensordict_priority(sample)


class TestSequenceUnit:
    """Executable spec for the Sequence sample unit (#4039, piece 2).

    Contract pinned by this class:

    - ``Sequence(length, episode_boundary="pad", done_key=("next","done"))``
      expands each anchor into the ``length`` records that follow it in
      stored-time order, wrapping physical ring indices when an episode spans
      the storage seam.
    - Boundary policies: ``"pad"`` keeps the anchor and marks entries past the
      episode end invalid, clamping their indices inside the episode;
      ``"stop"`` shifts the anchor backward so the sequence ends at the
      boundary (full-length, fully valid), falling back to pad behavior when
      the episode is shorter than ``length``; ``"include_reset"`` crosses the
      boundary with all entries valid.
    - ``expand`` adds per-record ``"sequence_id"``, ``"step_in_sequence"`` and
      ``"validity_mask"`` entries to ``info``, and expands per-anchor entries
      such as prioritized weights to the record count.
    - ``sample(batch_size=B)`` therefore returns ``B * length`` records.
    """

    def _sequence_cls(self):
        # Sequence is part of the public API: use the public import path.
        return Sequence

    def _make_storage(self, capacity=10, done_at=(5, 9)):
        rb = TensorDictReplayBuffer(storage=LazyTensorStorage(capacity), batch_size=4)
        size = capacity
        done = torch.zeros(size, 1, dtype=torch.bool)
        for idx in done_at:
            done[idx] = True
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(size, dtype=torch.float32),
                    ("next", "done"): done,
                },
                batch_size=[size],
            )
        )
        return rb

    def _expand(self, rb, unit, anchors):
        index, info = unit.expand(
            torch.as_tensor(anchors, dtype=torch.long), {}, rb._storage
        )
        return torch.as_tensor(index), info

    def test_expansion_is_consecutive_within_episode(self):
        Sequence = self._sequence_cls()
        rb = self._make_storage()
        index, info = self._expand(rb, Sequence(length=4), [1])
        assert index.tolist() == [1, 2, 3, 4]
        assert info["sequence_id"].tolist() == [0, 0, 0, 0]
        assert info["step_in_sequence"].tolist() == [0, 1, 2, 3]
        assert info["validity_mask"].all()

    def test_pad_masks_tail_and_clamps_inside_episode(self):
        Sequence = self._sequence_cls()
        rb = self._make_storage()
        index, info = self._expand(rb, Sequence(length=4, episode_boundary="pad"), [4])
        assert index.tolist() == [4, 5, 5, 5]
        assert info["validity_mask"].tolist() == [True, True, False, False]
        obs = rb[:]["obs"][index]
        assert obs.tolist() == [4.0, 5.0, 5.0, 5.0]

    def test_stop_shifts_anchor_to_end_at_boundary(self):
        Sequence = self._sequence_cls()
        rb = self._make_storage()
        index, info = self._expand(rb, Sequence(length=4, episode_boundary="stop"), [4])
        assert index.tolist() == [2, 3, 4, 5]
        assert info["validity_mask"].all()

    def test_stop_falls_back_to_pad_for_short_episode(self):
        Sequence = self._sequence_cls()
        rb = self._make_storage(done_at=(1, 9))
        index, info = self._expand(rb, Sequence(length=4, episode_boundary="stop"), [0])
        assert index.tolist() == [0, 1, 1, 1]
        assert info["validity_mask"].tolist() == [True, True, False, False]

    def test_include_reset_crosses_boundary(self):
        Sequence = self._sequence_cls()
        rb = self._make_storage()
        index, info = self._expand(
            rb, Sequence(length=4, episode_boundary="include_reset"), [4]
        )
        assert index.tolist() == [4, 5, 6, 7]
        assert info["validity_mask"].all()
        done = rb[:]["next", "done"].squeeze(-1)[index]
        assert done.tolist() == [False, True, False, False]

    def test_wraparound_seam(self):
        Sequence = self._sequence_cls()
        rb = TensorDictReplayBuffer(storage=LazyTensorStorage(10), batch_size=4)
        size = 14
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(size, dtype=torch.float32),
                    ("next", "done"): torch.zeros(size, 1, dtype=torch.bool),
                },
                batch_size=[size],
            )
        )
        index, info = self._expand(
            rb, Sequence(length=4, episode_boundary="include_reset"), [8]
        )
        assert index.tolist() == [8, 9, 0, 1]
        obs = rb[:]["obs"][index]
        assert obs.tolist() == [8.0, 9.0, 10.0, 11.0]
        assert info["validity_mask"].all()

    def test_multiple_anchors_sequence_ids(self):
        Sequence = self._sequence_cls()
        rb = self._make_storage()
        index, info = self._expand(rb, Sequence(length=3), [0, 6])
        assert index.tolist() == [0, 1, 2, 6, 7, 8]
        assert info["sequence_id"].tolist() == [0, 0, 0, 1, 1, 1]
        assert info["step_in_sequence"].tolist() == [0, 1, 2, 0, 1, 2]

    def test_metadata_flows_into_tensordict_sample(self):
        Sequence = self._sequence_cls()
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(20),
            batch_size=2,
            sample_unit=Sequence(length=4),
        )
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(20, dtype=torch.float32),
                    ("next", "done"): torch.zeros(20, 1, dtype=torch.bool),
                },
                batch_size=[20],
            )
        )
        sample = rb.sample()
        assert sample.batch_size[0] == 8
        for key in ("sequence_id", "step_in_sequence", "validity_mask"):
            assert key in sample.keys()
        valid = sample["validity_mask"].reshape(2, 4)
        obs = sample["obs"].reshape(2, 4)
        step = sample["step_in_sequence"].reshape(2, 4).float()
        starts = obs - step
        assert valid[:, 0].all()
        assert (valid.int().diff(dim=1) <= 0).all()
        for row in range(2):
            row_valid = valid[row]
            assert (starts[row][row_valid] == starts[row][0]).all()

    def test_prioritized_weights_expanded_to_records(self):
        Sequence = self._sequence_cls()
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(20),
            sampler=PrioritizedSampler(20, alpha=0.7, beta=0.9),
            batch_size=2,
            sample_unit=Sequence(length=4),
        )
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(20, dtype=torch.float32),
                    ("next", "done"): torch.zeros(20, 1, dtype=torch.bool),
                },
                batch_size=[20],
            )
        )
        sample, info = rb.sample(return_info=True)
        assert sample.batch_size[0] == 8
        for value in info.values():
            assert torch.as_tensor(value).reshape(-1).shape[0] in (8,)

    def test_invalid_length_raises(self):
        Sequence = self._sequence_cls()
        with pytest.raises(ValueError):
            Sequence(length=0)
        with pytest.raises(ValueError):
            Sequence(length=4, episode_boundary="teleport")

    def test_include_reset_partially_filled_buffer(self):
        # Anchors close to the write head of a partially filled buffer must
        # not produce indices past the written region (repro: capacity 100,
        # 10 written, anchor 8, length 4 used to raise an IndexError).
        Sequence = self._sequence_cls()
        rb = TensorDictReplayBuffer(storage=LazyTensorStorage(100), batch_size=2)
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(10, dtype=torch.float32),
                    ("next", "done"): torch.zeros(10, 1, dtype=torch.bool),
                },
                batch_size=[10],
            )
        )
        unit = Sequence(length=4, episode_boundary="include_reset")
        index, info = self._expand(rb, unit, [8])
        assert index.tolist() == [8, 9, 9, 9]
        assert info["validity_mask"].tolist() == [True, True, False, False]
        # reading the storage with the produced indices must not raise
        rb._storage.get(index)

    def test_include_reset_does_not_splice_across_write_cursor(self):
        # On a full ring buffer the record after the newest one is the oldest
        # record: include_reset must clamp at the write cursor instead of
        # splicing new and old data with an all-True validity mask.
        Sequence = self._sequence_cls()
        rb = TensorDictReplayBuffer(storage=LazyTensorStorage(10), batch_size=2)
        size = 14
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(size, dtype=torch.float32),
                    ("next", "done"): torch.zeros(size, 1, dtype=torch.bool),
                },
                batch_size=[size],
            )
        )
        # physical slots 0..3 hold obs 10..13 (newest at slot 3),
        # slots 4..9 hold obs 4..9 (oldest at slot 4)
        unit = Sequence(length=4, episode_boundary="include_reset")
        index, info = self._expand(rb, unit, [2])
        assert index.tolist() == [2, 3, 3, 3]
        assert info["validity_mask"].tolist() == [True, True, False, False]
        obs = rb[:]["obs"][index]
        assert obs.tolist() == [12.0, 13.0, 13.0, 13.0]

    def test_requires_tensordict_storage(self):
        Sequence = self._sequence_cls()
        unit = Sequence(length=3)
        rb = ReplayBuffer(storage=ListStorage(10), batch_size=2)
        with pytest.raises(TypeError, match="TensorStorage"):
            unit.expand(torch.tensor([0, 1]), {}, rb._storage)
        # plain-tensor TensorStorage is rejected as well
        rb = ReplayBuffer(storage=LazyTensorStorage(10), batch_size=2)
        rb.extend(torch.arange(5))
        with pytest.raises(TypeError, match="TensorDict"):
            unit.expand(torch.tensor([0, 1]), {}, rb._storage)

    def test_scalar_info_entries_pass_through(self):
        Sequence = self._sequence_cls()
        rb = self._make_storage()
        unit = Sequence(length=3)
        _, info = unit.expand(
            torch.tensor([0, 6]),
            {"scalar_meta": 3.0, "per_anchor": torch.tensor([1.0, 2.0])},
            rb._storage,
        )
        assert info["scalar_meta"] == 3.0
        assert info["per_anchor"].tolist() == [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]

    def test_custom_nested_done_key(self):
        Sequence = self._sequence_cls()
        rb = TensorDictReplayBuffer(storage=LazyTensorStorage(10), batch_size=2)
        done = torch.zeros(10, 1, dtype=torch.bool)
        done[5] = done[9] = True
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(10, dtype=torch.float32),
                    ("stats", "episode_end"): done,
                },
                batch_size=[10],
            )
        )
        unit = Sequence(length=4, done_key=("stats", "episode_end"))
        index, info = self._expand(rb, unit, [4])
        assert index.tolist() == [4, 5, 5, 5]
        assert info["validity_mask"].tolist() == [True, True, False, False]

    @pytest.mark.parametrize(
        ("boundary", "expected_index", "expected_validity"),
        [
            ("pad", [3, 4, 4], [True, True, False]),
            ("stop", [2, 3, 4], [True, True, True]),
        ],
    )
    def test_none_done_key_uses_storage_boundary(
        self, boundary, expected_index, expected_validity
    ):
        Sequence = self._sequence_cls()
        rb = TensorDictReplayBuffer(storage=LazyTensorStorage(10), batch_size=2)
        rb.extend(TensorDict({"obs": torch.arange(5)}, batch_size=[5]))
        index, info = self._expand(
            rb,
            Sequence(length=3, episode_boundary=boundary, done_key=None),
            [3],
        )
        assert index.tolist() == expected_index
        assert info["validity_mask"].tolist() == expected_validity

    @pytest.mark.gpu
    @pytest.mark.skipif(
        not torch.cuda.is_available() and not torch.backends.mps.is_available(),
        reason="needs a non-CPU device (CUDA or MPS)",
    )
    def test_non_cpu_storage(self):
        # Storage on an accelerator with anchors on CPU (as samplers produce
        # them): expansion must not mix devices, and the returned indices
        # live on the anchor device like Transition's.
        Sequence = self._sequence_cls()
        device = "cuda" if torch.cuda.is_available() else "mps"
        done = torch.zeros(10, 1, dtype=torch.bool)
        done[5] = done[9] = True
        data = TensorDict(
            {
                "obs": torch.arange(10, dtype=torch.float32),
                ("next", "done"): done,
            },
            batch_size=[10],
        ).to(device)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(10, device=device),
            batch_size=2,
            sample_unit=Sequence(length=3),
        )
        rb.extend(data)
        anchors = torch.tensor([4], dtype=torch.long)
        for boundary in ("pad", "stop", "include_reset"):
            unit = Sequence(length=4, episode_boundary=boundary)
            index, info = unit.expand(anchors, {}, rb._storage)
            assert index.device == anchors.device
            assert info["validity_mask"].device == anchors.device
        sample = rb.sample()
        assert sample["obs"].shape[0] == 6


class TestSequenceMultidimensional:
    """Sequence expands time while preserving multidimensional lanes."""

    def _make_rb(self, time=8, lanes=2, capacity=None, done=None, unit=None):
        if capacity is None:
            capacity = time * lanes
        if done is None:
            done = torch.zeros(time, lanes, 1, dtype=torch.bool)
            done[-1] = True
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(capacity, ndim=2),
            dim_extend=0,
            batch_size=2,
            sample_unit=unit,
        )
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(time * lanes).reshape(time, lanes),
                    ("stats", "episode_end"): done,
                },
                batch_size=[time, lanes],
            )
        )
        return rb

    def test_time_expansion_preserves_lanes_and_nested_done_key(self):
        done = torch.zeros(8, 2, 1, dtype=torch.bool)
        done[4, 0] = True
        done[6, 1] = True
        done[7] = True
        rb = self._make_rb(done=done)
        unit = Sequence(
            length=2,
            burn_in=1,
            bootstrap=1,
            dilation=2,
            done_key=("stats", "episode_end"),
        )
        anchors = (torch.tensor([2, 2]), torch.tensor([0, 1]))

        index, info = unit.expand(anchors, {}, rb.storage)

        assert index[0].tolist() == [0, 2, 4, 4, 0, 2, 4, 6]
        assert index[1].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
        assert info["validity_mask"].tolist() == [
            True,
            True,
            True,
            False,
            True,
            True,
            True,
            True,
        ]
        assert info["learning_mask"].tolist() == [False, True, True, False] * 2
        assert info["anchor_index"].tolist() == [[2, 0]] * 4 + [[2, 1]] * 4

    def test_stop_shifts_time_but_retains_sampled_anchor(self):
        done = torch.zeros(8, 2, 1, dtype=torch.bool)
        done[4, 0] = True
        done[7] = True
        rb = self._make_rb(done=done)
        unit = Sequence(
            length=3,
            episode_boundary="stop",
            done_key=("stats", "episode_end"),
        )

        index, info = unit.expand(
            (torch.tensor([4]), torch.tensor([0])), {}, rb.storage
        )

        assert index[0].tolist() == [2, 3, 4]
        assert index[1].tolist() == [0, 0, 0]
        assert info["validity_mask"].all()
        assert info["anchor_index"].tolist() == [[4, 0]] * 3

    def test_include_reset_respects_multidimensional_ring_write_seam(self):
        rb = self._make_rb(time=8, capacity=12)
        unit = Sequence(
            length=3,
            episode_boundary="include_reset",
            done_key=("stats", "episode_end"),
        )

        wrapped, wrapped_info = unit.expand(
            (torch.tensor([5]), torch.tensor([1])), {}, rb.storage
        )
        clamped, clamped_info = unit.expand(
            (torch.tensor([1]), torch.tensor([1])), {}, rb.storage
        )

        assert wrapped[0].tolist() == [5, 0, 1]
        assert wrapped[1].tolist() == [1, 1, 1]
        assert wrapped_info["validity_mask"].all()
        assert clamped[0].tolist() == [1, 1, 1]
        assert clamped_info["validity_mask"].tolist() == [True, False, False]

    def test_sampling_emits_full_coordinate_metadata(self):
        unit = Sequence(
            length=3,
            done_key=("stats", "episode_end"),
        )
        rb = self._make_rb(time=5, unit=unit)

        sample, info = rb.sample(return_info=True)

        assert sample.batch_size == torch.Size([6])
        assert sample["index"].shape == torch.Size([6, 2])
        assert sample["anchor_index"].shape == torch.Size([6, 2])
        assert isinstance(info["index"], tuple)
        assert len(info["index"]) == 2
        lane = sample["index"].reshape(2, 3, 2)[..., 1]
        assert (lane == lane[:, :1]).all()

    def test_priority_reduction_uses_full_anchor_coordinate(self):
        rb = self._make_rb(time=5, unit=Sequence(length=2))
        data = TensorDict(
            {
                "anchor_index": torch.tensor(
                    [[2, 0], [2, 0], [2, 1], [2, 1], [2, 0], [2, 0]]
                ),
                "validity_mask": torch.tensor([True, False, True, True, True, True]),
            },
            batch_size=[6],
        )
        priority = torch.tensor([1.0, 99.0, 3.0, 4.0, 5.0, 6.0])

        anchor, reduced = rb._anchor_reduced_priority(data, priority)

        assert anchor.tolist() == [[2, 0], [2, 1]]
        assert reduced.tolist() == [6.0, 4.0]

    def test_priority_update_routes_to_multidimensional_anchors(self):
        rb = TensorDictPrioritizedReplayBuffer(
            alpha=1.0,
            beta=1.0,
            storage=LazyTensorStorage(10, ndim=2),
            dim_extend=0,
            sample_unit=Sequence(length=2),
        )
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(10).reshape(5, 2),
                    ("next", "done"): torch.zeros(5, 2, 1, dtype=torch.bool),
                },
                batch_size=[5, 2],
            )
        )
        coordinates = torch.cartesian_prod(torch.arange(5), torch.arange(2))
        rb.update_priority(coordinates, torch.ones(10))
        index, info = rb._sample_unit.expand(
            (torch.tensor([2, 2, 2]), torch.tensor([0, 1, 0])), {}, rb.storage
        )
        data = rb.storage.get(index)
        data.set("index", torch.stack(index, -1))
        data.set("anchor_index", info["anchor_index"])
        data.set(
            "validity_mask",
            torch.tensor([True, False, True, True, True, True]),
        )
        data.set("td_error", torch.tensor([1.0, 99.0, 3.0, 4.0, 5.0, 6.0]))
        before = torch.tensor([float(rb.sampler._sum_tree[i]) for i in range(10)])

        rb.update_tensordict_priority(data)

        after = torch.tensor([float(rb.sampler._sum_tree[i]) for i in range(10)])
        assert (before != after).nonzero().squeeze(-1).tolist() == [4, 5]
        assert after[4].item() == pytest.approx(6.0)
        assert after[5].item() == pytest.approx(4.0)

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_cuda_storage_with_cpu_multidimensional_anchors(self):
        done = torch.zeros(5, 2, 1, dtype=torch.bool, device="cuda")
        done[-1] = True
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(10, ndim=2, device="cuda"),
            dim_extend=0,
        )
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(10, device="cuda").reshape(5, 2),
                    ("next", "done"): done,
                },
                batch_size=[5, 2],
                device="cuda",
            )
        )
        anchors = (torch.tensor([1]), torch.tensor([1]))

        index, info = Sequence(length=3).expand(anchors, {}, rb.storage)

        assert all(component.device.type == "cpu" for component in index)
        assert index[0].tolist() == [1, 2, 3]
        assert index[1].tolist() == [1, 1, 1]
        assert info["validity_mask"].device.type == "cpu"


class TestSequenceBurnInBootstrap:
    """Executable spec for Sequence burn-in, bootstrap and dilation (#4039, piece 3).

    Contract pinned by this class:

    - ``Sequence(..., burn_in=0, bootstrap=0, dilation=1)`` extends the window
      around each anchor: ``burn_in`` records before the anchor, the learning
      region of ``length`` records starting at the anchor, then ``bootstrap``
      records after it. Total records per anchor:
      ``burn_in + length + bootstrap``.
    - A new per-record ``"learning_mask"`` info entry is True exactly on the
      learning region; ``"validity_mask"`` keeps its meaning (real, in-episode
      data). ``"step_in_sequence"`` runs 0..total-1 across the whole window.
    - Burn-in never shifts the anchor: entries before the anchor's episode
      start are invalid and clamped to the episode start, whatever the
      boundary policy. Bootstrap entries follow ``episode_boundary`` at the
      episode end like any tail entry.
    - ``dilation`` spaces the records of the window uniformly.
    - Defaults reproduce the base Sequence behavior exactly.
    - ``burn_in < 0``, ``bootstrap < 0`` or ``dilation < 1`` raise ``ValueError``.
    """

    def _sequence_cls(self):
        # Sequence is part of the public API: use the public import path.
        return Sequence

    def _make_storage(self, capacity=10, done_at=(5, 9)):
        rb = TensorDictReplayBuffer(storage=LazyTensorStorage(capacity), batch_size=4)
        done = torch.zeros(capacity, 1, dtype=torch.bool)
        for idx in done_at:
            done[idx] = True
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(capacity, dtype=torch.float32),
                    ("next", "done"): done,
                },
                batch_size=[capacity],
            )
        )
        return rb

    def _expand(self, rb, unit, anchors):
        index, info = unit.expand(
            torch.as_tensor(anchors, dtype=torch.long), {}, rb._storage
        )
        return torch.as_tensor(index), info

    def test_burn_in_prepends_records(self):
        Sequence = self._sequence_cls()
        rb = self._make_storage()
        index, info = self._expand(rb, Sequence(length=2, burn_in=2), [8])
        assert index.tolist() == [6, 7, 8, 9]
        assert info["learning_mask"].tolist() == [False, False, True, True]
        assert info["validity_mask"].all()
        assert info["step_in_sequence"].tolist() == [0, 1, 2, 3]

    def test_burn_in_clamped_at_episode_start(self):
        Sequence = self._sequence_cls()
        rb = self._make_storage()
        index, info = self._expand(rb, Sequence(length=2, burn_in=2), [6])
        assert index.tolist() == [6, 6, 6, 7]
        assert info["validity_mask"].tolist() == [False, False, True, True]
        assert info["learning_mask"].tolist() == [False, False, True, True]

    def test_bootstrap_appends_records(self):
        Sequence = self._sequence_cls()
        rb = self._make_storage()
        index, info = self._expand(rb, Sequence(length=2, bootstrap=1), [6])
        assert index.tolist() == [6, 7, 8]
        assert info["learning_mask"].tolist() == [True, True, False]
        assert info["validity_mask"].all()

    def test_bootstrap_masked_at_episode_end(self):
        Sequence = self._sequence_cls()
        rb = self._make_storage()
        index, info = self._expand(
            rb, Sequence(length=2, bootstrap=1, episode_boundary="pad"), [8]
        )
        assert index.tolist() == [8, 9, 9]
        assert info["validity_mask"].tolist() == [True, True, False]
        assert info["learning_mask"].tolist() == [True, True, False]

    def test_stop_shifts_bootstrap_inside_episode(self):
        Sequence = self._sequence_cls()
        rb = self._make_storage()
        index, info = self._expand(
            rb, Sequence(length=2, bootstrap=1, episode_boundary="stop"), [4]
        )
        assert index.tolist() == [3, 4, 5]
        assert info["validity_mask"].tolist() == [True, True, True]
        assert info["learning_mask"].tolist() == [True, True, False]
        assert info["anchor_index"].tolist() == [4, 4, 4]

    def test_dilation_spaces_the_window(self):
        Sequence = self._sequence_cls()
        rb = self._make_storage(done_at=(9,))
        index, info = self._expand(rb, Sequence(length=3, dilation=2), [0])
        assert index.tolist() == [0, 2, 4]
        assert info["step_in_sequence"].tolist() == [0, 1, 2]
        assert info["validity_mask"].all()

    def test_defaults_match_base_sequence(self):
        Sequence = self._sequence_cls()
        rb = self._make_storage()
        base_index, base_info = self._expand(rb, Sequence(length=3), [1, 6])
        ext_index, ext_info = self._expand(
            rb, Sequence(length=3, burn_in=0, bootstrap=0, dilation=1), [1, 6]
        )
        assert base_index.tolist() == ext_index.tolist()
        torch.testing.assert_close(
            base_info["validity_mask"], ext_info["validity_mask"]
        )
        assert ext_info["learning_mask"].all()

    def test_window_size_through_sampling(self):
        Sequence = self._sequence_cls()
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(30),
            batch_size=2,
            sample_unit=Sequence(length=3, burn_in=2, bootstrap=1),
        )
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(30, dtype=torch.float32),
                    ("next", "done"): torch.zeros(30, 1, dtype=torch.bool),
                },
                batch_size=[30],
            )
        )
        sample = rb.sample()
        assert sample.batch_size[0] == 2 * (2 + 3 + 1)
        assert "learning_mask" in sample.keys()
        assert sample["learning_mask"].sum() == 2 * 3

    def test_include_reset_does_not_read_unwritten_slots(self):
        Sequence = self._sequence_cls()
        rb = TensorDictReplayBuffer(storage=LazyTensorStorage(20), batch_size=2)
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(10, dtype=torch.float32),
                    ("next", "done"): torch.zeros(10, 1, dtype=torch.bool),
                },
                batch_size=[10],
            )
        )
        backward = Sequence(length=3, burn_in=2, episode_boundary="include_reset")
        index, info = backward.expand(torch.tensor([0]), {}, rb._storage)
        assert index.min() >= 0
        assert index.max() < 10
        assert info["validity_mask"].tolist() == [False, False, True, True, True]
        forward = Sequence(length=4, episode_boundary="include_reset")
        index, info = forward.expand(torch.tensor([8]), {}, rb._storage)
        assert index.max() < 10
        assert info["validity_mask"].tolist() == [True, True, False, False]

    def test_validation(self):
        Sequence = self._sequence_cls()
        with pytest.raises(ValueError):
            Sequence(length=3, burn_in=-1)
        with pytest.raises(ValueError):
            Sequence(length=3, bootstrap=-1)
        with pytest.raises(ValueError, match="dilation"):
            Sequence(length=3, dilation=0)

    def test_include_reset_burn_in_respects_write_cursor(self):
        # Burn-in walks backward from the anchor: on a full ring buffer it
        # must clamp at the oldest record instead of wrapping past the write
        # seam into the newest data.
        Sequence = self._sequence_cls()
        rb = TensorDictReplayBuffer(storage=LazyTensorStorage(10), batch_size=2)
        size = 14
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(size, dtype=torch.float32),
                    ("next", "done"): torch.zeros(size, 1, dtype=torch.bool),
                },
                batch_size=[size],
            )
        )
        # physical slots 0..3 hold obs 10..13 (newest at slot 3),
        # slots 4..9 hold obs 4..9 (oldest at slot 4)
        unit = Sequence(length=2, burn_in=2, episode_boundary="include_reset")
        index, info = unit.expand(torch.tensor([5]), {}, rb._storage)
        assert index.tolist() == [4, 4, 5, 6]
        assert info["validity_mask"].tolist() == [False, True, True, True]
        obs = rb[:]["obs"][index]
        assert obs.tolist() == [4.0, 4.0, 5.0, 6.0]


class TestSequencePrioritySemantics:
    """Executable spec for sequence priority semantics and distribution
    invariance (#4039, piece 4, first half).

    Contract pinned by this class:

    - Priorities live per anchor. The Sequence unit adds a per-record
      ``"anchor_index"`` info entry (the storage index of each record's
      anchor) so priorities can be updated for the anchors of sampled
      sequences through the ordinary ``update_priority`` path.
    - Per-anchor sampler entries such as importance weights are expanded
      block-constant: reshaped to ``[anchors, window]``, every row is
      constant.
    - Range expansion does not change the anchor selection distribution:
      anchors drawn through a Sequence unit follow the same distribution as
      anchors drawn through Transition, both for uniform and prioritized
      sampling.

    The distribution tests are statistical: seeded, with wide tolerance
    bands chosen to keep them deterministic in CI.
    """

    def _sequence_cls(self):
        # Sequence is part of the public API: use the public import path.
        return Sequence

    def _make_rb(self, sampler=None, unit=None, capacity=20, batch_size=4):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(capacity),
            sampler=sampler if sampler is not None else RandomSampler(),
            batch_size=batch_size,
            sample_unit=unit,
            generator=torch.Generator().manual_seed(0),
        )
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(capacity, dtype=torch.float32),
                    ("next", "done"): torch.zeros(capacity, 1, dtype=torch.bool),
                },
                batch_size=[capacity],
            )
        )
        return rb

    def _anchor_counts(self, rb, unit_length, draws=400, capacity=20):
        counts = torch.zeros(capacity)
        for _ in range(draws):
            _, info = rb.sample(return_info=True)
            if unit_length == 1:
                anchors = torch.as_tensor(info["index"]).reshape(-1)
            else:
                anchors = torch.as_tensor(info["anchor_index"]).reshape(-1)[
                    ::unit_length
                ]
            counts += torch.bincount(anchors, minlength=capacity)
        return counts / counts.sum()

    def test_anchor_index_metadata(self):
        Sequence = self._sequence_cls()
        rb = self._make_rb()
        index, info = Sequence(length=3).expand(torch.tensor([1, 6]), {}, rb._storage)
        assert info["anchor_index"].tolist() == [1, 1, 1, 6, 6, 6]

    def test_user_anchor_index_ignored_without_sequence_unit(self):
        rb = TensorDictReplayBuffer(storage=LazyTensorStorage(4))
        data = TensorDict(
            {
                "index": torch.tensor([0, 1]),
                "anchor_index": torch.tensor([3, 3]),
                "td_error": torch.tensor([1.0, 2.0]),
            },
            batch_size=[2],
        )
        assert rb._anchor_reduced_priority(data, data["td_error"]) is None

    def test_weights_are_block_constant(self):
        Sequence = self._sequence_cls()
        length = 4
        rb = self._make_rb(
            sampler=PrioritizedSampler(20, alpha=0.7, beta=0.9),
            unit=Sequence(length=length),
        )
        rb.update_priority(index=torch.arange(20), priority=torch.rand(20) + 0.1)
        _, info = rb.sample(return_info=True)
        records = 4 * length
        structural = {
            "index",
            "index_generation",
            "sequence_id",
            "step_in_sequence",
            "anchor_index",
        }
        checked = 0
        for key, value in info.items():
            value = torch.as_tensor(value).reshape(-1)
            if (
                key in structural
                or value.numel() != records
                or value.dtype == torch.bool
            ):
                continue
            blocks = value.reshape(4, length).float()
            torch.testing.assert_close(blocks, blocks[:, :1].expand_as(blocks))
            checked += 1
        assert checked > 0

    def test_uniform_anchor_distribution_unchanged(self):
        Sequence = self._sequence_cls()
        expected = 1.0 / 20
        for unit, unit_length in ((None, 1), (Sequence(length=2), 2)):
            rb = self._make_rb(unit=unit)
            freqs = self._anchor_counts(rb, unit_length)
            assert (freqs > 0.4 * expected).all()
            assert (freqs < 1.9 * expected).all()

    def test_prioritized_anchor_distribution_unchanged(self):
        Sequence = self._sequence_cls()
        priorities = torch.ones(20)
        priorities[10:] = 9.0
        for unit, unit_length in ((None, 1), (Sequence(length=2), 2)):
            rb = self._make_rb(
                sampler=PrioritizedSampler(20, alpha=1.0, beta=1.0),
                unit=unit,
            )
            rb.update_priority(index=torch.arange(20), priority=priorities)
            freqs = self._anchor_counts(rb, unit_length)
            high_share = freqs[10:].sum().item()
            assert 0.8 < high_share < 0.98

    def test_update_tensordict_priority_routes_to_anchors(self):
        # update_tensordict_priority on an expanded sample must write to the
        # anchor slots only, reducing per-record priorities with a max over
        # each anchor's valid records: padded records never pollute the
        # priorities of unrelated storage slots, and duplicate anchors are
        # reduced before writing (well-defined, last-write-wins-free).
        Sequence = self._sequence_cls()
        rb = TensorDictPrioritizedReplayBuffer(
            alpha=1.0,
            beta=1.0,
            storage=LazyTensorStorage(20),
            batch_size=2,
            sample_unit=Sequence(length=4),
        )
        done = torch.zeros(20, 1, dtype=torch.bool)
        done[9] = done[19] = True
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(20, dtype=torch.float32),
                    ("next", "done"): done,
                },
                batch_size=[20],
            )
        )
        rb.update_priority(index=torch.arange(20), priority=torch.ones(20))
        # deterministic "sample": two windows sharing anchor 7, crossing the
        # episode end at 9 (last record padded and invalid)
        unit = Sequence(length=4, episode_boundary="pad")
        index, info = unit.expand(torch.tensor([7, 7]), {}, rb._storage)
        data = rb._storage.get(index)
        data.set("index", index)
        data.set("anchor_index", info["anchor_index"])
        data.set("validity_mask", info["validity_mask"])
        assert info["validity_mask"].tolist() == [True, True, True, False] * 2
        # huge errors on the padded (invalid) records must be ignored
        data.set("td_error", torch.tensor([1.0, 2.0, 3.0, 50.0, 4.0, 5.0, 6.0, 60.0]))
        before = torch.tensor([float(rb.sampler._sum_tree[i]) for i in range(20)])
        rb.update_tensordict_priority(data)
        after = torch.tensor([float(rb.sampler._sum_tree[i]) for i in range(20)])
        changed = (before != after).nonzero().squeeze(-1)
        assert changed.tolist() == [7]
        # max over the valid records of both duplicate windows
        assert after[7].item() == pytest.approx(6.0, rel=1e-4)
        # end-to-end: a sampled batch carries the metadata automatically and
        # only anchor slots are touched
        sample = rb.sample()
        sample.set("td_error", torch.rand(sample.shape[0]) + 0.5)
        before = torch.tensor([float(rb.sampler._sum_tree[i]) for i in range(20)])
        rb.update_tensordict_priority(sample)
        after = torch.tensor([float(rb.sampler._sum_tree[i]) for i in range(20)])
        changed = set((before != after).nonzero().squeeze(-1).tolist())
        anchors = set(sample.get("anchor_index").reshape(-1).tolist())
        assert changed.issubset(anchors)

    def test_update_priority_via_anchor_index(self):
        Sequence = self._sequence_cls()
        rb = self._make_rb(
            sampler=PrioritizedSampler(20, alpha=1.0, beta=1.0),
            unit=Sequence(length=2),
        )
        rb.update_priority(index=torch.arange(20), priority=torch.ones(20))
        _, info = rb.sample(return_info=True)
        boosted = int(torch.as_tensor(info["anchor_index"]).reshape(-1)[0])
        rb.update_priority(
            index=torch.tensor([boosted]), priority=torch.tensor([1000.0])
        )
        freqs = self._anchor_counts(rb, unit_length=2, draws=200)
        assert freqs[boosted] > 0.5


class TestUpdateIfPresent:
    """Executable spec for ReplayBuffer.update_if_present (RFC step 2).

    Contract pinned by this class:

    - Signature: ``rb.update_if_present(index=..., generation=..., patch=...)``
      with keyword-only arguments. ``patch`` maps tensordict keys (flat or
      nested) to tensors whose leading dimension equals ``len(index)``.
    - Records whose (index, generation) pair is still live receive every
      patch key; records whose slot was reused or emptied are skipped and
      their current content is never modified.
    - The result exposes ``updated`` (bool tensor aligned with the input
      index order), ``updated_count`` and ``stale_count``.
    - Updating a record does not consume its handle: the same (index,
      generation) pair keeps working until the slot is rewritten.
    - The whole patch is validated before any write: an unknown key raises
      ``KeyError``, a shape or dtype mismatch raises ``ValueError``, and in
      both cases storage is left byte-for-byte untouched, even when other
      keys of the same patch were valid.
    - Storages that cannot validate generations, and writers that were not
      constructed with ``track_generations=True`` (tracking is opt-in), raise
      a capability error mentioning "conditional" instead of writing through
      raw indices.
    """

    def _make_rb(self, size=10):
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(size),
            writer=TensorDictRoundRobinWriter(track_generations=True),
            batch_size=4,
        )
        data = TensorDict(
            {
                "obs": torch.arange(size, dtype=torch.float32)
                .unsqueeze(-1)
                .expand(size, 3)
                .clone(),
                "info": {"label": torch.zeros(size, dtype=torch.int64)},
            },
            batch_size=[size],
        )
        index = rb.extend(data)
        generation = rb._writer.generations_of(index)
        return rb, data, index, generation

    def test_updates_live_records(self):
        rb, _, index, generation = self._make_rb()
        patch = {"obs": torch.full((10, 3), 42.0)}
        result = rb.update_if_present(index=index, generation=generation, patch=patch)
        assert result.updated.dtype == torch.bool
        assert result.updated.all()
        assert result.updated_count == 10
        assert result.stale_count == 0
        torch.testing.assert_close(rb[:]["obs"], patch["obs"])

    def test_update_invalidates_derived_caches(self):
        # Caches keyed on the storage revision (boundary caches, the
        # fragmented trajectory index) must see conditional patches.
        rb, _, index, generation = self._make_rb()
        revision = rb._storage._mutation_revision
        patch = {"obs": torch.full((10, 3), 42.0)}
        rb.update_if_present(index=index, generation=generation, patch=patch)
        assert rb._storage._mutation_revision > revision

    def test_stale_records_skipped_and_unmodified(self):
        rb, _, index, generation = self._make_rb()
        overwrite = TensorDict(
            {
                "obs": torch.full((4, 3), -1.0),
                "info": {"label": torch.ones(4, dtype=torch.int64)},
            },
            batch_size=[4],
        )
        rb.extend(overwrite)
        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.full((10, 3), 42.0)},
        )
        assert result.updated.tolist() == [False] * 4 + [True] * 6
        assert result.updated_count == 6
        assert result.stale_count == 4
        torch.testing.assert_close(rb[:]["obs"][:4], overwrite["obs"])
        torch.testing.assert_close(rb[:]["obs"][4:], torch.full((6, 3), 42.0))

    def test_mask_aligns_with_input_order(self):
        rb, _, index, generation = self._make_rb()
        rb.extend(
            TensorDict(
                {
                    "obs": torch.zeros(4, 3),
                    "info": {"label": torch.zeros(4, dtype=torch.int64)},
                },
                batch_size=[4],
            )
        )
        permutation = torch.tensor([7, 0, 5, 2, 9, 1])
        result = rb.update_if_present(
            index=index[permutation],
            generation=generation[permutation],
            patch={"obs": torch.full((6, 3), 42.0)},
        )
        expected_live = (permutation >= 4).tolist()
        assert result.updated.tolist() == expected_live

    def test_handle_survives_repeated_updates(self):
        rb, _, index, generation = self._make_rb()
        for value in (1.0, 2.0):
            result = rb.update_if_present(
                index=index,
                generation=generation,
                patch={"obs": torch.full((10, 3), value)},
            )
            assert result.updated.all()
        torch.testing.assert_close(rb[:]["obs"], torch.full((10, 3), 2.0))

    def test_unknown_key_raises_and_storage_untouched(self):
        rb, data, index, generation = self._make_rb()
        with pytest.raises(KeyError):
            rb.update_if_present(
                index=index,
                generation=generation,
                patch={"not_a_key": torch.zeros(10, 3)},
            )
        torch.testing.assert_close(rb[:]["obs"], data["obs"])

    def test_invalid_shape_or_dtype_raises_before_any_write(self):
        rb, data, index, generation = self._make_rb()
        with pytest.raises(ValueError):
            rb.update_if_present(
                index=index,
                generation=generation,
                patch={
                    "obs": torch.full((10, 3), 42.0),
                    ("info", "label"): torch.zeros(10, 5, dtype=torch.int64),
                },
            )
        with pytest.raises(ValueError):
            rb.update_if_present(
                index=index,
                generation=generation,
                patch={"obs": torch.zeros(10, 3, dtype=torch.int64)},
            )
        torch.testing.assert_close(rb[:]["obs"], data["obs"])
        torch.testing.assert_close(rb[:]["info", "label"], data["info", "label"])

    def test_nested_key_patch(self):
        rb, _, index, generation = self._make_rb()
        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={("info", "label"): torch.full((10,), 7, dtype=torch.int64)},
        )
        assert result.updated.all()
        assert (rb[:]["info", "label"] == 7).all()

    def test_capability_error_on_list_storage(self):
        rb = ReplayBuffer(storage=ListStorage(10))
        index = rb.extend([torch.randn(3) for _ in range(5)])
        with pytest.raises(
            (RuntimeError, TypeError, NotImplementedError), match="(?i)conditional"
        ):
            rb.update_if_present(
                index=torch.as_tensor(index),
                generation=torch.zeros(5, dtype=torch.int64),
                patch={"obs": torch.zeros(5, 3)},
            )

    def test_capability_error_without_generation_tracking(self):
        # Generation tracking is opt-in; the default writer does not track.
        rb = TensorDictReplayBuffer(storage=LazyTensorStorage(10), batch_size=4)
        index = rb.extend(TensorDict({"obs": torch.zeros(10, 3)}, batch_size=[10]))
        with pytest.raises(RuntimeError, match="(?i)conditional"):
            rb.update_if_present(
                index=index,
                generation=torch.zeros(10, dtype=torch.int64),
                patch={"obs": torch.ones(10, 3)},
            )

    def test_empty_invalidates_handles(self):
        rb, _, index, generation = self._make_rb()
        rb.empty()
        rb.extend(
            TensorDict(
                {
                    "obs": torch.zeros(10, 3),
                    "info": {"label": torch.zeros(10, dtype=torch.int64)},
                },
                batch_size=[10],
            )
        )
        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.full((10, 3), 42.0)},
        )
        assert not result.updated.any()
        assert result.stale_count == 10
        assert (rb[:]["obs"] == 0).all()

    def test_never_written_slot_is_stale(self):
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(10),
            writer=TensorDictRoundRobinWriter(track_generations=True),
            batch_size=4,
        )
        rb.extend(TensorDict({"obs": torch.zeros(5, 3)}, batch_size=[5]))
        index = torch.tensor([7])
        generation = rb._writer.generations_of(index)
        before = rb._storage._storage["obs"][index].clone()

        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.full((1, 3), 42.0)},
        )

        assert generation.item() == -1
        assert not result.updated.item()
        assert result.stale_count == 1
        assert len(rb) == 5
        torch.testing.assert_close(
            rb._storage._storage["obs"][index], before, equal_nan=True
        )

    def test_sampled_handles_roundtrip(self):
        rb, _, _, _ = self._make_rb()
        sample = rb.sample()
        batch = sample.batch_size[0]
        index = sample.get("index").reshape(batch, -1)[:, 0]
        generation = sample.get("index_generation").reshape(batch, -1)[:, 0]
        marker = torch.full((batch, 3), 123.0)
        result = rb.update_if_present(
            index=index, generation=generation, patch={"obs": marker}
        )
        assert result.updated.all()
        torch.testing.assert_close(rb[:]["obs"][index], marker)

    def test_multidim_storage_roundtrip(self):
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(6, ndim=2),
            writer=TensorDictRoundRobinWriter(track_generations=True),
            batch_size=4,
        )
        data = TensorDict(
            {"obs": torch.arange(6, dtype=torch.float32).reshape(2, 3)},
            batch_size=[2, 3],
        )
        index = rb.extend(data)
        generation = rb._writer.generations_of(index)
        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.full_like(data["obs"], 42.0)},
        )
        assert result.updated.all()
        assert (rb[:]["obs"] == 42.0).all()

    def test_concurrent_updates_do_not_tear_records(self):
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(64),
            writer=TensorDictRoundRobinWriter(track_generations=True),
            batch_size=8,
        )
        rb.extend(
            TensorDict({"a": torch.zeros(64), "b": torch.zeros(64)}, batch_size=[64])
        )
        stop = threading.Event()
        errors = []

        def writer_loop():
            value = 1.0
            try:
                while not stop.is_set():
                    rb.extend(
                        TensorDict(
                            {
                                "a": torch.full((8,), value),
                                "b": torch.full((8,), value),
                            },
                            batch_size=[8],
                        )
                    )
                    value += 1.0
            except Exception as err:
                errors.append(err)

        thread = threading.Thread(target=writer_loop)
        thread.start()
        try:
            for step in range(200):
                sample = rb.sample()
                batch = sample.batch_size[0]
                index = sample.get("index").reshape(batch, -1)[:, 0]
                generation = sample.get("index_generation").reshape(batch, -1)[:, 0]
                marker = torch.full((batch,), 10_000.0 + step)
                rb.update_if_present(
                    index=index,
                    generation=generation,
                    patch={"a": marker, "b": marker},
                )
                content = rb[:]
                torch.testing.assert_close(content["a"], content["b"])
        finally:
            stop.set()
            thread.join(timeout=10)
        assert not errors


class TestUpdateIfPresentVersioned:
    """Executable spec for the compare-version facility (#4040, RFC extension).

    Contract pinned by this class:

    - The facility activates when ``version_key`` and ``version`` are both
      passed; passing one without the other raises ``ValueError``. When
      inactive, behavior is unchanged and ``result.version_rejected`` is
      ``None``.
    - For generation-live records, the patch applies iff
      ``version > stored`` (``require_newer=True``) or ``version >= stored``
      (``require_newer=False``, the default). Records that fail the check are
      reported in ``result.version_rejected`` and left untouched.
    - Records that pass both checks get ``version`` written into
      ``version_key`` atomically with the patch; ``version_key`` may not
      appear in ``patch``.
    - Generation staleness takes precedence: every input record lands in
      exactly one of updated / version_rejected / stale.
    - Rejection is deterministic and side-effect free: retrying an outdated
      update yields the same result and mutates nothing.
    - ``version`` accepts a Python int (broadcast) or an int64 tensor with
      one entry per record.
    """

    def _make_rb(self, size=10, version_shape=()):
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(size),
            writer=TensorDictRoundRobinWriter(track_generations=True),
            batch_size=4,
        )
        data = TensorDict(
            {
                "obs": torch.arange(size, dtype=torch.float32)
                .unsqueeze(-1)
                .expand(size, 3)
                .clone(),
                "state_version": torch.full(
                    (size, *version_shape), 5, dtype=torch.int64
                ),
            },
            batch_size=[size],
        )
        index = rb.extend(data)
        generation = rb._writer.generations_of(index)
        return rb, data, index, generation

    def test_newer_version_applies_and_is_written_back(self):
        rb, _, index, generation = self._make_rb()
        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.full((10, 3), 42.0)},
            version_key="state_version",
            version=6,
            require_newer=True,
        )
        assert result.updated.all()
        assert result.version_rejected is not None
        assert not result.version_rejected.any()
        assert result.version_rejected_count == 0
        assert (rb[:]["obs"] == 42.0).all()
        assert (rb[:]["state_version"] == 6).all()

    def test_equal_version_rejected_when_require_newer(self):
        rb, data, index, generation = self._make_rb()
        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.full((10, 3), 42.0)},
            version_key="state_version",
            version=5,
            require_newer=True,
        )
        assert not result.updated.any()
        assert result.version_rejected.all()
        assert result.version_rejected_count == 10
        torch.testing.assert_close(rb[:]["obs"], data["obs"])
        assert (rb[:]["state_version"] == 5).all()

    def test_equal_version_applies_when_not_require_newer(self):
        rb, _, index, generation = self._make_rb()
        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.full((10, 3), 42.0)},
            version_key="state_version",
            version=5,
        )
        assert result.updated.all()
        assert (rb[:]["obs"] == 42.0).all()

    def test_older_async_writer_loses_deterministically(self):
        rb, data, index, generation = self._make_rb()
        newer = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.full((10, 3), 2.0)},
            version_key="state_version",
            version=7,
            require_newer=True,
        )
        assert newer.updated.all()
        for _ in range(3):
            older = rb.update_if_present(
                index=index,
                generation=generation,
                patch={"obs": torch.full((10, 3), 1.0)},
                version_key="state_version",
                version=6,
                require_newer=True,
            )
            assert not older.updated.any()
            assert older.version_rejected.all()
            assert (rb[:]["obs"] == 2.0).all()
            assert (rb[:]["state_version"] == 7).all()

    def test_stale_takes_precedence_over_version(self):
        rb, _, index, generation = self._make_rb()
        rb.extend(
            TensorDict(
                {
                    "obs": torch.zeros(4, 3),
                    "state_version": torch.zeros(4, dtype=torch.int64),
                },
                batch_size=[4],
            )
        )
        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.full((10, 3), 42.0)},
            version_key="state_version",
            version=1,
            require_newer=True,
        )
        assert result.updated.tolist() == [False] * 10
        assert result.version_rejected.tolist() == [False] * 4 + [True] * 6
        assert result.stale_count == 4
        assert result.version_rejected_count == 6
        assert not (result.updated & result.version_rejected).any()

    def test_per_record_version_tensor(self):
        rb, _, index, generation = self._make_rb()
        versions = torch.tensor([6, 6, 6, 6, 6, 4, 4, 4, 4, 4], dtype=torch.int64)
        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.full((10, 3), 42.0)},
            version_key="state_version",
            version=versions,
            require_newer=True,
        )
        assert result.updated.tolist() == [True] * 5 + [False] * 5
        assert result.version_rejected.tolist() == [False] * 5 + [True] * 5
        assert (rb[:]["state_version"][:5] == 6).all()
        assert (rb[:]["state_version"][5:] == 5).all()

    def test_validation_errors_leave_storage_untouched(self):
        rb, data, index, generation = self._make_rb()
        with pytest.raises(ValueError):
            rb.update_if_present(
                index=index,
                generation=generation,
                patch={"obs": torch.zeros(10, 3)},
                version_key="state_version",
            )
        with pytest.raises(KeyError):
            rb.update_if_present(
                index=index,
                generation=generation,
                patch={"obs": torch.zeros(10, 3)},
                version_key="not_a_key",
                version=6,
            )
        with pytest.raises(ValueError):
            rb.update_if_present(
                index=index,
                generation=generation,
                patch={"obs": torch.zeros(10, 3)},
                version_key="obs",
                version=6,
            )
        with pytest.raises(ValueError):
            rb.update_if_present(
                index=index,
                generation=generation,
                patch={"state_version": torch.zeros(10, dtype=torch.int64)},
                version_key="state_version",
                version=6,
            )
        torch.testing.assert_close(rb[:]["obs"], data["obs"])
        assert (rb[:]["state_version"] == 5).all()

    def test_facility_absent_is_backward_compatible(self):
        rb, _, index, generation = self._make_rb()
        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.full((10, 3), 42.0)},
        )
        assert result.updated.all()
        assert result.version_rejected is None
        assert (rb[:]["state_version"] == 5).all()

    @pytest.mark.parametrize("storage_type", ["tensor", "memmap"])
    def test_checkpoint_roundtrip_preserves_mutable_fields_and_generations(
        self, storage_type
    ):
        size = 10
        if storage_type == "memmap":
            storage_in = LazyMemmapStorage(size)
            storage_out = LazyMemmapStorage(size)
        else:
            storage_in = LazyTensorStorage(size)
            storage_out = LazyTensorStorage(size)

        rb = TensorDictReplayBuffer(
            storage=storage_in,
            writer=TensorDictRoundRobinWriter(track_generations=True),
            batch_size=4,
        )
        data = TensorDict(
            {
                "obs": torch.arange(size, dtype=torch.float32)
                .unsqueeze(-1)
                .expand(size, 3)
                .clone(),
                "state_version": torch.full((size,), 5, dtype=torch.int64),
            },
            batch_size=[size],
        )
        index = rb.extend(data)
        generation = rb._writer.generations_of(index)

        sd = rb.state_dict()

        new_rb = TensorDictReplayBuffer(
            storage=storage_out,
            writer=TensorDictRoundRobinWriter(track_generations=True),
            batch_size=4,
        )
        new_rb.load_state_dict(sd)

        result = new_rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.full((size, 3), 42.0)},
            version_key="state_version",
            version=6,
            require_newer=True,
        )

        assert result.updated.all()
        assert not result.version_rejected.any()
        assert (new_rb[:]["obs"] == 42.0).all()
        assert (new_rb[:]["state_version"] == 6).all()

    def test_duplicate_handles_resolve_to_max_version(self):
        # Two handles on the same slot in one call: only the row carrying the
        # highest incoming version is applied, whatever the input order, and
        # the losing row is reported as version_rejected.
        for versions, values, expected_version, expected_value in (
            ([7, 6], [7.0, 6.0], 7, 7.0),
            ([6, 7], [6.0, 7.0], 7, 7.0),
        ):
            rb, _, index, generation = self._make_rb()
            dup_index = torch.stack([index[0], index[0]])
            dup_generation = torch.stack([generation[0], generation[0]])
            result = rb.update_if_present(
                index=dup_index,
                generation=dup_generation,
                patch={"obs": torch.tensor(values).unsqueeze(-1).expand(2, 3).clone()},
                version_key="state_version",
                version=torch.tensor(versions, dtype=torch.int64),
                require_newer=True,
            )
            winner = versions.index(max(versions))
            assert result.updated.tolist() == [i == winner for i in range(2)]
            assert result.version_rejected.tolist() == [i != winner for i in range(2)]
            assert result.updated_count == 1
            assert result.version_rejected_count == 1
            assert result.stale_count == 0
            assert rb[:]["state_version"][0].item() == expected_version
            assert (rb[:]["obs"][0] == expected_value).all()

    def test_trailing_singleton_version_leaf(self):
        # A [N, 1]-shaped version field is treated as one scalar per record.
        rb, _, index, generation = self._make_rb(version_shape=(1,))
        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.full((10, 3), 42.0)},
            version_key="state_version",
            version=6,
            require_newer=True,
        )
        assert result.updated.all()
        assert not result.version_rejected.any()
        assert (rb[:]["obs"] == 42.0).all()
        assert (rb[:]["state_version"] == 6).all()
        # A [N, 1]-shaped incoming version tensor is accepted too.
        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.full((10, 3), 43.0)},
            version_key="state_version",
            version=torch.full((10, 1), 7, dtype=torch.int64),
            require_newer=True,
        )
        assert result.updated.all()
        assert (rb[:]["state_version"] == 7).all()

    def test_tuple_version_key_matches_string_form(self):
        # ("state_version",) and "state_version" name the same field, so the
        # tuple form must hit the version_key-in-patch guard as well.
        rb, _, index, generation = self._make_rb()
        with pytest.raises(ValueError, match="may not appear in patch"):
            rb.update_if_present(
                index=index,
                generation=generation,
                patch={"state_version": torch.zeros(10, dtype=torch.int64)},
                version_key=("state_version",),
                version=6,
            )
        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.full((10, 3), 42.0)},
            version_key=("state_version",),
            version=6,
            require_newer=True,
        )
        assert result.updated.all()
        assert (rb[:]["state_version"] == 6).all()

    def test_dotted_version_key_rejected(self):
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(10),
            writer=TensorDictRoundRobinWriter(track_generations=True),
            batch_size=4,
        )
        data = TensorDict(
            {
                "obs": torch.zeros(10, 3),
                "nested": {"version": torch.full((10,), 5, dtype=torch.int64)},
            },
            batch_size=[10],
        )
        index = rb.extend(data)
        generation = rb._writer.generations_of(index)
        with pytest.raises(ValueError, match="Dotted-string"):
            rb.update_if_present(
                index=index,
                generation=generation,
                patch={"obs": torch.ones(10, 3)},
                version_key="nested.version",
                version=6,
            )
        # The tuple form of the same nested key works.
        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.ones(10, 3)},
            version_key=("nested", "version"),
            version=6,
            require_newer=True,
        )
        assert result.updated.all()
        assert (rb[:]["nested", "version"] == 6).all()

    def test_multidim_storage_versioned_update(self):
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(6, ndim=2),
            writer=TensorDictRoundRobinWriter(track_generations=True),
            batch_size=4,
        )
        data = TensorDict(
            {
                "obs": torch.arange(6, dtype=torch.float32).reshape(2, 3),
                "state_version": torch.full((2, 3), 5, dtype=torch.int64),
            },
            batch_size=[2, 3],
        )
        index = rb.extend(data)
        generation = rb._writer.generations_of(index)
        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.full_like(data["obs"], 42.0)},
            version_key="state_version",
            version=6,
            require_newer=True,
        )
        assert result.updated.all()
        assert not result.version_rejected.any()
        assert (rb[:]["obs"] == 42.0).all()
        assert (rb[:]["state_version"] == 6).all()
        # Stored versions are now 6 everywhere: an equal incoming version is
        # rejected under require_newer, proving the stored read resolves
        # coordinates rather than fancy-indexing dim 0.
        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.zeros_like(data["obs"])},
            version_key="state_version",
            version=6,
            require_newer=True,
        )
        assert not result.updated.any()
        assert result.version_rejected.all()
        assert (rb[:]["obs"] == 42.0).all()

    def test_all_stale_still_reports_version_rejected(self):
        # version_rejected must be allocated whenever versioning is active,
        # even if every handle is generation-stale.
        rb, _, index, generation = self._make_rb()
        rb.empty()
        rb.extend(
            TensorDict(
                {
                    "obs": torch.zeros(10, 3),
                    "state_version": torch.full((10,), 5, dtype=torch.int64),
                },
                batch_size=[10],
            )
        )
        result = rb.update_if_present(
            index=index,
            generation=generation,
            patch={"obs": torch.full((10, 3), 42.0)},
            version_key="state_version",
            version=6,
            require_newer=True,
        )
        assert not result.updated.any()
        assert result.version_rejected is not None
        assert not result.version_rejected.any()
        assert result.version_rejected_count == 0
        assert result.stale_count == 10
        assert (rb[:]["obs"] == 0).all()


def _skip_fork_on_windows(context):
    if context == "fork" and sys.platform == "win32":
        pytest.skip("fork is not available on Windows")


class _BlockingReplayRowsExporter(_ReplayRowsExporter):
    def __init__(self, entered, release):
        self.entered, self.release = entered, release

    def to_external(self, dataset):
        first = dataset[0].clone()
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise RuntimeError("Timed out waiting to finish export.")
        return [first, *[dataset[index].clone() for index in range(1, len(dataset))]]


class _ExportBoundaryWriter(RoundRobinWriter):
    def __init__(self, entered):
        super().__init__()
        self.entered = entered

    def extend(self, data):
        self.entered.set()
        return super().extend(data)


class _ExportBoundarySampler(RandomSampler):
    def __init__(self, entered):
        super().__init__()
        self.entered = entered

    def sample(self, storage, batch_size):
        self.entered.set()
        return super().sample(storage, batch_size)


def _write_during_replay_export(rb, ready, start, attempting, finished):
    ready.set()
    if not start.wait(timeout=15):
        raise RuntimeError("Timed out waiting to write replay data.")
    attempting.set()
    rb.extend(TensorDict({"obs": torch.tensor([9, 9])}, [2]))
    finished.set()


class TestReplayBufferExport:
    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_cuda_streams_finish_before_export_returns(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(1, device="cuda"))
        rb.extend(TensorDict({"obs": torch.zeros(1, device="cuda")}, [1]))
        torch.cuda.synchronize()
        writer_stream, reader_stream = torch.cuda.Stream(), torch.cuda.Stream()
        completed = torch.cuda.Event()
        with torch.cuda.stream(writer_stream):
            torch.cuda._sleep(20_000_000)
            rb.extend(TensorDict({"obs": torch.full((1,), 9.0, device="cuda")}, [1]))

        class Exporter(_ReplayRowsExporter):
            def to_external(self, dataset):
                with torch.cuda.stream(reader_stream):
                    torch.cuda._sleep(20_000_000)
                    rows = super().to_external(dataset)
                    completed.record()
                return rows

        rows = rb.export(Exporter())
        assert completed.query()
        assert rows[0]["obs"].item() == 9

    @pytest.mark.parametrize("device_type, synced", [("tpu", True), ("cpu", False)])
    def test_tpu_syncs_around_export(self, monkeypatch, device_type, synced):
        """Export waits for TPU devices before and after reading."""
        events = []
        monkeypatch.setattr(torch.accelerator, "synchronize", events.append)
        monkeypatch.setattr(
            torch,
            "tpu",
            Mock(
                synchronize=Mock(
                    side_effect=AssertionError("use torch.accelerator.synchronize")
                )
            ),
            raising=False,
        )

        class Exporter(_ReplayRowsExporter):
            def to_external(self, dataset):
                events.append("export")
                return super().to_external(dataset)

        rb = ReplayBuffer(storage=LazyTensorStorage(1))
        rb.extend(TensorDict({"obs": torch.ones(1)}, [1]))
        device = None
        if device_type == "tpu":
            # torch.device("tpu") requires torch_tpu to rename PrivateUse1.
            device = Mock(type="tpu", index=0)
            monkeypatch.setattr(rb.storage, "_content_devices", lambda: {device})

        rows = rb.export(Exporter())

        assert [row["obs"].item() for row in rows] == [1]
        assert events == ([device, "export", device] if synced else ["export"])

    @pytest.mark.parametrize(
        "storage_type", [ListStorage, LazyTensorStorage, LazyMemmapStorage]
    )
    def test_physical_data_and_transform(self, storage_type):
        generator = torch.Generator().manual_seed(0)
        rb = ReplayBuffer(storage=storage_type(3), generator=generator)
        rb.extend(TensorDict({"stored": torch.arange(5)}, [5]))
        rb.append_transform(RenameTransform(in_keys=["stored"], out_keys=["sampled"]))
        rng_state = generator.get_state().clone()
        shared_before = rb.storage[0]["stored"].is_shared()

        rows = rb.export(_ReplayRowsExporter())

        assert [row["stored"].item() for row in rows] == [3, 4, 2]
        assert all("sampled" not in row for row in rows)
        assert torch.equal(generator.get_state(), rng_state)
        assert rb.write_count == 5
        assert rb.storage[0]["stored"].is_shared() == shared_before
        assert "sampled" in rb.sample(1)

    @pytest.mark.parametrize("episodic", [False, True])
    def test_multidimensional_storage(self, episodic):
        rb = ReplayBuffer(storage=LazyTensorStorage(6, ndim=2), dim_extend=0)
        data = TensorDict(
            {
                "obs": torch.tensor([[11, 1], [10, 0]]),
                "episode": torch.tensor([[1, 0], [1, 0]]),
                "step": torch.tensor([[1, 1], [0, 0]]),
            },
            [2, 2],
        )
        rb.extend(data)

        kwargs = {"trajectory_key": "episode", "step_key": "step"} if episodic else {}
        rows = rb.export(_ReplayRowsExporter(), **kwargs)

        assert [row["obs"].item() for row in rows] == (
            [0, 1, 10, 11] if episodic else [11, 1, 10, 0]
        )
        assert all(row.batch_size == torch.Size([]) for row in rows)
        assert_allclose_td(rb.storage[:], data)

    def test_ensemble_exports_members_separately(self):
        rb = ReplayBufferEnsemble(ReplayBuffer(), ReplayBuffer())
        with pytest.raises(NotImplementedError, match="member"):
            rb.export(_ReplayRowsExporter())

    def test_consumed_entries_are_exported(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(2), consume_after_n_samples=1)
        rb.extend(TensorDict({"obs": torch.arange(2)}, [2]))
        rb.sample(2)
        assert len(rb) == 0
        rows = rb.export(_ReplayRowsExporter())
        assert [row["obs"].item() for row in rows] == [0, 1]

    @pytest.mark.parametrize("ndim", [1, 2])
    def test_empty(self, ndim):
        rb = ReplayBuffer(storage=LazyTensorStorage(4, ndim=ndim))
        assert rb.export(_ReplayRowsExporter()) == []
        assert (
            rb.export(_ReplayRowsExporter(), trajectory_key="episode", step_key="step")
            == []
        )

    @pytest.mark.parametrize(
        "storage_type", [ListStorage, LazyTensorStorage, LazyMemmapStorage]
    )
    def test_interleaved_episodes(self, storage_type):
        rb = ReplayBuffer(storage=storage_type(4))
        rb.extend(
            TensorDict(
                {
                    "obs": torch.tensor([11, 1, 10, 0]),
                    ("collector", "traj_ids"): torch.tensor([1, 0, 1, 0]),
                    ("metadata", "step"): torch.tensor([[1], [1], [0], [0]]),
                },
                [4],
            )
        )
        rows = rb.export(
            _ReplayRowsExporter(),
            trajectory_key=("collector", "traj_ids"),
            step_key=("metadata", "step"),
        )
        assert [row["obs"].item() for row in rows] == [0, 1, 10, 11]
        assert [row["collector", "traj_ids"].item() for row in rows] == [0, 0, 1, 1]
        assert [row["metadata", "step"].item() for row in rows] == [0, 1, 0, 1]
        assert [row["obs"].item() for row in rb.export(_ReplayRowsExporter())] == [
            11,
            1,
            10,
            0,
        ]

    def test_overwritten_and_partial_episodes(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(5))
        rb.extend(_episode_data(range(6), [0, 1, 0, 1, 0, 1], [0, 0, 2, 1, 4, 3]))
        rows = rb.export(
            _ReplayRowsExporter(), trajectory_key="episode", step_key="step"
        )
        assert [row["obs"].item() for row in rows] == [2, 4, 1, 3, 5]
        assert [row["step"].item() for row in rows] == [2, 4, 0, 1, 3]

    @pytest.mark.parametrize(
        "kwargs", [{"trajectory_key": "episode"}, {"step_key": "step"}]
    )
    def test_requires_both_keys(self, kwargs):
        rb = ReplayBuffer()
        with pytest.raises(ValueError, match="together"):
            rb.export(_ReplayRowsExporter(), **kwargs)

    @pytest.mark.parametrize("storage_type", [ListStorage, LazyTensorStorage])
    @pytest.mark.parametrize(
        ("step", "error", "message"),
        [
            (torch.tensor([0, 0]), RuntimeError, "duplicate"),
            (torch.tensor([0, -1]), ValueError, "non-negative"),
            (torch.tensor([0.0, 1.0]), TypeError, "integer"),
            (torch.tensor([[0, 1], [2, 3]]), RuntimeError, "scalar"),
        ],
    )
    def test_invalid_episode_metadata(self, storage_type, step, error, message):
        rb = ReplayBuffer(storage=storage_type(2))
        rb.extend(
            TensorDict({"episode": torch.zeros(2, dtype=torch.long), "step": step}, [2])
        )
        with pytest.raises(error, match=message):
            rb.export(_ReplayRowsExporter(), trajectory_key="episode", step_key="step")

    @pytest.mark.parametrize("storage_type", [ListStorage, LazyTensorStorage])
    def test_missing_episode_metadata(self, storage_type):
        rb = ReplayBuffer(storage=storage_type(2))
        rb.extend(TensorDict({"episode": torch.zeros(2, dtype=torch.long)}, [2]))
        with pytest.raises(KeyError, match="step"):
            rb.export(_ReplayRowsExporter(), trajectory_key="episode", step_key="step")

    def test_episode_metadata_requires_tensordict(self):
        rb = ReplayBuffer(storage=ListStorage(2))
        rb.extend(torch.arange(2))
        with pytest.raises(TypeError, match="TensorDict"):
            rb.export(_ReplayRowsExporter(), trajectory_key="episode", step_key="step")

    @pytest.mark.parametrize("shared", [False, True])
    @pytest.mark.parametrize("operation", ["extend", "sample"])
    def test_blocks_concurrent_operations(self, shared, operation):
        entered = threading.Event()
        rb = ReplayBuffer(
            storage=LazyTensorStorage(2),
            shared=shared,
            writer=_ExportBoundaryWriter(entered),
            sampler=_ExportBoundarySampler(entered),
        )
        rb.extend(TensorDict({"obs": torch.arange(2)}, [2]))
        entered.clear()
        exporting = threading.Event()
        release = threading.Event()
        attempting = threading.Event()
        finished = threading.Event()

        def operate():
            attempting.set()
            result = (
                rb.extend(TensorDict({"obs": torch.tensor([9, 9])}, [2]))
                if operation == "extend"
                else rb.sample(1)
            )
            finished.set()
            return result

        with ThreadPoolExecutor(max_workers=2) as executor:
            export = executor.submit(
                rb.export, _BlockingReplayRowsExporter(exporting, release)
            )
            try:
                assert exporting.wait(timeout=5)
                future = executor.submit(operate)
                assert attempting.wait(timeout=5)
                assert not entered.wait(timeout=0.05)
                assert not finished.is_set()
            finally:
                release.set()
            rows = export.result(timeout=5)
            future.result(timeout=5)
            assert entered.is_set()
        assert [row["obs"].item() for row in rows] == [0, 1]
        if operation == "extend":
            assert rb.storage[0]["obs"].item() == 9

    def test_waits_for_prefetch_and_submitted_update(self):
        rb = _OrderedUpdateReplayBuffer(
            storage=LazyTensorStorage(2),
            writer=TensorDictRoundRobinWriter(track_generations=True),
            batch_size=2,
            prefetch=2,
        )
        index = rb.extend(TensorDict({"obs": torch.zeros(2, dtype=torch.long)}, [2]))
        generation = rb.writer.generations_of(index)
        rb.sample()
        assert rb.prefetch_started.wait(timeout=5)
        rb.submit_update_if_present(
            index=index, generation=generation, patch={"obs": torch.full((2,), 9)}
        )
        entered = threading.Event()

        class Exporter(_ReplayRowsExporter):
            def to_external(self, dataset):
                entered.set()
                return super().to_external(dataset)

        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                export = executor.submit(rb.export, Exporter())
                try:
                    assert not entered.wait(timeout=0.05)
                    rb.release_prefetch.set()
                    assert rb.update_started.wait(timeout=5)
                    assert not entered.wait(timeout=0.05)
                finally:
                    rb.release_prefetch.set()
                    rb.release_update.set()
                rows = export.result(timeout=5)
            assert [row["obs"].item() for row in rows] == [9, 9]
            assert rb.sample()["obs"].tolist() == [0, 0]
        finally:
            rb.release_prefetch.set()
            rb.release_update.set()
            rb.shutdown()

    def test_shared_buffer_blocks_producer_process(self):
        boundary = mp.Event()
        rb = ReplayBuffer(
            storage=LazyTensorStorage(2),
            shared=True,
            writer=_ExportBoundaryWriter(boundary),
        )
        rb.extend(TensorDict({"obs": torch.arange(2)}, [2]))
        boundary.clear()
        rb.storage.as_dataset()
        ready, start, attempting, finished = (mp.Event() for _ in range(4))
        producer = mp.Process(
            target=_write_during_replay_export,
            args=(rb, ready, start, attempting, finished),
        )
        exporting, release = threading.Event(), threading.Event()

        producer.start()
        try:
            assert ready.wait(timeout=15)
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    rb.export, _BlockingReplayRowsExporter(exporting, release)
                )
                try:
                    assert exporting.wait(timeout=5)
                    start.set()
                    assert attempting.wait(timeout=5)
                    assert not boundary.wait(timeout=0.05)
                    assert not finished.is_set()
                finally:
                    release.set()
                rows = future.result(timeout=5)
            producer.join(timeout=10)
            assert producer.exitcode == 0
            assert boundary.is_set()
            assert finished.is_set()
            assert [row["obs"].item() for row in rows] == [0, 1]
            assert rb.storage[0]["obs"].item() == 9
        finally:
            start.set()
            release.set()
            producer.join(timeout=5)
            if producer.is_alive():
                producer.terminate()
                producer.join(timeout=5)

    @pytest.mark.parametrize("failure", ["exporter", "pending_update"])
    def test_error_releases_buffer(self, failure):
        class FailingExporter:
            def to_external(self, dataset):
                raise RuntimeError("conversion failed")

        rb = ReplayBuffer(
            storage=LazyTensorStorage(2),
            writer=RoundRobinWriter(track_generations=True),
            shared=True,
        )
        index = rb.extend(TensorDict({"obs": torch.arange(2)}, [2]))
        error, message = RuntimeError, "conversion failed"
        if failure == "pending_update":
            rb.submit_update_if_present(
                index=index,
                generation=rb.writer.generations_of(index),
                patch={"missing": torch.ones(2)},
            )
            error, message = KeyError, "missing"
        with pytest.raises(error, match=message):
            rb.export(FailingExporter())
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(
                rb.extend, TensorDict({"obs": torch.tensor([9])}, [1])
            ).result(timeout=5)
        assert rb.storage[0]["obs"].item() == 9
        rb.shutdown()

    def test_docstring_examples(self):
        runner = doctest.DocTestRunner()
        test = doctest.DocTestParser().get_doctest(
            ReplayBuffer.export.__doc__, {}, "ReplayBuffer.export", None, 0
        )
        assert runner.run(test).failed == 0


class TestTorchDataInterop:
    def test_storage_dataset_sharing_option(self):
        storage = LazyTensorStorage(2)
        storage.set(range(2), TensorDict({"obs": torch.arange(2)}, [2]))
        dataset = StorageDataset(storage, share_memory=False)
        assert not dataset[0]["obs"].is_shared()
        assert [dataset[i]["obs"].item() for i in range(len(dataset))] == [0, 1]
        assert storage.as_dataset()[0]["obs"].is_shared()
        assert dataset[0]["obs"].is_shared()

    def test_storage_dataloader(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(20))
        rb.extend(TensorDict({"obs": torch.arange(20)}, [20]))
        loader = DataLoader(
            rb.storage.as_dataset(), batch_size=8, collate_fn=tensordict_collate
        )
        batches = list(loader)
        assert [batch.shape for batch in batches] == [(8,), (8,), (4,)]
        assert (
            torch.cat([batch["obs"] for batch in batches]) == torch.arange(20)
        ).all()

    def test_storage_dataloader_without_adapter_reads_items(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(20))
        rb.extend(TensorDict({"obs": torch.arange(20)}, [20]))
        lengths = []

        def collate(items):
            lengths.append(len(items))
            return torch.stack([item["obs"] for item in items])

        loader = DataLoader(rb.storage, batch_size=8, collate_fn=collate)
        assert (torch.cat(list(loader)) == torch.arange(20)).all()
        assert lengths == [8, 8, 4]

    @pytest.mark.parametrize("context", ["fork", "spawn"])
    def test_storage_dataloader_workers(self, context):
        _skip_fork_on_windows(context)
        rb = ReplayBuffer(storage=LazyTensorStorage(100))
        rb.extend(
            TensorDict(
                {"obs": torch.arange(100), ("nested", "obs"): torch.arange(100)},
                [100],
            )
        )
        rb.append_transform(lambda data: data)
        loader = DataLoader(
            rb.storage.as_dataset(),
            batch_size=7,
            shuffle=True,
            num_workers=2,
            collate_fn=tensordict_collate,
            multiprocessing_context=context,
            timeout=120,
        )
        batches = list(loader)
        obs = torch.cat([batch["obs"] for batch in batches])
        nested = torch.cat([batch["nested", "obs"] for batch in batches])
        assert (obs.sort().values == torch.arange(100)).all()
        assert (nested == obs).all()

    def test_storage_dataloader_ragged_list_storage(self):
        rb = ReplayBuffer(storage=ListStorage(10))
        rb.extend(
            [
                TensorDict({"x": torch.zeros(2)}, [2]),
                TensorDict({"x": torch.ones(3)}, [3]),
            ]
        )
        loader = DataLoader(
            rb.storage.as_dataset(), batch_size=2, collate_fn=tensordict_collate
        )
        batch = next(iter(loader))
        assert batch.shape[0] == 2
        assert batch[0]["x"].shape == (2,)
        assert batch[1]["x"].shape == (3,)

    def test_storage_dataloader_tuple_batches(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(10))
        rb.extend((torch.arange(10), torch.arange(10, 20)))
        loader = DataLoader(
            rb.storage.as_dataset(), batch_size=3, collate_fn=tensordict_collate
        )
        first, second = next(iter(loader))
        assert (first == torch.arange(3)).all()
        assert (second == torch.arange(10, 13)).all()

    def test_storage_dataloader_rejects_ensemble(self):
        buffers = [ReplayBuffer(storage=LazyTensorStorage(10)) for _ in range(2)]
        for rb in buffers:
            rb.extend(TensorDict({"obs": torch.arange(10)}, [10]))
        storage = ReplayBufferEnsemble(*buffers).storage
        with pytest.raises(NotImplementedError, match="flat"):
            storage.as_dataset()

    def test_storage_dataloader_flattens_ndim(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(20, ndim=2))
        rb.extend(TensorDict({"obs": torch.arange(20).view(4, 5)}, [4, 5]))
        with pytest.raises(RuntimeError, match="flatten"):
            rb.storage.as_dataset()
        loader = DataLoader(
            rb.storage.flatten().as_dataset(),
            batch_size=8,
            collate_fn=tensordict_collate,
        )
        batches = list(loader)
        assert [batch.shape for batch in batches] == [(8,), (8,), (4,)]
        values = torch.cat([batch["obs"] for batch in batches])
        assert (values.sort().values == torch.arange(20)).all()

    def test_storage_dataloader_concat(self):
        buffers = [ReplayBuffer(storage=LazyTensorStorage(10)) for _ in range(2)]
        for offset, rb in enumerate(buffers):
            rb.extend(TensorDict({"obs": torch.arange(10) + 10 * offset}, [10]))
        dataset = ConcatDataset([rb.storage.as_dataset() for rb in buffers])
        loader = DataLoader(dataset, batch_size=8, collate_fn=tensordict_collate)
        batches = list(loader)
        assert [batch.shape for batch in batches] == [(8,), (8,), (4,)]
        assert (
            torch.cat([batch["obs"] for batch in batches]) == torch.arange(20)
        ).all()

    def test_as_dataset_matches_iteration(self):
        def make_rb():
            rb = ReplayBuffer(
                storage=LazyTensorStorage(50),
                batch_size=5,
                generator=torch.Generator().manual_seed(0),
            )
            rb.extend(torch.arange(50))
            return rb

        expected = list(islice(make_rb(), 3))
        loader = DataLoader(
            make_rb().as_dataset(num_batches=3),
            batch_size=None,
            collate_fn=tensordict_collate,
        )
        batches = list(loader)
        assert len(batches) == 3
        for batch, reference in zip(batches, expected):
            assert (batch == reference).all()
        with pytest.raises(RuntimeError, match="batch_size"):
            ReplayBuffer(storage=LazyTensorStorage(20)).as_dataset()

    @pytest.mark.parametrize("context", ["fork", "spawn"])
    @pytest.mark.parametrize("num_batches", [1, 5])
    def test_as_dataset_workers(self, context, num_batches):
        _skip_fork_on_windows(context)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(100),
            sampler=SliceSampler(num_slices=2, traj_key="episode"),
            batch_size=8,
        )
        rb.extend(
            TensorDict(
                {"obs": torch.arange(100), "episode": torch.arange(100) // 10}, [100]
            )
        )
        rb.append_transform(RenameTransform(["obs"], ["renamed"], create_copy=True))
        loader = DataLoader(
            rb.as_dataset(num_batches=num_batches),
            batch_size=None,
            num_workers=2,
            collate_fn=tensordict_collate,
            multiprocessing_context=context,
            timeout=120,
        )
        batches = list(loader)
        assert len(batches) == num_batches
        for batch in batches:
            assert batch.shape == (8,)
            assert (batch["renamed"] == batch["obs"]).all()
            episodes = batch["episode"].view(2, 4)
            assert (episodes == episodes[:, :1]).all()

    def test_as_dataset_reseeds_workers(self):
        def sample_epochs(num_workers, num_epochs):
            torch.manual_seed(0)
            rb = ReplayBuffer(
                storage=LazyTensorStorage(1000),
                batch_size=8,
                generator=torch.Generator().manual_seed(0),
            )
            rb.extend(torch.arange(1000))
            loader = DataLoader(
                rb.as_dataset(num_batches=4),
                batch_size=None,
                num_workers=num_workers,
                persistent_workers=True,
                collate_fn=tensordict_collate,
                timeout=120,
            )
            return [
                [tuple(batch.tolist()) for batch in loader] for _ in range(num_epochs)
            ]

        (batches,) = sample_epochs(num_workers=2, num_epochs=1)
        assert len(set(batches)) == 4
        assert sample_epochs(num_workers=2, num_epochs=1) == [batches]
        first, second = sample_epochs(num_workers=1, num_epochs=2)
        assert first != second

    @pytest.mark.parametrize("context", ["fork", "spawn"])
    def test_as_dataset_workers_read_parent_writes(self, context):
        _skip_fork_on_windows(context)
        rb = TensorDictReplayBuffer(storage=LazyTensorStorage(1000), batch_size=64)
        rb.extend(TensorDict({"obs": torch.full((10,), -1)}, [10]))
        loader = DataLoader(
            rb.as_dataset(num_batches=20),
            batch_size=None,
            num_workers=1,
            persistent_workers=True,
            collate_fn=tensordict_collate,
            multiprocessing_context=context,
            timeout=120,
        )
        list(loader)
        rb.extend(TensorDict({"obs": torch.arange(500)}, [500]))
        batches = list(loader)
        index = torch.cat([batch["index"] for batch in batches])
        obs = torch.cat([batch["obs"] for batch in batches])
        assert (index >= 10).any()
        assert (obs == rb.storage[index]["obs"]).all()

    def test_as_dataset_rejects_stale_fork_copy(self):
        _skip_fork_on_windows("fork")
        rb = ReplayBuffer(storage=LazyTensorStorage(100), batch_size=8)
        dataset = rb.as_dataset(num_batches=2)
        rb.extend(torch.arange(100))
        loader = DataLoader(
            dataset,
            batch_size=None,
            num_workers=1,
            collate_fn=tensordict_collate,
            multiprocessing_context="fork",
            timeout=120,
        )
        with pytest.raises(RuntimeError, match="stale rows"):
            list(loader)

    @pytest.mark.parametrize("context", ["fork", "spawn"])
    def test_as_dataset_workers_drop_prefetched_batches(self, context):
        _skip_fork_on_windows(context)
        rb = ReplayBuffer(
            storage=LazyTensorStorage(1000),
            batch_size=8,
            prefetch=3,
            generator=torch.Generator().manual_seed(0),
        )
        rb.extend(torch.arange(1000))
        rb.sample()
        loader = DataLoader(
            rb.as_dataset(num_batches=6),
            batch_size=None,
            num_workers=2,
            collate_fn=tensordict_collate,
            multiprocessing_context=context,
            timeout=120,
        )
        batches = [tuple(batch.tolist()) for batch in loader]
        queued = {tuple(rb.sample().tolist()) for _ in range(3)}
        assert len(set(batches)) == 6
        assert not queued & set(batches)

    def test_as_dataset_forks_during_prefetch(self):
        _skip_fork_on_windows("fork")
        rb = ReplayBuffer(storage=_SlowGetStorage(100), batch_size=8, prefetch=2)
        rb.extend(torch.arange(100))
        rb.sample()
        loader = DataLoader(
            rb.as_dataset(num_batches=2),
            batch_size=None,
            num_workers=1,
            collate_fn=tensordict_collate,
            multiprocessing_context="fork",
            timeout=60,
        )
        assert len(list(loader)) == 2

    def test_as_dataset_forks_during_async_update(self):
        _skip_fork_on_windows("fork")
        rb = TensorDictReplayBuffer(
            storage=_SlowGetStorage(100),
            writer=TensorDictRoundRobinWriter(track_generations=True),
            batch_size=8,
            prefetch=2,
        )
        rb.extend(TensorDict({"obs": torch.zeros(100, 3)}, [100]))
        sample = rb.sample()
        rb.submit_update_if_present(
            index=sample["index"],
            generation=sample["index_generation"],
            patch={"obs": torch.ones(8, 3)},
        )
        loader = DataLoader(
            rb.as_dataset(num_batches=2),
            batch_size=None,
            num_workers=1,
            collate_fn=tensordict_collate,
            multiprocessing_context="fork",
            timeout=60,
        )
        assert len(list(loader)) == 2

    def test_as_dataset_shared_state_sampler_without_workers(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(20),
            sampler=SamplerWithoutReplacement(),
            batch_size=5,
        )
        rb.extend(torch.arange(20))
        loader = DataLoader(
            rb.as_dataset(), batch_size=None, collate_fn=tensordict_collate
        )
        values = torch.cat(list(loader))
        assert (values.sort().values == torch.arange(20)).all()

    def test_as_dataset_rate_limited_buffer_requires_share(self):
        rb = RateLimitedReplayBuffer(
            storage=LazyTensorStorage(1000), batch_size=10, samples_per_insert=1.0
        )
        rb.extend(torch.arange(100))
        with pytest.raises(RuntimeError, match="cannot share"):
            pickle.dumps(rb.as_dataset())
        rb.share(True)
        loader = DataLoader(
            rb.as_dataset(num_batches=5),
            batch_size=None,
            num_workers=2,
            collate_fn=tensordict_collate,
            timeout=120,
        )
        assert sum(batch.numel() for batch in loader) == 50
        assert rb.stats()["samples_returned"] == 50

    @pytest.mark.parametrize(
        "sampler",
        [
            SamplerWithoutReplacement,
            functools.partial(
                SamplerEnsemble,
                RandomSampler(),
                SamplerWithoutReplacement(),
                p=[0.5, 0.5],
            ),
        ],
        ids=["inherited_default", "ensemble"],
    )
    def test_as_dataset_rejects_shared_state_samplers(self, sampler):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(20), sampler=sampler(), batch_size=5
        )
        rb.extend(torch.arange(20))
        loader = DataLoader(
            rb.as_dataset(),
            batch_size=None,
            num_workers=1,
            collate_fn=tensordict_collate,
            timeout=120,
        )
        with pytest.raises(RuntimeError, match="cannot share"):
            list(loader)
        with pytest.raises(RuntimeError, match="cannot share"):
            pickle.dumps(rb.as_dataset())


class TestSubgoalTriplet:
    @staticmethod
    def _buffer(lengths, unit, capacity=None, batch_size=4096, open_last=False):
        """Episodes of the given lengths; each record stores its episode and in-episode step.

        With ``open_last``, the last episode is still being written (no done flag).
        """
        episode = torch.cat(
            [torch.full((n,), e, dtype=torch.long) for e, n in enumerate(lengths)]
        )
        step = torch.cat([torch.arange(n) for n in lengths])
        done = torch.cat([torch.arange(n) == n - 1 for n in lengths]).unsqueeze(-1)
        done[-1] = not open_last
        data = TensorDict(
            {"episode": episode, "step": step, ("next", "done"): done},
            batch_size=[len(step)],
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(capacity or len(step)),
            batch_size=batch_size,
            sample_unit=unit,
        )
        rb.extend(data)
        return rb

    @pytest.mark.parametrize("goal_discount", [0.9, None])
    def test_records_ordered_within_episode(self, goal_discount):
        """Holds across the write seam of a wrapped buffer whose newest episode is open."""
        torch.manual_seed(0)
        rb = self._buffer(
            [7, 20, 3, 12],
            SubgoalTriplet(goal_discount=goal_discount),
            capacity=30,
            open_last=True,
        )
        batch = rb.sample().unflatten(0, (-1, 4))
        assert (batch["episode"] == batch["episode"][:, :1]).all()
        state, subgoal, goal, policy_goal = batch["step"].unbind(-1)
        assert (state <= subgoal).all() and (subgoal < goal).all()
        assert (state < policy_goal).all()
        assert (batch["step_offset"] == batch["step"] - state.unsqueeze(-1)).all()
        assert batch["validity_mask"].all()

    def test_final_anchor_moves_back(self):
        unit = SubgoalTriplet()
        rb = self._buffer([5, 4], unit)
        index, info = unit.expand(torch.tensor([4, 8]), {}, rb.storage)
        records = rb.storage[index].unflatten(0, (-1, 4))
        assert records["step"][:, 0].tolist() == [3, 2]
        assert records["step"][:, 2].tolist() == [4, 3]
        assert info["anchor_index"][::4].tolist() == [4, 8]

    def test_goal_offset_distribution(self):
        torch.manual_seed(0)
        unit = SubgoalTriplet(goal_discount=0.9)
        rb = self._buffer([2000], unit)
        _, info = unit.expand(torch.zeros(20000, dtype=torch.long), {}, rb.storage)
        offsets = info["step_offset"].view(-1, 4).float()
        assert offsets[:, 2].mean() == pytest.approx(10.0, rel=0.05)
        assert offsets[:, 3].mean() == pytest.approx(1000.0, rel=0.05)
        p = 0.1
        mean_inverse_goal = -p * math.log(p) / (1 - p)
        assert (offsets[:, 1] / offsets[:, 2]).mean() == pytest.approx(
            0.5 - 0.5 * mean_inverse_goal, abs=0.01
        )

    @pytest.mark.parametrize("anchor", [2, 9], ids=["interior", "episode_end"])
    def test_priority_update_targets_anchors(self, anchor):
        """Prioritized replay writes the sampled anchor's priority, not its goal records'.

        An anchor drawn on the last record of its episode reads its records from
        the previous step, but its priority stays on the drawn index.
        """
        torch.manual_seed(0)
        unit = SubgoalTriplet(goal_discount=0.5)
        rb = TensorDictPrioritizedReplayBuffer(
            alpha=1.0,
            beta=1.0,
            storage=LazyTensorStorage(20),
            batch_size=1000,
            sample_unit=unit,
        )
        done = torch.zeros(20, 1, dtype=torch.bool)
        done[[9, 19]] = True
        rb.extend(TensorDict({("next", "done"): done}, batch_size=[20]))
        index, info = unit.expand(torch.tensor([anchor]), {}, rb.storage)
        batch = rb.storage[index]
        batch.update(info)
        batch["index"] = index
        batch["td_error"] = torch.tensor([1e-3, 1e-3, 1e3, 1e3])
        rb.update_tensordict_priority(batch)
        _, info = rb.sample(return_info=True)
        assert (info["anchor_index"][::4] == anchor).float().mean() > 0.9

    def test_buffer_generator_controls_sampling(self):
        """Seeding the buffer reproduces its batches whatever the global seed."""
        batches = []
        for global_seed in (1, 2):
            rb = self._buffer(
                [12, 18], SubgoalTriplet(goal_discount=0.9), batch_size=16
            )
            rb.set_rng(torch.Generator().manual_seed(0))
            torch.manual_seed(global_seed)
            batches.append(rb.sample()["step"])
        assert torch.equal(*batches)

    def test_single_record_episode_is_invalid(self):
        unit = SubgoalTriplet()
        rb = self._buffer([1, 6], unit)
        _, info = unit.expand(torch.tensor([0, 1]), {}, rb.storage)
        assert info["validity_mask"].view(-1, 4).all(-1).tolist() == [False, True]


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
