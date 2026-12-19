# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse

import pytest
import torch
from tensordict import TensorDict
from torch import multiprocessing as mp

from torchrl.data import (
    PrioritizedReplayBuffer,
    ReplayBuffer,
    TensorDictPrioritizedReplayBuffer,
    TensorDictReplayBuffer,
)
from torchrl.data.replay_buffers.samplers import (
    prioritized as samplers,
    PrioritizedSampler,
    RandomSampler,
    SamplerWithoutReplacement,
)
from torchrl.data.replay_buffers.storages import (
    LazyMemmapStorage,
    LazyTensorStorage,
    ListStorage,
)
from torchrl.data.replay_buffers.writers import (
    RoundRobinWriter,
    TensorDictMaxValueWriter,
    TensorDictRoundRobinWriter,
)
from torchrl.testing import get_default_devices


class TestMaxValueWriter:
    @pytest.mark.parametrize("size", [20, 25, 30])
    @pytest.mark.parametrize("batch_size", [1, 10, 15])
    @pytest.mark.parametrize("reward_ranges", [(0.25, 0.5, 1.0)])
    @pytest.mark.parametrize("device", get_default_devices())
    def test_max_value_writer(self, size, batch_size, reward_ranges, device):
        torch.manual_seed(0)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(size, device=device),
            sampler=SamplerWithoutReplacement(),
            batch_size=batch_size,
            writer=TensorDictMaxValueWriter(rank_key="key"),
        )

        max_reward1, max_reward2, max_reward3 = reward_ranges

        td = TensorDict(
            {
                "key": torch.clamp_max(torch.rand(size), max=max_reward1),
                "obs": torch.rand(size),
            },
            batch_size=size,
            device=device,
        )
        rb.extend(td)
        sample = rb.sample()
        assert (sample.get("key") <= max_reward1).all()
        assert (0 <= sample.get("key")).all()
        assert len(sample.get("index").unique()) == len(sample.get("index"))

        td = TensorDict(
            {
                "key": torch.clamp(torch.rand(size), min=max_reward1, max=max_reward2),
                "obs": torch.rand(size),
            },
            batch_size=size,
            device=device,
        )
        rb.extend(td)
        sample = rb.sample()
        assert (sample.get("key") <= max_reward2).all()
        assert (max_reward1 <= sample.get("key")).all()
        assert len(sample.get("index").unique()) == len(sample.get("index"))

        td = TensorDict(
            {
                "key": torch.clamp(torch.rand(size), min=max_reward2, max=max_reward3),
                "obs": torch.rand(size),
            },
            batch_size=size,
            device=device,
        )

        for sample in td:
            rb.add(sample)

        sample = rb.sample()
        assert (sample.get("key") <= max_reward3).all()
        assert (max_reward2 <= sample.get("key")).all()
        assert len(sample.get("index").unique()) == len(sample.get("index"))

        # Finally, test the case when no obs should be added
        td = TensorDict(
            {
                "key": torch.zeros(size),
                "obs": torch.rand(size),
            },
            batch_size=size,
            device=device,
        )
        rb.extend(td)
        sample = rb.sample()
        assert (sample.get("key") != 0).all()

    @pytest.mark.parametrize("size", [20, 25, 30])
    @pytest.mark.parametrize("batch_size", [1, 10, 15])
    @pytest.mark.parametrize("reward_ranges", [(0.25, 0.5, 1.0)])
    @pytest.mark.parametrize("device", get_default_devices())
    def test_max_value_writer_serialize(
        self, size, batch_size, reward_ranges, device, tmpdir
    ):
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(size, device=device),
            sampler=SamplerWithoutReplacement(),
            batch_size=batch_size,
            writer=TensorDictMaxValueWriter(rank_key="key"),
        )

        max_reward1, max_reward2, max_reward3 = reward_ranges

        td = TensorDict(
            {
                "key": torch.clamp_max(torch.rand(size), max=max_reward1),
                "obs": torch.rand(size),
            },
            batch_size=size,
            device=device,
        )
        rb.extend(td)
        rb.writer.dumps(tmpdir)
        # check we can dump twice
        rb.writer.dumps(tmpdir)
        other = TensorDictMaxValueWriter(rank_key="key")
        other.loads(tmpdir)
        assert len(rb.writer._current_top_values) == len(other._current_top_values)
        torch.testing.assert_close(
            torch.tensor(rb.writer._current_top_values),
            torch.tensor(other._current_top_values),
        )

    def test_max_value_writer_loads_then_writes(self, tmpdir):
        def make_rb():
            return TensorDictReplayBuffer(
                storage=LazyTensorStorage(4),
                writer=TensorDictMaxValueWriter(rank_key="key"),
            )

        def data(keys, obs):
            return TensorDict(
                {"key": torch.tensor(keys), "obs": torch.tensor(obs)},
                batch_size=[len(keys)],
            )

        rb = make_rb()
        rb.extend(data([1.0, 5.0, 3.0], [0, 1, 2]))
        rb.dumps(tmpdir)
        restored = make_rb()
        restored.loads(tmpdir)
        # the restored buffer keeps ranking new data against the loaded entries,
        # first into its free slot, then by replacing the lowest ranked entry
        for buffer in (rb, restored):
            buffer.extend(data([2.0], [3]))
            buffer.add(TensorDict({"key": torch.tensor(4.0), "obs": torch.tensor(10)}))
            buffer.extend(data([0.5, 6.0], [11, 12]))
            assert sorted(buffer[:]["obs"].tolist()) == [1, 2, 10, 12]

    @pytest.mark.parametrize("size", [[], [1], [2, 3]])
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("reduction", ["max", "min", "mean", "median", "sum"])
    def test_max_value_writer_reduce(self, size, device, reduction):
        torch.manual_seed(0)
        batch_size = 4
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(1, device=device),
            sampler=SamplerWithoutReplacement(),
            batch_size=batch_size,
            writer=TensorDictMaxValueWriter(rank_key="key", reduction=reduction),
        )

        key = torch.rand(batch_size, *size, device=device)
        obs = torch.rand(batch_size, *size, device=device)
        td = TensorDict(
            {"key": key, "obs": obs},
            batch_size=batch_size,
            device=device,
        )
        rb.extend(td)
        sample = rb.sample()
        if reduction == "max":
            rank_key = torch.stack([k.max() for k in key.unbind(0)])
        elif reduction == "min":
            rank_key = torch.stack([k.min() for k in key.unbind(0)])
        elif reduction == "mean":
            rank_key = torch.stack([k.mean() for k in key.unbind(0)])
        elif reduction == "median":
            rank_key = torch.stack([k.median() for k in key.unbind(0)])
        elif reduction == "sum":
            rank_key = torch.stack([k.sum() for k in key.unbind(0)])

        top_rank = torch.argmax(rank_key)
        assert (sample.get("obs") == obs[top_rank]).all()

    def test_max_value_writer_extend_trajectories(self):
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(2),
            writer=TensorDictMaxValueWriter(rank_key="key"),
            batch_size=3,
        )
        key = torch.tensor([1.0, 4.0, 2.0, 3.0]).unsqueeze(-1).expand(4, 5)
        obs = torch.arange(20).view(4, 5)
        td = TensorDict({"key": key, "obs": obs}, batch_size=[4, 5])
        index = rb.extend(td)
        assert index.tolist() == [-1, 1, -1, 0]
        assert (rb[:]["obs"] == obs[[3, 1]]).all()
        assert rb.sample().shape == (3, 5)


class TestMultiProc:
    @staticmethod
    def worker(rb, q0, q1):
        td = TensorDict({"a": torch.ones(10), "next": {"reward": torch.ones(10)}}, [10])
        rb.extend(td)
        q0.put("extended")
        extended = q1.get(timeout=5)
        assert extended == "extended"
        assert len(rb) == 21, len(rb)
        assert (rb["a"][:9] == 2).all()
        q0.put("finish")

    @staticmethod
    def async_prb_worker(rb, worker_id, q):
        td = TensorDict(
            {
                "obs": torch.full((4, 1), worker_id, dtype=torch.float32),
                "prio": {"td_error": torch.linspace(0.1, 1.0, 4) + worker_id},
            },
            [4],
        )
        rb.extend(td)
        q.put("finish")

    @staticmethod
    def async_generic_prb_worker(rb, worker_id, q):
        data = TensorDict(
            {"obs": torch.full((4, 1), worker_id, dtype=torch.float32)},
            [4],
        )
        rb.extend(data)
        q.put("finish")

    def exec_multiproc_rb(
        self,
        storage_type=LazyMemmapStorage,
        init=True,
        writer_type=TensorDictRoundRobinWriter,
        sampler_type=RandomSampler,
        device=None,
    ):
        rb = TensorDictReplayBuffer(
            storage=storage_type(21), writer=writer_type(), sampler=sampler_type()
        )
        if init:
            td = TensorDict(
                {"a": torch.zeros(10), "next": {"reward": torch.ones(10)}},
                [10],
                device=device,
            )
            rb.extend(td)
        q0 = mp.Queue(1)
        q1 = mp.Queue(1)
        proc = mp.Process(target=self.worker, args=(rb, q0, q1))
        proc.start()
        try:
            extended = q0.get(timeout=100)
            assert extended == "extended"
            assert len(rb) == 20
            assert (rb["a"][10:20] == 1).all()
            td = TensorDict({"a": torch.zeros(10) + 2}, [10])
            rb.extend(td)
            q1.put("extended")
            finish = q0.get(timeout=5)
            assert finish == "finish"
        finally:
            proc.join()

    def test_multiproc_rb(self):
        return self.exec_multiproc_rb()

    def test_error_list(self):
        # list storage cannot be shared
        with pytest.raises(RuntimeError, match="Cannot share a storage of type"):
            self.exec_multiproc_rb(storage_type=ListStorage)

    def test_error_maxwriter(self):
        # TensorDictMaxValueWriter cannot be shared
        with pytest.raises(RuntimeError, match="cannot be shared between processes"):
            self.exec_multiproc_rb(writer_type=TensorDictMaxValueWriter)

    def test_error_prb(self):
        # PrioritizedSampler cannot be shared
        if samplers.SumSegmentTreeFp32 is None:
            pytest.skip("PrioritizedSampler extension is unavailable.")
        with pytest.raises(
            RuntimeError,
            match="cannot be shared between processes.*sync=False",
        ):
            self.exec_multiproc_rb(
                sampler_type=lambda: PrioritizedSampler(21, alpha=1.1, beta=0.5)
            )

    def test_prioritized_sampler_shared_error_mentions_sync_false(self, monkeypatch):
        sampler = PrioritizedSampler.__new__(PrioritizedSampler)
        monkeypatch.setattr(samplers, "get_spawning_popen", lambda: object())
        with pytest.raises(RuntimeError, match="sync=False"):
            sampler.__getstate__()

    def test_shared_prefetch_error_mentions_fix(self):
        with pytest.raises(
            ValueError,
            match="Cannot share prefetched replay buffers.*prefetch=0.*shared=False",
        ):
            TensorDictReplayBuffer(
                storage=LazyTensorStorage(10),
                batch_size=2,
                prefetch=1,
                shared=True,
            )

    def test_async_prioritized_rb_multiproc_writes(self):
        rb = TensorDictPrioritizedReplayBuffer(
            alpha=0.7,
            beta=0.5,
            priority_key=("prio", "td_error"),
            storage=LazyMemmapStorage(32, shared_init=True),
            batch_size=4,
            shared=True,
            sync=False,
        )
        q = mp.Queue()
        processes = []
        for worker_id in range(2):
            proc = mp.Process(
                target=self.async_prb_worker,
                args=(rb, worker_id, q),
            )
            processes.append(proc)
            proc.start()

        for proc in processes:
            proc.join()
            assert proc.exitcode == 0
            assert q.get(timeout=5) == "finish"

        assert rb.write_count == 8
        sample = rb.sample()
        assert rb._prioritized_sampler_write_count == 8
        assert sample["obs"].shape == (4, 1)
        assert "priority_weight" in sample.keys()
        assert "index" in sample.keys()

        sample["prio", "td_error"] = torch.ones(sample.shape) * 10
        rb.update_tensordict_priority(sample)
        assert rb.prioritized_sampler._max_priority[0] is not None

    def test_async_generic_prioritized_rb_multiproc_writes(self):
        rb = PrioritizedReplayBuffer(
            alpha=0.7,
            beta=0.5,
            storage=LazyMemmapStorage(32),
            batch_size=4,
            sync=False,
        )
        rb.extend(TensorDict({"obs": torch.zeros((1, 1))}, [1]))
        rb.empty()
        rb.share(True)
        q = mp.Queue()
        processes = []
        for worker_id in range(2):
            proc = mp.Process(
                target=self.async_generic_prb_worker,
                args=(rb, worker_id, q),
            )
            processes.append(proc)
            proc.start()

        for proc in processes:
            proc.join()
            assert proc.exitcode == 0
            assert q.get(timeout=5) == "finish"

        assert rb.write_count == 8
        sample, info = rb.sample(return_info=True)
        assert rb._prioritized_sampler_write_count == 8
        assert sample["obs"].shape == (4, 1)
        assert "priority_weight" in info
        assert "index" in info

        rb.update_priority(info["index"], torch.ones(4) * 10)
        assert rb.prioritized_sampler._max_priority[0] is not None

    def test_error_noninit(self):
        # list storage cannot be shared
        with pytest.raises(RuntimeError, match="it has not been initialized yet"):
            self.exec_multiproc_rb(init=False)


class TestRoundRobinExtend:
    @pytest.mark.parametrize("tensordict", [False, True])
    def test_contiguous_and_wrapping_writes(self, tensordict):
        writer_cls = TensorDictRoundRobinWriter if tensordict else RoundRobinWriter
        writer = writer_cls(track_generations=True)
        capacity = 384
        rb = ReplayBuffer(storage=LazyTensorStorage(capacity), writer=writer)
        # Initial fill, exact end, contiguous overwrite, then a wrap.
        for start, end in [(0, 256), (256, 384), (384, 640), (640, 896)]:
            values = torch.arange(start, end)
            # Enough payload to exercise slice writes even at 128 rows.
            obs = values[:, None].expand(-1, 8)
            data = (
                TensorDict({("next", "obs"): obs}, [len(values)]) if tensordict else obs
            )
            index = rb.extend(data)
            torch.testing.assert_close(index, values % capacity)
            torch.testing.assert_close(writer.generations_of(index), values // capacity)
            assert len(rb) == min(end, capacity)
            assert rb.write_count == end
            stored = rb[:]
            if tensordict:
                torch.testing.assert_close(stored["index"], torch.arange(len(rb)))
                stored = stored["next", "obs"]
            torch.testing.assert_close(stored[index], obs)
        torch.testing.assert_close(stored[:, 0], torch.arange(512, 896).roll(128))

    @pytest.mark.parametrize("restore", [False, True])
    def test_contiguous_write_after_adding_pixels(self, restore):
        rb = TensorDictReplayBuffer(storage=LazyTensorStorage(16))
        rb.extend(TensorDict({"id": torch.arange(2)}, [2]))
        pixels = torch.arange(8, dtype=torch.uint8)[:, None, None].expand(8, 64, 64)
        data = TensorDict({"id": torch.arange(2, 10), ("next", "pixels"): pixels}, [8])
        if restore:
            source = TensorDictReplayBuffer(storage=LazyTensorStorage(16))
            source.extend(data[:4])
            rb.load_state_dict(source.state_dict())
            start = 0
        else:
            rb.extend(data[:4])
            start = 2
        index = rb.extend(data[4:])
        torch.testing.assert_close(index, torch.arange(start + 4, start + 8))
        stored = rb[start:]
        torch.testing.assert_close(stored["id"], torch.arange(2, 10))
        torch.testing.assert_close(stored["next", "pixels"], pixels)

    def test_contiguous_write_respects_custom_storage(self):
        class OffsetStorage(LazyTensorStorage):
            def set(self, cursor, data, *, set_cursor=True):
                super().set(cursor, data + 1, set_cursor=set_cursor)

        rb = ReplayBuffer(storage=OffsetStorage(128))
        data = torch.arange(128 * 8).view(128, 8)
        rb.extend(data)
        torch.testing.assert_close(rb[:], data + 1)

    def test_contiguous_write_rejects_dtype_change(self):
        rb = TensorDictReplayBuffer(storage=LazyTensorStorage(512))
        obs = torch.arange(256 * 8).view(256, 8)
        rb.extend(TensorDict({("next", "obs"): obs}, [256]))
        with pytest.raises(RuntimeError, match="dtypes match"):
            rb.extend(TensorDict({("next", "obs"): obs.float()}, [256]))

    def test_contiguous_write_rejects_storage_view(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(512))
        rb.extend(torch.arange(256 * 2).view(256, 2))
        with pytest.raises(RuntimeError, match="single memory location"):
            rb.extend(rb[:])


class TestWriterStateDict:
    def test_roundrobin_state_dict_restores_write_count(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(10))
        rb.extend(torch.arange(15))
        assert rb.write_count == 15
        sd = rb.state_dict()
        rb2 = ReplayBuffer(storage=LazyTensorStorage(10))
        rb2.load_state_dict(sd)
        assert rb2.write_count == 15
        assert rb2._writer._cursor == rb._writer._cursor

    def test_roundrobin_load_legacy_state_dict_without_write_count(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(10))
        rb.extend(torch.arange(5))
        sd = rb.state_dict()
        del sd["_writer"]["_write_count"]
        rb2 = ReplayBuffer(storage=LazyTensorStorage(10))
        rb2.load_state_dict(sd)
        assert rb2._writer._cursor == 5

    def test_roundrobin_dumps_loads_write_count(self, tmp_path):
        writer = RoundRobinWriter()
        writer._cursor = 3
        writer._write_count = 23
        writer.dumps(tmp_path)
        writer2 = RoundRobinWriter()
        writer2.loads(tmp_path)
        assert writer2._cursor == 3
        assert writer2._write_count == 23


class TestWriterGeneration:
    def test_tracking_is_opt_in(self):
        # generation tracking allocates one int64 per slot and adds a key to the
        # sampler output, so an unconfigured buffer must be untouched by it
        rb = ReplayBuffer(storage=LazyTensorStorage(10))
        assert rb._writer.tracks_generations is False
        index = rb.extend(torch.arange(10))
        torch.testing.assert_close(
            rb._writer.generations_of(index),
            torch.full((10,), -1, dtype=torch.int64),
        )
        assert getattr(rb._storage, "_slot_generations", None) is None
        _, info = rb.sample(4, return_info=True)
        assert "index_generation" not in info

    def test_default_sample_is_unchanged_by_the_feature(self):
        # the regression this guards: a buffer that never asked for generations
        # must keep its exact sample() key set
        rb = TensorDictReplayBuffer(storage=LazyTensorStorage(10))
        rb.extend(TensorDict({"a": torch.arange(10)}, [10]))
        sample = rb.sample(4)
        assert "index_generation" not in sample.keys()

    def test_enabled_writer_tracks_generations(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(10),
            writer=RoundRobinWriter(track_generations=True),
        )
        assert rb._writer.tracks_generations is True
        index = rb.extend(torch.arange(10))
        gen = rb._writer.generations_of(index)
        assert gen.dtype == torch.int64
        assert gen.shape == index.shape
        assert (gen == 0).all()

    def test_generations_live_on_the_storage(self):
        # two buffers sharing a storage overwrite each other's slots, so they
        # must observe the same stamps -- a per-writer counter would let one
        # buffer's handles look live after the other overwrote the slot
        storage = LazyTensorStorage(4)
        rb_a = ReplayBuffer(
            storage=storage, writer=RoundRobinWriter(track_generations=True)
        )
        rb_b = ReplayBuffer(
            storage=storage, writer=RoundRobinWriter(track_generations=True)
        )
        index = rb_a.extend(torch.arange(4))
        gen = rb_a._writer.generations_of(index)
        # rb_b overwrites slots 0 and 1; rb_a must see them go stale
        rb_b.extend(torch.arange(10, 12))
        after = rb_a._writer.generations_of(index)
        torch.testing.assert_close(
            after != gen, torch.tensor([True, True, False, False])
        )

    def test_non_tracking_writer_updates_shared_generations(self):
        storage = LazyTensorStorage(4)
        tracking_rb = ReplayBuffer(
            storage=storage, writer=RoundRobinWriter(track_generations=True)
        )
        non_tracking_rb = ReplayBuffer(storage=storage)
        index = tracking_rb.extend(torch.arange(4))
        generation = tracking_rb.writer.generations_of(index)

        non_tracking_rb.extend(torch.arange(10, 12))

        torch.testing.assert_close(
            tracking_rb.writer.generations_of(index) != generation,
            torch.tensor([True, True, False, False]),
        )
        assert non_tracking_rb.writer.tracks_generations is False

    def test_non_tracking_writer_empty_invalidates_shared_generations(self):
        storage = LazyTensorStorage(4)
        tracking_rb = ReplayBuffer(
            storage=storage, writer=RoundRobinWriter(track_generations=True)
        )
        non_tracking_rb = ReplayBuffer(storage=storage)
        index = tracking_rb.extend(torch.arange(4))
        generation = tracking_rb.writer.generations_of(index)

        non_tracking_rb.empty()

        assert (tracking_rb.writer.generations_of(index) != generation).all()

    def test_non_tracking_writer_reports_minus_one(self):
        writer = TensorDictMaxValueWriter(rank_key="key")
        assert writer.tracks_generations is False
        gen = writer.generations_of(torch.arange(4))
        torch.testing.assert_close(gen, torch.full((4,), -1, dtype=torch.int64))

    def test_multidim_storage_1d_index_is_a_batch_of_slots(self):
        # with storage.ndim == 2, a 1-D tensor of length 2 is two slot indices,
        # not one (row, col) coordinate: guessing wrong silently returns one
        # generation where the caller asked for two
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(12, ndim=2),
            writer=TensorDictRoundRobinWriter(track_generations=True),
        )
        index = rb.extend(TensorDict({"a": torch.zeros(4, 3)}, [4, 3]))
        assert rb._storage.ndim == 2
        # extend returns a [N, ndim] coordinate batch: read as coordinates
        assert index.ndim == 2 and index.shape[-1] == 2
        torch.testing.assert_close(
            rb._writer.generations_of(index),
            torch.zeros(index.shape[0], dtype=torch.int64),
        )
        # a 1-D tensor of length ndim is two slot indices, not one coordinate:
        # the old heuristic collapsed this to a single 0-dim stamp
        gen = rb._writer.generations_of(torch.tensor([1, 2]))
        assert gen.shape == (2,)
        torch.testing.assert_close(gen, torch.zeros(2, dtype=torch.int64))
        # the tuple form still addresses a single cell by its dim-0 slot
        single = rb._writer.generations_of((torch.tensor(1), torch.tensor(2)))
        torch.testing.assert_close(single, torch.zeros((), dtype=torch.int64))

    def test_generation_increments_on_reuse(self):
        size = 4
        rb = ReplayBuffer(
            storage=LazyTensorStorage(size),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb.extend(torch.arange(size))
        torch.testing.assert_close(
            rb._writer.generations_of(torch.arange(size)),
            torch.zeros(size, dtype=torch.int64),
        )
        rb.extend(torch.arange(size, size + 3))
        torch.testing.assert_close(
            rb._writer.generations_of(torch.arange(size)), torch.tensor([1, 1, 1, 0])
        )

    def test_generation_wraparound(self):
        size = 5
        rb = ReplayBuffer(
            storage=LazyTensorStorage(size),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb.extend(torch.arange(2 * size))
        torch.testing.assert_close(
            rb._writer.generations_of(torch.arange(size)),
            torch.full((size,), 1, dtype=torch.int64),
        )

    def test_generation_extend_wrapping_twice(self):
        size = 4
        rb = ReplayBuffer(
            storage=LazyTensorStorage(size),
            writer=RoundRobinWriter(track_generations=True),
        )
        # slots 0 and 1 are written three times, slots 2 and 3 twice
        rb.extend(torch.arange(2 * size + 2))
        torch.testing.assert_close(
            rb._writer.generations_of(torch.arange(size)), torch.tensor([2, 2, 1, 1])
        )

    def test_generation_add(self):
        size = 3
        rb = ReplayBuffer(
            storage=LazyTensorStorage(size),
            writer=RoundRobinWriter(track_generations=True),
        )
        for i in range(size + 1):
            rb.add(torch.tensor(i))
        torch.testing.assert_close(
            rb._writer.generations_of(torch.arange(size)), torch.tensor([1, 0, 0])
        )

    def test_generations_of_unwritten_reports_minus_one(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(4),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb.extend(torch.arange(2))
        gen = rb._writer.generations_of(torch.arange(4))
        torch.testing.assert_close(gen, torch.tensor([0, 0, -1, -1]))

    def test_generations_of_out_of_range_reports_minus_one(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(4),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb.extend(torch.arange(4))
        gen = rb.writer.generations_of(torch.tensor([-5, -1, 4, 100]))
        torch.testing.assert_close(gen, torch.full((4,), -1, dtype=torch.int64))

    def test_generation_tensordict_writer(self):
        size = 4
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(size),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb.extend(TensorDict({"a": torch.arange(2 * size)}, [2 * size]))
        torch.testing.assert_close(
            rb._writer.generations_of(torch.arange(size)),
            torch.full((size,), 1, dtype=torch.int64),
        )

    def test_generation_write_at(self):
        storage = LazyTensorStorage(4)
        writer = RoundRobinWriter(track_generations=True)
        writer.register_storage(storage)
        writer.extend(torch.arange(4))
        writer.write_at(torch.tensor([0, 1]), torch.tensor([10, 11]))
        torch.testing.assert_close(
            writer.generations_of(torch.arange(4)), torch.tensor([1, 1, 0, 0])
        )

    def test_empty_is_monotonic(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(10),
            writer=RoundRobinWriter(track_generations=True),
        )
        index = rb.extend(torch.arange(10))
        before = rb._writer.generations_of(index)
        rb.empty()
        rb.extend(torch.arange(10))
        after = rb._writer.generations_of(index)
        assert (after > before).all()

    def test_empty_invalidates_handles_immediately(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(10),
            writer=RoundRobinWriter(track_generations=True),
        )
        index = rb.extend(torch.arange(10))
        gen = rb._writer.generations_of(index)
        rb.empty()
        assert (rb._writer.generations_of(index) != gen).all()

    def test_empty_preserves_unwritten_sentinel(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(4),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb.extend(torch.arange(2))
        rb.empty()
        torch.testing.assert_close(
            rb._writer.generations_of(torch.arange(4)), torch.tensor([1, 1, -1, -1])
        )

    def test_generation_state_dict_roundtrip(self):
        size = 4
        rb = ReplayBuffer(
            storage=LazyTensorStorage(size),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb.extend(torch.arange(size + 1))
        sd = rb.state_dict()
        rb2 = ReplayBuffer(
            storage=LazyTensorStorage(size),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb2.load_state_dict(sd)
        torch.testing.assert_close(
            rb2._writer.generations_of(torch.arange(size)),
            rb._writer.generations_of(torch.arange(size)),
        )

    def test_legacy_state_dict_without_generation_loads(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(10),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb.extend(torch.arange(5))
        sd = rb.state_dict()
        del sd["_writer"]["_generation"]
        rb2 = ReplayBuffer(
            storage=LazyTensorStorage(10),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb2.load_state_dict(sd)
        assert rb2._writer._cursor == 5

    def test_generation_dumps_loads(self, tmp_path):
        writer = RoundRobinWriter(track_generations=True)
        writer._cursor = 2
        writer._write_count = 9
        writer._generation = torch.tensor([3, 2, 2, 1])
        writer.dumps(tmp_path)
        writer2 = RoundRobinWriter(track_generations=True)
        writer2.loads(tmp_path)
        assert writer2._cursor == 2
        assert writer2._write_count == 9
        torch.testing.assert_close(
            writer2.generations_of(torch.arange(4)), torch.tensor([3, 2, 2, 1])
        )

    def test_sample_returns_generation(self):
        size = 8
        rb = ReplayBuffer(
            storage=LazyTensorStorage(size),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb.extend(torch.arange(size))
        _, info = rb.sample(4, return_info=True)
        assert "index_generation" in info
        gen = torch.as_tensor(info["index_generation"])
        idx = torch.as_tensor(info["index"])
        assert gen.shape == idx.shape
        torch.testing.assert_close(gen, rb._writer.generations_of(idx))

    def test_non_tracking_sample_has_no_generation(self):
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(10),
            writer=TensorDictMaxValueWriter(rank_key="key"),
        )
        rb.extend(TensorDict({"key": torch.arange(10), "a": torch.arange(10)}, [10]))
        _, info = rb.sample(4, return_info=True)
        assert "index_generation" not in info

    def test_tensordict_sample_has_generation_key(self):
        size = 8
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(size),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb.extend(TensorDict({"a": torch.arange(size)}, [size]))
        sample = rb.sample(4)
        assert "index_generation" in sample.keys()
        assert sample["index_generation"].shape[0] == 4

    def test_wraparound_race_detectable(self):
        size = 8
        rb = ReplayBuffer(
            storage=LazyTensorStorage(size),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb.extend(torch.arange(size))
        _, info = rb.sample(4, return_info=True)
        sampled_index = torch.as_tensor(info["index"])
        sampled_generation = torch.as_tensor(info["index_generation"])
        rb.extend(torch.arange(size, 2 * size))
        current = rb._writer.generations_of(sampled_index)
        assert (current != sampled_generation).all()

    def test_partial_reuse_detectable(self):
        size = 8
        rb = ReplayBuffer(
            storage=LazyTensorStorage(size),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb.extend(torch.arange(size))
        _, info = rb.sample(size, return_info=True)
        idx = torch.as_tensor(info["index"])
        gen = torch.as_tensor(info["index_generation"])
        rb.extend(torch.arange(size, size + 3))
        stale = rb._writer.generations_of(idx) != gen
        torch.testing.assert_close(stale, idx < 3)

    @pytest.mark.parametrize("device", get_default_devices())
    def test_generation_on_storage_device(self, device):
        size = 8
        rb = ReplayBuffer(
            storage=LazyTensorStorage(size, device=device),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb.extend(torch.arange(size, device=device))
        assert rb._writer._generation.device.type == device.type
        _, info = rb.sample(4, return_info=True)
        gen = info["index_generation"]
        idx = torch.as_tensor(info["index"])
        assert gen.device == idx.device
        torch.testing.assert_close(gen, rb._writer.generations_of(idx))
        rb.extend(torch.arange(size, 2 * size, device=device))
        torch.testing.assert_close(
            rb._writer.generations_of(torch.arange(size, device=device)),
            torch.ones(size, dtype=torch.int64, device=device),
        )

    @pytest.mark.parametrize("device", get_default_devices())
    def test_generation_add_on_storage_device(self, device):
        size = 3
        rb = ReplayBuffer(
            storage=LazyTensorStorage(size, device=device),
            writer=RoundRobinWriter(track_generations=True),
        )
        for i in range(size + 1):
            rb.add(torch.tensor(i, device=device))
        torch.testing.assert_close(
            rb._writer.generations_of(torch.arange(size, device=device)),
            torch.tensor([1, 0, 0], device=device),
        )

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_generation_cuda_data_into_cuda_storage(self):
        size = 8
        rb = ReplayBuffer(
            storage=LazyTensorStorage(size, device="cuda"),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb.extend(torch.arange(size, device="cuda"))
        assert rb._writer._generation.device.type == "cuda"
        _, info = rb.sample(4, return_info=True)
        idx = torch.as_tensor(info["index"])
        assert info["index_generation"].device == idx.device
        rb.extend(torch.arange(size, 2 * size, device="cuda"))
        torch.testing.assert_close(
            rb._writer.generations_of(torch.arange(size, device="cuda")),
            torch.ones(size, dtype=torch.int64, device="cuda"),
        )

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_generation_cpu_data_into_cuda_storage(self):
        size = 4
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(size, device="cuda"),
            writer=TensorDictRoundRobinWriter(track_generations=True),
        )
        rb.extend(TensorDict({"a": torch.arange(2 * size)}, [2 * size]))
        assert rb._writer._generation.device.type == "cuda"
        torch.testing.assert_close(
            rb._writer.generations_of(torch.arange(size)),
            torch.ones(size, dtype=torch.int64),
        )

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_generation_state_dict_roundtrip_cuda(self):
        size = 4
        rb = ReplayBuffer(
            storage=LazyTensorStorage(size, device="cuda"),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb.extend(torch.arange(size + 1, device="cuda"))
        rb2 = ReplayBuffer(
            storage=LazyTensorStorage(size, device="cuda"),
            writer=RoundRobinWriter(track_generations=True),
        )
        rb2.load_state_dict(rb.state_dict())
        index = torch.arange(size, device="cuda")
        assert rb2._writer._generation.device.type == "cuda"
        torch.testing.assert_close(
            rb2._writer.generations_of(index), rb._writer.generations_of(index)
        )

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_generation_dumps_loads_cuda(self, tmp_path):
        writer = RoundRobinWriter(track_generations=True)
        writer.register_storage(LazyTensorStorage(4, device="cuda"))
        writer._generation = torch.tensor([3, 2, 2, 1], device="cuda")
        writer.dumps(tmp_path)
        writer2 = RoundRobinWriter(track_generations=True)
        writer2.register_storage(LazyTensorStorage(4, device="cuda"))
        writer2.loads(tmp_path)
        assert writer2._generation.device.type == "cuda"
        torch.testing.assert_close(
            writer2.generations_of(torch.arange(4, device="cuda")),
            torch.tensor([3, 2, 2, 1], device="cuda"),
        )


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
