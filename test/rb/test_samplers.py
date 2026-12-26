# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import json
import os
import pickle
import warnings

import numpy as np
import pytest
import torch
from _rb_common import _has_snapshot, TORCH_VERSION
from packaging import version
from tensordict import LazyStackedTensorDict, NonTensorStack, TensorDict
from torchrl._utils import _replace_last
from torchrl.collectors.utils import split_trajectories
from torchrl.data import (
    DEFAULT_DONE_KEYS,
    find_start_stop_traj,
    TED2Flat,
    TensorDictPrioritizedReplayBuffer,
    TensorDictReplayBuffer,
)
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.samplers import (
    PrioritizedSampler,
    PrioritizedSliceSampler,
    PromptGroupSampler,
    RandomSampler,
    Sampler,
    SamplerWithoutReplacement,
    SliceSampler,
    SliceSamplerWithoutReplacement,
    StalenessAwareSampler,
    StreamingSliceSampler,
)
from torchrl.data.replay_buffers.scheduler import (
    LinearScheduler,
    SchedulerList,
    StepScheduler,
)
from torchrl.data.replay_buffers.storages import (
    LazyMemmapStorage,
    LazyStackStorage,
    LazyTensorStorage,
    ListStorage,
    TensorStorage,
)
from torchrl.data.replay_buffers.utils import (
    _boundary_distances_1d,
    _boundary_distances_nd,
    _make_boundary_search_nd,
    _ReplayBoundaryIndex,
)
from torchrl.modules import GRUModule, set_recurrent_mode
from torchrl.objectives.value import GAE
from torchrl.testing import get_default_devices


@pytest.mark.parametrize("size", [10, 15, 20])
@pytest.mark.parametrize("samples", [5, 9, 11, 14, 16])
@pytest.mark.parametrize("drop_last", [True, False])
def test_samplerwithoutrep(size, samples, drop_last):
    torch.manual_seed(0)
    storage = ListStorage(size)
    storage.set(range(size), range(size))
    assert len(storage) == size
    sampler = SamplerWithoutReplacement(drop_last=drop_last)
    visited = False
    for _ in range(10):
        _n_left = (
            sampler._sample_list.numel() if sampler._sample_list is not None else size
        )
        if samples > size and drop_last:
            with pytest.raises(
                ValueError,
                match=r"The batch size .* is greater than the storage capacity",
            ):
                idx, _ = sampler.sample(storage, samples)
            break
        idx, _ = sampler.sample(storage, samples)
        if drop_last or _n_left >= samples:
            assert idx.numel() == samples
            assert idx.unique().numel() == idx.numel()
        else:
            assert idx.numel() == _n_left
            visited = True
    if not drop_last and (size % samples > 0):
        assert visited
    else:
        assert not visited


def test_samplerwithoutrep_load_state_dict_decouples_from_source():
    # loading a state dict must clone the incoming tensors so that mutating
    # the source afterwards does not corrupt the sampler state (e.g. tensors
    # mmap-backed by a checkpoint file loaded with torch.load(mmap=True))
    torch.manual_seed(0)
    storage = ListStorage(10)
    storage.set(range(10), range(10))
    sampler = SamplerWithoutReplacement()
    sampler.sample(storage, 4)
    sd = sampler.state_dict()
    sampler2 = SamplerWithoutReplacement()
    sampler2.load_state_dict(sd)
    before = sampler2._sample_list.clone()
    sd["_sample_list"].fill_(-1)
    assert (sampler2._sample_list == before).all()


def test_prioritized_sampler_load_state_dict_decouples_from_source():
    sampler = PrioritizedSampler(max_capacity=10, alpha=0.7, beta=0.9)
    sampler.extend(torch.arange(5))
    sampler.update_priority(torch.arange(5), torch.arange(1.0, 6.0))
    sd = sampler.state_dict()
    sampler2 = PrioritizedSampler(max_capacity=10, alpha=0.7, beta=0.9)
    sampler2.load_state_dict(sd)
    # the source state dict is left intact (keys are not popped)
    assert "_sum_tree" in sd
    assert "_min_tree" in sd
    # the trees are decoupled from the source state dict
    assert sampler2._sum_tree is not sd["_sum_tree"]
    assert sampler2._min_tree is not sd["_min_tree"]
    before = sampler2._sum_tree[0]
    sd["_sum_tree"][0] = before + 1000.0
    assert sampler2._sum_tree[0] == before


def _slice_data(size=20, episode_len=5):
    return TensorDict(
        {
            "a": torch.arange(size),
            "episode": torch.arange(size) // episode_len,
            ("next", "done"): (torch.arange(size) % episode_len == episode_len - 1)
            .unsqueeze(-1)
            .bool(),
        },
        batch_size=[size],
    )


def test_prioritized_slice_sampler_load_state_dict_restores_priorities():
    # PrioritizedSliceSampler resolves load_state_dict through the MRO. Without an
    # explicit forwarder it lands on SliceSampler.load_state_dict, a no-op, and the
    # sum/min trees serialized by state_dict() are silently discarded on restore.
    def build():
        sampler = PrioritizedSliceSampler(
            max_capacity=20, num_slices=2, alpha=0.7, beta=0.9
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(20), sampler=sampler, batch_size=4
        )
        rb.extend(_slice_data())
        return sampler, rb

    sampler, rb = build()
    rb.update_priority(torch.arange(20), torch.arange(1.0, 21.0))
    sd = rb.state_dict()

    sampler2, rb2 = build()
    rb2.load_state_dict(sd)

    assert sampler2._max_priority[0] == sampler._max_priority[0]
    assert sampler2._max_priority[1] == sampler._max_priority[1]
    torch.testing.assert_close(
        torch.as_tensor(sampler2._sum_tree.query(0, 20)),
        torch.as_tensor(sampler._sum_tree.query(0, 20)),
    )


def test_prioritized_slice_sampler_load_state_dict_decouples_from_source():
    sampler = PrioritizedSliceSampler(
        max_capacity=20, num_slices=2, alpha=0.7, beta=0.9
    )
    rb = TensorDictReplayBuffer(
        storage=LazyTensorStorage(20), sampler=sampler, batch_size=4
    )
    rb.extend(_slice_data())
    rb.update_priority(torch.arange(20), torch.arange(1.0, 21.0))
    sd = sampler.state_dict()

    sampler2 = PrioritizedSliceSampler(
        max_capacity=20, num_slices=2, alpha=0.7, beta=0.9
    )
    sampler2.load_state_dict(sd)
    # guard against a vacuous pass: if load_state_dict were a no-op nothing would be
    # loaded, and the decoupling assertions below would hold trivially.
    assert sampler2._max_priority[0] == sampler._max_priority[0]
    assert sampler2._sum_tree is not sd["_sum_tree"]
    before = sampler2._sum_tree[0]
    sd["_sum_tree"][0] = before + 1000.0
    assert sampler2._sum_tree[0] == before


@pytest.mark.parametrize("checkpoint", ["disk", "state_dict", "legacy"])
def test_slice_sampler_restores_wrapped_history(tmp_path, checkpoint):
    # A full-length slice has exactly one legal start, even without episode ends.
    def make_buffer():
        return ReplayBuffer(
            storage=LazyTensorStorage(8),
            sampler=SliceSampler(slice_len=8, traj_key="episode", cache_values=True),
        )

    data = TensorDict(
        {"episode": torch.zeros(11, dtype=torch.long), "step": torch.arange(11)},
        batch_size=[11],
    )
    source = make_buffer()
    source.extend(data[:8])
    # New checkpoints must also preserve writes from another buffer.
    writer = source if checkpoint == "legacy" else ReplayBuffer(storage=source.storage)
    writer.extend(data[8:])

    restored = make_buffer()
    restored.extend(data[:8])
    restored.sample(8)  # Populate the destination's boundary cache.
    if checkpoint == "disk":
        source.dumps(tmp_path)
        restored.loads(tmp_path)
    else:
        state = source.state_dict()
        if checkpoint == "legacy":
            state.pop("last_cursor_index", None)
        restored.load_state_dict(state)

    torch.testing.assert_close(restored.sample(8)["step"], torch.arange(3, 11))


def test_slice_sampler_without_replacement_dumps_restores_cursor(tmp_path):
    # SliceSamplerWithoutReplacement overrides state_dict/load_state_dict but its
    # dumps/loads used to fall through to the SliceSampler no-ops, so the memmap
    # checkpoint path silently dropped the without-replacement cursor.
    def build():
        sampler = SliceSamplerWithoutReplacement(num_slices=2)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(20), sampler=sampler, batch_size=4
        )
        rb.extend(_slice_data())
        return sampler, rb

    sampler, rb = build()
    rb.sample()
    before = sampler._sample_list.clone()

    rb.dumps(tmp_path)
    sampler2, rb2 = build()
    rb2.loads(tmp_path)

    assert sampler2._sample_list is not None
    torch.testing.assert_close(sampler2._sample_list, before)


class TestSamplers:
    @pytest.mark.parametrize(
        "backend", ["torch"] + (["torchsnapshot"] if _has_snapshot else [])
    )
    def test_sampler_without_rep_state_dict(self, backend):
        os.environ["CKPT_BACKEND"] = backend
        torch.manual_seed(0)

        n_samples = 3
        buffer_size = 100
        storage_in = LazyTensorStorage(buffer_size, device="cpu")
        storage_out = LazyTensorStorage(buffer_size, device="cpu")

        replay_buffer = TensorDictReplayBuffer(
            storage=storage_in,
            sampler=SamplerWithoutReplacement(),
        )
        # fill replay buffer with random data
        transition = TensorDict(
            {
                "observation": torch.ones(1, 4),
                "action": torch.ones(1, 2),
                "reward": torch.ones(1, 1),
                "dones": torch.ones(1, 1),
                "next": {"observation": torch.ones(1, 4)},
            },
            batch_size=1,
        )
        for _ in range(n_samples):
            replay_buffer.extend(transition.clone())
        for _ in range(n_samples):
            s = replay_buffer.sample(batch_size=1)
            assert (s.exclude("index") == 1).all()

        replay_buffer.extend(torch.zeros_like(transition))

        state_dict = replay_buffer.state_dict()

        new_replay_buffer = TensorDictReplayBuffer(
            storage=storage_out,
            batch_size=state_dict["_batch_size"],
            sampler=SamplerWithoutReplacement(),
        )

        new_replay_buffer.load_state_dict(state_dict)
        s = new_replay_buffer.sample(batch_size=1)
        assert (s.exclude("index") == 0).all()

    @pytest.mark.parametrize("drop_last", [False, True])
    def test_sampler_without_rep_dumps_loads(self, tmpdir, drop_last):
        d0 = tmpdir + "/save0"
        d1 = tmpdir + "/save1"
        d2 = tmpdir + "/dump"
        replay_buffer = TensorDictReplayBuffer(
            storage=LazyMemmapStorage(max_size=100, scratch_dir=d0, device="cpu"),
            sampler=SamplerWithoutReplacement(drop_last=drop_last),
            batch_size=8,
        )
        replay_buffer2 = TensorDictReplayBuffer(
            storage=LazyMemmapStorage(max_size=100, scratch_dir=d1, device="cpu"),
            sampler=SamplerWithoutReplacement(drop_last=drop_last),
            batch_size=8,
        )
        td = TensorDict(
            {"a": torch.arange(0, 27), ("b", "c"): torch.arange(1, 28)}, batch_size=[27]
        )
        replay_buffer.extend(td)
        for _ in replay_buffer:
            break
        replay_buffer.dumps(d2)
        replay_buffer2.loads(d2)
        assert (
            replay_buffer.sampler._sample_list == replay_buffer2.sampler._sample_list
        ).all()
        s = replay_buffer2.sample(3)
        assert (s["a"] == s["b", "c"] - 1).all()
        # A resumed PPO run must be able to checkpoint again at a new path.
        d3 = tmpdir + "/resaved"
        replay_buffer2.dumps(d3)
        replay_buffer.loads(d3)
        torch.testing.assert_close(
            replay_buffer.sample(3)["a"], replay_buffer2.sample(3)["a"]
        )

    @pytest.mark.parametrize("drop_last", [False, True])
    def test_sampler_without_replacement_cap_prefetch(self, drop_last):
        torch.manual_seed(0)
        data = TensorDict({"a": torch.arange(11)}, batch_size=[11])
        rb = ReplayBuffer(
            storage=LazyTensorStorage(11),
            sampler=SamplerWithoutReplacement(drop_last=drop_last),
            batch_size=2,
            prefetch=3,
        )
        rb.extend(data)

        for _ in range(100):
            s = set()
            for i, d in enumerate(rb):
                assert i <= (4 + int(not drop_last)), i
                s = s.union(set(d["a"].tolist()))
            assert i == (4 + int(not drop_last)), i
            if drop_last:
                assert s != set(range(11))
            else:
                assert s == set(range(11))

    @pytest.mark.parametrize(
        "batch_size,num_slices,slice_len,prioritized",
        [
            [100, 20, None, True],
            [100, 20, None, False],
            [120, 30, None, False],
            [100, None, 5, False],
            [120, None, 4, False],
            [101, None, 101, False],
        ],
    )
    @pytest.mark.parametrize("episode_key", ["episode", ("some", "episode")])
    @pytest.mark.parametrize("done_key", ["done", ("some", "done")])
    @pytest.mark.parametrize("match_episode", [True, False])
    @pytest.mark.parametrize("device", get_default_devices())
    def test_slice_sampler(
        self,
        batch_size,
        num_slices,
        slice_len,
        prioritized,
        episode_key,
        done_key,
        match_episode,
        device,
    ):
        torch.manual_seed(0)
        storage = LazyMemmapStorage(100)
        episode = torch.zeros(100, dtype=torch.int, device=device)
        episode[:30] = 1
        episode[30:55] = 2
        episode[55:70] = 3
        episode[70:] = 4
        steps = torch.cat(
            [torch.arange(30), torch.arange(25), torch.arange(15), torch.arange(30)], 0
        )

        done = torch.zeros(100, 1, dtype=torch.bool)
        done[torch.tensor([29, 54, 69, 99])] = 1

        data = TensorDict(
            {
                # we only use episode_key if we want the sampler to access it
                episode_key if match_episode else "whatever_episode": episode,
                "another_episode": episode,
                "obs": torch.randn((3, 4, 5)).expand(100, 3, 4, 5),
                "act": torch.randn((20,)).expand(100, 20),
                "steps": steps,
                "count": torch.arange(100),
                "other": torch.randn((20, 50)).expand(100, 20, 50),
                done_key: done,
                _replace_last(done_key, "terminated"): done,
            },
            [100],
            device=device,
        )
        storage.set(range(100), data)
        if slice_len is not None and slice_len > 15:
            # we may have to sample trajs shorter than slice_len
            strict_length = False
        else:
            strict_length = True

        if prioritized:
            num_steps = data.shape[0]
            sampler = PrioritizedSliceSampler(
                max_capacity=num_steps,
                alpha=0.7,
                beta=0.9,
                num_slices=num_slices,
                traj_key=episode_key,
                end_key=done_key,
                slice_len=slice_len,
                strict_length=strict_length,
                truncated_key=_replace_last(done_key, "truncated"),
            )
            index = torch.arange(0, num_steps, 1)
            sampler.extend(index)
            sampler.update_priority(index, 1)
        else:
            sampler = SliceSampler(
                num_slices=num_slices,
                traj_key=episode_key,
                end_key=done_key,
                slice_len=slice_len,
                strict_length=strict_length,
                truncated_key=_replace_last(done_key, "truncated"),
            )
        if slice_len is not None:
            num_slices = batch_size // slice_len
        trajs_unique_id = set()
        too_short = False
        count_unique = set()
        for _ in range(50):
            index, info = sampler.sample(storage, batch_size=batch_size)
            samples = storage._storage[index]
            if strict_length:
                # check that trajs are ok
                samples = samples.view(num_slices, -1)

                unique_another_episode = (
                    samples["another_episode"].unique(dim=1).squeeze()
                )
                assert unique_another_episode.shape == torch.Size([num_slices]), (
                    num_slices,
                    samples,
                )
                assert (
                    samples["steps"][..., 1:] - 1 == samples["steps"][..., :-1]
                ).all()
            if isinstance(index, tuple):
                index_numel = index[0].numel()
            else:
                index_numel = index.numel()

            too_short = too_short or index_numel < batch_size
            trajs_unique_id = trajs_unique_id.union(
                samples["another_episode"].view(-1).tolist()
            )
            count_unique = count_unique.union(samples.get("count").view(-1).tolist())

            truncated = info[_replace_last(done_key, "truncated")]
            terminated = info[_replace_last(done_key, "terminated")]
            assert (truncated | terminated).view(num_slices, -1)[:, -1].all()
            assert (
                terminated
                == samples[_replace_last(done_key, "terminated")].view_as(terminated)
            ).all()
            done = info[done_key]
            assert done.view(num_slices, -1)[:, -1].all()

            if len(count_unique) == 100:
                # all items have been sampled
                break
        else:
            raise AssertionError(
                f"Not all items can be sampled: {set(range(100)) - count_unique} are missing"
            )

        if strict_length:
            assert not too_short
        else:
            assert too_short

        assert len(trajs_unique_id) == 4

    @pytest.mark.parametrize("device", get_default_devices())
    def test_slice_sampler_fragmented_interleaved_nested_keys(self, device):
        records = [(trajectory, step) for step in range(6) for trajectory in range(2)]
        trajectory = torch.tensor(
            [trajectory for trajectory, _ in records], device=device
        )
        step = torch.tensor([step for _, step in records], device=device)
        data = TensorDict(
            {
                "metadata": TensorDict(
                    {"trajectory": trajectory, "step": step},
                    batch_size=[len(records)],
                ),
                "observation": trajectory * 100 + step,
                ("next", "done"): (step == 5).unsqueeze(-1),
                ("next", "terminated"): ((trajectory == 0) & (step == 5)).unsqueeze(-1),
            },
            batch_size=[len(records)],
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(20, device=device),
            sampler=SliceSampler(
                slice_len=3,
                traj_key=("metadata", "trajectory"),
                step_key=("metadata", "step"),
                fragmented=True,
            ),
            batch_size=96,
            generator=torch.Generator(device=device).manual_seed(0),
        )
        rb.extend(data)

        sample = rb.sample().reshape(32, 3)
        sampled_trajectory = sample["metadata", "trajectory"]
        sampled_step = sample["metadata", "step"]
        storage_index = sample["index"].squeeze(-1)
        assert (sampled_trajectory == sampled_trajectory[:, :1]).all()
        assert (sampled_step[:, 1:] == sampled_step[:, :-1] + 1).all()
        assert (storage_index[:, 1:] != storage_index[:, :-1] + 1).all()
        # Only trajectory zero terminates. A slice can end earlier on either trajectory.
        terminated = sample["observation"] == 5
        assert terminated.any()
        torch.testing.assert_close(sample["next", "terminated"].squeeze(-1), terminated)

    def test_slice_sampler_fragmented_incremental_wraparound(self, monkeypatch):
        trajectory = torch.arange(2).repeat(3)
        step = torch.arange(3).repeat_interleave(2)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(6),
            sampler=SliceSampler(
                slice_len=3,
                traj_key="trajectory",
                step_key="step",
                fragmented=True,
            ),
            batch_size=48,
        )
        rb.extend(
            TensorDict(
                {"trajectory": trajectory, "step": step},
                batch_size=[6],
            )
        )
        rb.sample()

        def rebuild_is_forbidden(*args, **kwargs):
            raise AssertionError("tracked writes must update the index incrementally")

        monkeypatch.setattr(
            rb.sampler._fragmented_index, "_full_rebuild", rebuild_is_forbidden
        )
        for trajectory_id in range(2):
            rb.add(
                TensorDict(
                    {
                        "trajectory": torch.tensor(trajectory_id),
                        "step": torch.tensor(3),
                    },
                    batch_size=[],
                )
            )

        sample = rb.sample().reshape(16, 3)
        assert (sample["trajectory"] == sample["trajectory"][:, :1]).all()
        assert torch.equal(sample["step"], torch.tensor([1, 2, 3]).expand(16, 3))

    def test_slice_sampler_fragmented_missing_step_splits_run(self):
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(4),
            sampler=SliceSampler(
                slice_len=2,
                traj_key="trajectory",
                step_key="step",
                fragmented=True,
            ),
            batch_size=16,
        )
        rb.extend(
            TensorDict(
                {
                    "trajectory": torch.zeros(3, dtype=torch.long),
                    "step": torch.tensor([0, 2, 3]),
                },
                batch_size=[3],
            )
        )

        sample = rb.sample().reshape(8, 2)
        assert torch.equal(sample["step"], torch.tensor([2, 3]).expand(8, 2))

    def test_slice_sampler_fragmented_unbounded_lazy_stack_storage(self):
        # List-backed storages default to an unbounded max_size; the index
        # bookkeeping must not be sized by capacity.
        rb = TensorDictReplayBuffer(
            storage=LazyStackStorage(),
            sampler=SliceSampler(
                slice_len=2,
                traj_key="trajectory",
                step_key="step",
                fragmented=True,
            ),
            batch_size=8,
        )
        rb.extend(
            TensorDict(
                {
                    "trajectory": torch.arange(2).repeat(3),
                    "step": torch.arange(3).repeat_interleave(2),
                },
                batch_size=[6],
            )
        )

        sample = rb.sample().reshape(4, 2)
        assert (sample["trajectory"] == sample["trajectory"][:, :1]).all()
        assert (sample["step"][:, 1:] == sample["step"][:, :-1] + 1).all()

    def test_slice_sampler_state_from_older_version(self):
        # Samplers pickled before the fragmented attributes existed must keep
        # working: their __dict__ lacks fragmented/step_key/_fragmented_index.
        state = SliceSampler(slice_len=2, traj_key="trajectory").__getstate__()
        for key in ("fragmented", "step_key", "_fragmented_index"):
            state.pop(key)
        legacy = SliceSampler.__new__(SliceSampler)
        legacy.__dict__.update(state)

        repr(legacy)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(4), sampler=legacy, batch_size=4
        )
        rb.extend(
            TensorDict(
                {"trajectory": torch.tensor([0, 0, 1, 1])},
                batch_size=[4],
            )
        )
        sample = rb.sample().reshape(2, 2)
        assert (sample["trajectory"] == sample["trajectory"][:, :1]).all()

    def test_slice_sampler_mark_update_cooperative(self):
        # Classes mixing SliceSampler with a sampler that implements
        # mark_update (e.g. PrioritizedSampler) must keep their write hook:
        # SliceSampler.mark_update has to delegate to the next class in the
        # MRO rather than swallow the call.
        class _RecordingSampler(RandomSampler):
            def __init__(self):
                super().__init__()
                self.marked = []

            def mark_update(self, index, *, storage=None):
                self.marked.append(index)

        class _ComboSampler(SliceSampler, _RecordingSampler):
            def __init__(self, **kwargs):
                SliceSampler.__init__(self, **kwargs)
                self.marked = []

        sampler = _ComboSampler(slice_len=2, traj_key="trajectory")
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(4), sampler=sampler, batch_size=4
        )
        rb.extend(
            TensorDict(
                {"trajectory": torch.tensor([0, 0, 1, 1])},
                batch_size=[4],
            )
        )
        assert len(sampler.marked) == 1

    def test_slice_sampler_fragmented_recovers_from_failed_update(self):
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(4),
            sampler=SliceSampler(
                slice_len=2,
                traj_key="trajectory",
                step_key="step",
                fragmented=True,
            ),
            batch_size=32,
            generator=torch.Generator().manual_seed(0),
        )
        rb.extend(
            TensorDict(
                {
                    "trajectory": torch.tensor([0, 0, 1, 1]),
                    "step": torch.tensor([0, 1, 0, 1]),
                },
                batch_size=[4],
            )
        )
        rb.sample()

        # An in-place edit creating a duplicate (trajectory, step) pair,
        # tracked via mark_update without a storage revision bump.
        rb.storage._storage["trajectory"][3] = 0
        rb.mark_update(torch.tensor([3]))
        with pytest.raises(RuntimeError, match="duplicate"):
            rb.sample()
        # The failed update must not leave a partially applied index behind:
        # while the duplicate persists, sampling keeps failing loudly instead
        # of silently serving stale runs.
        with pytest.raises(RuntimeError, match="duplicate"):
            rb.sample()

        # Restoring uniqueness lets sampling recover.
        rb.storage._storage["trajectory"][3] = 1
        rb.mark_update(torch.tensor([3]))
        sample = rb.sample().reshape(16, 2)
        assert (sample["trajectory"] == sample["trajectory"][:, :1]).all()
        assert (sample["step"][:, 1:] == sample["step"][:, :-1] + 1).all()
        assert (sample["trajectory"] == 1).any()

    def test_slice_sampler_fragmented_deterministic_after_rebuild(self):
        # For a given RNG state and identical buffer contents, samples must
        # not depend on whether the index was maintained incrementally or
        # rebuilt from scratch (e.g. after restoring a checkpoint).
        generator = torch.Generator().manual_seed(0)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(4),
            sampler=SliceSampler(
                slice_len=1,
                traj_key="trajectory",
                step_key="step",
                fragmented=True,
            ),
            batch_size=8,
            generator=generator,
        )
        rb.extend(
            TensorDict(
                {
                    "trajectory": torch.tensor([1, 1, 2, 2]),
                    "step": torch.tensor([0, 1, 0, 1]),
                },
                batch_size=[4],
            )
        )
        rb.sample()
        # A wraparound write introduces a new trajectory through the
        # incremental path.
        rb.add(
            TensorDict(
                {"trajectory": torch.tensor(3), "step": torch.tensor(0)},
                batch_size=[],
            )
        )

        rng_state = generator.get_state()
        incremental = rb.sample()
        generator.set_state(rng_state)
        rb.sampler.load_state_dict({})  # drops the index, forcing a rebuild
        rebuilt = rb.sample()
        assert torch.equal(incremental["index"], rebuilt["index"])
        assert torch.equal(incremental["trajectory"], rebuilt["trajectory"])

    def test_slice_sampler_fragmented_span_guard(self):
        # A disabled span must be accepted in every equivalent spelling; an
        # enabled one must be rejected.
        for span in (False, 0, (0, 0), (False, False)):
            SliceSampler(
                slice_len=2,
                traj_key="trajectory",
                step_key="step",
                fragmented=True,
                span=span,
            )
        for span in (True, 1, (0, 1), (True, False)):
            with pytest.raises(NotImplementedError, match="span"):
                SliceSampler(
                    slice_len=2,
                    traj_key="trajectory",
                    step_key="step",
                    fragmented=True,
                    span=span,
                )

    @pytest.mark.parametrize("sampler", [SliceSampler, SliceSamplerWithoutReplacement])
    def test_slice_sampler_at_capacity(self, sampler):
        torch.manual_seed(0)

        trajectory0 = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
        trajectory1 = torch.arange(2).repeat_interleave(6)
        trajectory = torch.stack([trajectory0, trajectory1], 0)

        td = TensorDict(
            {"trajectory": trajectory, "steps": torch.arange(12).expand(2, 12)}, [2, 12]
        )

        rb = ReplayBuffer(
            sampler=sampler(traj_key="trajectory", num_slices=2),
            storage=LazyTensorStorage(20, ndim=2),
            batch_size=6,
        )

        rb.extend(td)

        for s in rb:
            if (s["steps"] == 9).any():
                break
        else:
            raise AssertionError

    def test_slice_sampler_errors(self):
        device = "cpu"
        batch_size, num_slices = 100, 20

        episode = torch.zeros(100, dtype=torch.int, device=device)
        episode[:30] = 1
        episode[30:55] = 2
        episode[55:70] = 3
        episode[70:] = 4
        steps = torch.cat(
            [torch.arange(30), torch.arange(25), torch.arange(15), torch.arange(30)], 0
        )

        done = torch.zeros(100, 1, dtype=torch.bool)
        done[torch.tensor([29, 54, 69])] = 1

        data = TensorDict(
            {
                # we only use episode_key if we want the sampler to access it
                "episode": episode,
                "another_episode": episode,
                "obs": torch.randn((3, 4, 5)).expand(100, 3, 4, 5),
                "act": torch.randn((20,)).expand(100, 20),
                "steps": steps,
                "other": torch.randn((20, 50)).expand(100, 20, 50),
                ("next", "done"): done,
            },
            [100],
            device=device,
        )

        data_wrong_done = data.clone(False)
        data_wrong_done.rename_key_("episode", "_")
        data_wrong_done["next", "done"] = done.unsqueeze(1).expand(100, 5, 1)
        storage = LazyMemmapStorage(100)
        storage.set(range(100), data_wrong_done)
        sampler = SliceSampler(num_slices=num_slices)
        with pytest.raises(
            RuntimeError,
            match="Expected the end-of-trajectory signal to be 1-dimensional",
        ):
            index, _ = sampler.sample(storage, batch_size=batch_size)

        storage = ListStorage(100)
        storage.set(range(100), data)
        sampler = SliceSampler(num_slices=num_slices)
        with pytest.raises(
            RuntimeError,
            match="Could not get a tensordict out of the storage, which is required for SliceSampler to compute the trajectories.",
        ):
            index, _ = sampler.sample(storage, batch_size=batch_size)

    @pytest.mark.parametrize("batch_size,num_slices", [[20, 4], [4, 2]])
    @pytest.mark.parametrize("episode_key", ["episode", ("some", "episode")])
    @pytest.mark.parametrize("done_key", ["done", ("some", "done")])
    @pytest.mark.parametrize("match_episode", [True, False])
    @pytest.mark.parametrize("device", get_default_devices())
    def test_slice_sampler_without_replacement(
        self,
        batch_size,
        num_slices,
        episode_key,
        done_key,
        match_episode,
        device,
    ):
        torch.manual_seed(0)
        storage = LazyMemmapStorage(100)
        episode = torch.zeros(100, dtype=torch.int, device=device)
        steps = []
        done = torch.zeros(100, 1, dtype=torch.bool)
        for i in range(0, 100, 5):
            episode[i : i + 5] = i // 5
            steps.append(torch.arange(5))
            done[i + 4] = 1
        steps = torch.cat(steps)

        data = TensorDict(
            {
                # we only use episode_key if we want the sampler to access it
                episode_key if match_episode else "whatever_episode": episode,
                "another_episode": episode,
                "obs": torch.randn((3, 4, 5)).expand(100, 3, 4, 5),
                "act": torch.randn((20,)).expand(100, 20),
                "steps": steps,
                "other": torch.randn((20, 50)).expand(100, 20, 50),
                done_key: done,
            },
            [100],
            device=device,
        )
        storage.set(range(100), data)
        sampler = SliceSamplerWithoutReplacement(
            num_slices=num_slices, traj_key=episode_key, end_key=done_key
        )
        trajs_unique_id = set()
        for i in range(5):
            index, info = sampler.sample(storage, batch_size=batch_size)
            samples = storage._storage[index]

            # check that trajs are ok
            samples = samples.view(num_slices, -1)
            assert samples["another_episode"].unique(
                dim=1
            ).squeeze().shape == torch.Size([num_slices])
            assert (samples["steps"][..., 1:] - 1 == samples["steps"][..., :-1]).all()
            cur_episodes = samples["another_episode"].view(-1).tolist()
            for ep in cur_episodes:
                assert ep not in trajs_unique_id, i
            trajs_unique_id = trajs_unique_id.union(
                cur_episodes,
            )
        done_recon = info[("next", "truncated")] | info[("next", "terminated")]
        assert done_recon.view(num_slices, -1)[:, -1].all()
        done = info[("next", "done")]
        assert done.view(num_slices, -1)[:, -1].all()

    def test_slice_sampler_left_right(self):
        torch.manual_seed(0)
        data = TensorDict(
            {"obs": torch.arange(1, 11).repeat(10), "eps": torch.arange(100) // 10 + 1},
            [100],
        )

        for N in (2, 4):
            rb = TensorDictReplayBuffer(
                sampler=SliceSampler(num_slices=10, traj_key="eps", span=(N, N)),
                batch_size=50,
                storage=LazyMemmapStorage(100),
            )
            rb.extend(data)

            for _ in range(10):
                sample = rb.sample()
                sample = split_trajectories(sample)
                assert (sample["next", "truncated"].squeeze(-1).sum(-1) == 1).all()
                assert ((sample["obs"] == 0).sum(-1) <= N).all(), sample["obs"]
                assert ((sample["eps"] == 0).sum(-1) <= N).all()
                for i in range(sample.shape[0]):
                    curr_eps = sample[i]["eps"]
                    curr_eps = curr_eps[curr_eps != 0]
                    assert curr_eps.unique().numel() == 1

    @pytest.mark.parametrize("span", [True, (False, True)])
    def test_slice_sampler_span_right_returns_every_slice(self, span):
        """A right span never starts a slice past the end of its trajectory.

        Every requested slice is returned with at least one step, and a slice
        shorter than ``slice_len`` is cut by the end of its episode or, with a
        left span, by its start.
        """
        torch.manual_seed(0)
        episode_len, num_slices, slice_len = 4, 4, 4
        step = torch.arange(episode_len).repeat(2)
        data = TensorDict(
            {
                "episode": torch.arange(2).repeat_interleave(episode_len),
                "step": step,
                ("next", "done"): (step == episode_len - 1).unsqueeze(-1),
            },
            [2 * episode_len],
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(data.numel()),
            sampler=SliceSampler(slice_len=slice_len, traj_key="episode", span=span),
            batch_size=num_slices * slice_len,
        )
        rb.extend(data)
        for _ in range(50):
            sample = rb.sample()
            ends = sample["next", "truncated"].reshape(-1).nonzero().squeeze(-1) + 1
            slices = sample.tensor_split(ends[:-1].tolist())
            assert len(slices) == num_slices
            assert ends[-1] == sample.numel()
            for slc in slices:
                assert 1 <= slc.numel() <= slice_len
                assert (slc["episode"] == slc["episode"][0]).all()
                assert (slc["step"].diff() == 1).all()
                if slc.numel() < slice_len:
                    ends_episode = slc["step"][-1] == episode_len - 1
                    starts_episode = span is True and slc["step"][0] == 0
                    assert ends_episode or starts_episode

    def test_slice_sampler_left_right_ndim(self):
        torch.manual_seed(0)
        data = TensorDict(
            {"obs": torch.arange(1, 11).repeat(12), "eps": torch.arange(120) // 10 + 1},
            [120],
        )
        data = data.reshape(4, 30)

        for N in (2, 4):
            rb = TensorDictReplayBuffer(
                sampler=SliceSampler(num_slices=10, traj_key="eps", span=(N, N)),
                batch_size=50,
                storage=LazyMemmapStorage(100, ndim=2),
            )
            rb.extend(data)

            for _ in range(10):
                sample = rb.sample()
                sample = split_trajectories(sample)
                assert (sample["next", "truncated"].squeeze(-1).sum(-1) <= 1).all()
                assert ((sample["obs"] == 0).sum(-1) <= N).all(), sample["obs"]
                assert ((sample["eps"] == 0).sum(-1) <= N).all()
                for i in range(sample.shape[0]):
                    curr_eps = sample[i]["eps"]
                    curr_eps = curr_eps[curr_eps != 0]
                    assert curr_eps.unique().numel() == 1

    def test_slice_sampler_strictlength(self):
        torch.manual_seed(0)

        data = TensorDict(
            {
                "traj": torch.cat(
                    [
                        torch.ones(2, dtype=torch.int),
                        torch.zeros(10, dtype=torch.int),
                    ],
                    dim=0,
                ),
                "x": torch.arange(12),
            },
            [12],
        )

        buffer = ReplayBuffer(
            storage=LazyTensorStorage(12),
            sampler=SliceSampler(num_slices=2, strict_length=True, traj_key="traj"),
            batch_size=8,
        )
        buffer.extend(data)

        for _ in range(50):
            sample = buffer.sample()
            assert sample.shape == torch.Size([8])
            assert (sample["traj"] == 0).all()

        buffer = ReplayBuffer(
            storage=LazyTensorStorage(12),
            sampler=SliceSampler(num_slices=2, strict_length=False, traj_key="traj"),
            batch_size=8,
        )
        buffer.extend(data)

        for _ in range(50):
            sample = buffer.sample()
            if sample.shape == torch.Size([6]):
                assert (sample["traj"] != 0).any()
            else:
                assert len(sample["traj"].unique()) == 1

    # ------------------------------------------------------------------
    # traj_key auto-detection tests
    # ------------------------------------------------------------------

    def test_slice_sampler_auto_traj_key_collector_ids(self):
        """Auto-detection should prefer ("collector", "traj_ids") over "episode"."""
        torch.manual_seed(0)
        # Build data with both keys present; sampler should pick collector key.
        traj_ids = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2], dtype=torch.int)
        data = TensorDict(
            {
                ("collector", "traj_ids"): traj_ids,
                "episode": torch.zeros(8, dtype=torch.int),  # wrong, should be ignored
                "obs": torch.arange(8).float(),
            },
            batch_size=[8],
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(8),
            sampler=SliceSampler(num_slices=2),
            batch_size=6,
        )
        rb.extend(data)
        # Force resolution. Both keys are present, but the collector key wins.
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            sample = rb.sample()
        assert rb.sampler.traj_key == ("collector", "traj_ids")
        assert rb.sampler._fetch_traj is True
        assert rb.sampler._traj_key_auto is False
        # Each slice should come from a single trajectory
        sample_reshaped = sample.reshape(2, 3)
        for i in range(2):
            traj_vals = sample_reshaped[i][("collector", "traj_ids")]
            assert traj_vals.unique().numel() == 1

    def test_slice_sampler_auto_traj_key_no_warning_single_key(self):
        """No FutureWarning when only one of the two candidate keys is present."""
        torch.manual_seed(0)
        traj_ids = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2], dtype=torch.int)
        data = TensorDict(
            {
                ("collector", "traj_ids"): traj_ids,
                "obs": torch.arange(8).float(),
            },
            batch_size=[8],
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(8),
            sampler=SliceSampler(num_slices=2),
            batch_size=6,
        )
        rb.extend(data)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            rb.sample()
        assert rb.sampler.traj_key == ("collector", "traj_ids")

    def test_slice_sampler_auto_traj_key_episode(self):
        """Auto-detection falls back to 'episode' when collector key is absent."""
        torch.manual_seed(0)
        traj_ids = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2], dtype=torch.int)
        data = TensorDict(
            {
                "episode": traj_ids,
                "obs": torch.arange(8).float(),
            },
            batch_size=[8],
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(8),
            sampler=SliceSampler(num_slices=2),
            batch_size=6,
        )
        rb.extend(data)
        rb.sample()
        assert rb.sampler.traj_key == "episode"
        assert rb.sampler._fetch_traj is True

    def test_slice_sampler_auto_traj_key_fallback_to_done(self):
        """Auto-detection falls back to end_key reconstruction when no traj key."""
        torch.manual_seed(0)
        done = torch.zeros(9, 1, dtype=torch.bool)
        done[[2, 5, 8]] = True
        data = TensorDict(
            {
                ("next", "done"): done,
                ("next", "truncated"): done,
                ("next", "terminated"): done,
                "obs": torch.arange(9).float(),
            },
            batch_size=[9],
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(9),
            sampler=SliceSampler(num_slices=3),
            batch_size=9,
        )
        rb.extend(data)
        rb.sample()
        assert rb.sampler._fetch_traj is False

    @pytest.mark.parametrize(
        "storage_cls", [LazyTensorStorage, LazyMemmapStorage, LazyStackStorage]
    )
    def test_slice_sampler_nested_flags(self, storage_cls):
        # Stored interior flags survive the addition of slice boundaries.
        # The only eligible episode starts at storage index one.
        step = torch.arange(-1, 4)[:, None]
        data = TensorDict({"traj": torch.tensor([0, 1, 1, 1, 1])}, [5])
        data["env", "done"] = (step == 1) | (step == 2)
        data["env", "terminated"] = step == 1
        data["state", "init"] = step == 2
        sampler = SliceSampler(
            slice_len=4,
            traj_key="traj",
            truncated_key=("env", "truncated"),
            init_key=("state", "init"),
        )
        rb = TensorDictReplayBuffer(storage=storage_cls(8), sampler=sampler)
        rb.extend(data)
        sample = rb.sample(4)
        step = step[1:]
        torch.testing.assert_close(sample["env", "truncated"], step == 3)
        torch.testing.assert_close(sample["env", "done"], step >= 1)
        torch.testing.assert_close(sample["env", "terminated"], step == 1)
        torch.testing.assert_close(sample["state", "init"], (step == 0) | (step == 2))

    def test_slice_sampler_termination_from_discount(self):
        # A dataset may store discounts and expose termination only on read.
        class DiscountStorage(TensorStorage):
            def get(self, index):
                rows = super().get(index).clone()
                rows["next", "terminated"] = rows["discount"] == 0
                return rows

        data = TensorDict(
            {"episode": [0, 0, 1, 1], "discount": [[1.0], [0.0], [1.0], [1.0]]},
            [4],
        )
        rb = TensorDictReplayBuffer(
            storage=DiscountStorage(data),
            sampler=SliceSamplerWithoutReplacement(
                slice_len=2, traj_key="episode", shuffle=False
            ),
        )
        flags = rb.sample(4)["next"]
        assert ("next", "terminated") not in data.keys(True)
        assert flags["done"].flatten().tolist() == [False, True, False, True]
        assert flags["terminated"].flatten().tolist() == [False, True, False, False]

    @pytest.mark.parametrize(
        "truncated_key,init_key",
        [
            (("env", "next", "truncated"), None),
            (("next", "truncated"), ("env", "next", "init")),
            (None, ("env", "next", "init")),
        ],
    )
    def test_slice_sampler_nested_lazy_flags(self, truncated_key, init_key):
        # The ineligible one-step episode lacks the eligible episode's flags.
        step = torch.arange(4)[:, None]
        flags = TensorDict(
            {
                "done": (step == 1) | (step == 3),
                "terminated": step == 3,
                "init": step == 2,
            },
            [4],
        )
        data = TensorDict({"episode": torch.tensor([0, 1, 1, 1, 1])}, [5])
        data["env", "next"] = LazyStackedTensorDict(
            TensorDict({}, []), *flags.unbind(0), stack_dim=0
        )
        sampler = SliceSampler(
            slice_len=4,
            traj_key="episode",
            truncated_key=truncated_key,
            init_key=init_key,
        )
        rb = TensorDictReplayBuffer(storage=TensorStorage(data), sampler=sampler)
        sample = rb.sample(4)
        flags = sample["env", "next"]
        torch.testing.assert_close(flags["terminated"], step == 3)
        torch.testing.assert_close(flags["done"], (step == 1) | (step == 3))
        expected_init = step == 2 if init_key is None else (step == 0) | (step == 2)
        torch.testing.assert_close(flags["init"], expected_init)
        if truncated_key is None:
            assert ("next", "truncated") not in sample.keys(True)
        else:
            torch.testing.assert_close(sample[truncated_key], step == 3)

    def test_slice_sampler_explicit_traj_key_no_auto(self):
        """Explicit traj_key should bypass auto-detection entirely."""
        torch.manual_seed(0)
        traj_ids = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2], dtype=torch.int)
        data = TensorDict(
            {
                "my_traj": traj_ids,
                ("collector", "traj_ids"): torch.zeros(8, dtype=torch.int),
                "obs": torch.arange(8).float(),
            },
            batch_size=[8],
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(8),
            sampler=SliceSampler(num_slices=2, traj_key="my_traj"),
            batch_size=6,
        )
        rb.extend(data)
        rb.sample()
        assert rb.sampler.traj_key == "my_traj"
        assert getattr(rb.sampler, "_traj_key_auto", False) is False

    # ------------------------------------------------------------------
    # mask / lengths tests (strict_length=False)
    # ------------------------------------------------------------------

    def _make_rb_with_short_trajs(self, traj_lengths, slice_len, num_slices):
        """Helper: build a TensorDictReplayBuffer with trajectories of given lengths."""
        parts = []
        for t_id, length in enumerate(traj_lengths):
            is_init = torch.zeros(length, 1, dtype=torch.bool)
            is_init[0] = True  # episode reset at the first step of each trajectory
            parts.append(
                TensorDict(
                    {
                        "traj": torch.full((length,), t_id, dtype=torch.int),
                        "obs": torch.arange(length).float(),
                        "is_init": is_init,
                    },
                    batch_size=[length],
                )
            )
        data = torch.cat(parts)
        total = sum(traj_lengths)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(total),
            sampler=SliceSampler(
                slice_len=slice_len,
                traj_key="traj",
                strict_length=False,
                pad_output=True,
            ),
            batch_size=num_slices * slice_len,
        )
        rb.extend(data)
        return rb

    def test_slice_sampler_mask_present_when_short_trajs(self):
        """mask appears in output when short trajectories force padding."""
        torch.manual_seed(0)
        rb = self._make_rb_with_short_trajs(
            traj_lengths=[3, 6, 2], slice_len=5, num_slices=3
        )
        sample = rb.sample()
        assert ("collector", "mask") in sample.keys(True)

    def test_slice_sampler_mask_shape_dtype(self):
        """mask is bool with shape [B*T] (matches batch shape, no trailing 1)."""
        torch.manual_seed(0)
        B, T = 4, 6
        rb = self._make_rb_with_short_trajs(
            traj_lengths=[2, 5, 3, 4], slice_len=T, num_slices=B
        )
        sample = rb.sample()
        mask = sample[("collector", "mask")]
        assert mask.shape == torch.Size([B * T])
        assert mask.dtype == torch.bool
        # mask must match the leading batch dim so trainer code can index
        # batch[batch.get(("collector", "mask"))] without broadcasting tricks.
        assert mask.shape[0] == sample.batch_size[0]

    def test_slice_sampler_mask_correctness(self):
        """mask rows are contiguous: True prefix followed by False suffix."""
        torch.manual_seed(0)
        B, T = 6, 8
        rb = self._make_rb_with_short_trajs(
            traj_lengths=[3, 8, 2, 7, 1, 5], slice_len=T, num_slices=B
        )
        for _ in range(20):
            sample = rb.sample()
            mask = sample[("collector", "mask")].reshape(B, T)
            # derive lengths from the mask itself
            lengths = mask.sum(-1)  # [B]
            for i in range(B):
                length = lengths[i].item()
                assert length >= 1
                assert length <= T
                assert mask[
                    i, :length
                ].all(), f"slice {i}: first {length} steps should be True"
                assert not mask[
                    i, length:
                ].any(), f"slice {i}: steps after {length} should be False"

    def test_slice_sampler_mask_padded_obs_is_valid(self):
        """Padded positions repeat the last real index — obs values must be finite."""
        torch.manual_seed(0)
        rb = self._make_rb_with_short_trajs(
            traj_lengths=[2, 6, 3], slice_len=5, num_slices=3
        )
        sample = rb.sample()
        assert torch.isfinite(sample["obs"]).all()

    def test_slice_sampler_strict_length_no_mask(self):
        """With pad_output=False, no mask is emitted regardless of strict_length."""
        torch.manual_seed(0)
        data = TensorDict(
            {
                "traj": torch.cat(
                    [torch.zeros(6, dtype=torch.int), torch.ones(6, dtype=torch.int)]
                ),
                "obs": torch.arange(12).float(),
            },
            batch_size=[12],
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(12),
            sampler=SliceSampler(
                slice_len=4, traj_key="traj", strict_length=True, pad_output=False
            ),
            batch_size=8,
        )
        rb.extend(data)
        sample = rb.sample()
        assert ("collector", "mask") not in sample.keys(True)

    def test_slice_sampler_pad_output_strict_length_raises(self):
        """pad_output=True + strict_length=True is rejected at construction."""
        with pytest.raises(ValueError, match="pad_output=True is incompatible"):
            SliceSampler(
                slice_len=4, traj_key="traj", strict_length=True, pad_output=True
            )

    def test_slice_sampler_pad_output_marks_slice_starts(self):
        """pad_output=True writes is_init=True at every slice start.

        This is what lets a recurrent policy in `set_recurrent_mode("recurrent")`
        consume the flat [B*T] sample directly: the RNN splits on `is_init`
        and uses each slice's stored hidden state at position 0.
        """
        torch.manual_seed(0)
        B, T = 4, 8
        rb = self._make_rb_with_short_trajs(
            traj_lengths=[3, 8, 2, 7, 1, 5], slice_len=T, num_slices=B
        )
        for _ in range(10):
            sample = rb.sample()
            is_init = sample["is_init"].reshape(B, T)
            # Position 0 of every slice must be True regardless of where the
            # slice landed within its source trajectory.
            assert is_init[:, 0].all(), "every slice must start with is_init=True"

    def test_slice_sampler_marks_slice_starts_no_pad(self):
        """Default (no pad_output) flow: is_init=True at every slice start.

        This is the workflow most users will hit: trajectories are written
        end-to-end into the buffer, the sampler returns concatenated
        variable-length slices, and the RNN splits on `is_init`. No mask, no
        padding involved.
        """
        torch.manual_seed(0)
        traj_lengths = [3, 8, 2, 7, 5]
        parts = []
        for t_id, length in enumerate(traj_lengths):
            init = torch.zeros(length, 1, dtype=torch.bool)
            init[0] = True
            parts.append(
                TensorDict(
                    {
                        "traj": torch.full((length,), t_id, dtype=torch.int),
                        "is_init": init,
                    },
                    batch_size=[length],
                )
            )
        data = torch.cat(parts)
        B = 4
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(data.numel()),
            sampler=SliceSampler(num_slices=B, traj_key="traj", strict_length=False),
            batch_size=B * 6,
        )
        rb.extend(data)
        for _ in range(10):
            sample = rb.sample()
            assert "is_init" in sample.keys(True)
            is_init = sample["is_init"].squeeze(-1)
            trunc = sample[("next", "truncated")].squeeze(-1)
            # Slice 0 always starts at position 0.
            assert is_init[0].item(), "first slice must start with is_init=True"
            # Every position right after a truncated flag must be is_init=True
            # (next slice's start). The last truncated marks the end of the
            # batch; nothing follows it.
            slice_ends = trunc.nonzero().squeeze(-1).tolist()
            for end in slice_ends[:-1]:
                assert is_init[
                    end + 1
                ].item(), f"slice starting at index {end + 1} missing is_init=True"

    @pytest.mark.parametrize("sampler_cls", [SliceSampler, StreamingSliceSampler])
    def test_slice_sampler_init_key_none_keeps_stored_flags(self, sampler_cls):
        """init_key=None returns the stored is_init flags without slice-start markers."""
        torch.manual_seed(0)
        traj_lengths = [8, 12]
        parts = []
        for t_id, length in enumerate(traj_lengths):
            init = torch.zeros(length, 1, dtype=torch.bool)
            init[0] = True
            parts.append(
                TensorDict(
                    {
                        "traj": torch.full((length,), t_id, dtype=torch.int),
                        "is_init": init,
                        "step": torch.arange(length),
                    },
                    batch_size=[length],
                )
            )
        data = torch.cat(parts)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(data.numel()),
            sampler=sampler_cls(slice_len=4, traj_key="traj", init_key=None),
            batch_size=8,
        )
        rb.extend(data)
        for _ in range(20):
            sample = rb.sample()
            stored = data["is_init"][sample["index"].reshape(-1)]
            torch.testing.assert_close(sample["is_init"], stored)
            starts = sample["step"].reshape(2, 4)[:, 0]
            assert (sample["is_init"].reshape(2, 4)[:, 0] == (starts == 0)).all()

    def test_slice_sampler_init_key_custom(self):
        """A custom init_key receives the slice-start markers."""
        torch.manual_seed(0)
        data = TensorDict(
            {
                "traj": torch.repeat_interleave(torch.arange(2, dtype=torch.int), 10),
                ("collector", "init"): torch.zeros(20, 1, dtype=torch.bool),
            },
            batch_size=[20],
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(20),
            sampler=SliceSampler(
                slice_len=5, traj_key="traj", init_key=("collector", "init")
            ),
            batch_size=10,
        )
        rb.extend(data)
        sample = rb.sample()
        assert "is_init" not in sample.keys(True)
        assert sample["collector", "init"].reshape(2, 5)[:, 0].all()
        assert not sample["collector", "init"].reshape(2, 5)[:, 1:].any()

    def test_slice_sampler_pad_output_no_is_init_no_marker(self):
        """Without is_init in the storage we don't introduce one out of thin air."""
        torch.manual_seed(0)
        # Build a buffer *without* is_init.
        data = TensorDict(
            {
                "traj": torch.cat(
                    [
                        torch.full((3,), 0, dtype=torch.int),
                        torch.full((6,), 1, dtype=torch.int),
                        torch.full((2,), 2, dtype=torch.int),
                    ]
                ),
                "obs": torch.arange(11).float(),
            },
            batch_size=[11],
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(11),
            sampler=SliceSampler(
                slice_len=5, traj_key="traj", strict_length=False, pad_output=True
            ),
            batch_size=15,
        )
        rb.extend(data)
        sample = rb.sample()
        # is_init must not appear if it wasn't in the storage
        assert "is_init" not in sample.keys(True)

    def test_slice_sampler_flat_sample_matches_batched_recurrent_module(self):
        """A flat padded sample must match an explicit [B, T] recurrent call."""
        torch.manual_seed(0)
        B, T = 4, 5
        input_size, hidden_size = 3, 7
        parts = []
        for traj_id, length in enumerate([11, 9, 10, 12]):
            is_init = torch.zeros(length, 1, dtype=torch.bool)
            is_init[0] = True
            parts.append(
                TensorDict(
                    {
                        "traj": torch.full((length,), traj_id, dtype=torch.int),
                        "embed": torch.randn(length, input_size),
                        "recurrent_state": torch.randn(length, 1, hidden_size),
                        "is_init": is_init,
                    },
                    batch_size=[length],
                )
            )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(sum(part.shape[0] for part in parts)),
            sampler=SliceSampler(
                slice_len=T,
                traj_key="traj",
                strict_length=False,
                pad_output=True,
            ),
            batch_size=B * T,
        )
        rb.extend(torch.cat(parts))
        sample = rb.sample()
        assert sample["is_init"].reshape(B, T)[:, 0].all()

        gru = GRUModule(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            in_keys=["embed", "recurrent_state", "is_init"],
            out_keys=["features", ("next", "recurrent_state")],
        )
        with set_recurrent_mode("recurrent"):
            flat_out = gru(sample.clone())
            batched_out = gru(sample.clone().reshape(B, T))

        torch.testing.assert_close(
            flat_out["features"].reshape(B, T, hidden_size), batched_out["features"]
        )
        torch.testing.assert_close(
            flat_out[("next", "recurrent_state")].reshape(B, T, 1, hidden_size),
            batched_out[("next", "recurrent_state")],
        )

    def test_slice_sampler_mask_all_long_trajs_no_mask(self):
        """When all trajs >= slice_len, pad_output=True still emits no mask (nothing to pad)."""
        torch.manual_seed(0)
        data = TensorDict(
            {
                "traj": torch.cat(
                    [torch.zeros(8, dtype=torch.int), torch.ones(8, dtype=torch.int)]
                ),
                "obs": torch.arange(16).float(),
            },
            batch_size=[16],
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(16),
            sampler=SliceSampler(
                slice_len=4, traj_key="traj", strict_length=False, pad_output=True
            ),
            batch_size=8,
        )
        rb.extend(data)
        sample = rb.sample()
        # No short trajectories → no padding needed → no mask emitted
        assert ("collector", "mask") not in sample.keys(True)

    def test_slice_sampler_truncated_marks_last_real_step(self):
        """truncated flag should sit at the last *real* timestep, not the padded end."""
        torch.manual_seed(0)
        B, T = 4, 6
        rb = self._make_rb_with_short_trajs(
            traj_lengths=[2, 5, 3, 4], slice_len=T, num_slices=B
        )
        sample = rb.sample()
        mask = sample[("collector", "mask")].reshape(B, T)
        lengths = mask.sum(-1)  # [B] — derived from mask
        trunc = sample[("next", "truncated")].reshape(B, T)
        for i in range(B):
            length = lengths[i].item()
            # truncated should be True exactly at position length-1
            assert trunc[
                i, length - 1
            ].item(), f"slice {i}: truncated missing at last real step"
            # no truncated flag in padded region
            if length < T:
                assert not trunc[
                    i, length:
                ].any(), f"slice {i}: spurious truncated in padding"

    @pytest.mark.parametrize("strict_length", [False, True])
    def test_slice_sampler_batch_time_layout(self, strict_length):
        torch.manual_seed(0)
        length = 6 if strict_length else 2
        done = torch.zeros(length, 1, dtype=torch.bool)
        done[-1] = True
        is_init = torch.zeros(length, 1, dtype=torch.bool)
        is_init[1] = True
        data = TensorDict(
            {
                "traj": torch.zeros(length, dtype=torch.long),
                "step": torch.arange(length),
                "is_init": is_init,
                ("next", "done"): done,
                ("next", "terminated"): done.clone(),
                ("next", "truncated"): torch.zeros_like(done),
            },
            [length],
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(length),
            sampler=SliceSampler(
                slice_len=4,
                traj_key="traj",
                strict_length=strict_length,
                output_layout="batch_time",
                slice_end_key=("metadata", "slice_end"),
            ),
            batch_size=8,
        )
        rb.extend(data)

        sample = rb.sample()

        assert sample.batch_size == torch.Size([2, 4])
        assert sample.names == [None, "time"]
        index = sample["index"].squeeze(-1)
        for key in (
            ("next", "done"),
            ("next", "terminated"),
            ("next", "truncated"),
        ):
            torch.testing.assert_close(sample[key], data[key][index])
        expected_init = is_init[index]
        expected_init[:, 0] = True
        torch.testing.assert_close(sample["is_init"], expected_init)

        slice_end = sample["metadata", "slice_end"].squeeze(-1)
        if strict_length:
            assert (slice_end.nonzero(as_tuple=True)[1] == 3).all()
            assert ("collector", "mask") not in sample.keys(True)
        else:
            mask = sample["collector", "mask"]
            torch.testing.assert_close(
                mask, torch.tensor([[True, True, False, False]]).expand(2, -1)
            )
            torch.testing.assert_close(
                slice_end, torch.tensor([[False, True, False, False]]).expand(2, -1)
            )

    def test_slice_sampler_batch_time_circular_wraparound(self):
        torch.manual_seed(0)
        lengths = (4, 6)
        data = TensorDict.cat(
            [
                TensorDict(
                    {
                        "traj": torch.full((length,), traj, dtype=torch.long),
                        "step": torch.arange(length),
                    },
                    [length],
                )
                for traj, length in enumerate(lengths)
            ]
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(8),
            sampler=SliceSampler(
                slice_len=4,
                traj_key="traj",
                output_layout="batch_time",
            ),
            batch_size=16,
        )
        rb.extend(data[:4])
        rb.extend(data[4:])

        sample = rb.sample()

        assert (sample["traj"] == 1).all()
        assert (sample["step"].diff(dim=1) == 1).all()
        physical_index = sample["index"].squeeze(-1)
        assert (physical_index.diff(dim=1) != 1).any()

    def test_slice_sampler_flat_short_batch_warns_once(self):
        data = TensorDict(
            {"traj": torch.zeros(2, dtype=torch.long), "step": torch.arange(2)}, [2]
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(2),
            sampler=SliceSampler(slice_len=4, traj_key="traj", strict_length=False),
            batch_size=8,
        )
        rb.extend(data)

        with pytest.warns(UserWarning, match="requested 8 transitions but returned 4"):
            rb.sample()
        with warnings.catch_warnings(record=True) as caught:
            rb.sample()
        assert not caught

    def test_slice_sampler_batch_time_recurrent_and_gae_boundaries(self):
        torch.manual_seed(0)
        batch, time = 2, 4
        input_size, hidden_size = 3, 5
        length = 2
        is_init = torch.zeros(length, 1, dtype=torch.bool)
        is_init[0] = True
        data = TensorDict(
            {
                "traj": torch.zeros(length, dtype=torch.long),
                "embed": torch.randn(length, input_size),
                "recurrent_state": torch.randn(length, 1, hidden_size),
                "is_init": is_init,
                "state_value": torch.zeros(length, 1),
                "next": {
                    "state_value": torch.ones(length, 1),
                    "reward": torch.ones(length, 1),
                    "done": torch.zeros(length, 1, dtype=torch.bool),
                    "terminated": torch.zeros(length, 1, dtype=torch.bool),
                },
            },
            [length],
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(length),
            sampler=SliceSampler(
                slice_len=time,
                traj_key="traj",
                strict_length=False,
                output_layout="batch_time",
            ),
            batch_size=batch * time,
        )
        rb.extend(data)
        sample = rb.sample()

        gru = GRUModule(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            in_keys=["embed", "recurrent_state", "is_init"],
            out_keys=["features", ("next", "recurrent_state")],
        )
        with set_recurrent_mode("recurrent"):
            batched = gru(sample.clone())
            rowwise = [gru(row.unsqueeze(0)) for row in sample.clone().unbind(0)]
        torch.testing.assert_close(
            batched["features"],
            torch.cat([row["features"] for row in rowwise], dim=0),
        )

        gae = GAE(gamma=0.9, lmbda=1.0, value_network=None)
        gae.set_keys(valid=("collector", "mask"))
        gae_input = sample.clone()
        gae_input["next", "done"] = (
            gae_input["next", "done"] | gae_input["collector", "slice_end"]
        )
        output = gae(gae_input)
        mask = sample["collector", "mask"]
        assert not output["advantage"][~mask].any()
        assert not output["value_target"][~mask].any()
        last_real = mask.sum(-1) - 1
        torch.testing.assert_close(
            output["advantage"][torch.arange(batch), last_real, 0],
            torch.full((batch,), 1.9),
        )

    @pytest.mark.parametrize("ndim", [1, 2])
    @pytest.mark.parametrize("strict_length", [True, False])
    @pytest.mark.parametrize("circ", [False, True])
    @pytest.mark.parametrize("at_capacity", [False, True])
    def test_slice_sampler_prioritized(self, ndim, strict_length, circ, at_capacity):
        torch.manual_seed(0)
        out = []
        for t in range(5):
            length = (t + 1) * 5
            done = torch.zeros(length, 1, dtype=torch.bool)
            done[-1] = 1
            priority = 10 if t == 0 else 1
            traj = TensorDict(
                {
                    "traj": torch.full((length,), t),
                    "step_count": torch.arange(length),
                    "done": done,
                    "priority": torch.full((length,), priority),
                },
                batch_size=length,
            )
            out.append(traj)
        data = torch.cat(out)
        if ndim == 2:
            data = torch.stack([data, data])
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(data.numel() - at_capacity, ndim=ndim),
            sampler=PrioritizedSliceSampler(
                max_capacity=data.numel() - at_capacity,
                alpha=1.0,
                beta=1.0,
                end_key="done",
                slice_len=10,
                strict_length=strict_length,
                cache_values=True,
            ),
            batch_size=50,
        )
        if not circ:
            # Simplest case: the buffer is full but no overlap
            index = rb.extend(data, update_priority=False)
        else:
            # The buffer is 2/3 -> 1/3 overlapping
            rb.extend(data[..., : data.shape[-1] // 3], update_priority=False)
            index = rb.extend(data, update_priority=False)
        rb.update_priority(index, data["priority"])
        samples = []
        found_shorter_batch = False
        for _ in range(100):
            samples.append(rb.sample())
            if samples[-1].numel() < 50:
                found_shorter_batch = True
        samples = torch.cat(samples)
        if strict_length:
            assert not found_shorter_batch
        else:
            assert found_shorter_batch
        # the first trajectory has a very high priority, but should only appear
        # if strict_length=False.
        if strict_length:
            assert (samples["traj"] != 0).all(), samples["traj"].unique()
        else:
            assert (samples["traj"] == 0).any()
            # Check that all samples of the first traj contain all elements (since it's too short to fulfill 10 elts)
            sc = samples[samples["traj"] == 0]["step_count"]
            assert (sc == 1).sum() == (sc == 2).sum()
            assert (sc == 1).sum() == (sc == 4).sum()
        assert rb.sampler._cache
        rb.extend(data, update_priority=False)
        assert not rb.sampler._cache

    @pytest.mark.parametrize("ndim", [1, 2])
    @pytest.mark.parametrize("strict_length", [True, False])
    @pytest.mark.parametrize("circ", [False, True])
    @pytest.mark.parametrize(
        "span", [False, [False, False], [False, True], 3, [False, 3]]
    )
    def test_slice_sampler_prioritized_span(self, ndim, strict_length, circ, span):
        torch.manual_seed(0)
        out = []
        # 5 trajs of length 3, 6, 9, 12 and 15
        for t in range(5):
            length = (t + 1) * 3
            done = torch.zeros(length, 1, dtype=torch.bool)
            done[-1] = 1
            priority = 1
            traj = TensorDict(
                {
                    "traj": torch.full((length,), t),
                    "step_count": torch.arange(length),
                    "done": done,
                    "priority": torch.full((length,), priority),
                },
                batch_size=length,
            )
            out.append(traj)
        data = torch.cat(out)
        if ndim == 2:
            data = torch.stack([data, data])
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(data.numel(), ndim=ndim),
            sampler=PrioritizedSliceSampler(
                max_capacity=data.numel(),
                alpha=1.0,
                beta=1.0,
                end_key="done",
                slice_len=5,
                strict_length=strict_length,
                cache_values=True,
                span=span,
            ),
            batch_size=5,
        )
        if not circ:
            # Simplest case: the buffer is full but no overlap
            index = rb.extend(data)
        else:
            # The buffer is 2/3 -> 1/3 overlapping
            rb.extend(data[..., : data.shape[-1] // 3])
            index = rb.extend(data)
        rb.update_priority(index, data["priority"])
        found_traj_0 = False
        found_traj_4_truncated_right = False
        for i, s in enumerate(rb):
            t = s["traj"].unique().tolist()
            assert len(t) == 1
            t = t[0]
            if t == 0:
                found_traj_0 = True
            if t == 4 and s.numel() < 5:
                if s["step_count"][0] > 10:
                    found_traj_4_truncated_right = True
                if s["step_count"][0] == 0:
                    pass
            if i == 1000:
                break
        assert not rb.sampler.span[0]
        # if rb.sampler.span[0]:
        #     assert found_traj_4_truncated_left
        if rb.sampler.span[1]:
            assert found_traj_4_truncated_right
        else:
            assert not found_traj_4_truncated_right
        if strict_length and not rb.sampler.span[1]:
            assert not found_traj_0
        else:
            assert found_traj_0

    @pytest.mark.parametrize("layout", ["1d", "2d-1env", "2d-2env"])
    @pytest.mark.parametrize("cut", ["strict", "span", "non_strict"])
    def test_slice_sampler_prioritized_wrapped_slices_stay_in_episode(
        self, layout, cut
    ):
        """Slices from a wrapped storage stay within one env and one episode.

        A slice shorter than ``slice_len`` must end where its episode ends (or
        at the newest stored step), not earlier. Every slice starts with
        ``is_init=True``, and no other step of the slice is an episode start.
        """
        torch.manual_seed(0)
        rows_per_env, slice_len, num_steps = 20, 4, 45
        num_envs = 2 if layout == "2d-2env" else 1
        episode_len = torch.tensor([[7], [5]])[:num_envs]
        step = torch.arange(num_steps).expand(num_envs, num_steps)
        env = torch.arange(num_envs).unsqueeze(-1).expand(num_envs, num_steps)
        data = TensorDict(
            {
                "env": env,
                "step": step,
                "episode": step // episode_len + 1000 * env,
                "is_init": (step % episode_len == 0)[..., None],
                ("next", "done"): (step % episode_len == episode_len - 1)[..., None],
            },
            [num_envs, num_steps],
        )
        capacity = num_envs * rows_per_env
        if layout == "1d":
            data = data[0]
            storage = LazyTensorStorage(capacity)
        else:
            storage = LazyTensorStorage(capacity, ndim=2)
        rb = TensorDictReplayBuffer(
            storage=storage,
            sampler=PrioritizedSliceSampler(
                max_capacity=capacity,
                alpha=0.7,
                beta=0.5,
                end_key=("next", "done"),
                slice_len=slice_len,
                strict_length=cut != "non_strict",
                span=(False, True) if cut == "span" else False,
            ),
            batch_size=10 * slice_len,
        )
        for chunk in data.split(5, dim=-1):
            rb.extend(chunk)
        assert rb.storage.shape[0] == rows_per_env

        for _ in range(50):
            sample = rb.sample()
            ends = sample["next", "truncated"].reshape(-1).nonzero().squeeze(-1) + 1
            for slc in sample.tensor_split(ends[:-1].tolist()):
                if cut == "strict":
                    assert slc.shape == (slice_len,)
                elif slc.shape[0] < slice_len:
                    assert (
                        slc["next", "done"][-1].item()
                        or slc["step"][-1].item() == num_steps - 1
                    )
                assert (slc["env"] == slc["env"][0]).all()
                assert (slc["episode"] == slc["episode"][0]).all()
                assert (slc["step"].diff() == 1).all()
                assert slc["is_init"][0].item()
                assert not slc["is_init"][1:].any()

    @pytest.mark.parametrize(
        "end_kwargs",
        [
            {"end_key": ("next", "done")},
            {"end_keys": [("next", "terminated"), ("next", "truncated")]},
        ],
    )
    def test_slice_sampler_ndim2_single_env_end_signal(self, end_kwargs):
        """A one-env 2-D storage reads its end-of-trajectory signal per step."""
        num_steps, episode_len, slice_len = 30, 6, 3
        step = torch.arange(num_steps).expand(1, num_steps)
        done = (step % episode_len == episode_len - 1)[..., None]
        data = TensorDict(
            {
                "step": step,
                ("next", "done"): done,
                ("next", "terminated"): done.clone(),
                ("next", "truncated"): torch.zeros_like(done),
            },
            [1, num_steps],
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(20, ndim=2),
            sampler=SliceSampler(slice_len=slice_len, **end_kwargs),
            batch_size=4 * slice_len,
        )
        for chunk in data.split(5, dim=1):
            rb.extend(chunk)
        for _ in range(20):
            slices = rb.sample().reshape(-1, slice_len)["step"]
            assert (slices.diff(dim=-1) == 1).all()
            assert (slices // episode_len == slices[:, :1] // episode_len).all()

    @pytest.mark.parametrize("max_priority_within_buffer", [True, False])
    @pytest.mark.parametrize("alpha", [1.0, 0.6])
    def test_prb_update_max_priority(self, max_priority_within_buffer, alpha):
        # alpha < 1 makes raw and transformed priorities numerically distinct,
        # so these assertions pin that _max_priority stays in the RAW domain
        # while the sum-tree holds (p + eps) ** alpha.
        rb = ReplayBuffer(
            storage=LazyTensorStorage(11),
            sampler=PrioritizedSampler(
                max_capacity=11,
                alpha=alpha,
                beta=1.0,
                max_priority_within_buffer=max_priority_within_buffer,
            ),
        )
        eps = rb.sampler._eps
        for data in torch.arange(20):
            idx = rb.add(data)
            rb.update_priority(idx, 21 - data)
            if data <= 10 or not max_priority_within_buffer:
                # The max is (or remains, historically) the first value
                assert float(rb.sampler._max_priority[0]) == pytest.approx(21, rel=1e-4)
                assert rb.sampler._max_priority[1] == 0
            else:
                # the max is the current max: the oldest item still in the buffer
                expected_raw = float(31 - data)
                assert float(rb.sampler._max_priority[0]) == pytest.approx(
                    expected_raw, rel=1e-4
                )
                assert rb.sampler._max_priority[1] == data - 10
                sumtree = torch.as_tensor(
                    [rb.sampler._sum_tree[i] for i in range(rb.sampler._max_capacity)]
                )
                assert float(sumtree.max()) == pytest.approx(
                    (expected_raw + eps) ** alpha, rel=1e-4
                )
                assert sumtree.argmax() == data - 10
        idx = rb.extend(torch.arange(10))
        rb.update_priority(idx, 12)
        if max_priority_within_buffer:
            assert float(rb.sampler._max_priority[0]) == pytest.approx(12, rel=1e-4)
            assert rb.sampler._max_priority[1] == 0
        else:
            assert float(rb.sampler._max_priority[0]) == pytest.approx(21, rel=1e-4)
            assert rb.sampler._max_priority[1] == 0

    @pytest.mark.skipif(
        TORCH_VERSION < version.parse("2.5.0"), reason="requires Torch >= 2.5.0"
    )
    def test_prb_serialization(self, tmpdir):
        rb = ReplayBuffer(
            storage=LazyMemmapStorage(max_size=10),
            sampler=PrioritizedSampler(max_capacity=10, alpha=0.8, beta=0.6),
        )

        td = TensorDict(
            {
                "observations": torch.zeros(1, 3),
                "actions": torch.zeros(1, 1),
                "rewards": torch.zeros(1, 1),
                "next_observations": torch.zeros(1, 3),
                "terminations": torch.zeros(1, 1, dtype=torch.bool),
            },
            batch_size=[1],
        )
        rb.extend(td)

        rb.save(tmpdir)

        rb2 = ReplayBuffer(
            storage=LazyMemmapStorage(max_size=10),
            sampler=PrioritizedSampler(max_capacity=10, alpha=0.5, beta=0.5),
        )

        td = TensorDict(
            {
                "observations": torch.ones(1, 3),
                "actions": torch.ones(1, 1),
                "rewards": torch.ones(1, 1),
                "next_observations": torch.ones(1, 3),
                "terminations": torch.ones(1, 1, dtype=torch.bool),
            },
            batch_size=[1],
        )
        rb2.extend(td)
        rb2.load(tmpdir)
        assert len(rb) == 1
        assert rb.sampler._alpha == rb2.sampler._alpha
        assert rb.sampler._beta == rb2.sampler._beta
        assert rb.sampler._max_priority[0] == rb2.sampler._max_priority[0]
        assert rb.sampler._max_priority[1] == rb2.sampler._max_priority[1]

    @pytest.mark.parametrize("alpha", [0.6, 1.0])
    def test_prb_load_legacy_within_buffer_state_dict(self, alpha):
        """A version-less ``state_dict`` predates pytorch/rl#3925, whose
        within-buffer recompute persisted the transformed sum-tree value in
        ``_max_priority``. On load, the raw max must be recomputed from the
        restored trees instead of trusting the persisted value."""
        rb = ReplayBuffer(
            storage=LazyTensorStorage(10),
            sampler=PrioritizedSampler(
                max_capacity=10, alpha=alpha, beta=1.0, max_priority_within_buffer=True
            ),
        )
        eps = rb.sampler._eps
        idx = rb.extend(torch.arange(6))
        rb.update_priority(idx, torch.arange(1.0, 7.0))
        sd = rb.sampler.state_dict()
        assert sd["_schema_version"] == 1

        # a version-tagged payload is trusted verbatim
        sampler = PrioritizedSampler(
            max_capacity=10, alpha=alpha, beta=1.0, max_priority_within_buffer=True
        )
        sampler.load_state_dict(sd)
        assert float(sampler._max_priority[0]) == pytest.approx(6.0, rel=1e-4)

        # simulate a pre-#3925 checkpoint: no version key, and the transformed
        # tree value stored in _max_priority after a within-buffer recompute
        legacy = dict(sd)
        del legacy["_schema_version"]
        legacy["_max_priority"] = (
            torch.tensor((6.0 + eps) ** alpha, dtype=torch.float64),
            torch.tensor(5),
        )
        sampler = PrioritizedSampler(
            max_capacity=10, alpha=alpha, beta=1.0, max_priority_within_buffer=True
        )
        sampler.load_state_dict(legacy)
        assert float(sampler._max_priority[0]) == pytest.approx(6.0, rel=1e-4)
        assert int(sampler._max_priority[1]) == 5

    @pytest.mark.skipif(
        TORCH_VERSION < version.parse("2.5.0"), reason="requires Torch >= 2.5.0"
    )
    def test_prb_loads_legacy_within_buffer_metadata(self, tmpdir):
        """Same as ``test_prb_load_legacy_within_buffer_state_dict`` but for the
        ``dumps``/``loads`` JSON metadata path."""
        alpha = 0.6
        rb = ReplayBuffer(
            storage=LazyTensorStorage(10),
            sampler=PrioritizedSampler(
                max_capacity=10, alpha=alpha, beta=1.0, max_priority_within_buffer=True
            ),
        )
        eps = rb.sampler._eps
        idx = rb.extend(torch.arange(6))
        rb.update_priority(idx, torch.arange(1.0, 7.0))
        rb.sampler.dumps(tmpdir)

        metadata_path = os.path.join(tmpdir, "sampler_metadata.json")
        with open(metadata_path) as file:
            metadata = json.load(file)
        assert metadata["_schema_version"] == 1

        # rewrite the metadata as pre-#3925 code persisted it: no version key
        # and a transformed tree value in _max_priority
        del metadata["_schema_version"]
        metadata["_max_priority"] = [float((6.0 + eps) ** alpha), 5.0]
        with open(metadata_path, "w") as file:
            json.dump(metadata, file)

        sampler = PrioritizedSampler(
            max_capacity=10, alpha=alpha, beta=1.0, max_priority_within_buffer=True
        )
        sampler.loads(tmpdir)
        assert float(sampler._max_priority[0]) == pytest.approx(6.0, rel=1e-4)
        assert int(sampler._max_priority[1]) == 5

    @pytest.mark.skipif(
        TORCH_VERSION < version.parse("2.5.0"), reason="requires Torch >= 2.5.0"
    )
    def test_prb_new_sampler_with_loaded_storage(self, tmpdir):
        """Test that creating a new PrioritizedSampler with loaded storage works correctly.

        This test reproduces the issue from scratch8.py where creating a new
        PrioritizedSampler instance with storage that already contains data
        would fail with "RuntimeError: non-positive p_sum".
        """
        device = torch.device("cpu")

        # Create and populate original buffer
        original_rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(10, device=device),
            sampler=PrioritizedSampler(max_capacity=10, alpha=0.7, beta=0.5),
            batch_size=2,
            priority_key="td_error",
        )

        data = TensorDict(
            {
                "state": torch.ones(4, 2, dtype=torch.float32, device=device),
                "td_error": torch.ones(4) * 0.5,
            },
            batch_size=torch.Size((4,)),
        )
        original_rb.extend(data)

        # Update priorities
        td = original_rb.sample()
        td["td_error"] = torch.arange(2, device=device) + 1.0
        original_rb.update_tensordict_priority(td)

        # Get original priorities for comparison
        original_priorities = torch.tensor(
            [original_rb._sampler._sum_tree[i] for i in range(len(original_rb))]
        )

        # Save and load normally
        original_rb.dumps(tmpdir)
        del original_rb

        loaded_rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(10, device=device),
            sampler=PrioritizedSampler(max_capacity=10, alpha=0.7, beta=0.5),
            batch_size=2,
            priority_key="td_error",
        )
        loaded_rb.loads(tmpdir)

        # Create a new buffer with the loaded storage but NEW sampler
        # This was failing before the fix with "RuntimeError: non-positive p_sum"
        new_rb_with_loaded_storage = TensorDictReplayBuffer(
            storage=loaded_rb.storage,  # Use the loaded storage
            sampler=PrioritizedSampler(  # But create a NEW sampler instance
                max_capacity=len(loaded_rb), alpha=0.7, beta=0.5
            ),
            batch_size=2,
            priority_key="td_error",
        )

        # This should work now thanks to our fix
        td = new_rb_with_loaded_storage.sample()
        assert td.batch_size == torch.Size([2])

        # Verify the storage has the expected data
        assert len(new_rb_with_loaded_storage) == 4

        # Verify priorities were properly initialized with default values
        # When creating a new sampler with existing storage, it should initialize with default priorities
        new_priorities = torch.tensor(
            [
                new_rb_with_loaded_storage._sampler._sum_tree[i]
                for i in range(len(new_rb_with_loaded_storage))
            ]
        )
        expected_default_priority = new_rb_with_loaded_storage._sampler.default_priority
        expected_priorities = torch.full(
            (len(new_rb_with_loaded_storage),),
            expected_default_priority,
            dtype=torch.float,
        )

        # All priorities should be positive and equal to the default priority
        assert (new_priorities > 0).all(), "All priorities should be positive"
        torch.testing.assert_close(
            new_priorities,
            expected_priorities,
            msg="New sampler should initialize with default priorities",
        )

        # Also verify that the loaded buffer maintains the original priorities
        loaded_priorities = torch.tensor(
            [loaded_rb._sampler._sum_tree[i] for i in range(len(loaded_rb))]
        )
        torch.testing.assert_close(
            loaded_priorities,
            original_priorities,
            msg="Loaded buffer should maintain original priorities",
        )

    def test_prb_ndim(self):
        """This test lists all the possible ways of updating the priority of a PRB with RB, TRB and TPRB.

        All tests are done for 1d and 2d TDs.

        """
        torch.manual_seed(0)
        np.random.seed(0)

        # first case: 1d, RB
        rb = ReplayBuffer(
            sampler=PrioritizedSampler(max_capacity=100, alpha=1.0, beta=1.0),
            storage=LazyTensorStorage(100),
            batch_size=4,
        )
        data = TensorDict({"a": torch.arange(10), "p": torch.ones(10) / 2}, [10])
        idx = rb.extend(data)
        assert (torch.tensor([rb.sampler._sum_tree[i] for i in range(10)]) == 1).all()
        rb.update_priority(idx, 2)
        assert (torch.tensor([rb.sampler._sum_tree[i] for i in range(10)]) == 2).all()
        s, info = rb.sample(return_info=True)
        rb.update_priority(info["index"], 3)
        assert (
            torch.tensor([rb.sampler._sum_tree[i] for i in range(10)])[info["index"]]
            == 3
        ).all()

        # second case: 1d, TRB
        rb = TensorDictReplayBuffer(
            sampler=PrioritizedSampler(max_capacity=100, alpha=1.0, beta=1.0),
            storage=LazyTensorStorage(100),
            batch_size=4,
        )
        data = TensorDict({"a": torch.arange(10), "p": torch.ones(10) / 2}, [10])
        idx = rb.extend(data)
        assert (torch.tensor([rb.sampler._sum_tree[i] for i in range(10)]) == 1).all()
        rb.update_priority(idx, 2)
        assert (torch.tensor([rb.sampler._sum_tree[i] for i in range(10)]) == 2).all()
        s = rb.sample()
        rb.update_priority(s["index"], 3)
        assert (
            torch.tensor([rb.sampler._sum_tree[i] for i in range(10)])[s["index"]] == 3
        ).all()

        # third case: 1d TPRB
        rb = TensorDictPrioritizedReplayBuffer(
            alpha=1.0,
            beta=1.0,
            storage=LazyTensorStorage(100),
            batch_size=4,
            priority_key="p",
        )
        data = TensorDict({"a": torch.arange(10), "p": torch.ones(10) / 2}, [10])
        idx = rb.extend(data)
        assert (torch.tensor([rb.sampler._sum_tree[i] for i in range(10)]) == 0.5).all()
        rb.update_priority(idx, 2)
        assert (torch.tensor([rb.sampler._sum_tree[i] for i in range(10)]) == 2).all()
        s = rb.sample()

        s["p"] = torch.ones(4) * 10_000
        rb.update_tensordict_priority(s)
        assert (
            torch.tensor([rb.sampler._sum_tree[i] for i in range(10)])[s["index"]]
            == 10_000
        ).all()

        s2 = rb.sample()
        # All indices in s2 must be from s since we set a very high priority to these items
        assert (s2["index"].unsqueeze(0) == s["index"].unsqueeze(1)).any(0).all()

        # fourth case: 2d RB
        rb = ReplayBuffer(
            sampler=PrioritizedSampler(max_capacity=100, alpha=1.0, beta=1.0),
            storage=LazyTensorStorage(100, ndim=2),
            batch_size=4,
        )
        data = TensorDict(
            {"a": torch.arange(5).expand(2, 5), "p": torch.ones(2, 5) / 2}, [2, 5]
        )
        idx = rb.extend(data)
        assert (torch.tensor([rb.sampler._sum_tree[i] for i in range(10)]) == 1).all()
        rb.update_priority(idx, 2)
        assert (torch.tensor([rb.sampler._sum_tree[i] for i in range(10)]) == 2).all()

        s, info = rb.sample(return_info=True)
        rb.update_priority(info["index"], 3)
        priorities = torch.tensor([rb.sampler._sum_tree[i] for i in range(10)]).reshape(
            (5, 2)
        )
        assert (priorities[info["index"]] == 3).all()

        # fifth case: 2d TRB
        # 2d
        rb = TensorDictReplayBuffer(
            sampler=PrioritizedSampler(max_capacity=100, alpha=1.0, beta=1.0),
            storage=LazyTensorStorage(100, ndim=2),
            batch_size=4,
        )
        data = TensorDict(
            {"a": torch.arange(5).expand(2, 5), "p": torch.ones(2, 5) / 2}, [2, 5]
        )
        idx = rb.extend(data)
        assert (torch.tensor([rb.sampler._sum_tree[i] for i in range(10)]) == 1).all()
        rb.update_priority(idx, 2)
        assert (torch.tensor([rb.sampler._sum_tree[i] for i in range(10)]) == 2).all()

        s = rb.sample()
        rb.update_priority(s["index"], 10_000)
        priorities = torch.tensor([rb.sampler._sum_tree[i] for i in range(10)]).reshape(
            (5, 2)
        )
        assert (priorities[s["index"].unbind(-1)] == 10_000).all()

        s2 = rb.sample()
        assert (
            (s2["index"].unsqueeze(0) == s["index"].unsqueeze(1)).all(-1).any(0).all()
        )

        # Sixth case: 2d TDPRB
        rb = TensorDictPrioritizedReplayBuffer(
            alpha=1.0,
            beta=1.0,
            storage=LazyTensorStorage(100, ndim=2),
            batch_size=4,
            priority_key="p",
        )
        data = TensorDict(
            {"a": torch.arange(5).expand(2, 5), "p": torch.ones(2, 5) / 2}, [2, 5]
        )
        idx = rb.extend(data)
        assert (torch.tensor([rb.sampler._sum_tree[i] for i in range(10)]) == 0.5).all()
        rb.update_priority(idx, torch.ones(()) * 2)
        assert (torch.tensor([rb.sampler._sum_tree[i] for i in range(10)]) == 2).all()
        s = rb.sample()
        # setting the priorities to a value that is so big that the buffer will resample them
        s["p"] = torch.ones(4) * 10_000
        rb.update_tensordict_priority(s)
        priorities = torch.tensor([rb.sampler._sum_tree[i] for i in range(10)]).reshape(
            (5, 2)
        )
        assert (priorities[s["index"].unbind(-1)] == 10_000).all()

        s2 = rb.sample()
        assert (
            (s2["index"].unsqueeze(0) == s["index"].unsqueeze(1)).all(-1).any(0).all()
        )

    def test_replacement_kwarg_random(self):
        # RandomSampler(replacement=True) is a regular RandomSampler
        s = RandomSampler()
        assert type(s) is RandomSampler
        s = RandomSampler(replacement=True)
        assert type(s) is RandomSampler

        # RandomSampler(replacement=False) dispatches to SamplerWithoutReplacement
        s = RandomSampler(replacement=False)
        assert type(s) is SamplerWithoutReplacement
        # default kwargs propagate
        assert s.drop_last is False
        assert s.shuffle is True

        # Extra kwargs are forwarded to SamplerWithoutReplacement
        s = RandomSampler(replacement=False, drop_last=True, shuffle=False)
        assert type(s) is SamplerWithoutReplacement
        assert s.drop_last is True
        assert s.shuffle is False

        # isinstance is preserved
        assert isinstance(s, Sampler)
        assert isinstance(s, SamplerWithoutReplacement)

    def test_replacement_kwarg_slice(self):
        # SliceSampler(replacement=True) is a regular SliceSampler
        s = SliceSampler(slice_len=5)
        assert type(s) is SliceSampler
        s = SliceSampler(replacement=True, slice_len=5)
        assert type(s) is SliceSampler

        # SliceSampler(replacement=False) dispatches to SliceSamplerWithoutReplacement
        s = SliceSampler(replacement=False, slice_len=5)
        assert type(s) is SliceSamplerWithoutReplacement
        assert s.slice_len == 5
        assert s.drop_last is False
        assert s.shuffle is True

        # Extra without-replacement kwargs forward correctly
        s = SliceSampler(
            replacement=False,
            slice_len=5,
            drop_last=True,
            shuffle=False,
            traj_key="episode",
            strict_length=False,
        )
        assert type(s) is SliceSamplerWithoutReplacement
        assert s.slice_len == 5
        assert s.drop_last is True
        assert s.shuffle is False
        assert s.traj_key == "episode"
        assert s.strict_length is False

        # isinstance preserves the SliceSampler hierarchy
        assert isinstance(s, SliceSampler)
        assert isinstance(s, SamplerWithoutReplacement)

    def test_replacement_kwarg_subclass_unaffected(self):
        # PrioritizedSliceSampler inherits from SliceSampler but should NOT dispatch
        s = PrioritizedSliceSampler(slice_len=5, max_capacity=10, alpha=0.5, beta=0.5)
        assert type(s) is PrioritizedSliceSampler

        # SamplerWithoutReplacement(replacement=...) is a no-op pop
        s = SamplerWithoutReplacement(replacement=False, drop_last=True)
        assert type(s) is SamplerWithoutReplacement
        assert s.drop_last is True
        s = SliceSamplerWithoutReplacement(replacement=False, slice_len=5)
        assert type(s) is SliceSamplerWithoutReplacement
        assert s.slice_len == 5

    def test_replacement_kwarg_no_variant_errors(self):
        # PrioritizedSampler has no without-replacement variant -> TypeError
        with pytest.raises(TypeError, match="no without-replacement variant"):
            PrioritizedSampler(max_capacity=10, alpha=0.5, beta=0.5, replacement=False)

    def test_replacement_kwarg_in_replay_buffer(self):
        # End-to-end: a buffer using RandomSampler(replacement=False) should
        # exhaust the storage without duplicate indices (like SamplerWithoutReplacement).
        torch.manual_seed(0)
        data = TensorDict({"a": torch.arange(11)}, batch_size=[11])
        rb = ReplayBuffer(
            storage=LazyTensorStorage(11),
            sampler=RandomSampler(replacement=False, drop_last=False),
            batch_size=3,
        )
        rb.extend(data)
        seen = set()
        for _ in range(4):
            seen.update(rb.sample()["a"].tolist())
        assert seen == set(range(11))

    def test_replacement_kwarg_slice_in_replay_buffer(self):
        # End-to-end: SliceSampler(replacement=False) returns sub-trajectories
        torch.manual_seed(0)
        episodes = torch.zeros(60, dtype=torch.long)
        episodes[:20] = 0
        episodes[20:40] = 1
        episodes[40:] = 2
        data = TensorDict(
            {"episode": episodes, "obs": torch.arange(60)},
            batch_size=[60],
        )
        rb = ReplayBuffer(
            storage=LazyTensorStorage(60),
            sampler=SliceSampler(
                replacement=False,
                slice_len=5,
                traj_key="episode",
                strict_length=True,
                output_layout="batch_time",
            ),
            batch_size=10,
        )
        rb.extend(data)
        sample = rb.sample()
        assert sample.batch_size == torch.Size([2, 5])
        obs = sample["obs"]
        diffs = obs[:, 1:] - obs[:, :-1]
        assert (diffs == 1).all(), obs


class TestStreamingSliceSampler:
    @staticmethod
    def _make_buffer(max_size=16, *, generator=None, **sampler_kwargs):
        return TensorDictReplayBuffer(
            storage=LazyTensorStorage(max_size),
            sampler=StreamingSliceSampler(slice_len=3, **sampler_kwargs),
            batch_size=6,
            generator=generator,
        )

    def test_completed_windows_are_queued_once_across_boundaries(self):
        rb = self._make_buffer()
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(2),
                    ("collector", "traj_ids"): torch.zeros(2, dtype=torch.long),
                    ("next", "done"): torch.zeros(2, 1, dtype=torch.bool),
                },
                [2],
            )
        )
        assert not rb.can_sample()
        done = torch.zeros(6, 1, dtype=torch.bool)
        done[2] = True
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(2, 8),
                    ("collector", "traj_ids"): torch.tensor([0, 0, 0, 1, 1, 1]),
                    ("next", "done"): done,
                },
                [6],
            )
        )

        sample = rb.sample()

        assert sample["obs"].reshape(2, 3).tolist() == [[0, 1, 2], [5, 6, 7]]
        fallback = rb.sample()
        fallback_obs = fallback["obs"].reshape(2, 3)
        assert (fallback_obs[:, 1:] == fallback_obs[:, :-1] + 1).all()
        assert not ((fallback_obs[:, 0] < 5) & (fallback_obs[:, -1] >= 5)).any()

    @pytest.mark.parametrize("num_writes", [1, 20])
    def test_overwritten_queued_windows_are_discarded(self, num_writes):
        rb = self._make_buffer(max_size=6)
        for offset in range(0, 6 + 3 * num_writes, 3):
            rb.extend(
                TensorDict(
                    {
                        "obs": torch.arange(offset, offset + 3),
                        ("next", "done"): torch.zeros(3, 1, dtype=torch.bool),
                    },
                    [3],
                )
            )
            assert len(rb.sampler._queued_slices) <= 2
        sample = rb.sample()
        assert sample["obs"].tolist() == list(range(3 * num_writes, 6 + 3 * num_writes))

    def test_fresh_and_padded_uniform_slices_share_mask(self):
        rb = self._make_buffer(
            strict_length=False,
            pad_output=True,
            generator=torch.Generator().manual_seed(0),
        )
        rb.extend(
            TensorDict(
                {
                    "obs": torch.arange(5),
                    ("collector", "traj_ids"): torch.tensor([0, 0, 0, 1, 1]),
                    ("next", "done"): torch.tensor(
                        [[False], [False], [True], [False], [True]]
                    ),
                },
                [5],
            )
        )
        sample = rb.sample()
        assert sample["obs"][:3].tolist() == [0, 1, 2]
        assert sample["collector", "mask"][:3].all()
        assert sample["collector", "mask"].shape == (6,)

    @pytest.mark.parametrize("default_device", ["cpu", "meta"])
    def test_state_dict_restores_queue_and_pending_window(self, default_device):
        with torch.device(default_device):
            rb = self._make_buffer()
            rb.extend(
                TensorDict(
                    {
                        "obs": torch.arange(5, device="cpu"),
                        ("next", "done"): torch.zeros(
                            5, 1, dtype=torch.bool, device="cpu"
                        ),
                    },
                    [5],
                    device="cpu",
                )
            )
            restored = self._make_buffer()
            restored.load_state_dict(rb.state_dict())
            restored.extend(
                TensorDict(
                    {
                        "obs": torch.arange(5, 6, device="cpu"),
                        ("next", "done"): torch.zeros(
                            1, 1, dtype=torch.bool, device="cpu"
                        ),
                    },
                    [1],
                    device="cpu",
                )
            )

            sample = restored.sample()

            assert sample["obs"].reshape(2, 3).tolist() == [[0, 1, 2], [3, 4, 5]]

    def test_seeded_uniform_fallback_is_deterministic(self):
        buffers = [
            self._make_buffer(generator=torch.Generator().manual_seed(0))
            for _ in range(2)
        ]
        data = TensorDict(
            {
                "obs": torch.arange(12),
                "episode": torch.zeros(12, dtype=torch.long),
            },
            [12],
        )
        for rb in buffers:
            rb.extend(data)
            rb.sample()
            rb.sample()

        assert torch.equal(buffers[0].sample()["obs"], buffers[1].sample()["obs"])


class TestStalenessAwareSampler:
    """Tests for StalenessAwareSampler."""

    def _make_buffer_with_versions(self, n_entries=100, version_range=(0, 5)):
        """Create a replay buffer populated with data containing policy_version."""
        sampler = StalenessAwareSampler(max_staleness=-1)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(n_entries),
            sampler=sampler,
            batch_size=16,
        )
        # Fill with data having varying policy versions
        for v in range(version_range[0], version_range[1] + 1):
            batch = TensorDict(
                {
                    "observation": torch.randn(20, 4),
                    "action": torch.randn(20, 2),
                    "policy_version": torch.full((20,), float(v)),
                },
                batch_size=[20],
            )
            rb.extend(batch)
        return rb, sampler

    def test_basic_sampling(self):
        """Test that StalenessAwareSampler can sample from a buffer."""
        rb, sampler = self._make_buffer_with_versions()
        sampler.consumer_version = 5
        batch = rb.sample()
        assert batch is not None
        assert batch.shape[0] == 16

    def test_freshness_weighting(self):
        """Test that fresher entries are sampled more frequently."""
        sampler = StalenessAwareSampler(max_staleness=-1)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(200),
            sampler=sampler,
            batch_size=32,
        )
        # Add 100 entries at version 0 (stale) and 100 at version 9 (fresh)
        stale = TensorDict(
            {
                "observation": torch.zeros(100, 4),
                "policy_version": torch.full((100,), 0.0),
            },
            batch_size=[100],
        )
        fresh = TensorDict(
            {
                "observation": torch.ones(100, 4),
                "policy_version": torch.full((100,), 9.0),
            },
            batch_size=[100],
        )
        rb.extend(stale)
        rb.extend(fresh)
        sampler.consumer_version = 10

        # Sample many times and count how often fresh vs stale entries appear
        fresh_count = 0
        total = 0
        for _ in range(100):
            batch = rb.sample()
            # Fresh entries have observation == 1, stale have observation == 0
            fresh_count += (batch["observation"][:, 0] > 0.5).sum().item()
            total += batch.shape[0]

        fresh_ratio = fresh_count / total
        # Fresh entries (staleness=1) should be sampled ~10x more than stale (staleness=10)
        # So fresh_ratio should be significantly above 0.5
        assert (
            fresh_ratio > 0.7
        ), f"Expected fresh entries to dominate, got {fresh_ratio:.2f}"

    def test_hard_staleness_gate(self):
        """Test that entries beyond max_staleness are never sampled."""
        sampler = StalenessAwareSampler(max_staleness=3)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(200),
            sampler=sampler,
            batch_size=32,
        )
        # Add entries at version 0 (stale) and version 8 (fresh)
        stale = TensorDict(
            {
                "observation": torch.zeros(100, 4),
                "policy_version": torch.full((100,), 0.0),
            },
            batch_size=[100],
        )
        fresh = TensorDict(
            {
                "observation": torch.ones(100, 4),
                "policy_version": torch.full((100,), 8.0),
            },
            batch_size=[100],
        )
        rb.extend(stale)
        rb.extend(fresh)
        sampler.consumer_version = 10

        # All sampled entries should be fresh (staleness=2 <= 3)
        # Stale entries have staleness=10 > 3, so they're excluded
        for _ in range(50):
            batch = rb.sample()
            assert (
                batch["observation"][:, 0] > 0.5
            ).all(), (
                "Stale entries should never be sampled when max_staleness is exceeded"
            )

    def test_all_stale_raises(self):
        """Test that an error is raised when all entries exceed max_staleness."""
        sampler = StalenessAwareSampler(max_staleness=2)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(50),
            sampler=sampler,
            batch_size=8,
        )
        data = TensorDict(
            {
                "observation": torch.randn(50, 4),
                "policy_version": torch.full((50,), 0.0),
            },
            batch_size=[50],
        )
        rb.extend(data)
        sampler.consumer_version = 100  # Everything is very stale

        with pytest.raises(RuntimeError, match="max_staleness"):
            rb.sample()

    def test_consumer_version_increment(self):
        """Test consumer version tracking."""
        sampler = StalenessAwareSampler()
        assert sampler.consumer_version == 0
        sampler.increment_consumer_version()
        assert sampler.consumer_version == 1
        sampler.consumer_version = 42
        assert sampler.consumer_version == 42

    def test_staleness_in_info(self):
        """Test that staleness values are returned in sample info."""
        sampler = StalenessAwareSampler(max_staleness=-1)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(50),
            sampler=sampler,
            batch_size=8,
        )
        data = TensorDict(
            {
                "observation": torch.randn(50, 4),
                "policy_version": torch.full((50,), 3.0),
            },
            batch_size=[50],
        )
        rb.extend(data)
        sampler.consumer_version = 5

        index, info = sampler.sample(rb._storage, 8)
        assert "staleness" in info
        assert (info["staleness"] == 2.0).all()  # consumer=5 - version=3 = 2

    def test_missing_version_key_raises(self):
        """Test that a clear error is raised when version key is missing."""
        sampler = StalenessAwareSampler()
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(50),
            sampler=sampler,
            batch_size=8,
        )
        data = TensorDict(
            {"observation": torch.randn(50, 4)},
            batch_size=[50],
        )
        rb.extend(data)

        with pytest.raises(KeyError, match="policy_version"):
            rb.sample()

    def test_state_dict_roundtrip(self):
        """Test that state_dict/load_state_dict preserves sampler state."""
        sampler = StalenessAwareSampler(max_staleness=7)
        sampler.consumer_version = 42

        sd = sampler.state_dict()
        assert sd["consumer_version"] == 42
        assert sd["max_staleness"] == 7

        sampler2 = StalenessAwareSampler()
        sampler2.load_state_dict(sd)
        assert sampler2.consumer_version == 42
        assert sampler2.max_staleness == 7

    def test_no_staleness_limit(self):
        """Test sampling with max_staleness=-1 (no limit)."""
        sampler = StalenessAwareSampler(max_staleness=-1)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(50),
            sampler=sampler,
            batch_size=8,
        )
        data = TensorDict(
            {
                "observation": torch.randn(50, 4),
                "policy_version": torch.full((50,), 0.0),
            },
            batch_size=[50],
        )
        rb.extend(data)
        sampler.consumer_version = 1000  # Very stale, but no limit

        # Should not raise
        batch = rb.sample()
        assert batch.shape[0] == 8

    @pytest.mark.parametrize(
        "storage_type",
        ["tensor", "lazy_stack_uniform", "lazy_stack_ragged"],
        ids=["tensor_storage", "lazy_stack_uniform", "lazy_stack_ragged"],
    )
    def test_multidimensional_policy_version_sampling(self, storage_type):
        torch.manual_seed(42)
        sampler = StalenessAwareSampler(max_staleness=3)

        if storage_type == "tensor":
            rb = TensorDictReplayBuffer(
                storage=LazyTensorStorage(10),
                sampler=sampler,
                batch_size=4,
            )
            stale_td = TensorDict(
                {
                    "observation": torch.zeros(5, 4),
                    "policy_version": torch.tensor(
                        [[0, 1, 2, 2]] * 5, dtype=torch.int64
                    ),
                },
                batch_size=[5, 4],
            )
            fresh_td = TensorDict(
                {
                    "observation": torch.ones(5, 4),
                    "policy_version": torch.tensor(
                        [[9, 10, 8, 9]] * 5, dtype=torch.int64
                    ),
                },
                batch_size=[5, 4],
            )
            rb.extend(stale_td)
            rb.extend(fresh_td)
        elif storage_type == "lazy_stack_uniform":
            rb = ReplayBuffer(
                storage=LazyStackStorage(10),
                sampler=sampler,
                batch_size=2,
            )
            stale_td = TensorDict(
                {
                    "observation": torch.zeros(5, 4),
                    "policy_version": torch.tensor(
                        [[0, 1, 2, 2]] * 5, dtype=torch.int64
                    ),
                },
                batch_size=[5, 4],
            )
            fresh_td = TensorDict(
                {
                    "observation": torch.ones(5, 4),
                    "policy_version": torch.tensor(
                        [[9, 10, 8, 9]] * 5, dtype=torch.int64
                    ),
                },
                batch_size=[5, 4],
            )
            rb.extend(stale_td)
            rb.extend(fresh_td)
        else:
            rb = ReplayBuffer(
                storage=LazyStackStorage(10),
                sampler=sampler,
                batch_size=2,
            )
            rb.add(
                TensorDict(
                    {
                        "observation": torch.zeros(3),
                        "policy_version": torch.tensor([1, 2, 2]),
                    },
                    batch_size=[],
                )
            )
            rb.add(
                TensorDict(
                    {
                        "observation": torch.zeros(5),
                        "policy_version": torch.tensor([0, 1, 1, 2, 2]),
                    },
                    batch_size=[],
                )
            )
            rb.add(
                TensorDict(
                    {
                        "observation": torch.ones(4),
                        "policy_version": torch.tensor([8, 8, 9, 9]),
                    },
                    batch_size=[],
                )
            )
            rb.add(
                TensorDict(
                    {
                        "observation": torch.ones(2),
                        "policy_version": torch.tensor([9, 10]),
                    },
                    batch_size=[],
                )
            )

        sampler.consumer_version = 10
        for _ in range(10):
            sample, info = rb.sample(return_info=True)
            assert "staleness" in info
            if isinstance(sample, TensorDict):
                assert (sample["observation"] > 0.5).all()
            else:
                for item in sample:
                    assert (item["observation"] > 0.5).all()
            if storage_type in ("tensor", "lazy_stack_uniform"):
                assert (info["staleness"] == 2).all()
            else:
                assert ((info["staleness"] == 1) | (info["staleness"] == 2)).all()

    def test_multidimensional_negative_padding(self):
        sampler = StalenessAwareSampler(max_staleness=5)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(10),
            sampler=sampler,
            batch_size=2,
        )
        padded_td = TensorDict(
            {
                "observation": torch.ones(4, 5),
                "policy_version": torch.tensor(
                    [[9, 10, 8, -1, -1]] * 4, dtype=torch.int64
                ),
            },
            batch_size=[4, 5],
        )
        rb.extend(padded_td)
        sampler.consumer_version = 10
        sample, info = rb.sample(return_info=True)
        assert (info["staleness"] == 2).all()


class TestPromptGroupSampler:
    @staticmethod
    def _make_rb(sampler, batch_size, max_size=100):
        return ReplayBuffer(
            storage=LazyStackStorage(max_size),
            sampler=sampler,
            batch_size=batch_size,
        )

    def test_basic_grouping(self):
        torch.manual_seed(0)
        rb = self._make_rb(
            PromptGroupSampler(num_groups=2, group_key="prompt"), batch_size=8
        )
        rb.extend(
            TensorDict(
                {"prompt": torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])},
                batch_size=[12],
            )
        )
        sample = rb.sample()
        assert sample.shape[0] == 8
        prompts, counts = sample["prompt"].unique(return_counts=True)
        assert prompts.numel() == 2
        assert (counts == 4).all()

    def test_samples_per_group_inference(self):
        torch.manual_seed(0)
        rb = self._make_rb(
            PromptGroupSampler(samples_per_group=3, group_key="prompt"), batch_size=6
        )
        rb.extend(
            TensorDict({"prompt": torch.tensor([0, 0, 0, 1, 1, 1])}, batch_size=[6])
        )
        sample = rb.sample()
        _, counts = sample["prompt"].unique(return_counts=True)
        assert sample.shape[0] == 6
        assert (counts == 3).all()

    def test_string_keys(self):
        torch.manual_seed(0)
        rb = self._make_rb(
            PromptGroupSampler(num_groups=2, group_key="q"), batch_size=4
        )
        rb.extend(
            TensorDict(
                {
                    "q": NonTensorStack("a", "a", "a", "b", "b", "b", "c", "c", "c"),
                    "v": torch.arange(9),
                },
                batch_size=[9],
            )
        )
        sample = rb.sample()
        assert len(set(sample["q"])) == 2

    def test_nested_key(self):
        torch.manual_seed(0)
        rb = self._make_rb(
            PromptGroupSampler(num_groups=2, group_key=("text", "prompt")),
            batch_size=4,
        )
        rb.extend(
            TensorDict(
                {
                    "text": TensorDict(
                        {"prompt": torch.tensor([0, 0, 1, 1, 2, 2])}, batch_size=[6]
                    ),
                    "v": torch.arange(6),
                },
                batch_size=[6],
            )
        )
        sample = rb.sample()
        assert sample["text", "prompt"].unique().numel() == 2

    def test_strategy_recency(self):
        torch.manual_seed(0)
        rb = self._make_rb(
            PromptGroupSampler(
                samples_per_group=2, group_key="prompt", strategy="recency"
            ),
            batch_size=2,
        )
        rb.extend(
            TensorDict(
                {"prompt": torch.tensor([5, 5, 5, 5]), "id": torch.arange(4)},
                batch_size=[4],
            )
        )
        sample = rb.sample()
        assert sorted(sample["id"].tolist()) == [2, 3]

    def test_strategy_recency_after_wraparound(self):
        rb = self._make_rb(
            PromptGroupSampler(
                samples_per_group=2, group_key="prompt", strategy="recency"
            ),
            batch_size=2,
            max_size=4,
        )
        rb.extend(
            TensorDict(
                {"prompt": torch.zeros(4, dtype=torch.long), "id": torch.arange(4)},
                batch_size=[4],
            )
        )
        rb.add(TensorDict({"prompt": 0, "id": 4}, batch_size=[]))
        assert sorted(rb.sample()["id"].tolist()) == [3, 4]

    def test_strategy_reward(self):
        torch.manual_seed(0)
        rb = self._make_rb(
            PromptGroupSampler(
                samples_per_group=2, group_key="prompt", strategy="reward"
            ),
            batch_size=4,
        )
        rb.extend(
            TensorDict(
                {
                    "prompt": torch.tensor([0, 0, 0, 1, 1, 1]),
                    "next": TensorDict(
                        {"reward": torch.tensor([1.0, 2.0, 3.0, 9.0, 8.0, 7.0])},
                        batch_size=[6],
                    ),
                },
                batch_size=[6],
            )
        )
        rewards = rb.sample()["next", "reward"].tolist()
        assert 1.0 not in rewards
        assert 7.0 not in rewards

    def test_strategy_variance(self):
        rb = self._make_rb(
            PromptGroupSampler(num_groups=1, group_key="prompt", strategy="variance"),
            batch_size=2,
        )
        rb.extend(
            TensorDict(
                {
                    "prompt": torch.zeros(4, dtype=torch.long),
                    "next": TensorDict(
                        {"reward": torch.tensor([0.0, 0.0, 1.0, 1.0])},
                        batch_size=[4],
                    ),
                },
                batch_size=[4],
            )
        )
        assert sorted(rb.sample()["next", "reward"].tolist()) == [0.0, 1.0]

    def test_strategy_variance_breaks_ties_by_reward(self):
        rb = self._make_rb(
            PromptGroupSampler(num_groups=1, group_key="prompt", strategy="variance"),
            batch_size=3,
        )
        rb.extend(
            TensorDict(
                {
                    "prompt": torch.zeros(4, dtype=torch.long),
                    "next": TensorDict(
                        {"reward": torch.tensor([2.0, -7.0, 10.0, 1.0])},
                        batch_size=[4],
                    ),
                },
                batch_size=[4],
            )
        )
        assert sorted(rb.sample()["next", "reward"].tolist()) == [-7.0, 2.0, 10.0]

    def test_reward_strategy_requires_tensor_reward(self):
        torch.manual_seed(0)
        rb = self._make_rb(
            PromptGroupSampler(
                num_groups=1, group_key="prompt", strategy="reward", reward_key="r"
            ),
            batch_size=2,
        )
        rb.extend(
            TensorDict(
                {"prompt": torch.tensor([0, 0]), "r": NonTensorStack("x", "y")},
                batch_size=[2],
            )
        )
        with pytest.raises(TypeError, match="requires reward_key"):
            rb.sample()

    def test_cache_invalidation_on_extend(self):
        torch.manual_seed(0)
        rb = self._make_rb(
            PromptGroupSampler(num_groups=1, group_key="prompt"), batch_size=2
        )
        rb.extend(TensorDict({"prompt": torch.tensor([7, 7])}, batch_size=[2]))
        rb.sample()
        rb.extend(TensorDict({"prompt": torch.tensor([9, 9])}, batch_size=[2]))
        seen = set()
        for _ in range(20):
            seen.update(rb.sample()["prompt"].tolist())
        assert seen == {7, 9}

    def test_cache_hit_does_not_read_full_storage(self, monkeypatch):
        sampler = PromptGroupSampler(num_groups=1, group_key="prompt")
        rb = self._make_rb(sampler, batch_size=2)
        rb.extend(TensorDict({"prompt": torch.tensor([0, 0, 1, 1])}, batch_size=[4]))
        sampler.sample(rb._storage, 2)

        calls = []
        get = rb._storage.get

        def tracked_get(index):
            calls.append(index)
            return get(index)

        monkeypatch.setattr(rb._storage, "get", tracked_get)
        sampler.sample(rb._storage, 2)
        assert not calls

    def test_shared_storage_update_invalidates_cache(self):
        storage = LazyTensorStorage(6)
        reader = ReplayBuffer(
            storage=storage,
            sampler=PromptGroupSampler(num_groups=2, group_key="prompt"),
            batch_size=4,
        )
        writer = ReplayBuffer(
            storage=storage,
            sampler=PromptGroupSampler(num_groups=2, group_key="prompt"),
            batch_size=4,
        )
        writer.extend(
            TensorDict({"prompt": torch.tensor([0, 0, 0, 1, 1, 1])}, batch_size=[6])
        )
        reader.sample()
        writer.add(TensorDict({"prompt": 1}, batch_size=[]))

        _, counts = reader.sample()["prompt"].unique(return_counts=True)
        assert counts.tolist() == [2, 2]

    def test_load_state_dict_invalidates_cache(self):
        source = self._make_rb(
            PromptGroupSampler(num_groups=2, group_key="prompt"), batch_size=4
        )
        destination = self._make_rb(
            PromptGroupSampler(num_groups=2, group_key="prompt"), batch_size=4
        )
        source.extend(
            TensorDict({"prompt": torch.tensor([0, 1, 0, 1])}, batch_size=[4])
        )
        destination.extend(
            TensorDict({"prompt": torch.tensor([0, 0, 1, 1])}, batch_size=[4])
        )
        destination.sample()
        destination.load_state_dict(source.state_dict())

        _, counts = destination.sample()["prompt"].unique(return_counts=True)
        assert counts.tolist() == [2, 2]

    def test_plain_list_storage_raises(self):
        rb = ReplayBuffer(
            storage=ListStorage(4),
            sampler=PromptGroupSampler(num_groups=1, group_key="prompt"),
            batch_size=2,
        )
        rb.extend(TensorDict({"prompt": torch.tensor([0, 0, 1, 1])}, batch_size=[4]))
        with pytest.raises(TypeError, match="Plain ListStorage is not supported"):
            rb.sample()

    def test_small_group_warns_and_fills(self):
        torch.manual_seed(0)
        rb = self._make_rb(
            PromptGroupSampler(samples_per_group=4, group_key="prompt"), batch_size=4
        )
        rb.extend(TensorDict({"prompt": torch.tensor([3, 3])}, batch_size=[2]))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sample = rb.sample()
        assert sample.shape[0] == 4
        assert any("with replacement" in str(w.message) for w in caught)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"num_groups": 2, "samples_per_group": 2},
            {"num_groups": 2, "strategy": "bogus"},
            {"num_groups": 0},
            {"num_groups": -1},
            {"num_groups": True},
            {"num_groups": 1.5},
            {"samples_per_group": 0},
        ],
    )
    def test_construction_errors(self, kwargs):
        with pytest.raises((TypeError, ValueError)):
            PromptGroupSampler(**kwargs)

    def test_non_divisible_batch_raises(self):
        torch.manual_seed(0)
        rb = self._make_rb(
            PromptGroupSampler(num_groups=3, group_key="prompt"), batch_size=8
        )
        rb.extend(
            TensorDict({"prompt": torch.tensor([0, 0, 1, 1, 2, 2])}, batch_size=[6])
        )
        with pytest.raises(ValueError, match="divisible"):
            rb.sample()

    def test_ndim_gt_one_raises(self):
        torch.manual_seed(0)
        rb = ReplayBuffer(
            storage=LazyTensorStorage(100, ndim=2),
            sampler=PromptGroupSampler(num_groups=1, group_key="prompt"),
            batch_size=2,
        )
        rb.extend(
            TensorDict(
                {"prompt": torch.zeros(4, 5, dtype=torch.long)}, batch_size=[4, 5]
            )
        )
        with pytest.raises(NotImplementedError):
            rb.sample()

    def test_state_dict_and_pickle_drop_cache(self, tmp_path):
        sampler = PromptGroupSampler(num_groups=2, group_key="prompt")
        assert sampler.state_dict() == {}
        sampler.load_state_dict({})
        sampler.dumps(tmp_path)
        sampler.loads(tmp_path)
        sampler._group_index = {0: torch.tensor([0])}
        restored = pickle.loads(pickle.dumps(sampler))
        assert restored._group_index is None

    def test_recency_state_roundtrip(self, tmp_path):
        sampler = PromptGroupSampler(
            samples_per_group=2, group_key="prompt", strategy="recency"
        )
        rb = self._make_rb(sampler, batch_size=2, max_size=4)
        rb.extend(
            TensorDict(
                {"prompt": torch.zeros(4, dtype=torch.long), "id": torch.arange(4)},
                batch_size=[4],
            )
        )
        rb.add(TensorDict({"prompt": 0, "id": 4}, batch_size=[]))

        restored = PromptGroupSampler(
            samples_per_group=2, group_key="prompt", strategy="recency"
        )
        restored.load_state_dict(sampler.state_dict())
        index, _ = restored.sample(rb._storage, 2)
        assert sorted(rb._storage[index]["id"].tolist()) == [3, 4]

        sampler.dumps(tmp_path)
        restored.loads(tmp_path)
        index, _ = restored.sample(rb._storage, 2)
        assert sorted(rb._storage[index]["id"].tolist()) == [3, 4]

    def test_persistence_independence(self):
        torch.manual_seed(0)
        sampler = PromptGroupSampler(num_groups=1, group_key="prompt")
        source = sampler.state_dict()
        source["poisoned"] = True
        sampler.load_state_dict(sampler.state_dict())
        assert not hasattr(sampler, "poisoned")


def test_prioritized_slice_sampler_doc_example():
    sampler = PrioritizedSliceSampler(max_capacity=9, num_slices=3, alpha=0.7, beta=0.9)
    rb = TensorDictReplayBuffer(
        storage=LazyMemmapStorage(9), sampler=sampler, batch_size=6
    )
    data = TensorDict(
        {
            "observation": torch.randn(9, 16),
            "action": torch.randn(9, 1),
            "episode": torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=torch.long),
            "steps": torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=torch.long),
            ("next", "observation"): torch.randn(9, 16),
            ("next", "reward"): torch.randn(9, 1),
            ("next", "done"): torch.tensor(
                [0, 0, 1, 0, 0, 1, 0, 0, 1], dtype=torch.bool
            ).unsqueeze(1),
        },
        batch_size=[9],
    )
    rb.extend(data)
    sample, info = rb.sample(return_info=True)
    # print("episode", sample["episode"].tolist())
    # print("steps", sample["steps"].tolist())
    # print("weight", info["priority_weight"].tolist())

    priority = torch.tensor([0, 3, 3, 0, 0, 0, 1, 1, 1])
    rb.update_priority(torch.arange(0, 9, 1), priority=priority)
    sample, info = rb.sample(return_info=True)
    # print("episode", sample["episode"].tolist())
    # print("steps", sample["steps"].tolist())
    # print("weight", info["priority_weight"].tolist())


@pytest.mark.parametrize("strict_length", [True, False])
def test_prioritized_slice_sampler_slice_len_one(strict_length):
    """With ``slice_len=1`` every transition, including an episode's last step, is a valid start."""
    torch.manual_seed(0)
    step = torch.arange(4).repeat(2)
    data = TensorDict(
        {
            "episode": torch.arange(2).repeat_interleave(4),
            "step": step,
            ("next", "done"): (step == 3).unsqueeze(-1),
        },
        [8],
    )
    rb = TensorDictReplayBuffer(
        storage=LazyTensorStorage(8),
        sampler=PrioritizedSliceSampler(
            max_capacity=8,
            alpha=1.0,
            beta=1.0,
            slice_len=1,
            traj_key="episode",
            strict_length=strict_length,
        ),
        batch_size=8,
    )
    index = rb.extend(data)
    priority = torch.zeros(8)
    priority[3] = 1.0
    rb.update_priority(index, priority)
    sample = rb.sample()
    assert sample["episode"].tolist() == [0] * 8
    assert sample["step"].tolist() == [3] * 8


@pytest.mark.parametrize("device", get_default_devices())
def test_prioritized_slice_sampler_episodes(device):
    num_slices = 10
    batch_size = 20

    episode = torch.zeros(100, dtype=torch.int, device=device)
    episode[:30] = 1
    episode[30:55] = 2
    episode[55:70] = 3
    episode[70:] = 4
    steps = torch.cat(
        [torch.arange(30), torch.arange(25), torch.arange(15), torch.arange(30)], 0
    )
    done = torch.zeros(100, 1, dtype=torch.bool)
    done[torch.tensor([29, 54, 69])] = 1

    data = TensorDict(
        {
            "observation": torch.randn(100, 16),
            "action": torch.randn(100, 4),
            "episode": episode,
            "steps": steps,
            ("next", "observation"): torch.randn(100, 16),
            ("next", "reward"): torch.randn(100, 1),
            ("next", "done"): done,
        },
        batch_size=[100],
        device=device,
    )

    num_steps = data.shape[0]
    sampler = PrioritizedSliceSampler(
        max_capacity=num_steps,
        alpha=0.7,
        beta=0.9,
        num_slices=num_slices,
    )

    rb = TensorDictReplayBuffer(
        storage=LazyMemmapStorage(100),
        sampler=sampler,
        batch_size=batch_size,
    )
    rb.extend(data)

    episodes = []
    for _ in range(10):
        sample = rb.sample()
        episodes.append(sample["episode"])
    assert {1, 2, 3, 4} == set(
        torch.cat(episodes).cpu().tolist()
    ), "all episodes are expected to be sampled at least once"

    index = torch.arange(0, num_steps, 1)
    new_priorities = torch.cat(
        [torch.ones(30), torch.zeros(25), torch.ones(15), torch.zeros(30)], 0
    )
    sampler.update_priority(index, new_priorities)

    episodes = []
    for _ in range(10):
        sample = rb.sample()
        episodes.append(sample["episode"])
    sampled_episodes = torch.cat(episodes).cpu()
    assert {1, 3}.issubset(set(sampled_episodes.tolist()))
    # Epsilon gives zero-priority episodes a small but nonzero probability.
    preferred = (sampled_episodes == 1) | (sampled_episodes == 3)
    assert preferred.float().mean() > 0.95


@pytest.mark.parametrize("as_tensor", [False, True])
def test_parameter_scheduler_state_dict(as_tensor, tmp_path):
    beta = torch.tensor(0.5) if as_tensor else 0.5
    rb = TensorDictPrioritizedReplayBuffer(
        alpha=0.6, beta=beta, storage=ListStorage(max_size=10)
    )
    scheduler = StepScheduler(
        rb, param_name="beta", gamma=0.1, mode="additive", max_value=1.0
    )
    scheduler.step()
    scheduler.step()
    # used to fail with "cannot pickle 'module' object" because of the backend entry
    torch.save(scheduler.state_dict(), tmp_path / "scheduler.pt")
    rb2 = TensorDictPrioritizedReplayBuffer(
        alpha=0.6, beta=beta, storage=ListStorage(max_size=10)
    )
    scheduler2 = StepScheduler(
        rb2, param_name="beta", gamma=0.1, mode="additive", max_value=1.0
    )
    scheduler2.load_state_dict(
        torch.load(tmp_path / "scheduler.pt", weights_only=False)
    )
    assert scheduler2._step_cnt == 2
    assert scheduler2.backend is (torch if as_tensor else np)


@pytest.mark.parametrize("alpha", [0.6, torch.tensor(1.0)])
@pytest.mark.parametrize("beta", [0.7, torch.tensor(0.1)])
@pytest.mark.parametrize("gamma", [0.1])
@pytest.mark.parametrize("total_steps", [200])
@pytest.mark.parametrize("n_annealing_steps", [100])
@pytest.mark.parametrize("anneal_every_n", [10, 159])
@pytest.mark.parametrize("alpha_min", [0, 0.2])
@pytest.mark.parametrize("beta_max", [1, 1.4])
def test_prioritized_parameter_scheduler(
    alpha,
    beta,
    gamma,
    total_steps,
    n_annealing_steps,
    anneal_every_n,
    alpha_min,
    beta_max,
):
    rb = TensorDictPrioritizedReplayBuffer(
        alpha=alpha, beta=beta, storage=ListStorage(max_size=1000)
    )
    data = TensorDict({"data": torch.randn(1000, 5)}, batch_size=1000)
    rb.extend(data)
    alpha_scheduler = LinearScheduler(
        rb, param_name="alpha", final_value=alpha_min, num_steps=n_annealing_steps
    )
    beta_scheduler = StepScheduler(
        rb,
        param_name="beta",
        gamma=gamma,
        n_steps=anneal_every_n,
        max_value=beta_max,
        mode="additive",
    )

    scheduler = SchedulerList(schedulers=(alpha_scheduler, beta_scheduler))

    alpha = alpha if torch.is_tensor(alpha) else torch.tensor(alpha)
    alpha_min = torch.tensor(alpha_min)
    expected_alpha_vals = torch.linspace(alpha, alpha_min, n_annealing_steps + 1)
    expected_alpha_vals = torch.nn.functional.pad(
        expected_alpha_vals, (0, total_steps - n_annealing_steps), value=alpha_min
    )

    expected_beta_vals = [beta]
    annealing_steps = total_steps // anneal_every_n
    gammas = torch.arange(0, annealing_steps + 1, dtype=torch.float32) * gamma
    expected_beta_vals = (
        (beta + gammas).repeat_interleave(anneal_every_n).clip(None, beta_max)
    )
    for i in range(total_steps):
        curr_alpha = rb.sampler.alpha
        torch.testing.assert_close(
            (
                curr_alpha
                if torch.is_tensor(curr_alpha)
                else torch.tensor(curr_alpha).float()
            ),
            expected_alpha_vals[i],
            msg=f"expected {expected_alpha_vals[i]}, got {curr_alpha}",
        )
        curr_beta = rb.sampler.beta
        torch.testing.assert_close(
            (
                curr_beta
                if torch.is_tensor(curr_beta)
                else torch.tensor(curr_beta).float()
            ),
            expected_beta_vals[i],
            msg=f"expected {expected_beta_vals[i]}, got {curr_beta}",
        )
        rb.sample(20)
        scheduler.step()


@pytest.mark.parametrize("as_tensor", [False, True])
@pytest.mark.parametrize(
    "param_name,init_value,gamma,bound,expected",
    [
        ("alpha", 0.5, -0.2, "min_value", [0.3, 0.1, 0.0, 0.0]),
        ("beta", 0.0, 0.2, "max_value", [0.0, 0.0, 0.0, 0.0]),
    ],
)
def test_parameter_scheduler_zero_bound(
    as_tensor, param_name, init_value, gamma, bound, expected
):
    # A bound of 0 must clip the parameter and not be mistaken for the None default
    if as_tensor:
        init_value = torch.tensor(init_value)
    rb = TensorDictPrioritizedReplayBuffer(
        alpha=init_value, beta=init_value, storage=ListStorage(max_size=10)
    )
    scheduler = StepScheduler(
        rb, param_name=param_name, gamma=gamma, mode="additive", **{bound: 0}
    )
    for expected_value in expected:
        scheduler.step()
        value = getattr(rb.sampler, param_name)
        assert torch.is_tensor(value) == as_tensor
        torch.testing.assert_close(
            torch.as_tensor(value).float(), torch.tensor(expected_value)
        )


# For each layout: the indices that cannot start a slice of length 4, keyed by
# span, as (strict_length=True, strict_length=False). The indices are those of
# the flattened storage with time laid out first, one column after the other.
_EXCLUDED_STARTS = {
    # one column, trajectory lengths [1, 3, 9, 2, 5]
    "not_full": {
        False: (
            [0, 1, 2, 3, 10, 11, 12, 13, 14, 17, 18, 19],
            [2, 3, 10, 11, 12, 14, 17, 18, 19],
        ),
        True: ([0, 3, 12, 14, 19], [3, 12, 14, 19]),
        (0, 1): ([0, 2, 3, 11, 12, 13, 14, 18, 19], [2, 3, 11, 12, 14, 18, 19]),
        (0, 3): ([], []),
    },
    # one column, wrapped: trajectories at [8, 9, 0, 1, 2], [3] and [4, 5, 6, 7]
    "full": {
        False: ([0, 1, 2, 3, 5, 6, 7], [0, 1, 2, 5, 6, 7]),
        True: ([2, 3, 7], [2, 7]),
        (0, 1): ([1, 2, 3, 6, 7], [1, 2, 6, 7]),
        (0, 3): ([], []),
    },
    # two columns, wrapped: column 0 as above, column 1 (indices 10 to 19)
    # holds trajectories at [6, 7, 8, 9, 0, 1, 2] and [3, 4, 5]
    "full_ndim2": {
        False: (
            [0, 1, 2, 3, 5, 6, 7, 10, 11, 12, 13, 14, 15],
            [0, 1, 2, 5, 6, 7, 10, 11, 12, 14, 15],
        ),
        True: ([2, 3, 7, 12, 15], [2, 7, 12, 15]),
        (0, 1): ([1, 2, 3, 6, 7, 11, 12, 14, 15], [1, 2, 6, 7, 11, 12, 14, 15]),
        (0, 3): ([], []),
    },
}


@pytest.mark.parametrize("strict_length", [True, False])
@pytest.mark.parametrize("span", [False, True, (0, 1), (0, 3)])
@pytest.mark.parametrize("layout", ["not_full", "full", "full_ndim2"])
def test_prioritized_slice_sampler_excluded_starts_uneven_lengths(
    layout, span, strict_length
):
    if layout == "not_full":
        capacity, ndim = 24, 1
        episode = torch.tensor([0] + [1] * 3 + [2] * 9 + [3] * 2 + [4] * 5)
    elif layout == "full":
        capacity, ndim = 10, 1
        episode = torch.tensor([0] * 4 + [1] * 4 + [2] * 5)
    else:
        capacity, ndim = 20, 2
        episode = torch.tensor(
            [[0] * 4 + [1] * 4 + [2] * 5, [10] * 6 + [11] * 7]
        ).T  # [time, column]
    sampler = PrioritizedSliceSampler(
        max_capacity=capacity,
        alpha=0.7,
        beta=0.5,
        slice_len=4,
        traj_key="episode",
        strict_length=strict_length,
        span=span,
    )
    rb = TensorDictReplayBuffer(
        storage=LazyTensorStorage(capacity, ndim=ndim),
        sampler=sampler,
        batch_size=4,
        dim_extend=0,  # time is the first dim of the data
    )
    data = TensorDict({"episode": episode}, episode.shape)
    # two writes, so that the second one wraps around when the buffer is full
    rb.extend(data[:10])
    rb.extend(data[10:])
    assert rb.storage._is_full == (layout != "not_full")
    start_idx, _, traj_lengths = sampler._get_stop_and_length(rb.storage)

    excluded = sampler._preceding_stop_idx(
        rb.storage, traj_lengths, sampler.slice_len, start_idx
    )
    assert excluded.tolist() == _EXCLUDED_STARTS[layout][span][not strict_length]


class TestFindStartStopTraj:
    """Tests for the shared trajectory-boundary recovery utility.

    ``find_start_stop_traj`` is the module-level extraction of
    ``SliceSampler._find_start_stop_traj``; these tests pin down its contract
    (wraparound, cursor-as-implicit-truncation, time-first layout) and its
    equivalence with the sampler's method.
    """

    def test_end_flags_wraparound_cursor(self):
        # Full circular storage, ends at rows 2 and 7, write cursor at row 4:
        # the trajectory starting at row 8 spans the wrap point down to row 2.
        end = torch.zeros(10, dtype=torch.bool)
        end[2] = end[7] = True
        start, stop, lengths = find_start_stop_traj(end=end, at_capacity=True, cursor=4)
        assert start.squeeze(-1).tolist() == [8, 3, 5]
        assert stop.squeeze(-1).tolist() == [2, 4, 7]
        assert lengths.tolist() == [5, 2, 3]

    @pytest.mark.parametrize("cursor_type", ["int", "tensor", "scalar_tensor", "range"])
    def test_cursor_types(self, cursor_type):
        end = torch.zeros(10, dtype=torch.bool)
        end[2] = end[7] = True
        cursor = {
            "int": 4,
            "tensor": torch.tensor([2, 3, 4]),
            "scalar_tensor": torch.tensor(4),
            "range": range(2, 5),
        }[cursor_type]
        start, stop, lengths = find_start_stop_traj(
            end=end, at_capacity=True, cursor=cursor
        )
        assert stop.squeeze(-1).tolist() == [2, 4, 7]

    @pytest.mark.parametrize(
        "cursor",
        [torch.tensor([], dtype=torch.long), range(0)],
        ids=["tensor", "range"],
    )
    def test_empty_cursor_raises(self, cursor):
        end = torch.zeros(10, dtype=torch.bool)
        end[2] = True
        with pytest.raises(RuntimeError, match="cursor must not be"):
            find_start_stop_traj(end=end, at_capacity=True, cursor=cursor)

    @pytest.mark.parametrize("at_capacity", [True, False])
    def test_single_step_trajectory(self, at_capacity):
        # A T=1 input holds exactly one (single-step) trajectory.
        trajectory = torch.tensor([3])
        start, stop, lengths = find_start_stop_traj(
            trajectory=trajectory, at_capacity=at_capacity
        )
        assert start.squeeze(-1).tolist() == [0]
        assert stop.squeeze(-1).tolist() == [0]
        assert lengths.tolist() == [1]
        end = torch.zeros(1, dtype=torch.bool)
        start, stop, lengths = find_start_stop_traj(end=end, at_capacity=at_capacity)
        assert start.squeeze(-1).tolist() == [0]
        assert stop.squeeze(-1).tolist() == [0]
        assert lengths.tolist() == [1]

    def test_empty_input_raises(self):
        with pytest.raises(RuntimeError, match="empty"):
            find_start_stop_traj(
                trajectory=torch.zeros(0, dtype=torch.long), at_capacity=False
            )
        with pytest.raises(RuntimeError, match="empty"):
            find_start_stop_traj(end=torch.zeros(0, dtype=torch.bool), at_capacity=True)

    def test_trajectory_ids_match_end_flags(self):
        # The same boundaries expressed as trajectory ids: id changes at
        # rows 2->3, 4->5 and 7->8; ids wrap seamlessly at the storage edge.
        trajectory = torch.tensor([5, 5, 5, 0, 0, 1, 1, 1, 5, 5])
        start, stop, lengths = find_start_stop_traj(
            trajectory=trajectory, at_capacity=True
        )
        assert start.squeeze(-1).tolist() == [8, 3, 5]
        assert stop.squeeze(-1).tolist() == [2, 4, 7]
        assert lengths.tolist() == [5, 2, 3]

    def test_not_at_capacity_forces_last_end(self):
        # When the storage is not full, the last valid element is always an
        # end (the write head is an implicit truncation) and the input is not
        # mutated.
        end = torch.zeros(6, dtype=torch.bool)
        end[2] = True
        start, stop, lengths = find_start_stop_traj(end=end, at_capacity=False)
        assert start.squeeze(-1).tolist() == [0, 3]
        assert stop.squeeze(-1).tolist() == [2, 5]
        assert lengths.tolist() == [3, 3]
        assert not end[5], "input end flags must not be mutated"

    def test_at_capacity_no_end_flag(self):
        # A full storage without any end flag holds a single trajectory that
        # is forced to end at the last row.
        end = torch.zeros(4, dtype=torch.bool)
        start, stop, lengths = find_start_stop_traj(end=end, at_capacity=True)
        assert start.squeeze(-1).tolist() == [0]
        assert stop.squeeze(-1).tolist() == [3]
        assert lengths.tolist() == [4]

    def test_multidim_time_first(self):
        # [T, B] layout: time along dim 0, one column per batch element.
        # Boundary rows are [time_idx, batch_idx], grouped by batch.
        trajectory = torch.tensor(
            [
                [0, 3],
                [0, 3],
                [1, 3],
                [1, 4],
                [1, 4],
            ]
        )
        start, stop, lengths = find_start_stop_traj(
            trajectory=trajectory, at_capacity=False
        )
        assert start.tolist() == [[0, 0], [2, 0], [0, 1], [3, 1]]
        assert stop.tolist() == [[1, 0], [4, 0], [2, 1], [4, 1]]
        assert lengths.tolist() == [2, 3, 3, 2]

    def test_exclusive_args(self):
        end = torch.zeros(4, dtype=torch.bool)
        trajectory = torch.zeros(4)
        with pytest.raises(TypeError, match="Exactly one"):
            find_start_stop_traj(at_capacity=True)
        with pytest.raises(TypeError, match="Exactly one"):
            find_start_stop_traj(trajectory=trajectory, end=end, at_capacity=True)

    @pytest.mark.parametrize("use_traj", [True, False])
    @pytest.mark.parametrize("at_capacity", [True, False])
    def test_matches_slice_sampler(self, use_traj, at_capacity):
        # SliceSampler._find_start_stop_traj must behave exactly like the
        # module-level function it delegates to.
        torch.manual_seed(0)
        trajectory = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 2, 0])
        end = torch.zeros(10, dtype=torch.bool)
        end[[2, 4, 8]] = True
        sampler = SliceSampler(num_slices=2)
        if use_traj:
            kwargs = {"trajectory": trajectory}
        else:
            kwargs = {"end": end}
        expected = find_start_stop_traj(at_capacity=at_capacity, **kwargs)
        result = sampler._find_start_stop_traj(at_capacity=at_capacity, **kwargs)
        for r, e in zip(result, expected):
            assert (r == e).all()

    def test_boundary_index_anchor_distances(self):
        end = torch.zeros(10, dtype=torch.bool)
        end[2] = end[7] = True
        boundary = _ReplayBoundaryIndex(end=end, at_capacity=True, cursor=4)
        distance_from_start, distance_to_stop = boundary.distances(
            torch.tensor([9, 3, 6])
        )
        assert distance_from_start.tolist() == [1, 0, 1]
        assert distance_to_stop.tolist() == [3, 1, 1]
        start, stop, lengths = boundary.boundaries()
        assert start.squeeze(-1).tolist() == [8, 3, 5]
        assert stop.squeeze(-1).tolist() == [2, 4, 7]
        assert lengths.tolist() == [5, 2, 3]

    def test_boundary_index_cache_and_storage_invalidation(self):
        storage = LazyTensorStorage(10)
        rb = TensorDictReplayBuffer(storage=storage, dim_extend=0)
        done = torch.zeros(10, dtype=torch.bool)
        done[[4, 9]] = True
        rb.extend(TensorDict({"done": done}, [10]))

        def make_boundary():
            return _ReplayBoundaryIndex(
                end=storage[:]["done"],
                at_capacity=storage._is_full,
                cursor=storage._last_cursor_index,
                storage=storage,
                source=("end", "done"),
                cache_values=True,
            )

        first = make_boundary().boundaries()
        second = make_boundary().boundaries()
        assert first[0].data_ptr() == second[0].data_ptr()

        updated = storage.get(4).clone()
        updated["done"] = False
        storage.set(4, updated, set_cursor=False)
        third = make_boundary().boundaries()
        assert third[0].data_ptr() != first[0].data_ptr()
        assert third[1].squeeze(-1).tolist() == [9]

    def test_slice_sampler_cache_uses_storage_revision(self):
        storage = LazyTensorStorage(10)
        sampler = SliceSampler(slice_len=2, end_key="done", cache_values=True)
        rb = TensorDictReplayBuffer(storage=storage, sampler=sampler)
        done = torch.zeros(10, dtype=torch.bool)
        done[[4, 9]] = True
        rb.extend(TensorDict({"done": done}, [10]))

        first = sampler._get_stop_and_length(storage)
        second = sampler._get_stop_and_length(storage)
        assert first[0].data_ptr() == second[0].data_ptr()

        updated = storage.get(4).clone()
        updated["done"] = False
        storage.set(4, updated, set_cursor=False)
        third = sampler._get_stop_and_length(storage)
        assert third[0].data_ptr() != first[0].data_ptr()
        assert third[1].squeeze(-1).tolist() == [9]

    def test_boundary_distance_kernel_fullgraph(self):
        start = torch.tensor([8, 3, 5])
        stop = torch.tensor([2, 4, 7])
        anchor = torch.tensor([9, 3, 6])
        compiled = torch.compile(
            _boundary_distances_1d, backend="eager", fullgraph=True
        )
        eager = _boundary_distances_1d(anchor, start, stop, 10)
        result = compiled(anchor, start, stop, 10)
        torch.testing.assert_close(result, eager)

    def test_multidimensional_boundary_index_and_fullgraph(self):
        storage = LazyTensorStorage(10, ndim=2)
        rb = TensorDictReplayBuffer(storage=storage, dim_extend=0)
        done = torch.zeros(5, 2, 1, dtype=torch.bool)
        done[1, 0] = done[2, 1] = True
        done[4] = True
        rb.extend(TensorDict({("next", "done"): done}, [5, 2]))
        boundary = _ReplayBoundaryIndex(
            end=done.squeeze(-1),
            at_capacity=True,
            cursor=storage._last_cursor_index,
            storage=storage,
            source=("end", ("next", "done")),
            cache_values=True,
        )
        anchor = torch.tensor([[0, 0], [4, 0], [1, 1], [4, 1]])
        distance_from_start, distance_to_stop = boundary.distances(anchor)
        assert distance_from_start.tolist() == [0, 2, 1, 1]
        assert distance_to_stop.tolist() == [1, 0, 1, 0]

        start, stop, _ = boundary.boundaries()
        search = _make_boundary_search_nd(start, stop, tuple(storage.shape))
        compiled = torch.compile(
            _boundary_distances_nd, backend="eager", fullgraph=True
        )
        eager = _boundary_distances_nd(anchor, start, stop, *search, 5)
        result = compiled(anchor, start, stop, *search, 5)
        torch.testing.assert_close(result, eager)

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_device_kwarg(self):
        # The computation device is a scratch device: results come back on
        # the input's device.
        end = torch.zeros(10, dtype=torch.bool)
        end[[2, 7]] = True
        ref = find_start_stop_traj(end=end, at_capacity=True, cursor=4)
        out = find_start_stop_traj(
            end=end, at_capacity=True, cursor=4, device=torch.device("cuda:0")
        )
        for r, o in zip(ref, out):
            assert o.device == end.device
            assert (r == o).all()

    def test_default_done_keys_constant(self):
        assert DEFAULT_DONE_KEYS == ("done", "truncated", "terminated")
        # TED2Flat consumes the shared constant as its default.
        assert TED2Flat().done_keys == set(DEFAULT_DONE_KEYS)

    def test_subclass_end_to_start_stop_override(self):
        # SliceSampler._find_start_stop_traj dispatches through
        # self._end_to_start_stop so that subclasses overriding it keep
        # affecting boundary recovery.
        calls = []

        class MySampler(SliceSampler):
            def _end_to_start_stop(self, end, length):
                calls.append(length)
                return super()._end_to_start_stop(end, length)

        sampler = MySampler(num_slices=2)
        trajectory = torch.tensor([0, 0, 1, 1, 1])
        sampler._find_start_stop_traj(trajectory=trajectory, at_capacity=False)
        assert calls == [5]

    def test_end_keys_union(self):
        # Boundaries marked only by `truncated`: a single default end_key
        # (("next", "done")) misses them, the end_keys union recovers them.
        truncated = torch.zeros(10, 1, dtype=torch.bool)
        truncated[4] = truncated[9] = True
        td = TensorDict(
            {
                "obs": torch.arange(10),
                ("next", "done"): torch.zeros(10, 1, dtype=torch.bool),
                ("next", "truncated"): truncated,
            },
            [10],
        )
        end_keys = [("next", key) for key in DEFAULT_DONE_KEYS]

        rb = ReplayBuffer(
            storage=LazyTensorStorage(20),
            sampler=SliceSampler(slice_len=2, end_keys=end_keys),
        )
        rb.extend(td)
        start, stop, lengths = rb._sampler._get_stop_and_length(rb._storage)
        assert stop.squeeze(-1).tolist() == [4, 9]
        assert lengths.tolist() == [5, 5]

        # slices never cross the truncated boundary at index 4
        for _ in range(20):
            sample = rb.sample(4)
            obs = sample["obs"].view(-1, 2)
            assert (obs[:, 1] == obs[:, 0] + 1).all()
            assert (obs[:, 0] != 4).all()

        # the documented hazard: with the default single end_key the two
        # trajectories are silently merged
        rb_single = ReplayBuffer(
            storage=LazyTensorStorage(20),
            sampler=SliceSampler(slice_len=2),
        )
        rb_single.extend(td)
        _, stop_single, _ = rb_single._sampler._get_stop_and_length(rb_single._storage)
        assert stop_single.squeeze(-1).tolist() == [9]

    def test_end_keys_exclusive_with_end_key(self):
        with pytest.raises(RuntimeError, match="exclusive"):
            SliceSampler(
                slice_len=2,
                end_key=("next", "done"),
                end_keys=[("next", "done"), ("next", "truncated")],
            )

    def test_end_keys_all_missing_falls_back(self):
        # None of the end_keys present, but trajectory ids are: the sampler
        # falls back to trajectory-id-based recovery.
        td = TensorDict(
            {
                "obs": torch.arange(10),
                "episode": torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),
            },
            [10],
        )
        rb = ReplayBuffer(
            storage=LazyTensorStorage(20),
            sampler=SliceSampler(
                slice_len=2, end_keys=[("next", "done"), ("next", "truncated")]
            ),
        )
        rb.extend(td)
        start, stop, lengths = rb._sampler._get_stop_and_length(rb._storage)
        assert stop.squeeze(-1).tolist() == [4, 9]


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
