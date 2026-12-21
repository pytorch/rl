# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import argparse
import functools
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch
from tensordict import TensorDict
from torch.utils.data import DataLoader
from torchrl.data import (
    LazyMemmapStorage,
    LazyStackStorage,
    LazyTensorStorage,
    ListStorage,
    RateLimitedReplayBuffer,
    ReplayBuffer,
    ReplayBufferEnsemble,
    tensordict_collate,
    TensorDictPrioritizedReplayBuffer,
    TensorDictReplayBuffer,
    TensorDictRoundRobinWriter,
)
from torchrl.data.datasets.openx import OpenXExperienceReplay
from torchrl.data.replay_buffers import (
    PrioritizedSampler,
    PrioritizedSliceSampler,
    PromptGroupSampler,
    RandomSampler,
    RoundRobinWriter,
    SamplerWithoutReplacement,
    Sequence,
    SliceSampler,
    StreamingSliceSampler,
)
from torchrl.data.replay_buffers.utils import _boundary_distances_1d
from torchrl.envs.transforms import ActionChunkTransform, CatFrames
from torchrl.modules.llm import TorchRLBufferDataset

_TensorDictPrioritizedReplayBuffer = functools.partial(
    TensorDictPrioritizedReplayBuffer, alpha=1, beta=0.9
)
# preserve the name of the class even after partial
_TensorDictPrioritizedReplayBuffer.__name__ = TensorDictPrioritizedReplayBuffer.__name__


class create_rb:
    def __init__(self, rb, storage, sampler, populated, size=1_000_000):
        self.storage = storage
        self.rb = rb
        self.sampler = sampler
        self.populated = populated
        self.size = size

    def __call__(self):

        kwargs = {"batch_size": 256}
        if self.sampler is not None:
            kwargs["sampler"] = self.sampler()
        if self.storage is not None:
            kwargs["storage"] = self.storage(self.size)

        rb = self.rb(**kwargs)
        data = TensorDict(
            {
                "a": torch.zeros(self.size, 5),
                ("b", "c"): torch.zeros(self.size, 3, 32, 32, dtype=torch.uint8),
            },
            batch_size=[self.size],
        )
        if "sampler" in kwargs and isinstance(kwargs["sampler"], SliceSampler):
            data["traj"] = torch.arange(self.size) // 123
        if self.populated:
            rb.extend(data)
            return ((rb,), {})
        else:
            return ((rb, data), {})


def populate(rb, td):
    rb.extend(td)


def sample(rb):
    rb.sample()


@pytest.mark.parametrize("readers", [1, 4])
@pytest.mark.parametrize("download", [False, True], ids=["offline", "reuse-cache"])
def test_openx_cached_readers(benchmark, tmp_path, readers, download):
    TensorDict({"observation": torch.arange(512)}, [512]).memmap(tmp_path / "fixture")
    barrier = Barrier(readers)

    def open_cache():
        barrier.wait()
        return OpenXExperienceReplay(
            "fixture", root=tmp_path, streaming=False, download=download
        )

    with ThreadPoolExecutor(max_workers=readers) as workers:

        def open_all():
            pending = [workers.submit(open_cache) for _ in range(readers)]
            return [future.result() for future in pending]

        benchmark(open_all)


@pytest.mark.parametrize("operation", ["write", "sample"])
def test_routed_streaming_replay_buffer(benchmark, operation):
    num_streams = 8
    time = 32
    slice_len = 4
    members = [
        TensorDictReplayBuffer(
            storage=LazyTensorStorage(1_024),
            sampler=StreamingSliceSampler(slice_len=slice_len),
            writer=TensorDictRoundRobinWriter(track_generations=True),
        )
        for _ in range(num_streams)
    ]
    rb = ReplayBufferEnsemble(
        *members,
        routing_dim=1,
        p="sampleable",
        num_buffer_sampled=64,
        batch_size=64 * slice_len,
    )
    data = TensorDict(
        {
            "observation": torch.randn(time, num_streams, 32),
            ("next", "done"): torch.zeros(time, num_streams, 1, dtype=torch.bool),
        },
        [time, num_streams],
    )

    def prepare_write():
        rb.empty()
        return (data,), {}

    def prepare_sample():
        rb.empty()
        rb.extend(data)
        return (rb,), {}

    if operation == "write":
        benchmark.pedantic(rb.extend, setup=prepare_write, rounds=50)
    else:
        benchmark.pedantic(sample, setup=prepare_sample, rounds=50)


_MIXED_CAPACITY = 100_000
_MIXED_FRAMES = 1_000
_MIXED_BATCH = 256


def _mixed_source_members(device, samplers):
    members = []
    for kind in samplers.split("_"):
        sampler = (
            PrioritizedSampler(_MIXED_CAPACITY, alpha=0.6, beta=0.4)
            if kind == "per"
            else None
        )
        members.append(
            TensorDictReplayBuffer(
                storage=LazyTensorStorage(_MIXED_CAPACITY, device=device),
                sampler=sampler,
                writer=TensorDictRoundRobinWriter(track_generations=True),
            )
        )
    return members


def _mixed_source_batch(device, generator, shared):
    intervention = torch.rand(_MIXED_FRAMES, generator=generator) < shared
    return TensorDict(
        {
            "observation": torch.randn(_MIXED_FRAMES, 32, generator=generator),
            "action": torch.randn(_MIXED_FRAMES, 7, generator=generator),
            ("next", "reward"): torch.zeros(_MIXED_FRAMES, 1),
            "intervention": intervention.unsqueeze(-1),
            "route": torch.stack([intervention, torch.ones_like(intervention)], -1),
        },
        [_MIXED_FRAMES],
    ).to(device)


@pytest.mark.parametrize("implementation", ["ensemble", "hand_wired"])
@pytest.mark.parametrize("operation", ["extend", "sample", "update_priority"])
@pytest.mark.parametrize("samplers", ["per_uniform", "per_per", "uniform_uniform"])
@pytest.mark.parametrize("shared", [0.1, 1.0])
def test_mixed_source_replay_buffer(
    benchmark, shared, samplers, operation, implementation
):
    """HIL-SERL-style replay: a demo member and an online member, 50/50 batches.

    ``shared`` is the share of written rows routed to both members, as
    interventions are. ``ensemble`` uses one ``ReplayBufferEnsemble`` with mask
    routing and exact fractions; ``hand_wired`` does the same work with two
    buffers: the same writes, returning the write generation of every copy; a
    50/50 batch carrying each row's member, index and write generation (what
    routed write-back needs); and priority updates sent to the prioritized
    members.
    """
    if operation == "update_priority" and samplers == "uniform_uniform":
        pytest.skip("no prioritized member to update")
    device = _replay_boundary_device()
    generator = torch.Generator().manual_seed(0)
    members = _mixed_source_members(device, samplers)
    data = _mixed_source_batch(device, generator, shared)
    half = _MIXED_BATCH // 2
    if implementation == "ensemble":
        rb = ReplayBufferEnsemble(
            *members,
            routing_key="route",
            routing_mode="mask",
            fractions=[0.5, 0.5],
            batch_size=_MIXED_BATCH,
        )

        def write():
            rb.extend(data)

        def draw():
            return rb.sample()

        def update(batch):
            rb.update_tensordict_priority(batch)

    else:
        demo, online = members
        prioritized = [
            isinstance(member.sampler, PrioritizedSampler) for member in members
        ]

        def write():
            online_index = online.extend(data)
            demo_index = demo.extend(data[data["intervention"].squeeze(-1)])
            return (
                online.writer.generations_of(online_index),
                demo.writer.generations_of(demo_index),
            )

        def draw():
            parts = []
            for member_id, member in enumerate(members):
                batch = member.sample(half)
                local = batch.get("index")
                batch = batch.exclude("index")
                batch.set(
                    "index",
                    TensorDict(
                        {
                            "buffer_ids": torch.full_like(local, member_id),
                            "index": local,
                        },
                        [half],
                    ),
                )
                batch.set("index_generation", member.writer.generations_of(local))
                if "priority_weight" not in batch.keys():
                    batch.set("priority_weight", torch.ones(half, device=device))
                parts.append(batch)
            return torch.cat(parts)

        def update(batch):
            for member_id, member in enumerate(members):
                if not prioritized[member_id]:
                    continue
                part = batch[member_id * half : (member_id + 1) * half]
                part = part.exclude("index").set("index", part.get(("index", "index")))
                member.update_tensordict_priority(part)

    for _ in range(20):
        write()
    if operation == "extend":
        benchmark(write)
    elif operation == "sample":
        benchmark(draw)
    else:
        batch = draw()
        batch.set("td_error", torch.rand(_MIXED_BATCH, device=device))
        benchmark(update, batch)


def _replay_boundary_device():
    device = os.getenv("TORCHRL_BENCHMARK_DEVICE")
    if device == "GPU":
        if not torch.cuda.is_available():
            _skip_or_fail_unavailable("CUDA is not available")
        return torch.device("cuda")
    return torch.device("cpu")


def _make_boundary_storage(size, episode_length, device):
    done = torch.zeros(size, 1, dtype=torch.bool, device=device)
    done[episode_length - 1 :: episode_length] = True
    done[-1] = True
    rb = TensorDictReplayBuffer(
        storage=LazyTensorStorage(size, device=device),
    )
    rb.extend(TensorDict({("next", "done"): done}, [size], device=device))
    return rb


@pytest.mark.parametrize("size", [10_000, 1_000_000])
@pytest.mark.parametrize("episode_length", [32, 256])
@pytest.mark.parametrize("cache_state", ["hot", "write_invalidated"])
def test_sequence_boundary_query_benchmark(
    benchmark, size, episode_length, cache_state
):
    device = _replay_boundary_device()
    rb = _make_boundary_storage(size, episode_length, device)
    anchor = torch.linspace(0, size - 1, 256, device=device).to(torch.long)
    unit = Sequence(length=64, burn_in=40, bootstrap=5)
    unit.expand(anchor, {}, rb.storage)

    if cache_state == "write_invalidated":

        def query():
            rb.storage._bump_mutation_revision()
            return unit.expand(anchor, {}, rb.storage)

    else:

        def query():
            return unit.expand(anchor, {}, rb.storage)

    benchmark(query)


@pytest.mark.parametrize("lanes", [8, 64])
def test_sequence_multidimensional_boundary_query_benchmark(benchmark, lanes):
    device = _replay_boundary_device()
    time = 100_000
    done = torch.zeros(time, lanes, 1, dtype=torch.bool, device=device)
    done[255::256] = True
    done[-1] = True
    rb = TensorDictReplayBuffer(
        storage=LazyTensorStorage(time * lanes, ndim=2, device=device),
        dim_extend=0,
    )
    rb.extend(TensorDict({("next", "done"): done}, [time, lanes], device=device))
    anchors = (
        torch.linspace(0, time - 1, 256, device=device).to(torch.long),
        torch.arange(256, device=device) % lanes,
    )
    unit = Sequence(length=64, burn_in=40, bootstrap=5)
    unit.expand(anchors, {}, rb.storage)

    benchmark(unit.expand, anchors, {}, rb.storage)


@pytest.mark.parametrize("size", [10_000, 1_000_000])
@pytest.mark.parametrize("episode_length", [32, 256])
@pytest.mark.parametrize("cache_values", [False, True])
def test_slice_sampler_boundary_query_benchmark(
    benchmark, size, episode_length, cache_values
):
    device = _replay_boundary_device()
    rb = _make_boundary_storage(size, episode_length, device)
    sampler = SliceSampler(
        num_slices=256,
        cache_values=cache_values,
        end_key=("next", "done"),
    )
    benchmark(sampler._get_stop_and_length, rb.storage)


@pytest.mark.parametrize("pixels", [False, True], ids=["vector", "pixels"])
def test_slice_sampler_payload(benchmark, pixels):
    """Measure full replay sampling including the observation gather."""
    device = _replay_boundary_device()
    size = 1024
    shape, dtype = ((3, 84, 84), torch.uint8) if pixels else ((32,), torch.float32)
    steps = torch.arange(size, device=device)
    rb = TensorDictReplayBuffer(
        storage=LazyTensorStorage(size, device=device),
        sampler=SliceSampler(slice_len=16, traj_key="trajectory", cache_values=True),
        batch_size=512,
        generator=torch.Generator(device=device).manual_seed(0),
    )
    rb.extend(
        TensorDict(
            {
                "trajectory": steps // 64,
                "observation": torch.zeros(size, *shape, dtype=dtype, device=device),
                ("next", "done"): (steps % 64 == 63).unsqueeze(-1),
                ("next", "terminated"): (steps % 64 == 63).unsqueeze(-1),
                "is_init": (steps % 64 == 0).unsqueeze(-1),
            },
            [size],
            device=device,
        )
    )

    def sample():
        rb.sample()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    sample()
    benchmark(sample)


@pytest.mark.parametrize(
    "cache_state",
    [
        pytest.param("hot", id="hot-cache"),
        pytest.param("write_invalidated", id="write-invalidated"),
        pytest.param("cold", id="cold-start"),
    ],
)
@pytest.mark.parametrize(
    "layout",
    [
        pytest.param("contiguous", id="contiguous"),
        pytest.param("shuffled", id="fragmented-shuffled"),
    ],
)
@pytest.mark.parametrize("output_layout", ["flat", "batch_time"])
@pytest.mark.parametrize("size", [1_000, 100_000])
def test_slice_sampler_sample(benchmark, size, layout, cache_state, output_layout):
    device = _replay_boundary_device()
    num_trajectories = 8
    trajectory_length = size // num_trajectories
    logical_order = torch.arange(size, device=device)
    trajectory = logical_order // trajectory_length
    step = logical_order % trajectory_length
    fragmented = layout == "shuffled"
    if fragmented:
        # Preserve the logical trajectories while changing only their physical layout.
        permutation = torch.randperm(
            size,
            device=device,
            generator=torch.Generator(device=device).manual_seed(0),
        )
        trajectory = trajectory[permutation]
        step = step[permutation]
    data = TensorDict(
        {
            "trajectory": trajectory,
            "step": step,
        },
        [size],
        device=device,
    )

    def make_replay_buffer():
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(size, device=device),
            sampler=SliceSampler(
                slice_len=8,
                traj_key="trajectory",
                step_key="step",
                cache_values=True,
                fragmented=fragmented,
                output_layout=output_layout,
            ),
            batch_size=256,
            generator=torch.Generator(device=device).manual_seed(0),
        )
        rb.extend(data)
        return rb

    rb = make_replay_buffer()
    sample = rb.sample().reshape(-1, 8)
    assert (sample["trajectory"] == sample["trajectory"][:, :1]).all()
    assert (sample["step"].diff(dim=1) == 1).all()

    def sample_replay_buffer(rb):
        rb.sample()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    if cache_state == "cold":

        def cold_setup():
            cold_rb = make_replay_buffer()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return (cold_rb,), {}

        benchmark.pedantic(
            sample_replay_buffer,
            setup=cold_setup,
            rounds=10,
        )
    elif cache_state == "write_invalidated":
        next_write = 0

        def write_setup():
            nonlocal next_write
            rb.add(data[next_write])
            next_write = (next_write + 1) % size
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return (rb,), {}

        benchmark.pedantic(
            sample_replay_buffer,
            setup=write_setup,
            rounds=25,
        )
    else:
        benchmark.pedantic(
            sample_replay_buffer,
            args=(rb,),
            rounds=200,
            iterations=10,
        )


@pytest.mark.parametrize("compiled", [False, True])
def test_replay_boundary_kernel_benchmark(benchmark, compiled):
    device = _replay_boundary_device()
    size = 1_000_000
    episode_length = 256
    stop = torch.arange(
        episode_length - 1, size, episode_length, device=device, dtype=torch.long
    )
    if stop[-1] != size - 1:
        stop = torch.cat([stop, stop.new_tensor([size - 1])])
    start = torch.remainder(torch.roll(stop, 1) + 1, size)
    anchor = torch.linspace(0, size - 1, 256, device=device).to(torch.long)
    query = _boundary_distances_1d
    if compiled:
        query = torch.compile(query, fullgraph=True)
        query(anchor, start, stop, size)
    benchmark(query, anchor, start, stop, size)


def test_replay_buffer_direct_client_identity(benchmark):
    replay_buffer = ReplayBuffer(storage=ListStorage(1))
    client = benchmark(replay_buffer.client)
    assert client is replay_buffer


def test_replay_buffer_ready_check(benchmark):
    replay_buffer = ReplayBuffer(storage=ListStorage(64), batch_size=32)
    replay_buffer.extend(torch.arange(64))

    assert benchmark(replay_buffer.wait_until_sampleable)


def test_rate_limited_replay_ready_check(benchmark):
    replay_buffer = RateLimitedReplayBuffer(
        storage=ListStorage(64), batch_size=32, samples_per_insert=1.0
    )
    replay_buffer.extend(torch.arange(64))

    assert benchmark(replay_buffer.can_sample)


def sample_prioritized_sampler(sampler, storage, batch_size):
    sampler.sample(storage, batch_size)
    if sampler.device.type == "cuda":
        torch.cuda.synchronize(sampler.device)


def sample_prioritized_replay_buffer(rb):
    sample = rb.sample()
    sampler_device = rb._sampler.device
    if sampler_device.type == "cuda":
        torch.cuda.synchronize(sampler_device)
    elif sample.device is not None and sample.device.type == "cuda":
        torch.cuda.synchronize(sample.device)


def iterate(rb):
    next(rb)


def consume_buffer_dataset(dataset):
    return list(dataset)


class StorageView:
    ndim = 1
    shape = None

    def __init__(self, size, device):
        self.size = size
        self.device = torch.device(device)
        self.shape = (size,)

    def __len__(self):
        return self.size


def test_torchrl_buffer_dataset(benchmark):
    replay_buffer = ReplayBuffer(storage=LazyTensorStorage(1024))
    replay_buffer.extend(
        TensorDict(
            {
                "input_ids": torch.randint(0, 1024, (1024, 128)),
                ("metadata", "score"): torch.randn(1024),
            },
            batch_size=[1024],
        )
    )
    dataset = TorchRLBufferDataset(replay_buffer, batch_size=256)

    samples = benchmark(consume_buffer_dataset, dataset)

    assert len(samples) == 256


def _resize_frames(data):
    """Per-frame stand-in for decoders whose cost is serial per sample."""
    frames = [
        torch.nn.functional.interpolate(
            frame[None].float(), size=(128, 128), mode="bilinear", align_corners=False
        )[0]
        for frame in data["pixels"]
    ]
    return data.set("pixels_resized", torch.stack(frames))


@pytest.mark.parametrize("num_workers", [0, 2, 4])
def test_replay_buffer_dataset_workers(benchmark, num_workers):
    rb = TensorDictReplayBuffer(storage=LazyMemmapStorage(1024), batch_size=32)
    rb.extend(
        TensorDict(
            {"pixels": torch.randint(0, 256, (1024, 3, 96, 96), dtype=torch.uint8)},
            batch_size=[1024],
        )
    )
    rb.append_transform(_resize_frames)
    loader = DataLoader(
        rb.as_dataset(),
        batch_size=None,
        num_workers=num_workers,
        collate_fn=tensordict_collate,
        persistent_workers=num_workers > 0,
    )
    iterator = iter(loader)
    benchmark.pedantic(next, args=(iterator,), warmup_rounds=8, rounds=64)


@pytest.mark.parametrize("adapter", [True, False], ids=["as_dataset", "storage"])
def test_storage_dataset_fetch(benchmark, adapter):
    rb = TensorDictReplayBuffer(storage=LazyMemmapStorage(10_000))
    rb.extend(
        TensorDict(
            {"obs": torch.randn(10_000, 64), "action": torch.randn(10_000, 8)},
            batch_size=[10_000],
        )
    )
    dataset = rb.storage.as_dataset() if adapter else rb.storage
    loader = DataLoader(
        dataset, batch_size=256, shuffle=True, collate_fn=tensordict_collate
    )

    def epoch_batch():
        for batch in loader:
            return batch

    benchmark.pedantic(epoch_batch, warmup_rounds=2, rounds=16)


def _skip_or_fail_unavailable(message):
    if os.getenv("TORCHRL_BENCHMARK_DEVICE") in {"CPU", "GPU"}:
        pytest.fail(message)
    pytest.skip(message)


class create_prioritized_sampler:
    def __init__(self, size, device, batch_size, alpha=0.7, beta=0.5):
        self.size = size
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.alpha = alpha
        self.beta = beta

    def __call__(self):
        ext = pytest.importorskip("torchrl._torchrl")
        if not hasattr(ext, "SumSegmentTreeFp32"):
            _skip_or_fail_unavailable("TorchRL was not built with segment tree support")
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                _skip_or_fail_unavailable("CUDA is not available")
            if not hasattr(ext, "CudaSumSegmentTreeFp32"):
                _skip_or_fail_unavailable(
                    "TorchRL was not built with CUDA segment tree support"
                )
        storage = StorageView(self.size, self.device)
        sampler = PrioritizedSampler(
            max_capacity=self.size,
            alpha=self.alpha,
            beta=self.beta,
            device=self.device,
        )
        index = torch.arange(self.size, device=self.device)
        priority = torch.linspace(0.1, 1.0, self.size, device=self.device)
        sampler.update_priority(index, priority, storage=storage)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return ((sampler, storage, self.batch_size), {})


class create_prioritized_replay_buffer:
    def __init__(
        self,
        size,
        storage_type,
        storage_device,
        sampler_device,
        batch_size,
        alpha=0.7,
        beta=0.5,
    ):
        self.size = size
        self.storage_type = storage_type
        self.storage_device = torch.device(storage_device)
        self.sampler_device = torch.device(sampler_device)
        self.batch_size = batch_size
        self.alpha = alpha
        self.beta = beta

    def __call__(self):
        ext = pytest.importorskip("torchrl._torchrl")
        if not hasattr(ext, "SumSegmentTreeFp32"):
            _skip_or_fail_unavailable("TorchRL was not built with segment tree support")
        if "cuda" in {self.storage_device.type, self.sampler_device.type}:
            if not torch.cuda.is_available():
                _skip_or_fail_unavailable("CUDA is not available")
            if not hasattr(ext, "CudaSumSegmentTreeFp32"):
                _skip_or_fail_unavailable(
                    "TorchRL was not built with CUDA segment tree support"
                )
        if self.storage_type == "memmap":
            storage = LazyMemmapStorage(self.size)
            data_device = torch.device("cpu")
        elif self.storage_type == "tensor":
            storage = LazyTensorStorage(self.size, device=self.storage_device)
            data_device = self.storage_device
        else:
            raise RuntimeError(f"Unknown storage_type {self.storage_type}.")
        rb = TensorDictPrioritizedReplayBuffer(
            alpha=self.alpha,
            beta=self.beta,
            storage=storage,
            sampler_device=self.sampler_device,
            batch_size=self.batch_size,
            priority_key="td_error",
        )
        data = TensorDict(
            {
                "obs": torch.arange(
                    self.size, dtype=torch.float32, device=data_device
                ).unsqueeze(-1),
                "td_error": torch.linspace(0.1, 1.0, self.size, device=data_device),
            },
            batch_size=[self.size],
            device=data_device,
        )
        rb.extend(data)
        if self.storage_device.type == "cuda":
            torch.cuda.synchronize(self.storage_device)
        if (
            self.sampler_device.type == "cuda"
            and self.sampler_device != self.storage_device
        ):
            torch.cuda.synchronize(self.sampler_device)
        return ((rb,), {})


class create_prioritized_extend_rb:
    """Builds a prioritized buffer ready to be extended.

    ``max_pending`` controls how many ``mark_update`` calls
    :class:`~torchrl.data.replay_buffers.PrioritizedSampler` defers before it
    writes them to the segment trees. ``max_pending=0`` restores the eager
    behavior (one tree write per extend) and is the baseline the lazy path is
    compared against.
    """

    def __init__(self, size, batch, max_pending, alpha=0.7, beta=0.5):
        self.size = size
        self.batch = batch
        self.max_pending = max_pending
        self.alpha = alpha
        self.beta = beta

    def __call__(self):
        ext = pytest.importorskip("torchrl._torchrl")
        if not hasattr(ext, "SumSegmentTreeFp32"):
            _skip_or_fail_unavailable("TorchRL was not built with segment tree support")
        rb = ReplayBuffer(
            storage=LazyTensorStorage(self.size),
            sampler=PrioritizedSampler(
                max_capacity=self.size,
                alpha=self.alpha,
                beta=self.beta,
                max_pending=self.max_pending,
            ),
            batch_size=self.batch,
        )
        data = TensorDict({"a": torch.zeros(self.batch, 5)}, batch_size=[self.batch])
        return ((rb, data), {})


def extend_prioritized(rb, data):
    for _ in range(10):
        rb.extend(data)


def extend_and_sample_prioritized(rb, data):
    for _ in range(10):
        rb.extend(data)
        rb.sample()


def _prioritized_sampler_benchmark_devices():
    device = os.getenv("TORCHRL_BENCHMARK_DEVICE")
    if device == "CPU":
        return ["cpu"]
    if device == "GPU":
        return ["cuda"]
    return ["cpu", "cuda"]


def _prioritized_replay_buffer_benchmark_configs():
    device = os.getenv("TORCHRL_BENCHMARK_DEVICE")
    if device == "CPU":
        return [
            pytest.param("memmap", "cpu", "cpu", id="memmap_cpu_storage_cpu_sampler")
        ]
    if device == "GPU":
        return [
            pytest.param("tensor", "cuda", "cuda", id="cuda_storage_cuda_sampler"),
            pytest.param("memmap", "cpu", "cuda", id="memmap_cpu_storage_cuda_sampler"),
            pytest.param("tensor", "cuda", "cpu", id="cuda_storage_cpu_sampler"),
        ]
    return [
        pytest.param("memmap", "cpu", "cpu", id="memmap_cpu_storage_cpu_sampler"),
        pytest.param("tensor", "cuda", "cuda", id="cuda_storage_cuda_sampler"),
        pytest.param("memmap", "cpu", "cuda", id="memmap_cpu_storage_cuda_sampler"),
        pytest.param("tensor", "cuda", "cpu", id="cuda_storage_cpu_sampler"),
    ]


@pytest.mark.parametrize(
    "rb,storage,sampler,size",
    [
        [TensorDictReplayBuffer, ListStorage, RandomSampler, 4000],
        [TensorDictReplayBuffer, LazyMemmapStorage, RandomSampler, 10_000],
        [TensorDictReplayBuffer, LazyTensorStorage, RandomSampler, 10_000],
        [TensorDictReplayBuffer, ListStorage, SamplerWithoutReplacement, 4000],
        [TensorDictReplayBuffer, LazyMemmapStorage, SamplerWithoutReplacement, 10_000],
        [TensorDictReplayBuffer, LazyTensorStorage, SamplerWithoutReplacement, 10_000],
        [
            TensorDictReplayBuffer,
            LazyMemmapStorage,
            functools.partial(SliceSampler, num_slices=8, traj_key="traj"),
            10_000,
        ],
        [
            TensorDictReplayBuffer,
            LazyTensorStorage,
            functools.partial(SliceSampler, num_slices=8, traj_key="traj"),
            10_000,
        ],
        [
            TensorDictReplayBuffer,
            LazyTensorStorage,
            functools.partial(
                PrioritizedSliceSampler,
                max_capacity=10_000,
                alpha=0.7,
                beta=0.5,
                num_slices=8,
                traj_key="traj",
                truncated_key=None,
            ),
            10_000,
        ],
        [_TensorDictPrioritizedReplayBuffer, ListStorage, None, 4000],
        [_TensorDictPrioritizedReplayBuffer, LazyMemmapStorage, None, 10_000],
        [_TensorDictPrioritizedReplayBuffer, LazyTensorStorage, None, 10_000],
    ],
)
def test_rb_sample(benchmark, rb, storage, sampler, size):
    (rb,), _ = create_rb(
        rb=rb,
        storage=storage,
        sampler=sampler,
        populated=True,
        size=size,
    )()
    torch.manual_seed(0)
    benchmark(sample, rb)


@pytest.mark.parametrize("storage", [LazyTensorStorage, LazyMemmapStorage])
@pytest.mark.parametrize("size", [10_000, 100_000])
def test_rb_checkpoint_dump(benchmark, tmp_path, storage, size):
    # Cost of one scheduled replay-buffer checkpoint; informs the default
    # trainer save cadence when the buffer is included.
    (rb,), _ = create_rb(
        rb=TensorDictReplayBuffer,
        storage=storage,
        sampler=None,
        populated=True,
        size=size,
    )()
    benchmark(rb.dumps, tmp_path / "checkpoint")


@pytest.mark.parametrize("size", [1_000, 100_000])
def test_prompt_group_sampler_cached_sample(benchmark, size):
    rb = ReplayBuffer(
        storage=LazyStackStorage(size),
        sampler=PromptGroupSampler(num_groups=8, group_key="prompt"),
        batch_size=64,
    )
    rb.extend(
        TensorDict(
            {
                "prompt": torch.arange(size) % 64,
                "value": torch.arange(size),
            },
            batch_size=[size],
        )
    )
    rb.sample()
    benchmark(sample, rb)


class TestPrioritizedReplayBufferBenchmark:
    @pytest.mark.parametrize("device", _prioritized_sampler_benchmark_devices())
    @pytest.mark.parametrize("size", [1_000_000, 10_000_000])
    def test_sampler_sample_scale(self, benchmark, size, device):
        batch_size = 65_536
        (sampler, storage, batch_size), _ = create_prioritized_sampler(
            size=size, device=device, batch_size=batch_size
        )()
        benchmark(
            sample_prioritized_sampler,
            sampler,
            storage,
            batch_size,
        )

    @pytest.mark.parametrize(
        "storage_type,storage_device,sampler_device",
        _prioritized_replay_buffer_benchmark_configs(),
    )
    @pytest.mark.parametrize("size", [1_000_000])
    def test_sample_mixed_devices(
        self, benchmark, size, storage_type, storage_device, sampler_device
    ):
        batch_size = 65_536
        (rb,), _ = create_prioritized_replay_buffer(
            size=size,
            storage_type=storage_type,
            storage_device=storage_device,
            sampler_device=sampler_device,
            batch_size=batch_size,
        )()
        benchmark(sample_prioritized_replay_buffer, rb)

    @pytest.mark.parametrize("max_pending", [0, 64])
    def test_extend_throughput(self, benchmark, max_pending):
        """Write-only throughput: ``max_pending=0`` is the eager baseline."""
        benchmark.pedantic(
            extend_prioritized,
            setup=create_prioritized_extend_rb(
                size=100_000, batch=256, max_pending=max_pending
            ),
            iterations=1,
            rounds=50,
        )

    @pytest.mark.parametrize("max_pending", [0, 64])
    def test_extend_sample_throughput(self, benchmark, max_pending):
        """End-to-end extend/sample loop, where every extend is followed by a flush."""
        benchmark.pedantic(
            extend_and_sample_prioritized,
            setup=create_prioritized_extend_rb(
                size=100_000, batch=256, max_pending=max_pending
            ),
            iterations=1,
            rounds=50,
        )


def infinite_iter(obj):
    torch.manual_seed(0)
    while True:
        yield from iter(obj)


@pytest.mark.parametrize(
    "rb,storage,sampler,size",
    [
        [TensorDictReplayBuffer, ListStorage, RandomSampler, 4000],
        [TensorDictReplayBuffer, LazyMemmapStorage, RandomSampler, 10_000],
        [TensorDictReplayBuffer, LazyTensorStorage, RandomSampler, 10_000],
        [TensorDictReplayBuffer, ListStorage, SamplerWithoutReplacement, 4000],
        [TensorDictReplayBuffer, LazyMemmapStorage, SamplerWithoutReplacement, 10_000],
        [TensorDictReplayBuffer, LazyTensorStorage, SamplerWithoutReplacement, 10_000],
        [_TensorDictPrioritizedReplayBuffer, ListStorage, None, 4000],
        [_TensorDictPrioritizedReplayBuffer, LazyMemmapStorage, None, 10_000],
        [_TensorDictPrioritizedReplayBuffer, LazyTensorStorage, None, 10_000],
    ],
)
def test_rb_iterate(benchmark, rb, storage, sampler, size):
    (rb,), _ = create_rb(
        rb=rb,
        storage=storage,
        sampler=sampler,
        populated=True,
        size=size,
    )()
    benchmark(iterate, infinite_iter(rb))


@pytest.mark.parametrize(
    "rb,storage,sampler,size",
    [
        [TensorDictReplayBuffer, ListStorage, RandomSampler, 400],
        [TensorDictReplayBuffer, LazyMemmapStorage, RandomSampler, 400],
        [TensorDictReplayBuffer, LazyTensorStorage, RandomSampler, 400],
        [TensorDictReplayBuffer, ListStorage, SamplerWithoutReplacement, 400],
        [TensorDictReplayBuffer, LazyMemmapStorage, SamplerWithoutReplacement, 400],
        [TensorDictReplayBuffer, LazyTensorStorage, SamplerWithoutReplacement, 400],
        [_TensorDictPrioritizedReplayBuffer, ListStorage, None, 400],
        [_TensorDictPrioritizedReplayBuffer, LazyMemmapStorage, None, 400],
        [_TensorDictPrioritizedReplayBuffer, LazyTensorStorage, None, 400],
    ],
)
def test_rb_populate(benchmark, rb, storage, sampler, size):
    benchmark.pedantic(
        populate,
        setup=create_rb(
            rb=rb,
            storage=storage,
            sampler=sampler,
            populated=False,
            size=size,
        ),
        iterations=1,
        rounds=50,
    )


class create_wraparound_rb:
    """Builds a full generation-tracking buffer so every timed extend reuses slots and bumps generations."""

    def __init__(self, size=10_000, batch=1_000):
        self.size = size
        self.batch = batch

    def __call__(self):
        rb = ReplayBuffer(
            storage=LazyTensorStorage(self.size),
            writer=RoundRobinWriter(track_generations=True),
        )
        data = TensorDict({"a": torch.zeros(self.batch, 5)}, batch_size=[self.batch])
        while rb.write_count < self.size:
            rb.extend(data)
        return ((rb, data), {})


def extend_wraparound(rb, data):
    for _ in range(10):
        rb.extend(data)


def test_rb_extend_generation_stamping(benchmark):
    benchmark.pedantic(
        extend_wraparound,
        setup=create_wraparound_rb(),
        iterations=1,
        rounds=50,
    )


class create_compiled_tensor_rb:
    def __init__(
        self, rb, storage, sampler, storage_size, data_size, iters, compilable=False
    ):
        self.storage = storage
        self.rb = rb
        self.sampler = sampler
        self.storage_size = storage_size
        self.data_size = data_size
        self.iters = iters
        self.compilable = compilable

    def __call__(self):
        kwargs = {}
        if self.sampler is not None:
            kwargs["sampler"] = self.sampler()
        if self.storage is not None:
            kwargs["storage"] = self.storage(
                self.storage_size, compilable=self.compilable
            )

        rb = self.rb(batch_size=3, compilable=self.compilable, **kwargs)
        data = torch.randn(self.data_size, 1)
        return ((rb, data, self.iters), {})


def extend_and_sample(rb, td, iters):
    for _ in range(iters):
        rb.extend(td)
        rb.sample()


def extend_and_sample_compiled(rb, td, iters):
    @torch.compile
    def fn(td):
        rb.extend(td)
        rb.sample()

    for _ in range(iters):
        fn(td)


@pytest.mark.parametrize(
    "rb,storage,sampler,storage_size,data_size,iters,compiled",
    [
        [ReplayBuffer, LazyTensorStorage, RandomSampler, 10_000, 10_000, 100, True],
        [ReplayBuffer, LazyTensorStorage, RandomSampler, 10_000, 10_000, 100, False],
        [ReplayBuffer, LazyTensorStorage, RandomSampler, 100_000, 10_000, 100, True],
        [ReplayBuffer, LazyTensorStorage, RandomSampler, 100_000, 10_000, 100, False],
        [ReplayBuffer, LazyTensorStorage, RandomSampler, 1_000_000, 10_000, 100, True],
        [ReplayBuffer, LazyTensorStorage, RandomSampler, 1_000_000, 10_000, 100, False],
    ],
)
def test_rb_extend_sample(
    benchmark, rb, storage, sampler, storage_size, data_size, iters, compiled
):
    if compiled:
        torch._dynamo.reset_code_caches()

    benchmark.pedantic(
        extend_and_sample_compiled if compiled else extend_and_sample,
        setup=create_compiled_tensor_rb(
            rb=rb,
            storage=storage,
            sampler=sampler,
            storage_size=storage_size,
            data_size=data_size,
            iters=iters,
            compilable=compiled,
        ),
        iterations=1,
        warmup_rounds=10,
        rounds=50,
    )


class TestWindowingTransformsBenchmark:
    """Offline (sample-path) sliding-window transforms: CatFrames.unfolding
    and the ActionChunkTransform recipe built on top of it."""

    @pytest.mark.parametrize("done_key", ["done", None], ids=["done_aware", "no_done"])
    def test_action_chunk_transform(self, benchmark, done_key):
        t = ActionChunkTransform(chunk_size=8, done_key=done_key)
        td = TensorDict(
            {
                "action": torch.randn(64, 32, 7),
                ("next", "done"): torch.zeros(64, 32, 1, dtype=torch.bool),
            },
            batch_size=[64],
        )
        benchmark(t, td)

    def test_catframes_offline(self, benchmark):
        t = CatFrames(N=4, dim=-3, in_keys=["pixels"], out_keys=["pixels_cat"])
        td = TensorDict(
            {
                "pixels": torch.randn(8, 32, 3, 32, 32),
                ("next", "done"): torch.zeros(8, 32, 1, dtype=torch.bool),
            },
            batch_size=[8, 32],
        ).refine_names(None, "time")
        benchmark(t, td)


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
