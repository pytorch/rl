# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Tests for torch.compile compatibility of collectors."""

from __future__ import annotations

import functools
import sys

import pytest
import torch

from tensordict import assert_allclose_td, LazyStackedTensorDict, TensorDict
from tensordict.nn import TensorDictModule
from torch import nn
from torchrl.collectors import Collector, MultiAsyncCollector, MultiSyncCollector
from torchrl.data import LazyTensorStorage, ReplayBuffer
from torchrl.envs import StepCounter, TransformedEnv
from torchrl.testing.mocking_classes import (
    _MaskedResetCountingEnv,
    ContinuousActionVecMockEnv,
    CountingEnv,
    CountingEnvWithString,
)
from torchrl.testing.modules import BiasModule

IS_WINDOWS = sys.platform == "win32"
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:`torch.jit.script_method` is deprecated:DeprecationWarning"
    ),
]


@pytest.mark.skipif(IS_WINDOWS, reason="windows is not supported for compile tests.")
@pytest.mark.skipif(
    not torch._dynamo.is_dynamo_supported(), reason="torch.compile is unavailable"
)
class TestCompile:
    @pytest.fixture(autouse=True)
    def reset_compiler(self):
        # Different policies and envs specialize the same collector code objects.
        torch.compiler.reset()

    @pytest.fixture
    def make_collector(self, request):
        def make(env, policy, **kwargs):
            collector = Collector(
                env, policy, auto_register_policy_transforms=False, **kwargs
            )
            request.addfinalizer(collector.shutdown)
            return collector

        return make

    @pytest.mark.parametrize(
        "device,compile_options",
        [
            ("cpu", {"fullgraph": True}),
            pytest.param(
                "cuda:0",
                {"mode": "reduce-overhead", "fullgraph": True},
                marks=(pytest.mark.gpu, requires_cuda),
            ),
        ],
    )
    def test_compile_rollout(self, make_collector, device, compile_options):
        # Five steps per batch leaves a one-step tail. Lane 1 resets at the boundary.
        def collect(options):
            return list(
                make_collector(
                    _MaskedResetCountingEnv(
                        max_steps=torch.tensor([[1], [4]], device=device),
                        batch_size=[2],
                        device=device,
                    ),
                    TensorDictModule(torch.ones_like, ["observation"], ["action"]),
                    storing_device=device,
                    frames_per_batch=10,
                    total_frames=40,
                    compile_rollout=options,
                    trust_policy=True,
                )
            )

        eager, compiled = collect(False), collect(compile_options)
        for reference, batch in zip(eager, compiled, strict=True):
            assert_allclose_td(reference, batch)
            assert batch.names == reference.names
        assert compiled[0]["next", "terminated"][1, -1].item()
        assert compiled[0]["next", "observation"][1, -1].item() == 5
        assert compiled[1]["observation"][1, 0].item() == 0
        assert compiled[1]["collector", "traj_ids"][:, 0].tolist() == [3, 4]

    def test_compile_rollout_chunk_warmup_and_snapshots(self, make_collector):
        class Policy(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("action", torch.zeros(1, dtype=torch.bool))

            def forward(self, obs):
                action = self.action.logical_not_().expand_as(obs)
                return action, torch.full_like(obs, int(torch.compiler.is_compiling()))

        collector = make_collector(
            _MaskedResetCountingEnv(device="cpu"),
            TensorDictModule(Policy(), ["observation"], ["action", "compiled"]),
            frames_per_batch=5,
            total_frames=5,
            compile_rollout={"backend": "eager", "chunk_size": 2, "fullgraph": True},
        )
        batch = next(iter(collector))
        assert batch["compiled"].flatten().tolist() == [0, 0, 1, 1, 1]
        actions = batch["action"].flatten()
        assert (actions[1:] != actions[:-1]).all()

    def test_compile_rollout_zero_chunk_size(self):
        with pytest.raises(ValueError, match="chunk_size"):
            Collector(
                CountingEnv(), frames_per_batch=4, compile_rollout={"chunk_size": 0}
            )

    def test_compile_rollout_buffered_timeout(self, make_collector):
        class LabeledCountingEnv(CountingEnvWithString):
            def get_random_string(self):
                return str(self.count.item())

        env = TransformedEnv(
            LabeledCountingEnv(max_steps=100, device="cpu"), StepCounter(max_steps=4)
        )
        collector = make_collector(
            env,
            TensorDictModule(torch.ones_like, ["observation"], ["action"]),
            frames_per_batch=3,
            total_frames=6,
            compile_rollout={"backend": "eager", "chunk_size": 2, "warmup": 0},
        )
        batch = torch.cat(list(collector))
        # The fourth step times out. Both tensor and string observations retain
        # the physical successor, and the following policy input starts at zero.
        timeout = batch[3]["next"]
        assert timeout["done"].item() and timeout["truncated"].item()
        assert not timeout["terminated"].item()
        assert timeout["observation"].item() == 4
        assert batch["observation"][4].item() == 0
        assert [step["string"] for step in batch] == ["0", "1", "2", "3", "0", "1"]
        assert [step["next", "string"] for step in batch] == [
            "1",
            "2",
            "3",
            "4",
            "1",
            "2",
        ]

    @pytest.mark.gpu
    @requires_cuda
    def test_compile_rollout_policy_input_device(self, make_collector):
        # With no storage or policy device, trajectory IDs index a host table.
        actions = torch.tensor([1, 0], device="cpu")

        def act(ids, obs):
            return actions.index_select(0, ids % 2).to(obs.device).reshape_as(obs)

        collector = make_collector(
            _MaskedResetCountingEnv(device="cuda:0", batch_size=[2], max_steps=0),
            TensorDictModule(
                act, [("collector", "traj_ids"), "observation"], ["action"]
            ),
            frames_per_batch=4,
            total_frames=4,
            use_buffers=False,
            compile_rollout={"backend": "eager", "fullgraph": True, "warmup": 0},
        )
        batch = next(iter(collector))
        assert batch["collector", "traj_ids"].device.type == "cpu"
        assert batch["collector", "traj_ids"].tolist() == [[0, 2], [1, 1]]
        assert batch["action"].squeeze(-1).tolist() == [[1, 1], [0, 0]]

    def test_compile_rollout_variable_policy_output(self, make_collector):
        def act(obs):
            candidates = torch.arange(3, device=obs.device)
            return torch.ones_like(obs), candidates[candidates <= obs]

        collector = make_collector(
            _MaskedResetCountingEnv(device="cpu", max_steps=20),
            TensorDictModule(act, ["observation"], ["action", "candidates"]),
            use_buffers=False,
            frames_per_batch=3,
            total_frames=3,
            compile_rollout={"backend": "eager", "warmup": 0, "chunk_size": 2},
        )
        batch = next(iter(collector))
        assert [step["candidates"].tolist() for step in batch] == [
            [0],
            [0, 1],
            [0, 1, 2],
        ]

    def test_compile_rollout_shared_replay_warmup(self, make_collector):
        replay = ReplayBuffer()

        class Env(_MaskedResetCountingEnv):
            def rand_action(self, td):
                return td.set("action", torch.zeros_like(td["observation"]))

            @torch.compiler.disable
            def _step(self, td):
                # Another producer fills the buffer during the first random step.
                if not replay.write_count:
                    replay.extend(TensorDict({"value": torch.arange(4)}, [4]))
                return super()._step(td)

        collector = make_collector(
            Env(device="cpu"),
            TensorDictModule(torch.ones_like, ["observation"], ["action"]),
            replay_buffer=replay,
            init_random_frames=4,
            frames_per_batch=4,
            total_frames=4,
            compile_rollout={"backend": "eager", "warmup": 0, "chunk_size": 4},
        )
        assert collector.rollout()["action"].flatten().tolist() == [0, 1, 1, 1]

    def test_compile_rollout_weight_update_and_replay_storage(self, make_collector):
        replay = ReplayBuffer(storage=LazyTensorStorage(16))

        def make_policy(bias):
            return TensorDictModule(
                nn.Sequential(BiasModule(bias), nn.Hardtanh(0, 1)),
                ["observation"],
                ["action"],
            )

        def check_replay_batch(batch):
            assert isinstance(batch, LazyStackedTensorDict)

        policy = make_policy(0)
        collector = make_collector(
            _MaskedResetCountingEnv(max_steps=1000, device="cpu"),
            policy,
            device="cpu",
            frames_per_batch=4,
            total_frames=8,
            replay_buffer=replay,
            post_collect_hook=check_replay_batch,
            track_traj_ids=False,
            compile_rollout={"backend": "eager", "fullgraph": True, "warmup": 0},
        )
        iterator = iter(collector)
        next(iterator)
        collector.update_policy_weights_(TensorDict.from_module(make_policy(1)))
        next(iterator)
        stored = replay[:]
        torch.testing.assert_close(
            stored["action"].squeeze(-1),
            torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
        )
        assert ("collector", "traj_ids") not in stored.keys(True)

    @pytest.mark.gpu
    @requires_cuda
    def test_compile_rollout_random_actions_advance(self, make_collector):
        # Compare across equal-sized graph replays with the same input structure.
        policy = TensorDictModule(
            functools.partial(torch.randint_like, high=2), ["observation"], ["action"]
        )
        collector = make_collector(
            _MaskedResetCountingEnv(batch_size=[32], device="cuda:0"),
            policy,
            device="cuda:0",
            frames_per_batch=128,
            total_frames=768,
            compile_rollout={"mode": "reduce-overhead", "fullgraph": True},
            trust_policy=True,
        )
        actions = [batch["action"] for batch in collector]
        assert not torch.equal(actions[-2], actions[-1])
        assert (actions[-1] == 0).any() and (actions[-1] == 1).any()

    @pytest.mark.parametrize(
        "collector_cls",
        # Clearing compiled policies causes segfault on machines with cuda
        [Collector, MultiAsyncCollector, MultiSyncCollector]
        if not torch.cuda.is_available()
        else [Collector],
    )
    @pytest.mark.parametrize("compile_policy", [True, {}, {"mode": "default"}])
    def test_compiled_policy(self, collector_cls, compile_policy):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        policy = TensorDictModule(
            nn.Linear(7, 7, device=device), in_keys=["observation"], out_keys=["action"]
        )
        make_env = functools.partial(ContinuousActionVecMockEnv, device=device)
        collector = collector_cls(
            make_env() if collector_cls is Collector else [make_env] * 2,
            policy,
            frames_per_batch=10,
            total_frames=30,
            compile_policy=compile_policy,
        )
        assert collector.compiled_policy
        try:
            for data in collector:
                assert data is not None
        finally:
            collector.shutdown()
            del collector

    @pytest.mark.gpu
    @requires_cuda
    @pytest.mark.parametrize("cudagraph_policy", [True, {}, {"warmup": 10}])
    def test_cudagraph_policy(self, make_collector, cudagraph_policy):
        device = torch.device("cuda:0")
        policy = TensorDictModule(
            nn.Linear(7, 7, device=device), in_keys=["observation"], out_keys=["action"]
        )
        collector = make_collector(
            ContinuousActionVecMockEnv(device=device),
            policy,
            frames_per_batch=30,
            total_frames=120,
            cudagraph_policy=cudagraph_policy,
            device=device,
        )
        assert collector.cudagraphed_policy
        for data in collector:
            assert data is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
