# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Tests for torch.compile compatibility of collectors."""

from __future__ import annotations

import functools
import sys
from unittest.mock import Mock

import pytest
import torch

from tensordict import assert_allclose_td, TensorDict
from tensordict.nn import TensorDictModule
from torch import nn
from torchrl.collectors import Collector, MultiAsyncCollector, MultiSyncCollector
from torchrl.data import LazyTensorStorage, ReplayBuffer
from torchrl.envs import PendulumEnv, StepCounter, TransformedEnv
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

rollout_devices = [
    ("cpu", {"fullgraph": True}),
    pytest.param(
        "cuda:0",
        {"fullgraph": True, "mode": "reduce-overhead"},
        marks=(pytest.mark.gpu, requires_cuda),
    ),
]

pytestmark = [
    pytest.mark.skipif(
        IS_WINDOWS, reason="windows is not supported for compile tests."
    ),
    pytest.mark.skipif(
        not torch._dynamo.is_dynamo_supported(), reason="torch.compile is unavailable"
    ),
    pytest.mark.filterwarnings(
        "ignore:`torch.jit.script_method` is deprecated:DeprecationWarning"
    ),
]


class TestCompileRollout:
    @pytest.fixture
    def make_collector(self, request):
        torch.compiler.reset()

        def make(env, policy, **kwargs):
            collector = Collector(
                env,
                policy,
                trust_policy=True,
                auto_register_policy_transforms=False,
                **kwargs,
            )
            request.addfinalizer(collector.shutdown)
            return collector

        return make

    @pytest.mark.parametrize("device,options", rollout_devices)
    def test_compile_rollout(self, make_collector, device, options):
        # The first two lanes reset every two and five steps. The third stops
        # advancing when the policy sees five. Each batch ends with a short chunk.
        def collect(options):
            env = _MaskedResetCountingEnv(
                max_steps=torch.tensor([[1], [4], [5]], device=device),
                batch_size=[3],
                device=device,
            )
            policy = TensorDictModule(
                functools.partial(torch.lt, other=5), ["observation"], ["action"]
            )
            return make_collector(
                env, policy, device=device, frames_per_batch=15, compile_rollout=options
            )

        eager = iter(collect(False))
        compiled = iter(collect({**options, "chunk_size": 2}))
        first = next(compiled)
        assert_allclose_td(first, next(eager))
        assert first["collector", "traj_ids"][:, -1].tolist() == [4, 1, 2]
        assert first["next", "terminated"][1, -1].item()
        assert first["next", "observation"][1, -1].item() == 5
        # Both the two-step graph and the tail should be reusable across resets.
        with torch.compiler.set_stance("fail_on_recompile"):
            for _ in range(3):
                batch, reference = next(compiled), next(eager)
                assert_allclose_td(batch, reference)
                assert batch.names == reference.names
                assert batch["observation"][1, 0].item() == 0
                assert not batch["action"][2].any()

    @pytest.mark.parametrize(
        "options,steps", [(True, 4), ({"chunk_size": 2, "backend": "eager"}, 2)]
    )
    def test_compile_rollout_warmup(self, make_collector, options, steps):
        class Policy(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("action", torch.zeros(1, dtype=torch.bool))

            def forward(self, obs):
                return self.action.logical_not_(), torch.full_like(
                    obs, int(torch.compiler.is_compiling())
                )

        collector = make_collector(
            _MaskedResetCountingEnv(device="cpu"),
            TensorDictModule(Policy(), ["observation"], ["action", "compiled"]),
            frames_per_batch=8,
            compile_rollout=options,
        )
        batch = collector.rollout()
        assert batch["compiled"].flatten().tolist() == [0] * steps + [1] * (8 - steps)
        # The policy reuses its output buffer. Each transition needs its own value.
        assert (batch["action"][1:] != batch["action"][:-1]).all()

    @pytest.mark.parametrize(
        "kwargs,match",
        [
            ({"compile_rollout": {"chunk_size": 0}}, "chunk_size"),
            ({"compile_rollout": {"warmup": -1}}, "warmup"),
            ({"compile_policy": True}, "compile_policy"),
            ({"cudagraph_policy": True}, "cudagraph_policy"),
            ({"backend": "process"}, "backend='direct'"),
            ({"extend_buffer": False}, "extend_buffer=False"),
        ],
    )
    def test_compile_rollout_invalid_options(self, kwargs, match):
        options = {"compile_rollout": True, **kwargs}
        if "extend_buffer" in options:
            options["replay_buffer"] = ReplayBuffer()
        with pytest.raises(ValueError, match=match):
            Collector(CountingEnv(), frames_per_batch=4, **options)

    def test_compile_rollout_timeout(self, make_collector):
        class LabeledEnv(CountingEnvWithString):
            def get_random_string(self):
                return str(self.count.item())

        collector = make_collector(
            TransformedEnv(LabeledEnv(device="cpu"), StepCounter(max_steps=4)),
            TensorDictModule(torch.ones_like, ["observation"], ["action"]),
            frames_per_batch=3,
            total_frames=6,
            compile_rollout={"backend": "eager", "chunk_size": 2, "warmup": 0},
        )
        batch = torch.cat(list(collector))
        timeout = batch[3]["next"]
        assert timeout["done"] and timeout["truncated"] and not timeout["terminated"]
        assert timeout["observation"].item() == 4
        assert batch["observation"][4].item() == 0
        for step in batch:
            assert step["string"] == str(step["observation"].item())
            assert step["next", "string"] == str(step["next", "observation"].item())

    @pytest.mark.gpu
    @requires_cuda
    @pytest.mark.parametrize("id_device", ["cpu", "cuda:0"])
    @pytest.mark.parametrize(
        "options", [False, {"backend": "eager", "fullgraph": True, "warmup": 0}]
    )
    def test_compile_rollout_policy_input_device(
        self, make_collector, id_device, options
    ):
        # IDs must index a table on the default device at construction.
        actions = torch.tensor([1, 0], device=id_device)

        def act(ids, obs):
            return actions.index_select(0, ids % 2).to(obs.device).reshape_as(obs)

        env = _MaskedResetCountingEnv(device="cuda:0", batch_size=[2], max_steps=0)
        policy = TensorDictModule(
            act, [("collector", "traj_ids"), "observation"], ["action"]
        )
        with torch.device(id_device):
            collector = make_collector(
                env,
                policy,
                frames_per_batch=4,
                use_buffers=False,
                compile_rollout=options,
            )
        batch = collector.rollout()
        ids = batch["collector", "traj_ids"]
        assert ids.device == torch.device(id_device)
        assert ids.tolist() == [[0, 2], [1, 1]]
        assert batch["action"].squeeze(-1).tolist() == [[1, 1], [0, 0]]
        if not options:
            assert collector.state_dict()["traj_pool"]["traj_id"].device.type == "cpu"

    def test_compile_rollout_variable_policy_output(self, make_collector):
        def act(obs):
            candidates = torch.arange(3, device=obs.device)
            return torch.ones_like(obs), candidates[candidates <= obs]

        collector = make_collector(
            _MaskedResetCountingEnv(device="cpu"),
            TensorDictModule(act, ["observation"], ["action", "candidates"]),
            use_buffers=False,
            frames_per_batch=3,
            compile_rollout={"backend": "eager", "warmup": 0, "chunk_size": 2},
        )
        candidates = [step["candidates"].tolist() for step in collector.rollout()]
        assert candidates == [[0], [0, 1], [0, 1, 2]]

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
            compile_rollout={"backend": "eager"},
        )
        assert collector.rollout()["action"].flatten().tolist() == [0, 1, 1, 1]

    def test_compile_rollout_pendulum_replay(self, make_collector):
        # Pendulum's reset TensorDict has no device. Its successors do.
        policy = TensorDictModule(lambda th: th.sin().unsqueeze(-1), ["th"], ["action"])
        expected = PendulumEnv(device="cpu", seed=0).rollout(6, policy=policy)
        replay = ReplayBuffer(storage=LazyTensorStorage(6, device="cpu"))
        collector = make_collector(
            PendulumEnv(device="cpu", seed=0),
            policy,
            device="cpu",
            frames_per_batch=6,
            replay_buffer=replay,
            track_traj_ids=False,
            compile_rollout={"backend": "eager", "chunk_size": 2},
        )
        next(iter(collector))
        assert_allclose_td(replay[:], expected)

    @pytest.mark.parametrize("device,options", rollout_devices)
    def test_compile_rollout_weight_update(self, make_collector, device, options):
        def policy(bias):
            with torch.device(device):
                return TensorDictModule(BiasModule(bias), ["observation"], ["action"])

        replay = ReplayBuffer(storage=LazyTensorStorage(24, device=device))
        collector = make_collector(
            _MaskedResetCountingEnv(max_steps=0, device=device),
            policy(0),
            device=device,
            frames_per_batch=4,
            replay_buffer=replay,
            track_traj_ids=False,
            compile_rollout=options,
        )
        iterator = iter(collector)
        for _ in range(4):
            next(iterator)
        with torch.compiler.set_stance("fail_on_recompile"):
            for bias in (1, 0):
                collector.update_policy_weights_(TensorDict.from_module(policy(bias)))
                next(iterator)
        stored = replay[:]
        assert stored["action"].flatten().tolist() == [0] * 16 + [1] * 4 + [0] * 4
        assert ("collector", "traj_ids") not in stored.keys(True)

    @pytest.mark.gpu
    @requires_cuda
    def test_compile_rollout_random_actions_advance(self, make_collector):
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
        )
        actions = [batch["action"] for batch in collector]
        assert not torch.equal(actions[-2], actions[-1])
        assert (actions[-1] == 0).any() and (actions[-1] == 1).any()

    def test_compile_rollout_init_random_frames_no_sync(
        self, make_collector, monkeypatch
    ):
        """Compiled rollouts must not emit host syncs or non_blocking casts (random or policy steps)."""
        graphs = []

        def record_backend(gm, example_inputs):
            graphs.append(gm)
            return gm.forward

        class Env(_MaskedResetCountingEnv):
            def rand_action(self, td):
                return td.set("action", torch.zeros_like(td["observation"]))

        with monkeypatch.context() as m:
            m.delattr(torch, "npu", raising=False)
            m.setattr(torch.cuda, "is_available", lambda: False)
            m.setattr(torch.backends.mps, "is_available", lambda: False)
            m.setattr(
                torch.accelerator,
                "current_accelerator",
                lambda: Mock(type="tpu", index=None),
            )
            collector = make_collector(
                Env(device=None),
                TensorDictModule(torch.ones_like, ["observation"], ["action"]),
                policy_device="cpu",
                storing_device="cpu",
                env_device=None,
                init_random_frames=2,
                frames_per_batch=2,
                compile_rollout={
                    "backend": record_backend,
                    "fullgraph": True,
                    "warmup": 0,
                },
            )
        iterator = iter(collector)
        random_batch = next(iterator).clone()
        policy_batch = next(iterator).clone()
        assert random_batch["action"].flatten().tolist() == [0, 0]
        assert policy_batch["action"].flatten().tolist() == [1, 1]
        assert len(graphs) >= 2
        for gm in graphs:
            for node in gm.graph.nodes:
                assert "synchronize" not in str(node.target), gm.code
                assert not node.kwargs.get("non_blocking", False), gm.code


class TestCompile:
    @pytest.mark.parametrize(
        "collector_cls",
        # Clearing compiled policies causes segfault on machines with cuda
        [Collector, MultiAsyncCollector, MultiSyncCollector]
        if not torch.cuda.is_available()
        else [Collector],
    )
    @pytest.mark.parametrize("compile_policy", [True, {}, {"mode": "default"}])
    @pytest.mark.parametrize(
        "device", [torch.device("cuda:0" if torch.cuda.is_available() else "cpu")]
    )
    def test_compiled_policy(self, collector_cls, compile_policy, device):
        policy = TensorDictModule(
            nn.Linear(7, 7, device=device), in_keys=["observation"], out_keys=["action"]
        )
        make_env = functools.partial(ContinuousActionVecMockEnv, device=device)
        if collector_cls is Collector:
            torch._dynamo.reset_code_caches()
            collector = Collector(
                make_env(),
                policy,
                frames_per_batch=10,
                total_frames=30,
                compile_policy=compile_policy,
            )
            assert collector.compiled_policy
        else:
            collector = collector_cls(
                [make_env] * 2,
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
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
    @pytest.mark.parametrize(
        "collector_cls",
        [Collector],
    )
    @pytest.mark.parametrize("cudagraph_policy", [True, {}, {"warmup": 10}])
    def test_cudagraph_policy(self, collector_cls, cudagraph_policy):
        device = torch.device("cuda:0")
        policy = TensorDictModule(
            nn.Linear(7, 7, device=device), in_keys=["observation"], out_keys=["action"]
        )
        make_env = functools.partial(ContinuousActionVecMockEnv, device=device)
        if collector_cls is Collector:
            collector = Collector(
                make_env(),
                policy,
                frames_per_batch=30,
                total_frames=120,
                cudagraph_policy=cudagraph_policy,
                device=device,
            )
            assert collector.cudagraphed_policy
        else:
            collector = collector_cls(
                [make_env] * 2,
                policy,
                frames_per_batch=30,
                total_frames=120,
                cudagraph_policy=cudagraph_policy,
                device=device,
            )
            assert collector.cudagraphed_policy
        try:
            for data in collector:
                assert data is not None
        finally:
            collector.shutdown()
            del collector


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
