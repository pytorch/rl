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

from packaging import version
from tensordict import assert_allclose_td, TensorDict
from tensordict.nn import TensorDictModule, TensorDictModuleBase
from torch import nn
from torchrl.collectors import Collector, MultiAsyncCollector, MultiSyncCollector
from torchrl.data import LazyTensorStorage, ReplayBuffer, Unbounded
from torchrl.envs import EnvBase, PendulumEnv, StepCounter, TransformedEnv
from torchrl.objectives.value import GAE
from torchrl.testing.mocking_classes import (
    _MaskedResetCountingEnv,
    ContinuousActionVecMockEnv,
    CountingEnv,
    CountingEnvWithString,
)
from torchrl.testing.modules import BiasModule

TORCH_VERSION = version.parse(version.parse(torch.__version__).base_version)
IS_WINDOWS = sys.platform == "win32"

pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:`torch.jit.script_method` is deprecated:DeprecationWarning"
    ),
]


@pytest.mark.skipif(
    TORCH_VERSION < version.parse("2.5.0"), reason="requires Torch >= 2.5.0"
)
@pytest.mark.skipif(IS_WINDOWS, reason="windows is not supported for compile tests.")
@pytest.mark.skipif(
    sys.version_info >= (3, 14), reason="torch.compile is not supported on Python 3.14+"
)
class TestCompile:
    @pytest.fixture(autouse=True)
    def reset_compiler(self):
        # Different policies and envs specialize the same collector code objects.
        torch.compiler.reset()

    @pytest.mark.parametrize(
        "device,compile_options",
        [
            ("cpu", {"backend": "eager", "fullgraph": True}),
            pytest.param(
                "cuda:0",
                {"mode": "reduce-overhead", "fullgraph": True},
                marks=[
                    pytest.mark.gpu,
                    pytest.mark.skipif(
                        not torch.cuda.is_available(), reason="requires CUDA"
                    ),
                ],
            ),
        ],
    )
    def test_compile_rollout(self, device, compile_options):
        # Five steps per batch exercises a short final chunk. Lane 1 ends
        # exactly on the batch boundary while lane 0 ends every other step.
        horizons = torch.tensor([[1], [4]], device=device)

        def make_collector(options):
            return Collector(
                _MaskedResetCountingEnv(
                    max_steps=horizons, batch_size=[2], device=device
                ),
                TensorDictModule(torch.ones_like, ["observation"], ["action"]),
                storing_device=device,
                frames_per_batch=10,
                total_frames=40,
                compile_rollout=options,
                auto_register_policy_transforms=False,
                trust_policy=True,
            )

        eager, compiled = make_collector(False), make_collector(compile_options)
        try:
            expected = list(eager)
            actual = list(compiled)
            for reference, batch in zip(expected, actual, strict=True):
                assert_allclose_td(reference, batch)
                assert batch.names == reference.names
                assert (
                    batch["collector", "traj_ids"].device
                    == batch["next", "done"].device
                )
            assert actual[0]["next", "observation"][1, -1].item() == 5
            assert actual[1]["observation"][1, 0].item() == 0
            assert actual[1]["collector", "traj_ids"][:, 0].tolist() == [3, 4]
            counter = compiled.state_dict()["traj_pool"]["traj_id"]
            assert counter.device == horizons.device
            assert counter.item() == eager.state_dict()["traj_pool"]["traj_id"].item()
        finally:
            eager.shutdown()
            compiled.shutdown()

    @pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
    def test_compile_rollout_stacked_next_observation(self):
        # Staggered lane resets reproduce the MPS time-stacking regression.
        class FeatureEnv(EnvBase):
            def __init__(self):
                super().__init__(batch_size=[256], device="mps")
                base = PendulumEnv(seed=0, device=self.device)
                self.state_spec = base.full_state_spec.expand(256).clone()
                self.observation_spec = base.full_observation_spec.expand(256).clone()
                self.observation_spec["features"] = Unbounded(
                    (256, 2), device=self.device
                )
                self.register_buffer(
                    "elapsed", torch.zeros(256, dtype=torch.long, device=self.device)
                )
                self.register_buffer(
                    "limit", 3 + torch.arange(256, device=self.device) % 6
                )
                self.action_spec = base.full_action_spec.expand(256).clone()
                self.reward_spec = base.full_reward_spec.expand(256).clone()

            def _set_seed(self, seed):
                return seed

            def _reset(self, td=None):
                td = PendulumEnv.gen_params(
                    batch_size=self.batch_size, device=self.device
                )
                td["th"] = torch.linspace(0.1, 2.5, 256, device=self.device)
                td["thdot"] = torch.zeros_like(td["th"])
                td["features"] = torch.stack((td["th"], td["thdot"]), dim=-1)
                return td

            def _step(self, td):
                nxt = PendulumEnv._step(td)
                self.elapsed.add_(1)
                nxt["done"] = nxt["terminated"] = (
                    self.elapsed == self.limit
                ).unsqueeze(-1)
                nxt["features"] = torch.stack((nxt["th"], nxt["thdot"]), dim=-1)
                return nxt

            def maybe_reset(self, td):
                done = td["done"].squeeze(-1)
                self.elapsed.masked_fill_(done, 0)
                td["th"] = torch.where(done, 0.5, td["th"])
                td["thdot"] = torch.where(done, 0.0, td["thdot"])
                td["features"] = torch.stack((td["th"], td["thdot"]), dim=-1)
                for key in self.done_keys:
                    td[key] = torch.zeros_like(td[key])
                return td

        def action(angle):
            return angle.unsqueeze(-1)

        collector = Collector(
            FeatureEnv(),
            TensorDictModule(action, ["th"], ["action"]),
            auto_register_policy_transforms=False,
            frames_per_batch=256 * 17,
            total_frames=256 * 34,
            device="mps",
            compile_rollout={
                "chunk_size": 4,
                "fullgraph": True,
                "options": {"max_fusion_unique_io_buffers": 24},
            },
        )
        try:
            for batch in collector:
                # Compute the physical successor independently of the compiled collector.
                batch = batch.cpu()
                nxt = PendulumEnv._step(batch)
                expected = torch.stack((nxt["th"], nxt["thdot"]), dim=-1)
                torch.testing.assert_close(
                    batch["next", "features"], expected, atol=1e-5, rtol=1e-5
                )
        finally:
            collector.shutdown()

    @pytest.mark.parametrize("chunk_size, eager_steps", [(2, 2), (8, 5)])
    def test_compile_rollout_chunk_size(self, chunk_size, eager_steps):
        def mark_compiled_steps(observation):
            return torch.full_like(observation, int(torch.compiler.is_compiling()))

        collector = Collector(
            _MaskedResetCountingEnv(device="cpu"),
            TensorDictModule(mark_compiled_steps, ["observation"], ["action"]),
            device="cpu",
            frames_per_batch=5,
            total_frames=10,
            compile_rollout={
                "backend": "eager",
                "fullgraph": True,
                "chunk_size": chunk_size,
            },
        )
        try:
            actions = torch.cat([batch["action"] for batch in collector]).flatten()
            # Exactly the first chunk runs eagerly, including when it fills the batch.
            assert actions.tolist() == [0] * eager_steps + [1] * (10 - eager_steps)
        finally:
            collector.shutdown()

    @pytest.mark.parametrize("chunk_size", [0, 1.5, True])
    def test_compile_rollout_invalid_chunk_size(self, chunk_size):
        with pytest.raises(ValueError, match="chunk_size must be a positive integer"):
            Collector(
                _MaskedResetCountingEnv(device="cpu"),
                TensorDictModule(torch.ones_like, ["observation"], ["action"]),
                frames_per_batch=5,
                compile_rollout={"chunk_size": chunk_size},
            )

    def test_compile_rollout_buffered_string_observations(self):
        class LabeledCountingEnv(CountingEnvWithString):
            def get_random_string(self):
                return str(self.count.item())

        collector = Collector(
            LabeledCountingEnv(max_steps=100, device="cpu"),
            TensorDictModule(torch.ones_like, ["observation"], ["action"]),
            frames_per_batch=3,
            total_frames=6,
            use_buffers=True,
            compile_rollout={"backend": "eager", "chunk_size": 2},
        )
        try:
            for start, batch in zip((0, 3), collector, strict=True):
                assert [step["string"] for step in batch] == [
                    str(i) for i in range(start, start + 3)
                ]
                assert [step["next", "string"] for step in batch] == [
                    str(i) for i in range(start + 1, start + 4)
                ]
        finally:
            collector.shutdown()

    def test_eager_collector_counter_uses_host_device(self):
        env = CountingEnv(device="cpu")
        with torch.device("meta"):
            collector = Collector(env, device="cpu", frames_per_batch=2, total_frames=2)
        try:
            batch = next(iter(collector))
            assert batch["collector", "traj_ids"].tolist() == [0, 0]
        finally:
            collector.shutdown()

    @pytest.mark.parametrize(
        "env_device,policy_device,storing_device",
        [
            ("cpu", None, None),
            ("cpu", None, "cpu:0"),
            (None, "cpu", "cpu"),
            pytest.param(
                "mps",
                None,
                None,
                marks=pytest.mark.skipif(
                    not torch.backends.mps.is_available(), reason="requires MPS"
                ),
            ),
            pytest.param(
                "cuda:0",
                None,
                None,
                marks=[
                    pytest.mark.gpu,
                    pytest.mark.skipif(
                        not torch.cuda.is_available(), reason="requires CUDA"
                    ),
                ],
            ),
        ],
    )
    def test_compile_rollout_policy_input_device(
        self, env_device, policy_device, storing_device
    ):
        class Policy(TensorDictModuleBase):
            in_keys = [("collector", "traj_ids"), "observation"]
            out_keys = ["action"]

            def __init__(self):
                super().__init__()
                # Host lookup tables require CPU trajectory indices.
                self.register_buffer("actions", torch.tensor([1, 0], device="cpu"))

            def forward(self, td):
                assert td.device == (
                    None if policy_device is None else torch.device(policy_device)
                )
                ids = td["collector", "traj_ids"]
                action = self.actions.index_select(0, ids % 2)
                obs = td["observation"]
                return td.set("action", action.to(obs.device).reshape_as(obs))

        def collect(options):
            collector = Collector(
                _MaskedResetCountingEnv(device=env_device, batch_size=[2], max_steps=1),
                Policy(),
                policy_device=policy_device,
                storing_device=storing_device,
                use_buffers=False,
                trust_policy=True,
                auto_register_policy_transforms=False,
                frames_per_batch=6,
                total_frames=12,
                compile_rollout=options,
            )
            try:
                return list(collector)
            finally:
                collector.shutdown()

        eager = collect(False)
        compiled = collect(
            {"backend": "eager", "fullgraph": True, "warmup": 0, "chunk_size": 2}
        )
        for expected, actual in zip(eager, compiled, strict=True):
            assert actual.device == expected.device
            assert (
                actual["collector", "traj_ids"].device
                == expected["collector", "traj_ids"].device
            )
            assert_allclose_td(actual, expected)

    def test_compile_rollout_deviceless_env_storage_mismatch(self):
        # A mismatched storage device must be rejected before allocating on it.
        with pytest.raises(ValueError, match="requires colocated"):
            Collector(
                _MaskedResetCountingEnv(device=None),
                TensorDictModule(torch.ones_like, ["observation"], ["action"]),
                storing_device="cuda:0",
                use_buffers=False,
                frames_per_batch=2,
                compile_rollout=True,
            )

    def test_compile_rollout_timeout_bootstrap(self):
        env = TransformedEnv(
            CountingEnv(
                max_steps=torch.tensor([[1], [100]]), batch_size=[2], device="cpu"
            ),
            StepCounter(max_steps=3),
        )
        collector = Collector(
            env,
            TensorDictModule(torch.ones_like, ["observation"], ["action"]),
            frames_per_batch=8,
            total_frames=8,
            compile_rollout={"backend": "eager", "chunk_size": 2, "warmup": 0},
        )
        try:
            batch = next(iter(collector))
            batch["state_value"] = batch["observation"].float()
            batch["next", "state_value"] = batch["next", "observation"].float()
            GAE(gamma=0.5, lmbda=0.9, value_network=None)(batch)
            terminal = batch[0, 1]["next"]
            timeout = batch[1, 2]["next"]
            assert terminal["terminated"].item()
            assert timeout["truncated"].item() and not timeout["terminated"].item()
            assert timeout["observation"].item() == 3
            assert batch["observation"][1, 3].item() == 0
            torch.testing.assert_close(batch["value_target"][0, 1], terminal["reward"])
            torch.testing.assert_close(
                batch["value_target"][1, 2], timeout["reward"] + 1.5
            )
        finally:
            collector.shutdown()

    def test_compile_rollout_snapshots_reused_actions(self):
        class AlternatingAction(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("action", torch.zeros(1, dtype=torch.bool))

            def forward(self, observation):
                return self.action.logical_not_().expand_as(observation)

        collector = Collector(
            _MaskedResetCountingEnv(device="cpu"),
            TensorDictModule(AlternatingAction(), ["observation"], ["action"]),
            device="cpu",
            frames_per_batch=4,
            total_frames=8,
            compile_rollout={"backend": "eager", "fullgraph": True},
        )
        try:
            actions = torch.cat([batch["action"] for batch in collector])
            assert (actions[1:] != actions[:-1]).all()
        finally:
            collector.shutdown()

    def test_compile_rollout_variable_policy_output(self):
        def act(obs):
            candidates = torch.arange(3, device=obs.device)
            return torch.ones_like(obs), candidates[candidates <= obs]

        collector = Collector(
            _MaskedResetCountingEnv(device="cpu", max_steps=20),
            TensorDictModule(act, ["observation"], ["action", "candidates"]),
            use_buffers=False,
            frames_per_batch=3,
            total_frames=3,
            compile_rollout={"backend": "eager", "warmup": 0, "chunk_size": 2},
        )
        try:
            batch = next(iter(collector))
            assert [step["candidates"].tolist() for step in batch] == [
                [0],
                [0, 1],
                [0, 1, 2],
            ]
        finally:
            collector.shutdown()

    def test_compile_rollout_shared_replay_warmup(self):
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

        collector = Collector(
            Env(device="cpu"),
            TensorDictModule(torch.ones_like, ["observation"], ["action"]),
            replay_buffer=replay,
            init_random_frames=4,
            frames_per_batch=4,
            total_frames=4,
            compile_rollout={"backend": "eager", "warmup": 0, "chunk_size": 4},
        )
        try:
            assert collector.rollout()["action"].flatten().tolist() == [0, 1, 1, 1]
        finally:
            collector.shutdown()

    def test_compile_rollout_weight_update_and_replay_storage(self):
        replay = ReplayBuffer(storage=LazyTensorStorage(16))

        def make_policy(bias):
            return TensorDictModule(
                nn.Sequential(BiasModule(bias), nn.Hardtanh(0, 1)),
                ["observation"],
                ["action"],
            )

        policy = make_policy(0)
        collector = Collector(
            _MaskedResetCountingEnv(max_steps=1000, device="cpu"),
            policy,
            device="cpu",
            frames_per_batch=4,
            total_frames=8,
            replay_buffer=replay,
            track_traj_ids=False,
            compile_rollout={"backend": "eager", "fullgraph": True, "warmup": 0},
        )
        try:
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
        finally:
            collector.shutdown()

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_compile_rollout_random_actions_advance(self):
        # Compare across equal-sized graph replays with the same input structure.
        policy = TensorDictModule(
            functools.partial(torch.randint_like, high=2), ["observation"], ["action"]
        )
        collector = Collector(
            _MaskedResetCountingEnv(batch_size=[32], device="cuda:0"),
            policy,
            device="cuda:0",
            frames_per_batch=128,
            total_frames=768,
            compile_rollout={"mode": "reduce-overhead", "fullgraph": True},
            trust_policy=True,
            auto_register_policy_transforms=False,
        )
        try:
            actions = [batch["action"] for batch in collector]
            assert not torch.equal(actions[-2], actions[-1])
            assert (actions[-1] == 0).any() and (actions[-1] == 1).any()
        finally:
            collector.shutdown()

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
