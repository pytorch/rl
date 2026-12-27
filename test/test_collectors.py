# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import contextlib
import functools
import gc
import inspect
import json
import os
import subprocess
import sys
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
import torchrl.collectors._multi_base
import torchrl.collectors._runner
import torchrl.collectors.distributed.generic as distributed_generic
import torchrl.weight_update._shared
from packaging import version
from pyvers import implement_for
from tensordict import (
    assert_allclose_td,
    LazyStackedTensorDict,
    NonTensorData,
    NonTensorStack,
    TensorDict,
    TensorDictBase,
)
from tensordict.nn import (
    CudaGraphModule,
    TensorDictModule,
    TensorDictModuleBase,
    TensorDictSequential,
)
from torch import multiprocessing as mp, nn
from torchrl import service_backend
from torchrl._utils import (
    _make_ordinal_device,
    _replace_last,
    logger as torchrl_logger,
    prod,
    seed_generator,
)
from torchrl.collectors import (
    AsyncCollector,
    BaseCollector,
    Collector,
    MultiAsyncCollector,
    MultiSyncCollector,
    ProfileConfig,
    WeightUpdaterBase,
)
from torchrl.collectors._base import _ProfilerHook
from torchrl.collectors._constants import _Interruptor
from torchrl.collectors._multi_base import MultiCollector
from torchrl.collectors.distributed.generic import DistributedCollector
from torchrl.collectors.distributed.ray import _has_ray, RayCollector
from torchrl.collectors.distributed.rpc import RPCCollector

from torchrl.collectors.utils import (
    _device_shareable_across_processes,
    _make_policy_factory,
    _maybe_normalize_replay_buffer_tensordict_device,
    _traj_chunk_ends_done,
    _traj_emit,
    _traj_ingest,
    split_trajectories,
)
from torchrl.data import (
    Composite,
    LazyMemmapStorage,
    LazyTensorStorage,
    NonTensor,
    ReplayBuffer,
    SliceSampler,
    TensorSpec,
    Unbounded,
)
from torchrl.data.utils import CloudpickleWrapper
from torchrl.envs import (
    EnvBase,
    EnvCreator,
    InitTracker,
    ParallelEnv,
    PendulumEnv,
    SerialEnv,
    StepCounter,
    Transform,
)
from torchrl.envs.libs.gym import _has_gym, gym_backend, GymEnv, set_gym_backend
from torchrl.envs.llm.transforms import PolicyVersion
from torchrl.envs.transforms import Compose, TransformedEnv, VecNorm
from torchrl.envs.utils import (
    _aggregate_end_of_traj,
    check_env_specs,
    PARTIAL_MISSING_ERR,
)
from torchrl.modules import (
    Actor,
    GRUModule,
    NormalParamExtractor,
    OrnsteinUhlenbeckProcessModule,
    ProbabilisticActor,
    RandomPolicy,
    SafeModule,
    TanhNormal,
)
from torchrl.objectives.value import GAE
from torchrl.testing import (
    CARTPOLE_VERSIONED,
    check_rollout_consistency_multikey_env,
    generate_seeds,
    get_available_devices,
    get_default_devices,
    LSTMNet,
    PENDULUM_VERSIONED,
    retry,
)
from torchrl.testing.mocking_classes import (
    ContinuousActionVecMockEnv,
    CountingBatchedEnv,
    CountingEnv,
    CountingEnvCountPolicy,
    DiscreteActionConvMockEnv,
    DiscreteActionConvPolicy,
    DiscreteActionVecMockEnv,
    DiscreteActionVecPolicy,
    EnvThatErrorsAfter10Iters,
    EnvWithDynamicSpec,
    HeterogeneousCountingEnv,
    HeterogeneousCountingEnvPolicy,
    MockSerialEnv,
    MultiKeyCountingEnv,
    MultiKeyCountingEnvPolicy,
    NestedCountingEnv,
)
from torchrl.testing.modules import BiasModule, NonSerializableBiasModule
from torchrl.testing.mp_helpers import decorate_thread_sub_func
from torchrl.weight_update import (
    DistributedWeightSyncScheme,
    MultiProcessWeightSyncScheme,
    NoWeightSyncScheme,
    RayWeightSyncScheme,
    RPCWeightSyncScheme,
    SharedMemTransport,
    SharedMemWeightSyncScheme,
    WeightSyncScheme,
)
from torchrl.weight_update._ray import _weight_tensors
from torchrl.weight_update.utils import _weight_tensor_signature

# torch.set_default_dtype(torch.double)
IS_WINDOWS = sys.platform == "win32"
IS_OSX = sys.platform == "darwin"
PYTHON_3_10 = sys.version_info.major == 3 and sys.version_info.minor == 10
PYTHON_3_7 = sys.version_info.major == 3 and sys.version_info.minor == 7
TORCH_VERSION = version.parse(version.parse(torch.__version__).base_version)
_has_cuda = torch.cuda.is_available()


class _BlockingShutdownCollector(Collector):
    def shutdown(self, timeout=None, close_env=True, raise_on_error=True):
        time.sleep(60)


@pytest.mark.parametrize(
    ("backend", "scheme_cls"),
    [
        ("none", NoWeightSyncScheme),
        ("direct", NoWeightSyncScheme),
        ("shared", SharedMemWeightSyncScheme),
        ("thread", SharedMemWeightSyncScheme),
        ("process", MultiProcessWeightSyncScheme),
        ("multiprocessing", MultiProcessWeightSyncScheme),
        ("distributed", DistributedWeightSyncScheme),
        ("rpc", RPCWeightSyncScheme),
        ("ray", RayWeightSyncScheme),
    ],
)
def test_weight_sync_scheme_from_backend(backend, scheme_cls):
    scheme = WeightSyncScheme.from_backend(backend)
    assert isinstance(scheme, scheme_cls)


def test_weight_sync_scheme_from_backend_forwards_kwargs():
    scheme = WeightSyncScheme.from_backend("shared", sync=False)
    assert isinstance(scheme, SharedMemWeightSyncScheme)
    assert not scheme.sync


def test_weight_sync_scheme_from_backend_rejects_unknown():
    with pytest.raises(ValueError, match="Unsupported weight-sync backend"):
        WeightSyncScheme.from_backend("unknown")


class TestWeightSyncCPUStaging:
    """Weights on devices without cross-process sharing support (CUDA on
    Windows/WSL2, MPS anywhere) must be staged through CPU shared memory,
    otherwise they are silently received as zeros and can corrupt the
    sender's memory (https://github.com/pytorch/rl/issues/3985)."""

    def test_cpu_and_meta_always_shareable(self):
        assert _device_shareable_across_processes(torch.device("cpu"))
        assert _device_shareable_across_processes(torch.device("meta"))

    def test_mps_never_shareable(self):
        assert not _device_shareable_across_processes(torch.device("mps"))

    @pytest.mark.parametrize(
        "scheme_cls", [SharedMemWeightSyncScheme, MultiProcessWeightSyncScheme]
    )
    def test_params_map_stages_cuda_weights_without_ipc(self, monkeypatch, scheme_cls):
        import torchrl.collectors.utils as collector_utils

        monkeypatch.setattr(
            collector_utils, "_platform_supports_cuda_ipc", lambda: False
        )
        model = nn.Linear(2, 1)
        scheme = scheme_cls()
        with pytest.warns(UserWarning, match="staged through CPU shared memory"):
            params_map = scheme._get_params_map(
                model=model,
                devices=[torch.device("cuda:0"), torch.device("cuda:0")],
            )
        assert params_map[0] is params_map[1]
        for weights in params_map.values():
            assert weights.is_shared()
            for tensor in weights.values(True, True):
                assert tensor.device.type == "cpu"

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_params_map_keeps_cuda_weights_with_ipc(self, monkeypatch):
        import torchrl.collectors.utils as collector_utils

        monkeypatch.setattr(
            collector_utils, "_platform_supports_cuda_ipc", lambda: True
        )
        model = nn.Linear(2, 1)
        scheme = SharedMemWeightSyncScheme()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            params_map = scheme._get_params_map(
                model=model, devices=[torch.device("cuda:0")]
            )
        for tensor in params_map[0].values(True, True):
            assert tensor.device.type == "cuda"

    def test_params_map_cpu_weights_unchanged(self):
        model = nn.Linear(2, 1)
        scheme = SharedMemWeightSyncScheme()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            params_map = scheme._get_params_map(
                model=model, devices=[torch.device("cpu")]
            )
        for tensor in params_map[0].values(True, True):
            assert tensor.device.type == "cpu"

    def _run_staged_multicollector(self, device):
        """Collect on a device without cross-process sharing support and assert
        the #3985 regression stays fixed: the parent policy is not mutated and
        the workers act with the parent's weights (a worker that received zero
        or garbage weights would emit near-zero actions instead of ~bias)."""
        env_maker = ContinuousActionVecMockEnv
        policy = TensorDictModule(
            nn.LazyLinear(7), in_keys=["observation"], out_keys=["action"]
        )
        env = env_maker()
        policy(env.reset())
        with torch.no_grad():
            policy.module.bias.fill_(1000.0)
        policy = policy.to(device)
        weights_before = TensorDict.from_module(policy).data.cpu().clone()
        with pytest.warns(UserWarning, match="staged through CPU shared memory"):
            collector = MultiSyncCollector(
                [env_maker, env_maker],
                policy=policy,
                frames_per_batch=16,
                total_frames=32,
                policy_device=device,
                storing_device="cpu",
                env_device="cpu",
            )
        try:
            for data in collector:
                assert data.numel() == 16
                assert (data["action"] > 500.0).all()
                break
            weights_after = TensorDict.from_module(policy).data
            assert_allclose_td(weights_before, weights_after.cpu())
        finally:
            collector.shutdown()
            del collector

    @pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="needs an MPS device"
    )
    def test_multicollector_mps_policy(self):
        self._run_staged_multicollector(torch.device("mps"))

    @pytest.mark.gpu
    @pytest.mark.skipif(sys.platform != "win32", reason="needs Windows")
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_multicollector_windows_cuda_policy(self):
        self._run_staged_multicollector(torch.device("cuda:0"))


def test_ray_weight_sync_copy_preserves_config_and_resets_runtime():
    with pytest.warns(UserWarning, match="state_dict strategy is experimental"):
        scheme = RayWeightSyncScheme(strategy="state_dict", backend="nccl")
    scheme._future_option = "preserved"
    scheme._model_id = "policy"
    scheme._initialized_on_sender = True
    scheme.synchronized_on_sender = True
    rendezvous_id = scheme._rendezvous_id

    copied = scheme._copy_uninitialized()

    assert type(copied) is type(scheme)
    assert copied is not scheme
    assert copied.strategy_str == "state_dict"
    assert copied._backend == "nccl"
    assert copied._future_option == "preserved"
    assert not copied.initialized_on_sender
    assert not copied.synchronized_on_sender
    assert copied._model_id is None
    assert copied._rendezvous_id != rendezvous_id


def test_ray_weight_transport_uses_canonical_tensor_order():
    first = TensorDict({"second": torch.ones(2), "first": torch.zeros(1)})
    second = TensorDict({"first": torch.zeros(1), "second": torch.ones(2)})

    assert _weight_tensor_signature(first) == _weight_tensor_signature(second)
    tensors = _weight_tensors(first)
    torch.testing.assert_close(tensors[0], first["first"])
    torch.testing.assert_close(tensors[1], first["second"])


def test_missing_weight_update_path_raises():
    with pytest.raises(RuntimeError, match="No weight updater"):
        BaseCollector._maybe_fallback_update(object(), TensorDict())


def _clear_tensordict_device(tensordict: TensorDictBase) -> TensorDictBase:
    return tensordict.clear_device_()


@implement_for("torch", "2.5")
def has_mps():
    return torch.mps.is_available()


@implement_for("torch", None, "2.5")
def has_mps():  # noqa: F811
    return torch.backends.mps.is_available()


class WrappablePolicy(nn.Module):
    def __init__(self, out_features: int, multiple_outputs: bool = False):
        super().__init__()
        self.multiple_outputs = multiple_outputs
        self.linear = nn.LazyLinear(out_features)

    def forward(self, observation):
        output = self.linear(observation)
        if self.multiple_outputs:
            return output, output.sum(), output.min(), output.max()
        return output


class UnwrappablePolicy(nn.Module):
    def __init__(self, out_features: int):
        super().__init__()
        self.linear = nn.Linear(2, out_features)

    def forward(self, observation, other_stuff):
        return self.linear(observation), other_stuff.sum()


class ParametricPolicyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.param = torch.nn.Parameter(torch.randn(1, requires_grad=True))

    def forward(self, obs):
        max_obs = (obs == obs.max(dim=-1, keepdim=True)[0]).cumsum(-1).argmax(-1)
        k = obs.shape[-1]
        max_obs = (max_obs + 1) % k
        action = torch.nn.functional.one_hot(max_obs, k)
        return action


class ParametricPolicy(Actor):
    def __init__(self):
        super().__init__(
            ParametricPolicyNet(),
            in_keys=["observation"],
        )


class MockRandomPolicy(torch.nn.Module):
    def __init__(self, action_dim):
        super().__init__()
        self.action_dim = action_dim

    def forward(self, observation):
        return torch.randn(
            *observation.shape[:-1], self.action_dim, device=observation.device
        )


class DeterministicZeroPolicyNet(nn.Module):
    """A simple policy that always outputs action 0 (for discrete action spaces)."""

    def forward(self, observation):
        return torch.zeros(
            observation.shape[:-1], dtype=torch.long, device=observation.device
        )


class DeterministicZeroPolicy(Actor):
    """A deterministic policy that always outputs action 0.

    Useful for testing init_random_frames to distinguish from random actions.
    """

    def __init__(self):
        super().__init__(
            DeterministicZeroPolicyNet(),
            in_keys=["observation"],
        )


def make_make_env(env_name="conv"):
    def make_transformed_env(seed=None):
        if env_name == "conv":
            env = DiscreteActionConvMockEnv()
        elif env_name == "vec":
            env = DiscreteActionVecMockEnv()
        if seed is not None:
            env.set_seed(seed)
        return env

    return make_transformed_env


def dummypolicy_vec():
    policy = DiscreteActionVecPolicy()
    return policy


def dummypolicy_conv():
    policy = DiscreteActionConvPolicy()
    return policy


def make_policy(env):
    if env == "conv":
        return dummypolicy_conv()
    elif env == "vec":
        return dummypolicy_vec()
    else:
        raise NotImplementedError


def _pendulum_env_maker():
    return GymEnv(PENDULUM_VERSIONED())


# def _is_consistent_device_type(
#     device_type, policy_device_type, storing_device_type, tensordict_device_type
# ):
#     if storing_device_type is None:
#         if device_type is None:
#             if policy_device_type is None:
#                 return tensordict_device_type == "cpu"
#
#             return tensordict_device_type == policy_device_type
#
#         return tensordict_device_type == device_type
#
#     return tensordict_device_type == storing_device_type


class TestMakePolicyFactory:
    """Tests for _make_policy_factory and policy_factory list handling."""

    def test_make_policy_factory_with_sequence_uses_worker_idx(self):
        """Regression test: _make_policy_factory should use worker_idx to index into a Sequence."""

        # Create factories that return policies with different bias values
        def make_factory(bias_value):
            def factory():
                module = nn.Linear(3, 1, bias=True)
                with torch.no_grad():
                    module.weight.zero_()
                    module.bias.fill_(bias_value)
                return module

            return factory

        policy_factories = [make_factory(i) for i in range(3)]

        for worker_idx in range(3):
            policy = _make_policy_factory(
                policy=None,
                policy_factory=policy_factories,
                weight_sync_scheme=None,
                worker_idx=worker_idx,
            )
            # Each worker should get its own policy with correct bias
            assert policy.bias.item() == worker_idx

    def test_multi_collector_with_distinct_policy_factories(self):
        """Integration test: MultiSyncCollector with distinct policy factories per worker.

        Each factory creates a policy with a different bias (0, 1, 2).
        The collected actions should match the bias of each worker's policy.
        """
        # Get env specs to create properly sized policy
        dummy_env = ContinuousActionVecMockEnv()
        obs_size = dummy_env.observation_spec["observation"].shape[-1]
        action_size = dummy_env.action_spec.shape[-1]
        del dummy_env

        def make_policy_factory(bias_value, obs_size=obs_size, action_size=action_size):
            def factory():
                module = nn.Linear(obs_size, action_size, bias=True)
                with torch.no_grad():
                    module.weight.zero_()
                    module.bias.fill_(float(bias_value))
                return TensorDictModule(
                    module, in_keys=["observation"], out_keys=["action"]
                )

            return factory

        # 3 workers with policies outputting 0, 1, 2 respectively
        policy_factories = [make_policy_factory(i) for i in range(3)]

        collector = MultiSyncCollector(
            create_env_fn=[ContinuousActionVecMockEnv] * 3,
            policy_factory=policy_factories,
            frames_per_batch=30,  # 10 per worker
            total_frames=30,
            cat_results="stack",
        )

        try:
            for data in collector:
                # data shape: [num_workers, frames_per_worker, ...]
                actions = data["action"]
                for worker_idx in range(3):
                    worker_actions = actions[worker_idx]
                    expected_value = float(worker_idx)
                    assert torch.allclose(
                        worker_actions, torch.full_like(worker_actions, expected_value)
                    ), f"Worker {worker_idx} actions should be {expected_value}, got {worker_actions}"
                break
        finally:
            collector.shutdown()

    def test_per_worker_weight_sync_with_distinct_factories(self):
        """Test per-worker weight synchronization with distinct policy factories.

        Each worker has its own policy factory. After initial collection, we update
        individual worker weights and verify the changes take effect.
        """
        # Get env specs to create properly sized policy
        dummy_env = ContinuousActionVecMockEnv()
        obs_size = dummy_env.observation_spec["observation"].shape[-1]
        action_size = dummy_env.action_spec.shape[-1]
        del dummy_env

        def make_policy_factory(bias_value, obs_size=obs_size, action_size=action_size):
            def factory():
                module = nn.Linear(obs_size, action_size, bias=True)
                with torch.no_grad():
                    module.weight.zero_()
                    module.bias.fill_(float(bias_value))
                return TensorDictModule(
                    module, in_keys=["observation"], out_keys=["action"]
                )

            return factory

        # 3 workers with policies outputting 0, 1, 2 respectively
        policy_factories = [make_policy_factory(i) for i in range(3)]

        collector = MultiSyncCollector(
            create_env_fn=[ContinuousActionVecMockEnv] * 3,
            policy_factory=policy_factories,
            weight_sync_schemes={
                "policy": SharedMemWeightSyncScheme(per_worker_weights=True)
            },
            frames_per_batch=30,  # 10 per worker
            total_frames=90,  # 3 batches
            cat_results="stack",
        )

        try:
            # First batch: verify initial per-worker outputs
            data_iter = iter(collector)
            data = next(data_iter)
            actions = data["action"]
            for worker_idx in range(3):
                worker_actions = actions[worker_idx]
                expected_value = float(worker_idx)
                assert torch.allclose(
                    worker_actions, torch.full_like(worker_actions, expected_value)
                ), f"Initial: Worker {worker_idx} actions should be {expected_value}"

            # Update worker 0's weights to output 10 instead of 0
            new_weights_w0 = TensorDict(
                {
                    "module": {
                        "weight": torch.zeros(action_size, obs_size),
                        "bias": torch.full((action_size,), 10.0),
                    }
                }
            )
            collector.update_policy_weights_({0: new_weights_w0})

            # Second batch: verify worker 0 now outputs 10, others unchanged
            data = next(data_iter)
            actions = data["action"]

            # Worker 0 should now output 10
            assert torch.allclose(
                actions[0], torch.full_like(actions[0], 10.0)
            ), f"After update: Worker 0 actions should be 10.0, got {actions[0]}"

            # Workers 1 and 2 should still output their original values
            assert torch.allclose(
                actions[1], torch.full_like(actions[1], 1.0)
            ), "After update: Worker 1 actions should still be 1.0"
            assert torch.allclose(
                actions[2], torch.full_like(actions[2], 2.0)
            ), "After update: Worker 2 actions should still be 2.0"

        finally:
            collector.shutdown()

    def test_per_worker_weight_sync_multiple_workers_update(self):
        """Test updating multiple workers' weights at once with distinct factories."""
        # Get env specs to create properly sized policy
        dummy_env = ContinuousActionVecMockEnv()
        obs_size = dummy_env.observation_spec["observation"].shape[-1]
        action_size = dummy_env.action_spec.shape[-1]
        del dummy_env

        def make_policy_factory(bias_value, obs_size=obs_size, action_size=action_size):
            def factory():
                module = nn.Linear(obs_size, action_size, bias=True)
                with torch.no_grad():
                    module.weight.zero_()
                    module.bias.fill_(float(bias_value))
                return TensorDictModule(
                    module, in_keys=["observation"], out_keys=["action"]
                )

            return factory

        # 3 workers with policies outputting 0, 1, 2 respectively
        policy_factories = [make_policy_factory(i) for i in range(3)]

        collector = MultiSyncCollector(
            create_env_fn=[ContinuousActionVecMockEnv] * 3,
            policy_factory=policy_factories,
            weight_sync_schemes={
                "policy": SharedMemWeightSyncScheme(per_worker_weights=True)
            },
            frames_per_batch=30,
            total_frames=60,
            cat_results="stack",
        )

        try:
            data_iter = iter(collector)
            next(data_iter)  # First batch with initial weights

            # Update all workers at once with new values
            new_weights = {
                0: TensorDict(
                    {
                        "module": {
                            "weight": torch.zeros(action_size, obs_size),
                            "bias": torch.full((action_size,), 100.0),
                        }
                    }
                ),
                1: TensorDict(
                    {
                        "module": {
                            "weight": torch.zeros(action_size, obs_size),
                            "bias": torch.full((action_size,), 200.0),
                        }
                    }
                ),
                2: TensorDict(
                    {
                        "module": {
                            "weight": torch.zeros(action_size, obs_size),
                            "bias": torch.full((action_size,), 300.0),
                        }
                    }
                ),
            }
            collector.update_policy_weights_(new_weights)

            # Second batch: verify all workers have updated weights
            data = next(data_iter)
            actions = data["action"]

            assert torch.allclose(
                actions[0], torch.full_like(actions[0], 100.0)
            ), "Worker 0 should output 100.0"
            assert torch.allclose(
                actions[1], torch.full_like(actions[1], 200.0)
            ), "Worker 1 should output 200.0"
            assert torch.allclose(
                actions[2], torch.full_like(actions[2], 300.0)
            ), "Worker 2 should output 300.0"

        finally:
            collector.shutdown()


class TestRandomPolicyLazyInit:
    """Tests for lazy initialization of ``RandomPolicy`` from the env's action_spec."""

    def test_standalone_random_policy_requires_spec(self):
        """Calling a spec-less ``RandomPolicy`` outside a collector raises a clear error."""
        pol = RandomPolicy()
        assert pol.action_spec is None
        with pytest.raises(RuntimeError, match="action_spec is not set"):
            pol(TensorDict())

    def test_set_action_spec_from_env_is_idempotent(self):
        """``set_action_spec_from_env`` only fills the spec when unset."""
        env = ContinuousActionVecMockEnv()
        pol = RandomPolicy()
        pol.set_action_spec_from_env(env)
        assert pol.action_spec is not None
        first_spec = pol.action_spec
        # Second call is a no-op — should not overwrite
        pol.set_action_spec_from_env(env)
        assert pol.action_spec is first_spec

    def test_sync_collector_lazy_policy_instance(self):
        """``Collector(env, RandomPolicy())`` fills the spec from the env."""
        pol = RandomPolicy()
        env = ContinuousActionVecMockEnv()
        collector = Collector(
            env,
            policy=pol,
            total_frames=20,
            frames_per_batch=10,
        )
        try:
            # Spec is filled by the collector, the user's policy instance is mutated.
            assert pol.action_spec is not None
            data = next(iter(collector))
            assert "action" in data.keys()
            assert data["action"].shape[-1] == env.full_action_spec["action"].shape[-1]
        finally:
            collector.shutdown()

    def test_sync_collector_lazy_policy_factory(self):
        """``policy_factory=RandomPolicy`` (returning a spec-less instance) also works."""
        collector = Collector(
            ContinuousActionVecMockEnv,
            policy_factory=RandomPolicy,
            total_frames=20,
            frames_per_batch=10,
        )
        try:
            data = next(iter(collector))
            assert "action" in data.keys()
        finally:
            collector.shutdown()

    def test_multi_sync_collector_lazy_policy_instance(self):
        """Multi-worker collectors inherit the lazy-init path via the inner ``Collector``."""
        collector = MultiSyncCollector(
            [ContinuousActionVecMockEnv, ContinuousActionVecMockEnv],
            policy=RandomPolicy(),
            total_frames=40,
            frames_per_batch=20,
        )
        try:
            data = next(iter(collector))
            assert "action" in data.keys()
        finally:
            collector.shutdown()

    def test_explicit_spec_still_works(self):
        """Passing an explicit ``action_spec`` keeps the original behavior unchanged."""
        env = ContinuousActionVecMockEnv()
        pol = RandomPolicy(env.full_action_spec)
        td = pol(TensorDict())
        assert "action" in td.keys()


class TestCollectorGeneric:
    def test_public_signature(self):
        signature = inspect.signature(Collector)
        assert "self" not in signature.parameters
        assert signature.parameters["backend"].default is None
        assert signature.parameters["backend_options"].default is None
        assert signature.parameters["num_collectors"].default is None
        assert signature.parameters["sync"].default is None

    @pytest.mark.parametrize(
        ("backend", "target_path"),
        [
            ("process", "torchrl.collectors._multi_base.MultiCollector"),
            ("multiprocessing", "torchrl.collectors._multi_base.MultiCollector"),
            ("ray", "torchrl.collectors.distributed.ray.RayCollector"),
            ("rpc", "torchrl.collectors.distributed.rpc.RPCCollector"),
            (
                "distributed",
                "torchrl.collectors.distributed.generic.DistributedCollector",
            ),
            (
                "submitit",
                "torchrl.collectors.distributed.generic.DistributedCollector",
            ),
        ],
    )
    def test_backend_dispatch(self, backend, target_path):
        sentinel = object()
        with patch(target_path) as target:
            target.return_value = sentinel
            result = Collector(
                ContinuousActionVecMockEnv,
                backend=backend,
                backend_options={"test_backend_option": 1},
                num_collectors=2,
                frames_per_batch=20,
                total_frames=20,
            )

        assert result is sentinel
        call_args, call_kwargs = target.call_args
        assert call_args[0] == [
            ContinuousActionVecMockEnv,
            ContinuousActionVecMockEnv,
        ]
        assert call_kwargs["sync"] is False
        assert call_kwargs["test_backend_option"] == 1
        if backend == "ray":
            assert call_kwargs["num_collectors"] == 2
        if backend == "submitit":
            assert call_kwargs["launcher"] == "submitit"

    def test_context_backend_dispatch(self):
        sentinel = object()
        with patch("torchrl.collectors.distributed.rpc.RPCCollector") as target:
            target.return_value = sentinel
            with service_backend("rpc"):
                result = Collector(
                    ContinuousActionVecMockEnv,
                    num_collectors=2,
                    frames_per_batch=20,
                    total_frames=20,
                )
        assert result is sentinel
        assert target.call_args.kwargs["sync"] is False

    def test_submitit_delayed_forwards_worker_configuration(self):
        policy = object()
        policy_factory = object()
        weight_sync_schemes = {"policy": object()}
        collector_kwargs = {"device": None}
        collector = Mock(
            env_constructors=[ContinuousActionVecMockEnv],
            num_workers=1,
            num_workers_per_collector=1,
            backend="gloo",
            collector_class=Collector,
            policy=policy,
            policy_factory=[policy_factory],
            collector_kwargs=[collector_kwargs],
            _sync=False,
            _frames_per_batch_corrected=7,
            _weight_sync_schemes=weight_sync_schemes,
        )
        scattered_objects = None

        def capture_scatter(output_list, objects, src):
            nonlocal scattered_objects
            assert output_list == [None]
            assert src == 0
            scattered_objects = objects

        with patch.object(
            distributed_generic.torch.distributed,
            "scatter_object_list",
            side_effect=capture_scatter,
        ):
            DistributedCollector._init_worker_dist_submitit_delayed(collector)

        collector._init_master_dist.assert_called_once_with(2, "gloo")
        payload = scattered_objects[1]
        assert payload["policy_factory"] is policy_factory
        assert payload["weight_sync_schemes"] is weight_sync_schemes

        store = object()

        def replay_scatter(output_list, objects, src):
            assert objects == [None, None]
            assert src == 0
            output_list[0] = payload

        with (
            patch.object(distributed_generic, "_node_init_dist", return_value=store),
            patch.object(
                distributed_generic.torch.distributed,
                "scatter_object_list",
                side_effect=replay_scatter,
            ),
            patch.object(distributed_generic, "_run_collector") as run_collector,
        ):
            distributed_generic._distributed_init_delayed(
                rank=1,
                backend="gloo",
                rank0_ip="127.0.0.1",
                tcpport=29500,
                world_size=2,
            )

        run_collector.assert_called_once_with(
            _store=store,
            sync=False,
            collector_class=Collector,
            num_workers=1,
            env_make=payload["env_make"],
            policy=policy,
            policy_factory=policy_factory,
            frames_per_batch=7,
            collector_kwargs=collector_kwargs,
            weight_sync_schemes=weight_sync_schemes,
            verbose=False,
        )

    def test_explicit_direct_backend_overrides_context(self):
        with service_backend("ray"):
            collector = Collector(
                ContinuousActionVecMockEnv,
                backend="direct",
                frames_per_batch=20,
                total_frames=20,
            )
        try:
            assert type(collector) is Collector
        finally:
            collector.shutdown()

    def test_ray_backend_rejects_direct_replay_buffer(self):
        replay = ReplayBuffer()
        try:
            with pytest.raises(
                TypeError, match="cannot be shared with distant Ray actors"
            ):
                Collector(
                    ContinuousActionVecMockEnv,
                    backend="ray",
                    replay_buffer=replay,
                    frames_per_batch=20,
                )
        finally:
            replay.shutdown()

    def test_concrete_default_divergences_are_pinned(self):
        collector_parameters = inspect.signature(Collector.__init__).parameters
        expected = {
            MultiCollector: set(),
            RayCollector: {
                "init_random_frames",
                "max_frames_per_traj",
                "no_cuda_sync",
                "split_trajs",
            },
            RPCCollector: {
                "init_random_frames",
                "max_frames_per_traj",
                "split_trajs",
            },
            DistributedCollector: {
                "init_random_frames",
                "max_frames_per_traj",
                "split_trajs",
            },
        }
        ignored = {
            "self",
            "backend",
            "backend_options",
            "num_collectors",
            "sync",
            "kwargs",
        }
        for target, expected_divergences in expected.items():
            target_parameters = inspect.signature(target.__init__).parameters
            divergences = {
                name
                for name, parameter in collector_parameters.items()
                if name not in ignored
                and parameter.default is not inspect.Parameter.empty
                and name in target_parameters
                and target_parameters[name].default != parameter.default
            }
            assert divergences == expected_divergences

    def test_sequence_inference_and_options_are_not_mutated(self):
        options = {"remote_configs": {"num_cpus": 1}}
        with patch("torchrl.collectors.distributed.ray.RayCollector") as target:
            Collector(
                [ContinuousActionVecMockEnv, ContinuousActionVecMockEnv],
                backend="ray",
                backend_options=options,
                frames_per_batch=20,
            )
        assert target.call_args.kwargs["num_collectors"] == 2
        assert options == {"remote_configs": {"num_cpus": 1}}

        with patch(
            "torchrl.collectors.distributed.generic.DistributedCollector"
        ) as target:
            Collector(
                ContinuousActionVecMockEnv,
                backend="distributed",
                backend_options={"backend": "gloo", "launcher": "mp"},
                frames_per_batch=20,
            )
        assert target.call_args.kwargs["backend"] == "gloo"
        assert target.call_args.kwargs["launcher"] == "mp"

        direct = Collector(
            [ContinuousActionVecMockEnv],
            backend="direct",
            num_collectors=1,
            frames_per_batch=20,
        )
        try:
            assert type(direct) is Collector
        finally:
            direct.shutdown()

    def test_backend_dispatch_validation(self):
        with pytest.raises(ValueError, match="does not match"):
            Collector(
                [ContinuousActionVecMockEnv],
                backend="process",
                num_collectors=2,
                frames_per_batch=20,
            )
        with pytest.raises(ValueError, match="duplicate"):
            Collector(
                ContinuousActionVecMockEnv,
                backend="ray",
                backend_options={"remote_configs": {}},
                remote_configs={},
                frames_per_batch=20,
            )
        with pytest.raises(ValueError, match="reserved"):
            Collector(
                ContinuousActionVecMockEnv,
                backend="process",
                backend_options={"sync": True},
                frames_per_batch=20,
            )
        with pytest.raises(ValueError, match="at most one"):
            Collector(
                ContinuousActionVecMockEnv,
                backend="direct",
                num_collectors=2,
                frames_per_batch=20,
            )
        with pytest.raises(ValueError, match="exactly one"):
            Collector(
                [ContinuousActionVecMockEnv, ContinuousActionVecMockEnv],
                backend="direct",
                frames_per_batch=20,
            )
        with pytest.raises(ValueError, match="positive integer"):
            Collector(
                ContinuousActionVecMockEnv,
                backend="process",
                num_collectors=0,
                frames_per_batch=20,
            )
        with pytest.raises(TypeError, match="positive integer"):
            Collector(
                ContinuousActionVecMockEnv,
                backend="process",
                num_collectors=True,
                frames_per_batch=20,
            )
        with pytest.raises(ValueError, match="duplicate"):
            Collector(
                ContinuousActionVecMockEnv,
                None,
                backend="process",
                backend_options={"policy": None},
                frames_per_batch=20,
            )
        with service_backend("thread"):
            with pytest.raises(
                ValueError, match="enclosing torchrl.service_backend context"
            ):
                Collector(
                    ContinuousActionVecMockEnv,
                    frames_per_batch=20,
                )
        with pytest.raises(ValueError, match="requires launcher='submitit'"):
            Collector(
                ContinuousActionVecMockEnv,
                backend="submitit",
                backend_options={"launcher": "mp"},
                frames_per_batch=20,
            )
        with pytest.raises(TypeError, match="at most"):
            Collector(
                ContinuousActionVecMockEnv,
                None,
                3,
                backend="process",
                frames_per_batch=20,
            )

    def test_process_backend_smoke_and_context_isolation(self):
        with service_backend("process"):
            collector = Collector(
                ContinuousActionVecMockEnv,
                num_collectors=2,
                sync=True,
                frames_per_batch=20,
                total_frames=20,
            )
            try:
                assert isinstance(collector, MultiSyncCollector)
                assert not isinstance(collector, Collector)
                batch = next(iter(collector))
                assert batch.numel() == 20
            finally:
                collector.shutdown()

    def test_multiprocess_shutdown_is_bounded_and_idempotent(self):
        collector = MultiSyncCollector(
            [ContinuousActionVecMockEnv, ContinuousActionVecMockEnv],
            collector_class=_BlockingShutdownCollector,
            frames_per_batch=20,
            total_frames=-1,
            cat_results="stack",
        )
        procs = list(collector.procs)
        try:
            start = time.monotonic()
            collector.shutdown(timeout=0.5)
            elapsed = time.monotonic() - start
            collector.shutdown(timeout=0.5)

            assert elapsed < 1.0
            assert all(not proc.is_alive() for proc in procs)
        finally:
            for proc in procs:
                if not proc._closed and proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=5)

    def test_multiprocess_shutdown_tolerates_dead_worker(self):
        collector = MultiSyncCollector(
            [ContinuousActionVecMockEnv, ContinuousActionVecMockEnv],
            frames_per_batch=20,
            total_frames=-1,
            cat_results="stack",
        )
        procs = list(collector.procs)
        procs[0].terminate()
        procs[0].join(timeout=5)
        try:
            collector.shutdown(timeout=2)
            collector.shutdown(timeout=2)
            assert all(not proc.is_alive() for proc in procs)
        finally:
            for proc in procs:
                if not proc._closed and proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=5)

    def test_worker_disconnect_runs_collector_cleanup(self):
        inner_collector = Mock()

        def disconnect(*args, _inner_collector_ref, **kwargs):
            _inner_collector_ref.append(inner_collector)
            raise EOFError

        with patch(
            "torchrl.collectors._runner._main_async_collector_impl",
            side_effect=disconnect,
        ):
            torchrl.collectors._runner._main_async_collector()

        inner_collector.shutdown.assert_called_once_with()

        with patch(
            "torchrl.collectors._runner._main_async_collector_impl",
            side_effect=ConnectionError("unexpected worker failure"),
        ):
            with pytest.raises(ConnectionError, match="unexpected worker failure"):
                torchrl.collectors._runner._main_async_collector()

    def test_collector_without_traj_ids(self):
        env = CountingEnv(max_steps=3)
        collector = Collector(
            env,
            policy=RandomPolicy(env.action_spec),
            total_frames=4,
            frames_per_batch=4,
            track_traj_ids=False,
        )
        try:
            data = next(iter(collector))
        finally:
            collector.shutdown()

        assert "collector" not in data.keys()

    @pytest.mark.parametrize("num_env", [1, 2])
    # 1226: for efficiency, we just test vec, not "conv"
    @pytest.mark.parametrize("env_name", ["vec"])
    def test_collector_batch_size(
        self, num_env, env_name, seed=100, num_workers=2, frames_per_batch=20
    ):
        """Tests that there are 'frames_per_batch' frames in each batch of a collection."""
        if num_env == 3 and IS_WINDOWS:
            pytest.skip(
                "Test timeout (> 10 min) on CI pipeline Windows machine with GPU"
            )
        if num_env == 1:

            def env_fn():
                env = make_make_env(env_name)()
                return env

        else:

            def env_fn():
                # 1226: For efficiency, we don't use Parallel but Serial
                # env = ParallelEnv(
                env = SerialEnv(
                    num_workers=num_env, create_env_fn=make_make_env(env_name)
                )
                return env

        policy = make_policy(env_name)

        torch.manual_seed(0)
        np.random.seed(0)

        ccollector = MultiAsyncCollector(
            create_env_fn=[env_fn for _ in range(num_workers)],
            policy=policy,
            frames_per_batch=frames_per_batch,
            max_frames_per_traj=1000,
            total_frames=frames_per_batch * 100,
        )
        try:
            ccollector.set_seed(seed)
            for i, b in enumerate(ccollector):
                assert b.numel() == -(-frames_per_batch // num_env) * num_env
                if i == 5:
                    break
            assert b.names[-1] == "time"
        finally:
            ccollector.shutdown()

        ccollector = MultiSyncCollector(
            create_env_fn=[env_fn for _ in range(num_workers)],
            policy=policy,
            frames_per_batch=frames_per_batch,
            max_frames_per_traj=1000,
            total_frames=frames_per_batch * 100,
            cat_results="stack",
        )
        try:
            ccollector.set_seed(seed)
            for i, b in enumerate(ccollector):
                assert (
                    b.numel()
                    == -(-frames_per_batch // num_env // num_workers)
                    * num_env
                    * num_workers
                )
                if i == 5:
                    break
            assert b.names[-1] == "time"
        finally:
            ccollector.shutdown()
            del ccollector

    @pytest.mark.parametrize("num_env", [1, 2])
    @pytest.mark.parametrize("env_name", ["conv", "vec"])
    def test_collector_consistency(self, num_env, env_name, seed=100):
        """Tests that a rollout gathered with env.rollout matches one gathered with the collector."""
        if num_env == 1:

            def env_fn(seed):
                env = make_make_env(env_name)()
                env.set_seed(seed)
                return env

        else:

            def env_fn(seed):
                env = ParallelEnv(
                    num_workers=num_env,
                    create_env_fn=make_make_env(env_name),
                    create_env_kwargs=[
                        {"seed": s} for s in generate_seeds(seed, num_env)
                    ],
                )
                return env

        policy = make_policy(env_name)

        torch.manual_seed(0)
        np.random.seed(0)

        # Get a single rollout with dummypolicy
        env = env_fn(seed)
        env = TransformedEnv(env, StepCounter(20))
        rollout1a = env.rollout(policy=policy, max_steps=50, auto_reset=True)
        env.set_seed(seed)
        rollout1b = env.rollout(policy=policy, max_steps=50, auto_reset=True)
        rollout2 = env.rollout(policy=policy, max_steps=50, auto_reset=True)
        try:
            assert_allclose_td(rollout1a, rollout1b)
            with pytest.raises(AssertionError):
                assert_allclose_td(rollout1a, rollout2)
        finally:
            env.close()

        collector = Collector(
            create_env_fn=env_fn,
            create_env_kwargs={"seed": seed},
            policy=policy,
            frames_per_batch=20 * num_env,
            max_frames_per_traj=20,
            total_frames=200,
            device="cpu",
        )
        collector_iter = iter(collector)
        b1 = next(collector_iter)
        b2 = next(collector_iter)

        # if num_env == 1:
        #     # rollouts collected through DataCollector are padded using pad_sequence, which introduces a first dimension
        #     rollout1a = rollout1a.unsqueeze(0)
        try:
            with pytest.raises(AssertionError):
                assert_allclose_td(b1, b2)
            assert (
                rollout1a.batch_size == b1.batch_size
            ), f"got batch_size {rollout1a.batch_size} and {b1.batch_size}"
            assert_allclose_td(rollout1a, b1.select(*rollout1a.keys(True, True)))
        finally:
            collector.shutdown()

    @pytest.mark.skipif(not _has_gym, reason="gym library is not installed")
    @pytest.mark.parametrize("parallel", [False, True])
    @pytest.mark.parametrize(
        "constr",
        [
            functools.partial(split_trajectories, prefix="collector"),
            functools.partial(split_trajectories),
            functools.partial(
                split_trajectories, trajectory_key=("collector", "traj_ids")
            ),
        ],
    )
    def test_collector_env_reset(self, constr, parallel):
        torch.manual_seed(0)

        def make_env():
            # This is currently necessary as the methods in GymWrapper may have mismatching backend
            # versions.
            with set_gym_backend(gym_backend()):
                return TransformedEnv(
                    GymEnv(CARTPOLE_VERSIONED(), frame_skip=4), StepCounter()
                )

        if parallel:
            env = ParallelEnv(2, make_env)
        else:
            env = SerialEnv(2, make_env)
        try:
            # env = SerialEnv(2, lambda: GymEnv("CartPole-v1", frame_skip=4))
            env.set_seed(0)
            collector = Collector(
                env,
                policy=None,
                total_frames=2001,
                frames_per_batch=2000,
                split_trajs=False,
            )
            for _data in collector:
                break
            steps = _data["next", "step_count"][..., 1:, :]
            done = _data["next", "done"][..., :-1, :]
            # we don't want just one done
            assert done.sum() > 3
            # check that after a done, the next step count is always 1
            assert (steps[done] == 1).all()
            # check that if the env is not done, the next step count is > 1
            assert (steps[~done] > 1).all()
            # check that if step is 1, then the env was done before
            assert (steps == 1)[done].all()
            # check that split traj has reasonable reward structure
            _data = constr(_data)
            assert _data["next", "reward"].sum(-2).min() >= 0
        finally:
            env.close()
            del env

    @pytest.mark.parametrize(
        "break_when_any_done,break_when_all_done",
        [[True, False], [False, True], [False, False]],
    )
    @pytest.mark.parametrize("n_envs", [1, 4])
    def test_collector_outplace_policy(
        self, n_envs, break_when_any_done, break_when_all_done
    ):
        def policy_inplace(td):
            td.set("action", torch.ones(td.shape + (1,)))
            return td

        def policy_outplace(td):
            return td.empty().set("action", torch.ones(td.shape + (1,)))

        if n_envs == 1:
            env = CountingEnv(10)
        else:
            env = SerialEnv(
                n_envs,
                [functools.partial(CountingEnv, 10 + i) for i in range(n_envs)],
            )
        env.reset()
        c_inplace = Collector(
            env, policy_inplace, frames_per_batch=10, total_frames=100
        )
        d_inplace = torch.cat(list(c_inplace), dim=0)
        env.reset()
        c_outplace = Collector(
            env, policy_outplace, frames_per_batch=10, total_frames=100
        )
        d_outplace = torch.cat(list(c_outplace), dim=0)
        assert_allclose_td(d_inplace, d_outplace)

    @pytest.mark.skipif(not _has_gym, reason="test designed with GymEnv")
    @pytest.mark.parametrize(
        "collector_class",
        [
            Collector,
            MultiAsyncCollector,
            functools.partial(MultiSyncCollector, cat_results="stack"),
        ],
    )
    @pytest.mark.parametrize("init_random_frames", [0, 50])  # 1226: faster execution
    @pytest.mark.parametrize(
        "explicit_spec,split_trajs", [[True, True], [False, False]]
    )  # 1226: faster execution
    def test_collector_output_keys(
        self, collector_class, init_random_frames, explicit_spec, split_trajs
    ):
        out_features = 1
        hidden_size = 12
        total_frames = 200
        frames_per_batch = 20
        num_envs = 3

        net = LSTMNet(
            out_features,
            {"input_size": hidden_size, "hidden_size": hidden_size},
            {"out_features": hidden_size},
        )

        policy_kwargs = {
            "module": net,
            "in_keys": ["observation", "hidden1", "hidden2"],
            "out_keys": [
                "action",
                "hidden1",
                "hidden2",
                ("next", "hidden1"),
                ("next", "hidden2"),
            ],
        }
        if explicit_spec:
            hidden_spec = Unbounded((1, hidden_size))
            policy_kwargs["spec"] = Composite(
                action=Unbounded(),
                hidden1=hidden_spec,
                hidden2=hidden_spec,
                next=Composite(hidden1=hidden_spec, hidden2=hidden_spec),
            )

        policy = SafeModule(**policy_kwargs)

        env_maker = _pendulum_env_maker

        policy(env_maker().reset())

        collector_kwargs = {
            "create_env_fn": env_maker,
            "policy": policy,
            "total_frames": total_frames,
            "frames_per_batch": frames_per_batch,
            "init_random_frames": init_random_frames,
            "split_trajs": split_trajs,
        }

        if collector_class is not Collector:
            collector_kwargs["create_env_fn"] = [
                collector_kwargs["create_env_fn"] for _ in range(num_envs)
            ]

        collector = collector_class(**collector_kwargs)

        keys = {
            "action",
            "done",
            "collector",
            "hidden1",
            "hidden2",
            ("next", "hidden1"),
            ("next", "hidden2"),
            ("next", "observation"),
            ("next", "done"),
            ("next", "reward"),
            "next",
            "observation",
            ("collector", "traj_ids"),
        }
        if split_trajs:
            keys.add(("collector", "mask"))

        keys.add(("next", "terminated"))
        keys.add("terminated")
        keys.add(("next", "truncated"))
        keys.add("truncated")
        b = next(iter(collector))

        assert set(b.keys(True)) == keys
        collector.shutdown()
        del collector

    @pytest.mark.parametrize(
        "collector_class",
        [
            functools.partial(MultiSyncCollector, cat_results="stack"),
            MultiAsyncCollector,
            Collector,
        ],
    )
    def test_collector_reloading(self, collector_class):
        def make_env():
            return ContinuousActionVecMockEnv()

        dummy_env = make_env()
        obs_spec = dummy_env.observation_spec["observation"]
        policy_module = nn.Linear(obs_spec.shape[-1], dummy_env.action_spec.shape[-1])
        policy = Actor(policy_module, spec=dummy_env.action_spec)
        policy_explore = TensorDictSequential(
            policy, OrnsteinUhlenbeckProcessModule(spec=policy.spec)
        )

        collector_kwargs = {
            "create_env_fn": make_env,
            "policy": policy_explore,
            "frames_per_batch": 30,
            "total_frames": 90,
        }
        if collector_class is not Collector:
            collector_kwargs["create_env_fn"] = [
                collector_kwargs["create_env_fn"] for _ in range(3)
            ]

        collector = collector_class(**collector_kwargs)
        for i, _ in enumerate(collector):
            if i == 3:
                break
        collector_frames = collector._frames
        collector_iter = collector._iter
        collector_state_dict = collector.state_dict()
        saved_traj_id = collector_state_dict["traj_pool"]["traj_id"].item()
        collector.shutdown()

        collector = collector_class(**collector_kwargs)
        collector.load_state_dict(collector_state_dict)
        assert collector._frames == collector_frames
        assert collector._iter == collector_iter
        assert collector.state_dict()["traj_pool"]["traj_id"].item() > saved_traj_id
        for _ in enumerate(collector):
            raise AssertionError
        collector.shutdown()
        del collector

    @pytest.mark.skipif(
        sys.version_info >= (3, 11),
        reason="Nested spawned multiprocessed is currently failing in python 3.11. "
        "See https://github.com/python/cpython/pull/108568 for info and fix.",
    )
    @pytest.mark.skipif(
        TORCH_VERSION < version.parse("2.8.0"),
        reason="VecNorm shared memory synchronization requires PyTorch >= 2.8 "
        "when using spawn multiprocessing start method with file_system sharing strategy.",
    )
    @pytest.mark.skipif(not _has_gym, reason="test designed with GymEnv")
    @pytest.mark.parametrize("static_seed", [True, False])
    def test_collector_vecnorm_envcreator(self, static_seed):
        """
        High level test of the following pipeline:
         (1) Design a function that creates an environment with VecNorm
         (2) Wrap that function in an EnvCreator to instantiate the shared tensordict
         (3) Create a ParallelEnv that dispatches this env across workers
         (4) Run several ParallelEnv synchronously
        The function tests that the tensordict gathered from the workers match at certain moments in time, and that they
        are modified after the collector is run for more steps.

        """
        num_envs = 4
        env_make = EnvCreator(
            lambda: TransformedEnv(GymEnv(PENDULUM_VERSIONED()), VecNorm())
        )
        env_make = ParallelEnv(num_envs, env_make)

        policy = RandomPolicy(env_make.action_spec)
        num_data_collectors = 2
        c = MultiSyncCollector(
            [env_make] * num_data_collectors,
            policy=policy,
            total_frames=int(1e6),
            frames_per_batch=200,
            cat_results="stack",
        )

        init_seed = 0
        new_seed = c.set_seed(init_seed, static_seed=static_seed)
        if static_seed:
            assert new_seed == init_seed
        else:
            assert new_seed != init_seed

        seed = init_seed
        for _ in range(num_envs * num_data_collectors):
            seed = seed_generator(seed)
        if not static_seed:
            assert new_seed == seed
        else:
            assert new_seed != seed

        c_iter = iter(c)
        next(c_iter)
        next(c_iter)

        s = c.state_dict()

        td1 = (
            TensorDict(s["worker0"]["env_state_dict"]["worker3"]["_extra_state"])
            .unflatten_keys(VecNorm.SEP)
            .clone()
        )
        td2 = (
            TensorDict(s["worker1"]["env_state_dict"]["worker0"]["_extra_state"])
            .unflatten_keys(VecNorm.SEP)
            .clone()
        )
        assert (td1 == td2).all()

        next(c_iter)
        next(c_iter)

        s = c.state_dict()

        td3 = (
            TensorDict(s["worker0"]["env_state_dict"]["worker3"]["_extra_state"])
            .unflatten_keys(VecNorm.SEP)
            .clone()
        )
        td4 = (
            TensorDict(s["worker1"]["env_state_dict"]["worker0"]["_extra_state"])
            .unflatten_keys(VecNorm.SEP)
            .clone()
        )
        assert (td3 == td4).all()
        assert (td1 != td4).any()
        c.shutdown()
        del c

    @pytest.mark.parametrize("num_env", [1, 2])
    @pytest.mark.parametrize("env_name", ["conv", "vec"])
    def test_concurrent_collector_consistency(self, num_env, env_name, seed=40):
        if num_env == 1:

            def env_fn(seed):
                env = make_make_env(env_name)()
                env.set_seed(seed)
                return env

        else:

            def env_fn(seed):
                env = ParallelEnv(
                    num_workers=num_env,
                    create_env_fn=make_make_env(env_name),
                    create_env_kwargs=[
                        {"seed": i} for i in range(seed, seed + num_env)
                    ],
                )
                return env

        policy = make_policy(env_name)
        torchrl_logger.info("Sync")
        collector = Collector(
            create_env_fn=env_fn,
            create_env_kwargs={"seed": seed},
            policy=policy,
            frames_per_batch=20,
            max_frames_per_traj=200,
            total_frames=200,
            device="cpu",
        )
        torchrl_logger.info("Loop")
        try:
            assert collector._use_buffers
            for i, d in enumerate(collector):
                if i == 0:
                    b1 = d
                elif i == 1:
                    b2 = d
                else:
                    break
            assert d.names[-1] == "time"
            with pytest.raises(AssertionError):
                assert_allclose_td(b1, b2)
        finally:
            torchrl_logger.info("Shutting down sync")
            collector.shutdown()

        torchrl_logger.info("Concurrent")
        ccollector = AsyncCollector(
            create_env_fn=env_fn,
            create_env_kwargs={"seed": seed},
            policy=policy,
            frames_per_batch=20,
            max_frames_per_traj=2000,
            total_frames=20000,
        )
        torchrl_logger.info("Loop")
        for i, d in enumerate(ccollector):
            if i == 0:
                b1c = d
            elif i == 1:
                b2c = d
            else:
                break

        try:
            assert ccollector._use_buffers
            assert d.names[-1] == "time"

            with pytest.raises(AssertionError):
                assert_allclose_td(b1c, b2c)

            assert_allclose_td(b1c, b1)
            assert_allclose_td(b2c, b2)
        finally:
            torchrl_logger.info("Shutting down concurrent")
            ccollector.shutdown()
            del ccollector

    @pytest.mark.parametrize("num_env", [1, 2])
    @pytest.mark.parametrize("env_name", ["vec", "conv"])
    def test_concurrent_collector_seed(self, num_env, env_name, seed=100):
        if num_env == 1:

            def env_fn():
                env = make_make_env(env_name)()
                return env

        else:

            def env_fn():
                env = ParallelEnv(
                    num_workers=num_env, create_env_fn=make_make_env(env_name)
                )
                return env

        policy = make_policy(env_name)

        torch.manual_seed(0)
        np.random.seed(0)
        ccollector = AsyncCollector(
            create_env_fn=env_fn,
            create_env_kwargs={},
            policy=policy,
            frames_per_batch=20,
            max_frames_per_traj=20,
            total_frames=300,
        )
        try:
            ccollector.set_seed(seed)
            for i, data in enumerate(ccollector):
                if i == 0:
                    b1 = data
                    ccollector.set_seed(seed)
                elif i == 1:
                    b2 = data
                elif i == 2:
                    b3 = data
                else:
                    break
            traj_ids = ("collector", "traj_ids")
            assert_allclose_td(b1.exclude(traj_ids), b2.exclude(traj_ids))
            with pytest.raises(AssertionError):
                assert_allclose_td(b1, b3)
        finally:
            ccollector.shutdown()

    @pytest.mark.parametrize(
        "ctype", [Collector, MultiAsyncCollector, MultiSyncCollector]
    )
    def test_env_that_errors(self, ctype):
        make_env = EnvThatErrorsAfter10Iters
        policy = RandomPolicy(make_env().action_spec)
        if ctype is Collector:
            collector = Collector(
                make_env, policy=policy, frames_per_batch=30, total_frames=60
            )
        else:
            collector = ctype(
                [make_env, make_env],
                policy=policy,
                frames_per_batch=30,
                total_frames=60,
            )
        with pytest.raises(RuntimeError):
            for _ in collector:
                break

    def test_async_env_that_errors_with_healthy_worker(self):
        """A dead worker stops MultiAsyncCollector even while another worker keeps producing."""
        frames_per_batch = 20
        total_frames = 100_000
        collector = MultiAsyncCollector(
            [ContinuousActionVecMockEnv, EnvThatErrorsAfter10Iters],
            policy=RandomPolicy(EnvThatErrorsAfter10Iters().action_spec),
            frames_per_batch=frames_per_batch,
            total_frames=total_frames,
        )
        n_batches = 0
        try:
            with pytest.raises(RuntimeError, match="worker 1"):
                for _ in collector:
                    n_batches += 1
        finally:
            collector.shutdown()
        assert n_batches < total_frames // frames_per_batch

    @retry(AssertionError, tries=10, delay=0)
    @pytest.mark.parametrize("to", [3, 10])
    @pytest.mark.parametrize(
        "collector_cls", ["MultiSyncCollector", "MultiAsyncCollector"]
    )
    def test_env_that_waits(self, to, collector_cls):
        # Tests that the collector fails if the MAX_IDLE_COUNT<waiting time, but succeeds otherwise
        # We run this in a subprocess to control the env variable.
        script = f"""import os

os.environ['MAX_IDLE_COUNT'] = '{to}'

from torchrl.envs import EnvBase
from torchrl.data import Composite, Unbounded
from typing import Optional
from tensordict import TensorDictBase, TensorDict
import time
from torchrl.collectors import {collector_cls}, RandomPolicy


class EnvThatWaitsFor1Sec(EnvBase):
    def __init__(self):
        self.action_spec = Composite(action=Unbounded((1,)))
        self.reward_spec = Composite(reward=Unbounded((1,)))
        self.done_spec = Composite(done=Unbounded((1,)))
        self.observation_spec = Composite(observation=Unbounded((1,)))
        super().__init__()

    def _reset(self, tensordict: TensorDictBase, **kwargs) -> TensorDict:
        return self.full_observation_spec.zero().update(self.full_done_spec.zero())

    def _step(self, tensordict: TensorDictBase, **kwargs) -> TensorDict:
        time.sleep(1)
        return (
            self.full_observation_spec.zero()
            .update(self.full_done_spec.zero())
            .update(self.full_reward_spec.zero())
        )

    def _set_seed(self, seed: Optional[int]) -> None:
        ...

if __name__ == "__main__":
    policy = RandomPolicy(EnvThatWaitsFor1Sec().action_spec)
    c = {collector_cls}([EnvThatWaitsFor1Sec], policy=policy, total_frames=15, frames_per_batch=5)
    for d in c:
        break
    c.shutdown()
"""
        result = subprocess.run(
            ["python", "-c", script], capture_output=True, text=True
        )
        # This errors if the timeout is too short (3), succeeds if long enough (10)
        assert result.returncode == int(
            to == 3
        ), f"Test failed with output: {result.stdout}"

    @pytest.mark.parametrize(
        "collector_class",
        [
            functools.partial(MultiSyncCollector, cat_results="stack"),
            MultiAsyncCollector,
            Collector,
        ],
    )
    @pytest.mark.parametrize("exclude", [True, False])
    @pytest.mark.parametrize(
        "out_key", ["_dummy", ("out", "_dummy"), ("_out", "dummy")]
    )
    def test_excluded_keys(self, collector_class, exclude, out_key):
        if not exclude and collector_class is not Collector:
            pytest.skip("defining _exclude_private_keys is not possible")

        def make_env():
            return TransformedEnv(ContinuousActionVecMockEnv(), InitTracker())

        dummy_env = make_env()
        obs_spec = dummy_env.observation_spec["observation"]
        policy_module = nn.Linear(obs_spec.shape[-1], dummy_env.action_spec.shape[-1])
        policy = TensorDictModule(
            policy_module, in_keys=["observation"], out_keys=["action"]
        )
        copier = TensorDictModule(
            lambda x: x, in_keys=["observation"], out_keys=[out_key]
        )
        policy_explore = TensorDictSequential(
            policy,
            copier,
            OrnsteinUhlenbeckProcessModule(
                spec=Composite({key: None for key in policy.out_keys})
            ),
        )

        collector_kwargs = {
            "create_env_fn": make_env,
            "policy": policy_explore,
            "frames_per_batch": 30,
            "total_frames": -1,
        }
        if collector_class is not Collector:
            collector_kwargs["create_env_fn"] = [
                collector_kwargs["create_env_fn"] for _ in range(3)
            ]

        collector = collector_class(**collector_kwargs)
        collector._exclude_private_keys = exclude
        for b in collector:
            keys = set(b.keys())
            if exclude:
                assert not any(key.startswith("_") for key in keys)
                assert out_key not in b.keys(True, True)
            else:
                assert any(key.startswith("_") for key in keys)
                assert out_key in b.keys(True, True)
            break
        collector.shutdown()
        dummy_env.close()
        del collector

    @pytest.mark.parametrize(
        "collector_class",
        [
            Collector,
            functools.partial(MultiSyncCollector, cat_results="stack"),
        ],
    )
    @pytest.mark.parametrize("use_buffers", [True, False])
    def test_compact_obs_drops_next_obs(self, collector_class, use_buffers):
        """``compact_obs=True`` drops obs/state keys from ``('next', ...)``.

        Verifies that the rollout output has the observation keys dropped under
        ``('next', ...)`` while ``('next', 'reward'/'done'/'truncated')`` are
        preserved and root keys are intact. Also checks the round-trip identity
        ``data[obs][..., 1:] == ref_data[('next', obs)][..., :-1]`` against a
        parallel non-compact reference.
        """

        def make_env():
            return TransformedEnv(ContinuousActionVecMockEnv(), InitTracker())

        dummy_env = make_env()
        obs_keys = list(dummy_env._observation_keys_step_mdp)
        state_keys = list(dummy_env._state_keys_step_mdp)
        assert obs_keys, "test env must expose at least one observation key"
        dummy_env.close()

        collector_kwargs = {
            "create_env_fn": make_env,
            "policy": RandomPolicy(dummy_env.action_spec),
            "frames_per_batch": 30,
            "total_frames": 30,
            "use_buffers": use_buffers,
        }
        if collector_class is not Collector:
            collector_kwargs["create_env_fn"] = [make_env for _ in range(2)]
            collector_kwargs["frames_per_batch"] = 60

        # Reference: non-compact rollout
        ref = collector_class(compact_obs=False, **collector_kwargs)
        ref_data = next(iter(ref))
        ref.shutdown()
        del ref

        # Compact rollout
        comp = collector_class(compact_obs=True, **collector_kwargs)
        comp_data = next(iter(comp))
        comp.shutdown()
        del comp

        comp_keys = set(comp_data.keys(True, True))
        ref_keys = set(ref_data.keys(True, True))

        # All obs/state keys gone from ('next', ...)
        for k in obs_keys + state_keys:
            full = ("next", *k) if isinstance(k, tuple) else ("next", k)
            assert full not in comp_keys, f"{full} should be dropped"
            assert full in ref_keys, f"{full} should be present in reference"
            # Root key preserved
            assert k in comp_keys, f"root key {k} dropped unexpectedly"

        # Reward/done/truncated under ('next', ...) preserved
        for k in ("reward", "done", "terminated"):
            assert ("next", k) in comp_keys, f"('next', {k!r}) dropped unexpectedly"

        # Identity: root obs at t+1 == ref ('next', obs) at t (within trajectory)
        for k in obs_keys:
            full = ("next", *k) if isinstance(k, tuple) else ("next", k)
            done = ref_data.get(("next", "done")).squeeze(-1)
            mask = ~done[..., :-1]
            ref_next = ref_data.get(full)[..., :-1, :]
            root_shifted = ref_data.get(k)[..., 1:, :]
            torch.testing.assert_close(ref_next[mask], root_shifted[mask])

    @pytest.mark.parametrize("use_buffers", [True, False])
    def test_fake_tensordict_single_matches_iter(self, use_buffers):
        """``Collector.fake_tensordict()`` mirrors the shape and keys of a real batch."""

        def make_env():
            return TransformedEnv(ContinuousActionVecMockEnv(), InitTracker())

        c = Collector(
            create_env_fn=make_env,
            policy=RandomPolicy(make_env().action_spec),
            frames_per_batch=20,
            total_frames=20,
            use_buffers=use_buffers,
        )
        try:
            fake = c.fake_tensordict()
            torch.manual_seed(0)
            real = next(iter(c))
            assert fake.batch_size == real.batch_size, (
                fake.batch_size,
                real.batch_size,
            )
            assert fake.names == real.names
            fake_keys = sorted(map(str, fake.keys(True, True)))
            real_keys = sorted(map(str, real.keys(True, True)))
            assert fake_keys == real_keys, set(real_keys) ^ set(fake_keys)
            for key, val in fake.items(True, True):
                if (
                    val.dtype in (torch.bool, torch.uint8)
                    or not val.is_floating_point()
                ):
                    continue
                assert not val.any(), f"{key} is not zeroed"
        finally:
            c.shutdown()

    def test_fake_tensordict_multi_raises(self):
        """``MultiCollector.fake_tensordict()`` is intentionally not implemented."""

        def make_env():
            return TransformedEnv(ContinuousActionVecMockEnv(), InitTracker())

        c = MultiCollector(
            create_env_fn=[make_env, make_env],
            policy=RandomPolicy(make_env().action_spec),
            frames_per_batch=20,
            total_frames=20,
            sync=True,
        )
        try:
            with pytest.raises(NotImplementedError, match="fake_tensordict"):
                c.fake_tensordict()
        finally:
            c.shutdown()

    @pytest.mark.parametrize("env_class", [CountingEnv, CountingBatchedEnv])
    def test_initial_obs_consistency(self, env_class, seed=1):
        # non regression test on #938
        torch.manual_seed(seed)
        start_val = 4
        if env_class == CountingEnv:
            num_envs = 1
            env = CountingEnv(device="cpu", max_steps=8, start_val=start_val)
            max_steps = 8
        elif env_class == CountingBatchedEnv:
            num_envs = 2
            env = CountingBatchedEnv(
                device="cpu",
                batch_size=[num_envs],
                max_steps=torch.arange(num_envs) + 17,
                start_val=torch.ones([num_envs]) * start_val,
            )
            max_steps = env.max_steps.max().item()
        env.set_seed(seed)
        policy = lambda tensordict: tensordict.set(
            "action", torch.ones(tensordict.shape, dtype=torch.int)
        )
        collector = Collector(
            create_env_fn=env,
            policy=policy,
            frames_per_batch=((max_steps - 3) * 2 + 2)
            * num_envs,  # at least two episodes
            split_trajs=False,
            total_frames=-1,
        )
        for _d in collector:
            break
        obs = _d["observation"].squeeze()
        if env_class == CountingEnv:
            arange_0 = start_val + torch.arange(max_steps - 3)
            arange = start_val + torch.arange(2)
            expected = torch.cat([arange_0, arange_0, arange])
        else:
            # the first env has a shorter horizon than the second
            arange_0 = start_val + torch.arange(max_steps - 3 - 1)
            arange = start_val + torch.arange(start_val)
            expected_0 = torch.cat([arange_0, arange_0, arange])
            arange_0 = start_val + torch.arange(max_steps - 3)
            arange = start_val + torch.arange(2)
            expected_1 = torch.cat([arange_0, arange_0, arange])
            expected = torch.stack([expected_0, expected_1])
        assert torch.allclose(obs, expected.to(obs.dtype))
        collector.shutdown()
        del collector

    def test_maxframes_error(self):
        env = TransformedEnv(CountingEnv(), StepCounter(2))
        _ = Collector(
            env,
            RandomPolicy(env.action_spec),
            total_frames=10_000,
            frames_per_batch=1000,
        )
        with pytest.raises(ValueError):
            _ = Collector(
                env,
                RandomPolicy(env.action_spec),
                total_frames=10_000,
                frames_per_batch=1000,
                max_frames_per_traj=2,
            )

    @pytest.mark.filterwarnings(
        "error::UserWarning", "ignore:Tensordict is registered in PyTree:UserWarning"
    )
    @pytest.mark.parametrize(
        "collector_type",
        [
            Collector,
            MultiAsyncCollector,
            functools.partial(MultiSyncCollector, cat_results="stack"),
        ],
    )
    def test_no_deepcopy_policy(self, collector_type):
        # Tests that the collector instantiation does not make a deepcopy of the policy if not necessary.
        #
        # The only situation where we want to deepcopy the policy is when the policy_device differs from the actual device
        # of the policy. This can only be checked if the policy is an nn.Module and any of the params is not on the desired
        # device.
        #
        # If the policy is not a nn.Module or has no parameter, policy_device should warn (we don't know what to do but we
        # can trust that the user knows what to do).

        # warnings.warn("Tensordict is registered in PyTree", category=UserWarning)

        # Skip multi-collectors on macOS with older PyTorch when MPS is available.
        # On macOS: "fork" causes segfaults after MPS initialization (even with CPU tensors),
        # and "spawn" on older PyTorch (<2.5) can't handle some multiprocessing scenarios.
        is_multi_collector = collector_type is not Collector
        is_macos = sys.platform == "darwin"
        is_old_pytorch = version.parse(torch.__version__).base_version < "2.5.0"
        mps_available = torch.backends.mps.is_available()
        if is_multi_collector and is_macos and is_old_pytorch and mps_available:
            pytest.skip(
                "Multi-collectors are not supported on macOS with MPS available and PyTorch < 2.5.0 "
                "due to multiprocessing compatibility issues with MPS initialization."
            )

        shared_device = torch.device("cpu")
        if torch.cuda.is_available():
            original_device = torch.device("cuda:0")
        elif has_mps():
            original_device = torch.device("mps")
        else:
            pytest.skip("No GPU or MPS device")

        def make_policy(device=None, nn_module=True):
            if nn_module:
                return TensorDictModule(
                    nn.Linear(7, 7, device=device),
                    in_keys=["observation"],
                    out_keys=["action"],
                )
            policy = make_policy(device=device)
            return CloudpickleWrapper(policy)

        def make_and_test_policy(
            policy,
            policy_device=None,
            env_device=None,
            device=None,
            trust_policy=None,
        ):
            # make sure policy errors when copied

            policy.__deepcopy__ = __deepcopy_error__
            envs = ContinuousActionVecMockEnv(device=env_device)
            if collector_type is not Collector:
                envs = [envs, envs]
            c = collector_type(
                envs,
                policy=policy,
                total_frames=100,
                frames_per_batch=10,
                policy_device=policy_device,
                env_device=env_device,
                device=device,
                trust_policy=trust_policy,
            )
            for _ in c:
                return

        # Simplest use cases
        policy = make_policy()
        make_and_test_policy(policy)

        if collector_type is Collector or original_device.type != "mps":
            # mps cannot be shared
            policy = make_policy(device=original_device)
            make_and_test_policy(policy, env_device=original_device)

        if collector_type is Collector or original_device.type != "mps":
            policy = make_policy(device=original_device)
            make_and_test_policy(
                policy, policy_device=original_device, env_device=original_device
            )

        # Test that we DON'T raise deepcopy errors anymore even when policy_device differs
        # These scenarios previously would have triggered deepcopy, but now use meta device context manager
        if collector_type is not Collector:
            # policy_device differs from the actual device - previously required deepcopy, now works!
            policy = make_policy(device=original_device)
            make_and_test_policy(
                policy, policy_device=shared_device, env_device=shared_device
            )

        if collector_type is not Collector:
            # device differs from the actual device - previously required deepcopy, now works!
            policy = make_policy(device=original_device)
            make_and_test_policy(policy, device=shared_device)

        # If there is no policy_device, we assume that the user is doing things right too but don't warn
        if collector_type is Collector or original_device.type != "mps":
            policy = make_policy(original_device, nn_module=False)
            make_and_test_policy(policy, env_device=original_device)

        # If the policy is a CudaGraphModule, we know it's on cuda - no need to warn
        if torch.cuda.is_available() and collector_type is Collector:
            policy = make_policy(original_device)
            cudagraph_policy = CudaGraphModule(policy)
            make_and_test_policy(
                cudagraph_policy,
                policy_device=original_device,
                env_device=shared_device,
            )

    @pytest.mark.parametrize(
        "ctype", [Collector, MultiAsyncCollector, MultiSyncCollector]
    )
    def test_no_stopiteration(self, ctype):
        # Tests that there is no StopIteration raised and that the length of the collector is properly set
        if ctype is Collector:
            envs = SerialEnv(16, CountingEnv)
        else:
            envs = [SerialEnv(8, CountingEnv), SerialEnv(8, CountingEnv)]

        collector = ctype(create_env_fn=envs, frames_per_batch=173, total_frames=300)
        try:
            c_iter = iter(collector)
            assert len(collector) == 2
            for i in range(len(collector)):  # noqa: B007
                c = next(c_iter)
                assert c is not None
            assert i == 1
        finally:
            collector.shutdown()
            del collector

    def test_policy_with_mask(self):
        env = CountingBatchedEnv(
            start_val=torch.tensor(10), max_steps=torch.tensor(1e5)
        )

        def policy(td):
            obs = td.get("observation")
            # This policy cannot work with obs all 0s
            if not obs.any():
                raise AssertionError
            action = obs.clone()
            td.set("action", action)
            return td

        collector = Collector(env, policy=policy, frames_per_batch=10, total_frames=20)
        for _ in collector:
            break
        collector.shutdown()

    @retry(AssertionError, tries=10, delay=0)
    @pytest.mark.parametrize("policy_device", [None, *get_available_devices()])
    @pytest.mark.parametrize("env_device", [None, *get_available_devices()])
    @pytest.mark.parametrize("storing_device", [None, *get_available_devices()])
    @pytest.mark.parametrize("parallel", [False, True])
    @pytest.mark.parametrize("share_individual_td", [False, True])
    def test_reset_heterogeneous_envs(
        self,
        policy_device: torch.device,
        env_device: torch.device,
        storing_device: torch.device,
        parallel,
        share_individual_td,
    ):
        if (
            policy_device is not None
            and policy_device.type == "cuda"
            and env_device is None
        ):
            env_device = torch.device("cpu")  # explicit mapping
        elif (
            env_device is not None
            and env_device.type == "cuda"
            and policy_device is None
        ):
            policy_device = torch.device("cpu")
        env1 = lambda: TransformedEnv(CountingEnv(device="cpu"), StepCounter(2))
        env2 = lambda: TransformedEnv(CountingEnv(device="cpu"), StepCounter(3))
        if parallel:
            cls = ParallelEnv
        else:
            cls = SerialEnv
        env = cls(
            2, [env1, env2], device=env_device, share_individual_td=share_individual_td
        )
        collector = Collector(
            env,
            RandomPolicy(env.action_spec),
            total_frames=10_000,
            frames_per_batch=100,
            policy_device=policy_device,
            env_device=env_device,
            storing_device=storing_device,
        )
        try:
            for data in collector:  # noqa: B007
                break
            data_device = storing_device if storing_device is not None else env_device
            assert (
                data[0]["next", "truncated"].squeeze()
                == torch.tensor([False, True], device=data_device).repeat(25)[:50]
            ).all(), data[0]["next", "truncated"]
            assert (
                data[1]["next", "truncated"].squeeze()
                == torch.tensor([False, False, True], device=data_device).repeat(17)[
                    :50
                ]
            ).all(), data[1]["next", "truncated"][:10]
        finally:
            collector.shutdown()
            del collector

    @pytest.mark.parametrize(
        "collector_cls",
        [Collector, MultiSyncCollector, MultiAsyncCollector],
    )
    def test_set_truncated(self, collector_cls):
        env_fn = lambda: TransformedEnv(
            NestedCountingEnv(), InitTracker()
        ).add_truncated_keys()
        env = env_fn()
        policy = CloudpickleWrapper(env.rand_action)
        if collector_cls == Collector:
            collector = collector_cls(
                env,
                policy=policy,
                frames_per_batch=20,
                total_frames=-1,
                set_truncated=True,
                trust_policy=True,
            )
        else:
            collector = collector_cls(
                [env_fn, env_fn],
                policy=policy,
                frames_per_batch=20,
                total_frames=-1,
                cat_results="stack",
                set_truncated=True,
                trust_policy=True,
            )
        try:
            for data in collector:
                assert data[..., -1]["next", "data", "truncated"].all()
                break
        finally:
            collector.shutdown()
            del collector

    @pytest.mark.parametrize("frames_per_batch", [200, 10])
    @pytest.mark.parametrize("num_env", [1, 2])
    @pytest.mark.parametrize("env_name", ["vec"])
    def test_split_trajs(self, num_env, env_name, frames_per_batch, seed=5):
        if num_env == 1:

            def env_fn(seed):
                env = MockSerialEnv(device="cpu")
                env.set_seed(seed)
                return env

        else:

            def env_fn(seed):
                def make_env(seed):
                    env = MockSerialEnv(device="cpu")
                    env.set_seed(seed)
                    return env

                env = SerialEnv(
                    num_workers=num_env,
                    create_env_fn=make_env,
                    create_env_kwargs=[
                        {"seed": i} for i in range(seed, seed + num_env)
                    ],
                )
                env.set_seed(seed)
                return env

        policy = make_policy(env_name)

        collector = Collector(
            create_env_fn=env_fn,
            create_env_kwargs={"seed": seed},
            policy=policy,
            frames_per_batch=frames_per_batch * num_env,
            max_frames_per_traj=2000,
            total_frames=20000,
            device="cpu",
            reset_when_done=True,
            split_trajs=True,
        )
        for _, d in enumerate(collector):  # noqa
            break

        assert d.ndimension() == 2
        assert d["collector", "mask"].shape == d.shape
        assert d["next", "step_count"].shape == d["next", "done"].shape
        assert d["collector", "traj_ids"].shape == d.shape
        for traj in d.unbind(0):
            assert traj["collector", "traj_ids"].unique().numel() == 1
            assert (
                traj["next", "step_count"][1:] - traj["next", "step_count"][:-1] == 1
            ).all()

        del collector

    @pytest.mark.parametrize("num_env", [1, 2])
    @pytest.mark.parametrize(
        "collector_class",
        [
            Collector,
        ],
    )  # AsyncCollector])
    @pytest.mark.parametrize(
        "env_name", ["vec"]
    )  # 1226: removing "conv" for efficiency
    def test_traj_len_consistency(self, num_env, env_name, collector_class, seed=100):
        """Tests that various frames_per_batch lead to the same results."""

        if num_env == 1:

            def env_fn(seed):
                env = make_make_env(env_name)()
                env.set_seed(seed)
                return env

        else:

            def env_fn(seed):
                env = ParallelEnv(
                    num_workers=num_env, create_env_fn=make_make_env(env_name)
                )
                env.set_seed(seed)
                return env

        max_frames_per_traj = 20

        policy = make_policy(env_name)

        collector1 = collector_class(
            create_env_fn=env_fn,
            create_env_kwargs={"seed": seed},
            policy=policy,
            frames_per_batch=1 * num_env,
            max_frames_per_traj=2000,
            total_frames=2 * num_env * max_frames_per_traj,
            device="cpu",
        )
        collector1.set_seed(seed)
        count = 0
        data1 = []
        for d in collector1:
            data1.append(d)
            count += d.shape[-1]
            if count > max_frames_per_traj:
                break

        data1 = torch.cat(data1, d.ndim - 1)
        data1 = data1[..., :max_frames_per_traj]

        collector1.shutdown()
        del collector1

        collector10 = collector_class(
            create_env_fn=env_fn,
            create_env_kwargs={"seed": seed},
            policy=policy,
            frames_per_batch=10 * num_env,
            max_frames_per_traj=2000,
            total_frames=2 * num_env * max_frames_per_traj,
            device="cpu",
        )
        collector10.set_seed(seed)
        count = 0
        data10 = []
        for d in collector10:
            data10.append(d)
            count += d.shape[-1]
            if count > max_frames_per_traj:
                break

        data10 = torch.cat(data10, data1.ndim - 1)
        data10 = data10[..., :max_frames_per_traj]

        collector10.shutdown()
        del collector10

        collector20 = collector_class(
            create_env_fn=env_fn,
            create_env_kwargs={"seed": seed},
            policy=policy,
            frames_per_batch=20 * num_env,
            max_frames_per_traj=2000,
            total_frames=2 * num_env * max_frames_per_traj,
            device="cpu",
        )
        collector20.set_seed(seed)
        count = 0
        data20 = []
        for d in collector20:
            data20.append(d)
            count += d.shape[-1]
            if count > max_frames_per_traj:
                break

        collector20.shutdown()
        del collector20

        data20 = torch.cat(data20, data1.ndim - 1)
        data20 = data20[..., :max_frames_per_traj]

        assert_allclose_td(data1, data20)
        assert_allclose_td(data10, data20)

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires cuda")
    @pytest.mark.skipif(
        IS_WINDOWS, reason="torch.compile not fully supported on windows"
    )
    def test_cudagraph_policy_stochastic_diversity(self):
        try:
            from torch.compiler import cudagraph_mark_step_begin

            _ = cudagraph_mark_step_begin
        except ImportError:
            pytest.skip(
                "cudagraph_mark_step_begin not available in this PyTorch version."
            )

        def create_env():
            return ContinuousActionVecMockEnv(device="cuda:0")

        env = create_env()
        n_actions = env.action_spec.shape[-1]

        policy = TensorDictModule(
            MockRandomPolicy(n_actions), in_keys=["observation"], out_keys=["action"]
        )

        collector = Collector(
            create_env_fn=create_env,
            policy=policy,
            total_frames=20,
            frames_per_batch=20,
            device="cuda:0",
            storing_device="cuda:0",
            cudagraph_policy=True,
            compile_policy={"mode": "default", "fullgraph": False},
        )

        actions = None
        try:
            for data in collector:
                actions = data["action"]
                break
        finally:
            collector.shutdown()

        assert actions is not None, "Collector yielded no data"
        # If RNG is frozen by cudagraph, standard deviation will be exactly 0 across steps
        std = actions.std(dim=0).mean().item()
        assert (
            std > 0.1
        ), f"Actions have abnormally low variance (std={std}). cudagraph RNG state might be frozen."

    @pytest.mark.parametrize("use_async", [False, True])
    @pytest.mark.parametrize(
        "cudagraph", [False, True] if torch.cuda.is_available() else [False]
    )
    @pytest.mark.parametrize(
        "weight_sync_scheme",
        [
            None,
            MultiProcessWeightSyncScheme,
            SharedMemWeightSyncScheme,
            pytest.param(
                functools.partial(SharedMemWeightSyncScheme, atomic=True),
                id="SharedMemWeightSyncScheme-atomic",
            ),
        ],
    )
    # @pytest.mark.skipif(not torch.cuda.is_available() and not torch.mps.is_available(), reason="no cuda/mps device found")
    def test_update_weights(self, use_async, cudagraph, weight_sync_scheme):
        def create_env():
            return ContinuousActionVecMockEnv()

        n_actions = ContinuousActionVecMockEnv().action_spec.shape[-1]
        policy = SafeModule(
            torch.nn.LazyLinear(n_actions), in_keys=["observation"], out_keys=["action"]
        )
        policy(create_env().reset())

        collector_class = MultiSyncCollector if not use_async else MultiAsyncCollector
        kwargs = {}
        scheme = None
        if weight_sync_scheme is not None:
            scheme = weight_sync_scheme()
            kwargs["weight_sync_schemes"] = {"policy": scheme}
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        collector = collector_class(
            [create_env] * 3,
            policy=policy,
            device=[torch.device(device)] * 3,
            storing_device=[torch.device(device)] * 3,
            frames_per_batch=20,
            cat_results="stack",
            cudagraph_policy=cudagraph,
            **kwargs,
        )
        try:
            # collect state_dict
            state_dict = collector.state_dict()
            policy_state_dict = policy.state_dict()
            for worker in range(3):
                assert "policy_state_dict" in state_dict[f"worker{worker}"], state_dict[
                    f"worker{worker}"
                ].keys()
                for k in state_dict[f"worker{worker}"]["policy_state_dict"]:
                    torch.testing.assert_close(
                        state_dict[f"worker{worker}"]["policy_state_dict"][k].cpu(),
                        policy_state_dict[k].cpu(),
                    )

            # change policy weights
            for p in policy.parameters():
                p.data += torch.randn_like(p)

            # collect state_dict
            state_dict = collector.state_dict()
            policy_state_dict = policy.state_dict()
            # check they don't match
            workers_see_unsent_weights = (
                not torch.cuda.is_available()
                and not isinstance(scheme, MultiProcessWeightSyncScheme)
                and not (scheme is not None and scheme.atomic)
            )
            for worker in range(3):
                for k in state_dict[f"worker{worker}"]["policy_state_dict"]:
                    with (
                        nullcontext()
                        if workers_see_unsent_weights
                        else pytest.raises(AssertionError)
                    ):
                        torch.testing.assert_close(
                            state_dict[f"worker{worker}"]["policy_state_dict"][k].cpu(),
                            policy_state_dict[k].cpu(),
                        )

            # update weights
            collector.update_policy_weights_()

            # collect state_dict
            state_dict = collector.state_dict()
            policy_state_dict = policy.state_dict()
            for worker in range(3):
                for k in state_dict[f"worker{worker}"]["policy_state_dict"]:
                    torch.testing.assert_close(
                        state_dict[f"worker{worker}"]["policy_state_dict"][k].cpu(),
                        policy_state_dict[k].cpu(),
                    )
        finally:
            collector.shutdown()
            del collector

    @pytest.mark.parametrize("update_at_each_batch", [False, True])
    def test_async_update_at_each_batch(self, update_at_each_batch):
        """MultiAsyncCollector pushes the policy weights between batches only when update_at_each_batch is set.

        The bias is replaced rather than edited in place: on CPU the workers read the
        policy weights from shared memory, so an in-place edit reaches them without
        any weight update.
        """
        policy = TensorDictModule(
            BiasModule(0.0), in_keys=["observation"], out_keys=["action"]
        )
        collector = MultiAsyncCollector(
            [ContinuousActionVecMockEnv, ContinuousActionVecMockEnv],
            policy=policy,
            frames_per_batch=20,
            total_frames=200,
            update_at_each_batch=update_at_each_batch,
        )
        biases = []
        try:
            for i, batch in enumerate(collector):
                biases.append(batch["action"] - batch["observation"])
                policy.module.bias = nn.Parameter(torch.tensor(float(i + 1)))
        finally:
            collector.shutdown()
        assert (torch.cat(biases).abs() > 0.5).any() == update_at_each_batch

    def test_shared_mem_transport_logs_weight_sync(self):
        transport = SharedMemTransport()
        buffer = TensorDict({"weight": torch.zeros(2, 3)}, [])
        source = TensorDict({"weight": torch.ones(2, 3)}, [])
        transport.register_weights(
            params_map={0: buffer},
            init_queues={},
        )

        with patch.object(torchrl_logger, "debug") as debug:
            transport.send_weights(source)

        debug.assert_called()
        args = debug.call_args.args
        assert args[0].startswith("Synced weights")
        assert args[3] == 6
        assert args[4] == 24

    @pytest.mark.parametrize(
        "use_async", [True]
    )  # MultiSync has known indexing issues with SharedMem
    def test_update_weights_shared_mem(self, use_async):
        """Test shared memory weight synchronization scheme."""

        def create_env():
            return ContinuousActionVecMockEnv()

        n_actions = ContinuousActionVecMockEnv().action_spec.shape[-1]
        policy = SafeModule(
            torch.nn.LazyLinear(n_actions), in_keys=["observation"], out_keys=["action"]
        )
        policy(create_env().reset())

        # Get policy weights and put them in shared memory
        policy_weights = TensorDict.from_module(policy)
        policy_weights.share_memory_()

        # Create shared memory weight sync scheme
        weight_sync_scheme = SharedMemWeightSyncScheme()
        # Use the new init_on_sender API with params_map
        # All 3 workers share the same CPU weights in shared memory
        weight_sync_scheme.init_on_sender(
            params_map={0: policy_weights, 1: policy_weights, 2: policy_weights},
        )

        collector_class = MultiSyncCollector if not use_async else MultiAsyncCollector
        collector = collector_class(
            [create_env] * 3,
            policy=policy,
            frames_per_batch=20,
            cat_results="stack",
            weight_sync_schemes={"policy": weight_sync_scheme},
        )
        try:
            # Collect first batch
            for _ in collector:
                break

            # Change policy weights
            old_weight = policy.module.weight.data.clone()
            for p in policy.parameters():
                p.data += torch.randn_like(p)
            new_weight = policy.module.weight.data.clone()

            # Verify weights changed
            assert not torch.allclose(old_weight, new_weight)

            # Update weights using shared memory
            collector.update_policy_weights_()

            # Collect another batch - should use new weights
            for _ in collector:
                break

            # Verify shared memory was updated
            assert torch.allclose(policy_weights["module", "weight"], new_weight)

        finally:
            collector.shutdown()
            del collector

    @pytest.mark.parametrize("num_env", [1, 2])
    @pytest.mark.parametrize("env_name", ["vec"])
    @pytest.mark.parametrize("frames_per_batch_worker", [[10, 10], [15, 5]])
    def test_collector_frames_per_batch_worker(
        self,
        num_env,
        env_name,
        frames_per_batch_worker,
        seed=100,
        num_workers=2,
    ):
        """Tests that there are 'sum(frames_per_batch_worker)' frames in each batch of a collection."""
        if num_env == 1:

            def env_fn():
                env = make_make_env(env_name)()
                return env

        else:

            def env_fn():
                # 1226: For efficiency, we don't use Parallel but Serial
                # env = ParallelEnv(
                env = SerialEnv(
                    num_workers=num_env, create_env_fn=make_make_env(env_name)
                )
                return env

        policy = make_policy(env_name)

        torch.manual_seed(0)
        np.random.seed(0)

        frames_per_batch = sum(frames_per_batch_worker)

        collector = MultiAsyncCollector(
            create_env_fn=[env_fn for _ in range(num_workers)],
            policy=policy,
            frames_per_batch=frames_per_batch_worker,
            max_frames_per_traj=1000,
            total_frames=frames_per_batch * 100,
        )
        try:
            collector.set_seed(seed)
            for i, b in enumerate(collector):
                assert b.numel() == -(-frames_per_batch // num_env) * num_env
                if i == 5:
                    break
            assert b.names[-1] == "time"
        finally:
            collector.shutdown()

        collector = MultiSyncCollector(
            create_env_fn=[env_fn for _ in range(num_workers)],
            policy=policy,
            frames_per_batch=frames_per_batch,
            max_frames_per_traj=1000,
            total_frames=frames_per_batch * 100,
            cat_results="stack",
        )
        try:
            collector.set_seed(seed)
            for i, b in enumerate(collector):
                assert (
                    b.numel()
                    == -(-frames_per_batch // num_env // num_workers)
                    * num_env
                    * num_workers
                )
                if i == 5:
                    break
            assert b.names[-1] == "time"
        finally:
            collector.shutdown()
            del collector

        with pytest.raises(
            ValueError,
            match="If `frames_per_batch` is provided as a sequence, it should contain exactly one value per worker.",
        ):
            collector = MultiSyncCollector(
                create_env_fn=[env_fn for _ in range(num_workers)],
                policy=policy,
                frames_per_batch=frames_per_batch_worker[:-1],
                max_frames_per_traj=1000,
                total_frames=frames_per_batch * 100,
            )

    class FixedIDEnv(EnvBase):
        """
        A simple mock environment that returns a fixed ID as its sole observation.

        This environment is designed to test MultiSyncCollector ordering.
        Each environment instance is initialized with a unique env_id, which it
        returns as the observation at every step.
        """

        def __init__(
            self,
            env_id: int,
            max_steps: int = 10,
            sleep_odd_only: bool = False,
            step_sleep: float = 0.0,
            **kwargs,
        ):
            """
            Args:
                env_id: The ID to return as observation. This will be returned as a tensor.
                max_steps: Maximum number of steps before the environment terminates.
                sleep_odd_only: If ``True``, only odd ``env_id`` workers sleep (used
                    to test preemption).
                step_sleep: If ``> 0``, every worker sleeps this many seconds on each
                    step regardless of ``env_id`` (used to make a rollout slower than
                    ``_TIMEOUT``).
            """
            super().__init__(device="cpu", batch_size=torch.Size([]))
            self.env_id = env_id
            self.max_steps = max_steps
            self.sleep_odd_only = sleep_odd_only
            self.step_sleep = step_sleep
            self._step_count = 0

            # Define specs
            self.observation_spec = Composite(
                observation=Unbounded(shape=(1,), dtype=torch.float32)
            )
            self.action_spec = Composite(
                action=Unbounded(shape=(1,), dtype=torch.float32)
            )
            self.reward_spec = Composite(
                reward=Unbounded(shape=(1,), dtype=torch.float32)
            )
            self.done_spec = Composite(
                done=Unbounded(shape=(1,), dtype=torch.bool),
                terminated=Unbounded(shape=(1,), dtype=torch.bool),
                truncated=Unbounded(shape=(1,), dtype=torch.bool),
            )

        def _reset(self, tensordict: TensorDict | None = None, **kwargs) -> TensorDict:
            """Reset the environment and return initial observation."""
            # Add sleep to simulate real-world timing variations
            # This helps test that the collector properly handles different reset times
            if not self.sleep_odd_only:
                # Random sleep up to 10ms
                time.sleep(torch.rand(1).item() * 0.01)
            elif self.env_id % 2 == 1:
                # Long enough that the preemption stop flag lands well before
                # the slow envs can complete a full rollout, even on loaded CI
                # runners (#3798)
                time.sleep(0.3)

            self._step_count = 0
            return TensorDict(
                {
                    "observation": torch.tensor(
                        [float(self.env_id)], dtype=torch.float32
                    ),
                    "done": torch.tensor([False], dtype=torch.bool),
                    "terminated": torch.tensor([False], dtype=torch.bool),
                    "truncated": torch.tensor([False], dtype=torch.bool),
                },
                batch_size=self.batch_size,
            )

        def _step(self, tensordict: TensorDict) -> TensorDict:
            """Execute one step and return the env_id as observation."""
            self._step_count += 1
            done = self._step_count >= self.max_steps

            if self.sleep_odd_only and self.env_id % 2 == 1:
                time.sleep(0.3)
            if self.step_sleep:
                time.sleep(self.step_sleep)

            return TensorDict(
                {
                    "observation": torch.tensor(
                        [float(self.env_id)], dtype=torch.float32
                    ),
                    "reward": torch.tensor([1.0], dtype=torch.float32),
                    "done": torch.tensor([done], dtype=torch.bool),
                    "terminated": torch.tensor([done], dtype=torch.bool),
                    "truncated": torch.tensor([False], dtype=torch.bool),
                },
                batch_size=self.batch_size,
            )

        def _set_seed(self, seed: int | None) -> int | None:
            """Set the seed for reproducibility."""
            if seed is not None:
                torch.manual_seed(seed)
            return seed

    @pytest.mark.parametrize("num_envs,n_steps", [(8, 5)])
    @pytest.mark.parametrize("with_preempt", [False, True])
    @pytest.mark.parametrize("cat_results", ["stack", -1])
    def test_multi_sync_data_collector_ordering(
        self, num_envs: int, n_steps: int, with_preempt: bool, cat_results: str | int
    ):
        """
        Test that MultiSyncCollector returns data in the correct order.

        We create num_envs environments, each returning its env_id as the observation.
        After collection, we verify that the observations correspond to the correct env_ids in order
        """
        # Create environment factories using partial - one for each env_id
        # This pattern mirrors CrossPlayEvaluator._rollout usage
        env_factories = [
            functools.partial(
                self.FixedIDEnv, env_id=i, max_steps=10, sleep_odd_only=with_preempt
            )
            for i in range(num_envs)
        ]

        collector = MultiSyncCollector(
            create_env_fn=env_factories,
            frames_per_batch=num_envs * n_steps,
            total_frames=num_envs * n_steps,
            device="cpu",
            preemptive_threshold=0.5 if with_preempt else None,
            cat_results=cat_results,
            init_random_frames=n_steps,  # no need of a policy
            use_buffers=True,
        )

        try:
            # Collect one batch
            for batch in collector:
                # Verify that each environment's observations match its env_id
                # batch has shape [num_envs, frames_per_env]
                # In the pre-emption case, we have that envs with odd ids are order of magnitude slower.
                # These should be skipped by pre-emption (since they are the 50% slowest)

                # Recover rectangular shape of batch to uniform checks
                if cat_results != "stack":
                    if not with_preempt:
                        batch = batch.reshape(num_envs, n_steps)
                    else:
                        traj_ids = batch["collector", "traj_ids"]
                        traj_ids[traj_ids == 0] = 99  # avoid using traj_ids = 0
                        # Split trajectories to recover correct shape
                        # thanks to having a single trajectory per env
                        # Pads with zeros!
                        batch = split_trajectories(
                            batch, trajectory_key=("collector", "traj_ids")
                        )
                        # Use -1 for padding to uniform with other preemption
                        is_padded = batch["collector", "traj_ids"] == 0
                        batch[is_padded] = -1

                #
                for env_idx in range(num_envs):
                    traj_ids = batch["collector", "traj_ids"][env_idx]
                    if with_preempt and env_idx % 2 == 1:
                        # This is a slow env: it must have been preempted before
                        # completing its rollout. The stop flag is only raised
                        # once the fastest workers have reported and is polled
                        # by the worker once per step, so on a loaded machine
                        # the slow env can log a couple of valid steps before
                        # stopping; requiring exactly one step made this test
                        # flaky (#3798).
                        n_valid = (traj_ids != -1).sum().item()
                        assert 1 <= n_valid < n_steps, traj_ids
                        # the valid steps form a contiguous prefix, padding
                        # closes the row
                        assert (traj_ids[:n_valid] != -1).all(), traj_ids
                        assert (traj_ids[n_valid:] == -1).all(), traj_ids
                    else:
                        # This is a fast env, no preemption happened
                        assert (traj_ids != -1).all()
                        n_valid = traj_ids.numel()

                    env_data = batch[env_idx]
                    # All valid observations from this environment should equal
                    # its env_id (padded rows are excluded for preempted envs)
                    observations = env_data["observation"][:n_valid]
                    expected_id = float(env_idx)
                    actual_ids = observations.flatten().unique()

                    assert len(actual_ids) == 1, (
                        f"Env {env_idx} should only produce observations with value {expected_id}, "
                        f"but got {actual_ids.tolist()}"
                    )
                    assert (
                        actual_ids[0].item() == expected_id
                    ), f"Environment {env_idx} should produce observation {expected_id}, but got {actual_ids[0].item()}"
        finally:
            collector.shutdown()

    def test_multi_sync_no_idle_after_all_outputs(self, monkeypatch):
        """Regression test for https://github.com/pytorch/rl/issues/3840.

        Without preemption, the worker-output gathering loop used to run a
        fixed-length inner ``for _ in range(self.num_workers)`` that kept calling
        ``queue_out.get(timeout=_TIMEOUT)`` even after every worker had already
        reported. When an earlier ``get`` timed out (i.e. the first rollout takes
        longer than ``_TIMEOUT``), ``len(recv)`` reached ``num_workers`` partway
        through a later inner loop, leaving its remaining iterations to each waste
        a full ``_TIMEOUT`` -- a total idle penalty of ``num_workers * _TIMEOUT``.

        We shrink ``_TIMEOUT`` and make each worker's single step sleep longer than
        it (so the first ``get`` is guaranteed to time out, which is the trigger),
        then assert the batch is gathered well within ``num_workers * _TIMEOUT``.
        """
        timeout = 0.3
        # The gather loop in the main process reads ``_TIMEOUT`` as a module global.
        monkeypatch.setattr("torchrl.collectors._multi_sync._TIMEOUT", timeout)

        num_workers = 8
        # Each worker collects a single frame whose step sleeps > timeout, so the
        # first ``queue_out.get(timeout=timeout)`` necessarily times out before any
        # worker reports -- the precondition that used to shift the inner loop.
        step_sleep = timeout * 1.5
        env_factories = [
            functools.partial(
                self.FixedIDEnv, env_id=i, max_steps=10, step_sleep=step_sleep
            )
            for i in range(num_workers)
        ]
        collector = MultiSyncCollector(
            create_env_fn=env_factories,
            frames_per_batch=num_workers,
            total_frames=num_workers,
            device="cpu",
            init_random_frames=num_workers,  # random actions, no policy needed
            use_buffers=True,
        )
        try:
            t0 = time.time()
            next(iter(collector))
            elapsed = time.time() - t0
        finally:
            collector.shutdown()

        # Buggy path: ~num_workers * timeout (1 initial + num_workers - 1 trailing
        # timeouts). Fixed path: ~step_sleep plus a little worker overhead. Half of
        # the buggy budget is a comfortable separator that tolerates scheduling jitter.
        max_elapsed = num_workers * timeout / 2
        assert elapsed < max_elapsed, (
            f"gathering took {elapsed:.3f}s, expected well under {max_elapsed:.3f}s; "
            f"redundant get(timeout=_TIMEOUT) calls likely regressed (issue #3840)"
        )

    def test_collector_next_method(self):
        """Non-regression test: next() should work correctly after __iter__.

        Previously, `__iter__` set `_iterator = True` as a flag, but `next()` expected
        `_iterator` to be either `None` or an actual iterator object. This test ensures
        that calling `next()` works correctly.
        """
        env = ContinuousActionVecMockEnv()
        policy = RandomPolicy(env.action_spec)

        collector = Collector(
            env,
            policy,
            total_frames=500,
            frames_per_batch=50,
        )
        try:
            # Test calling next() multiple times
            data1 = collector.next()
            assert data1 is not None, "next() should return data"
            assert data1.numel() == 50, f"Expected 50 frames, got {data1.numel()}"

            data2 = collector.next()
            assert data2 is not None, "second next() should return data"
            assert data2.numel() == 50, f"Expected 50 frames, got {data2.numel()}"

            # Test that we can still iterate after calling next()
            count = 0
            for data in collector:
                assert data.numel() == 50
                count += 1
                if count >= 2:
                    break
        finally:
            collector.shutdown()

    @pytest.mark.parametrize("use_buffers", [True, False])
    @pytest.mark.parametrize("storing_device", [None, "cpu"])
    def test_unbatched_env_traj_ids_shape_consistency(
        self, use_buffers, storing_device
    ):
        """Regression test for issue #3137: traj_ids shape inconsistency with unbatched envs.

        When using Collector with an unbatched environment (batch_size=()),
        the traj_ids should maintain consistent shapes across all steps, even when
        done=True triggers trajectory updates.

        See: https://github.com/pytorch/rl/issues/3137
        """

        class UnbatchedDoneEnv(EnvBase):
            """Unbatched environment that returns done=True after N steps."""

            def __init__(self, done_after_n_steps=6):
                super().__init__(batch_size=torch.Size([]))
                self.done_after_n_steps = done_after_n_steps
                self._step_count = 0

                self.observation_spec = Composite(
                    observation=Unbounded(shape=(3,)),
                )
                self.action_spec = Composite(
                    action=Unbounded(shape=(1,)),
                )
                self.reward_spec = Composite(
                    reward=Unbounded(shape=(1,)),
                )
                self.full_done_spec = Composite(
                    done=Unbounded(shape=(1,), dtype=torch.bool),
                    terminated=Unbounded(shape=(1,), dtype=torch.bool),
                    truncated=Unbounded(shape=(1,), dtype=torch.bool),
                )

            def _reset(self, tensordict=None):
                self._step_count = 0
                return TensorDict(
                    {
                        "observation": torch.rand(3),
                        "done": torch.tensor([False]),
                        "terminated": torch.tensor([False]),
                        "truncated": torch.tensor([False]),
                    },
                    batch_size=self.batch_size,
                )

            def _step(self, tensordict):
                self._step_count += 1
                done = self._step_count >= self.done_after_n_steps

                return TensorDict(
                    {
                        "observation": torch.rand(3),
                        "reward": torch.tensor([1.0]),
                        "done": torch.tensor([done]),
                        "terminated": torch.tensor([done]),
                        "truncated": torch.tensor([False]),
                    },
                    batch_size=self.batch_size,
                )

            def _set_seed(self, seed):
                torch.manual_seed(seed)

        env = UnbatchedDoneEnv(done_after_n_steps=6)
        policy = RandomPolicy(env.action_spec)

        collector = Collector(
            create_env_fn=lambda: UnbatchedDoneEnv(done_after_n_steps=6),
            policy=policy,
            total_frames=100,
            frames_per_batch=30,
            use_buffers=use_buffers,
            storing_device=storing_device,
        )

        try:
            for i, data in enumerate(collector):
                # Verify the data has the expected shape
                assert data.shape == torch.Size(
                    [30]
                ), f"Batch {i}: expected shape [30], got {data.shape}"

                # Verify traj_ids exists and has consistent shape
                traj_ids = data.get(("collector", "traj_ids"))
                assert traj_ids is not None, "traj_ids should be present"
                assert traj_ids.shape == torch.Size(
                    [30]
                ), f"Batch {i}: traj_ids expected shape [30], got {traj_ids.shape}"

                # Verify traj_ids values are valid (non-negative integers)
                assert (traj_ids >= 0).all(), "traj_ids should be non-negative"

                if i >= 2:
                    break
        finally:
            collector.shutdown()


class TestCollectorDevices:
    class DeviceLessEnv(EnvBase):
        # receives data on cpu, outputs on gpu -- tensordict has no device
        def __init__(self, default_device):
            self.default_device = default_device
            super().__init__(device=None)
            self.observation_spec = Composite(
                observation=Unbounded((), device=default_device)
            )
            self.reward_spec = Unbounded(1, device=default_device)
            self.full_done_spec = Composite(
                done=Unbounded(1, dtype=torch.bool, device=self.default_device),
                truncated=Unbounded(1, dtype=torch.bool, device=self.default_device),
                terminated=Unbounded(1, dtype=torch.bool, device=self.default_device),
            )
            self.action_spec = Unbounded((), device=None)
            assert self.device is None
            assert self.full_observation_spec is not None
            assert self.full_done_spec is not None
            assert self.full_state_spec is not None
            assert self.full_action_spec is not None
            assert self.full_reward_spec is not None

        def _step(self, tensordict):
            assert tensordict.device is None
            with torch.device(self.default_device):
                return TensorDict(
                    {
                        "observation": torch.zeros(()),
                        "reward": torch.zeros((1,)),
                        "done": torch.zeros((1,), dtype=torch.bool),
                        "terminated": torch.zeros((1,), dtype=torch.bool),
                        "truncated": torch.zeros((1,), dtype=torch.bool),
                    },
                    batch_size=[],
                    device=None,
                )

        def _reset(self, tensordict=None):
            with torch.device(self.default_device):
                return TensorDict(
                    {
                        "observation": torch.zeros(()),
                        "done": torch.zeros((1,), dtype=torch.bool),
                        "terminated": torch.zeros((1,), dtype=torch.bool),
                        "truncated": torch.zeros((1,), dtype=torch.bool),
                    },
                    batch_size=[],
                    device=None,
                )

        def _set_seed(self, seed: int | None = None) -> None:
            ...

    class EnvWithDevice(EnvBase):
        def __init__(self, default_device):
            self.default_device = default_device
            super().__init__(device=self.default_device)
            self.observation_spec = Composite(
                observation=Unbounded((), device=self.default_device)
            )
            self.reward_spec = Unbounded(1, device=self.default_device)
            self.full_done_spec = Composite(
                done=Unbounded(1, dtype=torch.bool, device=self.default_device),
                truncated=Unbounded(1, dtype=torch.bool, device=self.default_device),
                terminated=Unbounded(1, dtype=torch.bool, device=self.default_device),
                device=self.default_device,
            )
            self.action_spec = Unbounded((), device=self.default_device)
            assert self.device == _make_ordinal_device(
                torch.device(self.default_device)
            )
            assert self.full_observation_spec is not None
            assert self.full_done_spec is not None
            assert self.full_state_spec is not None
            assert self.full_action_spec is not None
            assert self.full_reward_spec is not None

        def _step(self, tensordict):
            assert tensordict.device == _make_ordinal_device(
                torch.device(self.default_device)
            )
            with torch.device(self.default_device):
                return TensorDict(
                    {
                        "observation": torch.zeros(()),
                        "reward": torch.zeros((1,)),
                        "done": torch.zeros((1,), dtype=torch.bool),
                        "terminated": torch.zeros((1,), dtype=torch.bool),
                        "truncated": torch.zeros((1,), dtype=torch.bool),
                    },
                    batch_size=[],
                    device=self.default_device,
                )

        def _reset(self, tensordict=None):
            with torch.device(self.default_device):
                return TensorDict(
                    {
                        "observation": torch.zeros(()),
                        "done": torch.zeros((1,), dtype=torch.bool),
                        "terminated": torch.zeros((1,), dtype=torch.bool),
                        "truncated": torch.zeros((1,), dtype=torch.bool),
                    },
                    batch_size=[],
                    device=self.default_device,
                )

        def _set_seed(self, seed: int | None = None) -> None:
            ...

    class DeviceLessPolicy(TensorDictModuleBase):
        in_keys = ["observation"]
        out_keys = ["action"]

        # receives data on gpu and outputs on cpu
        def forward(self, tensordict):
            assert tensordict.device is None
            return tensordict.set("action", torch.zeros((), device="cpu"))

    class PolicyWithDevice(TensorDictModuleBase):
        in_keys = ["observation"]
        out_keys = ["action"]

        def __init__(self, default_device=None):
            super().__init__()
            self.default_device = (
                default_device
                if default_device is not None
                else ("cuda:0" if torch.cuda.device_count() else "cpu")
            )

        def forward(self, tensordict):
            assert tensordict.device == _make_ordinal_device(
                torch.device(self.default_device)
            )
            return tensordict.set("action", torch.zeros((), device=self.default_device))

    @pytest.mark.parametrize("main_device", get_default_devices())
    @pytest.mark.parametrize("storing_device", [None, *get_default_devices()])
    def test_output_device(self, main_device, storing_device):
        # env has no device, policy is strictly on GPU
        device = None
        env_device = None
        policy_device = main_device
        env = self.DeviceLessEnv(main_device)
        policy = self.PolicyWithDevice(main_device)
        collector = Collector(
            env,
            policy,
            device=device,
            storing_device=storing_device,
            policy_device=policy_device,
            env_device=env_device,
            frames_per_batch=1,
            total_frames=10,
        )
        for data in collector:  # noqa: B007
            break

        assert data.device == storing_device

        # env is on cuda, policy has no device
        device = None
        env_device = main_device
        policy_device = None
        env = self.EnvWithDevice(main_device)
        policy = self.DeviceLessPolicy()
        collector = Collector(
            env,
            policy,
            device=device,
            storing_device=storing_device,
            policy_device=policy_device,
            env_device=env_device,
            frames_per_batch=1,
            total_frames=10,
        )
        for data in collector:  # noqa: B007
            break
        assert data.device == storing_device

        # env and policy are on device
        device = main_device
        env_device = None
        policy_device = None
        env = self.EnvWithDevice(main_device)
        policy = self.PolicyWithDevice(main_device)
        collector = Collector(
            env,
            policy,
            device=device,
            storing_device=storing_device,
            policy_device=policy_device,
            env_device=env_device,
            frames_per_batch=1,
            total_frames=10,
        )
        for data in collector:  # noqa: B007
            break
        # When storing_device is None, it falls back to device
        expected_device = storing_device if storing_device is not None else main_device
        assert data.device == expected_device

        # same but more specific
        device = None
        env_device = main_device
        policy_device = main_device
        env = self.EnvWithDevice(main_device)
        policy = self.PolicyWithDevice(main_device)
        collector = Collector(
            env,
            policy,
            device=device,
            storing_device=storing_device,
            policy_device=policy_device,
            env_device=env_device,
            frames_per_batch=1,
            total_frames=10,
        )
        for data in collector:  # noqa: B007
            break
        # When storing_device is None, and env_device == policy_device, it falls back to env_device
        expected_device = storing_device if storing_device is not None else main_device
        assert data.device == expected_device

        # none has a device
        device = None
        env_device = None
        policy_device = None
        env = self.DeviceLessEnv(main_device)
        policy = self.DeviceLessPolicy()
        collector = Collector(
            env,
            policy,
            device=device,
            storing_device=storing_device,
            policy_device=policy_device,
            env_device=env_device,
            frames_per_batch=1,
            total_frames=10,
        )
        for data in collector:  # noqa: B007
            break
        assert data.device == storing_device

    class CudaPolicy(TensorDictSequential):
        def __init__(self, n_obs):
            module = torch.nn.Linear(n_obs, n_obs, device="cuda")
            module.weight.data.copy_(torch.eye(n_obs))
            module.bias.data.fill_(0)
            m0 = TensorDictModule(module, in_keys=["observation"], out_keys=["hidden"])
            m1 = TensorDictModule(
                lambda a: a + 1, in_keys=["hidden"], out_keys=["action"]
            )
            super().__init__(m0, m1)

    class GoesThroughEnv(EnvBase):
        def __init__(self, n_obs, device):
            self.observation_spec = Composite(observation=Unbounded(n_obs))
            self.action_spec = Unbounded(n_obs)
            self.reward_spec = Unbounded(1)
            self.full_done_specs = Composite(done=Unbounded(1, dtype=torch.bool))
            super().__init__(device=device)

        def _step(
            self,
            tensordict: TensorDictBase,
        ) -> TensorDictBase:
            a = tensordict["action"]
            if self.device is not None:
                assert a.device == self.device
            out = tensordict.empty()
            out["observation"] = tensordict["observation"] + (
                a - tensordict["observation"]
            )
            out["reward"] = torch.zeros((1,), device=self.device)
            out["done"] = torch.zeros((1,), device=self.device, dtype=torch.bool)
            return out

        def _reset(self, tensordict: TensorDictBase, **kwargs) -> TensorDictBase:
            return self.full_done_specs.zeros().update(self.observation_spec.zeros())

        def _set_seed(self, seed: int | None) -> None:
            ...

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda device")
    @pytest.mark.parametrize("env_device", ["cuda:0", "cpu"])
    @pytest.mark.parametrize("storing_device", [None, "cuda:0", "cpu"])
    @pytest.mark.parametrize("no_cuda_sync", [True, False])
    def test_no_synchronize(self, env_device, storing_device, no_cuda_sync):
        """Tests that no_cuda_sync avoids any call to torch.cuda.synchronize() and that the data is not corrupted."""
        should_raise = not no_cuda_sync
        should_raise = should_raise & (
            (env_device == "cpu") or (storing_device == "cpu")
        )
        with (
            patch("torch.cuda.synchronize") as mock_synchronize,
            (
                pytest.raises(
                    AssertionError,
                    match="Expected 'synchronize' to not have been called.",
                )
                if should_raise
                else contextlib.nullcontext()
            ),
        ):
            collector = Collector(
                create_env_fn=functools.partial(
                    self.GoesThroughEnv, n_obs=1000, device=None
                ),
                policy=self.CudaPolicy(n_obs=1000),
                frames_per_batch=100,
                total_frames=1000,
                env_device=env_device,
                storing_device=storing_device,
                policy_device="cuda:0",
                no_cuda_sync=no_cuda_sync,
            )
            assert collector.env.device == torch.device(env_device)
            caller_stream = torch.cuda.current_stream()
            i = 0
            for d in collector:
                assert torch.cuda.current_stream() == caller_stream
                for _d in d.unbind(0):
                    u = _d["observation"].unique()
                    assert u.numel() == 1, i
                    assert u == i, i
                    i += 1
                    u = _d["next", "observation"].unique()
                    assert u.numel() == 1, i
                    assert u == i, i
                mock_synchronize.assert_not_called()

    @staticmethod
    def _mock_tpu_host(monkeypatch, host_acc_type="tpu", sync_cb=None):
        host_acc = (
            Mock(type="tpu", index=None)
            if host_acc_type == "tpu"
            else (None if host_acc_type is None else torch.device(host_acc_type))
        )
        synced = []
        monkeypatch.delattr(torch, "npu", raising=False)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: host_acc)
        monkeypatch.setattr(
            torch.accelerator,
            "synchronize",
            sync_cb if sync_cb is not None else synced.append,
        )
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
        return synced

    def test_tpu_destination_sync_and_h2d(self, monkeypatch):
        """TPU destinations stay async no-ops and keep H2D non-blocking when no_cuda_sync=True."""
        # torch.device("tpu") requires torch_tpu to rename PrivateUse1.
        tpu = Mock(type="tpu", index=0)
        synced = self._mock_tpu_host(monkeypatch)
        collector = Collector(
            functools.partial(ContinuousActionVecMockEnv, device="cpu"),
            frames_per_batch=1,
            total_frames=1,
            device="cpu",
            no_cuda_sync=True,
        )
        try:
            collector._get_sync_fn(tpu)()
            assert synced == []
            # TPU H2D stays non-blocking even when no_cuda_sync=True.
            h2d_carrier = Mock(device=torch.device("cpu"))
            collector._to_rollout_device(h2d_carrier, tpu, collector._get_sync_fn(tpu))
            h2d_carrier.to.assert_called_once_with(tpu, non_blocking=True)
        finally:
            collector.shutdown()

    def test_unsupported_accelerator_device_raises(self, monkeypatch):
        """Non-TPU accelerators outside CUDA/MPS/NPU remain unsupported on TPU hosts."""
        self._mock_tpu_host(monkeypatch, host_acc_type="tpu")
        with pytest.raises(RuntimeError, match="Non supported device"):
            Collector(
                functools.partial(self.GoesThroughEnv, n_obs=3, device="cpu"),
                frames_per_batch=1,
                total_frames=1,
                device="cpu",
                storing_device="xpu",
            )

    def test_tpu_rollout_device_sync(self, monkeypatch):
        """Public rollouts skip same-device sync, refresh inferred env_device, and sync D2H."""
        synced = self._mock_tpu_host(monkeypatch)

        # 1. CPU-only Collector on a TPU host skips sync when carrier matches device.
        collector = Collector(
            functools.partial(ContinuousActionVecMockEnv, device="cpu"),
            frames_per_batch=4,
            total_frames=4,
            device="cpu",
        )
        try:
            batch = next(iter(collector))
            assert batch.device == torch.device("cpu")
            assert synced == []
        finally:
            collector.shutdown()

        # 2. Inferred env_device=None -> env.device="cpu" refreshes _sync_env in _apply_env_device.
        inferred_collector = Collector(
            self.EnvWithDevice("cpu"),
            self.DeviceLessPolicy(),
            storing_device=None,
            policy_device=None,
            env_device=None,
            frames_per_batch=1,
            total_frames=1,
        )
        try:
            next(iter(inferred_collector))
            assert synced == [0]
        finally:
            inferred_collector.shutdown()

        # 3. Deviceless carrier -> CPU syncs when no_cuda_sync=False and skips when True or on CUDA-wheel CPU host.
        for host_acc_type, no_cuda_sync, expected_syncs in (
            ("tpu", False, [0, 0]),
            ("tpu", True, []),
            ("cuda", False, []),
        ):
            synced = self._mock_tpu_host(monkeypatch, host_acc_type=host_acc_type)
            deviceless_collector = Collector(
                self.DeviceLessEnv(torch.device("cpu")),
                self.DeviceLessPolicy(),
                storing_device="cpu",
                frames_per_batch=2,
                total_frames=2,
                no_cuda_sync=no_cuda_sync,
            )
            try:
                batch = next(iter(deviceless_collector))
                assert batch.device == torch.device("cpu")
                assert synced == expected_syncs
            finally:
                deviceless_collector.shutdown()

    @pytest.mark.parametrize("no_cuda_sync", [False, True])
    def test_init_random_frames_sync(self, monkeypatch, no_cuda_sync):
        """Cross-device init_random_frames syncs before env.step (or blocks when no_cuda_sync=True)."""
        events = []
        orig_to = torch.Tensor.to
        self._mock_tpu_host(
            monkeypatch, sync_cb=lambda dev=None: events.append(("sync", dev))
        )
        env = self.DeviceLessEnv(torch.device("cpu"))
        orig_step = env._step

        def _spy_step(td):
            events.append("step")
            return orig_step(td)

        monkeypatch.setattr(env, "_step", _spy_step)
        collector = Collector(
            env,
            self.PolicyWithDevice(torch.device("cpu")),
            policy_device="cpu",
            storing_device=None,
            init_random_frames=2,
            frames_per_batch=2,
            total_frames=2,
            no_cuda_sync=no_cuda_sync,
        )
        try:
            events.clear()

            def _spy_to(self_tensor, *args, **kwargs):
                if "non_blocking" in kwargs:
                    events.append(("to", kwargs["non_blocking"]))
                return orig_to(self_tensor, *args, **kwargs)

            monkeypatch.setattr(torch.Tensor, "to", _spy_to)
            next(iter(collector))
        finally:
            collector.shutdown()

        expected = (
            [("to", False), "step", ("to", False), "step"]
            if no_cuda_sync
            else [("to", True), ("sync", 0), "step", ("to", True), ("sync", 0), "step"]
        )
        assert events == expected

    def test_collector_metadata_and_init_casts_skip_sync_all(self, monkeypatch):
        """Collector replay-buffer normalization, relocation, and init casts pass non_blocking=False."""
        self._mock_tpu_host(monkeypatch)
        monkeypatch.setattr(
            TensorDict,
            "_sync_all",
            Mock(side_effect=AssertionError("unexpected TensorDict._sync_all")),
        )
        orig_td_to = TensorDict.to
        init_to_calls = []

        def _spy_td_to(self_td, *args, **kwargs):
            caller = sys._getframe(1).f_code.co_filename
            if f"{os.sep}torchrl{os.sep}collectors{os.sep}" in caller:
                init_to_calls.append((os.path.basename(caller), args, dict(kwargs)))
            return orig_td_to(self_td, *args, **kwargs)

        policy = TensorDictModule(torch.nn.Linear(3, 3), ["observation"], ["action"])

        # 1. _maybe_normalize_replay_buffer_tensordict_device (utils.py) must not call _sync_all.
        rb = Mock(_storage=Mock(device=torch.device("meta")))
        normalized = _maybe_normalize_replay_buffer_tensordict_device(
            TensorDict({"a": torch.zeros(1, device="meta")}, []), rb
        )
        assert normalized.device == torch.device("meta")

        # 2. _maybe_make_final_rollout (_single.py) passes non_blocking=False on policy probe casts
        #    for both no-spec and partial-spec (missing_out_keys) policies.
        class _PartialSpecPolicy(TensorDictModuleBase):
            in_keys = ["observation"]
            out_keys = ["action", "extra"]
            spec = Composite(action=Unbounded(3))

            def forward(self, td):
                td.set("action", torch.zeros(3))
                td.set("extra", torch.zeros(3))
                return td

        monkeypatch.setattr(TensorDict, "to", _spy_td_to)
        for pol in (policy, _PartialSpecPolicy()):
            init_to_calls.clear()
            collector = Collector(
                functools.partial(self.GoesThroughEnv, n_obs=3, device="cpu"),
                pol,
                policy_device="cpu",
                env_device="cpu",
                storing_device="cpu",
                frames_per_batch=1,
                total_frames=1,
                trust_policy=True,
                auto_register_policy_transforms=False,
            )
            try:
                assert any(
                    fname == "_single.py" for fname, _, _ in init_to_calls
                ), init_to_calls
                assert all(
                    kw.get("non_blocking") is False for _, _, kw in init_to_calls
                ), init_to_calls
                # 3. BaseCollector._get_policy_and_device relocation (_base.py) must not call _sync_all.
                if pol is policy:
                    relocated, _ = collector._get_policy_and_device(
                        policy=policy, policy_device=torch.device("meta")
                    )
                    assert next(relocated.parameters()).device == torch.device("meta")
            finally:
                collector.shutdown()

    @pytest.mark.gpu
    @pytest.mark.parametrize("device", ["cuda", "cpu"])
    @pytest.mark.parametrize("storing_device", ["cuda", "cpu"])
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda device found")
    def test_collector_device_combinations(self, device, storing_device):
        if IS_WINDOWS and PYTHON_3_10 and storing_device == "cuda" and device == "cuda":
            pytest.skip("Windows fatal exception: access violation in torch.storage")

        def env_fn(seed):
            env = make_make_env("conv")()
            env.set_seed(seed)
            return env

        policy = dummypolicy_conv()

        collector = Collector(
            create_env_fn=env_fn,
            create_env_kwargs={"seed": 0},
            policy=policy,
            frames_per_batch=20,
            max_frames_per_traj=2000,
            total_frames=20000,
            device=device,
            storing_device=storing_device,
        )
        assert collector._use_buffers
        batch = next(collector.iterator())
        assert batch.device == _make_ordinal_device(torch.device(storing_device))
        collector.shutdown()

        collector = MultiSyncCollector(
            create_env_fn=[
                env_fn,
            ],
            create_env_kwargs=[
                {"seed": 0},
            ],
            policy=policy,
            frames_per_batch=20,
            max_frames_per_traj=2000,
            total_frames=20000,
            device=[
                device,
            ],
            storing_device=[
                storing_device,
            ],
            cat_results="stack",
        )
        batch = next(collector.iterator())
        assert batch.device == _make_ordinal_device(torch.device(storing_device))
        collector.shutdown()

        collector = MultiAsyncCollector(
            create_env_fn=[
                env_fn,
            ],
            create_env_kwargs=[
                {"seed": 0},
            ],
            policy=policy,
            frames_per_batch=20,
            max_frames_per_traj=2000,
            total_frames=20000,
            device=[
                device,
            ],
            storing_device=[
                storing_device,
            ],
        )
        batch = next(collector.iterator())
        assert batch.device == _make_ordinal_device(torch.device(storing_device))
        collector.shutdown()
        del collector


# @pytest.mark.skipif(
#     IS_WINDOWS and PYTHON_3_10,
#     reason="Windows Access Violation in torch.multiprocessing / BrokenPipeError in multiprocessing.connection",
# )
# @pytest.mark.parametrize("num_env", [2])
# @pytest.mark.parametrize("device", ["cuda", "cpu", None])
# @pytest.mark.parametrize("policy_device", ["cuda", "cpu", None])
# @pytest.mark.parametrize("storing_device", ["cuda", "cpu", None])
# def test_output_device_consistency(
#     num_env, device, policy_device, storing_device, seed=40
# ):
#     if (
#         device == "cuda" or policy_device == "cuda" or storing_device == "cuda"
#     ) and not torch.cuda.is_available():
#         pytest.skip("cuda is not available")
#
#     if IS_WINDOWS and PYTHON_3_7:
#         if device == "cuda" and policy_device == "cuda" and device is None:
#             pytest.skip(
#                 "BrokenPipeError in multiprocessing.connection with Python 3.7 on Windows"
#             )
#
#     _device = "cuda:0" if device == "cuda" else device
#     _policy_device = "cuda:0" if policy_device == "cuda" else policy_device
#     _storing_device = "cuda:0" if storing_device == "cuda" else storing_device
#
#     if num_env == 1:
#
#         def env_fn(seed):
#             env = make_make_env("vec")()
#             env.set_seed(seed)
#             return env
#
#     else:
#
#         def env_fn(seed):
#             # 1226: faster execution
#             # env = ParallelEnv(
#             env = SerialEnv(
#                 num_workers=num_env,
#                 create_env_fn=make_make_env("vec"),
#                 create_env_kwargs=[{"seed": i} for i in range(seed, seed + num_env)],
#             )
#             return env
#
#     if _policy_device is None:
#         policy = make_policy("vec")
#     else:
#         policy = ParametricPolicy().to(torch.device(_policy_device))
#
#     collector = Collector(
#         create_env_fn=env_fn,
#         create_env_kwargs={"seed": seed},
#         policy=policy,
#         frames_per_batch=20,
#         max_frames_per_traj=2000,
#         total_frames=20000,
#         device=_device,
#         storing_device=_storing_device,
#     )
#     for _, d in enumerate(collector):
#         assert _is_consistent_device_type(
#             device, policy_device, storing_device, d.device.type
#         )
#         break
#     assert d.names[-1] == "time"
#
#     collector.shutdown()
#
#     ccollector = AsyncCollector(
#         create_env_fn=env_fn,
#         create_env_kwargs={"seed": seed},
#         policy=policy,
#         frames_per_batch=20,
#         max_frames_per_traj=2000,
#         total_frames=20000,
#         device=_device,
#         storing_device=_storing_device,
#     )
#
#     for _, d in enumerate(ccollector):
#         assert _is_consistent_device_type(
#             device, policy_device, storing_device, d.device.type
#         )
#         break
#     assert d.names[-1] == "time"
#
#     ccollector.shutdown()
#     del ccollector


# Deprecated reset_when_done
# @pytest.mark.parametrize("num_env", [1, 2])
# @pytest.mark.parametrize("env_name", ["vec"])
# def test_collector_done_persist(num_env, env_name, seed=5):
#     if num_env == 1:
#
#         def env_fn(seed):
#             env = MockSerialEnv(device="cpu")
#             env.set_seed(seed)
#             return env
#
#     else:
#
#         def env_fn(seed):
#             def make_env(seed):
#                 env = MockSerialEnv(device="cpu")
#                 env.set_seed(seed)
#                 return env
#
#             env = ParallelEnv(
#                 num_workers=num_env,
#                 create_env_fn=make_env,
#                 create_env_kwargs=[{"seed": i} for i in range(seed, seed + num_env)],
#             )
#             env.set_seed(seed)
#             return env
#
#     policy = make_policy(env_name)
#
#     collector = Collector(
#         create_env_fn=env_fn,
#         create_env_kwargs={"seed": seed},
#         policy=policy,
#         frames_per_batch=200 * num_env,
#         max_frames_per_traj=2000,
#         total_frames=20000,
#         device="cpu",
#         reset_when_done=False,
#     )
#     for _, d in enumerate(collector):  # noqa
#         break
#
#     assert (d["done"].sum(-2) >= 1).all()
#     assert torch.unique(d["collector", "traj_ids"], dim=-1).shape[-1] == 1
#
#     del collector


# TODO: design a test that ensures that collectors are interrupted even if __del__ is not called
# @pytest.mark.parametrize("should_shutdown", [True, False])
# def test_shutdown_collector(should_shutdown, num_env=3, env_name="vec", seed=40):
#     def env_fn(seed):
#         env = ParallelEnv(
#             num_workers=num_env,
#             create_env_fn=make_make_env(env_name),
#             create_env_kwargs=[{"seed": i} for i in range(seed, seed + num_env)],
#         )
#         return env
#
#     policy = make_policy(env_name)
#
#     ccollector = AsyncCollector(
#         create_env_fn=env_fn,
#         create_env_kwargs={"seed": seed},
#         policy=policy,
#         frames_per_batch=20,
#         max_frames_per_traj=2000,
#         total_frames=20000,
#     )
#     for i, d in enumerate(ccollector):
#         if i == 0:
#             b1c = d
#         elif i == 1:
#             b2c = d
#         else:
#             break
#     with pytest.raises(AssertionError):
#         assert_allclose_td(b1c, b2c)
#
#     if should_shutdown:
#         ccollector.shutdown()


@pytest.mark.skipif(not _has_gym, reason="test designed with GymEnv")
@pytest.mark.parametrize(
    "collector_class,num_envs",
    [
        (Collector, 1),
        (MultiAsyncCollector, 1),
        (functools.partial(MultiSyncCollector, cat_results="stack"), 1),
        (MultiAsyncCollector, 2),
        (functools.partial(MultiSyncCollector, cat_results="stack"), 2),
    ],
)
class TestAutoWrap:
    @pytest.fixture
    def env_maker(self):
        return lambda: GymEnv(PENDULUM_VERSIONED())

    def _create_collector_kwargs(self, env_maker, collector_class, policy, num_envs):
        collector_kwargs = {
            "create_env_fn": env_maker,
            "policy": policy,
            "frames_per_batch": 200,
            "total_frames": -1,
        }

        if collector_class is not Collector:
            collector_kwargs["create_env_fn"] = [
                collector_kwargs["create_env_fn"] for _ in range(num_envs)
            ]

        return collector_kwargs

    @pytest.mark.parametrize("multiple_outputs", [True, False])
    @pytest.mark.parametrize("device", get_default_devices())
    def test_auto_wrap_modules(
        self, collector_class, multiple_outputs, env_maker, device, num_envs
    ):
        policy = WrappablePolicy(
            out_features=env_maker().action_spec.shape[-1],
            multiple_outputs=multiple_outputs,
        )
        # init lazy params
        policy(env_maker().reset().get("observation"))

        collector = collector_class(
            **self._create_collector_kwargs(
                env_maker, collector_class, policy, num_envs
            ),
            device=device,
        )
        if isinstance(collector, MultiCollector):
            assert collector._weight_sync_schemes is not None
            assert "policy" in collector._weight_sync_schemes

        try:
            out_keys = ["action"]
            if multiple_outputs:
                out_keys.extend(f"output{i}" for i in range(1, 4))

            if collector_class is Collector:
                assert isinstance(collector._wrapped_policy, TensorDictModule)
                assert collector._wrapped_policy.out_keys == out_keys
                # this does not work now that we force the device of the policy
                # assert collector.policy.module is policy

            for i, data in enumerate(collector):  # noqa: B007
                # Debug: iteration {i}
                if i == 0:
                    assert (data["action"] != 0).any()
                    for p in policy.parameters():
                        p.data.zero_()
                        assert p.device == torch.device("cpu")
                    # Debug: updating policy weights
                    torchrl_logger.debug("Calling update_policy_weights_")
                    collector.update_policy_weights_()
                    # Debug: updated policy weights
                elif i == 4:
                    assert (data["action"] == 0).all()
                    break
        finally:
            # Debug: shutting down collector
            collector.shutdown()
            del collector

    # Deprecated as from v0.3
    # def test_no_wrap_compatible_module(self, collector_class, env_maker):
    #     policy = TensorDictCompatiblePolicy(
    #         out_features=env_maker().action_spec.shape[-1]
    #     )
    #     policy(env_maker().reset())
    #
    #     collector = collector_class(
    #         **self._create_collector_kwargs(env_maker, collector_class, policy)
    #     )
    #
    #     if collector_class is not Collector:
    #         # We now do the casting only on the remote workers
    #         pass
    #     else:
    #         assert isinstance(collector.policy, TensorDictCompatiblePolicy)
    #         assert collector.policy.out_keys == ["action"]
    #         assert collector.policy is policy
    #
    #     for i, data in enumerate(collector):  # noqa: B007
    #         if i == 0:
    #             assert (data["action"] != 0).any()
    #             for p in policy.parameters():
    #                 p.data.zero_()
    #                 assert p.device == torch.device("cpu")
    #             collector.update_policy_weights_()
    #         elif i == 4:
    #             assert (data["action"] == 0).all()
    #             break
    #
    #     collector.shutdown()
    #     del collector

    def test_auto_wrap_error(self, collector_class, env_maker, num_envs):
        policy = UnwrappablePolicy(out_features=env_maker().action_spec.shape[-1])
        with pytest.raises(
            TypeError,
            match=(
                "Arguments to policy.forward are incompatible with entries in|Failed to wrap the policy. If the policy needs to be trusted, set trust_policy=True."
            ),
        ):
            collector_class(
                **self._create_collector_kwargs(
                    env_maker, collector_class, policy, num_envs
                )
            )


@pytest.mark.skipif(not _has_gym, reason="gym/gymnasium not available")
class TestEnvTransformAutoWrap:
    """Tests for `_maybe_append_env_transforms_from_module`.

    The collector and env post-init hook share the same helper, so these
    cover the full surface: bare env + recurrent policy, idempotency when
    the env was already wrapped via the env hook, and BatchedEnv/ParallelEnv
    where transforms live inside child envs and aren't visible at the top
    of the transform stack.
    """

    @staticmethod
    def _make_recurrent_policy():
        gru = GRUModule(
            input_size=4,
            hidden_size=8,
            num_layers=1,
            in_keys=["observation", "recurrent_state", "is_init"],
            out_keys=["features", ("next", "recurrent_state")],
        )
        return TensorDictSequential(gru)

    @staticmethod
    def _count_init_keys(spec):
        return sum(
            1
            for k in spec.keys(True, True)
            if k == "is_init" or (isinstance(k, tuple) and k and k[-1] == "is_init")
        )

    def test_bare_env_collector_appends_init_and_primer(self):
        policy = self._make_recurrent_policy()
        env = GymEnv(CARTPOLE_VERSIONED())
        keys_before = set(env.full_observation_spec.keys(True, True))
        assert "is_init" not in keys_before

        collector = Collector(
            env,
            policy,
            frames_per_batch=10,
            total_frames=10,
            auto_register_policy_transforms=True,
        )
        try:
            keys_after = set(collector.env.full_observation_spec.keys(True, True))
            assert "is_init" in keys_after
            assert "recurrent_state" in keys_after
            assert self._count_init_keys(collector.env.full_observation_spec) == 1
        finally:
            collector.shutdown()

    def test_env_hook_then_collector_is_idempotent(self):
        policy = self._make_recurrent_policy()
        # The env-side hook fires when policy= is passed at construction.
        env = GymEnv(CARTPOLE_VERSIONED(), policy=policy)
        assert "is_init" in env.full_observation_spec.keys(True, True)
        assert "recurrent_state" in env.full_observation_spec.keys(True, True)

        # The collector hook must not double-wrap.
        collector = Collector(
            env,
            policy,
            frames_per_batch=10,
            total_frames=10,
            auto_register_policy_transforms=True,
        )
        try:
            assert self._count_init_keys(collector.env.full_observation_spec) == 1
        finally:
            collector.shutdown()

    def test_serial_env_with_inner_init_tracker_no_double_wrap(self):
        policy = self._make_recurrent_policy()

        def make_inner():
            return TransformedEnv(GymEnv(CARTPOLE_VERSIONED()), InitTracker())

        env = SerialEnv(2, make_inner)
        # is_init is exposed at the SerialEnv level even though InitTracker
        # lives inside child envs.
        assert "is_init" in env.full_observation_spec.keys(True, True)

        collector = Collector(
            env,
            policy,
            frames_per_batch=10,
            total_frames=10,
            auto_register_policy_transforms=True,
        )
        try:
            assert self._count_init_keys(collector.env.full_observation_spec) == 1
        finally:
            collector.shutdown()

    def test_parallel_env_with_inner_init_tracker_no_double_wrap(self):
        policy = self._make_recurrent_policy()

        def make_inner():
            return TransformedEnv(GymEnv(CARTPOLE_VERSIONED()), InitTracker())

        env = ParallelEnv(2, make_inner, mp_start_method="fork")
        assert "is_init" in env.full_observation_spec.keys(True, True)
        collector = Collector(
            env,
            policy,
            frames_per_batch=10,
            total_frames=10,
            auto_register_policy_transforms=True,
        )
        try:
            assert self._count_init_keys(collector.env.full_observation_spec) == 1
        finally:
            collector.shutdown()

    def test_default_emits_future_warning_about_v0_15_flip(self):
        """Default (None) preserves pre-v0.16 behavior and emits a FutureWarning.

        The collector currently does *not* auto-wrap; the warning informs the
        user that the default flips to True in v0.16. Construction itself
        fails downstream (the policy expects ``is_init`` on a bare env), but
        the warning is what we're asserting here.
        """
        policy = self._make_recurrent_policy()
        env = GymEnv(CARTPOLE_VERSIONED())
        with pytest.warns(FutureWarning, match="auto_register_policy_transforms"):
            with pytest.raises(KeyError, match="is_init"):
                Collector(env, policy, frames_per_batch=10, total_frames=10)

    def test_explicit_false_is_silent_and_does_not_wrap(self):
        """auto_register_policy_transforms=False suppresses the warning and the wrap."""
        policy = self._make_recurrent_policy()
        env = GymEnv(CARTPOLE_VERSIONED())
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with pytest.raises(KeyError, match="is_init"):
                Collector(
                    env,
                    policy,
                    frames_per_batch=10,
                    total_frames=10,
                    auto_register_policy_transforms=False,
                )

    def test_policy_factory_recurrent_auto_register(self):
        """policy_factory + auto_register_policy_transforms=True must:

        - Instantiate the policy, walk it for InitTracker / TensorDictPrimer
          requirements, and append both transforms to the env.
        - Leave the transforms with live parents (not None) so their spec
          transforms work — the bug this guards against was Compose
          temporarily parenting the children to a throwaway container.
        - Keep env.action_spec accessible.
        """
        env = GymEnv(CARTPOLE_VERSIONED())
        keys_before = set(env.full_observation_spec.keys(True, True))
        assert "is_init" not in keys_before
        assert "recurrent_state" not in keys_before

        collector = Collector(
            env,
            policy_factory=self._make_recurrent_policy,
            frames_per_batch=10,
            total_frames=10,
            auto_register_policy_transforms=True,
        )
        try:
            keys_after = set(collector.env.full_observation_spec.keys(True, True))
            assert "is_init" in keys_after
            assert "recurrent_state" in keys_after
            # action_spec must remain reachable — Compose-parenting bug
            # used to break this by leaving InitTracker.parent=None.
            assert collector.env.action_spec is not None
            for transform in collector.env.transform:
                assert (
                    transform.parent is not None
                ), f"transform {type(transform).__name__} has parent=None"
        finally:
            collector.shutdown()


def weight_reset(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        m.reset_parameters()


def _report_received_weights(scheme, requests, replies):
    model = nn.Linear(2, 2)
    scheme.init_on_receiver(model_id="policy", model=model, worker_idx=0)
    scheme.connect(worker_idx=0)
    while requests.get() == "report":
        replies.put(TensorDict.from_module(model).data.clone())
    scheme.shutdown()


def _stop_interruptor(interruptor):
    interruptor.stop_collection()


class TestPreemptiveThreshold:
    def test_interruptor_shared_memory(self):
        """_Interruptor is a shared-memory flag: no manager process, no proxies.

        The flag must hold its start/stop semantics in-process and be visible
        from a child process when inherited at process-creation time.
        """
        interruptor = _Interruptor()
        assert not interruptor.collection_stopped()
        interruptor.stop_collection()
        assert interruptor.collection_stopped()
        interruptor.start_collection()
        assert not interruptor.collection_stopped()

        ctx = torch.multiprocessing.get_context("spawn")
        proc = ctx.Process(target=_stop_interruptor, args=(interruptor,))
        proc.start()
        proc.join(timeout=100)
        assert proc.exitcode == 0
        assert interruptor.collection_stopped()

    def test_preemptive_threshold_validation(self):
        """Out-of-range thresholds raise; 1.0 disables the interruptor machinery."""
        env_fn = make_make_env("vec")
        for bad_threshold in (-0.1, 1.5):
            with pytest.raises(ValueError, match="preemptive_threshold"):
                MultiSyncCollector(
                    create_env_fn=[env_fn] * 2,
                    policy=make_policy("vec"),
                    frames_per_batch=20,
                    total_frames=20,
                    preemptive_threshold=bad_threshold,
                )

        collector = MultiSyncCollector(
            create_env_fn=[env_fn] * 2,
            policy=make_policy("vec"),
            frames_per_batch=20,
            total_frames=20,
            preemptive_threshold=1.0,
            cat_results="stack",
        )
        try:
            # Preemption can never fire at 1.0: no interruptor should be built
            # and every collected frame should be valid.
            assert collector.interruptor is None
            assert collector.preemptive_threshold == 1.0
            for batch in collector:
                assert (batch["collector", "traj_ids"] != -1).all()
        finally:
            collector.shutdown()

    @pytest.mark.parametrize("env_name", ["conv", "vec"])
    def test_sync_collector_interruptor_mechanism(self, env_name, seed=100):
        def env_fn(seed):
            env = make_make_env(env_name)()
            env.set_seed(seed)
            return env

        policy = make_policy(env_name)
        interruptor = _Interruptor()
        interruptor.start_collection()

        collector = Collector(
            create_env_fn=env_fn,
            create_env_kwargs={"seed": seed},
            policy=policy,
            frames_per_batch=50,
            total_frames=200,
            device="cpu",
            interruptor=interruptor,
            split_trajs=False,
        )

        interruptor.stop_collection()
        for batch in collector:
            assert batch["collector", "traj_ids"][0] != -1
            assert batch["collector", "traj_ids"][1] == -1
        collector.shutdown()
        del collector

    @pytest.mark.parametrize(
        "env_name", ["vec"]
    )  # 1226: removing "conv" for efficiency
    def test_multisync_collector_interruptor_mechanism(self, env_name, seed=100):
        frames_per_batch = 800

        def env_fn(seed):
            env = make_make_env(env_name)()
            env.set_seed(seed)
            return env

        policy = make_policy(env_name)

        collector = MultiSyncCollector(
            create_env_fn=[env_fn] * 4,
            create_env_kwargs=[{"seed": seed}] * 4,
            policy=policy,
            total_frames=800,
            max_frames_per_traj=50,
            frames_per_batch=frames_per_batch,
            init_random_frames=-1,
            reset_at_each_iter=False,
            device=get_default_devices()[0],
            split_trajs=False,
            preemptive_threshold=0.0,  # stop after one iteration
            cat_results="stack",
        )

        for batch in collector:
            trajectory_ids = batch["collector", "traj_ids"]
            trajectory_ids_mask = trajectory_ids != -1  # valid frames mask
            assert trajectory_ids[trajectory_ids_mask].numel() < frames_per_batch
        collector.shutdown()
        del collector

    def test_multisync_split_trajs_set_seed(self):
        """Test that MultiSyncCollector with split_trajs=True and set_seed works without errors."""
        env_maker = lambda: CountingEnv(max_steps=100)
        policy = RandomPolicy(env_maker().action_spec)
        collector = MultiSyncCollector(
            create_env_fn=[env_maker, env_maker],
            policy=policy,
            total_frames=2000,
            max_frames_per_traj=50,
            frames_per_batch=200,
            init_random_frames=-1,
            reset_at_each_iter=False,
            device="cpu",
            storing_device="cpu",
            cat_results="stack",
            split_trajs=True,
        )
        collector.set_seed(42)
        try:
            for i, data in enumerate(collector):  # noqa: B007
                if i == 2:
                    break
            # Check that traj_ids are unique across the batch
            traj_ids = data.get(("collector", "traj_ids"))
            # Each row is one trajectory; all elements in a row share the same traj_id
            # Check that each trajectory has a unique id
            traj_ids_per_traj = traj_ids.select(-1, 0)
            assert (
                traj_ids_per_traj.unique().numel() == traj_ids_per_traj.numel()
            ), "traj_ids should be unique across trajectories"
        finally:
            collector.shutdown()
            del collector


class TestNestedEnvsCollector:
    def test_multi_collector_nested_env_consistency(self, seed=1):
        torch.manual_seed(seed)
        env_fn = lambda: TransformedEnv(NestedCountingEnv(), InitTracker())
        env = NestedCountingEnv()
        policy = CountingEnvCountPolicy(
            env.full_action_spec[env.action_key], env.action_key
        )

        ccollector = MultiAsyncCollector(
            create_env_fn=[env_fn],
            policy=policy,
            frames_per_batch=20,
            total_frames=100,
            device=get_default_devices()[0],
        )
        try:
            for i, d in enumerate(ccollector):
                if i == 0:
                    c1 = d
                elif i == 1:
                    c2 = d
                else:
                    break
            assert d.names[-1] == "time"
            with pytest.raises(AssertionError):
                assert_allclose_td(c1, c2)
        finally:
            ccollector.shutdown()
            del ccollector

        ccollector = MultiSyncCollector(
            create_env_fn=[env_fn],
            policy=policy,
            frames_per_batch=20,
            total_frames=100,
            device=get_default_devices()[0],
            cat_results="stack",
        )
        try:
            for i, d in enumerate(ccollector):
                if i == 0:
                    d1 = d
                elif i == 1:
                    d2 = d
                else:
                    break
            assert d.names[-1] == "time"
            with pytest.raises(AssertionError):
                assert_allclose_td(d1, d2)
        finally:
            ccollector.shutdown()
            del ccollector
        assert_allclose_td(c1, d1.reshape(c1.shape))
        assert_allclose_td(c2, d2.reshape(c2.shape))

    @pytest.mark.parametrize("nested_obs_action", [True, False])
    @pytest.mark.parametrize("nested_done", [True, False])
    @pytest.mark.parametrize("nested_reward", [True, False])
    def test_collector_nested_env_combinations(
        self,
        nested_obs_action,
        nested_done,
        nested_reward,
        seed=1,
        frames_per_batch=20,
    ):
        env = NestedCountingEnv(
            nest_reward=nested_reward,
            nest_done=nested_done,
            nest_obs_action=nested_obs_action,
        )
        torch.manual_seed(seed)
        policy = CountingEnvCountPolicy(
            env.full_action_spec[env.action_key], env.action_key
        )
        ccollector = Collector(
            create_env_fn=env,
            policy=policy,
            frames_per_batch=frames_per_batch,
            total_frames=100,
            device=get_default_devices()[0],
        )

        for _td in ccollector:
            break
        ccollector.shutdown()
        del ccollector

    @pytest.mark.parametrize("batch_size", [(), (5,), (5, 2)])
    def test_nested_env_dims(self, batch_size, nested_dim=5, frames_per_batch=20):
        env = NestedCountingEnv(batch_size=batch_size, nested_dim=nested_dim)
        env_fn = lambda: NestedCountingEnv(batch_size=batch_size, nested_dim=nested_dim)
        torch.manual_seed(0)
        policy = CountingEnvCountPolicy(
            env.full_action_spec[env.action_key], env.action_key
        )
        policy(env.reset())
        ccollector = Collector(
            create_env_fn=env_fn,
            policy=policy,
            frames_per_batch=frames_per_batch,
            total_frames=100,
            device=get_default_devices()[0],
        )

        for _td in ccollector:
            break
        ccollector.shutdown()
        del ccollector
        assert ("data", "reward") not in _td.keys(True)
        assert _td.batch_size == (*batch_size, frames_per_batch // prod(batch_size))
        assert _td["data"].batch_size == (
            *batch_size,
            frames_per_batch // prod(batch_size),
            nested_dim,
        )
        assert _td["next", "data"].batch_size == (
            *batch_size,
            frames_per_batch // prod(batch_size),
            nested_dim,
        )


class TestHeterogeneousEnvsCollector:
    @pytest.mark.parametrize("batch_size", [(), (2,), (2, 1)])
    @pytest.mark.parametrize("frames_per_batch", [4, 8, 16])
    def test_collector_heterogeneous_env(
        self, batch_size, frames_per_batch, seed=1, max_steps=4
    ):
        batch_size = torch.Size(batch_size)
        env = HeterogeneousCountingEnv(max_steps=max_steps - 1, batch_size=batch_size)
        torch.manual_seed(seed)
        device = get_default_devices()[0]
        policy = HeterogeneousCountingEnvPolicy(env.input_spec["full_action_spec"])
        ccollector = Collector(
            create_env_fn=env,
            policy=policy,
            frames_per_batch=frames_per_batch,
            total_frames=100,
            device=device,
        )

        for _td in ccollector:
            break
        ccollector.shutdown()
        collected_frames = frames_per_batch // batch_size.numel()

        for i in range(env.n_nested_dim):
            if collected_frames >= max_steps:
                agent_obs = _td["lazy"][(0,) * len(batch_size)][..., i][f"tensor_{i}"]
                for _ in range(i + 1):
                    agent_obs = agent_obs.mean(-1)
                assert (
                    agent_obs
                    == torch.arange(max_steps, device=device).repeat(
                        collected_frames // max_steps
                    )
                ).all()  # Check reset worked
            assert (_td["lazy"][..., i]["action"] == 1).all()
        del ccollector

    def test_multi_collector_heterogeneous_env_consistency(
        self, seed=1, frames_per_batch=20, batch_dim=10
    ):
        env = HeterogeneousCountingEnv(max_steps=3, batch_size=(batch_dim,))
        torch.manual_seed(seed)
        env_fn = lambda: TransformedEnv(env, InitTracker())
        check_env_specs(env_fn(), return_contiguous=False)
        policy = HeterogeneousCountingEnvPolicy(env.input_spec["full_action_spec"])

        ccollector = MultiAsyncCollector(
            create_env_fn=[env_fn],
            policy=policy,
            frames_per_batch=frames_per_batch,
            total_frames=100,
            device=get_default_devices()[0],
        )
        try:
            for i, d in enumerate(ccollector):
                if i == 0:
                    c1 = d
                elif i == 1:
                    c2 = d
                else:
                    break
            assert d.names[-1] == "time"
            with pytest.raises(AssertionError):
                assert_allclose_td(c1, c2)
        finally:
            ccollector.shutdown()

        ccollector = MultiSyncCollector(
            create_env_fn=[env_fn],
            policy=policy,
            frames_per_batch=frames_per_batch,
            total_frames=100,
            device=get_default_devices()[0],
            cat_results="stack",
        )
        try:
            for i, d in enumerate(ccollector):
                if i == 0:
                    d1 = d
                elif i == 1:
                    d2 = d
                else:
                    break
            assert d.names[-1] == "time"
            with pytest.raises(AssertionError):
                assert_allclose_td(d1, d2)
        finally:
            ccollector.shutdown()
            del ccollector

        assert_allclose_td(c1.unsqueeze(0), d1)
        assert_allclose_td(c2.unsqueeze(0), d2)


class TestMultiKeyEnvsCollector:
    @pytest.mark.parametrize("batch_size", [(), (2,), (2, 1)])
    @pytest.mark.parametrize("frames_per_batch", [4, 8, 16])
    @pytest.mark.parametrize("max_steps", [2, 3])
    def test_collector(self, batch_size, frames_per_batch, max_steps, seed=1):
        env = MultiKeyCountingEnv(batch_size=batch_size, max_steps=max_steps)
        torch.manual_seed(seed)
        device = get_default_devices()[0]
        policy = MultiKeyCountingEnvPolicy(
            env.input_spec["full_action_spec"].to(device)
        )
        ccollector = Collector(
            create_env_fn=env,
            policy=policy,
            frames_per_batch=frames_per_batch,
            total_frames=100,
            device=device,
        )

        for _td in ccollector:
            break
        ccollector.shutdown()
        del ccollector
        for done_key in env.done_keys:
            assert _replace_last(done_key, "_reset") not in _td.keys(True, True)
        check_rollout_consistency_multikey_env(_td, max_steps=max_steps)

    def test_multi_collector_consistency(
        self, seed=1, frames_per_batch=20, batch_dim=10
    ):
        env = MultiKeyCountingEnv(batch_size=(batch_dim,))
        env_fn = lambda: env
        torch.manual_seed(seed)
        device = get_default_devices()[0]
        policy = MultiKeyCountingEnvPolicy(
            env.input_spec["full_action_spec"].to(device), deterministic=True
        )

        ccollector = MultiAsyncCollector(
            create_env_fn=[env_fn],
            policy=policy,
            frames_per_batch=frames_per_batch,
            total_frames=100,
            device=device,
        )
        for i, d in enumerate(ccollector):
            if i == 0:
                c1 = d
            elif i == 1:
                c2 = d
            else:
                break
        assert d.names[-1] == "time"
        with pytest.raises(AssertionError):
            assert_allclose_td(c1, c2)
        ccollector.shutdown()

        ccollector = MultiSyncCollector(
            create_env_fn=[env_fn],
            policy=policy,
            frames_per_batch=frames_per_batch,
            total_frames=100,
            device=get_default_devices()[0],
            cat_results="stack",
        )
        for i, d in enumerate(ccollector):
            if i == 0:
                d1 = d
            elif i == 1:
                d2 = d
            else:
                break
        assert d.names[-1] == "time"
        with pytest.raises(AssertionError):
            assert_allclose_td(d1, d2)
        ccollector.shutdown()
        del ccollector

        assert_allclose_td(c1.unsqueeze(0), d1)
        assert_allclose_td(c2.unsqueeze(0), d2)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() and (not has_mps()),
    reason="No casting if no cuda",
)
class TestUpdateParams:
    class DummyEnv(EnvBase):
        def __init__(self, device, batch_size=[]):  # noqa: B006
            super().__init__(batch_size=batch_size, device=device)
            self.state = torch.zeros(self.batch_size, device=device)
            self.observation_spec = Composite(state=Unbounded(shape=(), device=device))
            self.action_spec = Unbounded(shape=batch_size, device=device)
            self.reward_spec = Unbounded(shape=(*batch_size, 1), device=device)

        def _step(
            self,
            tensordict,
        ):
            action = tensordict.get("action")
            self.state += action
            return TensorDict(
                {
                    "state": self.state.clone(),
                    "reward": self.reward_spec.zero(),
                    **self.full_done_spec.zero(),
                },
                self.batch_size,
                device=self.device,
            )

        def _reset(self, tensordict=None):
            self.state.zero_()
            return TensorDict(
                {"state": self.state.clone()}, self.batch_size, device=self.device
            )

        def _set_seed(self, seed: int | None) -> None:
            ...

    class Policy(TensorDictModuleBase):
        def __init__(self):
            super().__init__()
            self.param = nn.Parameter(torch.zeros(()))
            self.register_buffer("buf", torch.zeros(()))
            self.in_keys = []
            self.out_keys = ["action"]

        def forward(self, td):
            td["action"] = (self.param + self.buf.to(self.param.device)).expand(
                td.shape
            )
            return td

    class SlowTwoReadModule(nn.Module):
        """Reads two parameters with a pause in between.

        The pause keeps the worker inside a policy call for most of the time it
        runs, so a weight update that is not atomic with respect to policy calls
        shows up as a call that read ``first`` and ``second`` from two versions.
        """

        def __init__(self):
            super().__init__()
            self.first = nn.Parameter(torch.zeros(()))
            self.second = nn.Parameter(torch.zeros(()))

        def forward(self, state):
            first = self.first.detach().clone()
            time.sleep(0.01)
            second = self.second.detach().clone()
            return torch.zeros_like(state), first, second

    @pytest.mark.parametrize(
        "make_scheme",
        [
            pytest.param(
                functools.partial(SharedMemWeightSyncScheme, atomic=True),
                id="SharedMemWeightSyncScheme-atomic",
            ),
            pytest.param(
                MultiProcessWeightSyncScheme, id="MultiProcessWeightSyncScheme"
            ),
        ],
    )
    def test_update_never_tears_running_policy(self, make_scheme):
        policy = TensorDictModule(
            TestUpdateParams.SlowTwoReadModule(),
            in_keys=["state"],
            out_keys=["action", "first", "second"],
        )
        env = EnvCreator(lambda: TestUpdateParams.DummyEnv(device="cpu"))
        col = MultiAsyncCollector(
            [env, env],
            policy,
            frames_per_batch=4,
            total_frames=-1,
            weight_sync_schemes={"policy": make_scheme()},
        )
        num_updates = 15
        torn_calls = 0
        try:
            for sent, data in enumerate(col):
                torn_calls += int((data["first"] != data["second"]).sum())
                if sent == num_updates:
                    break
                with torch.no_grad():
                    policy.module.first.fill_(sent + 1)
                    policy.module.second.fill_(sent + 1)
                col.update_policy_weights_()
        finally:
            col.shutdown()
        assert torn_calls == 0
        assert (data["first"] > 0).all()

    @pytest.mark.parametrize(
        "make_scheme",
        [
            pytest.param(
                functools.partial(SharedMemWeightSyncScheme, atomic=True),
                id="SharedMemWeightSyncScheme-atomic",
            ),
            pytest.param(
                MultiProcessWeightSyncScheme, id="MultiProcessWeightSyncScheme"
            ),
        ],
    )
    def test_update_syncs_postproc_module(self, make_scheme):
        """A module of the workers' postproc synced by its own scheme gets the trainer's weights."""
        env = ContinuousActionVecMockEnv()
        obs_dim = env.observation_spec["observation"].shape[-1]
        action_dim = env.action_spec.shape[-1]
        policy = TensorDictModule(
            nn.Linear(obs_dim, action_dim), in_keys=["observation"], out_keys=["action"]
        )
        value_net = TensorDictModule(
            nn.Linear(obs_dim, 1), in_keys=["observation"], out_keys=["state_value"]
        )
        col = MultiSyncCollector(
            [ContinuousActionVecMockEnv] * 2,
            policy,
            frames_per_batch=20,
            total_frames=-1,
            postproc=GAE(gamma=0.9, lmbda=0.9, value_network=value_net),
            replay_buffer=ReplayBuffer(storage=LazyTensorStorage(100), shared=True),
            weight_sync_schemes={
                "policy": make_scheme(),
                "postproc.value_network": make_scheme(),
            },
        )
        try:
            next(iter(col))
            with torch.no_grad():
                policy.module.weight.fill_(0.25)
                value_net.module.weight.fill_(0.5)
                value_net.module.bias.fill_(-2.0)
            start = time.monotonic()
            col.update_policy_weights_(
                weights_dict={"policy": None, "postproc.value_network": None}
            )
            assert time.monotonic() - start < 30
            policy_weights = col.get_distant_attr("policy.module.weight")
            value_weights = col.get_distant_attr("postproc.value_network.module.weight")
            value_biases = col.get_distant_attr("postproc.value_network.module.bias")
        finally:
            col.shutdown()
        for policy_weight, value_weight, value_bias in zip(
            policy_weights, value_weights, value_biases
        ):
            torch.testing.assert_close(
                policy_weight.detach(), torch.full((action_dim, obs_dim), 0.25)
            )
            torch.testing.assert_close(
                value_weight.detach(), torch.full((1, obs_dim), 0.5)
            )
            torch.testing.assert_close(value_bias.detach(), torch.full((1,), -2.0))

    def test_multiprocess_update_raises_when_worker_cannot_apply(self):
        """A worker that fails to apply an update makes send() raise instead of hang."""
        env = ContinuousActionVecMockEnv()
        obs_dim = env.observation_spec["observation"].shape[-1]
        action_dim = env.action_spec.shape[-1]
        policy = TensorDictModule(
            nn.Linear(obs_dim, action_dim), in_keys=["observation"], out_keys=["action"]
        )
        col = MultiSyncCollector(
            [ContinuousActionVecMockEnv] * 2,
            policy,
            frames_per_batch=20,
            total_frames=-1,
            weight_sync_schemes={"policy": MultiProcessWeightSyncScheme()},
        )
        try:
            wrong_shape = TensorDict.from_module(policy).apply(
                lambda t: torch.zeros(*t.shape, 2)
            )
            with pytest.raises(RuntimeError, match="failed on the receiver side"):
                col.update_policy_weights_(wrong_shape)
            with torch.no_grad():
                policy.module.weight.fill_(0.25)
            col.update_policy_weights_()
            policy_weights = col.get_distant_attr("policy.module.weight")
        finally:
            col.shutdown()
        for policy_weight in policy_weights:
            torch.testing.assert_close(
                policy_weight.detach(), torch.full((action_dim, obs_dim), 0.25)
            )

    @pytest.mark.parametrize("atomic", [None, False, True])
    def test_shared_mem_atomic_default_warns(self, atomic):
        scheme = SharedMemWeightSyncScheme(atomic=atomic)
        try:
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                scheme.init_on_sender(
                    model=nn.Linear(2, 2),
                    devices=[torch.device("cpu")],
                )
        finally:
            scheme.shutdown()
        warned = [
            w
            for w in record
            if issubclass(w.category, FutureWarning) and "v0.16" in str(w.message)
        ]
        assert len(warned) == (atomic is None)

    def test_shared_mem_atomic_standalone_send_reads_the_model(self):
        """send() without weights pushes the model given to init_on_sender."""
        train = nn.Linear(2, 2)
        scheme = SharedMemWeightSyncScheme(atomic=True)
        scheme.init_on_sender(model=train, devices=[torch.device("cpu")])
        ctx = mp.get_context("spawn")
        requests, replies = ctx.Queue(), ctx.Queue()
        proc = ctx.Process(
            target=_report_received_weights, args=(scheme, requests, replies)
        )
        proc.start()
        try:
            scheme.connect()
            with torch.no_grad():
                train.weight.fill_(3.0)
                train.bias.fill_(-1.0)
            scheme.send()
            requests.put("report")
            received = replies.get(timeout=60)
        finally:
            requests.put("stop")
            proc.join(30)
            scheme.shutdown()
        torch.testing.assert_close(received["weight"], torch.full((2, 2), 3.0))
        torch.testing.assert_close(received["bias"], torch.full((2,), -1.0))

    @pytest.mark.parametrize("sync", [False, True])
    def test_shared_mem_atomic_send_survives_dead_worker(self, sync, monkeypatch):
        monkeypatch.setattr(torchrl.weight_update._shared, "WEIGHT_SYNC_TIMEOUT", 1.0)
        policy = TensorDictModule(
            TestUpdateParams.SlowTwoReadModule(),
            in_keys=["state"],
            out_keys=["action", "first", "second"],
        )
        env = EnvCreator(lambda: TestUpdateParams.DummyEnv(device="cpu"))
        col = MultiAsyncCollector(
            [env, env],
            policy,
            frames_per_batch=4,
            total_frames=-1,
            weight_sync_schemes={
                "policy": SharedMemWeightSyncScheme(atomic=True, sync=sync)
            },
        )
        try:
            col.procs[0].kill()
            col.procs[0].join()
            start = time.monotonic()
            col.update_policy_weights_()
            col.update_policy_weights_()
            assert time.monotonic() - start < 30
        finally:
            col.shutdown()

    @pytest.mark.parametrize(
        "collector",
        [
            functools.partial(MultiSyncCollector, cat_results="stack"),
            MultiAsyncCollector,
        ],
    )
    @pytest.mark.parametrize("give_weights", [True, False])
    @pytest.mark.parametrize(
        "policy_device,env_device",
        [
            ["cpu", get_default_devices()[0]],
            [get_default_devices()[0], "cpu"],
            # ["cpu", "cuda:0"],  # 1226: faster execution
            # ["cuda:0", "cpu"],
            # ["cuda", "cuda:0"],
            # ["cuda:0", "cuda"],
        ],
    )
    @pytest.mark.parametrize(
        "weight_sync_scheme",
        [None, MultiProcessWeightSyncScheme, SharedMemWeightSyncScheme],
    )
    def test_param_sync(
        self, give_weights, collector, policy_device, env_device, weight_sync_scheme
    ):
        policy = TestUpdateParams.Policy().to(policy_device)

        env = EnvCreator(lambda: TestUpdateParams.DummyEnv(device=env_device))
        device = env().device
        env = [env]
        kwargs = {}
        if weight_sync_scheme is not None:
            kwargs["weight_sync_schemes"] = {"policy": weight_sync_scheme()}
        col = collector(
            env,
            policy,
            device=device,
            total_frames=200,
            frames_per_batch=10,
            **kwargs,
        )
        try:
            for i, data in enumerate(col):
                if i == 0:
                    assert (data["action"] == 0).all()
                    # update policy
                    policy.param.data += 1
                    policy.buf.data += 2
                    if give_weights:
                        p_w = TensorDict.from_module(policy)
                    else:
                        p_w = None
                    col.update_policy_weights_(p_w)
                elif i == 20:
                    if (data["action"] == 1).all():
                        raise RuntimeError("Failed to update buffer")
                    elif (data["action"] == 2).all():
                        raise RuntimeError("Failed to update params")
                    elif (data["action"] == 0).all():
                        raise RuntimeError("Failed to update params and buffers")
                    assert (data["action"] == 3).all()
        finally:
            col.shutdown()
            del col

    @pytest.mark.parametrize(
        "collector",
        [
            functools.partial(MultiSyncCollector, cat_results="stack"),
            MultiAsyncCollector,
        ],
    )
    @pytest.mark.parametrize("give_weights", [True, False])
    @pytest.mark.parametrize(
        "policy_device,env_device",
        [
            ["cpu", get_default_devices()[0]],
            [get_default_devices()[0], "cpu"],
            # ["cpu", "cuda:0"],  # 1226: faster execution
            # ["cuda:0", "cpu"],
            # ["cuda", "cuda:0"],
            # ["cuda:0", "cuda"],
        ],
    )
    @pytest.mark.parametrize(
        "weight_sync_scheme",
        [None, MultiProcessWeightSyncScheme, SharedMemWeightSyncScheme],
    )
    def test_param_sync_mixed_device(
        self, give_weights, collector, policy_device, env_device, weight_sync_scheme
    ):
        # Skip multi-collectors on macOS with older PyTorch when MPS is available.
        # On macOS: "fork" causes segfaults after MPS initialization (even with CPU tensors),
        # and "spawn" on older PyTorch (<2.5) can't handle some multiprocessing scenarios.
        is_multi_collector = collector is not Collector
        is_macos = sys.platform == "darwin"
        is_old_pytorch = version.parse(torch.__version__).base_version < "2.5.0"
        mps_available = torch.backends.mps.is_available()
        if is_multi_collector and is_macos and is_old_pytorch and mps_available:
            pytest.skip(
                "Multi-collectors are not supported on macOS with MPS available and PyTorch < 2.5.0 "
                "due to multiprocessing compatibility issues with MPS initialization."
            )

        with torch.device("cpu"):
            policy = TestUpdateParams.Policy()
        policy.param = nn.Parameter(policy.param.data.to(policy_device))
        assert policy.buf.device == torch.device("cpu")

        env = EnvCreator(lambda: TestUpdateParams.DummyEnv(device=env_device))
        device = env().device
        env = [env]
        kwargs = {}
        if weight_sync_scheme is not None:
            kwargs["weight_sync_schemes"] = {"policy": weight_sync_scheme()}
        col = collector(
            env,
            policy,
            device=device,
            total_frames=200,
            frames_per_batch=10,
            **kwargs,
        )
        try:
            for i, data in enumerate(col):
                if i == 0:
                    assert (data["action"] == 0).all()
                    # update policy
                    policy.param.data += 1
                    policy.buf.data += 2
                    assert policy.buf.device == torch.device("cpu")
                    if give_weights:
                        p_w = TensorDict.from_module(policy)
                    else:
                        p_w = None
                    col.update_policy_weights_(p_w)
                elif i == 20:
                    if (data["action"] == 1).all():
                        raise RuntimeError("Failed to update buffer")
                    elif (data["action"] == 2).all():
                        raise RuntimeError("Failed to update params")
                    elif (data["action"] == 0).all():
                        raise RuntimeError("Failed to update params and buffers")
                    assert (data["action"] == 3).all()
        finally:
            col.shutdown()
            del col

    @pytest.mark.gpu
    @pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < 3,
        reason="requires at least 3 CUDA devices",
    )
    def test_shared_device_weight_update(self):
        """Test that weight updates work correctly when multiple workers share the same device.

        This test specifically validates the per-worker queue implementation in SharedMemWeightSyncScheme.
        When workers 0 and 2 share cuda:2, each should receive its own copy of the weights through
        dedicated queues, preventing race conditions that could occur with a single shared queue.

        Note: This test only uses SharedMemWeightSyncScheme (not MultiProcessWeightSyncScheme) because
        the latter sends tensors through pipes, which we want to avoid.
        """
        # Create policy on cuda:0
        policy = TensorDictModule(
            nn.Linear(7, 7, device="cuda:0"),
            in_keys=["observation"],
            out_keys=["action"],
        )

        def make_env():
            return ContinuousActionVecMockEnv()

        # Create collector with workers on cuda:2, cuda:1, cuda:2
        # Workers 0 and 2 share cuda:2 - this is the key test case
        collector = MultiAsyncCollector(
            [make_env, make_env, make_env],
            policy=policy,
            frames_per_batch=30,
            total_frames=300,
            device=["cuda:2", "cuda:1", "cuda:2"],
            storing_device=["cuda:2", "cuda:1", "cuda:2"],
            weight_sync_schemes={"policy": SharedMemWeightSyncScheme()},
        )

        try:
            # Collect first batch to initialize workers
            for _ in collector:
                break

            # Get initial weights
            old_weight = policy.module.weight.data.clone()

            # Modify policy weights on cuda:0
            for p in policy.parameters():
                p.data += torch.randn_like(p)

            new_weight = policy.module.weight.data.clone()
            assert not torch.allclose(
                old_weight, new_weight
            ), "Weights should have changed"

            # Update weights - this should propagate to all workers via their dedicated queues
            collector.update_policy_weights_()

            # Collect more batches to ensure weights are propagated
            for i, _ in enumerate(collector):
                if i >= 2:
                    break

            # Get state dict from all workers
            state_dict = collector.state_dict()

            # Verify all workers have the new weights, including both workers on cuda:2
            for worker_idx in range(3):
                worker_key = f"worker{worker_idx}"
                assert (
                    "policy_state_dict" in state_dict[worker_key]
                ), f"Worker {worker_idx} should have policy_state_dict"
                worker_weight = state_dict[worker_key]["policy_state_dict"][
                    "module.weight"
                ]
                torch.testing.assert_close(
                    worker_weight.cpu(),
                    new_weight.cpu(),
                    msg=(
                        f"Worker {worker_idx} weights don't match expected weights. "
                        f"Workers 0 and 2 share device cuda:2, worker 1 is on cuda:1. "
                        f"This test validates that the per-worker queue system correctly "
                        f"distributes weights even when multiple workers share a device."
                    ),
                )
        finally:
            collector.shutdown()
            del collector


class TestPolicyVersion:
    """End-to-end checks for ``track_policy_version`` on data collectors.

    The contract: when a collector is constructed with
    ``track_policy_version=True``, every collected frame must carry a
    ``policy_version`` key, and that value must bump exactly once per real
    weight update (``update_policy_weights_()``), regardless of how many
    iterations are pulled from the collector.
    """

    class _Env(EnvBase):
        def __init__(self, device="cpu"):
            super().__init__(batch_size=(), device=device)
            self.observation_spec = Composite(
                observation=Unbounded(shape=(2,), device=device)
            )
            self.action_spec = Unbounded(shape=(2,), device=device)
            self.reward_spec = Unbounded(shape=(1,), device=device)

        def _step(self, td):
            return TensorDict(
                {
                    "observation": torch.zeros(2, device=self.device),
                    "reward": torch.zeros(1, device=self.device),
                    **self.full_done_spec.zero(),
                },
                (),
                device=self.device,
            )

        def _reset(self, td=None):
            return TensorDict(
                {"observation": torch.zeros(2, device=self.device)},
                (),
                device=self.device,
            )

        def _set_seed(self, seed):
            ...

    @staticmethod
    def _make_policy():
        return TensorDictModule(
            nn.Linear(2, 2), in_keys=["observation"], out_keys=["action"]
        )

    def test_single_collector_bumps_on_update(self):
        """``Collector`` bumps policy_version on each weight update."""
        policy = self._make_policy()
        collector = Collector(
            self._Env,
            policy=policy,
            total_frames=60,
            frames_per_batch=10,
            track_policy_version=True,
        )
        try:
            it = iter(collector)
            batch0 = next(it)
            v0 = batch0["next", "policy_version"]
            assert v0.dtype == torch.int64
            # Version is constant within a batch (no update happened mid-batch).
            assert (v0 == v0[0]).all()

            # No update yet -> next batch keeps the same version.
            batch1 = next(it)
            assert (batch1["next", "policy_version"] == v0[0]).all()

            collector.update_policy_weights_()
            batch2 = next(it)
            assert (batch2["next", "policy_version"] == v0[0] + 1).all()

            # A second update bumps again, but a continue-without-update doesn't.
            collector.update_policy_weights_()
            batch3 = next(it)
            assert (batch3["next", "policy_version"] == v0[0] + 2).all()
            batch4 = next(it)
            assert (batch4["next", "policy_version"] == v0[0] + 2).all()
        finally:
            collector.shutdown()

    def test_single_collector_restores_policy_version(self):
        """Collector state preserves its policy revision across reconstruction."""
        collector = Collector(
            self._Env,
            policy=self._make_policy(),
            total_frames=60,
            frames_per_batch=10,
            track_policy_version=True,
        )
        try:
            collector.update_policy_weights_()
            collector.update_policy_weights_()
            state_dict = collector.state_dict()
            saved_version = collector.policy_version
        finally:
            collector.shutdown()

        restored = Collector(
            self._Env,
            policy=self._make_policy(),
            total_frames=60,
            frames_per_batch=10,
            track_policy_version=True,
        )
        try:
            restored.load_state_dict(state_dict)
            assert restored.policy_version == saved_version
            restored.update_policy_weights_()
            assert restored.policy_version == saved_version + 1
        finally:
            restored.shutdown()

    def test_multi_collector_restores_worker_policy_versions(self):
        """Multiprocess restore preserves each worker's policy revision."""
        collector = MultiSyncCollector(
            [self._Env, self._Env],
            policy=self._make_policy(),
            frames_per_batch=20,
            total_frames=200,
            cat_results="stack",
            track_policy_version=True,
            weight_sync_schemes={"policy": MultiProcessWeightSyncScheme()},
        )
        try:
            collector.update_policy_weights_()
            collector.update_policy_weights_()
            assert collector.policy_version == 2
            assert collector.worker_policy_versions() == {0: 2, 1: 2}

            scheme = collector._weight_sync_schemes["policy"]
            with patch.object(scheme, "send", side_effect=RuntimeError("sync failed")):
                with pytest.raises(RuntimeError, match="sync failed"):
                    collector.update_policy_weights_()
            assert collector.policy_version is None
            assert collector.worker_policy_versions() == {0: 2, 1: 2}

            collector.update_policy_weights_(worker_ids=[0])
            assert collector.policy_version is None
            assert collector.worker_policy_versions() == {0: 3, 1: 2}
            state_dict = collector.state_dict()
            assert state_dict["policy_version"] is None
            saved_versions = collector.worker_policy_versions()
        finally:
            collector.shutdown()

        restored = MultiSyncCollector(
            [self._Env, self._Env],
            policy=self._make_policy(),
            frames_per_batch=20,
            total_frames=200,
            cat_results="stack",
            track_policy_version=True,
            weight_sync_schemes={"policy": MultiProcessWeightSyncScheme()},
        )
        try:
            restored.load_state_dict(state_dict)
            assert restored.policy_version is None
            assert restored.worker_policy_versions() == saved_versions
        finally:
            restored.shutdown()

    def test_async_weight_update_invalidates_aggregate_policy_version(self):
        collector = MultiSyncCollector(
            [self._Env, self._Env],
            policy=self._make_policy(),
            frames_per_batch=20,
            total_frames=200,
            cat_results="stack",
            track_policy_version=True,
            weight_sync_schemes={"policy": SharedMemWeightSyncScheme(sync=False)},
        )
        try:
            assert collector.policy_version == 0
            collector.update_policy_weights_()
            assert collector.policy_version is None
        finally:
            collector.shutdown()

    @pytest.mark.parametrize(
        "collector_cls",
        [
            functools.partial(MultiSyncCollector, cat_results="stack"),
            MultiAsyncCollector,
        ],
        ids=["multi_sync", "multi_async"],
    )
    @pytest.mark.parametrize(
        "weight_sync_scheme_cls",
        [MultiProcessWeightSyncScheme, SharedMemWeightSyncScheme],
        ids=["mp", "shared_mem"],
    )
    def test_multi_collector_bumps_on_update(
        self, collector_cls, weight_sync_scheme_cls
    ):
        """Worker-side policy_version follows real weight updates.

        Regression for the case where the worker's ``PolicyVersion`` transform
        was never incremented from the parent's ``update_policy_weights_()``,
        leaving all worker batches tagged with version 0.
        """
        policy = self._make_policy()
        collector = collector_cls(
            [self._Env, self._Env],
            policy=policy,
            frames_per_batch=20,
            total_frames=200,
            track_policy_version=True,
            weight_sync_schemes={"policy": weight_sync_scheme_cls()},
        )
        try:
            it = iter(collector)
            batch0 = next(it)
            v0 = batch0["next", "policy_version"]
            # All workers start at the same initial version (0 by default).
            v0_val = int(v0.flatten()[0].item())
            assert (v0 == v0_val).all()
            assert collector.policy_version == v0_val
            assert collector.worker_policy_versions() == {0: v0_val, 1: v0_val}

            # Iterations without weight updates must not bump the version.
            for _ in range(2):
                batch = next(it)
                assert (batch["next", "policy_version"] == v0_val).all(), (
                    f"Worker version drifted without weight update: "
                    f"{batch['next', 'policy_version']}"
                )

            collector.update_policy_weights_()
            # The worker bumps once it has actually applied the new weights.
            # In async mode, a batch already in flight at the time of the
            # update may straddle the bump (some frames pre-, some post-).
            # Drain until we see a batch fully at the bumped version, with
            # a sane safety cap so we don't loop forever on a regression.
            target = v0_val + 1
            assert collector.policy_version == target
            assert collector.worker_policy_versions() == {0: target, 1: target}
            for _ in range(10):
                batch = next(it)
                if (batch["next", "policy_version"] == target).all():
                    break
            else:
                raise AssertionError(
                    f"Worker version did not reach {target} within 10 batches "
                    f"after a single update_policy_weights_(); last batch: "
                    f"{batch['next', 'policy_version']}"
                )

            # And no further bumps should occur on subsequent continues that
            # are not preceded by an update.
            batch_no_update = next(it)
            assert (batch_no_update["next", "policy_version"] == target).all(), (
                f"Worker version drifted past {target} without an update: "
                f"{batch_no_update['next', 'policy_version']}"
            )
        finally:
            collector.shutdown()

    @pytest.mark.parametrize("track_policy_version", [False, True])
    def test_multi_async_replay_buffer_preserves_policy_version(
        self, track_policy_version
    ):
        """Worker annotations are part of the shared replay-buffer schema."""
        env_fn = functools.partial(CountingEnv, max_steps=4)
        env = env_fn()
        policy = RandomPolicy(env.action_spec)
        env.close()
        replay_buffer = ReplayBuffer(
            storage=LazyTensorStorage(64), batch_size=4, shared=True
        )
        collector = MultiAsyncCollector(
            [env_fn],
            policy,
            replay_buffer=replay_buffer,
            frames_per_batch=8,
            total_frames=16,
            trajs_per_batch=1,
            track_policy_version=track_policy_version,
        )
        try:
            list(collector)
        finally:
            collector.shutdown()

        stored = replay_buffer.storage[: len(replay_buffer)]
        if track_policy_version:
            assert ("next", "policy_version") in stored.keys(True, True)
            assert stored["next", "policy_version"].dtype == torch.int64
        else:
            assert ("next", "policy_version") not in stored.keys(True, True)

    def test_multi_collector_rejects_incompatible_policy_version_schema(self):
        env = self._Env()
        replay_buffer = ReplayBuffer(storage=LazyTensorStorage(16))
        replay_buffer.extend(env.fake_tensordict().unsqueeze(0))
        env.close()

        with pytest.raises(RuntimeError, match="initialized without the required"):
            MultiAsyncCollector(
                [self._Env],
                self._make_policy(),
                replay_buffer=replay_buffer,
                frames_per_batch=4,
                total_frames=4,
                track_policy_version=True,
            )

    def test_multi_collector_accepts_preinitialized_shared_uuid_version_schema(self):
        tracker = PolicyVersion(version_type="uuid")
        env = self._Env()
        fake_td = env.fake_tensordict()
        fake_td.set("next", tracker._step(fake_td, fake_td.get("next")))
        replay_buffer = ReplayBuffer(storage=LazyTensorStorage(16), shared=True)
        replay_buffer.extend(fake_td.unsqueeze(0))
        env.close()

        collector = MultiAsyncCollector(
            [self._Env],
            self._make_policy(),
            replay_buffer=replay_buffer,
            frames_per_batch=4,
            total_frames=4,
            track_policy_version=tracker,
        )
        try:
            list(collector)
        finally:
            collector.shutdown()

        assert len(replay_buffer) > 1
        assert all(
            replay_buffer.storage[: len(replay_buffer)]["next", "policy_version"]
        )


class TestAggregateReset:
    def test_aggregate_reset_to_root(self):
        # simple
        td = TensorDict({"_reset": torch.zeros((1,), dtype=torch.bool)}, [])
        assert _aggregate_end_of_traj(td).shape == ()
        # td with batch size
        td = TensorDict({"_reset": torch.zeros((1,), dtype=torch.bool)}, [1])
        assert _aggregate_end_of_traj(td).shape == (1,)
        td = TensorDict({"_reset": torch.zeros((1, 2), dtype=torch.bool)}, [1])
        assert _aggregate_end_of_traj(td).shape == (1,)
        # nested td
        td = TensorDict(
            {
                "_reset": torch.zeros((1,), dtype=torch.bool),
                "a": {"_reset": torch.zeros((1, 2), dtype=torch.bool)},
            },
            [1],
        )
        assert _aggregate_end_of_traj(td).shape == (1,)
        # nested td with greater number of dims
        td = TensorDict(
            {
                "_reset": torch.zeros(
                    (1, 2),
                    dtype=torch.bool,
                ),
                "a": {"_reset": torch.zeros((1, 2), dtype=torch.bool)},
            },
            [1, 2],
        )
        # test reduction
        assert _aggregate_end_of_traj(td).shape == (1, 2)
        td = TensorDict(
            {
                "_reset": torch.zeros(
                    (1, 2),
                    dtype=torch.bool,
                ),
                "a": {"_reset": torch.ones((1, 2), dtype=torch.bool)},
            },
            [1, 2],
        )
        # test reduction, partial
        assert _aggregate_end_of_traj(td).shape == (1, 2)
        td = TensorDict(
            {
                "_reset": torch.tensor([True, False]).view(1, 2),
                "a": {"_reset": torch.zeros((1, 2), dtype=torch.bool)},
            },
            [1, 2],
        )
        assert (
            _aggregate_end_of_traj(td) == torch.tensor([True, False]).view(1, 2)
        ).all()
        # with a stack
        td0 = TensorDict(
            {
                "_reset": torch.zeros(
                    (1, 2),
                    dtype=torch.bool,
                ),
                "a": {"_reset": torch.ones((1, 2), dtype=torch.bool)},
                "b": {"c": torch.randn(1, 2)},
            },
            [1, 2],
        )
        td1 = TensorDict(
            {
                "_reset": torch.zeros(
                    (1, 2),
                    dtype=torch.bool,
                ),
                "a": {"_reset": torch.ones((1, 2), dtype=torch.bool)},
                "b": {"c": torch.randn(1, 2, 5)},
            },
            [1, 2],
        )
        td = LazyStackedTensorDict.lazy_stack([td0, td1], 0)
        assert _aggregate_end_of_traj(td).all()

    def test_aggregate_reset_to_root_keys(self):
        # simple
        td = TensorDict({"_reset": torch.zeros((1,), dtype=torch.bool)}, [])
        assert _aggregate_end_of_traj(td, reset_keys=["_reset"]).shape == ()
        # td with batch size
        td = TensorDict({"_reset": torch.zeros((1,), dtype=torch.bool)}, [1])
        assert _aggregate_end_of_traj(td, reset_keys=["_reset"]).shape == (1,)
        td = TensorDict({"_reset": torch.zeros((1, 2), dtype=torch.bool)}, [1])
        assert _aggregate_end_of_traj(td, reset_keys=["_reset"]).shape == (1,)
        # nested td
        td = TensorDict(
            {
                "_reset": torch.zeros((1,), dtype=torch.bool),
                "a": {"_reset": torch.zeros((1, 2), dtype=torch.bool)},
            },
            [1],
        )
        assert _aggregate_end_of_traj(
            td, reset_keys=["_reset", ("a", "_reset")]
        ).shape == (1,)
        # nested td with greater number of dims
        td = TensorDict(
            {
                "_reset": torch.zeros(
                    (1, 2),
                    dtype=torch.bool,
                ),
                "a": {"_reset": torch.zeros((1, 2), dtype=torch.bool)},
            },
            [1, 2],
        )
        # test reduction
        assert _aggregate_end_of_traj(
            td, reset_keys=["_reset", ("a", "_reset")]
        ).shape == (
            1,
            2,
        )
        td = TensorDict(
            {
                "_reset": torch.zeros(
                    (1, 2),
                    dtype=torch.bool,
                ),
                "a": {"_reset": torch.ones((1, 2), dtype=torch.bool)},
            },
            [1, 2],
        )
        assert _aggregate_end_of_traj(td, reset_keys=["_reset", ("a", "_reset")]).all()
        # test reduction, partial
        assert _aggregate_end_of_traj(
            td, reset_keys=["_reset", ("a", "_reset")]
        ).shape == (
            1,
            2,
        )
        td = TensorDict(
            {
                "_reset": torch.tensor(
                    [True, False],
                ).view(1, 2),
                "a": {"_reset": torch.zeros((1, 2), dtype=torch.bool)},
            },
            [1, 2],
        )
        assert (
            _aggregate_end_of_traj(td, reset_keys=["_reset", ("a", "_reset")])
            == torch.tensor([True, False]).view(1, 2)
        ).all()
        # with a stack
        td0 = TensorDict(
            {
                "_reset": torch.zeros(
                    (1, 2),
                    dtype=torch.bool,
                ),
                "a": {"_reset": torch.ones((1, 2), dtype=torch.bool)},
                "b": {"c": torch.randn(1, 2)},
            },
            [1, 2],
        )
        td1 = TensorDict(
            {
                "_reset": torch.zeros(
                    (1, 2),
                    dtype=torch.bool,
                ),
                "a": {"_reset": torch.ones((1, 2), dtype=torch.bool)},
                "b": {"c": torch.randn(1, 2, 5)},
            },
            [1, 2],
        )
        td = LazyStackedTensorDict.lazy_stack([td0, td1], 0)
        assert _aggregate_end_of_traj(td, reset_keys=["_reset", ("a", "_reset")]).all()

    def test_aggregate_reset_to_root_errors(self):
        # the order matters: if the first or another key is missing, the ValueError is raised at a different line
        with pytest.raises(ValueError, match=PARTIAL_MISSING_ERR):
            _aggregate_end_of_traj(
                TensorDict({"_reset": False}, []),
                reset_keys=["_reset", ("another", "_reset")],
            )
        with pytest.raises(ValueError, match=PARTIAL_MISSING_ERR):
            _aggregate_end_of_traj(
                TensorDict({"_reset": False}, []),
                reset_keys=[("another", "_reset"), "_reset"],
            )


def _subprocess_test_worker(func, error_queue):
    """Worker function that runs a test function and reports errors via queue."""
    try:
        func()
    except Exception as e:
        error_queue.put((type(e).__name__, str(e), traceback.format_exc()))
    else:
        error_queue.put(None)


def _run_test_in_subprocess(func, timeout=120):
    """Run a test function in a fresh subprocess to avoid thread pool initialization issues.

    This is necessary because torch.set_num_threads() may not work correctly
    if the thread pool has already been initialized in the parent process.
    Running in a fresh subprocess ensures a clean PyTorch state.

    Args:
        func: The test function to run. Must be picklable (module-level function).
        timeout: Timeout in seconds for the subprocess.

    Raises:
        AssertionError: If the test function raises an exception in the subprocess.
    """
    ctx = torch.multiprocessing.get_context("spawn")
    error_queue = ctx.Queue()

    proc = ctx.Process(target=_subprocess_test_worker, args=(func, error_queue))
    proc.start()
    proc.join(timeout=timeout)

    if proc.is_alive():
        proc.terminate()
        proc.join()
        raise AssertionError(f"Test timed out after {timeout} seconds")

    if proc.exitcode != 0:
        try:
            result = error_queue.get_nowait()
        except Exception:
            result = None

        if result is not None:
            exc_type, exc_msg, tb = result
            raise AssertionError(f"Test failed with {exc_type}: {exc_msg}\n{tb}")
        else:
            raise AssertionError(f"Test subprocess exited with code {proc.exitcode}")

    # Check if there was an exception even with exitcode 0
    try:
        result = error_queue.get_nowait()
        if result is not None:
            exc_type, exc_msg, tb = result
            raise AssertionError(f"Test failed with {exc_type}: {exc_msg}\n{tb}")
    except Exception:
        pass


def _test_num_threads_impl():
    """Implementation of test_num_threads that runs in a subprocess."""
    env = ContinuousActionVecMockEnv()
    _main_async_collector_saved = torchrl.collectors._multi_base._main_async_collector
    torchrl.collectors._multi_base._main_async_collector = decorate_thread_sub_func(
        torchrl.collectors._multi_base._main_async_collector, num_threads=3
    )
    num_threads = torch.get_num_threads()
    try:
        c = MultiSyncCollector(
            [env],
            policy=RandomPolicy(env.action_spec),
            num_threads=7,
            num_sub_threads=3,
            total_frames=200,
            frames_per_batch=200,
            cat_results="stack",
        )
        assert (
            torch.get_num_threads() == 7
        ), f"Expected 7 threads, got {torch.get_num_threads()}"
        for _ in c:
            pass
    finally:
        try:
            c.shutdown()
            del c
        except Exception:
            pass
        torchrl.collectors._multi_base._main_async_collector = (
            _main_async_collector_saved
        )
        torch.set_num_threads(num_threads)


def _test_auto_num_threads_impl():
    """Implementation of test_auto_num_threads that runs in a subprocess."""
    init_threads = torch.get_num_threads()

    # Test 1: Single env
    try:
        collector = MultiSyncCollector(
            [ContinuousActionVecMockEnv],
            RandomPolicy(ContinuousActionVecMockEnv().full_action_spec),
            frames_per_batch=3,
            cat_results="stack",
        )
        for _ in collector:
            current = torch.get_num_threads()
            expected = init_threads - 1
            assert current == expected, f"Expected {expected} threads, got {current}"
            break
        collector.shutdown()
        current = torch.get_num_threads()
        assert (
            current == init_threads
        ), f"After shutdown: expected {init_threads} threads, got {current}"
        del collector
        gc.collect()
    finally:
        torch.set_num_threads(init_threads)

    # Test 2: ParallelEnv with 2 workers
    try:
        collector = MultiSyncCollector(
            [ParallelEnv(2, ContinuousActionVecMockEnv)],
            RandomPolicy(ContinuousActionVecMockEnv().full_action_spec.expand(2)),
            frames_per_batch=3,
            cat_results="stack",
        )
        for _ in collector:
            current = torch.get_num_threads()
            expected = init_threads - 2
            assert current == expected, f"Expected {expected} threads, got {current}"
            break
        collector.shutdown()
        current = torch.get_num_threads()
        assert (
            current == init_threads
        ), f"After shutdown: expected {init_threads} threads, got {current}"
        del collector
        gc.collect()
    finally:
        torch.set_num_threads(init_threads)


class TestLibThreading:
    @pytest.mark.skipif(
        IS_OSX,
        reason="setting different threads across workers can randomly fail on OSX.",
    )
    def test_num_threads(self):
        _run_test_in_subprocess(_test_num_threads_impl)

    @pytest.mark.skipif(
        IS_OSX or IS_WINDOWS,
        reason="setting different threads across workers can randomly fail on OSX.",
    )
    def test_auto_num_threads(self):
        _run_test_in_subprocess(_test_auto_num_threads_impl)


class TestUniqueTraj:
    @pytest.mark.skipif(not _has_gym, reason="Gym not available")
    @pytest.mark.parametrize("cat_results", ["stack", 0])
    def test_unique_traj_sync(self, cat_results):
        stack_results = cat_results == "stack"
        buffer = ReplayBuffer(
            storage=LazyTensorStorage(900, ndim=2 + stack_results), batch_size=16
        )
        c = MultiSyncCollector(
            [SerialEnv(2, EnvCreator(lambda: GymEnv("CartPole-v1")))] * 3,
            policy=RandomPolicy(GymEnv("CartPole-v1").action_spec),
            total_frames=900,
            frames_per_batch=300,
            cat_results=cat_results,
        )
        try:
            for d in c:
                buffer.extend(d)
            assert c._use_buffers
            traj_ids = buffer[:].get(("collector", "traj_ids"))
            # Ideally, we'd like that (sorted_traj.values == sorted_traj.indices).all()
            #  but in practice, one env can reach the end of the rollout and do a reset
            #  (which we don't want to prevent) and increment the global traj count,
            #  when the others have not finished yet. In that case, this traj number will never
            #  appear.
            # sorted_traj = traj_ids.unique().sort()
            # assert (sorted_traj.values == sorted_traj.indices).all()
            # assert traj_ids.unique().numel() == traj_ids.max() + 1

            # check that trajs are not overlapping
            if stack_results:
                sets = [
                    set(batch)
                    for collectors in traj_ids.tolist()
                    for batch in collectors
                ]
            else:
                sets = [set(batch) for batch in traj_ids.tolist()]

            for i in range(len(sets) - 1):
                for j in range(i + 1, len(sets)):
                    assert sets[i].intersection(sets[j]) == set()
        finally:
            c.shutdown()
            del c

    def test_reset_at_each_iter_starts_new_trajectories(self):
        env = CountingEnv(max_steps=100)
        collector = Collector(
            env,
            CountingEnvCountPolicy(env.action_spec),
            frames_per_batch=4,
            total_frames=12,
            reset_at_each_iter=True,
        )
        seen = set()
        try:
            for batch in collector:
                assert batch["observation"].squeeze(-1).tolist() == [0, 1, 2, 3]
                traj_ids = set(batch["collector", "traj_ids"].tolist())
                assert len(traj_ids) == 1
                assert not traj_ids & seen
                seen |= traj_ids
        finally:
            collector.shutdown()

    def test_reset_at_each_iter_trajs_per_batch(self):
        env = CountingEnv(max_steps=2)
        collector = Collector(
            env,
            CountingEnvCountPolicy(env.action_spec),
            frames_per_batch=4,
            total_frames=16,
            reset_at_each_iter=True,
            trajs_per_batch=1,
            traj_format="cat",
        )
        try:
            for batch in collector:
                obs = batch["observation"].squeeze(-1)
                torch.testing.assert_close(
                    obs, torch.arange(obs.numel(), dtype=obs.dtype)
                )
                assert collector.stats()["trajectory_pending_frames"] == 0
        finally:
            collector.shutdown()

    def test_reset_starts_new_trajectories(self):
        env = CountingEnv(max_steps=100, batch_size=[2])
        collector = Collector(
            env,
            CountingEnvCountPolicy(env.action_spec),
            frames_per_batch=4,
            total_frames=-1,
        )

        def collect():
            batch = next(batches)
            return (
                batch["observation"].squeeze(-1).tolist(),
                batch["collector", "traj_ids"][:, 0].tolist(),
            )

        try:
            batches = iter(collector)
            _, ids = collect()
            collector.reset(index=torch.zeros(2, 1, dtype=torch.bool))
            assert collect() == ([[2, 3], [2, 3]], ids)
            collector.reset(index=torch.tensor([[True], [False]]))
            obs, partial_ids = collect()
            assert obs == [[0, 1], [4, 5]]
            assert partial_ids[0] not in ids
            assert partial_ids[1] == ids[1]
            collector.reset()
            obs, full_ids = collect()
            assert obs == [[0, 1], [0, 1]]
            assert not set(full_ids) & set(ids + partial_ids)
        finally:
            collector.shutdown()

    def test_partial_reset_trajs_per_batch(self):
        env = SerialEnv(
            3,
            [
                functools.partial(CountingEnv, max_steps=1),
                functools.partial(CountingEnv, max_steps=6),
                functools.partial(CountingEnv, max_steps=6),
            ],
        )
        collector = Collector(
            env,
            CountingEnvCountPolicy(env.action_spec),
            frames_per_batch=6,
            total_frames=-1,
            trajs_per_batch=1,
            traj_format="cat",
        )
        try:
            batches = iter(collector)
            trajectories = [next(batches)]
            collector.reset(index=torch.tensor([[False], [False], [True]]))
            assert collector.stats()["trajectory_pending_frames"] == 2
            trajectories += [next(batches) for _ in range(5)]
            assert sum(traj.numel() == 7 for traj in trajectories) == 2
            traj_ids = [
                traj["collector", "traj_ids"][0].item() for traj in trajectories
            ]
            assert len(set(traj_ids)) == len(traj_ids)
            for traj in trajectories:
                obs = traj["observation"].squeeze(-1)
                torch.testing.assert_close(
                    obs, torch.arange(obs.numel(), dtype=obs.dtype)
                )
        finally:
            collector.shutdown()

    def test_partial_reset_state_carrying_env(self):
        torch.manual_seed(0)
        env = SerialEnv(2, PendulumEnv)
        collector = Collector(env, None, frames_per_batch=4, total_frames=-1)
        try:
            batches = iter(collector)
            last_th = next(batches)["next", "th"][:, -1].tolist()
            collector.reset(index=torch.tensor([True, False]))
            first_th = next(batches)["th"][:, 0].tolist()
            assert first_th[0] != last_th[0]
            assert first_th[1] == last_th[1]
        finally:
            collector.shutdown()


class TestDynamicEnvs:
    def test_dynamic_sync_collector(self):
        env = EnvWithDynamicSpec()
        policy = RandomPolicy(env.action_spec)
        collector = Collector(env, policy, frames_per_batch=20, total_frames=100)
        for data in collector:
            assert isinstance(data, LazyStackedTensorDict)
            assert data.names[-1] == "time"

    @pytest.mark.parametrize("policy_device", [None, *get_default_devices()])
    def test_dynamic_multisync_collector(self, policy_device):
        env = EnvWithDynamicSpec
        spec = env().action_spec
        if policy_device is not None:
            spec = spec.to(policy_device)
        policy = RandomPolicy(spec)
        collector = MultiSyncCollector(
            [env],
            policy,
            frames_per_batch=20,
            total_frames=100,
            use_buffers=False,
            cat_results="stack",
            policy_device=policy_device,
            env_device="cpu",
            storing_device="cpu",
        )
        for data in collector:
            assert isinstance(data, LazyStackedTensorDict)
            assert data.names[-1] == "time"

    def test_dynamic_multiasync_collector(self):
        env = EnvWithDynamicSpec
        policy = RandomPolicy(env().action_spec)
        collector = MultiAsyncCollector(
            [env],
            policy,
            frames_per_batch=20,
            total_frames=100,
            # use_buffers=False,
        )
        for data in collector:
            assert isinstance(data, LazyStackedTensorDict)
            assert data.names[-1] == "time"


@pytest.mark.skipif(not _has_gym, reason="gym required for this test")
class TestCollectorsNonTensor:
    class AddNontTensorData(Transform):
        def _call(self, next_tensordict: TensorDictBase) -> TensorDictBase:
            next_tensordict[
                "nt"
            ] = f"a string! - {next_tensordict.get('step_count').item()}"
            return next_tensordict

        def _reset(
            self, tensordict: TensorDictBase, tensordict_reset: TensorDictBase
        ) -> TensorDictBase:
            return tensordict_reset.set("nt", NonTensorData("reset!"))

        def transform_observation_spec(
            self, observation_spec: TensorSpec
        ) -> TensorSpec:
            observation_spec["nt"] = NonTensor(shape=())
            return observation_spec

    @classmethod
    def make_env(cls):
        return (
            GymEnv(CARTPOLE_VERSIONED())
            .append_transform(StepCounter())
            .append_transform(cls.AddNontTensorData())
        )

    def test_simple(self):
        torch.manual_seed(0)
        env = self.make_env()
        env.set_seed(0)
        collector = Collector(env, frames_per_batch=10, total_frames=200)
        result = []
        for data in collector:
            result.append(data)
        result = torch.cat(result)
        for i, val in enumerate(result["nt"][1:]):
            if val == "a string! - 1":
                assert result["nt"][i] == "reset!"
            elif val.startswith("a string!"):
                assert result["next", "nt"][i] == val
                int1 = int(val.split(" - ")[-1])
                int0 = int(result["nt"][i].split(" - ")[-1])
                assert int0 + 1 == int1
            elif val == "reset!":
                assert result["next", "nt"][i + 1] == "a string! - 1", i

    @pytest.mark.parametrize("use_buffers", [True, False])
    def test_sync(self, use_buffers):
        torch.manual_seed(0)
        collector = MultiSyncCollector(
            [self.make_env, self.make_env],
            frames_per_batch=10,
            total_frames=200,
            cat_results="stack",
            use_buffers=use_buffers,
        )
        try:
            result = []
            for data in collector:
                result.append(data)
            results = torch.cat(result)
            for result in results.unbind(0):
                for i, val in enumerate(result["nt"][1:]):
                    if val == "a string! - 1":
                        assert result["nt"][i] == "reset!"
                    elif val.startswith("a string!"):
                        assert result["next", "nt"][i] == val
                        int1 = int(val.split(" - ")[-1])
                        int0 = int(result["nt"][i].split(" - ")[-1])
                        assert int0 + 1 == int1
                    elif val == "reset!":
                        assert result["next", "nt"][i + 1] == "a string! - 1", i
        finally:
            collector.shutdown()
            del collector

    @pytest.mark.parametrize("use_buffers", [True, False])
    def test_async(self, use_buffers):
        torch.manual_seed(0)
        collector = MultiAsyncCollector(
            [self.make_env, self.make_env],
            frames_per_batch=10,
            total_frames=200,
            use_buffers=use_buffers,
        )
        try:
            results = []
            for data in collector:
                results.append(data)
            for result in results:
                for i, val in enumerate(result["nt"][1:]):
                    if val == "a string! - 1":
                        assert result["nt"][i] == "reset!"
                    elif val.startswith("a string!"):
                        assert result["next", "nt"][i] == val
                        int1 = int(val.split(" - ")[-1])
                        int0 = int(result["nt"][i].split(" - ")[-1])
                        assert int0 + 1 == int1
                    elif val == "reset!":
                        assert result["next", "nt"][i + 1] == "a string! - 1", i
        finally:
            collector.shutdown()
            del collector


class TestCollectHooks:
    def test_post_collect_hook_called(self):
        call_count = 0

        def hook(result):
            nonlocal call_count
            call_count += 1

        collector = Collector(
            ContinuousActionVecMockEnv,
            RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=16,
            total_frames=64,
            post_collect_hook=hook,
        )
        try:
            batches = list(collector)
            assert len(batches) > 0, "collector should yield batches"
            assert call_count == len(
                batches
            ), f"hook was called {call_count} times, expected {len(batches)}"
        finally:
            collector.shutdown()

    def test_post_collect_hook_receives_yielded_batch(self):
        received_batches = []

        def postproc(result):
            result = result.clone()
            result.set("hook_marker", torch.ones(result.batch_size, dtype=torch.bool))
            return result

        def hook(result):
            assert "hook_marker" in result.keys()
            received_batches.append(result)

        collector = Collector(
            ContinuousActionVecMockEnv,
            RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=16,
            total_frames=64,
            postproc=postproc,
            post_collect_hook=hook,
        )
        try:
            batches = list(collector)
            assert len(batches) > 0
            assert len(received_batches) == len(batches)
            for batch, received in zip(batches, received_batches):
                assert batch is received
        finally:
            collector.shutdown()

    def test_post_collect_hook_for_metrics(self):
        total_frames = 0

        def compute_metrics(result):
            nonlocal total_frames
            total_frames += result.numel()

        collector = Collector(
            ContinuousActionVecMockEnv,
            RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=16,
            total_frames=64,
            post_collect_hook=compute_metrics,
        )
        try:
            list(collector)
            assert total_frames == 64
        finally:
            collector.shutdown()

    def test_post_collect_hook_runs_before_replay_write(self):
        hook_calls = 0

        def hook(result):
            nonlocal hook_calls
            hook_calls += 1
            result.set("hook_marker", torch.ones(result.batch_size, dtype=torch.bool))

        env = ContinuousActionVecMockEnv()
        rb = ReplayBuffer(storage=LazyTensorStorage(64, device="cpu"))
        collector = Collector(
            env,
            RandomPolicy(env.action_spec),
            frames_per_batch=16,
            total_frames=32,
            replay_buffer=rb,
            post_collect_hook=hook,
        )
        try:
            outputs = list(collector)
        finally:
            collector.shutdown()

        assert outputs == [None, None]
        assert hook_calls == 2
        assert rb[:]["hook_marker"].all()

    def test_hooks_none_by_default(self):
        collector = Collector(
            ContinuousActionVecMockEnv,
            RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=16,
            total_frames=64,
        )
        try:
            assert collector.pre_collect_hook is None
            assert collector.post_collect_hook is None
            list(collector)
        finally:
            collector.shutdown()

    def test_pre_collect_hook_called_from_constructor(self):
        call_count = 0

        def hook():
            nonlocal call_count
            call_count += 1

        collector = Collector(
            ContinuousActionVecMockEnv,
            RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=16,
            total_frames=64,
            pre_collect_hook=hook,
        )
        try:
            batches = list(collector)
            assert call_count == len(batches)
        finally:
            collector.shutdown()

    def test_hook_setters(self):
        pre_count = 0
        post_count = 0

        def pre_hook():
            nonlocal pre_count
            pre_count += 1

        def post_hook(result):
            nonlocal post_count
            post_count += 1

        collector = Collector(
            ContinuousActionVecMockEnv,
            RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=16,
            total_frames=64,
        )
        assert collector.pre_collect_hook is None
        assert collector.post_collect_hook is None

        collector.pre_collect_hook = pre_hook
        collector.post_collect_hook = post_hook
        assert collector.pre_collect_hook is pre_hook
        assert collector.post_collect_hook is post_hook

        try:
            batches = list(collector)
            assert pre_count == len(batches)
            assert post_count == len(batches)
        finally:
            collector.shutdown()

    def test_hook_exception_propagates(self):
        def hook(result):
            raise RuntimeError("hook failed")

        collector = Collector(
            ContinuousActionVecMockEnv,
            RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=16,
            total_frames=64,
            post_collect_hook=hook,
        )
        try:
            with pytest.raises(RuntimeError, match="hook failed"):
                list(collector)
        finally:
            collector.shutdown()

    @pytest.mark.parametrize("collector_cls", [MultiSyncCollector, MultiAsyncCollector])
    def test_hooks_run_in_multiprocess_workers(self, collector_cls):
        manager = torch.multiprocessing.Manager()
        hook_calls = manager.list()

        def pre_hook():
            hook_calls.append(("pre", os.getpid()))

        def post_hook(result):
            hook_calls.append(("post", os.getpid(), result.numel()))

        collector = collector_cls(
            [ContinuousActionVecMockEnv, ContinuousActionVecMockEnv],
            policy=RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=16,
            total_frames=128,
            pre_collect_hook=pre_hook,
            post_collect_hook=post_hook,
        )
        try:
            list(collector)
            pids = {entry[1] for entry in hook_calls}
            assert pids
            assert os.getpid() not in pids
            assert len(pids) == 2
            assert {entry[0] for entry in hook_calls} == {"pre", "post"}
        finally:
            collector.shutdown()
            manager.shutdown()

    def test_multiprocess_hook_setters_update_workers(self):
        manager = torch.multiprocessing.Manager()
        hook_calls = manager.list()
        collector = MultiSyncCollector(
            [ContinuousActionVecMockEnv, ContinuousActionVecMockEnv],
            policy=RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=16,
            total_frames=64,
        )

        def pre_hook():
            hook_calls.append(("pre", os.getpid()))

        def post_hook(result):
            hook_calls.append(("post", os.getpid()))

        try:
            collector.pre_collect_hook = pre_hook
            collector.post_collect_hook = post_hook
            list(collector)
            pids = {entry[1] for entry in hook_calls}
            assert os.getpid() not in pids
            assert len(pids) == 2
            assert {entry[0] for entry in hook_calls} == {"pre", "post"}
        finally:
            collector.shutdown()
            manager.shutdown()


class TestCollectorRemoteHelpers:
    def test_local_map_fn_and_get_distant_attr(self):
        collector = Collector(
            ContinuousActionVecMockEnv,
            RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=16,
            total_frames=16,
            worker_idx=5,
        )
        try:
            assert collector.get_distant_attr("worker_idx") == 5
            assert collector.map_fn(
                "get_distant_attr",
                list_of_args=[("worker_idx",), ("frames_per_batch",)],
            ) == [5, 16]
            with pytest.raises(ValueError, match="same length"):
                collector.map_fn(
                    "get_distant_attr",
                    list_of_args=[("worker_idx",)],
                    list_of_kwargs=[{}, {}],
                )
        finally:
            collector.shutdown()

    @pytest.mark.parametrize("collector_cls", [MultiSyncCollector, MultiAsyncCollector])
    def test_multiprocess_map_fn_and_get_distant_attr(self, collector_cls):
        collector = collector_cls(
            [ContinuousActionVecMockEnv, ContinuousActionVecMockEnv],
            policy=RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=16,
            total_frames=32,
        )
        try:
            assert collector.get_distant_attr("worker_idx") == [0, 1]
            assert collector.map_fn(
                "get_distant_attr",
                list_of_args=[("worker_idx",), ("worker_idx",)],
            ) == [0, 1]
            with pytest.raises(ValueError, match="Expected 2 argument entries"):
                collector.map_fn("get_distant_attr", list_of_args=[("worker_idx",)])
        finally:
            collector.shutdown()

    @pytest.mark.skipif(not _has_ray, reason="requires ray.")
    def test_ray_map_fn_and_get_distant_attr(self):
        collector = RayCollector(
            [ContinuousActionVecMockEnv, ContinuousActionVecMockEnv],
            policy=RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=16,
            total_frames=32,
            num_collectors=2,
            ray_init_config={"num_cpus": 2, "include_dashboard": False},
            remote_configs={"num_cpus": 1, "num_gpus": 0},
        )
        try:
            assert collector.get_distant_attr("worker_idx") == [0, 1]
            assert collector.map_fn(
                "get_distant_attr",
                list_of_args=[("worker_idx",), ("worker_idx",)],
            ) == [0, 1]
            with pytest.raises(ValueError, match="Expected 2 argument entries"):
                collector.map_fn("get_distant_attr", list_of_args=[("worker_idx",)])
        finally:
            collector.shutdown()


class TestCollectorStats:
    def test_single_collector_stats(self):
        collector = Collector(
            ContinuousActionVecMockEnv,
            RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=16,
            total_frames=32,
        )
        try:
            stats = collector.stats()
            assert stats["frames"] == 0
            assert stats["batches"] == 0
            assert stats["total_frames"] == 32
            assert stats["requested_frames_per_batch"] == 16
            assert not stats["completed"]
            frames_seen = []
            for _ in collector:
                frames_seen.append(collector.stats()["frames"])
            stats = collector.stats()
            assert frames_seen == [16, 32]
            assert stats["batches"] == 2
            assert stats["completed"]
        finally:
            collector.shutdown()

    def test_single_collector_stats_policy_version(self):
        collector = Collector(
            ContinuousActionVecMockEnv,
            RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=16,
            total_frames=32,
            track_policy_version=True,
        )
        try:
            assert isinstance(collector.stats().get("policy_version"), int)
        finally:
            collector.shutdown()

    def test_stats_is_serializable(self):
        collector = Collector(
            ContinuousActionVecMockEnv,
            RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=16,
            total_frames=32,
        )
        try:
            for _ in collector:
                break
            deserialized = json.loads(json.dumps(collector.stats()))
            assert deserialized["frames"] == 16
        finally:
            collector.shutdown()

    @pytest.mark.parametrize(
        "write_kwargs",
        [
            pytest.param({"trajs_per_batch": 1}, id="legacy"),
            pytest.param({"replay_write_mode": "trajectory"}, id="explicit-trajectory"),
        ],
    )
    def test_complete_trajectory_progress_and_checkpoint(self, write_kwargs):
        env = TransformedEnv(CountingEnv(max_steps=2), StepCounter(2))
        replay_buffer = ReplayBuffer(storage=LazyTensorStorage(32))
        collector = Collector(
            env,
            RandomPolicy(env.action_spec),
            frames_per_batch=1,
            total_frames=8,
            replay_buffer=replay_buffer,
            **write_kwargs,
        )
        try:
            collector_iter = iter(collector)
            assert next(collector_iter) is None
            stats = collector.stats()
            assert stats["stepped_frames"] == 1
            assert stats["trajectory_pending_frames"] == 1
            assert stats["trajectory_completed_frames"] == 0
            assert stats["replay_written_frames"] == 0
            assert stats["completed_trajectories"] == 0

            assert next(collector_iter) is None
            stats = collector.stats()
            assert stats["stepped_frames"] == 2
            assert stats["trajectory_pending_frames"] == 0
            assert stats["trajectory_completed_frames"] == 2
            assert stats["replay_written_frames"] == 2
            assert stats["completed_trajectories"] == 1

            assert next(collector_iter) is None
            checkpoint = collector.state_dict()
            assert collector.stats()["trajectory_pending_frames"] == 1
            collector.reset()
            stats = collector.stats()
            assert stats["trajectory_pending_frames"] == 0
            assert stats["stepped_frames"] == 3
            assert stats["trajectory_completed_frames"] == 2
        finally:
            collector.shutdown()
            env.close(raise_if_closed=False)

        resumed_env = TransformedEnv(CountingEnv(max_steps=2), StepCounter(2))
        resumed = Collector(
            resumed_env,
            RandomPolicy(resumed_env.action_spec),
            frames_per_batch=1,
            total_frames=8,
            replay_buffer=ReplayBuffer(storage=LazyTensorStorage(32)),
            **write_kwargs,
        )
        try:
            resumed.load_state_dict(checkpoint, strict=False)
            stats = resumed.stats()
            assert stats["stepped_frames"] == 3
            assert stats["trajectory_completed_frames"] == 2
            assert stats["replay_written_frames"] == 2
            assert stats["completed_trajectories"] == 1
            # Collector checkpoints do not serialize environment or partial
            # trajectory payloads, so resume starts with no in-flight frames.
            assert stats["trajectory_pending_frames"] == 0
        finally:
            resumed.shutdown()
            resumed_env.close(raise_if_closed=False)

    @pytest.mark.parametrize(
        "write_kwargs",
        [
            pytest.param({"trajs_per_batch": 1}, id="legacy"),
            pytest.param({"replay_write_mode": "trajectory"}, id="explicit-trajectory"),
        ],
    )
    def test_multiprocess_trajectory_progress_is_parent_shared(self, write_kwargs):
        max_steps = 1_000_000

        def make_env():
            return TransformedEnv(
                CountingEnv(max_steps=max_steps), StepCounter(max_steps)
            )

        probe = make_env()
        try:
            policy = CountingEnvCountPolicy(probe.action_spec)
        finally:
            probe.close(raise_if_closed=False)
        collector = MultiAsyncCollector(
            [make_env, make_env],
            policy,
            frames_per_batch=1,
            total_frames=-1,
            replay_buffer=ReplayBuffer(storage=LazyTensorStorage(64), shared=True),
            **write_kwargs,
        )
        try:
            collector.start()
            deadline = time.time() + 30
            while collector.stats()["stepped_frames"] < 2 and time.time() < deadline:
                time.sleep(0.01)

            with collector.pause():
                both = collector.stats(workers="both")
                worker_stepped = sum(
                    both[f"worker_{idx}/stepped_frames"] for idx in range(2)
                )
                assert both["stepped_frames"] == worker_stepped
                assert both["trajectory_pending_frames"] == both["stepped_frames"]
                assert both["trajectory_completed_frames"] == 0
                assert both["replay_written_frames"] == 0

                with patch.object(
                    collector,
                    "map_fn",
                    side_effect=AssertionError("aggregate stats used worker RPC"),
                ):
                    aggregate = collector.stats()
                assert aggregate["stepped_frames"] == worker_stepped
            checkpoint = collector.state_dict()
        finally:
            collector.shutdown()

        assert collector.stats()["trajectory_pending_frames"] == 0

        resumed = MultiAsyncCollector(
            [make_env, make_env],
            policy,
            frames_per_batch=1,
            total_frames=-1,
            replay_buffer=ReplayBuffer(storage=LazyTensorStorage(64), shared=True),
            **write_kwargs,
        )
        try:
            resumed.load_state_dict(checkpoint)
            stats = resumed.stats()
            expected_stepped = sum(
                int(checkpoint[f"worker{idx}"]["collector_progress"]["stepped_frames"])
                for idx in range(2)
            )
            assert stats["stepped_frames"] == expected_stepped
            assert stats["trajectory_pending_frames"] == 0
        finally:
            resumed.shutdown()

    @pytest.mark.parametrize("collector_cls", [MultiSyncCollector, MultiAsyncCollector])
    def test_multiprocess_collector_stats(self, collector_cls):
        collector = collector_cls(
            [ContinuousActionVecMockEnv, ContinuousActionVecMockEnv],
            policy=RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=16,
            total_frames=32,
        )
        try:
            with pytest.raises(ValueError, match="workers must be one of"):
                collector.stats(workers="bogus")
            for _ in collector:
                break
            stats = collector.stats()
            assert stats["workers"] == 2
            assert stats["workers_alive"] == 2
            assert stats["frames"] >= 16
            both = collector.stats(workers="both")
            assert "frames" in both
            assert "worker_0/frames" in both
            assert "worker_1/frames" in both
            per_worker = collector.stats(workers="per_worker")
            assert "frames" not in per_worker
            assert "worker_0/frames" in per_worker
        finally:
            collector.shutdown()

    @pytest.mark.skipif(not _has_ray, reason="requires ray.")
    def test_ray_stats_during_collection(self, tmp_path):
        entered = tmp_path / "entered"
        release = tmp_path / "release"

        class GatedEnv(ContinuousActionVecMockEnv):
            def _step(self, tensordict):
                entered.touch()
                deadline = time.monotonic() + 30
                while not release.exists():
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Collection gate was not released.")
                    time.sleep(0.01)
                return super()._step(tensordict)

        probe = ContinuousActionVecMockEnv()
        policy = RandomPolicy(probe.action_spec)
        probe.close()
        collector = RayCollector(
            GatedEnv,
            policy=policy,
            frames_per_batch=16,
            total_frames=16,
            num_collectors=1,
            ray_init_config={"num_cpus": 1, "include_dashboard": False},
            remote_configs={"num_cpus": 1, "num_gpus": 0},
        )
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                collecting = executor.submit(next, iter(collector))
                try:
                    deadline = time.monotonic() + 30
                    while not entered.exists():
                        assert time.monotonic() < deadline
                        time.sleep(0.01)
                    stats = collector.stats(workers="both", timeout=1.0)
                    assert stats["workers_alive"] == 1
                    assert stats["worker_0/frames"] == 0
                    assert not collecting.done()
                finally:
                    release.touch()
                assert collecting.result(timeout=30).numel() == 16
        finally:
            collector.shutdown()

    @pytest.mark.skipif(not _has_ray, reason="requires ray.")
    def test_ray_collector_stats(self):
        collector = RayCollector(
            [ContinuousActionVecMockEnv, ContinuousActionVecMockEnv],
            policy=RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=16,
            total_frames=32,
            num_collectors=2,
            ray_init_config={"num_cpus": 2, "include_dashboard": False},
            remote_configs={"num_cpus": 1, "num_gpus": 0},
        )
        try:
            for _ in collector:
                break
            stats = collector.stats()
            assert stats["workers"] == 2
            assert stats["workers_alive"] == 2
            assert stats["frames"] >= 16
            assert stats["worker_frames"] >= 16
            assert stats["requested_frames_per_batch"] == 16
            both = collector.stats(workers="both", timeout=30.0)
            assert "worker_0/frames" in both
            assert "worker_1/frames" in both
        finally:
            collector.shutdown()


class TestCollectorRB:
    @pytest.mark.skipif(not _has_gym, reason="requires gym.")
    def test_collector_rb_sync(self):
        env = SerialEnv(8, lambda cp=CARTPOLE_VERSIONED(): GymEnv(cp))
        env.set_seed(0)
        rb = ReplayBuffer(storage=LazyTensorStorage(256, ndim=2), batch_size=5)
        collector = Collector(
            env,
            RandomPolicy(env.action_spec),
            replay_buffer=rb,
            replay_write_mode="rollout",
            total_frames=256,
            frames_per_batch=16,
        )
        torch.manual_seed(0)

        for c in collector:
            assert c is None
            rb.sample()
        rbdata0 = rb[:].clone()
        collector.shutdown()
        if not env.is_closed:
            env.close()
        del collector, env

        env = SerialEnv(8, lambda cp=CARTPOLE_VERSIONED(): GymEnv(cp))
        env.set_seed(0)
        rb = ReplayBuffer(storage=LazyTensorStorage(256, ndim=2), batch_size=5)
        collector = Collector(
            env, RandomPolicy(env.action_spec), total_frames=256, frames_per_batch=16
        )
        torch.manual_seed(0)

        for i, c in enumerate(collector):
            rb.extend(c)
            torch.testing.assert_close(
                rbdata0[:, : (i + 1) * 2]["observation"], rb[:]["observation"]
            )
            assert c is not None
            rb.sample()

        rbdata1 = rb[:].clone()
        collector.shutdown()
        if not env.is_closed:
            env.close()
        del collector, env
        assert assert_allclose_td(rbdata0, rbdata1)

    @pytest.mark.skipif(not _has_gym, reason="requires gym.")
    @pytest.mark.parametrize("storage_type", [LazyTensorStorage, LazyMemmapStorage])
    def test_collector_with_rb_uses_lazy_stack(self, storage_type, tmpdir):
        """Test that collector uses lazy stack path when replay buffer is provided.

        This tests the optimization where collectors create lazy stacks instead of
        materializing data into a contiguous buffer, allowing the storage to write
        directly to its buffer without intermediate copies.
        """
        if storage_type is LazyMemmapStorage:
            storage = storage_type(1000, scratch_dir=tmpdir)
        else:
            storage = storage_type(1000)

        env = GymEnv(CARTPOLE_VERSIONED())
        env.set_seed(0)
        rb = ReplayBuffer(storage=storage, batch_size=10)
        collector = Collector(
            env,
            RandomPolicy(env.action_spec),
            frames_per_batch=50,
            total_frames=200,
            replay_buffer=rb,
        )
        torch.manual_seed(0)

        try:
            # Track calls to update_at_() - used for tensor indices
            update_at_called = []
            original_update_at = TensorDictBase.update_at_

            def mock_update_at(self, *args, **kwargs):
                update_at_called.append(True)
                return original_update_at(self, *args, **kwargs)

            with patch.object(TensorDictBase, "update_at_", mock_update_at):
                collected_frames = 0
                for data in collector:
                    # When replay buffer is used, collector yields None
                    assert data is None
                    collected_frames += 50

            # Verify update_at_() was called (optimization was used)
            assert len(update_at_called) > 0, "update_at_() should have been called"

            # Verify data was properly stored in the replay buffer
            assert len(rb) == 200, f"Expected 200 frames in buffer, got {len(rb)}"

            # Sample and verify data integrity
            sample = rb.sample(10)
            assert "observation" in sample.keys()
            assert "action" in sample.keys()
            assert "next" in sample.keys()
            assert sample["observation"].shape[0] == 10

            # Verify we can sample multiple times without issues
            for _ in range(5):
                sample = rb.sample(20)
                assert sample["observation"].shape[0] == 20
        finally:
            collector.shutdown()

    @pytest.mark.skipif(not _has_gym, reason="requires gym.")
    @pytest.mark.parametrize("storage_type", [LazyTensorStorage, LazyMemmapStorage])
    def test_collector_with_rb_parallel_env(self, storage_type, tmpdir):
        """Test collector with replay buffer using parallel envs (2D storage).

        With parallel environments, the storage is 2D [max_size, n_steps] and the
        lazy stack has stack_dim=1. This tests that data is correctly stored and
        can be sampled from the replay buffer.
        """
        n_envs = 4

        def make_env():
            return GymEnv(CARTPOLE_VERSIONED())

        env = SerialEnv(n_envs, make_env)
        env.set_seed(0)

        if storage_type is LazyMemmapStorage:
            storage = storage_type(1000, scratch_dir=tmpdir, ndim=2)
        else:
            storage = storage_type(1000, ndim=2)

        rb = ReplayBuffer(storage=storage, batch_size=10)
        collector = Collector(
            env,
            RandomPolicy(env.action_spec),
            frames_per_batch=100,  # 100 frames = 25 steps per env
            total_frames=200,
            replay_buffer=rb,
        )
        torch.manual_seed(0)

        try:
            collected_frames = 0
            for data in collector:
                # When replay buffer is used, collector yields None
                assert data is None
                collected_frames += 100

            # With 2D storage [n_rows, n_steps], len(rb) returns n_rows
            # Each batch adds n_envs rows, so 2 batches = 8 rows
            assert len(rb) >= 8, f"Expected >= 8 rows in buffer, got {len(rb)}"

            # Sample and verify data integrity
            sample = rb.sample(4)
            assert "observation" in sample.keys()
            assert "action" in sample.keys()
            assert "next" in sample.keys()

            # Verify we can sample multiple times without issues
            for _ in range(5):
                sample = rb.sample(4)
        finally:
            collector.shutdown()

    @pytest.mark.skipif(not _has_gym, reason="requires gym.")
    @pytest.mark.parametrize("extend_buffer", [False, True])
    @pytest.mark.parametrize("env_creator", [False, True])
    @pytest.mark.parametrize("storagetype", [LazyTensorStorage, LazyMemmapStorage])
    def test_collector_rb_multisync(
        self, extend_buffer, env_creator, storagetype, tmpdir
    ):
        if not env_creator:
            env = GymEnv(CARTPOLE_VERSIONED()).append_transform(StepCounter())
            env.set_seed(0)
            action_spec = env.action_spec
            env = lambda env=env: env
        else:
            env = EnvCreator(
                lambda cp=CARTPOLE_VERSIONED(): GymEnv(cp).append_transform(
                    StepCounter()
                )
            )
            action_spec = env.meta_data.specs["input_spec", "full_action_spec"]

        if storagetype == LazyMemmapStorage:
            storagetype = functools.partial(LazyMemmapStorage, scratch_dir=tmpdir)
        rb = ReplayBuffer(storage=storagetype(256), batch_size=5)

        collector = MultiSyncCollector(
            [env, env],
            RandomPolicy(action_spec),
            replay_buffer=rb,
            total_frames=256,
            frames_per_batch=32,
            extend_buffer=extend_buffer,
        )
        torch.manual_seed(0)
        pred_len = 0
        for c in collector:
            pred_len += 32
            assert c is None
            assert len(rb) == pred_len
        collector.shutdown()
        assert len(rb) == 256
        if extend_buffer:
            steps_counts = rb["step_count"].squeeze().split(16)
            collector_ids = rb["collector", "traj_ids"].squeeze().split(16)
            for step_count, ids in zip(steps_counts, collector_ids):
                step_countdiff = step_count.diff()
                idsdiff = ids.diff()
                assert (
                    (step_countdiff == 1) | (step_countdiff < 0)
                ).all(), steps_counts
                assert (idsdiff >= 0).all()

    @pytest.mark.skipif(not _has_gym, reason="requires gym.")
    @pytest.mark.parametrize("extend_buffer", [False, True])
    @pytest.mark.parametrize("env_creator", [False, True])
    @pytest.mark.parametrize("storagetype", [LazyTensorStorage, LazyMemmapStorage])
    def test_collector_rb_multiasync(
        self, extend_buffer, env_creator, storagetype, tmpdir
    ):
        if not env_creator:
            env = GymEnv(CARTPOLE_VERSIONED()).append_transform(StepCounter())
            env.set_seed(0)
            action_spec = env.action_spec
            env = lambda env=env: env
        else:
            env = EnvCreator(
                lambda cp=CARTPOLE_VERSIONED(): GymEnv(cp).append_transform(
                    StepCounter()
                )
            )
            action_spec = env.meta_data.specs["input_spec", "full_action_spec"]

        if storagetype == LazyMemmapStorage:
            storagetype = functools.partial(LazyMemmapStorage, scratch_dir=tmpdir)
        rb = ReplayBuffer(storage=storagetype(256), batch_size=5)

        collector = MultiAsyncCollector(
            [env, env],
            RandomPolicy(action_spec),
            replay_buffer=rb,
            total_frames=256,
            frames_per_batch=16,
            extend_buffer=extend_buffer,
        )
        torch.manual_seed(0)
        pred_len = 0
        for c in collector:
            pred_len += 16
            assert c is None
            assert len(rb) >= pred_len
        collector.shutdown()
        assert len(rb) == 256
        if extend_buffer:
            steps_counts = rb["step_count"].squeeze().split(16)
            collector_ids = rb["collector", "traj_ids"].squeeze().split(16)
            for step_count, ids in zip(steps_counts, collector_ids):
                step_countdiff = step_count.diff()
                idsdiff = ids.diff()
                assert (
                    (step_countdiff == 1) | (step_countdiff < 0)
                ).all(), steps_counts
                assert (idsdiff >= 0).all()

    def test_multi_collector_rb_batched_env_writes_time_rows(self):
        """A batched env writes rows of frames_per_batch // num_envs steps into a 1-D storage."""
        make_env = functools.partial(CountingEnv, max_steps=100, batch_size=[2])
        probe = make_env()
        try:
            policy = CountingEnvCountPolicy(probe.action_spec)
        finally:
            probe.close(raise_if_closed=False)
        rb = ReplayBuffer(storage=LazyTensorStorage(16), shared=True)
        collector = MultiSyncCollector(
            [make_env],
            policy,
            replay_buffer=rb,
            frames_per_batch=8,
            total_frames=16,
        )
        try:
            for data in collector:
                assert data is None
        finally:
            collector.shutdown()
        observations = rb[: len(rb)]["observation"].squeeze(-1)
        expected = torch.tensor(
            [[0, 1, 2, 3], [0, 1, 2, 3], [4, 5, 6, 7], [4, 5, 6, 7]]
        )
        torch.testing.assert_close(observations, expected.to(observations.dtype))

    def test_multi_async_replay_buffer_device_metadata(self):
        probe = CountingEnv()
        try:
            policy = RandomPolicy(probe.action_spec)
        finally:
            probe.close(raise_if_closed=False)
        rb = ReplayBuffer(
            storage=LazyTensorStorage(128, device="cpu"),
            batch_size=4,
            shared=True,
        )

        collector = MultiAsyncCollector(
            [CountingEnv, CountingEnv],
            policy,
            replay_buffer=rb,
            total_frames=32,
            frames_per_batch=16,
            postproc=_clear_tensordict_device,
        )
        try:
            for data in collector:
                assert data is None
        finally:
            collector.shutdown()

        assert rb.write_count >= 32
        assert len(rb) > 0
        assert rb.storage[: len(rb)].device == torch.device("cpu")

    def test_runner_managed_replay_buffer_returns_uncloned_rollout(self):
        class RunnerManagedCollector(Collector):
            _ignore_rb = True

        env = CountingEnv()
        rb = ReplayBuffer(storage=LazyTensorStorage(32), batch_size=4)
        postproc_inputs = []

        def postproc(data):
            postproc_inputs.append(data)
            return data

        collector = RunnerManagedCollector(
            env,
            RandomPolicy(env.action_spec),
            frames_per_batch=8,
            total_frames=8,
            replay_buffer=rb,
            extend_buffer=True,
            return_same_td=True,
            postproc=postproc,
        )
        try:
            data = next(iter(collector))
            assert data is postproc_inputs[0]
            rb.extend(data)
            assert len(rb) == 8
        finally:
            collector.shutdown()

    @pytest.mark.skipif(not _has_gym, reason="requires gym.")
    @pytest.mark.parametrize(
        "collector_class", [MultiSyncCollector, MultiAsyncCollector]
    )
    @pytest.mark.parametrize("extend_buffer", [True, False])
    def test_parallel_env_with_multi_collector_and_replay_buffer(
        self, collector_class, extend_buffer
    ):
        """Test that ParallelEnv works with multi-collectors when replay_buffer is given.

        Regression test for issue #3240 / PR #3341.
        The bug was that `_main_async_collector` hardcoded `extend_buffer=False`
        instead of forwarding the user's setting, causing dimension mismatches
        when using ParallelEnv with multi-collectors and replay buffers.
        """

        # Create a ParallelEnv factory - this is the key component that was failing
        def make_parallel_env():
            return ParallelEnv(
                num_workers=2,
                create_env_fn=lambda cp=CARTPOLE_VERSIONED(): GymEnv(
                    cp
                ).append_transform(StepCounter()),
            )

        # Get action spec from a temporary env
        temp_env = make_parallel_env()
        action_spec = temp_env.action_spec
        temp_env.close(raise_if_closed=False)
        del temp_env

        # Create replay buffer with ndim=2 to handle the batch dimension from ParallelEnv
        rb = ReplayBuffer(storage=LazyTensorStorage(512, ndim=2), batch_size=5)

        # Create the multi-collector with ParallelEnv and replay_buffer
        # This combination was failing before the fix
        collector = collector_class(
            [
                make_parallel_env,
                make_parallel_env,
            ],  # 2 workers, each with ParallelEnv(2)
            RandomPolicy(action_spec),
            replay_buffer=rb,
            total_frames=256,
            frames_per_batch=32,
            extend_buffer=extend_buffer,
        )

        try:
            # Collect data - this should not raise dimension mismatch errors
            for c in collector:
                # When replay_buffer is used, iterator yields None
                assert c is None

            # Verify buffer was populated correctly
            assert len(rb) >= 256, f"Expected at least 256 frames, got {len(rb)}"

            # If extend_buffer=True, verify trajectory structure is preserved
            if extend_buffer:
                # Each batch should have consecutive step counts (with resets)
                steps_counts = rb["step_count"].squeeze()
                # Just verify we have valid step counts (StepCounter starts at 0)
                assert steps_counts.min() >= 0
                assert steps_counts.numel() >= 256

        finally:
            collector.shutdown()
            del collector

    @staticmethod
    def _zero_postproc(td):
        # Apply zero to all tensor values in the tensordict
        return torch.zeros_like(td)

    @pytest.mark.parametrize(
        "collector_class",
        [
            Collector,
            functools.partial(MultiSyncCollector, cat_results="stack"),
            MultiAsyncCollector,
        ],
    )
    @pytest.mark.parametrize("use_replay_buffer", [True, False])
    @pytest.mark.parametrize("extend_buffer", [True, False])
    def test_collector_postproc_zeros(
        self, collector_class, use_replay_buffer, extend_buffer
    ):
        """Test that postproc functionality works correctly across all collector types.

        This test verifies that:
        1. Postproc is applied correctly when no replay buffer is used
        2. Postproc is applied correctly when replay buffer is used with extend_buffer=True
        3. Postproc is not applied when replay buffer is used with extend_buffer=False
        4. The behavior is consistent across Sync, MultiaSync, and MultiSync collectors
        """
        # Skip multi-collectors with replay buffer on older Python.
        # There's a known shared memory visibility race condition with Python < 3.10 and the
        # "spawn" multiprocessing start method. The child process writes to shared memory,
        # but the main process may sample before the writes are fully visible.
        is_multi_collector = collector_class != Collector
        if is_multi_collector and use_replay_buffer and sys.version_info < (3, 10):
            pytest.skip(
                "Multi-collectors with replay buffer are not supported on Python < 3.10 "
                "due to shared memory visibility issues with the 'spawn' start method."
            )

        # Create a simple dummy environment
        def make_env():
            env = DiscreteActionVecMockEnv()
            env.set_seed(0)
            return env

        # Create a simple dummy policy
        def make_policy(env):
            return RandomPolicy(env.action_spec)

        # Test parameters
        total_frames = 64
        frames_per_batch = 16

        if use_replay_buffer:
            # Create replay buffer
            rb = ReplayBuffer(
                storage=LazyTensorStorage(256), batch_size=5, compilable=False
            )

            # Test with replay buffer
            if collector_class == Collector:
                collector = collector_class(
                    make_env(),
                    make_policy(make_env()),
                    replay_buffer=rb,
                    total_frames=total_frames,
                    frames_per_batch=frames_per_batch,
                    extend_buffer=extend_buffer,
                    postproc=self._zero_postproc if extend_buffer else None,
                )
            else:
                # MultiSync and MultiaSync collectors
                collector = collector_class(
                    [make_env, make_env],
                    make_policy(make_env()),
                    replay_buffer=rb,
                    total_frames=total_frames,
                    frames_per_batch=frames_per_batch,
                    extend_buffer=extend_buffer,
                    postproc=self._zero_postproc if extend_buffer else None,
                )
            try:
                # Collect data
                collected_frames = 0
                for _ in collector:
                    collected_frames += frames_per_batch
                    if extend_buffer:
                        # With extend_buffer=True, postproc should be applied
                        # Check that the replay buffer contains zeros
                        sample = rb.sample(5)
                        torch.testing.assert_close(
                            sample["observation"],
                            torch.zeros_like(sample["observation"]),
                        )
                        torch.testing.assert_close(
                            sample["action"], torch.zeros_like(sample["action"])
                        )
                        # Check next.reward instead of reward
                        torch.testing.assert_close(
                            sample["next", "reward"],
                            torch.zeros_like(sample["next", "reward"]),
                        )
                    else:
                        # With extend_buffer=False, postproc should not be applied
                        # Check that the replay buffer contains non-zero values
                        sample = rb.sample(5)
                        assert torch.any(sample["observation"] != 0.0)
                        assert torch.any(sample["action"] != 0.0)

                    if collected_frames >= total_frames:
                        break
            finally:
                collector.shutdown()

        else:
            # Test without replay buffer
            if collector_class == Collector:
                collector = collector_class(
                    make_env(),
                    make_policy(make_env()),
                    total_frames=total_frames,
                    frames_per_batch=frames_per_batch,
                    postproc=self._zero_postproc,
                )
            else:
                # MultiSync and MultiaSync collectors
                collector = collector_class(
                    [make_env, make_env],
                    make_policy(make_env()),
                    total_frames=total_frames,
                    frames_per_batch=frames_per_batch,
                    postproc=self._zero_postproc,
                )
            try:
                # Collect data and verify postproc is applied
                for batch in collector:
                    # All values should be zero due to postproc
                    assert torch.all(batch["observation"] == 0.0)
                    assert torch.all(batch["action"] == 0.0)
                    # Check next.reward instead of reward
                    assert torch.all(batch["next", "reward"] == 0.0)
                    break  # Just check first batch
            finally:
                collector.shutdown()


def __deepcopy_error__(*args, **kwargs):
    raise RuntimeError("deepcopy not allowed")


class TestPolicyFactory:
    class MPSWeightUpdaterBase(WeightUpdaterBase):
        def __init__(self, policy_weights, num_workers):
            # Weights are on mps device, which cannot be shared
            self.policy_weights = policy_weights.data
            self.num_workers = num_workers

        def _sync_weights_with_worker(
            self, worker_id: int | torch.device, server_weights: TensorDictBase
        ) -> TensorDictBase:
            # Send weights on cpu - the local workers will do the cpu->mps copy
            self.collector.pipes[worker_id].send((server_weights, "update"))
            val, msg = self.collector.pipes[worker_id].recv()
            assert msg == "updated"
            return server_weights

        def _get_server_weights(self) -> TensorDictBase:
            return self.policy_weights.cpu()

        def _maybe_map_weights(self, server_weights: TensorDictBase) -> TensorDictBase:
            return server_weights

        def all_worker_ids(self) -> list[int] | list[torch.device]:
            return list(range(self.num_workers))

    @pytest.mark.skipif(not _has_gym, reason="requires gym")
    @pytest.mark.parametrize(
        "weight_updater", ["scheme_shared", "scheme_mp", "weight_updater"]
    )
    def test_update_weights(self, weight_updater):
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        env_maker = lambda: GymEnv(PENDULUM_VERSIONED(), device="cpu")
        policy_factory = lambda: TensorDictModule(
            nn.Linear(3, 1, device=device), in_keys=["observation"], out_keys=["action"]
        )
        policy = policy_factory()
        policy_weights = TensorDict.from_module(policy)
        kwargs = {}
        if weight_updater == "scheme_shared":
            scheme = SharedMemWeightSyncScheme()
            kwargs = {"weight_sync_schemes": {"policy": scheme}}
        elif weight_updater == "scheme_mp":
            scheme = MultiProcessWeightSyncScheme()
            kwargs = {"weight_sync_schemes": {"policy": scheme}}
        elif weight_updater == "weight_updater":
            scheme = None
            kwargs = {"weight_updater": self.MPSWeightUpdaterBase(policy_weights, 2)}
        else:
            raise NotImplementedError

        if scheme is not None:
            scheme.init_on_sender(
                model=policy_factory(), devices=[device] * 2, model_id="policy"
            )

        collector = MultiSyncCollector(
            create_env_fn=[env_maker, env_maker],
            policy_factory=policy_factory,
            total_frames=2000,
            max_frames_per_traj=50,
            frames_per_batch=200,
            init_random_frames=-1,
            reset_at_each_iter=False,
            device=device,
            storing_device="cpu",
            **kwargs,
        )
        try:
            if weight_updater == "weight_updater":
                assert collector._legacy_weight_updater

            # When using policy_factory, must pass weights explicitly
            collector.update_policy_weights_(policy_weights)

            for i, data in enumerate(collector):  # noqa: B007
                if i == 2:
                    assert (data["action"] != 0).any()
                    # zero the policy
                    policy_weights.data.zero_()
                    # When using policy_factory, must pass weights explicitly
                    collector.update_policy_weights_(policy_weights)
                elif i == 3:
                    assert (data["action"] == 0).all(), data["action"]
                    break
        finally:
            collector.shutdown()

    @pytest.mark.parametrize(
        "collector_cls",
        [
            functools.partial(MultiSyncCollector, cat_results="stack"),
            MultiAsyncCollector,
        ],
    )
    @pytest.mark.parametrize(
        "weight_sync_scheme_cls",
        [MultiProcessWeightSyncScheme, SharedMemWeightSyncScheme],
    )
    def test_nonserializable_policy_with_factory_and_weight_sync(
        self, collector_cls, weight_sync_scheme_cls
    ):
        """Test that a non-serializable policy can be used on the main node alongside a policy_factory.

        The policy instance is used only for weight extraction on the main node, while
        the policy_factory is what gets sent to and instantiated on workers.
        """

        # Simple continuous-control env
        def create_env():
            return ContinuousActionVecMockEnv()

        # Non-serializable policy instance on main node
        base_module = NonSerializableBiasModule(0.0)
        policy = TensorDictModule(
            base_module, in_keys=["observation"], out_keys=["action"]
        )

        # Serializable factory used to build worker policies
        def policy_factory():
            return TensorDictModule(
                BiasModule(0.0), in_keys=["observation"], out_keys=["action"]
            )

        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        # Weight sync scheme will be initialized on the sender side by the collector,
        # using the policy instance passed above as the source of weights.
        weight_sync_scheme = weight_sync_scheme_cls()

        collector = collector_cls(
            [create_env, create_env],
            policy=policy,
            policy_factory=policy_factory,
            frames_per_batch=16,
            total_frames=64,
            device=device,
            storing_device="cpu",
            weight_sync_schemes={"policy": weight_sync_scheme},
        )

        try:
            # Ensure we can collect at least one batch without serialization issues
            iterator = iter(collector)
            _ = next(iterator)

            # Change the main-node policy weights and update workers without passing weights explicitly
            with torch.no_grad():
                base_module.bias.add_(1.0)

            # This call should:
            # - Use the (non-serializable) policy to extract weights via TensorDict.from_module()
            # - Send those weights through the weight sync scheme
            # - NOT attempt to serialize the policy itself
            collector.update_policy_weights_()

            # Collect again to exercise the updated weights path and ensure workers didn't crash
            _ = next(iterator)
        finally:
            collector.shutdown()

    @pytest.mark.parametrize(
        "collector_cls",
        [
            functools.partial(MultiSyncCollector, cat_results="stack"),
            MultiAsyncCollector,
        ],
    )
    @pytest.mark.parametrize(
        "weight_sync_scheme_cls",
        [MultiProcessWeightSyncScheme, SharedMemWeightSyncScheme],
    )
    def test_weight_update_after_device_cast(
        self, collector_cls, weight_sync_scheme_cls
    ):
        """Test that weight updates reach the worker policy after _get_policy_and_device deepcopies it.

        Regression test: when policy_device differs from the policy's native device,
        _get_policy_and_device creates a deepcopy on the target device. The weight sync
        scheme's model reference (set before the deepcopy) must be updated to point to
        the collector's actual policy, otherwise weight updates silently go to the
        original (unused) object and the worker never sees new weights.
        """
        # Policy on cpu, but collector workers will place it on a different "device".
        # On CPU-only machines we can't truly cross devices, but we can force the
        # deepcopy path by setting policy_device to a device object that differs in
        # identity from the policy's current device.  The key condition in
        # _get_policy_and_device is `p.device != policy_device`; on cpu-only setups
        # torch.device("cpu") == torch.device("cpu") so no deepcopy occurs.
        # Instead, we verify the fix indirectly: create a collector with
        # policy_device=cpu (no deepcopy), zero the main-node weights, call
        # update_policy_weights_, and assert the worker now produces zero actions
        # for BOTH workers, proving both received the update.

        def create_env():
            return ContinuousActionVecMockEnv()

        dummy_env = create_env()
        obs_dim = dummy_env.observation_spec["observation"].shape[-1]
        act_dim = dummy_env.action_spec.shape[-1]
        dummy_env.close()

        device = "cpu"

        # Create a deterministic policy (linear, no bias) so zeroing weights → zero actions
        policy = TensorDictModule(
            nn.Linear(obs_dim, act_dim, bias=False, device=device),
            in_keys=["observation"],
            out_keys=["action"],
        )

        # Initialise with non-zero weights
        with torch.no_grad():
            policy.module.weight.fill_(1.0)

        scheme = weight_sync_scheme_cls()
        collector = collector_cls(
            create_env_fn=[create_env, create_env],
            policy=policy,
            total_frames=100_000,
            frames_per_batch=200,
            init_random_frames=-1,
            reset_at_each_iter=False,
            device=device,
            storing_device="cpu",
            weight_sync_schemes={"policy": scheme},
        )
        try:
            iterator = iter(collector)

            # Collect one batch – actions should be non-zero
            batch0 = next(iterator)
            assert (
                batch0["action"] != 0
            ).any(), "initial policy should produce non-zero actions"

            # Zero the main-node weights and push to workers
            with torch.no_grad():
                policy.module.weight.zero_()
            collector.update_policy_weights_()

            # Collect enough batches to guarantee both workers have been sampled.
            # For MultiAsync we need 2 yields (one per worker); for MultiSync
            # a single yield contains data from all workers.
            n_batches = 3 if collector_cls is MultiAsyncCollector else 2
            for _ in range(n_batches):
                batch = next(iterator)

            # After the updates, ALL workers must produce zero actions
            batch = next(iterator)
            assert (batch["action"] == 0).all(), (
                "After zeroing weights and update_policy_weights_, some worker still "
                "produces non-zero actions – weight update likely lost due to stale "
                "model reference after device-cast deepcopy."
            )
        finally:
            collector.shutdown()


class TestAsyncCollection:
    @pytest.mark.parametrize("total_frames", [-1, 1_000_000_000])
    def test_start_single(self, total_frames):
        rb = ReplayBuffer(storage=LazyMemmapStorage(max_size=1000))
        env = CountingEnv()
        policy = RandomPolicy(action_spec=env.action_spec)
        collector = Collector(
            env,
            policy,
            replay_buffer=rb,
            total_frames=total_frames,
            frames_per_batch=16,
        )
        try:
            collector.start()
            for _ in range(10):
                time.sleep(0.1)
                if len(rb) >= 16:
                    break
            else:
                raise RuntimeError("RB is empty")
            assert len(rb) >= 16
        finally:
            collector.async_shutdown(timeout=10)
            del collector

    def test_pause(self):
        rb = ReplayBuffer(storage=LazyMemmapStorage(max_size=1000))
        env = CountingEnv()
        policy = RandomPolicy(action_spec=env.action_spec)
        collector = AsyncCollector(
            CountingEnv,
            policy,
            replay_buffer=rb,
            total_frames=-1,
            frames_per_batch=16,
        )
        try:
            num_pauses = 0
            collector.start()
            for _ in range(10):
                time.sleep(0.1)
                if len(rb) >= 16:
                    with collector.pause():
                        num_pauses += 1
                        n = rb.write_count
                        for _ in range(10):
                            assert rb.write_count == n
                            time.sleep(0.1)
                    time.sleep(1)
                    assert rb.write_count > n
                    if num_pauses == 2:
                        break
            else:
                raise RuntimeError("RB is empty")
            assert len(rb) >= 16
        finally:
            collector.async_shutdown(timeout=10)
            del collector

    @pytest.mark.parametrize("total_frames", [-1, 1_000_000_000])
    @pytest.mark.parametrize("cls", [MultiAsyncCollector, MultiSyncCollector])
    def test_start_multi(self, total_frames, cls):
        rb = ReplayBuffer(storage=LazyMemmapStorage(max_size=1000))
        policy = RandomPolicy(action_spec=CountingEnv().action_spec)
        collector = cls(
            [CountingEnv, CountingEnv],
            policy,
            replay_buffer=rb,
            total_frames=total_frames,
            frames_per_batch=16,
        )
        try:
            collector.start()
            for _ in range(10):
                time.sleep(0.1)  # Use asyncio.sleep instead of time.sleep
                if len(rb) >= 16:
                    break
            else:
                raise RuntimeError("RB is empty")
            with collector.pause():
                worker_lengths = collector.map_fn("replay_buffer.__len__")
                worker_write_counts = collector.get_distant_attr(
                    "replay_buffer.write_count"
                )
                assert worker_lengths == [len(rb)] * 2
                assert worker_write_counts == [rb.write_count] * 2
        finally:
            collector.async_shutdown()
            del collector

    @pytest.mark.parametrize("total_frames", [-1, 1_000_000_000])
    @pytest.mark.parametrize(
        "cls", [Collector, MultiAsyncCollector, MultiSyncCollector]
    )
    @pytest.mark.parametrize(
        "weight_sync_scheme",
        [None, MultiProcessWeightSyncScheme, SharedMemWeightSyncScheme],
    )
    @pytest.mark.flaky(reruns=3, reruns_delay=0.5)
    def test_start_update_policy(self, total_frames, cls, weight_sync_scheme):
        rb = ReplayBuffer(storage=LazyMemmapStorage(max_size=1000))
        env = CountingEnv()
        m = nn.Linear(env.observation_spec["observation"].shape[-1], 1)
        m.weight.data.fill_(0)
        m.bias.data.fill_(0)
        policy = TensorDictSequential(
            TensorDictModule(
                lambda x: x.float(), in_keys=["observation"], out_keys=["action"]
            ),
            TensorDictModule(m, in_keys=["action"], out_keys=["action"]),
            TensorDictModule(
                lambda x: x.to(torch.int8), in_keys=["action"], out_keys=["action"]
            ),
        )
        td = TensorDict.from_module(policy).data.clone()
        if cls != Collector:
            env = [CountingEnv] * 2

        # Add weight sync schemes for multi-process collectors
        kwargs = {}
        if cls != Collector and weight_sync_scheme is not None:
            kwargs["weight_sync_schemes"] = {"policy": weight_sync_scheme()}

        collector = cls(
            env,
            policy,
            replay_buffer=rb,
            total_frames=total_frames,
            frames_per_batch=16,
            **kwargs,
        )
        try:
            if not isinstance(collector, Collector):
                if weight_sync_scheme is not None:
                    assert isinstance(
                        collector._weight_sync_schemes["policy"], weight_sync_scheme
                    )
                else:
                    assert isinstance(
                        collector._weight_sync_schemes["policy"],
                        SharedMemWeightSyncScheme,
                    )
            collector.start()
            for _ in range(10):
                time.sleep(0.1)
                if len(rb) >= 16:
                    break
            else:
                raise RuntimeError("RB is empty")
            assert (rb[-16:]["action"] == 0).all()
            td["module", "1", "module", "bias"] += 1
            collector.update_policy_weights_(td)
            for _ in range(10):
                time.sleep(0.1)
                if (rb[-16:]["action"] == 1).all():
                    break
            else:
                raise RuntimeError("Failed to update policy weights")
        finally:
            collector.async_shutdown(timeout=10)
            del collector


class TestInitRandomFramesWithStart:
    """Tests for init_random_frames with .start() method for collectors."""

    @pytest.mark.skipif(not _has_gym, reason="requires gym.")
    @pytest.mark.parametrize("cls", [MultiSyncCollector, MultiAsyncCollector])
    @pytest.mark.flaky(reruns=3, reruns_delay=0.5)
    def test_init_random_frames_with_start(self, cls):
        """Test that init_random_frames works with .start() for multi-process collectors.

        This test verifies that:
        1. Collection starts without error when init_random_frames is provided
        2. Data collection proceeds beyond init_random_frames
        3. The replay buffer is properly populated
        """
        init_random_frames = 64
        frames_per_batch = 16
        total_to_collect = 256

        # Create env to get action spec for policy
        env = GymEnv(CARTPOLE_VERSIONED())
        policy = RandomPolicy(env.action_spec)
        env.close()

        rb = ReplayBuffer(storage=LazyTensorStorage(total_to_collect), batch_size=5)

        env_fns = [
            lambda: GymEnv(CARTPOLE_VERSIONED()),
            lambda: GymEnv(CARTPOLE_VERSIONED()),
        ]
        collector = cls(
            env_fns,
            policy,
            replay_buffer=rb,
            total_frames=-1,
            frames_per_batch=frames_per_batch,
            init_random_frames=init_random_frames,
        )

        try:
            # Start the collector - this should NOT raise an error even with init_random_frames
            collector.start()

            # Wait for enough data to be collected - should go beyond init_random_frames
            for _ in range(100):
                time.sleep(0.1)
                if rb.write_count >= total_to_collect:
                    break
            else:
                raise RuntimeError(
                    f"Not enough data collected: {rb.write_count} < {total_to_collect}. "
                    f"init_random_frames was {init_random_frames}."
                )

            # Verify that collection proceeded beyond init_random_frames
            assert (
                rb.write_count >= total_to_collect
            ), f"Expected at least {total_to_collect} frames, got {rb.write_count}"

            # Verify that data has expected structure
            sample = rb[:16]
            assert "observation" in sample.keys()
            assert "action" in sample.keys()
            assert "next" in sample.keys()

        finally:
            collector.async_shutdown(timeout=10)
            del collector


class TestCollectorProfiling:
    """Tests for the collector profiling feature."""

    def test_profile_config_validation(self):
        """Test ProfileConfig validation."""
        # Valid config
        config = ProfileConfig(
            workers=[0],
            num_rollouts=5,
            warmup_rollouts=2,
        )
        assert config.workers == [0]
        assert config.num_rollouts == 5
        assert config.warmup_rollouts == 2

        # Invalid: num_rollouts <= warmup_rollouts
        with pytest.raises(ValueError, match="num_rollouts.*must be greater"):
            ProfileConfig(num_rollouts=2, warmup_rollouts=2)

        with pytest.raises(ValueError, match="num_rollouts.*must be greater"):
            ProfileConfig(num_rollouts=2, warmup_rollouts=3)

        # Invalid: negative warmup
        with pytest.raises(ValueError, match="warmup_rollouts must be >= 0"):
            ProfileConfig(num_rollouts=5, warmup_rollouts=-1)

    def test_profile_config_get_save_path(self):
        """Test ProfileConfig.get_save_path method."""
        # Default path
        config = ProfileConfig(save_path=None)
        path = config.get_save_path(worker_idx=0)
        assert path == Path("./collector_profile_0.json")

        # Custom path with placeholder
        config = ProfileConfig(save_path="./traces/worker_{worker_idx}/trace.json")
        path = config.get_save_path(worker_idx=2)
        assert path == Path("./traces/worker_2/trace.json")

    def test_profile_config_should_profile_worker(self):
        """Test ProfileConfig.should_profile_worker method."""
        config = ProfileConfig(workers=[0, 2])
        assert config.should_profile_worker(0) is True
        assert config.should_profile_worker(1) is False
        assert config.should_profile_worker(2) is True
        assert config.should_profile_worker(3) is False

    @pytest.mark.parametrize(
        "use_gpu",
        [
            False,
            pytest.param(
                True,
                marks=[
                    pytest.mark.gpu,
                    pytest.mark.skipif(
                        not torch.cuda.is_available(), reason="CUDA not available"
                    ),
                ],
            ),
        ],
    )
    def test_profile_config_get_activities(self, use_gpu):
        """Test ProfileConfig.get_activities method."""
        if use_gpu:
            config = ProfileConfig(activities=["cpu", "cuda"])
            activities = config.get_activities()
            assert torch.profiler.ProfilerActivity.CPU in activities
            assert torch.profiler.ProfilerActivity.CUDA in activities
        else:
            config = ProfileConfig(activities=["cpu"])
            activities = config.get_activities()
            assert torch.profiler.ProfilerActivity.CPU in activities

    def test_enable_profile_single_collector(self, tmp_path):
        """Test enable_profile on a single-process Collector."""
        if not _has_gym:
            pytest.skip("Gym not available")

        trace_path = tmp_path / "trace_{worker_idx}.json"

        env = GymEnv(PENDULUM_VERSIONED())
        policy = RandomPolicy(env.action_spec)

        collector = Collector(
            create_env_fn=env,
            policy=policy,
            frames_per_batch=50,
            total_frames=300,
        )

        # Enable profiling
        collector.enable_profile(
            workers=[0],  # Ignored for single-process
            num_rollouts=3,
            warmup_rollouts=1,
            save_path=str(trace_path),
        )

        assert collector.profile_config is not None
        assert collector.profile_config.num_rollouts == 3
        assert collector.profile_config.warmup_rollouts == 1

        # Run collection
        data_count = 0
        for _data in collector:
            data_count += 1
            if data_count >= 5:
                break

        collector.shutdown()

        # Check that the trace file was created
        expected_trace = tmp_path / "trace_0.json"
        assert expected_trace.exists(), f"Trace file not found at {expected_trace}"

    def test_enable_profile_cannot_call_after_iteration(self):
        """Test that enable_profile raises error after iteration starts."""
        if not _has_gym:
            pytest.skip("Gym not available")

        env = GymEnv(PENDULUM_VERSIONED())
        policy = RandomPolicy(env.action_spec)

        collector = Collector(
            create_env_fn=env,
            policy=policy,
            frames_per_batch=50,
            total_frames=200,
        )

        # Start iteration
        it = iter(collector)
        next(it)

        # Now enable_profile should fail
        with pytest.raises(
            RuntimeError, match="Cannot enable profiling after iteration"
        ):
            collector.enable_profile(num_rollouts=3, warmup_rollouts=1)

        collector.shutdown()

    @pytest.mark.slow
    def test_enable_profile_multi_sync_collector(self, tmp_path):
        """Test enable_profile on MultiSyncCollector."""
        if not _has_gym:
            pytest.skip("Gym not available")

        trace_path = tmp_path / "trace_{worker_idx}.json"

        def env_fn():
            return GymEnv(PENDULUM_VERSIONED())

        policy = RandomPolicy(GymEnv(PENDULUM_VERSIONED()).action_spec)

        collector = MultiSyncCollector(
            create_env_fn=[env_fn, env_fn],
            policy=policy,
            frames_per_batch=50,
            total_frames=300,
        )

        # Enable profiling - only profile worker 0
        collector.enable_profile(
            workers=[0],
            num_rollouts=3,
            warmup_rollouts=1,
            save_path=str(trace_path),
        )

        assert collector.profile_config is not None

        # Run collection
        data_count = 0
        for _data in collector:
            data_count += 1
            if data_count >= 5:
                break

        collector.shutdown()

        # Check that the trace file was created for worker 0
        expected_trace = tmp_path / "trace_0.json"
        assert expected_trace.exists(), f"Trace file not found at {expected_trace}"

    def test_enable_profile_installs_profiler_hook_single(self, tmp_path):
        """``enable_profile`` should install a ``_ProfilerHook`` as the
        ``post_collect_hook`` and self-stop after ``num_rollouts``.
        """
        env = ContinuousActionVecMockEnv()
        collector = Collector(
            create_env_fn=lambda: ContinuousActionVecMockEnv(),
            policy=RandomPolicy(env.action_spec),
            frames_per_batch=4,
            total_frames=20,
        )
        try:
            collector.enable_profile(
                num_rollouts=3,
                warmup_rollouts=1,
                save_path=str(tmp_path / "trace_{worker_idx}.json"),
            )
            assert isinstance(collector.post_collect_hook, _ProfilerHook)
            for _ in collector:
                pass
            assert (tmp_path / "trace_0.json").exists()
        finally:
            collector.shutdown()

    def test_disable_profile_clears_hook_and_restores(self, tmp_path):
        """``disable_profile`` clears the profiler hook and restores any prior
        ``post_collect_hook``.
        """
        seen = []

        def user_hook(batch):
            seen.append(batch.numel())

        collector = Collector(
            create_env_fn=lambda: ContinuousActionVecMockEnv(),
            policy=RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=4,
            total_frames=20,
            post_collect_hook=user_hook,
        )
        try:
            collector.enable_profile(
                num_rollouts=3,
                warmup_rollouts=1,
                save_path=str(tmp_path / "trace_{worker_idx}.json"),
            )
            assert collector.post_collect_hook is not user_hook
            collector.disable_profile()
            assert collector.profile_config is None
            assert collector.post_collect_hook is user_hook
        finally:
            collector.shutdown()

    @pytest.mark.slow
    def test_enable_profile_multi_per_worker_idx(self, tmp_path):
        """Per-worker ``_ProfilerHook`` instances resolve their own
        ``{worker_idx}`` placeholder in ``save_path``.
        """
        trace_path = tmp_path / "trace_{worker_idx}.json"
        collector = MultiSyncCollector(
            create_env_fn=[ContinuousActionVecMockEnv] * 2,
            policy=RandomPolicy(ContinuousActionVecMockEnv().action_spec),
            frames_per_batch=4,
            total_frames=40,
        )
        try:
            collector.enable_profile(
                workers=[0, 1],
                num_rollouts=3,
                warmup_rollouts=1,
                save_path=str(trace_path),
            )
            for _ in collector:
                pass
        finally:
            collector.shutdown()
        assert (tmp_path / "trace_0.json").exists()
        assert (tmp_path / "trace_1.json").exists()


class _VersionStampModule(nn.Module):
    """Emits a constant unit action and stamps the module's current version."""

    def __init__(self, action_spec):
        super().__init__()
        self.action_spec = action_spec
        self.version = 0

    def forward(self, obs):
        action = torch.ones_like(self.action_spec.zero())
        version = torch.full_like(obs, self.version)
        return action, version


class TestTrajsPerBatch:
    """Tests for the ``trajs_per_batch`` kwarg on collectors."""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_batch(traj_ids, done_flags, obs_start=0):
        n = len(traj_ids)
        return TensorDict(
            {
                "obs": torch.arange(obs_start, obs_start + n, dtype=torch.float),
                ("collector", "traj_ids"): torch.tensor(traj_ids, dtype=torch.int64),
                ("next", "done"): torch.tensor(done_flags, dtype=torch.bool),
            },
            batch_size=[n],
        )

    # ------------------------------------------------------------------
    # Unit tests for the private helpers
    # ------------------------------------------------------------------

    def test_emit_preserves_non_tensor_entries(self):
        """_traj_emit pads NonTensor leaves by hand (tensordict.pad drops them).

        Regression: language-instruction-style NonTensorStack entries came
        out of the padded trajectory batch as empty TensorDicts, valid steps
        included. Padded slots repeat the last element; the mask marks
        validity.
        """

        def make_traj(length, instruction):
            return TensorDict(
                {
                    "obs": torch.zeros(length, 1),
                    "instr": NonTensorStack(*[instruction] * length),
                },
                batch_size=[length],
            )

        out = _traj_emit([make_traj(4, "pick"), make_traj(2, "place")], 2)
        assert out.batch_size == torch.Size([2, 4])
        instr = out.get("instr")
        assert isinstance(instr, NonTensorStack)
        assert [item.data for item in instr[0]] == ["pick"] * 4
        assert [item.data for item in instr[1]] == ["place"] * 4
        assert out["collector", "mask"].tolist() == [
            [True, True, True, True],
            [True, True, False, False],
        ]

    def test_emit_cat_format(self):
        """traj_format="cat" concatenates trajectories: flat, unpadded, no mask.

        NonTensor entries survive untouched (no padding is involved), and the
        trajectories stay contiguous in completion order with done flags at
        their last steps.
        """

        def make_traj(length, instruction, done_last=True):
            return TensorDict(
                {
                    "obs": torch.arange(length, dtype=torch.float).unsqueeze(-1),
                    "instr": NonTensorStack(*[instruction] * length),
                    ("next", "done"): torch.tensor(
                        [False] * (length - 1) + [done_last]
                    ),
                },
                batch_size=[length],
            )

        out = _traj_emit(
            [make_traj(4, "pick"), make_traj(2, "place")], 2, traj_format="cat"
        )
        assert out.batch_size == torch.Size([6])
        assert ("collector", "mask") not in out.keys(True)
        assert out["next", "done"].tolist() == [
            False,
            False,
            False,
            True,
            False,
            True,
        ]
        assert [item.data for item in out.get("instr")] == ["pick"] * 4 + ["place"] * 2
        assert out["obs"].squeeze(-1).tolist() == [0.0, 1.0, 2.0, 3.0, 0.0, 1.0]

    def test_traj_format_default_future_warning(self):
        """Omitting traj_format under trajs_per_batch warns about the v0.16 flip.

        The default currently resolves to "padded". The warning only fires
        when the layout choice matters: explicit formats, fixed-frame
        collection and replay-buffer writes stay silent.
        """
        env = CountingEnv(max_steps=4)
        policy = RandomPolicy(env.action_spec)
        try:
            with pytest.warns(
                FutureWarning, match="will change to 'cat' in torchrl v0.16"
            ):
                collector = Collector(
                    env,
                    policy,
                    frames_per_batch=8,
                    total_frames=16,
                    trajs_per_batch=2,
                )
            assert collector.traj_format == "padded"
            collector.shutdown(close_env=False)
            for kwargs in (
                {"trajs_per_batch": 2, "traj_format": "cat"},
                {"trajs_per_batch": 2, "traj_format": "padded"},
                {},
                {
                    "trajs_per_batch": 2,
                    "replay_buffer": ReplayBuffer(storage=LazyTensorStorage(100)),
                },
            ):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    collector = Collector(
                        env,
                        policy,
                        frames_per_batch=8,
                        total_frames=16,
                        **kwargs,
                    )
                collector.shutdown(close_env=False)
                assert not any("traj_format" in str(w.message) for w in caught), kwargs
        finally:
            env.close(raise_if_closed=False)

    def test_reset_flushes_assembly_state(self):
        """collector.reset() drops in-flight and queued-but-unyielded episodes.

        Regression: the assembly queues survived reset(), so post-reset
        batches led with pre-reset episodes (stale data straddling a policy
        update), partial chunks of killed episodes leaked, and a stale
        partial could merge with a later episode reusing a rebased traj id.
        """
        env = CountingEnv(max_steps=2)
        inner = _VersionStampModule(env.full_action_spec[env.action_key].clone())
        policy = TensorDictModule(
            inner,
            in_keys=["observation"],
            out_keys=["action", "policy_version"],
        )
        # 3-step episodes, 10-frame polls: the first poll completes 3
        # episodes (one yielded batch of 2, one queued surplus) and leaves a
        # fourth in flight
        collector = Collector(
            env,
            policy,
            frames_per_batch=10,
            total_frames=-1,
            trajs_per_batch=2,
            traj_format="padded",
        )
        try:
            it = iter(collector)
            b1 = next(it)
            assert (b1["policy_version"] == 0).all()
            partial, complete = collector._traj_assembly
            # the fixture genuinely exercises both queues
            assert len(complete) == 1
            assert len(partial) == 1
            inner.version = 1
            collector.reset()
            assert not partial and not complete
            b2 = next(it)
            assert (b2["policy_version"] == 1).all()
        finally:
            collector.shutdown()
            env.close(raise_if_closed=False)

    def test_traj_format_validation(self):
        """traj_format is validated eagerly: bad value or missing trajs_per_batch."""
        env = CountingEnv(max_steps=4)
        try:
            policy = RandomPolicy(env.action_spec)
            with pytest.raises(ValueError, match="must be 'padded' or 'cat'"):
                Collector(
                    env,
                    policy,
                    frames_per_batch=8,
                    total_frames=16,
                    trajs_per_batch=2,
                    traj_format="flat",
                )
            with pytest.raises(ValueError, match="trajs_per_batch"):
                Collector(
                    env,
                    policy,
                    frames_per_batch=8,
                    total_frames=16,
                    traj_format="cat",
                )
        finally:
            env.close(raise_if_closed=False)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"replay_write_mode": "trajectory"}, "requires a replay_buffer"),
            (
                {
                    "replay_buffer": ReplayBuffer(storage=LazyTensorStorage(16)),
                    "replay_write_mode": "invalid",
                },
                "must be 'rollout', 'trajectory', or None",
            ),
            (
                {
                    "replay_buffer": ReplayBuffer(storage=LazyTensorStorage(16)),
                    "replay_write_mode": "trajectory",
                    "trajs_per_batch": 2,
                },
                "cannot be combined with trajs_per_batch",
            ),
            (
                {
                    "replay_buffer": ReplayBuffer(storage=LazyTensorStorage(16)),
                    "replay_write_mode": "rollout",
                    "trajs_per_write": 2,
                },
                "trajs_per_write is only supported",
            ),
            (
                {
                    "replay_buffer": ReplayBuffer(storage=LazyTensorStorage(16)),
                    "replay_write_mode": "trajectory",
                    "trajs_per_write": 0,
                },
                "trajs_per_write must be a positive integer",
            ),
        ],
    )
    def test_replay_write_mode_validation(self, kwargs, match):
        env = CountingEnv(max_steps=4)
        try:
            with pytest.raises(ValueError, match=match):
                Collector(
                    env,
                    RandomPolicy(env.action_spec),
                    frames_per_batch=8,
                    total_frames=16,
                    **kwargs,
                )
        finally:
            env.close(raise_if_closed=False)

    def test_ingest_single_batch_complete(self):
        """_traj_ingest routes completed trajectories into complete_trajs."""
        batch = self._make_batch(
            traj_ids=[0, 0, 0, 1, 1, 2],
            done_flags=[False, False, True, False, True, True],
        )
        partial, complete = {}, []
        _traj_ingest(batch, partial, complete)
        assert len(complete) == 3
        assert len(partial) == 0

    def test_ingest_span_batches(self):
        """_traj_ingest accumulates steps across multiple batches."""
        batch0 = self._make_batch([0, 0, 0], [False, False, False], obs_start=0)
        batch1 = self._make_batch([0, 0, 1, 1], [False, True, False, True], obs_start=3)
        partial, complete = {}, []
        _traj_ingest(batch0, partial, complete)
        assert len(complete) == 0
        assert 0 in partial
        _traj_ingest(batch1, partial, complete)
        assert len(complete) == 2
        assert complete[0].shape[0] == 5  # traj 0: 5 steps

    def test_ingest_interleaved_ids_preserves_step_order(self):
        batch = self._make_batch(
            traj_ids=[0, 1, 0, 1],
            done_flags=[False, False, True, True],
            obs_start=0,
        )
        partial, complete = {}, []
        _traj_ingest(batch, partial, complete)
        assert len(complete) == 2
        assert complete[0]["obs"].tolist() == [0.0, 2.0]
        assert complete[1]["obs"].tolist() == [1.0, 3.0]

    def test_ingest_partial_not_promoted(self):
        """Incomplete trajectories stay in partial_trajs."""
        batch = self._make_batch([0, 0, 1, 1], [False, True, False, False])
        partial, complete = {}, []
        _traj_ingest(batch, partial, complete)
        assert len(complete) == 1
        assert 1 in partial

    def test_emit_shape_and_mask(self):
        """_traj_emit produces (N, T) padded batch with correct mask."""
        batch = self._make_batch(
            traj_ids=[0, 0, 0, 0, 1, 1],
            done_flags=[False, False, False, True, False, True],
        )
        partial, complete = {}, []
        _traj_ingest(batch, partial, complete)
        result = _traj_emit(complete, 2)
        assert result.shape == torch.Size([2, 4])
        mask = result[("collector", "mask")]
        assert mask[0].all()
        assert mask[1, :2].all()
        assert not mask[1, 2]

    def test_emit_multiple_batches(self):
        """4 complete trajectories with N=2 → emit called twice."""
        batches_in = [
            self._make_batch([i, i], [False, True], obs_start=i * 2) for i in range(4)
        ]
        combined = torch.cat(batches_in, dim=0)
        partial, complete = {}, []
        _traj_ingest(combined, partial, complete)
        assert len(complete) == 4
        b1 = _traj_emit(complete, 2)
        assert b1.shape[0] == 2
        b2 = _traj_emit(complete, 2)
        assert b2.shape[0] == 2
        assert len(complete) == 0

    def test_chunk_ends_done_terminated(self):
        """_traj_chunk_ends_done detects terminated as well as done."""
        chunk = TensorDict(
            {
                ("next", "terminated"): torch.tensor([False, False, True]),
            },
            batch_size=[3],
        )
        assert _traj_chunk_ends_done(chunk)

    def test_ingest_missing_traj_ids_raises(self):
        """Missing traj_ids raises a descriptive KeyError."""
        bad = TensorDict({"obs": torch.arange(3, dtype=torch.float)}, batch_size=[3])
        with pytest.raises(KeyError, match="traj_ids"):
            _traj_ingest(bad, {}, [])

    # ------------------------------------------------------------------
    # Integration tests with real collectors
    # ------------------------------------------------------------------

    @pytest.mark.parametrize(
        "collector_cls,multi",
        [
            (Collector, False),
            (functools.partial(MultiSyncCollector, cat_results="stack"), True),
            (MultiAsyncCollector, True),
        ],
    )
    def test_trajs_per_batch_integration(self, collector_cls, multi):
        """trajs_per_batch yields (N, T) batches with valid done states for all collectors."""
        max_steps = 4
        env_fn = lambda: TransformedEnv(  # noqa: E731
            CountingEnv(max_steps=max_steps), StepCounter(max_steps)
        )
        probe_env = env_fn()
        try:
            policy = RandomPolicy(probe_env.action_spec)
        finally:
            probe_env.close(raise_if_closed=False)

        if multi:
            collector = collector_cls(
                [env_fn, env_fn],
                policy,
                frames_per_batch=max_steps * 4,
                total_frames=max_steps * 16,
                trajs_per_batch=2,
                traj_format="padded",
            )
        else:
            env = env_fn()
            collector = collector_cls(
                env,
                policy,
                frames_per_batch=max_steps * 3,
                total_frames=max_steps * 9,
                trajs_per_batch=2,
                traj_format="padded",
            )

        try:
            batches = list(collector)
            assert len(batches) > 0
            for b in batches:
                assert b.shape[0] == 2
                mask = b[("collector", "mask")]
                assert mask.shape == b.shape
                # each trajectory must have at least one valid step
                assert mask.any(dim=-1).all()
                # the last valid step of each trajectory must be done
                for i in range(b.shape[0]):
                    last_valid = mask[i].sum().item() - 1
                    done = b[i, last_valid][("next", "done")]
                    assert done.any(), f"traj {i} last valid step is not done"
        finally:
            collector.shutdown()
            if not multi:
                env.close(raise_if_closed=False)

    @pytest.mark.parametrize(
        "collector_cls,multi",
        [
            (Collector, False),
            (functools.partial(MultiSyncCollector, cat_results="stack"), True),
            (MultiAsyncCollector, True),
        ],
    )
    def test_traj_format_cat_integration(self, collector_cls, multi):
        """traj_format="cat" yields flat batches of whole trajectories.

        Each batch is 1-D, holds exactly trajs_per_batch done flags, carries
        no ("collector", "mask"), and its trajectories are contiguous: within
        a traj_ids segment the step counter increases by one and the segment
        ends with done=True.
        """
        max_steps = 4
        trajs_per_batch = 2
        env_fn = lambda: TransformedEnv(  # noqa: E731
            CountingEnv(max_steps=max_steps), StepCounter(max_steps)
        )
        probe_env = env_fn()
        try:
            policy = RandomPolicy(probe_env.action_spec)
        finally:
            probe_env.close(raise_if_closed=False)

        if multi:
            collector = collector_cls(
                [env_fn, env_fn],
                policy,
                frames_per_batch=max_steps * 4,
                total_frames=max_steps * 16,
                trajs_per_batch=trajs_per_batch,
                traj_format="cat",
            )
        else:
            env = env_fn()
            collector = collector_cls(
                env,
                policy,
                frames_per_batch=max_steps * 3,
                total_frames=max_steps * 9,
                trajs_per_batch=trajs_per_batch,
                traj_format="cat",
            )

        try:
            batches = list(collector)
            assert len(batches) > 0
            for b in batches:
                assert b.ndim == 1
                assert ("collector", "mask") not in b.keys(True)
                done = b["next", "done"].reshape(-1)
                assert done.sum().item() == trajs_per_batch
                # trajectories are contiguous segments delimited by traj_ids
                traj_ids = b["collector", "traj_ids"]
                segment_ends = done.nonzero().reshape(-1).tolist()
                start = 0
                for end in segment_ends:
                    segment = b[start : end + 1]
                    assert (traj_ids[start : end + 1] == traj_ids[start]).all()
                    steps = segment["step_count"].reshape(-1)
                    assert (steps[1:] - steps[:-1] == 1).all()
                    start = end + 1
                # the batch holds nothing past the last trajectory
                assert start == b.shape[0]
        finally:
            collector.shutdown()
            if not multi:
                env.close(raise_if_closed=False)


class _PolicyWithInfo(nn.Module):
    def __init__(self, action_dim):
        super().__init__()
        self.action_dim = action_dim

    def forward(self, obs):
        action = obs.new_zeros(*obs.shape[:-1], self.action_dim)
        policy_info = obs.sum(-1, keepdim=True)
        return action, policy_info


def _make_policy_with_info():
    return TensorDictModule(
        _PolicyWithInfo(7),
        in_keys=["observation"],
        out_keys=["action", "policy_info"],
    )


class _CountingPolicyWithInfoFactory:
    def __init__(self, counter, lock, pids):
        self.counter = counter
        self.lock = lock
        self.pids = pids

    def __call__(self):
        with self.lock:
            self.counter.value += 1
            self.pids.append(os.getpid())
        return _make_policy_with_info()


class TestTrajsPerBatchReplayBuffer:
    """Tests for trajs_per_batch + ReplayBuffer integration.

    ``trajs_per_batch`` makes a collector yield (or write to a replay buffer)
    only *complete* trajectories — i.e. episode segments whose last step has
    ``("next", "done") == True``.  When combined with a replay buffer the
    collector writes each trajectory as a **flat 1-D sequence** of valid
    timesteps (no padding), which is directly compatible with
    :class:`~torchrl.data.SliceSampler` using ``end_key=("next", "done")``.

    The tests below cover:

    * Single-process collector: sync iteration and ``start()`` async mode.
    * Multi-process collectors (``MultiSyncCollector``, ``MultiAsyncCollector``):
      both iteration and ``start()`` mode.
    * Batched environments (``SerialEnv``): trajectory completeness and flat
      1-D storage regardless of the environment batch shape.
    * **Completeness guarantee**: every trajectory stored in the RB ends with
      ``done=True`` — partial trajectories never leak into the buffer.
    * **SliceSampler integration**: sampled slices respect episode boundaries.
    """

    def test_replay_buffer_tensordict_device_metadata_normalization(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(16, device="cpu"))
        data0 = TensorDict({"obs": torch.zeros(4, 3)}, [4])
        data1 = TensorDict({"obs": torch.ones(4, 3)}, [4])
        assert data0.device is None
        assert data1.device is None

        rb.extend(_maybe_normalize_replay_buffer_tensordict_device(data0, rb))
        rb.extend(_maybe_normalize_replay_buffer_tensordict_device(data1, rb))

        stored = rb.storage.get(slice(0, len(rb)))
        assert stored.device == torch.device("cpu")
        assert len(rb) == 8

    def test_replay_buffer_tensordict_device_metadata_uses_storage_payload(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(16, device="cpu"))
        rb.extend(TensorDict({"obs": torch.zeros(4, 3)}, [4]))
        rb.storage.device = None

        data = TensorDict({"obs": torch.ones(4, 3)}, [4])
        data = _maybe_normalize_replay_buffer_tensordict_device(data, rb)

        assert data.device == torch.device("cpu")
        rb.extend(data)
        assert len(rb) == 8

    def test_replay_buffer_tensordict_device_metadata_normalizes_nested(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(16, device="cpu"))
        data = TensorDict(
            {
                "obs": torch.zeros(4, 3),
                "next": TensorDict({"obs": torch.ones(4, 3)}, [4]),
            },
            [4],
            device="cpu",
        )
        data["next"].clear_device_()

        data = _maybe_normalize_replay_buffer_tensordict_device(data, rb)

        assert data.device == torch.device("cpu")
        assert data["next"].device == torch.device("cpu")
        rb.extend(data)
        assert len(rb) == 4

    @staticmethod
    def _make_env_and_policy(max_steps=4):
        env_fn = lambda: TransformedEnv(  # noqa: E731
            CountingEnv(max_steps=max_steps), StepCounter(max_steps)
        )
        probe = env_fn()
        try:
            policy = RandomPolicy(probe.action_spec)
        finally:
            probe.close(raise_if_closed=False)
        return env_fn, policy

    @staticmethod
    def _make_continuous_env_and_probabilistic_policy(max_steps=4):
        env_fn = lambda: TransformedEnv(  # noqa: E731
            ContinuousActionVecMockEnv(maxstep=max_steps), StepCounter(max_steps)
        )
        probe = env_fn()
        try:
            obs_dim = probe.observation_spec["observation"].shape[-1]
            action_dim = probe.action_spec.shape[-1]
            module = TensorDictModule(
                nn.Sequential(
                    nn.Linear(obs_dim, 2 * action_dim), NormalParamExtractor()
                ),
                in_keys=["observation"],
                out_keys=["loc", "scale"],
            )
            try:
                policy = ProbabilisticActor(
                    module=module,
                    in_keys=["loc", "scale"],
                    out_keys=["action"],
                    spec=probe.action_spec,
                    distribution_class=TanhNormal,
                    return_log_prob=True,
                )
            except TypeError as err:
                if "generator" not in str(err):
                    raise
                pytest.skip("Installed tensordict is too old for this checkout.")
        finally:
            probe.close(raise_if_closed=False)
        return env_fn, policy

    @staticmethod
    def _make_continuous_env_and_policy_with_info(max_steps=4):
        env_fn = lambda: TransformedEnv(  # noqa: E731
            ContinuousActionVecMockEnv(maxstep=max_steps), StepCounter(max_steps)
        )
        probe = env_fn()
        try:
            action_dim = probe.action_spec.shape[-1]
            if action_dim != 7:
                raise RuntimeError(f"Expected action_dim=7 but got {action_dim}.")
        finally:
            probe.close(raise_if_closed=False)
        return env_fn, _make_policy_with_info

    @staticmethod
    def _make_batched_env_fn(max_steps=4, num_envs=2):
        """Return a factory that creates a SerialEnv with InitTracker."""

        def env_fn():
            return TransformedEnv(
                CountingEnv(max_steps=max_steps),
                Compose(StepCounter(max_steps), InitTracker()),
            )

        return lambda: SerialEnv(num_envs, env_fn)

    @staticmethod
    def _assert_rb_trajectories_complete(rb):
        """Assert that every trajectory stored in *rb* ends with done=True.

        Groups all stored timesteps by ``("collector", "traj_ids")`` and
        checks that the last timestep of each trajectory has
        ``("next", "done") == True``.  This is the core completeness
        guarantee of ``trajs_per_batch``.
        """
        all_data = rb.storage[: len(rb)]
        traj_ids = all_data[("collector", "traj_ids")]
        done = all_data[("next", "done")]
        unique_ids = traj_ids.unique()
        assert len(unique_ids) > 0, "replay buffer has no trajectories"
        for tid in unique_ids:
            mask = traj_ids == tid
            traj_done = done[mask]
            assert traj_done[-1].any(), (
                f"trajectory {tid.item()} does not end with done=True — "
                "partial trajectory leaked into the replay buffer"
            )

    # ------------------------------------------------------------------
    # Single-process collector tests
    # ------------------------------------------------------------------

    @pytest.mark.parametrize(
        "write_kwargs",
        [
            pytest.param({"trajs_per_batch": 2}, id="legacy"),
            pytest.param({"replay_write_mode": "trajectory"}, id="explicit-trajectory"),
        ],
    )
    def test_trajs_per_batch_replay_buffer_sync(self, write_kwargs):
        """Replay buffer receives complete trajectories as flat timesteps."""
        max_steps = 4
        num_trajs = 2
        env_fn, policy = self._make_env_and_policy(max_steps)
        rb = ReplayBuffer(storage=LazyTensorStorage(200))
        env = env_fn()
        collector = Collector(
            env,
            policy,
            replay_buffer=rb,
            frames_per_batch=max_steps * 3,
            total_frames=max_steps * 12,
            **write_kwargs,
        )
        try:
            list(collector)  # exhaust the collector
        finally:
            collector.shutdown()
            env.close(raise_if_closed=False)

        assert len(rb) > 0, "replay buffer must be non-empty"
        # Trajectories are stored as flat timestep sequences (1-D storage);
        # each sampled entry is a single timestep.
        sample = rb.sample(num_trajs)
        assert sample.ndim == 1, "sampled entries should be individual timesteps (1-D)"
        assert ("collector", "traj_ids") in sample.keys(True)
        self._assert_rb_trajectories_complete(rb)

    def test_trajs_per_batch_replay_buffer_device_metadata(self):
        max_steps = 4
        num_trajs = 2
        env_fn, policy = self._make_env_and_policy(max_steps)
        rb = ReplayBuffer(storage=LazyTensorStorage(200, device="cpu"))
        extend_devices = []
        extend = rb.extend

        def counted_extend(td):
            extend_devices.append(td.device)
            return extend(td)

        rb.extend = counted_extend
        env = env_fn()
        collector = Collector(
            env,
            policy,
            replay_buffer=rb,
            frames_per_batch=max_steps * 3,
            total_frames=max_steps * 12,
            trajs_per_batch=num_trajs,
            trajs_per_write=1,
            postproc=_clear_tensordict_device,
        )
        try:
            list(collector)
        finally:
            collector.shutdown()
            env.close(raise_if_closed=False)

        assert len(extend_devices) >= 2
        assert all(device == torch.device("cpu") for device in extend_devices)
        assert len(rb) > 0, "replay buffer must be non-empty"
        self._assert_rb_trajectories_complete(rb)

    def test_replay_buffer_device_normalization_uses_initialized_storage(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(10, device="cpu"))
        rb.extend(TensorDict({"obs": torch.zeros(2)}, batch_size=[2]))
        assert rb.storage._storage.device == torch.device("cpu")

        rb.storage.device = None
        data = TensorDict({"obs": torch.ones(3)}, batch_size=[3])
        assert data.device is None

        data = _maybe_normalize_replay_buffer_tensordict_device(data, rb)

        assert data.device == torch.device("cpu")
        rb.extend(data)
        assert len(rb) == 5

    def test_replay_buffer_device_normalization_normalizes_nested_metadata(self):
        rb = ReplayBuffer(storage=LazyTensorStorage(10, device="cpu"))
        data = TensorDict(
            {
                "obs": torch.zeros(3),
                "next": TensorDict({"obs": torch.ones(3)}, batch_size=[3]),
            },
            batch_size=[3],
            device="cpu",
        )
        data["next"].clear_device_()

        data = _maybe_normalize_replay_buffer_tensordict_device(data, rb)

        assert data.device == torch.device("cpu")
        assert data["next"].device == torch.device("cpu")
        rb.extend(data)
        assert len(rb) == 3

    def test_trajs_per_write_batches_replay_buffer_extends(self):
        max_steps = 4
        num_trajs = 2
        env_fn, policy = self._make_env_and_policy(max_steps)
        rb = ReplayBuffer(storage=LazyTensorStorage(200))
        extend_sizes = []
        extend = rb.extend

        def counted_extend(td):
            extend_sizes.append(td.shape[0])
            return extend(td)

        rb.extend = counted_extend
        env = env_fn()
        collector = Collector(
            env,
            policy,
            replay_buffer=rb,
            frames_per_batch=max_steps * 3,
            total_frames=max_steps * 12,
            replay_write_mode="trajectory",
            trajs_per_write=2,
        )
        try:
            list(collector)
        finally:
            collector.shutdown()
            env.close(raise_if_closed=False)

        assert any(size >= num_trajs * max_steps for size in extend_sizes)
        self._assert_rb_trajectories_complete(rb)

    def test_trajs_per_write_defaults_to_all_queued_replay_buffer_extends(self):
        max_steps = 4
        num_trajs = 2
        env_fn, policy = self._make_env_and_policy(max_steps)
        rb = ReplayBuffer(storage=LazyTensorStorage(200))
        extend_sizes = []
        extend = rb.extend

        def counted_extend(td):
            extend_sizes.append(td.shape[0])
            return extend(td)

        rb.extend = counted_extend
        env = env_fn()
        collector = Collector(
            env,
            policy,
            replay_buffer=rb,
            frames_per_batch=max_steps * 3,
            total_frames=max_steps * 12,
            trajs_per_batch=num_trajs,
        )
        try:
            list(collector)
        finally:
            collector.shutdown()
            env.close(raise_if_closed=False)

        assert any(size >= 3 * max_steps for size in extend_sizes)
        self._assert_rb_trajectories_complete(rb)

    def test_trajs_per_batch_replay_buffer_start_async(self):
        """collector.start() fills the replay buffer with complete trajectories."""
        max_steps = 4
        num_trajs = 2
        env_fn, policy = self._make_env_and_policy(max_steps)
        rb = ReplayBuffer(storage=LazyTensorStorage(200), shared=True)
        env = env_fn()
        collector = Collector(
            env,
            policy,
            replay_buffer=rb,
            frames_per_batch=max_steps * 3,
            total_frames=max_steps * 12,
            trajs_per_batch=num_trajs,
        )
        try:
            collector.start()
            deadline = time.time() + 30
            while len(rb) < num_trajs and time.time() < deadline:
                time.sleep(0.05)
            collector.async_shutdown()
        finally:
            env.close(raise_if_closed=False)

        assert (
            len(rb) >= num_trajs
        ), "replay buffer must have at least num_trajs entries"
        sample = rb.sample(num_trajs)
        assert sample.ndim == 1
        assert ("collector", "traj_ids") in sample.keys(True)
        self._assert_rb_trajectories_complete(rb)

    # ------------------------------------------------------------------
    # Completeness guarantee: every RB trajectory ends with done=True
    # ------------------------------------------------------------------

    def test_trajs_per_batch_completeness_single(self):
        """All trajectories in the RB are complete (single-process collector).

        Fills the buffer with many trajectories and asserts every single one
        ends with ``("next", "done") == True``.  No partial trajectory may
        leak into the buffer — partials stay in the internal ``partial_trajs``
        dict until the episode finishes.
        """
        max_steps = 5
        num_trajs = 3
        env_fn, policy = self._make_env_and_policy(max_steps)
        rb = ReplayBuffer(storage=LazyTensorStorage(1000))
        env = env_fn()
        collector = Collector(
            env,
            policy,
            replay_buffer=rb,
            frames_per_batch=max_steps * 4,
            total_frames=max_steps * 40,
            trajs_per_batch=num_trajs,
        )
        try:
            list(collector)
        finally:
            collector.shutdown()
            env.close(raise_if_closed=False)

        assert len(rb) > 0
        self._assert_rb_trajectories_complete(rb)

    def test_trajs_per_batch_completeness_batched_env(self):
        """All trajectories in the RB are complete (batched env).

        A batched env (SerialEnv with 3 sub-envs) produces interleaved steps
        from multiple environments.  ``_traj_ingest`` flattens and groups by
        ``traj_id``, so each trajectory is still written as a flat 1-D
        sequence.  Verify that every one ends with done=True.
        """
        max_steps = 4
        num_envs = 3
        num_trajs = 4

        def env_fn():
            return TransformedEnv(
                CountingEnv(max_steps=max_steps),
                Compose(StepCounter(max_steps), InitTracker()),
            )

        batched_env = SerialEnv(num_envs, env_fn)
        try:
            policy = RandomPolicy(batched_env.action_spec)
            rb = ReplayBuffer(storage=LazyTensorStorage(500))
            collector = Collector(
                batched_env,
                policy,
                replay_buffer=rb,
                frames_per_batch=max_steps * num_envs * 3,
                total_frames=max_steps * num_envs * 20,
                trajs_per_batch=num_trajs,
            )
            try:
                list(collector)
            finally:
                collector.shutdown()
        finally:
            batched_env.close(raise_if_closed=False)

        assert len(rb) > 0, "replay buffer must be populated"
        self._assert_rb_trajectories_complete(rb)

    def test_trajs_per_batch_completeness_multi_collector(self):
        """All trajectories in the RB are complete (multi-process collector).

        Two workers each run their own ``_iter_by_trajectories`` loop and
        write to the shared replay buffer.  Verify every trajectory stored
        is complete.
        """
        max_steps = 4
        env_fn, policy = self._make_env_and_policy(max_steps)
        rb = ReplayBuffer(storage=LazyTensorStorage(400), shared=True)
        collector = MultiSyncCollector(
            [env_fn, env_fn],
            policy,
            replay_buffer=rb,
            frames_per_batch=max_steps * 4,
            total_frames=max_steps * 24,
            replay_write_mode="trajectory",
            cat_results="stack",
        )
        try:
            for _ in collector:
                pass
        finally:
            collector.shutdown()

        assert len(rb) > 0
        self._assert_rb_trajectories_complete(rb)

    # ------------------------------------------------------------------
    # Flat 1-D storage: batched envs write flat sequences
    # ------------------------------------------------------------------

    def test_trajs_per_batch_flat_storage_batched_env(self):
        """Batched env + trajs_per_batch writes flat 1-D sequences to the RB.

        Even though the environment has batch_size > 1, trajectories are
        disassembled by ``_traj_ingest`` (which flattens and groups by
        ``traj_id``) and written individually.  The replay buffer storage
        should be 1-D (ndim=1) — each entry is a single timestep.
        """
        max_steps = 4
        num_envs = 2
        num_trajs = 4

        def env_fn():
            return TransformedEnv(
                CountingEnv(max_steps=max_steps),
                Compose(StepCounter(max_steps), InitTracker()),
            )

        batched_env = SerialEnv(num_envs, env_fn)
        try:
            policy = RandomPolicy(batched_env.action_spec)
            rb = ReplayBuffer(storage=LazyTensorStorage(400))
            collector = Collector(
                batched_env,
                policy,
                replay_buffer=rb,
                frames_per_batch=max_steps * num_envs * 3,
                total_frames=max_steps * num_envs * 12,
                trajs_per_batch=num_trajs,
            )
            try:
                list(collector)
            finally:
                collector.shutdown()
        finally:
            batched_env.close(raise_if_closed=False)

        assert len(rb) > 0
        # Storage is 1-D: each entry is one timestep, not an env-batch slice
        sample = rb.sample(4)
        assert (
            sample.ndim == 1
        ), f"Expected 1-D storage (flat timesteps) but got ndim={sample.ndim}"
        assert ("collector", "traj_ids") in sample.keys(True)

    # ------------------------------------------------------------------
    # SliceSampler integration
    # ------------------------------------------------------------------

    def test_trajs_per_batch_slice_sampler(self):
        """SliceSampler samples contiguous slices from trajectory-filled buffer."""
        max_steps = 8
        num_trajs = 4
        slice_len = 3
        env_fn, policy = self._make_env_and_policy(max_steps)
        rb = ReplayBuffer(
            storage=LazyTensorStorage(800),
            sampler=SliceSampler(
                slice_len=slice_len,
                end_key=("next", "done"),
                strict_length=True,
            ),
        )
        env = env_fn()
        collector = Collector(
            env,
            policy,
            replay_buffer=rb,
            frames_per_batch=max_steps * 3,
            total_frames=max_steps * 30,
            trajs_per_batch=num_trajs,
        )
        try:
            list(collector)
        finally:
            collector.shutdown()
            env.close(raise_if_closed=False)

        assert len(rb) > 0
        num_slices = 4
        sample = rb.sample(slice_len * num_slices)
        assert sample.shape[0] == slice_len * num_slices
        # Verify contiguity: within each slice, traj_ids are constant and
        # step counts are monotonically increasing
        sample_reshaped = sample.reshape(num_slices, slice_len)
        for i in range(num_slices):
            slice_data = sample_reshaped[i]
            tids = slice_data[("collector", "traj_ids")]
            assert (
                tids == tids[0]
            ).all(), f"slice {i}: traj_ids should be constant within a slice"

    def test_trajs_per_batch_slice_sampler_batched_env(self):
        """SliceSampler + batched env: slices respect episode boundaries.

        Fills a buffer from a batched environment using ``trajs_per_batch``,
        then samples slices and verifies that no slice crosses an episode
        boundary (i.e. ``done=True`` only appears at the last position of a
        slice, or not at all).
        """
        max_steps = 6
        num_envs = 2
        num_trajs = 4
        slice_len = 3

        def env_fn():
            return TransformedEnv(
                CountingEnv(max_steps=max_steps),
                Compose(StepCounter(max_steps), InitTracker()),
            )

        batched_env = SerialEnv(num_envs, env_fn)
        try:
            policy = RandomPolicy(batched_env.action_spec)
            rb = ReplayBuffer(
                storage=LazyTensorStorage(600),
                sampler=SliceSampler(
                    slice_len=slice_len,
                    end_key=("next", "done"),
                    strict_length=True,
                ),
            )
            collector = Collector(
                batched_env,
                policy,
                replay_buffer=rb,
                frames_per_batch=max_steps * num_envs * 3,
                total_frames=max_steps * num_envs * 20,
                trajs_per_batch=num_trajs,
            )
            try:
                list(collector)
            finally:
                collector.shutdown()
        finally:
            batched_env.close(raise_if_closed=False)

        assert len(rb) > 0
        num_slices = 6
        sample = rb.sample(slice_len * num_slices)
        sample_reshaped = sample.reshape(num_slices, slice_len)
        for i in range(num_slices):
            slice_data = sample_reshaped[i]
            done = slice_data[("next", "done")].squeeze(-1)
            # done=True should only appear at the last step or not at all
            if done.any():
                # Find position of the first done=True
                done_pos = done.nonzero(as_tuple=True)[0]
                assert done_pos[-1] == slice_len - 1, (
                    f"slice {i}: done=True at position {done_pos.tolist()} "
                    f"but expected only at position {slice_len - 1}"
                )

    # ------------------------------------------------------------------
    # Multi-process collector tests
    # ------------------------------------------------------------------

    def test_trajs_per_batch_multi_collector_rb(self):
        """Multi-process collectors populate the replay buffer with trajectory data
        when both trajs_per_batch and replay_buffer are provided."""
        max_steps = 4
        num_trajs = 2
        env_fn, policy = self._make_env_and_policy(max_steps)
        rb = ReplayBuffer(storage=LazyTensorStorage(200), shared=True)
        collector = MultiSyncCollector(
            [env_fn, env_fn],
            policy,
            replay_buffer=rb,
            frames_per_batch=max_steps * 4,
            total_frames=max_steps * 16,
            replay_write_mode="trajectory",
            cat_results="stack",
        )
        try:
            for _ in collector:
                pass
        finally:
            collector.shutdown()

        assert len(rb) > 0, "replay buffer must be non-empty"
        sample = rb.sample(num_trajs)
        assert ("collector", "traj_ids") in sample.keys(True)
        self._assert_rb_trajectories_complete(rb)

    def test_trajs_per_batch_multi_collector_rb_start(self):
        """Multi-process collector start() mode fills the replay buffer with
        trajectory data from all workers."""
        max_steps = 4
        num_trajs = 2
        env_fn, policy = self._make_env_and_policy(max_steps)
        rb = ReplayBuffer(storage=LazyTensorStorage(200), shared=True)
        collector = MultiSyncCollector(
            [env_fn, env_fn],
            policy,
            replay_buffer=rb,
            frames_per_batch=max_steps * 4,
            total_frames=-1,
            trajs_per_batch=num_trajs,
            cat_results="stack",
        )
        try:
            collector.start()
            deadline = time.time() + 30
            while len(rb) < max_steps * num_trajs and time.time() < deadline:
                time.sleep(0.05)
        finally:
            collector.shutdown()

        assert (
            len(rb) >= max_steps * num_trajs
        ), f"replay buffer must have enough entries, got {len(rb)}"
        sample = rb.sample(num_trajs)
        assert ("collector", "traj_ids") in sample.keys(True)
        self._assert_rb_trajectories_complete(rb)

    def test_trajs_per_batch_multi_collector_batched_env_rb(self):
        """Multi-process + batched env + trajs_per_batch + replay buffer.

        Each worker runs a SerialEnv (2 sub-envs).  Verify that:
        1. The replay buffer is populated with flat 1-D timesteps.
        2. Every trajectory in the buffer is complete (ends with done=True).
        3. traj_ids are present.
        """
        max_steps = 4
        num_envs = 2
        num_trajs = 2

        batched_env_fn = EnvCreator(
            lambda: SerialEnv(
                num_envs,
                EnvCreator(
                    lambda: TransformedEnv(
                        CountingEnv(max_steps=max_steps),
                        Compose(StepCounter(max_steps), InitTracker()),
                    )
                ),
            )
        )
        probe = batched_env_fn()
        policy = RandomPolicy(probe.action_spec)
        probe.close(raise_if_closed=False)

        rb = ReplayBuffer(storage=LazyTensorStorage(400), shared=True)
        collector = MultiSyncCollector(
            [batched_env_fn, batched_env_fn],
            policy,
            replay_buffer=rb,
            frames_per_batch=max_steps * num_envs * 4,
            total_frames=max_steps * num_envs * 20,
            trajs_per_batch=num_trajs,
            cat_results="stack",
        )
        try:
            for _ in collector:
                pass
        finally:
            collector.shutdown()

        assert len(rb) > 0, "replay buffer must be populated"
        sample = rb.sample(4)
        assert sample.ndim == 1, "storage should be flat 1-D timesteps"
        assert ("collector", "traj_ids") in sample.keys(True)
        self._assert_rb_trajectories_complete(rb)

    def test_trajs_per_batch_multi_async_collector_rb(self):
        """MultiAsyncCollector + trajectory writes + replay buffer.

        Same guarantees as sync: buffer populated, trajectories complete.
        """
        max_steps = 4
        num_trajs = 2
        env_fn, policy = self._make_env_and_policy(max_steps)
        rb = ReplayBuffer(storage=LazyTensorStorage(400), shared=True)
        collector = MultiAsyncCollector(
            [env_fn, env_fn],
            policy,
            replay_buffer=rb,
            frames_per_batch=max_steps * 4,
            total_frames=max_steps * 24,
            replay_write_mode="trajectory",
            cat_results="stack",
        )
        try:
            for _ in collector:
                pass
        finally:
            collector.shutdown()

        assert len(rb) > 0, "replay buffer must be non-empty"
        assert ("collector", "traj_ids") in rb.sample(2).keys(True)
        self._assert_rb_trajectories_complete(rb)

    def test_trajs_per_batch_multi_async_collector_empty_rb_ack(self):
        """MultiAsyncCollector handles replay-buffer ACKs before any complete traj."""
        max_steps = 10
        env_fn, policy = self._make_env_and_policy(max_steps)
        rb = ReplayBuffer(storage=LazyTensorStorage(200), shared=True)
        collector = MultiAsyncCollector(
            [env_fn],
            policy,
            replay_buffer=rb,
            frames_per_batch=1,
            total_frames=1,
            replay_write_mode="trajectory",
            cat_results="stack",
        )
        try:
            collector_iter = iter(collector)
            out = next(collector_iter)
        finally:
            collector.shutdown()

        assert out is None
        assert len(rb) == 0

    def test_multi_async_probabilistic_actor_writes_log_prob_to_rb(self):
        max_steps = 4
        num_trajs = 2
        env_fn, policy = self._make_continuous_env_and_probabilistic_policy(max_steps)
        rb = ReplayBuffer(storage=LazyTensorStorage(400), shared=True)
        collector = MultiAsyncCollector(
            [env_fn, env_fn],
            policy,
            replay_buffer=rb,
            frames_per_batch=max_steps * 4,
            total_frames=max_steps * 24,
            trajs_per_batch=num_trajs,
            cat_results="stack",
        )
        try:
            for _ in collector:
                pass
        finally:
            collector.shutdown()

        assert len(rb) > 0, "replay buffer must be non-empty"
        all_data = rb.storage[: len(rb)]
        assert "action_log_prob" in all_data.keys(True, True)
        self._assert_rb_trajectories_complete(rb)

    def test_multi_async_policy_writes_extra_output_to_rb(self):
        max_steps = 4
        num_trajs = 2
        env_fn, policy_factory = self._make_continuous_env_and_policy_with_info(
            max_steps
        )
        rb = ReplayBuffer(storage=LazyTensorStorage(400), shared=True)
        collector = MultiAsyncCollector(
            [env_fn, env_fn],
            policy_factory=policy_factory,
            replay_buffer=rb,
            frames_per_batch=max_steps * 4,
            total_frames=max_steps * 24,
            trajs_per_batch=num_trajs,
            cat_results="stack",
        )
        try:
            for _ in collector:
                pass
        finally:
            collector.shutdown()

        assert len(rb) > 0, "replay buffer must be non-empty"
        all_data = rb.storage[: len(rb)]
        assert "policy_info" in all_data.keys(True, True)
        self._assert_rb_trajectories_complete(rb)

    def test_multi_async_policy_factory_is_built_only_in_workers(self):
        max_steps = 4
        num_trajs = 2
        num_workers = 2
        env_fn, _ = self._make_continuous_env_and_policy_with_info(max_steps)
        manager = torch.multiprocessing.Manager()
        policy_factory_calls = manager.Value("i", 0)
        policy_factory_call_lock = manager.Lock()
        policy_factory_pids = manager.list()
        policy_factory = _CountingPolicyWithInfoFactory(
            policy_factory_calls, policy_factory_call_lock, policy_factory_pids
        )
        rb = ReplayBuffer(storage=LazyTensorStorage(400), shared=True)
        collector = MultiAsyncCollector(
            [env_fn for _ in range(num_workers)],
            policy_factory=policy_factory,
            replay_buffer=rb,
            frames_per_batch=max_steps * 4,
            total_frames=max_steps * 24,
            trajs_per_batch=num_trajs,
            cat_results="stack",
        )
        try:
            for _ in collector:
                pass
            collector.shutdown()
            assert os.getpid() not in set(policy_factory_pids)
            assert len(set(policy_factory_pids)) == num_workers
            assert policy_factory_calls.value == num_workers
            assert len(rb) > 0, "replay buffer must be non-empty"
            all_data = rb.storage[: len(rb)]
            assert "policy_info" in all_data.keys(True, True)
            self._assert_rb_trajectories_complete(rb)
        finally:
            with contextlib.suppress(Exception):
                collector.shutdown()
            manager.shutdown()

    # ------------------------------------------------------------------
    # Batched env: trajectory completeness (yielded batches, not RB)
    # ------------------------------------------------------------------

    @pytest.mark.parametrize("with_rb", [False, True])
    def test_trajs_per_batch_batched_env(self, with_rb):
        """SerialEnv (batched) + trajs_per_batch, with and without replay buffer.

        Verifies trajectory completeness via InitTracker (is_init=True at start)
        and done=True at the last valid step (per ("collector", "mask")).
        When with_rb=True, trajectories are written as flat sequences to a 1-D
        replay buffer (ndim=2 is incompatible with variable-length trajectories).
        """
        max_steps = 4
        num_envs = 2
        num_trajs = 4

        def env_fn():
            return TransformedEnv(
                CountingEnv(max_steps=max_steps),
                Compose(StepCounter(max_steps), InitTracker()),
            )

        batched_env = SerialEnv(num_envs, env_fn)
        try:
            policy = RandomPolicy(batched_env.action_spec)
            rb = ReplayBuffer(storage=LazyTensorStorage(400)) if with_rb else None
            collector = Collector(
                batched_env,
                policy,
                replay_buffer=rb,
                frames_per_batch=max_steps * num_envs * 3,
                total_frames=max_steps * num_envs * 12,
                trajs_per_batch=num_trajs,
            )
            try:
                for traj_batch in collector:
                    if traj_batch is None:
                        continue
                    # traj_batch.shape == [num_trajs, max_len]
                    mask = traj_batch[("collector", "mask")]
                    is_init = traj_batch["is_init"]
                    done = traj_batch[("next", "done")]
                    for i in range(traj_batch.shape[0]):
                        row_mask = mask[i]
                        assert is_init[i][row_mask][
                            0
                        ].any(), f"row {i}: first valid step must have is_init=True"
                        assert done[i][row_mask][
                            -1
                        ].any(), f"row {i}: last valid step must have done=True"
            finally:
                collector.shutdown()
        finally:
            batched_env.close(raise_if_closed=False)

        if with_rb:
            assert len(rb) > 0, "replay buffer must be populated"
            assert ("collector", "traj_ids") in rb.sample(1).keys(True)
            self._assert_rb_trajectories_complete(rb)

    @pytest.mark.parametrize("with_rb", [False, True])
    def test_trajs_per_batch_multi_async_ndim2(self, with_rb):
        """MultiAsyncCollector + ndim=2 storage, with and without replay buffer.

        Verifies trajectory completeness by grouping sampled steps by traj_id
        and checking is_init=True at the start and done=True at the end.
        When with_rb=True, uses SerialEnv per worker (required so fake_td is 2D
        at multi-collector init) and checks the ndim=2 replay buffer is populated.
        """
        max_steps = 4
        num_envs = 2

        def env_fn():
            return TransformedEnv(
                CountingEnv(max_steps=max_steps),
                Compose(StepCounter(max_steps), InitTracker()),
            )

        # SerialEnv per worker gives a 2D fake_td at init (needed for ndim=2 storage)
        # and is used for both variants to keep env_fn consistent.
        batched_env_fn = lambda: SerialEnv(num_envs, env_fn)  # noqa: E731
        probe = batched_env_fn()
        policy = RandomPolicy(probe.action_spec)
        probe.close(raise_if_closed=False)

        rb = (
            ReplayBuffer(storage=LazyTensorStorage(400, ndim=2), shared=True)
            if with_rb
            else None
        )
        collector = MultiAsyncCollector(
            [batched_env_fn, batched_env_fn],
            policy,
            replay_buffer=rb,
            frames_per_batch=max_steps * num_envs * 4,
            total_frames=max_steps * num_envs * 16,
            cat_results="stack",
        )
        try:
            for batch in collector:
                if batch is None:
                    continue
                flat = batch.reshape(-1)
                traj_ids = flat[("collector", "traj_ids")]
                done = flat[("next", "done")]
                is_init = flat["is_init"]
                for tid in traj_ids.unique():
                    idx = traj_ids == tid
                    if not done[idx].any():
                        continue  # partial trajectory at buffer boundary
                    assert is_init[idx][
                        0
                    ].any(), f"traj {tid}: first step must have is_init=True"
                    assert done[idx][
                        -1
                    ].any(), f"traj {tid}: last step must have done=True"
        finally:
            collector.shutdown()

        if with_rb:
            assert len(rb) > 0, "ndim=2 replay buffer must be populated"
            assert ("collector", "traj_ids") in rb.sample(1).keys(True)


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main(
        [__file__, "--capture", "no", "--exitfirst", "--timeout", "180"] + unknown
    )
