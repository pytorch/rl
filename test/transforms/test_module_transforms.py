# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
from functools import partial

import pytest

import torch
import torch.distributed as dist

from _transforms_common import _has_ray, TransformBase
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torch import nn
from torchrl import logger as torchrl_logger, merge_ray_runtime_env

from torchrl.collectors import Collector
from torchrl.collectors.distributed.ray import DEFAULT_RAY_INIT_CONFIG
from torchrl.data import ReplayBuffer, Unbounded
from torchrl.envs import Compose, SerialEnv, TransformedEnv
from torchrl.envs.llm.transforms.dataloading import (
    DataLoadingPrimer,
    RayDataLoadingPrimer,
)
from torchrl.envs.transforms import ModuleTransform
from torchrl.envs.transforms.module import RayModuleTransform
from torchrl.modules import RandomPolicy

from torchrl.testing import (  # noqa
    BREAKOUT_VERSIONED,
    dtype_fixture,
    get_default_devices,
    HALFCHEETAH_VERSIONED,
    PENDULUM_VERSIONED,
    PONG_VERSIONED,
    rand_reset,
    retry,
)
from torchrl.testing.mocking_classes import ContinuousActionVecMockEnv
from torchrl.testing.modules import BiasModule
from torchrl.weight_update import RayModuleTransformScheme


class _SplitModule(nn.Module):
    """CPU first-parameter plus an accelerator branch; inputs stay put."""

    in_keys = ["cpu_input", "accelerator_input"]
    out_keys = ["result"]

    def __init__(self, accelerator: str):
        super().__init__()
        self.cpu_branch = nn.Linear(2, 2, device="cpu")
        self.accelerator_branch = nn.Linear(2, 2, device=accelerator)

    def forward(self, tensordict: TensorDict) -> TensorDict:
        tensordict["result"] = self.cpu_branch(tensordict["cpu_input"]) + (
            self.accelerator_branch(tensordict["accelerator_input"]).to("cpu")
        )
        return tensordict


_CROSS_DEVICE_PARAMS = [
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.gpu,
            pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
        ],
    ),
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="needs MPS"
        ),
    ),
]


class TestModuleTransform(TransformBase):
    @property
    def _module_factory_samespec(self):
        return partial(
            TensorDictModule,
            nn.LazyLinear(7),
            in_keys=["observation"],
            out_keys=["observation"],
        )

    @property
    def _module_factory_samespec_inverse(self):
        return partial(
            TensorDictModule, nn.LazyLinear(7), in_keys=["action"], out_keys=["action"]
        )

    def _single_env_maker(self):
        base_env = ContinuousActionVecMockEnv()
        t = ModuleTransform(module_factory=self._module_factory_samespec)
        return base_env.append_transform(t)

    def test_single_trans_env_check(self):
        env = self._single_env_maker()
        env.check_env_specs()

    def test_serial_trans_env_check(self):
        env = SerialEnv(2, self._single_env_maker)
        try:
            env.check_env_specs()
        finally:
            env.close(raise_if_closed=False)

    def test_parallel_trans_env_check(self, maybe_fork_ParallelEnv):
        env = maybe_fork_ParallelEnv(2, self._single_env_maker)
        try:
            env.check_env_specs()
        finally:
            env.close(raise_if_closed=False)

    def test_trans_serial_env_check(self):
        env = SerialEnv(2, ContinuousActionVecMockEnv)
        try:
            env = env.append_transform(
                ModuleTransform(module_factory=self._module_factory_samespec)
            )
            env.check_env_specs()
        finally:
            env.close(raise_if_closed=False)

    def test_trans_parallel_env_check(self, maybe_fork_ParallelEnv):
        env = maybe_fork_ParallelEnv(2, ContinuousActionVecMockEnv)
        try:
            env = env.append_transform(
                ModuleTransform(module_factory=self._module_factory_samespec)
            )
            env.check_env_specs()
        finally:
            env.close(raise_if_closed=False)

    @pytest.mark.parametrize("feature_key", ["feature", ("nested", "feature")])
    def test_new_observation_entry_is_present_at_reset(self, feature_key):
        def add_feature(spec):
            spec = spec.clone()
            spec[feature_key] = Unbounded(shape=(*spec.shape, 2))
            return spec

        env = ContinuousActionVecMockEnv().append_transform(
            ModuleTransform(
                module=TensorDictModule(
                    lambda obs: obs[..., :2] * 2,
                    in_keys=["observation"],
                    out_keys=[feature_key],
                ),
                observation_spec_transform=add_feature,
            )
        )

        reset = env.reset()
        rollout = env.rollout(3)

        torch.testing.assert_close(
            reset[feature_key], reset["observation"][..., :2] * 2
        )
        assert rollout[feature_key].shape == (3, 2)
        env.check_env_specs()

    @pytest.mark.parametrize("reward_key", ["reward", "shaped_reward"])
    def test_reset_keeps_reward_out_of_the_reset_data(self, reward_key):
        def add_feature(spec):
            spec = spec.clone()
            spec["feature"] = Unbounded(shape=(*spec.shape, 2))
            return spec

        def add_reward(spec):
            spec = spec.clone()
            spec[reward_key] = spec["reward"].clone()
            return spec

        env = ContinuousActionVecMockEnv().append_transform(
            ModuleTransform(
                module=TensorDictModule(
                    lambda obs: (obs[..., :2] * 2, obs[..., :1]),
                    in_keys=["observation"],
                    out_keys=["feature", reward_key],
                ),
                observation_spec_transform=add_feature,
                reward_spec_transform=add_reward,
            )
        )

        reset = env.reset()
        rollout = env.rollout(3)

        assert reward_key not in reset.keys()
        torch.testing.assert_close(reset["feature"], reset["observation"][..., :2] * 2)
        torch.testing.assert_close(
            rollout["next", reward_key], rollout["next", "observation"][..., :1]
        )
        env.check_env_specs()

    def test_step_only_inputs_skip_reset(self):
        def add_feature(spec):
            spec = spec.clone()
            spec["scaled_reward"] = Unbounded(shape=(*spec.shape, 1))
            return spec

        env = ContinuousActionVecMockEnv().append_transform(
            ModuleTransform(
                module=TensorDictModule(
                    lambda reward: reward * 2,
                    in_keys=["reward"],
                    out_keys=["scaled_reward"],
                ),
                observation_spec_transform=add_feature,
            )
        )

        reset = env.reset()
        rollout = env.rollout(3)

        assert "scaled_reward" not in reset.keys()
        torch.testing.assert_close(
            rollout["next", "scaled_reward"], rollout["next", "reward"] * 2
        )

    def test_transform_no_env(self):
        t = ModuleTransform(module_factory=self._module_factory_samespec)
        td = t(TensorDict(observation=torch.randn(2, 3), batch_size=[2]))
        assert td["observation"].shape == (2, 7)

    def test_transform_compose(self):
        t = Compose(ModuleTransform(module_factory=self._module_factory_samespec))
        td = t(TensorDict(observation=torch.randn(2, 3), batch_size=[2]))
        assert td["observation"].shape == (2, 7)

    def test_transform_env(self):
        # TODO: We should give users the opportunity to modify the specs
        env = self._single_env_maker()
        env.check_env_specs()

    def test_transform_model(self):
        t = nn.Sequential(
            Compose(ModuleTransform(module_factory=self._module_factory_samespec))
        )
        td = t(TensorDict(observation=torch.randn(2, 3), batch_size=[2]))
        assert td["observation"].shape == (2, 7)

    def test_transform_rb(self):
        t = ModuleTransform(module_factory=self._module_factory_samespec)
        rb = ReplayBuffer(transform=t)
        rb.extend(TensorDict(observation=torch.randn(2, 3), batch_size=[2]))
        assert rb._storage._storage[0]["observation"].shape == (3,)
        s = rb.sample(2)
        assert s["observation"].shape == (2, 7)

        rb = ReplayBuffer()
        rb.append_transform(t, invert=True)
        rb.extend(TensorDict(observation=torch.randn(2, 3), batch_size=[2]))
        assert rb._storage._storage[0]["observation"].shape == (7,)
        s = rb.sample(2)
        assert s["observation"].shape == (2, 7)

    def test_transform_inverse(self):
        t = ModuleTransform(
            module_factory=self._module_factory_samespec_inverse, inverse=True
        )
        env = ContinuousActionVecMockEnv().append_transform(t)
        env.check_env_specs()

    @pytest.mark.parametrize("accelerator", _CROSS_DEVICE_PARAMS)
    def test_constructor_device_moves_cpu_input(self, accelerator):
        module = TensorDictModule(
            nn.Linear(2, 2, device=accelerator), in_keys=["x"], out_keys=["y"]
        )
        transform = ModuleTransform(module=module, device=accelerator)
        with pytest.warns(DeprecationWarning, match="removed in v0.17") as rec:
            assert transform.device == torch.device(accelerator)
        assert rec.list[0].filename == __file__
        td = TensorDict({"x": torch.ones(1, 2)}, batch_size=[1], device="cpu")
        out = transform(td)
        assert torch.isfinite(out["y"]).all()
        assert out["y"].shape == (1, 2)
        assert td["y"].device.type == "cpu"

    @pytest.mark.parametrize("accelerator", _CROSS_DEVICE_PARAMS)
    def test_to_accelerator_does_not_recast_input(self, accelerator):
        module = TensorDictModule(nn.Linear(2, 2), in_keys=["x"], out_keys=["y"])
        transform = ModuleTransform(module=module, device="cpu").to(accelerator)
        td = TensorDict(
            {"x": torch.ones(1, 2, device=accelerator)},
            batch_size=[1],
            device=accelerator,
        )
        out = transform(td)
        assert torch.isfinite(out["y"]).all()
        assert out["y"].shape == (1, 2)
        assert out["y"].device.type == torch.device(accelerator).type

    def test_to_meta_does_not_recast_input(self):
        module = TensorDictModule(
            nn.Linear(3, 2), in_keys=["observation"], out_keys=["embedding"]
        )
        transform = ModuleTransform(module=module, device="cpu").to("meta")
        td = TensorDict(
            {"observation": torch.ones(2, 3, device="meta")},
            batch_size=[2],
            device="meta",
        )
        out = transform(td)
        assert out["embedding"].device.type == "meta"
        assert out["embedding"].shape == (2, 2)

    @pytest.mark.parametrize("accelerator", _CROSS_DEVICE_PARAMS)
    def test_does_not_move_split_module_inputs(self, accelerator):
        module = _SplitModule(accelerator)
        td = TensorDict(
            {
                "cpu_input": torch.ones(1, 2, device="cpu"),
                "accelerator_input": torch.ones(1, 2, device=accelerator),
            },
            batch_size=[1],
        )
        assert td.device is None
        assert torch.isfinite(module(td.clone())["result"]).all()

        out = ModuleTransform(module=module, device=None)(td.clone())
        assert torch.isfinite(out["result"]).all()
        assert out["cpu_input"].device.type == "cpu"
        assert out["accelerator_input"].device.type == torch.device(accelerator).type
        assert out["result"].device.type == "cpu"

    @pytest.mark.skipif(not _has_ray, reason="ray required")
    def test_ray_extension(self):
        import ray

        # Check if ray is initialized
        ray_init = ray.is_initialized
        try:
            t = ModuleTransform(
                module_factory=self._module_factory_samespec,
                use_ray_service=True,
                actor_name="my_transform",
            )
            env = ContinuousActionVecMockEnv().append_transform(t)
            assert isinstance(t, RayModuleTransform)
            env.check_env_specs()
            assert ray.get_actor("my_transform") is not None
        finally:
            if not ray_init:
                ray.stop()


@pytest.mark.skipif(not _has_ray, reason="ray required")
class TestRayModuleTransform:
    @pytest.fixture(autouse=True, scope="function")
    def start_ray(self):
        import ray

        if ray.is_initialized():
            ray.shutdown()

        # Use merge_ray_runtime_env to exclude large directories from the runtime environment
        # This prevents issues with Ray's working_dir size limits and GCS package expiration
        ray_init_config = merge_ray_runtime_env(dict(DEFAULT_RAY_INIT_CONFIG))
        ray.init(**ray_init_config)

        yield
        ray.shutdown()

    @pytest.fixture(autouse=True, scope="function")
    def reset_process_group(self):
        try:
            dist.destroy_process_group()
        except Exception:
            pass
        yield

    def test_ray_module_transform_scheme_flow(self):
        bias_module = BiasModule(2.0)
        module_fact = lambda: TensorDictModule(
            bias_module,
            in_keys=["observation"],
            out_keys=["action"],
        )

        # Create scheme and transform
        scheme = RayModuleTransformScheme()
        transform = ModuleTransform(
            module_factory=module_fact,
            weight_sync_scheme=scheme,
            use_ray_service=True,
            actor_name="my_transform",
        )
        assert transform.in_keys == ["observation"]
        assert transform.out_keys == ["action"]
        dummy_data = TensorDict(observation=torch.zeros(2, 3), batch_size=[2])

        module = module_fact()
        assert (module(dummy_data)["action"] == 2).all()

        # test sending weights
        weights = TensorDict.from_module(module)
        d = weights.data
        d *= 0
        d += 1
        scheme.send(weights)
        assert (module(dummy_data)["action"] == 1).all()

    def test_ray_data_loading_primer(self):
        def make_dataloader():
            data = TensorDict(value=torch.arange(4.0), batch_size=[4])
            return torch.utils.data.DataLoader(
                data, batch_size=2, collate_fn=lambda x: x
            )

        primer = RayDataLoadingPrimer(dataloader_factory=make_dataloader)
        local = DataLoadingPrimer(dataloader_factory=make_dataloader)
        for name in (
            "primers",
            "data_keys",
            "repeats",
            "in_keys",
            "out_keys",
            "in_keys_inv",
            "out_keys_inv",
            "missing_tolerance",
        ):
            assert getattr(primer, name) == getattr(local, name), name
        first = primer._load_from_dataloader()["value"]
        second = primer._load_from_dataloader()["value"]
        assert (first != second).all()
        assert primer.reset_dataloader() is primer
        assert (primer._load_from_dataloader()["value"] == first).all()

    @pytest.mark.parametrize("as_kwarg", [False, True])
    @pytest.mark.parametrize("kind", ["params", "state_dict"])
    def test_ray_module_transform_update_weights(self, kind, as_kwarg):
        def make_module(bias):
            return TensorDictModule(
                BiasModule(bias), in_keys=["observation"], out_keys=["action"]
            )

        transform = RayModuleTransform(module=make_module(2.0))
        data = TensorDict(observation=torch.zeros(2, 3), batch_size=[2])
        assert (transform(data.clone())["action"] == 2).all()
        source = make_module(5.0)
        if kind == "params":
            weights = TensorDict.from_module(source).data
        else:
            weights = source.state_dict()
        if as_kwarg:
            transform.update_weights(**{kind: weights})
        else:
            transform.update_weights(weights)
        assert (transform(data.clone())["action"] == 5).all()

    def test_ray_module_transform_scheme_collector(self):
        # Create a simple module that adds a learnable bias to observations
        # We use addition instead of scaling to avoid issues with observation values

        bias_module = BiasModule()
        module = TensorDictModule(
            bias_module,
            in_keys=["observation"],
            out_keys=["observation"],  # Transform in-place
        )

        # Create scheme and transform
        scheme = RayModuleTransformScheme()
        transform = RayModuleTransform(
            module=module,
            weight_sync_scheme=scheme,
        )

        # Create transformed env
        base_env = ContinuousActionVecMockEnv

        def make_env():
            return TransformedEnv(base_env(), transform)

        # Create collector with scheme registered
        torchrl_logger.debug("Creating collector")
        policy = RandomPolicy(base_env().action_spec)
        collector = Collector(
            make_env,
            policy,
            frames_per_batch=50,
            total_frames=200,
            weight_sync_schemes={"transform_module": scheme},
        )

        torchrl_logger.debug("Starting collector")
        first_batch_mean = None
        second_batch_mean = None
        try:
            for i, data in enumerate(collector):
                obs_mean = data["observation"].mean().item()

                if i == 0:
                    first_batch_mean = obs_mean

                    # Update weights: set bias to 100.0 (large value to be clearly visible)
                    torchrl_logger.debug("Updating weights")
                    new_weights = TensorDict.from_module(module)
                    new_weights["module", "bias"].data.fill_(100.0)
                    collector.update_policy_weights_(
                        new_weights, model_id="transform_module"
                    )
                elif i == 1:
                    second_batch_mean = obs_mean
                    break
        finally:
            collector.shutdown()

        # Verify that weights were updated
        # With bias=0.0, first batch should have observations around 0 (env default)
        # With bias=100.0, second batch should have observations shifted by 100
        assert first_batch_mean is not None, "First batch not collected"
        assert second_batch_mean is not None, "Second batch not collected"

        # The second batch should have significantly higher mean due to bias=100
        assert second_batch_mean > first_batch_mean + 50, (
            f"Weight update did not take effect: first_mean={first_batch_mean:.2f}, "
            f"second_mean={second_batch_mean:.2f}. Expected second to be at least 50 higher."
        )


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
