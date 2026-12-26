# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import collections

from functools import partial

import numpy as np

import pytest

import torch

from _transforms_common import (
    _has_gymnasium,
    _has_mujoco,
    IS_WIN,
    mp_ctx,
    TORCH_VERSION,
    TransformBase,
)
from packaging import version
from tensordict import NonTensorData, TensorDict, TensorDictBase
from tensordict.nn import (
    NormalParamExtractor,
    TensorDictModule,
    TensorDictModuleBase,
    TensorDictSequential,
    WrapModule,
)
from torch import nn
from torchrl.collectors import Collector

from torchrl.data import (
    Binary,
    Bounded,
    Categorical,
    Composite,
    LazyTensorStorage,
    NonTensor,
    ReplayBuffer,
    TensorDictReplayBuffer,
    TensorSpec,
    Unbounded,
)
from torchrl.data.vla import (
    ACTION_CHUNK_KEY,
    ACTION_TOKENS_KEY,
    RobotDatasetMetadata,
    UniformActionTokenizer,
)
from torchrl.envs import (
    ActionDelay,
    ActionMask,
    ActionScaling,
    ActuatorModel,
    CartesianSolver,
    ClosedLoopMultiAction,
    Compose,
    ConditionalPolicySwitch,
    ConditionalSkip,
    DiscreteActionProjection,
    EnvBase,
    FlattenAction,
    GymWrapper,
    HumanoidMacroAction,
    LastAction,
    MacroPrimitive,
    MacroPrimitiveTransform,
    MultiAction,
    ParallelEnv,
    RobotMacroAction,
    SatelliteAttitudeTransform,
    SatelliteMacroAction,
    SerialEnv,
    StepCounter,
    TargetMacroAction,
    TensorDictPrimer,
    TicTacToeEnv,
    ToyVLAEnv,
    TransformedEnv,
    URScriptPrimitive,
    URScriptPrimitiveTransform,
)
from torchrl.envs.libs.gym import _has_gym, GymEnv
from torchrl.envs.transforms import (
    ActionChunkTransform,
    ActionTokenizerTransform,
    CatTensors,
)
from torchrl.envs.transforms.transforms import (
    ActionDiscretizer,
    FORWARD_NOT_IMPLEMENTED,
    Transform,
)
from torchrl.envs.utils import check_env_specs, step_mdp
from torchrl.modules import (
    GRUModule,
    LowLevelController,
    ProbabilisticActor,
    TanhNormal,
)
from torchrl.modules.utils import get_primers_from_module
from torchrl.objectives import ClipPPOLoss, ValueEstimators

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
from torchrl.testing.mocking_classes import (
    ContinuousActionVecMockEnv,
    CountingEnv,
    CountingEnvCountPolicy,
    DiscreteActionConvMockEnvNumpy,
    DiscreteActionVecMockEnv,
    EnvWithScalarAction,
    NestedCountingEnv,
    StateLessCountingEnv,
)


class TestActionMask(TransformBase):
    @property
    def _env_class(self):
        class MaskedEnv(EnvBase):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.action_spec = Categorical(4)
                self.state_spec = Composite(action_mask=Binary(4, dtype=torch.bool))
                self.observation_spec = Composite(
                    obs=Unbounded(3),
                    action_mask=Binary(4, dtype=torch.bool),
                )
                self.reward_spec = Unbounded(1)

            def _reset(self, tensordict):
                td = self.observation_spec.rand()
                td.update(torch.ones_like(self.state_spec.rand()))
                return td

            def _step(self, data):
                td = self.observation_spec.rand()
                mask = data.get("action_mask")
                action = data.get("action")
                mask = mask.scatter(-1, action.unsqueeze(-1), 0)

                td.set("action_mask", mask)
                td.set("reward", self.reward_spec.rand())
                td.set("done", ~(mask.any().view(1)))
                return td

            def _set_seed(self, seed: int | None) -> None:
                ...

        return MaskedEnv

    def test_single_trans_env_check(self):
        env = self._env_class()
        env = TransformedEnv(env, ActionMask())
        check_env_specs(env)

    def test_serial_trans_env_check(self):
        env = SerialEnv(2, lambda: TransformedEnv(self._env_class(), ActionMask()))
        check_env_specs(env)

    def test_parallel_trans_env_check(self, maybe_fork_ParallelEnv):
        env = maybe_fork_ParallelEnv(
            2, lambda: TransformedEnv(self._env_class(), ActionMask())
        )
        try:
            check_env_specs(env)
        finally:
            try:
                env.close()
            except RuntimeError:
                pass

    def test_trans_serial_env_check(self):
        env = TransformedEnv(SerialEnv(2, self._env_class), ActionMask())
        try:
            check_env_specs(env)
        finally:
            try:
                env.close()
            except RuntimeError:
                pass

    def test_trans_parallel_env_check(self, maybe_fork_ParallelEnv):
        env = TransformedEnv(maybe_fork_ParallelEnv(2, self._env_class), ActionMask())
        try:
            check_env_specs(env)
        finally:
            try:
                env.close()
            except RuntimeError:
                pass

    def test_transform_no_env(self):
        t = ActionMask()
        with pytest.raises(RuntimeError, match="parent cannot be None"):
            t._call(TensorDict())

    def test_transform_compose(self):
        env = self._env_class()
        env = TransformedEnv(env, Compose(ActionMask()))
        check_env_specs(env)

    def test_transform_env(self):
        env = TransformedEnv(ContinuousActionVecMockEnv(), ActionMask())
        with pytest.raises(ValueError, match="The action spec must be one of"):
            env.rollout(2)
        env = self._env_class()
        env = TransformedEnv(env, ActionMask())
        td = env.reset()
        for _ in range(1000):
            td = env.rand_action(td)
            assert env.action_spec.is_in(td.get("action"))
            td = env.step(td)
            td = step_mdp(td)
            if td.get("done"):
                break
        else:
            raise RuntimeError
        assert not td.get("action_mask").any()

    def test_transform_model(self):
        t = ActionMask()
        with pytest.raises(RuntimeError, match=FORWARD_NOT_IMPLEMENTED.format(type(t))):
            t(TensorDict())

    def test_transform_rb(self):
        t = ActionMask()
        rb = ReplayBuffer(storage=LazyTensorStorage(100))
        rb.append_transform(t)
        rb.extend(TensorDict({"a": [1]}, [1]).expand(10))
        with pytest.raises(RuntimeError, match=FORWARD_NOT_IMPLEMENTED.format(type(t))):
            rb.sample(3)

    def test_transform_inverse(self):
        # no inverse transform
        return

    @pytest.mark.skipif(not _has_gymnasium, reason="gymnasium required for this test")
    @pytest.mark.parametrize("categorical_action_encoding", [True, False])
    def test_multidiscrete_action_mask_gym(self, categorical_action_encoding):
        """Test that ActionMask works with MultiDiscrete action space when mask shape matches nvec.

        This tests the fix for issue #3242: when an environment has a MultiDiscrete action space
        (e.g., [5, 5]) and provides an action_mask with matching shape (5, 5), the action spec
        is converted to a flattened Categorical/OneHot so the mask can represent all 25 possible
        action combinations.
        """
        import gymnasium as gym
        from gymnasium import spaces

        class MultiDiscreteActionMaskEnv(gym.Env):
            """Minimal environment with MultiDiscrete action space and 2D action mask."""

            def __init__(self):
                super().__init__()
                self.action_space = spaces.MultiDiscrete([5, 5])
                self.observation_space = spaces.Dict(
                    {
                        "observation": spaces.Box(
                            low=0, high=1, shape=(5, 5), dtype=float
                        ),
                        "action_mask": spaces.Box(
                            low=0, high=1, shape=(5, 5), dtype=bool
                        ),
                    }
                )

            def reset(self, seed=None, options=None):
                super().reset(seed=seed)
                obs = {
                    "observation": self.observation_space["observation"].sample(),
                    "action_mask": np.ones((5, 5), dtype=bool),
                }
                return obs, {}

            def step(self, action):
                obs = {
                    "observation": self.observation_space["observation"].sample(),
                    "action_mask": np.ones((5, 5), dtype=bool),
                }
                return obs, 0.0, False, False, {}

        # Wrap the environment
        env = GymWrapper(
            MultiDiscreteActionMaskEnv(),
            categorical_action_encoding=categorical_action_encoding,
        )

        # Apply ActionMask transform
        env = TransformedEnv(env, ActionMask())

        # This would fail before the fix with:
        # RuntimeError: Cannot expand mask to the desired shape.
        check_env_specs(env)

        # Verify we can do a rollout
        td = env.rollout(3)
        assert td is not None


class TestActionDiscretizer(TransformBase):
    @pytest.mark.parametrize("categorical", [True, False])
    @pytest.mark.parametrize(
        "env_cls",
        [
            ContinuousActionVecMockEnv,
            partial(EnvWithScalarAction, singleton=True),
            partial(EnvWithScalarAction, singleton=False),
        ],
    )
    def test_single_trans_env_check(self, categorical, env_cls):
        base_env = env_cls()
        env = base_env.append_transform(
            ActionDiscretizer(num_intervals=5, categorical=categorical)
        )
        check_env_specs(env)

    @pytest.mark.parametrize("categorical", [True, False])
    @pytest.mark.parametrize(
        "env_cls",
        [
            ContinuousActionVecMockEnv,
            partial(EnvWithScalarAction, singleton=True),
            partial(EnvWithScalarAction, singleton=False),
        ],
    )
    def test_serial_trans_env_check(self, categorical, env_cls):
        def make_env():
            base_env = env_cls()
            return base_env.append_transform(
                ActionDiscretizer(num_intervals=5, categorical=categorical)
            )

        env = SerialEnv(2, make_env)
        check_env_specs(env)

    @pytest.mark.parametrize("categorical", [True, False])
    @pytest.mark.parametrize(
        "env_cls",
        [
            ContinuousActionVecMockEnv,
            partial(EnvWithScalarAction, singleton=True),
            partial(EnvWithScalarAction, singleton=False),
        ],
    )
    def test_parallel_trans_env_check(self, categorical, env_cls):
        def make_env():
            base_env = env_cls()
            env = base_env.append_transform(
                ActionDiscretizer(num_intervals=5, categorical=categorical)
            )
            return env

        env = ParallelEnv(2, make_env, mp_start_method=mp_ctx)
        check_env_specs(env)

    @pytest.mark.parametrize("categorical", [True, False])
    @pytest.mark.parametrize(
        "env_cls",
        [
            ContinuousActionVecMockEnv,
            partial(EnvWithScalarAction, singleton=True),
            partial(EnvWithScalarAction, singleton=False),
        ],
    )
    def test_trans_serial_env_check(self, categorical, env_cls):
        env = SerialEnv(2, env_cls).append_transform(
            ActionDiscretizer(num_intervals=5, categorical=categorical)
        )
        check_env_specs(env)

    @pytest.mark.parametrize("categorical", [True, False])
    @pytest.mark.parametrize(
        "env_cls",
        [
            ContinuousActionVecMockEnv,
            partial(EnvWithScalarAction, singleton=True),
            partial(EnvWithScalarAction, singleton=False),
        ],
    )
    def test_trans_parallel_env_check(self, categorical, env_cls):
        env = ParallelEnv(2, env_cls, mp_start_method=mp_ctx).append_transform(
            ActionDiscretizer(num_intervals=5, categorical=categorical)
        )
        check_env_specs(env)

    def test_transform_no_env(self):
        categorical = True
        with pytest.raises(RuntimeError, match="Cannot execute transform"):
            ActionDiscretizer(num_intervals=5, categorical=categorical)._init()

    def test_transform_compose(self):
        categorical = True
        env = SerialEnv(2, ContinuousActionVecMockEnv).append_transform(
            Compose(ActionDiscretizer(num_intervals=5, categorical=categorical))
        )
        check_env_specs(env)

    @pytest.mark.skipif(not _has_gym, reason="gym required for this test")
    @pytest.mark.parametrize("interval_as_tensor", [False, True])
    @pytest.mark.parametrize("categorical", [True, False])
    @pytest.mark.parametrize(
        "sampling",
        [
            None,
            ActionDiscretizer.SamplingStrategy.MEDIAN,
            ActionDiscretizer.SamplingStrategy.LOW,
            ActionDiscretizer.SamplingStrategy.HIGH,
            ActionDiscretizer.SamplingStrategy.RANDOM,
        ],
    )
    @pytest.mark.parametrize(
        "env_cls",
        [
            "cheetah",
            "pendulum",
            partial(EnvWithScalarAction, singleton=True),
            partial(EnvWithScalarAction, singleton=False),
        ],
    )
    @pytest.mark.skipif(
        TORCH_VERSION < version.parse("2.5.0"), reason="requires Torch >= 2.5.0"
    )
    def test_transform_env(self, env_cls, interval_as_tensor, categorical, sampling):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if env_cls == "cheetah":
            if not _has_mujoco:
                pytest.skip(
                    "MuJoCo not available (missing mujoco); skipping MuJoCo gym test."
                )
            base_env = GymEnv(
                HALFCHEETAH_VERSIONED(),
                device=device,
            )
            num_intervals = torch.arange(5, 11)
        elif env_cls == "pendulum":
            base_env = GymEnv(
                PENDULUM_VERSIONED(),
                device=device,
            )
            num_intervals = torch.arange(5, 6)
        else:
            base_env = env_cls(
                device=device,
            )
            num_intervals = torch.arange(5, 6)

        if not interval_as_tensor:
            # override
            num_intervals = 5
        t = ActionDiscretizer(
            num_intervals=num_intervals,
            categorical=categorical,
            sampling=sampling,
            out_action_key="action_disc",
        )
        env = base_env.append_transform(t)
        check_env_specs(env)
        r = env.rollout(4)
        assert r["action"].dtype == torch.float
        if categorical:
            assert r["action_disc"].dtype == torch.int64
        else:
            assert r["action_disc"].dtype == torch.bool
        if t.sampling in (
            t.SamplingStrategy.LOW,
            t.SamplingStrategy.MEDIAN,
            t.SamplingStrategy.RANDOM,
        ):
            assert (r["action"] < base_env.action_spec.high).all()
        if t.sampling in (
            t.SamplingStrategy.HIGH,
            t.SamplingStrategy.MEDIAN,
            t.SamplingStrategy.RANDOM,
        ):
            assert (r["action"] > base_env.action_spec.low).all()

    @pytest.mark.parametrize("interval_as_tensor", [False, True])
    @pytest.mark.parametrize(
        "sampling,offset",
        [
            (ActionDiscretizer.SamplingStrategy.LOW, 0.0),
            (ActionDiscretizer.SamplingStrategy.MEDIAN, 0.5),
            (ActionDiscretizer.SamplingStrategy.HIGH, 1.0),
        ],
    )
    def test_num_intervals_arange_rounding(self, interval_as_tensor, sampling, offset):
        # 1 / 49 does not accumulate to exactly 1.0, so arange(0, 1, 1 / 49)
        # used to return 50 positions for 49 requested intervals
        num_intervals = 49
        base_env = ContinuousActionVecMockEnv()
        n_act = base_env.action_spec.shape[-1]
        if interval_as_tensor:
            num_intervals_arg = torch.full((n_act,), num_intervals)
        else:
            num_intervals_arg = num_intervals
        env = base_env.append_transform(
            ActionDiscretizer(
                num_intervals=num_intervals_arg,
                sampling=sampling,
                out_action_key="action_disc",
            )
        )
        check_env_specs(env)
        nvec = env.full_action_spec["action_disc"].nvec
        assert nvec.tolist() == [num_intervals] * n_act
        td = env.reset()
        td["action_disc"] = torch.arange(n_act) * 8
        td = env.step(td)
        low = base_env.action_spec.low
        high = base_env.action_spec.high
        expected = low + (td["action_disc"] + offset) * (high - low) / num_intervals
        torch.testing.assert_close(td["action"], expected)

    def test_transform_model(self):
        pytest.skip("Tested elsewhere")

    def test_transform_rb(self):
        pytest.skip("Tested elsewhere")

    def test_transform_inverse(self):
        pytest.skip("Tested elsewhere")


class TestDiscreteActionProjection(TransformBase):
    def test_single_trans_env_check(self):
        env = TransformedEnv(
            DiscreteActionConvMockEnvNumpy(), DiscreteActionProjection(7, 10)
        )
        check_env_specs(env)

    def test_serial_trans_env_check(self):
        def make_env():
            return TransformedEnv(
                DiscreteActionConvMockEnvNumpy(), DiscreteActionProjection(7, 10)
            )

        env = SerialEnv(2, make_env)
        check_env_specs(env)

    def test_parallel_trans_env_check(self, maybe_fork_ParallelEnv):
        def make_env():
            return TransformedEnv(
                DiscreteActionConvMockEnvNumpy(), DiscreteActionProjection(7, 10)
            )

        env = maybe_fork_ParallelEnv(2, make_env)
        try:
            check_env_specs(env)
        finally:
            try:
                env.close()
            except RuntimeError:
                pass

    def test_trans_serial_env_check(self):
        env = TransformedEnv(
            SerialEnv(2, DiscreteActionConvMockEnvNumpy),
            DiscreteActionProjection(7, 10),
        )
        check_env_specs(env)

    def test_trans_parallel_env_check(self, maybe_fork_ParallelEnv):
        env = TransformedEnv(
            maybe_fork_ParallelEnv(2, DiscreteActionConvMockEnvNumpy),
            DiscreteActionProjection(7, 10),
        )
        try:
            check_env_specs(env)
        finally:
            try:
                env.close()
            except RuntimeError:
                pass

    @pytest.mark.parametrize("action_key", ["action", ("nested", "stuff")])
    def test_transform_no_env(self, action_key):
        t = DiscreteActionProjection(7, 10, action_key=action_key)
        td = TensorDict(
            {action_key: nn.functional.one_hot(torch.randint(10, (10, 4, 1)), 10)},
            [10, 4],
        )
        assert td[action_key].shape[-1] == 10
        assert (td[action_key].sum(-1) == 1).all()
        out = t.inv(td)
        assert out[action_key].shape[-1] == 7
        assert (out[action_key].sum(-1) == 1).all()

    def test_transform_compose(self):
        t = Compose(DiscreteActionProjection(7, 10))
        td = TensorDict(
            {"action": nn.functional.one_hot(torch.randint(10, (10, 4, 1)), 10)},
            [10, 4],
        )
        assert td["action"].shape[-1] == 10
        assert (td["action"].sum(-1) == 1).all()
        out = t.inv(td)
        assert out["action"].shape[-1] == 7
        assert (out["action"].sum(-1) == 1).all()

    def test_transform_env(self):
        raise pytest.skip("Tested in test_transform_inverse")

    @pytest.mark.parametrize("include_forward", [True, False])
    def test_transform_model(self, include_forward):
        t = DiscreteActionProjection(7, 10, include_forward=include_forward)
        model = nn.Sequential(t, nn.Identity())
        td = TensorDict(
            {"action": nn.functional.one_hot(torch.randint(7, (10, 4, 1)), 7)},
            [10, 4],
        )
        td = model(td)
        assert td["action"].shape[-1] == 10 if include_forward else 7

    @pytest.mark.parametrize("rbclass", [ReplayBuffer, TensorDictReplayBuffer])
    @pytest.mark.parametrize("include_forward", [True, False])
    def test_transform_rb(self, include_forward, rbclass):
        rb = rbclass(storage=LazyTensorStorage(10))
        t = DiscreteActionProjection(7, 10, include_forward=include_forward)
        rb.append_transform(t)
        td = TensorDict(
            {"action": nn.functional.one_hot(torch.randint(10, (10, 4, 1)), 10)},
            [10, 4],
        )
        rb.extend(td)

        storage = rb._storage._storage[:]

        assert storage["action"].shape[-1] == 7
        td = rb.sample(10)
        assert td["action"].shape[-1] == 10 if include_forward else 7

    def test_transform_inverse(self):
        env = TransformedEnv(
            DiscreteActionConvMockEnvNumpy(), DiscreteActionProjection(7, 10)
        )
        assert env.action_spec.space.n == 10
        assert env.action_spec.rand().shape == torch.Size([10])
        # check that transforming the action does not affect the outer td
        td = env.reset()
        td_out = env.rand_step(td)
        assert td_out["action"].shape == torch.Size([10])
        assert td is td_out


class TestActionScaling(TransformBase):
    @staticmethod
    def _bounded_env(low=-2.0, high=4.0, shape=(7,)):
        return ContinuousActionVecMockEnv(
            action_spec=Bounded(low=low, high=high, shape=shape)
        )

    def test_single_trans_env_check(self):
        env = TransformedEnv(self._bounded_env(), ActionScaling())
        check_env_specs(env)

    def test_serial_trans_env_check(self):
        def make_env():
            return TransformedEnv(self._bounded_env(), ActionScaling())

        env = SerialEnv(2, make_env)
        check_env_specs(env)

    def test_parallel_trans_env_check(self, maybe_fork_ParallelEnv):
        def make_env():
            return TransformedEnv(self._bounded_env(), ActionScaling())

        env = maybe_fork_ParallelEnv(2, make_env)
        try:
            check_env_specs(env)
        finally:
            try:
                env.close()
            except RuntimeError:
                pass

    def test_trans_serial_env_check(self):
        env = TransformedEnv(
            SerialEnv(2, self._bounded_env),
            ActionScaling(),
        )
        check_env_specs(env)

    def test_trans_parallel_env_check(self, maybe_fork_ParallelEnv):
        env = TransformedEnv(
            maybe_fork_ParallelEnv(2, self._bounded_env),
            ActionScaling(),
        )
        try:
            check_env_specs(env)
        finally:
            try:
                env.close()
            except RuntimeError:
                pass

    def test_transform_no_env(self):
        # Without an env, ``loc`` and ``scale`` can be passed explicitly.
        t = ActionScaling(loc=2.0, scale=3.0)
        # inv: normalized -> env action; 1 -> 2 + 3 = 5, -1 -> 2 - 3 = -1
        out = t._inv_apply_transform(torch.tensor([1.0, -1.0, 0.0]))
        assert torch.allclose(out, torch.tensor([5.0, -1.0, 2.0]))
        # forward: env -> normalized; 5 -> 1, -1 -> -1, 2 -> 0
        back = t._apply_transform(out)
        assert torch.allclose(back, torch.tensor([1.0, -1.0, 0.0]))

    def test_transform_compose(self):
        t = ActionScaling()
        env = TransformedEnv(self._bounded_env(), Compose(t))
        spec = env.action_spec
        assert torch.allclose(spec.space.low, -torch.ones(7))
        assert torch.allclose(spec.space.high, torch.ones(7))
        # ``inv`` returns a new tensordict with the rescaled action.
        td = TensorDict({"action": torch.ones(7)}, [])
        out = env.transform.inv(td)
        assert torch.allclose(out["action"], torch.full((7,), 4.0))

    def test_transform_env(self):
        captured = {}

        class CaptureEnv(ContinuousActionVecMockEnv):
            def _step(self, td):
                captured["action"] = td["action"].clone()
                return super()._step(td)

        env = TransformedEnv(
            CaptureEnv(action_spec=Bounded(low=-2.0, high=4.0, shape=(7,))),
            ActionScaling(),
        )
        spec = env.action_spec
        assert torch.allclose(spec.space.low, -torch.ones(7))
        assert torch.allclose(spec.space.high, torch.ones(7))

        # Drive the env with a normalized action of +1: env should receive +4.
        td = env.reset()
        td["action"] = torch.ones(7)
        env.step(td)
        assert torch.allclose(captured["action"], torch.full((7,), 4.0))

        # Normalized action of -1 -> env should receive -2.
        td = env.reset()
        td["action"] = -torch.ones(7)
        env.step(td)
        assert torch.allclose(captured["action"], torch.full((7,), -2.0))

        # Normalized action of 0 -> env should receive midpoint (1.0).
        td = env.reset()
        td["action"] = torch.zeros(7)
        env.step(td)
        assert torch.allclose(captured["action"], torch.full((7,), 1.0))

    def test_transform_model(self):
        # When used in a model / replay buffer context, ``forward`` maps
        # env-scale actions back to the normalized range.
        t = ActionScaling(loc=1.0, scale=3.0)
        td = TensorDict({"action": torch.tensor([4.0, -2.0, 1.0])}, [])
        model = nn.Sequential(t, nn.Identity())
        td = model(td)
        assert torch.allclose(td["action"], torch.tensor([1.0, -1.0, 0.0]))

    @pytest.mark.parametrize("rbclass", [ReplayBuffer, TensorDictReplayBuffer])
    def test_transform_rb(self, rbclass):
        # Storage path: extend applies ``inv`` (normalized -> env-scale),
        # sample applies ``forward`` (env-scale -> normalized), so each
        # sampled action recovers one of the original normalized values.
        t = ActionScaling(loc=1.0, scale=3.0)
        normalized = torch.tensor([-1.0, -0.5, 0.0, 0.5])
        td = TensorDict({"action": normalized}, [4])
        rb = rbclass(storage=LazyTensorStorage(4))
        rb.append_transform(t)
        rb.extend(td)
        # Stored data should be in env-scale (-2, -0.5, 1, 2.5).
        stored = rb._storage._storage[:]
        torch.testing.assert_close(
            stored["action"].sort().values,
            torch.tensor([-2.0, -0.5, 1.0, 2.5]),
        )
        sampled = rb.sample(16)
        # Sampling is stochastic — every sampled action must be one of the
        # original normalized values.
        for value in sampled["action"].tolist():
            assert any(
                abs(value - x) < 1e-6 for x in normalized.tolist()
            ), f"sampled value {value} is not among the stored normalized values"

    def test_transform_inverse(self):
        # Round-trip a batch of normalized actions through inv then forward and
        # confirm we recover the input.
        t = ActionScaling(loc=1.0, scale=3.0)
        norm = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0])
        env_action = t._inv_apply_transform(norm)
        recovered = t._apply_transform(env_action)
        assert torch.allclose(recovered, norm)

    # ActionScaling-specific tests
    def test_scaling_math_default(self):
        env = TransformedEnv(self._bounded_env(low=-2.0, high=4.0), ActionScaling())
        _ = env.action_spec  # trigger initialization
        t = env.transform
        # loc = (high + low) / 2 = 1, scale = (high - low) / 2 = 3
        assert torch.allclose(t.loc, torch.full((7,), 1.0))
        assert torch.allclose(t.scale, torch.full((7,), 3.0))

    def test_scaling_per_dim_bounds(self):
        # Different bounds per dimension.
        low = torch.tensor([-1.0, 0.0, -5.0])
        high = torch.tensor([1.0, 2.0, 5.0])
        env = TransformedEnv(
            ContinuousActionVecMockEnv(
                action_spec=Bounded(low=low, high=high, shape=(3,))
            ),
            ActionScaling(),
        )
        _ = env.action_spec
        t = env.transform
        assert torch.allclose(t.loc, torch.tensor([0.0, 1.0, 0.0]))
        assert torch.allclose(t.scale, torch.tensor([1.0, 1.0, 5.0]))

    def test_standard_normal_false(self):
        captured = {}

        class CaptureEnv(ContinuousActionVecMockEnv):
            def _step(self, td):
                captured["action"] = td["action"].clone()
                return super()._step(td)

        env = TransformedEnv(
            CaptureEnv(action_spec=Bounded(low=-2.0, high=4.0, shape=(7,))),
            ActionScaling(standard_normal=False),
        )
        spec = env.action_spec
        # standard_normal=False -> exposed spec is [0, 1]
        assert torch.allclose(spec.space.low, torch.zeros(7))
        assert torch.allclose(spec.space.high, torch.ones(7))

        td = env.reset()
        td["action"] = torch.zeros(7)
        env.step(td)
        # 0 in [0,1] -> low (-2) in env range
        assert torch.allclose(captured["action"], torch.full((7,), -2.0))

        td = env.reset()
        td["action"] = torch.ones(7)
        env.step(td)
        # 1 in [0,1] -> high (4) in env range
        assert torch.allclose(captured["action"], torch.full((7,), 4.0))

    def test_unbounded_action_spec_raises(self):
        env = TransformedEnv(
            ContinuousActionVecMockEnv(action_spec=Unbounded(shape=(7,))),
            ActionScaling(),
        )
        with pytest.raises(RuntimeError, match="ActionScaling"):
            _ = env.action_spec

    def test_partially_unbounded_action_spec_raises(self):
        spec = Bounded(low=float("-inf"), high=1.0, shape=(7,))
        env = TransformedEnv(
            ContinuousActionVecMockEnv(action_spec=spec), ActionScaling()
        )
        with pytest.raises(RuntimeError, match="ActionScaling"):
            _ = env.action_spec

    def test_finfo_extreme_bound_raises(self):
        # Bound equal to ``finfo.max`` is treated as unbounded.
        hi = torch.tensor([torch.finfo(torch.float32).max] * 7)
        lo = torch.tensor([-2.0] * 7)
        spec = Bounded(low=lo, high=hi, shape=(7,))
        env = TransformedEnv(
            ContinuousActionVecMockEnv(action_spec=spec), ActionScaling()
        )
        with pytest.raises(RuntimeError, match="ActionScaling"):
            _ = env.action_spec

    def test_explicit_loc_scale_inconsistent_raises(self):
        with pytest.raises(ValueError, match="loc and scale"):
            ActionScaling(loc=1.0)
        with pytest.raises(ValueError, match="loc and scale"):
            ActionScaling(scale=1.0)

    def test_explicit_zero_scale_raises(self):
        with pytest.raises(ValueError, match="scale"):
            ActionScaling(loc=0.0, scale=0.0)

    def test_multiple_in_keys_raises(self):
        with pytest.raises(ValueError, match="single action key"):
            ActionScaling(in_keys_inv=["action_a", "action_b"])

    def test_rollout_action_in_bounds(self):
        env = TransformedEnv(self._bounded_env(low=-2.0, high=4.0), ActionScaling())
        torch.manual_seed(0)
        r = env.rollout(20, auto_cast_to_device=False)
        # The recorded ``action`` lives in the normalized [-1, 1] space.
        assert (r["action"] >= -1.0).all()
        assert (r["action"] <= 1.0).all()

    def test_nested_action_key(self):
        # Verify that ActionScaling rewrites the spec and applies the inv
        # transform for dict-structured action spaces (issue #1209).
        class _NestedActionEnv(EnvBase):
            def __init__(self):
                super().__init__()
                self.action_spec = Composite(
                    {("agent", "action"): Bounded(low=-2.0, high=4.0, shape=(7,))}
                )
                self.observation_spec = Composite(observation=Unbounded(shape=(4,)))
                self.reward_spec = Unbounded(shape=(1,))
                self.full_done_spec = Composite(
                    done=Categorical(2, shape=(1,), dtype=torch.bool),
                    terminated=Categorical(2, shape=(1,), dtype=torch.bool),
                )
                self.last_action = None

            def _reset(self, tensordict=None):
                out = TensorDict({}, batch_size=[])
                out.update(self.observation_spec.zero())
                out.update(self.full_done_spec.zero())
                return out

            def _step(self, tensordict):
                self.last_action = tensordict["agent", "action"].clone()
                out = TensorDict({}, batch_size=[])
                out.update(self.observation_spec.zero())
                out.update(self.full_done_spec.zero())
                out["reward"] = self.reward_spec.zero()
                return out

            def _set_seed(self, seed):
                pass

        base_env = _NestedActionEnv()
        env = TransformedEnv(base_env, ActionScaling(in_keys_inv=[("agent", "action")]))
        leaf = env.full_action_spec[("agent", "action")]
        assert torch.allclose(leaf.space.low, -torch.ones(7))
        assert torch.allclose(leaf.space.high, torch.ones(7))

        td = env.reset()
        td["agent", "action"] = torch.ones(7)
        env.step(td)
        # normalized +1 -> env-scale +4 (high)
        assert torch.allclose(base_env.last_action, torch.full((7,), 4.0))

        td = env.reset()
        td["agent", "action"] = -torch.ones(7)
        env.step(td)
        # normalized -1 -> env-scale -2 (low)
        assert torch.allclose(base_env.last_action, torch.full((7,), -2.0))

    def test_nested_key_tuple_in_keys_inv(self):
        t = ActionScaling(in_keys_inv=("agent", "action"))
        assert t.in_keys_inv == [("agent", "action")]
        assert t.out_keys_inv == [("agent", "action")]
        assert t.in_keys == [("agent", "action")]
        assert t.out_keys == [("agent", "action")]

    # dataset-statistics constructors (from_stats / from_metadata) and the
    # explicit-loc/scale env behavior
    def test_from_stats_mean_std(self):
        t = ActionScaling.from_stats(mean=torch.tensor([2.0]), std=torch.tensor([3.0]))
        torch.testing.assert_close(
            t.normalize(torch.tensor([5.0])), torch.tensor([1.0])
        )
        torch.testing.assert_close(
            t.denormalize(torch.tensor([1.0])), torch.tensor([5.0])
        )

    def test_from_stats_low_high(self):
        t = ActionScaling.from_stats(
            low=torch.tensor([-2.0, 0.0]), high=torch.tensor([2.0, 10.0])
        )
        # min -> -1, max -> +1, midpoint -> 0
        torch.testing.assert_close(
            t.normalize(torch.tensor([[-2.0, 10.0], [0.0, 5.0]])),
            torch.tensor([[-1.0, 1.0], [0.0, 0.0]]),
        )

    def test_from_stats_requires_args(self):
        with pytest.raises(ValueError, match="exactly one"):
            ActionScaling.from_stats()

    def test_from_stats_both_pairs_raises(self):
        with pytest.raises(ValueError, match="exactly one"):
            ActionScaling.from_stats(
                mean=torch.zeros(2),
                std=torch.ones(2),
                low=-torch.ones(2),
                high=torch.ones(2),
            )

    def test_from_stats_partial_pair_raises(self):
        with pytest.raises(ValueError, match="together"):
            ActionScaling.from_stats(mean=torch.zeros(2))

    def test_from_stats_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="same shape"):
            ActionScaling.from_stats(mean=torch.zeros(3), std=torch.ones(2))

    def test_from_stats_constant_dim_no_nan(self):
        # std == 0 for a constant action dim: eps floor avoids NaN, value -> 0
        t = ActionScaling.from_stats(mean=torch.tensor([5.0]), std=torch.tensor([0.0]))
        out = t.normalize(torch.tensor([[5.0]]))
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, torch.zeros_like(out))

    def test_normalize_denormalize_roundtrip(self):
        t = ActionScaling(loc=torch.randn(5), scale=torch.rand(5) + 0.5)
        action = torch.randn(4, 5)
        torch.testing.assert_close(t.denormalize(t.normalize(action)), action)

    def test_dim_mismatch_raises(self):
        # per-dim loc/scale (len 7) vs an action whose last dim is 1 must not
        # silently broadcast
        t = ActionScaling(loc=torch.arange(7.0), scale=torch.ones(7))
        with pytest.raises(ValueError, match="does not match"):
            t.normalize(torch.zeros(4, 1))

    def test_scalar_broadcasts(self):
        # a scalar loc/scale broadcasts freely across any action shape
        t = ActionScaling(loc=1.0, scale=2.0)
        out = t.normalize(torch.full((4, 5), 3.0))
        torch.testing.assert_close(out, torch.ones(4, 5))

    def test_from_metadata_mean_std(self):
        meta = RobotDatasetMetadata(
            "bridge",
            action_dim=2,
            action_mean=torch.tensor([1.0, 2.0]),
            action_std=torch.tensor([2.0, 4.0]),
        )
        t = ActionScaling.from_metadata(meta)
        out = t(TensorDict({"action": torch.tensor([[3.0, 6.0]])}, batch_size=[1]))
        torch.testing.assert_close(out["action"], torch.tensor([[1.0, 1.0]]))

    def test_from_metadata_low_high(self):
        meta = RobotDatasetMetadata(
            "bridge",
            action_dim=1,
            action_low=torch.tensor([-1.0]),
            action_high=torch.tensor([1.0]),
        )
        t = ActionScaling.from_metadata(meta)
        torch.testing.assert_close(
            t.normalize(torch.tensor([1.0])), torch.tensor([1.0])
        )

    def test_from_metadata_no_stats_raises(self):
        meta = RobotDatasetMetadata("bridge", action_dim=2)
        with pytest.raises(ValueError, match="no action normalization statistics"):
            ActionScaling.from_metadata(meta)

    def test_explicit_stats_bounded_env(self):
        # With explicit loc/scale, the policy-facing bounds are the real bounds
        # mapped through the affine, not an assumed [-1, 1].
        t = ActionScaling.from_stats(mean=torch.zeros(7), std=torch.full((7,), 2.0))
        env = TransformedEnv(self._bounded_env(low=-1.0, high=1.0), t)
        check_env_specs(env)
        spec = env.action_spec
        assert torch.allclose(spec.space.low, torch.full((7,), -0.5))
        assert torch.allclose(spec.space.high, torch.full((7,), 0.5))

    def test_explicit_stats_unbounded_env(self):
        # With explicit loc/scale an unbounded action spec is supported: the
        # normalized space stays unbounded and the inverse path denormalizes.
        captured = {}

        class CaptureEnv(ContinuousActionVecMockEnv):
            def _step(self, td):
                captured["action"] = td["action"].clone()
                return super()._step(td)

        t = ActionScaling.from_stats(
            mean=torch.full((7,), 1.0), std=torch.full((7,), 3.0)
        )
        env = TransformedEnv(CaptureEnv(action_spec=Unbounded(shape=(7,))), t)
        check_env_specs(env)
        assert isinstance(env.action_spec, Unbounded)
        td = env.reset()
        td["action"] = torch.ones(7)
        env.step(td)
        # normalized +1 -> mean + std = 4
        assert torch.allclose(captured["action"], torch.full((7,), 4.0))

    def test_forward_only_rb(self):
        # in_keys_inv=[]: normalize raw dataset actions on the sample path
        # while extend leaves the stored (raw) data untouched.
        t = ActionScaling(
            in_keys_inv=[], loc=torch.tensor([1.0, 2.0]), scale=torch.tensor([2.0, 4.0])
        )
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(10), transform=t, batch_size=4
        )
        raw = torch.tensor([[3.0, 6.0]]).expand(10, 2).clone()
        rb.extend(TensorDict({"action": raw}, batch_size=[10]))
        stored = rb._storage._storage
        torch.testing.assert_close(stored["action"], raw)
        sample = rb.sample()
        torch.testing.assert_close(sample["action"], torch.ones_like(sample["action"]))

    def test_forward_only_requires_explicit(self):
        with pytest.raises(ValueError, match="forward-only"):
            ActionScaling(in_keys_inv=[])

    def test_forward_only_env_attach_noop(self):
        # a forward-only instance attached to an env leaves the action
        # interface untouched: same spec, no denormalization on the step path
        captured = {}

        class CaptureEnv(ContinuousActionVecMockEnv):
            def _step(self, td):
                captured["action"] = td["action"].clone()
                return super()._step(td)

        t = ActionScaling(in_keys_inv=[], loc=1.0, scale=3.0)
        env = TransformedEnv(CaptureEnv(), t)
        check_env_specs(env)
        assert torch.allclose(env.action_spec.space.low, -torch.ones(7))
        assert torch.allclose(env.action_spec.space.high, torch.ones(7))
        td = env.reset()
        td["action"] = torch.full((7,), 0.5)
        env.step(td)
        assert torch.allclose(captured["action"], torch.full((7,), 0.5))

    def test_from_metadata_forward_only_nested_key(self):
        # forward-only mode keeps normalizing the metadata's action key on the
        # sample path (it must not fall back to the generic "action")
        meta = RobotDatasetMetadata(
            "bridge",
            action_dim=2,
            action_key=("robot", "action"),
            action_mean=torch.tensor([1.0, 2.0]),
            action_std=torch.tensor([2.0, 4.0]),
        )
        t = ActionScaling.from_metadata(meta, in_keys_inv=[])
        td = t(
            TensorDict(
                {"robot": {"action": torch.tensor([[3.0, 6.0]])}}, batch_size=[1]
            )
        )
        torch.testing.assert_close(td["robot", "action"], torch.tensor([[1.0, 1.0]]))


class TestMacroPrimitiveTransform:
    # ------------------------------------------------------------------ #
    # Generic engine
    # ------------------------------------------------------------------ #
    def test_move_expands_to_fixed_length_sequence(self):
        transform = MacroPrimitiveTransform(action_dim=3, macro_steps=4)
        target = torch.arange(3, dtype=torch.float32).view(1, 3)
        td = TensorDict(
            {"action": TargetMacroAction.move(target, steps=4)}, batch_size=[1]
        )
        action = transform.inv(td)["action"]
        assert action.shape == torch.Size([1, 4, 3])
        torch.testing.assert_close(action[:, -1], target)
        torch.testing.assert_close(action[:, 0], target / 4)

    def test_raw_tensor_action_is_direct_target(self):
        transform = MacroPrimitiveTransform(action_dim=4, macro_steps=3)
        target = torch.arange(8, dtype=torch.float32).view(2, 4)
        td = TensorDict({"action": target}, batch_size=[2])
        action = transform.inv(td)["action"]
        assert action.shape == torch.Size([2, 3, 4])
        torch.testing.assert_close(action[:, 0], target / 3)
        torch.testing.assert_close(action[:, -1], target)
        # A raw tensor target must interpolate from the zero action, not be held
        # constant (regression guard: current_action must not read the target
        # back as the start).
        torch.testing.assert_close(action[:, 0], target / 3)

    def test_settle_steps_repeat_final_action(self):
        transform = MacroPrimitiveTransform(action_dim=7, macro_steps=3, settle_steps=2)
        target = torch.arange(7, dtype=torch.float32).view(1, 7)
        td = TensorDict(
            {"action": TargetMacroAction.move(target, steps=3, settle_steps=2)},
            batch_size=[1],
        )
        action = transform.inv(td)["action"]
        assert action.shape == torch.Size([1, 5, 7])
        for i in (2, 3, 4):
            torch.testing.assert_close(action[:, i], target)

    def test_wait_holds_current_action(self):
        transform = MacroPrimitiveTransform(action_dim=3, macro_steps=2)
        td = TensorDict(
            {"action": TargetMacroAction.wait(action_dim=3, steps=2, batch_size=[1])},
            batch_size=[1],
        )
        action = transform.inv(td)["action"]
        torch.testing.assert_close(action, torch.zeros(1, 2, 3))

    def test_nested_action_key(self):
        transform = MacroPrimitiveTransform(
            action_key=("agent", "action"), action_dim=3, macro_steps=2
        )
        target = torch.ones(1, 3)
        td = TensorDict(
            {("agent", "action"): TargetMacroAction.move(target, steps=2)},
            batch_size=[1],
        )
        action = transform.inv(td)[("agent", "action")]
        assert action.shape == torch.Size([1, 2, 3])
        torch.testing.assert_close(action[:, -1], target)

    def test_plain_tensordict_action_schema(self):
        transform = MacroPrimitiveTransform(action_dim=3, macro_steps=2)
        td = TensorDict(
            {
                "action": TensorDict(
                    {
                        "mode": torch.tensor([[int(MacroPrimitive.MOVE)]]),
                        "target": torch.tensor([[1.0, 2.0, 3.0]]),
                        "steps": torch.tensor([[3]]),
                    },
                    batch_size=[1],
                )
            },
            batch_size=[1],
        )
        action = transform.inv(td)["action"]
        assert action.shape == torch.Size([1, 3, 3])
        torch.testing.assert_close(action[:, -1], torch.tensor([[1.0, 2.0, 3.0]]))

    def test_transform_input_spec_exposes_target(self):
        transform = MacroPrimitiveTransform(action_dim=5, macro_steps=2)
        output_spec = transform.transform_input_spec(Composite(shape=(1,)))
        spec = output_spec["full_action_spec"]
        assert ("action", "mode") in spec.keys(True, True)
        assert ("action", "target") in spec.keys(True, True)
        assert spec["action", "target"].shape == torch.Size([1, 5])
        assert ("action", "target") in spec.rand().keys(True, True)
        # ``mode`` must sample the full primitive enum (regression guard against
        # integer Bounded specs sampling high-exclusively).
        modes = {int(spec["action", "mode"].rand().reshape(-1)[0]) for _ in range(200)}
        assert modes == {int(MacroPrimitive.WAIT), int(MacroPrimitive.MOVE)}

    def test_missing_action_raises(self):
        transform = MacroPrimitiveTransform(action_dim=3, macro_steps=2)
        with pytest.raises(RuntimeError, match="no action"):
            transform.inv(TensorDict(batch_size=[1]))

    def test_humanoid_macro_action_uses_generic_transform(self):
        transform = MacroPrimitiveTransform(action_dim=4, macro_steps=2)
        target = torch.ones(1, 4)
        td = TensorDict(
            {
                "action": HumanoidMacroAction.reach_control(
                    target, steps=3, settle_steps=1
                )
            },
            batch_size=[1],
        )
        action = transform.inv(td)["action"]
        assert action.shape == torch.Size([1, 4, 4])
        torch.testing.assert_close(action[:, 2], target)
        torch.testing.assert_close(action[:, 3], target)

    # ------------------------------------------------------------------ #
    # UR-style preset
    # ------------------------------------------------------------------ #
    @staticmethod
    def _ik_solver():
        def solver(target_pose, start_action):
            out = start_action.clone()
            out[..., :3] = target_pose[..., :3]
            return out

        return solver

    def test_urscript_primitive_enum(self):
        assert int(URScriptPrimitive.MOVEL) == 2
        assert str(URScriptPrimitive.OPEN_GRIPPER) == "open_gripper"

    def test_reach_joints_expands(self):
        transform = URScriptPrimitiveTransform(macro_steps=4)
        td = TensorDict(
            {
                "action": RobotMacroAction.reach_joints(
                    joints=torch.ones(1, 6), steps=4
                ),
                "robot_qpos": torch.zeros(1, 6),
                "gripper_qpos": torch.full((1, 2), 7.0),
            },
            batch_size=[1],
        )
        action = transform.inv(td)["action"]
        assert action.shape == torch.Size([1, 4, 7])
        torch.testing.assert_close(action[:, -1, :6], torch.ones(1, 6))
        # gripper "keep" holds the observed gripper joint
        torch.testing.assert_close(action[:, -1, -1:], torch.full((1, 1), 7.0))

    def test_reach_pose_uses_cartesian_solver(self):
        transform = URScriptPrimitiveTransform(
            macro_steps=1, cartesian_solver=self._ik_solver()
        )
        td = TensorDict(
            {
                "action": RobotMacroAction.reach_pose(
                    position=torch.tensor([[1.0, 2.0, 3.0]]),
                    quaternion=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                    gripper="closed",
                    steps=3,
                    settle_steps=2,
                ),
                "robot_qpos": torch.zeros(1, 6),
                "gripper_qpos": torch.zeros(1, 2),
            },
            batch_size=[1],
        )
        action = transform.inv(td)["action"]
        assert action.shape == torch.Size([1, 5, 7])
        torch.testing.assert_close(action[:, 2, :3], torch.tensor([[1.0, 2.0, 3.0]]))
        torch.testing.assert_close(action[:, -1, -1:], torch.tensor([[255.0]]))

    def test_reach_pose_closed_holds_gripper_command(self):
        transform = URScriptPrimitiveTransform(
            macro_steps=4,
            cartesian_solver=self._ik_solver(),
            close_gripper_ctrl=200.0,
        )
        td = TensorDict(
            {
                "action": RobotMacroAction.reach_pose(
                    position=torch.zeros(1, 3),
                    gripper="closed",
                    gripper_command=154.0,
                    steps=4,
                ),
                "robot_qpos": torch.zeros(1, 6),
                "gripper_qpos": torch.full((1, 8), 0.62),
            },
            batch_size=[1],
        )
        action = transform.inv(td)["action"]
        torch.testing.assert_close(action[..., -1], torch.full((1, 4), 154.0))

    @staticmethod
    def _recording_ik_solver(calls):
        def solver(
            target_pose,
            start_action,
            *,
            orientation_mask=None,
            waypoints=None,
        ):
            calls.append(
                {
                    "target_pose": target_pose,
                    "orientation_mask": orientation_mask,
                    "waypoints": waypoints,
                }
            )
            if waypoints is not None:
                out = (
                    start_action.unsqueeze(-2)
                    .expand(
                        start_action.shape[:-1] + (waypoints, start_action.shape[-1])
                    )
                    .clone()
                )
                out[..., :6] = torch.arange(1, waypoints + 1, dtype=out.dtype).reshape(
                    (1,) * (start_action.ndim - 1) + (waypoints, 1)
                )
                return out
            out = start_action.clone()
            out[..., :3] = target_pose[..., :3]
            return out

        return solver

    def test_cartesian_solver_protocol(self):
        calls = []
        assert isinstance(self._ik_solver(), CartesianSolver)
        assert isinstance(self._recording_ik_solver(calls), CartesianSolver)

    def test_reach_pose_orientation_mask_passed_to_solver(self):
        calls = []
        transform = URScriptPrimitiveTransform(
            macro_steps=2, cartesian_solver=self._recording_ik_solver(calls)
        )
        td = TensorDict(
            {
                "action": RobotMacroAction.reach_pose(
                    position=torch.tensor([[1.0, 2.0, 3.0]]),
                    quaternion=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                    orientation_mask=(1.0, 1.0, 0.0),
                    steps=2,
                ),
                "robot_qpos": torch.zeros(1, 6),
                "gripper_qpos": torch.zeros(1, 2),
            },
            batch_size=[1],
        )
        transform.inv(td)
        assert len(calls) == 1
        torch.testing.assert_close(
            calls[0]["orientation_mask"], torch.tensor([[1.0, 1.0, 0.0]])
        )
        torch.testing.assert_close(
            calls[0]["target_pose"][..., 3:],
            torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        )
        assert calls[0]["waypoints"] is None

    def test_reach_pose_without_mask_passes_none(self):
        calls = []
        transform = URScriptPrimitiveTransform(
            macro_steps=2, cartesian_solver=self._recording_ik_solver(calls)
        )
        td = TensorDict(
            {
                "action": RobotMacroAction.reach_pose(
                    position=torch.tensor([[1.0, 2.0, 3.0]]), steps=2
                ),
                "robot_qpos": torch.zeros(1, 6),
                "gripper_qpos": torch.zeros(1, 2),
            },
            batch_size=[1],
        )
        transform.inv(td)
        assert calls[0]["orientation_mask"] is None
        torch.testing.assert_close(calls[0]["target_pose"][..., 3:], torch.zeros(1, 4))

    @pytest.mark.parametrize(
        ("reach_pose_kwargs", "match"),
        [
            ({"orientation_mask": (1.0, 1.0, 0.0)}, "orientation_mask"),
            ({"path": "cartesian"}, "path='cartesian'"),
        ],
    )
    def test_reach_pose_constraint_without_solver_raises(
        self, reach_pose_kwargs, match
    ):
        transform = URScriptPrimitiveTransform(macro_steps=2)
        td = TensorDict(
            {
                "action": RobotMacroAction.reach_pose(
                    position=torch.tensor([[1.0, 2.0, 3.0]]),
                    steps=2,
                    **reach_pose_kwargs,
                ),
                "robot_qpos": torch.zeros(1, 6),
                "gripper_qpos": torch.zeros(1, 2),
            },
            batch_size=[1],
        )
        with pytest.raises(TypeError, match=match):
            transform.inv(td)

    def test_reach_pose_orientation_mask_legacy_solver_raises(self):
        transform = URScriptPrimitiveTransform(
            macro_steps=2, cartesian_solver=self._ik_solver()
        )
        td = TensorDict(
            {
                "action": RobotMacroAction.reach_pose(
                    position=torch.tensor([[1.0, 2.0, 3.0]]),
                    quaternion=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                    orientation_mask=(1.0, 1.0, 0.0),
                    steps=2,
                ),
                "robot_qpos": torch.zeros(1, 6),
                "gripper_qpos": torch.zeros(1, 2),
            },
            batch_size=[1],
        )
        with pytest.raises(TypeError, match="orientation_mask"):
            transform.inv(td)

    def test_reach_pose_cartesian_path_uses_waypoints(self):
        calls = []
        transform = URScriptPrimitiveTransform(
            macro_steps=3, cartesian_solver=self._recording_ik_solver(calls)
        )
        td = TensorDict(
            {
                "action": RobotMacroAction.reach_pose(
                    position=torch.tensor([[1.0, 2.0, 3.0]]),
                    path="cartesian",
                    gripper="closed",
                    steps=3,
                    settle_steps=2,
                ),
                "robot_qpos": torch.zeros(1, 6),
                "gripper_qpos": torch.zeros(1, 2),
            },
            batch_size=[1],
        )
        action = transform.inv(td)["action"]
        assert action.shape == torch.Size([1, 5, 7])
        # the endpoint solve plus the per-waypoint solve
        assert [call["waypoints"] for call in calls] == [None, 3]
        # arm columns follow the solver-provided waypoints, and the settle
        # segment holds the final waypoint
        torch.testing.assert_close(
            action[0, :, 0], torch.tensor([1.0, 2.0, 3.0, 3.0, 3.0])
        )
        # the gripper column still follows the interpolated gripper command
        torch.testing.assert_close(action[0, -1, -1], torch.tensor(255.0))

    def test_reach_pose_cartesian_path_legacy_solver_raises(self):
        transform = URScriptPrimitiveTransform(
            macro_steps=2, cartesian_solver=self._ik_solver()
        )
        td = TensorDict(
            {
                "action": RobotMacroAction.reach_pose(
                    position=torch.tensor([[1.0, 2.0, 3.0]]),
                    path="cartesian",
                    steps=2,
                ),
                "robot_qpos": torch.zeros(1, 6),
                "gripper_qpos": torch.zeros(1, 2),
            },
            batch_size=[1],
        )
        with pytest.raises(TypeError, match="waypoints"):
            transform.inv(td)

    def test_reach_pose_invalid_path_raises(self):
        with pytest.raises(ValueError, match="path must be"):
            RobotMacroAction.reach_pose(position=torch.zeros(1, 3), path="linear")

    def test_reach_pose_cartesian_path_nested_action_key(self):
        calls = []
        transform = URScriptPrimitiveTransform(
            action_key=("agent", "action"),
            macro_steps=2,
            cartesian_solver=self._recording_ik_solver(calls),
        )
        td = TensorDict(
            {
                ("agent", "action"): RobotMacroAction.reach_pose(
                    position=torch.tensor([[1.0, 2.0, 3.0]]),
                    orientation_mask=(0.0, 1.0, 1.0),
                    path="cartesian",
                    steps=2,
                ),
                "robot_qpos": torch.zeros(1, 6),
                "gripper_qpos": torch.zeros(1, 2),
            },
            batch_size=[1],
        )
        action = transform.inv(td)[("agent", "action")]
        assert action.shape == torch.Size([1, 2, 7])
        assert calls[-1]["waypoints"] == 2
        torch.testing.assert_close(
            calls[-1]["orientation_mask"], torch.tensor([[0.0, 1.0, 1.0]])
        )
        torch.testing.assert_close(action[0, :, 0], torch.tensor([1.0, 2.0]))

    def test_close_gripper_keeps_arm(self):
        transform = URScriptPrimitiveTransform(macro_steps=4)
        robot_qpos = torch.arange(6, dtype=torch.float32).view(1, 6)
        td = TensorDict(
            {
                "action": RobotMacroAction.close_gripper(steps=4),
                "robot_qpos": robot_qpos,
                "gripper_qpos": torch.zeros(1, 2),
            },
            batch_size=[1],
        )
        action = transform.inv(td)["action"]
        torch.testing.assert_close(action[:, -1, :6], robot_qpos)
        torch.testing.assert_close(action[:, -1, -1:], torch.full((1, 1), 255.0))

    def test_close_gripper_command_override(self):
        transform = URScriptPrimitiveTransform(macro_steps=4)
        robot_qpos = torch.arange(6, dtype=torch.float32).view(1, 6)
        td = TensorDict(
            {
                "action": RobotMacroAction.close_gripper(command=154.0, steps=4),
                "robot_qpos": robot_qpos,
                "gripper_qpos": torch.zeros(1, 2),
            },
            batch_size=[1],
        )
        action = transform.inv(td)["action"]
        torch.testing.assert_close(action[:, -1, :6], robot_qpos)
        torch.testing.assert_close(action[:, -1, -1:], torch.full((1, 1), 154.0))

    def test_reset_uses_parent_home_qpos(self):
        class FakeParent:
            robot_home_qpos = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)

        class FakeTransform(URScriptPrimitiveTransform):
            @property
            def parent(self):
                return FakeParent()

        transform = FakeTransform(macro_steps=2)
        td = TensorDict(
            {
                "action": RobotMacroAction.RESET,
                "robot_qpos": torch.zeros(1, 6),
                "gripper_qpos": torch.zeros(1, 2),
            },
            batch_size=[1],
        )
        action = transform.inv(td)["action"]
        torch.testing.assert_close(
            action[:, -1, :6], torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
        )
        torch.testing.assert_close(action[:, -1, -1:], torch.zeros(1, 1))

    def test_nested_action_key_ur(self):
        transform = URScriptPrimitiveTransform(
            action_key=("agent", "action"), macro_steps=3
        )
        td = TensorDict(
            {
                ("agent", "action"): RobotMacroAction.close_gripper(steps=3),
                "robot_qpos": torch.zeros(1, 6),
                "gripper_qpos": torch.zeros(1, 2),
            },
            batch_size=[1],
        )
        action = transform.inv(td)[("agent", "action")]
        assert action.shape == torch.Size([1, 3, 7])
        assert action[0, -1, -1] == 255.0
        assert (action[0, :, -1].diff() > 0).all()

    def test_execute_returns_multi_action_compose(self):
        transform = URScriptPrimitiveTransform(macro_steps=2, execute=True)
        assert isinstance(transform, Compose)
        assert isinstance(transform[0], MultiAction)
        assert isinstance(transform[1], URScriptPrimitiveTransform)

    def test_low_level_action(self):
        transform = URScriptPrimitiveTransform(macro_steps=2)
        action = transform.low_level_action(torch.zeros(2, 6), gripper=0.5)
        assert action.shape == torch.Size([2, 7])
        assert (action[..., -1] == 0.5).all()

    # ------------------------------------------------------------------ #
    # Satellite preset
    # ------------------------------------------------------------------ #
    @staticmethod
    def _satellite_td(action):
        target = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        return TensorDict(
            {
                "action": action,
                "bus_quat": target.clone(),
                "bus_omega": torch.zeros(1, 3),
                "gimbal_angles": torch.cat([torch.zeros(1, 4), torch.ones(1, 4)], -1),
            },
            batch_size=[1],
        )

    def test_satellite_macro_action_identity_target_is_zero(self):
        transform = SatelliteAttitudeTransform(num_cmgs=4, macro_steps=2)
        target = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        td = self._satellite_td(
            SatelliteMacroAction.slew_attitude(target, steps=2, settle_steps=0)
        )
        action = transform.inv(td)["action"]
        assert action.shape == torch.Size([1, 2, 4])
        torch.testing.assert_close(action, torch.zeros_like(action))

    def test_satellite_wait_mode_holds(self):
        # A non-identity target normally produces a non-zero gimbal command, but
        # an action carrying mode=WAIT must hold (zero command).
        transform = SatelliteAttitudeTransform(
            num_cmgs=4, macro_steps=2, settle_steps=0
        )
        target = torch.tensor([[0.70710678, 0.0, 0.0, 0.70710678]])
        move = transform.inv(self._satellite_td(target.clone()))["action"]
        assert move.abs().sum() > 0  # MOVE actually steers
        wait_action = TensorDict(
            {
                "mode": torch.tensor([[int(MacroPrimitive.WAIT)]]),
                "target": target.clone(),
            },
            batch_size=[1],
        )
        held = transform.inv(self._satellite_td(wait_action))["action"]
        torch.testing.assert_close(held, torch.zeros_like(held))

    def test_satellite_accepts_raw_tensor_action(self):
        transform = SatelliteAttitudeTransform(
            num_cmgs=4, macro_steps=2, settle_steps=0
        )
        td = self._satellite_td(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
        action = transform.inv(td)["action"]
        assert action.shape == torch.Size([1, 2, 4])
        torch.testing.assert_close(action, torch.zeros_like(action))

    def test_satellite_accepts_nested_target_action(self):
        transform = SatelliteAttitudeTransform(
            num_cmgs=4, macro_steps=2, settle_steps=0
        )
        td = self._satellite_td(
            TensorDict({"target": torch.tensor([[1.0, 0.0, 0.0, 0.0]])}, batch_size=[1])
        )
        action = transform.inv(td)["action"]
        assert action.shape == torch.Size([1, 2, 4])
        torch.testing.assert_close(action, torch.zeros_like(action))

    def test_satellite_exposes_target_action_spec(self):
        transform = SatelliteAttitudeTransform(num_cmgs=4)
        input_spec = Composite(
            full_action_spec=Composite(
                action=Bounded(low=-1.0, high=1.0, shape=(1, 4), dtype=torch.float32),
                shape=(1,),
            ),
            full_observation_spec=Composite(
                bus_quat=Unbounded(shape=(1, 4), dtype=torch.float64),
                shape=(1,),
            ),
            shape=(1,),
        )
        output_spec = transform.transform_input_spec(input_spec)
        action_spec = output_spec["full_action_spec"]
        assert ("action", "target") in action_spec.keys(True, True)
        assert action_spec["action", "target"].shape == torch.Size([1, 4])
        assert action_spec["action", "target"].dtype is torch.float64
        assert ("action", "target") in action_spec.rand().keys(True, True)


class _ControllerTestEnv(EnvBase):
    """Stateless dynamics make masked execution independently observable."""

    def __init__(self, group_key=None, batch_size=(), locked=True, action_key="action"):
        super().__init__(batch_size=batch_size)
        self._batch_locked = locked
        self.group_key = group_key
        self.action_path = action_key
        self.group_shape = self.batch_size + ((3,) if group_key is not None else ())
        observations = Composite(
            observation=Unbounded((*self.group_shape, 1)),
            fallen=Categorical(2, shape=(*self.group_shape, 1), dtype=torch.bool),
            shape=self.group_shape,
        )
        actions = Composite(
            {action_key: Unbounded((*self.group_shape, 1))}, shape=self.group_shape
        )
        rewards = Composite(
            reward=Unbounded((*self.group_shape, 1)), shape=self.group_shape
        )
        if group_key is not None:
            observations = Composite({group_key: observations}, shape=self.batch_size)
            actions = Composite({group_key: actions}, shape=self.batch_size)
            rewards = Composite({group_key: rewards}, shape=self.batch_size)
        observations["count"] = Unbounded((*self.batch_size, 1), dtype=torch.long)
        observations["limit"] = Unbounded((*self.batch_size, 1), dtype=torch.long)
        self.observation_spec = observations
        self.action_spec = actions
        self.reward_spec = rewards
        self.done_spec = Categorical(2, shape=(*self.batch_size, 1), dtype=torch.bool)

    def _set_seed(self, seed):
        return seed

    def _reset(self, tensordict=None, **kwargs):
        shape = self.batch_size if tensordict is None else tensordict.batch_size
        out = self.observation_spec.zero()
        if not self.batch_locked and shape:
            out = out.expand(shape).clone()
        out["limit"] = torch.full((*shape, 1), 100, dtype=torch.long)
        out["done"] = torch.zeros((*shape, 1), dtype=torch.bool)
        return out

    def _step(self, td):
        out = td.select(*self.observation_spec.keys(True, True)).clone()
        active = td.get("_step", torch.ones(td.shape, dtype=torch.bool))
        root_active = active.unsqueeze(-1)
        count = td["count"] + root_active
        group = out if self.group_key is None else out[self.group_key]
        source = td if self.group_key is None else td[self.group_key]
        mask = root_active if self.group_key is None else root_active.unsqueeze(-1)
        position = source["observation"] + torch.where(
            mask, source[self.action_path], 0
        )
        group["observation"] = position
        group["reward"] = torch.where(mask, position, 0)
        # One controller respawns on physical step two; the env stays alive.
        fallen = torch.zeros_like(position, dtype=torch.bool)
        if self.group_key is not None:
            fallen[..., 0, :] = count == 2
        group["fallen"] = fallen
        out["count"] = count
        out["done"] = count >= td["limit"]
        out["terminated"] = out["done"].clone()
        return out


class _FeedbackController(TensorDictModuleBase):
    in_keys = ["observation", "command", "memory", "is_init"]
    out_keys = ["action", ("next", "memory")]

    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(0.5))

    def make_tensordict_primer(self):
        return TensorDictPrimer(memory=Unbounded((1,)), default_value=0)

    def forward(self, td):
        memory = torch.where(td["is_init"], 0, td["memory"])
        td["action"] = self.gain * (td["command"] - td["observation"]) + 0.01 * memory
        td["next", "memory"] = memory + 1
        return td


class TestClosedLoopMultiAction:
    def test_opt_in_low_level_gradients(self):
        policy = _FeedbackController()
        env = ClosedLoopMultiAction.from_env(
            _ControllerTestEnv(),
            LowLevelController(policy, Composite(command=Bounded(-1, 1, shape=(1,)))),
            steps=3,
            no_grad=False,
        )
        td = env.reset().set("command", torch.ones(1))
        env.step(td)["next", "reward"].sum().backward()
        assert policy.gain.grad is not None and policy.gain.grad.abs() > 0
        env.close()

    @pytest.mark.parametrize("shared_initializer", [False, True])
    def test_callable_defaults_reset_only_selected_controller(self, shared_initializer):
        class Policy(_FeedbackController):
            @staticmethod
            def defaults(*, reset):
                count = int(reset.sum())
                return TensorDict({"memory": torch.full((count, 1), 7.0)}, [count])

            def make_tensordict_primer(self):
                if shared_initializer:
                    return TensorDictPrimer(
                        memory=Unbounded((1,)),
                        default_value=self.defaults,
                        single_default_value=True,
                    )
                return TensorDictPrimer(
                    memory=Unbounded((1,)), default_value=partial(torch.full, (1,), 7.0)
                )

        env = ClosedLoopMultiAction.from_env(
            _ControllerTestEnv("agents", batch_size=(2,)),
            LowLevelController(
                Policy(),
                Composite(command=Bounded(-1, 1, shape=(1,))),
                group_key="agents",
                reset_key="fallen",
            ),
            steps=2,
        )
        td = env.reset()
        assert (td["agents", "controller", "memory"] == 7).all()
        td.update(env.full_action_spec.one())
        next_td = env.step(td)["next"]
        assert (next_td["agents", "controller", "memory"][:, 0] == 7).all()
        assert next_td["agents", "controller", "is_init"][:, 0].all()
        assert (next_td["agents", "controller", "memory"][:, 1:] == 2).all()
        assert not next_td["agents", "controller", "is_init"][:, 1:].any()
        env.close()

    def test_plain_controller_preserves_unrelated_actions(self):
        base = _ControllerTestEnv()
        actions = base.full_action_spec.clone()
        actions["unrelated"] = Bounded(0, 1, shape=(1,))
        base.action_spec = actions
        policy = TensorDictModule(
            nn.Identity(), in_keys=["command"], out_keys=["action"]
        )
        env = ClosedLoopMultiAction.from_env(
            base,
            policy,
            steps=2,
            decision_spec=Composite(
                command=Bounded(0, 1, shape=(1,)), unrelated=Bounded(0, 1, shape=(1,))
            ),
        )
        td = (
            env.reset()
            .set("command", torch.ones(1))
            .set("unrelated", torch.full((1,), 0.2))
        )
        transition = env.step(td)
        torch.testing.assert_close(
            transition["next", "observation"], torch.tensor([2.0])
        )
        torch.testing.assert_close(transition["unrelated"], torch.tensor([0.2]))
        env.close()

    @pytest.mark.parametrize("group_key", [None, "agents"])
    def test_stacked_observations_keep_live_state(self, group_key):
        controller = LowLevelController(
            _FeedbackController(),
            Composite(command=Bounded(-1, 1, shape=(1,))),
            group_key=group_key,
        )
        env = ClosedLoopMultiAction.from_env(
            _ControllerTestEnv(group_key), controller, steps=3, stack_observations=True
        )
        check_env_specs(env)
        td = env.reset()
        for decision in range(2):
            td.update(env.full_action_spec.one())
            transition = env.step(td)
            group = (
                transition["next"]
                if group_key is None
                else transition["next", group_key]
            )
            assert group["observation"].shape[-2:] == (3, 1)
            assert (group["controller", "memory"] == 3 * (decision + 1)).all()
            td = env.step_mdp(transition)
        env.close()

    def test_inverse_next_precedes_primer_and_outer_fallback(self):
        class AdvanceState(Transform):
            def _inv_call(self, td):
                td["next", "hidden"] = td["hidden"] + 1
                td["next", "count"] = torch.full_like(td["count"], 999)
                return td

        env = TransformedEnv(
            _ControllerTestEnv(),
            Compose(
                TensorDictPrimer(hidden=Unbounded((1,)), default_value=4),
                AdvanceState(),
            ),
        )
        td = env.reset().set("action", torch.ones(1))
        td["next", "hidden"] = torch.tensor([-20.0])
        result = env.step(td)
        torch.testing.assert_close(result["next", "hidden"], torch.tensor([5.0]))
        torch.testing.assert_close(result["hidden"], torch.tensor([4.0]))
        assert result["next", "count"].item() == 1
        env.close()

    @pytest.mark.parametrize("compile_controller", [False, True])
    def test_gru_nested_layout_across_decisions(self, compile_controller):
        torch.manual_seed(0)
        gru = GRUModule(
            input_size=2,
            hidden_size=4,
            num_layers=2,
            in_keys=["observation", ("rnn", "hidden"), "is_init"],
            out_keys=["features", ("next", "rnn", "hidden")],
        )
        head = nn.Linear(4, 1)
        policy = TensorDictSequential(
            gru,
            TensorDictModule(
                head, in_keys=["features"], out_keys=[("motor", "output")]
            ),
        )
        adapter = CatTensors(
            in_keys=["observation", ("decision", "target")],
            out_key="observation",
            sort=False,
        )
        controller = LowLevelController(
            policy,
            Composite({("decision", "target"): Bounded(-1, 1, shape=(1,))}),
            adapter=adapter,
            group_key=("team", "players"),
            state_key=("low", "state"),
            policy_action_key=("motor", "output"),
            action_key=("motor", "action"),
        )
        env = ClosedLoopMultiAction.from_env(
            _ControllerTestEnv(
                ("team", "players"), batch_size=(2,), action_key=("motor", "action")
            ),
            controller,
            steps=3,
        )
        check_env_specs(env)
        # Discovery through an enclosing sequence must not install raw RNN keys.
        discovered = get_primers_from_module(TensorDictSequential(controller))
        prepared = TransformedEnv(
            _ControllerTestEnv(("team", "players"), batch_size=(2,)), discovered
        ).reset()
        assert ("rnn", "hidden") not in prepared.keys(True, True)
        assert prepared["team", "players", "low", "state", "rnn", "hidden"].shape == (
            2,
            3,
            2,
            4,
        )
        if compile_controller:
            # The existing GRU wrapper has Python context managers that break
            # graphs. Verify compilation without requiring it to be one graph.
            controller.compile(backend="eager")
        td = env.reset()
        reference = TensorDict(
            {
                "observation": torch.zeros(6, 2),
                ("rnn", "hidden"): torch.zeros(6, 2, 4),
                "is_init": torch.ones(6, 1, dtype=torch.bool),
            },
            [6],
        )
        position = torch.zeros(6, 1)
        with torch.no_grad():
            for decision in (0.8, -0.4):
                td["team", "players", "decision", "target"] = torch.full(
                    (2, 3, 1), decision
                )
                transition = env.step(td)
                for _ in range(3):
                    reference["observation"] = torch.cat(
                        (position, torch.full_like(position, decision)), -1
                    )
                    reference = policy(reference)
                    position = position + reference["motor", "output"]
                    reference["rnn", "hidden"] = reference["next", "rnn", "hidden"]
                    reference["is_init"] = torch.zeros(6, 1, dtype=torch.bool)
                td = env.step_mdp(transition)
                torch.testing.assert_close(
                    td["team", "players", "observation"], position.reshape(2, 3, 1)
                )
                torch.testing.assert_close(
                    td["team", "players", "low", "state", "rnn", "hidden"],
                    reference["rnn", "hidden"].reshape(2, 3, 2, 4),
                )
        env.close()

    def test_ppo_only_updates_high_level_policy(self):
        torch.manual_seed(0)
        low = _FeedbackController()
        env = ClosedLoopMultiAction.from_env(
            _ControllerTestEnv("agents", batch_size=(2,)),
            LowLevelController(
                low, Composite(command=Bounded(-1, 1, shape=(1,))), group_key="agents"
            ),
            steps=3,
        )
        actor = ProbabilisticActor(
            TensorDictModule(
                nn.Sequential(nn.Linear(1, 2), NormalParamExtractor()),
                in_keys=[("agents", "observation")],
                out_keys=[("agents", "loc"), ("agents", "scale")],
            ),
            in_keys={"loc": ("agents", "loc"), "scale": ("agents", "scale")},
            out_keys=[("agents", "command")],
            distribution_class=TanhNormal,
            spec=env.full_action_spec_unbatched,
            return_log_prob=True,
        )
        critic = TensorDictModule(
            nn.Linear(1, 1),
            in_keys=[("agents", "observation")],
            out_keys=[("agents", "state_value")],
        )
        loss = ClipPPOLoss(actor, critic, normalize_advantage=False, entropy_coeff=0.01)
        loss.set_keys(
            action=("agents", "command"),
            reward=("agents", "reward"),
            value=("agents", "state_value"),
            done=("agents", "done"),
            terminated=("agents", "terminated"),
        )
        loss.make_value_estimator(ValueEstimators.GAE, gamma=0.99, lmbda=0.95)
        optimizer = torch.optim.Adam(loss.parameters(), lr=1e-2)
        high_before = [p.detach().clone() for p in actor.parameters()]
        low_before = low.gain.detach().clone()
        collector = Collector(env, actor, frames_per_batch=16, total_frames=16)
        try:
            batch = next(iter(collector))
            assert ("agents", "controller", "memory") in batch.keys(True, True)
            assert ("next", "agents", "controller", "memory") in batch.keys(True, True)
            reward = batch["next", "agents", "reward"]
            for key in ("done", "terminated"):
                batch["next", "agents", key] = (
                    batch["next", key].unsqueeze(-1).expand_as(reward)
                )
            with torch.no_grad():
                loss.value_estimator(
                    batch,
                    params=loss.critic_network_params,
                    target_params=loss.target_critic_network_params,
                )
            losses = loss(batch.reshape(-1))
            objective = (
                losses["loss_objective"]
                + losses["loss_critic"]
                + losses["loss_entropy"]
            )
            optimizer.zero_grad()
            objective.backward()
            optimizer.step()
            assert any(
                not torch.equal(before, after)
                for before, after in zip(high_before, actor.parameters())
            )
            torch.testing.assert_close(low.gain, low_before)
            assert low.gain.grad is None
        finally:
            collector.shutdown()

    @pytest.mark.parametrize("steps", [1, 3])
    @pytest.mark.parametrize("group_key", [None, ("team", "players")])
    def test_feedback_and_state(self, steps, group_key):
        policy = _FeedbackController()
        controller = LowLevelController(
            policy,
            Composite(command=Bounded(-1, 1, shape=(1,))),
            group_key=group_key,
            reset_key="fallen" if group_key else None,
        )
        if steps > 1:
            torch._dynamo.reset()
            controller.compile(backend="eager", fullgraph=True)
        env = ClosedLoopMultiAction.from_env(
            _ControllerTestEnv(group_key), controller, steps=steps
        )
        check_env_specs(env)
        td = env.reset()
        group = td if group_key is None else td[group_key]
        group["command"] = torch.ones_like(group["observation"])
        group["high_log_prob"] = torch.full_like(group["observation"], -0.7)
        before = td.clone()
        transition = env.step(td)
        next_td = env.step_mdp(transition)
        next_group = next_td if group_key is None else next_td[group_key]
        expected = 0.5 if steps == 1 else 0.9
        expected_reward = 0.5 if steps == 1 else 2.16
        if group_key is None:
            torch.testing.assert_close(
                next_group["observation"], torch.full((1,), expected)
            )
            torch.testing.assert_close(
                transition["next", "reward"], torch.full((1,), expected_reward)
            )
            assert next_group["controller", "memory"].item() == steps
        else:
            torch.testing.assert_close(
                next_group["observation"][1:], torch.full((2, 1), expected)
            )
            assert (next_group["controller", "memory"][1:] == steps).all()
            assert next_group["controller", "memory"][0].item() == 1
        root_group = transition if group_key is None else transition[group_key]
        original_group = before if group_key is None else before[group_key]
        torch.testing.assert_close(
            root_group["observation"], original_group["observation"]
        )
        torch.testing.assert_close(root_group["command"], original_group["command"])
        torch.testing.assert_close(
            root_group["high_log_prob"], original_group["high_log_prob"]
        )
        assert next_td["count"].item() == steps
        assert not next_group["controller", "memory"].requires_grad
        env.close()

    @pytest.mark.parametrize("mode", ["sum", "mean", "last", "stack"])
    @pytest.mark.parametrize("locked", [True, False])
    def test_partial_termination_rewards(self, mode, locked):
        controller = LowLevelController(
            _FeedbackController(), Composite(command=Bounded(-1, 1, shape=(1,)))
        )
        base = _ControllerTestEnv(batch_size=(3,) if locked else (), locked=locked)
        env = ClosedLoopMultiAction.from_env(
            base, controller, steps=3, reward_aggregation=mode
        )
        td = env.reset()
        if not locked:
            td = td.expand(3).clone()
        # Two live rows expose mask/destination aliasing in indexed writes.
        td["limit"] = torch.tensor([[1], [3], [3]])
        td["command"] = torch.ones(3, 1)
        result = env.step(td)["next"]
        torch.testing.assert_close(result["count"], torch.tensor([[1], [3], [3]]))
        torch.testing.assert_close(
            result["controller", "memory"], torch.tensor([[1.0], [3.0], [3.0]])
        )
        expected = {
            "sum": [0.5, 2.16, 2.16],
            "mean": [0.5, 0.72, 0.72],
            "last": [0.5, 0.9, 0.9],
        }
        if mode == "stack":
            torch.testing.assert_close(
                result["reward"],
                torch.tensor(
                    [
                        [[0.5], [0.0], [0.0]],
                        [[0.5], [0.76], [0.9]],
                        [[0.5], [0.76], [0.9]],
                    ]
                ),
            )
        else:
            torch.testing.assert_close(
                result["reward"], torch.tensor(expected[mode]).unsqueeze(-1)
            )
        assert result["done"].all()
        reset_input = env.step_mdp(td).set(
            "_reset", torch.tensor([[True], [False], [False]])
        )
        reset = env.reset(reset_input)
        torch.testing.assert_close(
            reset["controller", "memory"], torch.tensor([[0.0], [3.0], [3.0]])
        )
        env.close()


class TestMultiAction(TransformBase):
    @pytest.mark.parametrize("bwad", [False, True])
    def test_single_trans_env_check(self, bwad):
        base_env = CountingEnv(max_steps=10)
        env = TransformedEnv(
            base_env,
            Compose(
                StepCounter(step_count_key="before_count"),
                MultiAction(),
                StepCounter(step_count_key="after_count"),
            ),
        )
        env.check_env_specs()

        def policy(td):
            # 3 action per step
            td["action"] = torch.ones(3, 1)
            return td

        r = env.rollout(10, policy)
        assert r["action"].shape == (4, 3, 1)
        assert r["next", "done"].any()
        assert r["next", "done"][-1].all()
        assert (r["observation"][0] == 0).all()
        assert (r["next", "observation"][0] == 3).all()
        assert (r["next", "observation"][-1] == 11).all()
        # Check that before_count is incremented but not after_count
        assert r["before_count"].max() == 9
        assert r["after_count"].max() == 3

    def _batched_trans_env_check(self, cls, bwad, within):
        if within:

            def make_env(i):
                base_env = CountingEnv(max_steps=i)
                env = TransformedEnv(
                    base_env,
                    Compose(
                        StepCounter(step_count_key="before_count"),
                        MultiAction(),
                        StepCounter(step_count_key="after_count"),
                    ),
                )
                return env

            env = cls(2, [partial(make_env, i=10), partial(make_env, i=20)])
        else:
            base_env = cls(
                2,
                [
                    partial(CountingEnv, max_steps=10),
                    partial(CountingEnv, max_steps=20),
                ],
            )
            env = TransformedEnv(
                base_env,
                Compose(
                    StepCounter(step_count_key="before_count"),
                    MultiAction(),
                    StepCounter(step_count_key="after_count"),
                ),
            )

        try:
            env.check_env_specs()

            def policy(td):
                # 3 action per step
                td["action"] = torch.ones(2, 3, 1)
                return td

            r = env.rollout(10, policy, break_when_any_done=bwad)
            # r0
            r0 = r[0]
            if bwad:
                assert r["action"].shape == (2, 4, 3, 1)
            else:
                assert r["action"].shape == (2, 10, 3, 1)
            assert r0["next", "done"].any()
            if bwad:
                assert r0["next", "done"][-1].all()
            else:
                assert r0["next", "done"].sum() == 2

            assert (r0["observation"][0] == 0).all()
            assert (r0["next", "observation"][0] == 3).all()
            if bwad:
                assert (r0["next", "observation"][-1] == 11).all()
            else:
                assert (r0["next", "observation"][-1] == 6).all(), r0[
                    "next", "observation"
                ]
            # Check that before_count is incremented but not after_count
            assert r0["before_count"].max() == 9
            assert r0["after_count"].max() == 3
            # r1
            r1 = r[1]
            if bwad:
                assert not r1["next", "done"].any()
            else:
                assert r1["next", "done"].any()
                assert r1["next", "done"].sum() == 1
            assert (r1["observation"][0] == 0).all()
            assert (r1["next", "observation"][0] == 3).all()
            if bwad:
                # r0 cannot go above 11 but r1 can - so we see a 12 because one more step was done
                assert (r1["next", "observation"][-1] == 12).all()
            else:
                assert (r1["next", "observation"][-1] == 9).all()
            # Check that before_count is incremented but not after_count
            if bwad:
                assert r1["before_count"].max() == 9
                assert r1["after_count"].max() == 3
            else:
                assert r1["before_count"].max() == 18
                assert r1["after_count"].max() == 6
        finally:
            env.close(raise_if_closed=False)

    @pytest.mark.parametrize("bwad", [False, True])
    def test_serial_trans_env_check(self, bwad):
        self._batched_trans_env_check(SerialEnv, bwad, within=True)

    @pytest.mark.parametrize("bwad", [False, True])
    def test_parallel_trans_env_check(self, bwad):
        self._batched_trans_env_check(
            partial(ParallelEnv, mp_start_method=mp_ctx), bwad, within=True
        )

    @pytest.mark.parametrize("bwad", [False, True])
    def test_trans_serial_env_check(self, bwad):
        self._batched_trans_env_check(SerialEnv, bwad, within=False)

    @pytest.mark.parametrize("bwad", [True, False])
    @pytest.mark.parametrize("buffers", [True, False])
    def test_trans_parallel_env_check(self, bwad, buffers):
        self._batched_trans_env_check(
            partial(ParallelEnv, use_buffers=buffers, mp_start_method=mp_ctx),
            bwad,
            within=False,
        )

    def test_transform_no_env(self):
        ...

    def test_transform_compose(self):
        ...

    @pytest.mark.parametrize("bwad", [True, False])
    def test_transform_env(self, bwad):
        # tests stateless (batch-unlocked) envs
        torch.manual_seed(0)
        env = StateLessCountingEnv()

        def policy(td):
            td["action"] = torch.ones(td.shape + (1,))
            return td

        r = env.rollout(
            10,
            tensordict=env.reset().expand(4),
            auto_reset=False,
            break_when_any_done=False,
            policy=policy,
        )
        assert (r["count"] == torch.arange(10).expand(4, 10).view(4, 10, 1)).all()
        td_reset = env.reset().expand(4).clone()
        td_reset["max_count"] = torch.arange(4, 8).view(4, 1)
        env = TransformedEnv(env, MultiAction())

        def policy(td):
            td["action"] = torch.ones(td.shape + (3,) + (1,))
            return td

        r = env.rollout(
            20,
            policy=policy,
            auto_reset=False,
            tensordict=td_reset,
            break_when_any_done=bwad,
        )

    def test_transform_model(self):
        ...

    def test_transform_rb(self):
        return

    def test_transform_inverse(self):
        return

    def test_extra_policy_outputs_ride_outer_step(self):
        # the chunk-decision data path of VLA RL recipes: extra policy
        # outputs (action tokens, behavior log-probs) written next to the
        # action chunk must survive on the outer (macro-step) transition
        h, a = 3, 2

        class ChunkPolicy(TensorDictModuleBase):
            in_keys = [("observation", "state")]
            out_keys = ["action", "action_tokens", "log_probs"]

            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, td):
                self.calls += 1
                td.set("action", torch.zeros(*td.batch_size, h, a))
                td.set("action_tokens", torch.full((*td.batch_size, h, a), self.calls))
                td.set("log_probs", torch.full((*td.batch_size,), float(self.calls)))
                return td

        env = TransformedEnv(ToyVLAEnv(action_dim=a, state_dim=2 * a), MultiAction())
        check_env_specs(env)
        rollout = env.rollout(4, ChunkPolicy())
        assert rollout["action"].shape == (4, h, a)
        assert rollout["action_tokens"].shape == (4, h, a)
        assert rollout["log_probs"].shape == (4,)
        # each outer step carries the policy outputs of the chunk decided at
        # that step
        torch.testing.assert_close(rollout["log_probs"], torch.arange(1.0, 5.0))
        assert (rollout["action_tokens"][:, 0, 0] == torch.arange(1, 5)).all()
        # one reward slot per executed base step
        assert rollout["next", "reward"].shape == (4, h, 1)

    def test_action_chunk_key(self):
        h, a = 3, 2

        class ChunkPolicy(TensorDictModuleBase):
            in_keys = [("observation", "state")]
            out_keys = [ACTION_CHUNK_KEY]

            def forward(self, td):
                chunk = torch.zeros(*td.batch_size, h, a)
                td.set(ACTION_CHUNK_KEY, chunk)
                return td

        env = TransformedEnv(
            ToyVLAEnv(action_dim=a, state_dim=2 * a),
            MultiAction.from_vla(),
        )
        check_env_specs(env)
        assert env.full_action_spec[ACTION_CHUNK_KEY].shape == torch.Size([-1, a])
        rollout = env.rollout(4, ChunkPolicy())
        assert rollout[ACTION_CHUNK_KEY].shape == (4, h, a)
        assert rollout["next", "reward"].shape == (4, h, 1)

    def test_missing_vla_chunk_key_error(self):
        env = TransformedEnv(
            ToyVLAEnv(action_dim=2, state_dim=4),
            MultiAction.from_vla(),
        )
        td = env.reset()
        with pytest.raises(KeyError, match="MultiAction.from_vla"):
            env.step(td)

    @pytest.mark.parametrize("batch_size", [(), (1,)])
    def test_token_policy_pipeline(self, batch_size):
        # token-head policy: emits only action tokens + log-probs; the
        # tokenizer transform decodes the tokens into the continuous chunk on
        # the inverse path before MultiAction unbinds and executes it. The
        # batched variant guards the spec path: the tokenizer must preserve
        # MultiAction's dynamic chunk dim on a batched env.
        h, a = 3, 2
        tok = UniformActionTokenizer(256, low=-1.0, high=1.0)

        class TokenPolicy(TensorDictModuleBase):
            in_keys = [("observation", "state")]
            out_keys = [ACTION_TOKENS_KEY, "log_probs"]

            def forward(self, td):
                target = td.get(("observation", "state"))[..., a : 2 * a]
                chunk = target.unsqueeze(-2).expand(*td.batch_size, h, a)
                td.set(ACTION_TOKENS_KEY, tok.encode(chunk))
                td.set("log_probs", torch.full((*td.batch_size,), 0.5))
                return td

        env = TransformedEnv(
            ToyVLAEnv(
                action_dim=a,
                state_dim=2 * a,
                success_steps=2 * h,
                batch_size=batch_size,
                seed=0,
            ),
            Compose(MultiAction(), ActionTokenizerTransform(tok)),
        )
        # the policy-facing action spec is the token interface with the
        # dynamic chunk dim
        token_spec = env.full_action_spec[ACTION_TOKENS_KEY]
        assert token_spec.shape == torch.Size([*batch_size, -1, a])
        assert token_spec.dtype == torch.long
        check_env_specs(env)
        rollout = env.rollout(2, TokenPolicy())
        assert rollout.batch_size == (*batch_size, 2)
        assert rollout[ACTION_TOKENS_KEY].shape == (*batch_size, 2, h, a)
        assert rollout["log_probs"].shape == (*batch_size, 2)
        # the tracking task succeeds through the decode path: 2 * h
        # in-tolerance base steps reached exactly at the 2nd chunk boundary
        assert rollout["next", "success"][..., -1, :].all()
        assert rollout["next", "done"][..., -1, :].all()
        assert not rollout["next", "done"][..., 0, :].any()

    def test_done_inside_chunk_truncates(self):
        # done fires at the 2nd of 4 base steps: the remaining steps are
        # skipped, and the reward stack holds the executed steps' rewards
        # plus a single zero-filled slot for the skipped remainder
        h, a = 4, 2
        env = TransformedEnv(
            ToyVLAEnv(action_dim=a, state_dim=2 * a, success_steps=2, seed=0),
            MultiAction(),
        )

        class OffsetOracle(TensorDictModuleBase):
            in_keys = [("observation", "state")]
            out_keys = ["action"]

            def forward(self, td):
                target = td.get(("observation", "state"))[..., a : 2 * a]
                offsets = torch.tensor([0.2, 0.1, 0.05, 0.0]).reshape(h, 1)
                chunk = (target.unsqueeze(-2) + offsets).clamp(-1.0, 1.0)
                td.set("action", chunk.expand(*td.batch_size, h, a))
                return td

        rollout = env.rollout(3, OffsetOracle())
        assert rollout.batch_size == (1,)
        assert rollout["next", "done"].all()
        assert rollout["next", "success"].all()
        reward = rollout["next", "reward"].squeeze(-1)
        assert reward.shape == (1, 3)
        # two executed in-tolerance steps, then the zero-filled skipped slot
        expected = -torch.tensor([[0.2, 0.1, 0.0]]) * (a**0.5)
        torch.testing.assert_close(reward, expected)

    def test_done_inside_chunk_reward_slots_batch_unlocked(self):
        # batch-unlocked env where done fires for a subset of envs mid-chunk:
        # the done env's trailing slot must be zero-filled (not a stale copy
        # of its last executed reward), and the in-place bookkeeping must not
        # corrupt the alive env's stacked history
        class RewardingCounter(StateLessCountingEnv):
            def _step(self, tensordict):
                out = super()._step(tensordict)
                out.set("reward", out.get("count").to(torch.float))
                return out

        env = TransformedEnv(RewardingCounter(), MultiAction())
        td = env.reset().expand(2).clone()
        td["max_count"] = torch.tensor([[2], [10]], dtype=torch.int32)
        td["action"] = torch.ones(2, 4, 1, dtype=torch.int32)
        out = env.step(td)["next"]
        reward = out["reward"].squeeze(-1)
        expected = torch.tensor([[1.0, 2.0, 0.0, 0.0], [1.0, 2.0, 3.0, 4.0]])
        torch.testing.assert_close(reward, expected)
        assert out["done"].squeeze(-1).tolist() == [True, False]

    def test_stack_rewards_false_uniform_outer_steps(self):
        # mixing full and truncated chunks makes stacked rewards ragged; with
        # stack_rewards=False the outer transition stays dense and uniform -
        # the configuration to use when the per-chunk reward is derived from
        # the outer transition (e.g. SuccessReward appended after MultiAction)
        h, a = 4, 2
        env = TransformedEnv(
            ToyVLAEnv(action_dim=a, state_dim=2 * a, success_steps=h + 1, seed=0),
            MultiAction(stack_rewards=False),
        )

        class Oracle(TensorDictModuleBase):
            in_keys = [("observation", "state")]
            out_keys = ["action"]

            def forward(self, td):
                target = td.get(("observation", "state"))[..., a : 2 * a]
                td.set("action", target.unsqueeze(-2).expand(*td.batch_size, h, a))
                return td

        rollout = env.rollout(3, Oracle())
        # first chunk executes fully (streak h), the second truncates at its
        # first base step; the outer transitions remain dense
        assert rollout.batch_size == (2,)
        assert rollout["next", "reward"].shape == (2, 1)
        assert rollout["next", "done"].squeeze(-1).tolist() == [False, True]
        assert rollout["next", "success"].squeeze(-1).tolist() == [False, True]


@pytest.mark.skipif(IS_WIN, reason="Test is flaky on Windows")
class TestConditionalSkip(TransformBase):
    def check_non_tensor_match(self, td):
        q = collections.deque()
        obs_str = td["obs_str"]
        obs = td["observation"]
        q.extend(list(zip(obs_str, obs.unbind(0))))
        next_obs_str = td["next", "obs_str"]
        next_obs = td["next", "observation"]
        q.extend(zip(next_obs_str, next_obs.unbind(0)))
        while len(q):
            o_str, o = q.popleft()
            if isinstance(o_str, list):
                q.extend(zip(o_str, o.unbind(0)))
            else:
                assert o_str == str(o), (obs, obs_str, next_obs, next_obs_str)

    class ToString(Transform):
        def _apply_transform(self, obs: torch.Tensor) -> None:
            return NonTensorData(str(obs), device=self.parent.device)

        def _reset(
            self, tensordict: TensorDictBase, tensordict_reset: TensorDictBase
        ) -> TensorDictBase:
            reset_data = self._call(tensordict_reset)
            return reset_data

        def transform_observation_spec(
            self, observation_spec: TensorSpec
        ) -> TensorSpec:
            observation_spec["obs_str"] = NonTensor(
                example_data="a string!",
                shape=observation_spec.shape,
                device=self.parent.device,
            )
            return observation_spec

    class CountinEnvWithString(TransformedEnv):
        def __init__(self, *args, **kwargs):
            base_env = CountingEnv()
            super().__init__(
                base_env,
                TestConditionalSkip.ToString(
                    in_keys=["observation"], out_keys=["obs_str"]
                ),
            )

    @pytest.mark.parametrize("bwad", [False, True])
    def test_single_trans_env_check(self, bwad):
        env = TestConditionalSkip.CountinEnvWithString()
        base_env = TransformedEnv(
            env,
            Compose(
                StepCounter(step_count_key="other_count"),
                ConditionalSkip(cond=lambda td: td["step_count"] % 2 == 1),
            ),
        )
        env = TransformedEnv(base_env, StepCounter(), auto_unwrap=False)
        env.set_seed(0)
        env.check_env_specs()
        policy = lambda td: td.set("action", torch.ones((1,)))
        r = env.rollout(10, policy, break_when_any_done=bwad)
        assert (r["step_count"] == torch.arange(10).view(10, 1)).all()
        assert (r["other_count"] == torch.arange(1, 11).view(10, 1) // 2).all()
        self.check_non_tensor_match(r)

    @pytest.mark.parametrize("bwad", [False, True])
    @pytest.mark.parametrize("device", [None])
    def test_serial_trans_env_check(self, bwad, device):
        def make_env(i):
            env = TestConditionalSkip.CountinEnvWithString()
            base_env = TransformedEnv(
                env,
                Compose(
                    StepCounter(step_count_key="other_count"),
                    ConditionalSkip(cond=lambda td, i=i: (td["step_count"] % 2 == i)),
                ),
            )
            return TransformedEnv(
                base_env,
                StepCounter(),
                auto_unwrap=False,
            )

        env = SerialEnv(
            2, [partial(make_env, i=0), partial(make_env, i=1)], device=device
        )
        env.check_env_specs()
        policy = lambda td: td.set("action", torch.ones((2, 1)))
        r = env.rollout(10, policy, break_when_any_done=bwad)
        assert (r["step_count"] == torch.arange(10).view(10, 1).expand(2, 10, 1)).all()
        assert (r["other_count"][0] == torch.arange(0, 10).view(10, 1) // 2).all()
        assert (r["other_count"][1] == torch.arange(1, 11).view(10, 1) // 2).all()
        self.check_non_tensor_match(r)

    @pytest.mark.parametrize("bwad", [False, True])
    @pytest.mark.parametrize("device", [None])
    def test_parallel_trans_env_check(self, bwad, device):
        def make_env(i):
            env = TestConditionalSkip.CountinEnvWithString()
            base_env = TransformedEnv(
                env,
                Compose(
                    StepCounter(step_count_key="other_count"),
                    ConditionalSkip(cond=lambda td, i=i: (td["step_count"] % 2 == i)),
                ),
            )
            return TransformedEnv(
                base_env,
                StepCounter(),
                auto_unwrap=False,
            )

        env = ParallelEnv(
            2,
            [partial(make_env, i=0), partial(make_env, i=1)],
            mp_start_method=mp_ctx,
            device=device,
        )
        try:
            env.check_env_specs()
            policy = lambda td: td.set("action", torch.ones((2, 1)))
            r = env.rollout(10, policy, break_when_any_done=bwad)
            assert (
                r["step_count"] == torch.arange(10).view(10, 1).expand(2, 10, 1)
            ).all()
            assert (r["other_count"][0] == torch.arange(0, 10).view(10, 1) // 2).all()
            assert (r["other_count"][1] == torch.arange(1, 11).view(10, 1) // 2).all()
            self.check_non_tensor_match(r)
        finally:
            env.close()
            del env

    @pytest.mark.parametrize("bwad", [False, True])
    def test_trans_serial_env_check(self, bwad):
        def make_env():
            env = TestConditionalSkip.CountinEnvWithString(max_steps=100)
            base_env = TransformedEnv(env, StepCounter(step_count_key="other_count"))
            return base_env

        base_env = SerialEnv(2, [make_env, make_env])

        def cond(td):
            sc = td["step_count"] + torch.tensor([[0], [1]])
            return sc.squeeze() % 2 == 0

        env = TransformedEnv(base_env, ConditionalSkip(cond))
        env = TransformedEnv(env, StepCounter(), auto_unwrap=False)
        env.check_env_specs()
        policy = lambda td: td.set("action", torch.ones((2, 1)))
        r = env.rollout(10, policy, break_when_any_done=bwad)
        assert (r["step_count"] == torch.arange(10).view(10, 1).expand(2, 10, 1)).all()
        assert (r["other_count"][0] == torch.arange(0, 10).view(10, 1) // 2).all()
        assert (r["other_count"][1] == torch.arange(1, 11).view(10, 1) // 2).all()
        self.check_non_tensor_match(r)

    @pytest.mark.parametrize("bwad", [True, False])
    @pytest.mark.parametrize("buffers", [True, False])
    def test_trans_parallel_env_check(self, bwad, buffers):
        def make_env():
            env = TestConditionalSkip.CountinEnvWithString(max_steps=100)
            base_env = TransformedEnv(env, StepCounter(step_count_key="other_count"))
            return base_env

        base_env = ParallelEnv(
            2, [make_env, make_env], mp_start_method=mp_ctx, use_buffers=buffers
        )
        try:

            def cond(td):
                sc = td["step_count"] + torch.tensor([[0], [1]])
                return sc.squeeze() % 2 == 0

            env = TransformedEnv(base_env, ConditionalSkip(cond))
            env = TransformedEnv(env, StepCounter(), auto_unwrap=False)
            env.check_env_specs()
            policy = lambda td: td.set("action", torch.ones((2, 1)))
            r = env.rollout(10, policy, break_when_any_done=bwad)
            assert (
                r["step_count"] == torch.arange(10).view(10, 1).expand(2, 10, 1)
            ).all()
            assert (r["other_count"][0] == torch.arange(0, 10).view(10, 1) // 2).all()
            assert (r["other_count"][1] == torch.arange(1, 11).view(10, 1) // 2).all()
            self.check_non_tensor_match(r)
        finally:
            base_env.close()
            del base_env

    def test_transform_no_env(self):
        t = ConditionalSkip(lambda td: torch.arange(td.numel()).view(td.shape) % 2 == 0)
        assert not t._inv_call(TensorDict())["_step"]
        assert t._inv_call(TensorDict())["_step"].shape == ()
        assert t._inv_call(TensorDict(batch_size=(2, 3)))["_step"].shape == (2, 3)

    def test_transform_compose(self):
        t = Compose(
            ConditionalSkip(lambda td: torch.arange(td.numel()).view(td.shape) % 2 == 0)
        )
        assert not t._inv_call(TensorDict())["_step"]
        assert t._inv_call(TensorDict())["_step"].shape == ()
        assert t._inv_call(TensorDict(batch_size=(2, 3)))["_step"].shape == (2, 3)

    def test_transform_env(self):
        # tested above
        return

    def test_transform_model(self):
        t = Compose(
            ConditionalSkip(lambda td: torch.arange(td.numel()).view(td.shape) % 2 == 0)
        )
        with pytest.raises(NotImplementedError):
            t(TensorDict())["_step"]

    def test_transform_rb(self):
        return

    def test_transform_inverse(self):
        return


class TestConditionalPolicySwitch(TransformBase):
    def test_single_trans_env_check(self):
        base_env = CountingEnv(max_steps=15)
        condition = lambda td: ((td.get("step_count") % 2) == 0).all()
        # Player 0
        policy_odd = lambda td: td.set("action", env.action_spec.zero())
        policy_even = lambda td: td.set("action", env.action_spec.one())
        transforms = Compose(
            StepCounter(),
            ConditionalPolicySwitch(condition=condition, policy=policy_even),
        )
        env = base_env.append_transform(transforms)
        env.check_env_specs()

    def _create_policy_odd(self, base_env):
        return WrapModule(
            lambda td, base_env=base_env: td.set(
                "action", base_env.action_spec_unbatched.zero(td.shape)
            ),
            out_keys=["action"],
        )

    def _create_policy_even(self, base_env):
        return WrapModule(
            lambda td, base_env=base_env: td.set(
                "action", base_env.action_spec_unbatched.one(td.shape)
            ),
            out_keys=["action"],
        )

    def _create_transforms(self, condition, policy_even):
        return Compose(
            StepCounter(),
            ConditionalPolicySwitch(condition=condition, policy=policy_even),
        )

    def _make_env(self, max_count, env_cls):
        torch.manual_seed(0)
        condition = lambda td: ((td.get("step_count") % 2) == 0).squeeze(-1)
        base_env = env_cls(max_steps=max_count)
        policy_even = self._create_policy_even(base_env)
        transforms = self._create_transforms(condition, policy_even)
        return base_env.append_transform(transforms)

    def _test_env(self, env, policy_odd):
        env.check_env_specs()
        env.set_seed(0)
        r = env.rollout(100, policy_odd, break_when_any_done=False)
        # Check results are independent: one reset / step in one env should not impact results in another
        r0, r1, r2 = r.unbind(0)
        r0_split = r0.split(6)
        assert all((r == r0_split[0][: r.numel()]).all() for r in r0_split[1:])
        r1_split = r1.split(7)
        assert all((r == r1_split[0][: r.numel()]).all() for r in r1_split[1:])
        r2_split = r2.split(8)
        assert all((r == r2_split[0][: r.numel()]).all() for r in r2_split[1:])

    def test_trans_serial_env_check(self):
        torch.manual_seed(0)
        base_env = SerialEnv(
            3,
            [partial(CountingEnv, 6), partial(CountingEnv, 7), partial(CountingEnv, 8)],
        )
        condition = lambda td: ((td.get("step_count") % 2) == 0).squeeze(-1)
        policy_odd = self._create_policy_odd(base_env)
        policy_even = self._create_policy_even(base_env)
        transforms = self._create_transforms(condition, policy_even)
        env = base_env.append_transform(transforms)
        self._test_env(env, policy_odd)

    def test_trans_parallel_env_check(self):
        torch.manual_seed(0)
        base_env = ParallelEnv(
            3,
            [partial(CountingEnv, 6), partial(CountingEnv, 7), partial(CountingEnv, 8)],
            mp_start_method=mp_ctx,
        )
        condition = lambda td: ((td.get("step_count") % 2) == 0).squeeze(-1)
        policy_odd = self._create_policy_odd(base_env)
        policy_even = self._create_policy_even(base_env)
        transforms = self._create_transforms(condition, policy_even)
        env = base_env.append_transform(transforms)
        self._test_env(env, policy_odd)

    def test_serial_trans_env_check(self):
        condition = lambda td: ((td.get("step_count") % 2) == 0).squeeze(-1)
        policy_odd = self._create_policy_odd(CountingEnv())

        def make_env(max_count):
            return partial(self._make_env, max_count, CountingEnv)

        env = SerialEnv(3, [make_env(6), make_env(7), make_env(8)])
        self._test_env(env, policy_odd)

    def test_parallel_trans_env_check(self):
        condition = lambda td: ((td.get("step_count") % 2) == 0).squeeze(-1)
        policy_odd = self._create_policy_odd(CountingEnv())

        def make_env(max_count):
            return partial(self._make_env, max_count, CountingEnv)

        env = ParallelEnv(
            3, [make_env(6), make_env(7), make_env(8)], mp_start_method=mp_ctx
        )
        self._test_env(env, policy_odd)

    def test_transform_no_env(self):
        policy_odd = lambda td: td
        policy_even = lambda td: td
        condition = lambda td: True
        transforms = ConditionalPolicySwitch(condition=condition, policy=policy_even)
        with pytest.raises(
            RuntimeError,
            match="ConditionalPolicySwitch cannot be called independently, only its step and reset methods are functional.",
        ):
            transforms(TensorDict())

    def test_transform_compose(self):
        policy_odd = lambda td: td
        policy_even = lambda td: td
        condition = lambda td: True
        transforms = Compose(
            ConditionalPolicySwitch(condition=condition, policy=policy_even),
        )
        with pytest.raises(
            RuntimeError,
            match="ConditionalPolicySwitch cannot be called independently, only its step and reset methods are functional.",
        ):
            transforms(TensorDict())

    def test_transform_env(self):
        base_env = CountingEnv(max_steps=15)
        condition = lambda td: ((td.get("step_count") % 2) == 0).all()
        # Player 0
        policy_odd = lambda td: td.set("action", env.action_spec.zero())
        policy_even = lambda td: td.set("action", env.action_spec.one())
        transforms = Compose(
            StepCounter(),
            ConditionalPolicySwitch(condition=condition, policy=policy_even),
        )
        env = base_env.append_transform(transforms)
        env.check_env_specs()
        r = env.rollout(1000, policy_odd, break_when_all_done=True)
        assert r.shape[0] == 15
        assert (r["action"] == 0).all()
        assert (
            r["step_count"] == torch.arange(1, r.numel() * 2, 2).unsqueeze(-1)
        ).all()
        assert r["next", "done"].any()

        # Player 1
        condition = lambda td: ((td.get("step_count") % 2) == 1).all()
        transforms = Compose(
            StepCounter(),
            ConditionalPolicySwitch(condition=condition, policy=policy_odd),
        )
        env = base_env.append_transform(transforms)
        r = env.rollout(1000, policy_even, break_when_all_done=True)
        assert r.shape[0] == 16
        assert (r["action"] == 1).all()
        assert (
            r["step_count"] == torch.arange(0, r.numel() * 2, 2).unsqueeze(-1)
        ).all()
        assert r["next", "done"].any()

    def test_transform_model(self):
        policy_odd = lambda td: td
        policy_even = lambda td: td
        condition = lambda td: True
        transforms = nn.Sequential(
            ConditionalPolicySwitch(condition=condition, policy=policy_even),
        )
        with pytest.raises(
            RuntimeError,
            match="ConditionalPolicySwitch cannot be called independently, only its step and reset methods are functional.",
        ):
            transforms(TensorDict())

    @pytest.mark.parametrize("rbclass", [ReplayBuffer, TensorDictReplayBuffer])
    def test_transform_rb(self, rbclass):
        policy_odd = lambda td: td
        policy_even = lambda td: td
        condition = lambda td: True
        rb = rbclass(storage=LazyTensorStorage(10))
        rb.append_transform(
            ConditionalPolicySwitch(condition=condition, policy=policy_even)
        )
        rb.extend(TensorDict(batch_size=[2]))
        with pytest.raises(
            RuntimeError,
            match="ConditionalPolicySwitch cannot be called independently, only its step and reset methods are functional.",
        ):
            rb.sample(2)

    def test_transform_inverse(self):
        return


class _MultiDimActionEnv(EnvBase):
    """Helper env exposing a multi-dimensional bounded continuous action.

    Stores the action received on each step as an instance attribute so that
    tests do not share state across env instances (which would otherwise race
    under SerialEnv / ParallelEnv).
    """

    def __init__(self, action_shape=(3, 5), batch_size=(), action_key="action"):
        super().__init__(batch_size=torch.Size(batch_size))
        self._action_key = action_key
        if action_key == "action":
            self.action_spec = Bounded(
                low=-1.0, high=1.0, shape=(*batch_size, *action_shape)
            )
        else:
            # Build nested action via the input_spec.
            self.action_spec = Composite(
                {
                    action_key[0]: Composite(
                        {
                            action_key[1]: Bounded(
                                low=-1.0,
                                high=1.0,
                                shape=(*batch_size, *action_shape),
                            )
                        },
                        shape=batch_size,
                    )
                },
                shape=batch_size,
            )
        self.observation_spec = Composite(
            observation=Unbounded(shape=(*batch_size, 4)), shape=batch_size
        )
        self.reward_spec = Unbounded(shape=(*batch_size, 1))
        self.full_done_spec = Composite(
            done=Categorical(2, shape=(*batch_size, 1), dtype=torch.bool),
            terminated=Categorical(2, shape=(*batch_size, 1), dtype=torch.bool),
            shape=batch_size,
        )
        self.last_action = None

    def _reset(self, tensordict=None):
        out = TensorDict({}, batch_size=self.batch_size)
        out.update(self.observation_spec.rand())
        out.update(self.full_done_spec.zero())
        return out

    def _step(self, tensordict):
        self.last_action = tensordict.get(self._action_key).clone()
        out = TensorDict({}, batch_size=self.batch_size)
        out.update(self.observation_spec.rand())
        out.update(self.full_done_spec.zero())
        out["reward"] = self.reward_spec.zero()
        return out

    def _set_seed(self, seed):
        pass


class TestFlattenAction(TransformBase):
    @staticmethod
    def _env(action_shape=(3, 5), action_key="action"):
        return _MultiDimActionEnv(action_shape=action_shape, action_key=action_key)

    def test_single_trans_env_check(self):
        env = TransformedEnv(self._env(), FlattenAction(first_dim=-2, last_dim=-1))
        check_env_specs(env)

    def test_serial_trans_env_check(self):
        def make_env():
            return TransformedEnv(self._env(), FlattenAction(first_dim=-2, last_dim=-1))

        env = SerialEnv(2, make_env)
        check_env_specs(env)

    def test_parallel_trans_env_check(self, maybe_fork_ParallelEnv):
        def make_env():
            return TransformedEnv(self._env(), FlattenAction(first_dim=-2, last_dim=-1))

        env = maybe_fork_ParallelEnv(2, make_env)
        try:
            check_env_specs(env)
        finally:
            try:
                env.close()
            except RuntimeError:
                pass

    def test_trans_serial_env_check(self):
        env = TransformedEnv(
            SerialEnv(2, self._env),
            FlattenAction(first_dim=-2, last_dim=-1),
        )
        check_env_specs(env)

    def test_trans_parallel_env_check(self, maybe_fork_ParallelEnv):
        env = TransformedEnv(
            maybe_fork_ParallelEnv(2, self._env),
            FlattenAction(first_dim=-2, last_dim=-1),
        )
        try:
            check_env_specs(env)
        finally:
            try:
                env.close()
            except RuntimeError:
                pass

    def test_transform_no_env(self):
        # ``_apply_transform`` flattens regardless of parent state.
        t = FlattenAction(first_dim=-2, last_dim=-1)
        action = torch.arange(15.0).reshape(3, 5)
        out = t._apply_transform(action)
        assert out.shape == (15,)
        assert torch.allclose(out, torch.arange(15.0))

    def test_transform_compose(self):
        t = FlattenAction(first_dim=-2, last_dim=-1)
        env = TransformedEnv(self._env(), Compose(t))
        spec = env.action_spec
        assert tuple(spec.shape) == (15,)
        # Inv direction: flat in -> 2-D out.
        td = TensorDict({"action": torch.arange(15.0)}, [])
        out = env.transform.inv(td)
        assert out["action"].shape == (3, 5)

    def test_transform_env(self):
        base = self._env()
        env = TransformedEnv(base, FlattenAction(first_dim=-2, last_dim=-1))
        spec = env.action_spec
        assert tuple(spec.shape) == (15,)
        td = env.reset()
        td["action"] = torch.arange(15.0)
        env.step(td)
        assert base.last_action.shape == (3, 5)
        assert torch.allclose(base.last_action, torch.arange(15.0).reshape(3, 5))

    def test_transform_model(self):
        t = FlattenAction(first_dim=-2, last_dim=-1)
        td = TensorDict({"action": torch.arange(15.0).reshape(3, 5)}, [])
        module = nn.Sequential(t, nn.Identity())
        out = module(td)
        assert out["action"].shape == (15,)
        assert torch.allclose(out["action"], torch.arange(15.0))

    @pytest.mark.parametrize("rbclass", [ReplayBuffer, TensorDictReplayBuffer])
    def test_transform_rb(self, rbclass):
        # ``extend`` runs the inv direction (flat -> shaped); ``sample`` runs
        # the forward direction (shaped -> flat). The round-trip recovers the
        # flat representation. ``action_shape`` lets the transform work without
        # a parent env.
        t = FlattenAction(first_dim=-2, last_dim=-1, action_shape=(3, 5))
        flat = torch.arange(60.0).reshape(4, 15)
        td = TensorDict({"action": flat}, [4])
        rb = rbclass(storage=LazyTensorStorage(4))
        rb.append_transform(t)
        rb.extend(td)
        stored = rb._storage._storage[:]
        assert stored["action"].shape == torch.Size([4, 3, 5])
        sampled = rb.sample(8)
        assert sampled["action"].shape == torch.Size([8, 15])

    def test_transform_inverse(self):
        # Round-trip: flatten then unflatten recovers the original.
        t = FlattenAction(first_dim=-2, last_dim=-1, action_shape=(3, 5))
        action = torch.arange(15.0)
        unflat = t._inv_apply_transform(action)
        assert unflat.shape == (3, 5)
        flat = t._apply_transform(unflat)
        assert torch.allclose(flat, action)

    # FlattenAction-specific tests
    def test_flatten_spec_shape(self):
        env = TransformedEnv(
            self._env(action_shape=(3, 5)),
            FlattenAction(first_dim=-2, last_dim=-1),
        )
        spec = env.action_spec
        assert tuple(spec.shape) == (15,)
        assert spec.space.low.shape == torch.Size([15])
        assert spec.space.high.shape == torch.Size([15])

    def test_flatten_3d_action_partial(self):
        env = TransformedEnv(
            self._env(action_shape=(2, 3, 5)),
            FlattenAction(first_dim=-2, last_dim=-1),
        )
        assert tuple(env.action_spec.shape) == (2, 15)

    def test_flatten_3d_action_full(self):
        env = TransformedEnv(
            self._env(action_shape=(2, 3, 5)),
            FlattenAction(first_dim=-3, last_dim=-1),
        )
        assert tuple(env.action_spec.shape) == (30,)

    def test_flatten_1d_noop(self):
        base = self._env(action_shape=(7,))
        env = TransformedEnv(base, FlattenAction(first_dim=-1, last_dim=-1))
        assert tuple(env.action_spec.shape) == (7,)
        td = env.reset()
        td["action"] = torch.ones(7)
        env.step(td)
        assert base.last_action.shape == (7,)

    def test_nested_action_key(self):
        base = self._env(action_shape=(3, 5), action_key=("nested", "action"))
        env = TransformedEnv(
            base,
            FlattenAction(
                first_dim=-2, last_dim=-1, in_keys_inv=[("nested", "action")]
            ),
        )
        leaf = env.full_action_spec[("nested", "action")]
        assert tuple(leaf.shape) == (15,)
        td = env.reset()
        td["nested", "action"] = torch.arange(15.0)
        env.step(td)
        assert base.last_action.shape == (3, 5)
        assert torch.allclose(base.last_action, torch.arange(15.0).reshape(3, 5))
        check_env_specs(env)

    def test_nested_key_tuple_in_keys_inv(self):
        t = FlattenAction(first_dim=-2, last_dim=-1, in_keys_inv=("agent", "action"))
        assert t.in_keys_inv == [("agent", "action")]
        assert t.out_keys_inv == [("agent", "action")]
        assert t.in_keys == [("agent", "action")]
        assert t.out_keys == [("agent", "action")]

    @pytest.mark.parametrize("key", ["control", ("agent", "action")])
    def test_forward_preserves_single_in_key(self, key):
        t = FlattenAction(in_keys=key)
        td = TensorDict({key: torch.arange(6).reshape(2, 3)}, [])
        out = t(td)
        assert torch.equal(out[key], torch.arange(6))

    def test_positive_dim_raises(self):
        with pytest.raises(ValueError, match="first_dim"):
            FlattenAction(first_dim=0, last_dim=-1)
        with pytest.raises(ValueError, match="last_dim"):
            FlattenAction(first_dim=-2, last_dim=0)

    def test_first_dim_after_last_dim_raises(self):
        with pytest.raises(ValueError, match="first_dim"):
            FlattenAction(first_dim=-1, last_dim=-2)

    def test_allow_positive_dim(self):
        # Construction with positive dims succeeds when ``allow_positive_dim``
        # is set, and the runtime path picks up the same effective span as the
        # negative-dim equivalent when attached to an env with batch_size=().
        base = self._env(action_shape=(3, 5))
        t = FlattenAction(first_dim=0, last_dim=1, allow_positive_dim=True)
        env = TransformedEnv(base, t)
        assert tuple(env.action_spec.shape) == (15,)
        td = env.reset()
        td["action"] = torch.arange(15.0)
        env.step(td)
        assert base.last_action.shape == (3, 5)
        assert torch.allclose(base.last_action, torch.arange(15.0).reshape(3, 5))

    def test_inv_apply_transform_multi_key_raises(self):
        # ``_inv_apply_transform`` cannot disambiguate between multiple keys
        # (no key information is passed to it), so it must raise rather than
        # silently picking one. Multi-key inversion still works via
        # ``inv()`` / ``_inv_call`` which iterate keys explicitly.
        t = FlattenAction(
            first_dim=-2,
            last_dim=-1,
            in_keys_inv=["a", "b"],
            action_shape=(3, 5),
        )
        with pytest.raises(RuntimeError, match="disambiguate"):
            t._inv_apply_transform(torch.arange(15.0))

    def test_inv_recovers_env_action(self):
        # Driving the env with several normalized actions and confirming the
        # captured env action always has the expected (3, 5) shape.
        base = self._env(action_shape=(3, 5))
        env = TransformedEnv(base, FlattenAction(first_dim=-2, last_dim=-1))
        for i in range(5):
            td = env.reset()
            td["action"] = torch.full((15,), float(i))
            env.step(td)
            assert base.last_action.shape == (3, 5)
            assert torch.allclose(base.last_action, torch.full((3, 5), float(i)))

    def test_rollout_action_shape(self):
        env = TransformedEnv(
            self._env(action_shape=(3, 5)),
            FlattenAction(first_dim=-2, last_dim=-1),
        )
        r = env.rollout(4)
        assert r["action"].shape == (4, 15)


class TestActionChunkTransform(TransformBase):
    @staticmethod
    def _env(chunk_size=3):
        return TransformedEnv(
            ContinuousActionVecMockEnv(), ActionChunkTransform(chunk_size=chunk_size)
        )

    def test_single_trans_env_check(self):
        # a pure data-path transform: env attachment is a documented no-op
        env = self._env()
        check_env_specs(env)
        assert "action" in env.full_action_spec.keys(True, True)
        assert ACTION_CHUNK_KEY not in env.full_action_spec.keys(True, True)

    def test_serial_trans_env_check(self):
        env = SerialEnv(2, self._env)
        check_env_specs(env)

    def test_parallel_trans_env_check(self, maybe_fork_ParallelEnv):
        env = maybe_fork_ParallelEnv(2, self._env)
        try:
            check_env_specs(env)
        finally:
            try:
                env.close()
            except RuntimeError:
                pass

    def test_trans_serial_env_check(self):
        env = TransformedEnv(
            SerialEnv(2, ContinuousActionVecMockEnv), ActionChunkTransform(3)
        )
        check_env_specs(env)
        assert env.full_action_spec["action"].shape == torch.Size([2, 7])

    def test_trans_parallel_env_check(self, maybe_fork_ParallelEnv):
        env = TransformedEnv(
            maybe_fork_ParallelEnv(2, ContinuousActionVecMockEnv),
            ActionChunkTransform(3),
        )
        try:
            check_env_specs(env)
        finally:
            try:
                env.close()
            except RuntimeError:
                pass

    def test_transform_no_env(self):
        t = ActionChunkTransform(chunk_size=4)
        out = t(TensorDict({"action": torch.randn(2, 6, 3)}, batch_size=[2, 6]))
        assert out[ACTION_CHUNK_KEY].shape == torch.Size([2, 6, 4, 3])
        assert out["action_is_pad"].shape == torch.Size([2, 6, 4])
        assert out["action_is_pad"].dtype == torch.bool

    def test_transform_compose(self):
        t = Compose(ActionChunkTransform(chunk_size=2))
        out = t(TensorDict({"action": torch.randn(5, 3)}, batch_size=[5]))
        assert out[ACTION_CHUNK_KEY].shape == torch.Size([5, 2, 3])
        assert out["action_is_pad"].shape == torch.Size([5, 2])

    def test_transform_env(self):
        # attached to an env, the transform leaves stepping untouched (chunk
        # execution is the job of MultiStepActorWrapper / MultiAction)
        captured = {}

        class CaptureEnv(ContinuousActionVecMockEnv):
            def _step(self, td):
                captured["action"] = td["action"].clone()
                return super()._step(td)

        env = TransformedEnv(CaptureEnv(), ActionChunkTransform(chunk_size=3))
        td = env.reset()
        td["action"] = torch.full((7,), 0.5)
        env.step(td)
        torch.testing.assert_close(captured["action"], td["action"])
        r = env.rollout(3)
        assert ACTION_CHUNK_KEY not in r.keys(True, True)

    def test_transform_model(self):
        t = ActionChunkTransform(chunk_size=3)
        model = nn.Sequential(t)
        td = TensorDict({"action": torch.arange(4).view(1, 4, 1).float()}, [1, 4])
        out = model(td)
        expected_chunk = torch.tensor(
            [[0, 1, 2], [1, 2, 3], [2, 3, 3], [3, 3, 3]]
        ).float()
        torch.testing.assert_close(out[ACTION_CHUNK_KEY][0, :, :, 0], expected_chunk)
        expected_pad = torch.tensor([[0, 0, 0], [0, 0, 0], [0, 0, 1], [0, 1, 1]]).bool()
        assert torch.equal(out["action_is_pad"][0], expected_pad)

    def test_transform_rb(self):
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(10),
            transform=ActionChunkTransform(3),
            batch_size=4,
        )
        # extend with raw (chunk-less) trajectory windows: the inverse is a
        # no-op, and the chunks are built on the sample path only
        rb.extend(TensorDict({"action": torch.randn(10, 5, 2)}, batch_size=[10]))
        stored = rb._storage._storage
        assert ACTION_CHUNK_KEY not in stored.keys(True, True)
        sample = rb.sample()
        assert sample[ACTION_CHUNK_KEY].shape[-2:] == torch.Size([3, 2])
        assert sample["action_is_pad"].shape[-1] == 3

    def test_transform_inverse(self):
        # no inverse: extend-time data passes through untouched
        t = ActionChunkTransform(chunk_size=3)
        action = torch.randn(2, 5)
        td = t.inv(TensorDict({"action": action}, batch_size=[2]))
        torch.testing.assert_close(td["action"], action)
        assert ACTION_CHUNK_KEY not in td.keys(True, True)

    # ActionChunkTransform-specific tests
    def test_values_and_padding(self):
        t = ActionChunkTransform(chunk_size=3)
        action = torch.arange(4).view(1, 4, 1).float()
        out = t(TensorDict({"action": action}, batch_size=[1, 4]))
        expected_chunk = torch.tensor(
            [[0, 1, 2], [1, 2, 3], [2, 3, 3], [3, 3, 3]]
        ).float()
        torch.testing.assert_close(out[ACTION_CHUNK_KEY][0, :, :, 0], expected_chunk)
        expected_pad = torch.tensor([[0, 0, 0], [0, 0, 0], [0, 0, 1], [0, 1, 1]]).bool()
        assert torch.equal(out["action_is_pad"][0], expected_pad)

    def test_no_batch_dim(self):
        t = ActionChunkTransform(chunk_size=2)
        out = t(TensorDict({"action": torch.randn(5, 3)}, batch_size=[5]))
        assert out[ACTION_CHUNK_KEY].shape == torch.Size([5, 2, 3])
        assert out["action_is_pad"].shape == torch.Size([5, 2])

    def test_chunk_larger_than_horizon(self):
        t = ActionChunkTransform(chunk_size=10)
        out = t(TensorDict({"action": torch.arange(3).view(1, 3, 1).float()}, [1, 3]))
        assert out[ACTION_CHUNK_KEY].shape == torch.Size([1, 3, 10, 1])
        # first chunk: steps 0,1,2 valid then padded
        assert not out["action_is_pad"][0, 0, :3].any()
        assert out["action_is_pad"][0, 0, 3:].all()

    def test_invalid_chunk_size(self):
        with pytest.raises(ValueError, match="chunk_size"):
            ActionChunkTransform(chunk_size=0)

    def test_nested_action_key(self):
        t = ActionChunkTransform(
            chunk_size=2,
            action_key=("data", "action"),
            chunk_key=("data", "chunk"),
            pad_key=("data", "pad"),
        )
        td = TensorDict({"data": {"action": torch.randn(2, 4, 3)}}, batch_size=[2, 4])
        out = t(td)
        assert out["data", "chunk"].shape == torch.Size([2, 4, 2, 3])
        assert out["data", "pad"].shape == torch.Size([2, 4, 2])

    def test_missing_action_raises(self):
        t = ActionChunkTransform(chunk_size=2)
        with pytest.raises(KeyError):
            t(TensorDict({"other": torch.randn(2, 4, 3)}, batch_size=[2, 4]))

    def test_no_cross_boundary_after_reshape(self):
        # Emulate a flat SliceSampler batch of two length-4 slices, then reshape
        # to [num_slices, slice_len] before chunking (the documented workflow).
        flat = TensorDict(
            {"action": torch.tensor([0.0, 1, 2, 3, 10, 11, 12, 13]).view(8, 1)},
            batch_size=[8],
        )
        windows = flat.reshape(2, 4)
        out = ActionChunkTransform(3)(windows)
        chunk = out[ACTION_CHUNK_KEY][..., 0]
        # neither slice pulls the other slice's actions across the boundary
        assert chunk[0].max() <= 3
        assert chunk[1].min() >= 10
        # the window tail is padded
        assert out["action_is_pad"][0, -1].tolist() == [False, True, True]

    def test_trailing_dim_enforced(self):
        # time_dim must point to the second-to-last dim (action_dim is last)
        t = ActionChunkTransform(2, time_dim=0)
        with pytest.raises(ValueError, match="immediately follow"):
            t(TensorDict({"action": torch.randn(2, 4, 3)}, batch_size=[2, 4]))

    @staticmethod
    def _reference_gather(action, H):
        # the pre-0.14 dedicated gather (arange + clamp + index_select), kept
        # as the ground truth the CatFrames recipe must reproduce exactly
        T = action.shape[-2]
        idx = torch.arange(T).unsqueeze(-1) + torch.arange(H).unsqueeze(0)
        is_pad = idx >= T
        idx = idx.clamp_max(T - 1).reshape(-1)
        chunk = action.index_select(-2, idx).unflatten(-2, (T, H))
        is_pad = is_pad.expand(chunk.shape[:-1]).contiguous()
        return chunk, is_pad

    @pytest.mark.parametrize("batch_size", [(), (2,), (3, 2)])
    @pytest.mark.parametrize("chunk_size", [1, 3, 7])
    def test_equivalence_with_reference_gather(self, batch_size, chunk_size):
        torch.manual_seed(0)
        action = torch.randn(*batch_size, 5, 4)
        t = ActionChunkTransform(chunk_size=chunk_size)
        out = t(TensorDict({"action": action}, batch_size=batch_size))
        ref_chunk, ref_pad = self._reference_gather(action, chunk_size)
        # byte-identical: the recipe copies the same source elements
        assert torch.equal(out[ACTION_CHUNK_KEY], ref_chunk)
        assert torch.equal(out["action_is_pad"], ref_pad)

    def test_done_aware_chunking(self):
        # a done inside the window: chunks must not cross the trajectory
        # boundary (steps past it are padded with the last valid action)
        action = torch.arange(4.0).view(1, 4, 1)
        done = torch.zeros(1, 4, 1, dtype=torch.bool)
        done[0, 1] = True  # boundary between steps 1 and 2
        td = TensorDict({"action": action, ("next", "done"): done}, batch_size=[1, 4])
        out = ActionChunkTransform(3)(td)
        expected_chunk = torch.tensor(
            [[0, 1, 1], [1, 1, 1], [2, 3, 3], [3, 3, 3]]
        ).float()
        torch.testing.assert_close(out[ACTION_CHUNK_KEY][0, :, :, 0], expected_chunk)
        expected_pad = torch.tensor([[0, 0, 1], [0, 1, 1], [0, 0, 1], [0, 1, 1]]).bool()
        assert torch.equal(out["action_is_pad"][0], expected_pad)

    def test_done_key_none_ignores_dones(self):
        action = torch.arange(4.0).view(1, 4, 1)
        done = torch.zeros(1, 4, 1, dtype=torch.bool)
        done[0, 1] = True
        td = TensorDict({"action": action, ("next", "done"): done}, batch_size=[1, 4])
        out = ActionChunkTransform(3, done_key=None)(td)
        # the boundary is ignored: the chunk at t=0 reads across the done
        expected_chunk = torch.tensor(
            [[0, 1, 2], [1, 2, 3], [2, 3, 3], [3, 3, 3]]
        ).float()
        torch.testing.assert_close(out[ACTION_CHUNK_KEY][0, :, :, 0], expected_chunk)

    def test_done_shape_mismatch_raises(self):
        td = TensorDict(
            {
                "action": torch.randn(2, 4, 3),
                ("next", "done"): torch.zeros(2, 5, 1, dtype=torch.bool),
            },
            batch_size=[2],
        )
        with pytest.raises(ValueError, match="does not line up"):
            ActionChunkTransform(2)(td)

    def test_clone_keeps_recipe(self):
        t = ActionChunkTransform(
            chunk_size=3, action_key=("data", "action"), done_key=None
        ).clone()
        assert isinstance(t, ActionChunkTransform)
        assert t.chunk_size == 3
        assert t.action_key == ("data", "action")
        assert t.done_key is None
        td = TensorDict({"data": {"action": torch.randn(2, 4, 3)}}, batch_size=[2, 4])
        assert t(td)[ACTION_CHUNK_KEY].shape == torch.Size([2, 4, 3, 3])

    @pytest.mark.skipif(IS_WIN, reason="torch.compile requires a C++ compiler")
    @pytest.mark.skipif(
        TORCH_VERSION < version.parse("2.5.0"),
        reason="requires torch>=2.5 (old dynamo cannot trace the tensordict-based "
        "transform stack, e.g. InternalTorchDynamoError: next on torch 2.1)",
    )
    def test_compile(self):
        t = ActionChunkTransform(chunk_size=3)
        td = TensorDict({"action": torch.randn(2, 5, 2)}, batch_size=[2, 5])
        eager = t(td.clone())
        compiled = torch.compile(t)
        out = compiled(td.clone())
        torch.testing.assert_close(out[ACTION_CHUNK_KEY], eager[ACTION_CHUNK_KEY])
        assert torch.equal(out["action_is_pad"], eager["action_is_pad"])


class TestActionTokenizerTransform(TransformBase):
    @staticmethod
    def _env():
        tok = UniformActionTokenizer(16, low=-1.0, high=1.0)
        return TransformedEnv(
            ContinuousActionVecMockEnv(), ActionTokenizerTransform(tok)
        )

    def test_single_trans_env_check(self):
        env = self._env()
        check_env_specs(env)
        # the policy-facing action spec is the token interface
        token_spec = env.full_action_spec[ACTION_TOKENS_KEY]
        assert isinstance(token_spec, Categorical)
        assert token_spec.shape == torch.Size([7])
        assert token_spec.dtype == torch.long
        assert "action" not in env.full_action_spec.keys(True, True)

    def test_serial_trans_env_check(self):
        env = SerialEnv(2, self._env)
        check_env_specs(env)

    def test_parallel_trans_env_check(self, maybe_fork_ParallelEnv):
        env = maybe_fork_ParallelEnv(2, self._env)
        try:
            check_env_specs(env)
        finally:
            try:
                env.close()
            except RuntimeError:
                pass

    def test_trans_serial_env_check(self):
        tok = UniformActionTokenizer(16, low=-1.0, high=1.0)
        env = TransformedEnv(
            SerialEnv(2, ContinuousActionVecMockEnv), ActionTokenizerTransform(tok)
        )
        check_env_specs(env)
        assert env.full_action_spec[ACTION_TOKENS_KEY].shape == torch.Size([2, 7])

    def test_trans_parallel_env_check(self, maybe_fork_ParallelEnv):
        tok = UniformActionTokenizer(16, low=-1.0, high=1.0)
        env = TransformedEnv(
            maybe_fork_ParallelEnv(2, ContinuousActionVecMockEnv),
            ActionTokenizerTransform(tok),
        )
        try:
            check_env_specs(env)
        finally:
            try:
                env.close()
            except RuntimeError:
                pass

    def test_transform_no_env(self):
        tok = UniformActionTokenizer(256, low=-1.0, high=1.0)
        t = ActionTokenizerTransform(tok)
        td = t(TensorDict({"action": torch.tensor([[-1.0, 0.0, 1.0]])}, batch_size=[1]))
        assert td[ACTION_TOKENS_KEY].tolist() == [[0, 128, 255]]

    def test_transform_compose(self):
        tok = UniformActionTokenizer(256, low=-1.0, high=1.0)
        t = Compose(ActionTokenizerTransform(tok))
        td = t(TensorDict({"action": torch.tensor([[-1.0, 0.0, 1.0]])}, batch_size=[1]))
        assert td[ACTION_TOKENS_KEY].tolist() == [[0, 128, 255]]

    def test_transform_env(self):
        captured = {}
        tok = UniformActionTokenizer(16, low=-1.0, high=1.0)

        class CaptureEnv(ContinuousActionVecMockEnv):
            def _step(self, td):
                captured["action"] = td["action"].clone()
                return super()._step(td)

        env = TransformedEnv(CaptureEnv(), ActionTokenizerTransform(tok))
        td = env.reset()
        td[ACTION_TOKENS_KEY] = torch.arange(7, dtype=torch.long)
        env.step(td)
        # the base env consumes the decoded (continuous) action
        torch.testing.assert_close(
            captured["action"], tok.decode(td[ACTION_TOKENS_KEY])
        )
        r = env.rollout(3)
        assert r[ACTION_TOKENS_KEY].dtype == torch.long
        assert (r[ACTION_TOKENS_KEY] < 16).all()

    def test_transform_model(self):
        tok = UniformActionTokenizer(256, low=-1.0, high=1.0)
        t = ActionTokenizerTransform(tok)
        model = nn.Sequential(t)
        td = model(
            TensorDict({"action": torch.tensor([[-1.0, 0.0, 1.0]])}, batch_size=[1])
        )
        assert td[ACTION_TOKENS_KEY].tolist() == [[0, 128, 255]]

    def test_transform_decode_model(self):
        tok = UniformActionTokenizer(256, low=-1.0, high=1.0)
        t = ActionTokenizerTransform(tok, mode="decode")
        action = torch.tensor([[-0.5, 0.25, 0.5]])
        tokens = tok.encode(action)
        td = t(TensorDict({ACTION_TOKENS_KEY: tokens.clone()}, batch_size=[1]))
        torch.testing.assert_close(td["action"], tok.decode(tokens))
        assert t.in_keys == [ACTION_TOKENS_KEY]
        assert t.out_keys == ["action"]
        inv = t.inv(TensorDict({"action": action.clone()}, batch_size=[1]))
        torch.testing.assert_close(inv[ACTION_TOKENS_KEY], tok.encode(action))

    def test_transform_decode_tensordict_sequential(self):
        tok = UniformActionTokenizer(256, low=-1.0, high=1.0)
        action = torch.tensor([[-0.5, 0.25, 0.5]])
        tokens = tok.encode(action)
        policy = TensorDictSequential(ActionTokenizerTransform(tok, mode="decode"))
        td = policy(TensorDict({ACTION_TOKENS_KEY: tokens.clone()}, batch_size=[1]))
        torch.testing.assert_close(td["action"], tok.decode(tokens))

    def test_decode_mode_does_not_rewrite_env_action_spec(self):
        tok = UniformActionTokenizer(16, low=-1.0, high=1.0)
        env = TransformedEnv(
            ContinuousActionVecMockEnv(), ActionTokenizerTransform(tok, mode="decode")
        )
        assert "action" in env.full_action_spec.keys(True, True)
        assert ACTION_TOKENS_KEY not in env.full_action_spec.keys(True, True)

    def test_transform_rb(self):
        tok = UniformActionTokenizer(16, low=-1.0, high=1.0)
        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(10),
            transform=ActionTokenizerTransform(tok),
            batch_size=4,
        )
        # extend with raw (untokenized) actions: the inverse is a no-op, the
        # tokens are built on the sample path only
        rb.extend(TensorDict({"action": torch.rand(10, 3) * 2 - 1}, batch_size=[10]))
        stored = rb._storage._storage
        assert ACTION_TOKENS_KEY not in stored.keys(True, True)
        sample = rb.sample()
        assert sample[ACTION_TOKENS_KEY].dtype == torch.long
        assert (sample[ACTION_TOKENS_KEY] < 16).all()

    def test_transform_inverse(self):
        # forward encodes, inv decodes (within half a bin)
        tok = UniformActionTokenizer(256, low=-1.0, high=1.0)
        t = ActionTokenizerTransform(tok)
        action = torch.tensor([[-0.5, 0.25, 0.5]])
        enc = t(TensorDict({"action": action}, batch_size=[1]))
        dec = t.inv(
            TensorDict({ACTION_TOKENS_KEY: enc[ACTION_TOKENS_KEY]}, batch_size=[1])
        )
        assert (dec["action"] - action).abs().max() <= (2.0 / (2 * 256)) + 1e-5
        # absent tokens: the inverse is a no-op
        td = t.inv(TensorDict({"action": action}, batch_size=[1]))
        assert ACTION_TOKENS_KEY not in td.keys(True, True)

    # ActionTokenizerTransform-specific tests
    def test_decode_via_tokenizer(self):
        tok = UniformActionTokenizer(256, low=-1.0, high=1.0)
        t = ActionTokenizerTransform(tok)
        assert t.tokenizer is tok
        action = torch.tensor([[-0.5, 0.25, 0.5]])
        td = t(TensorDict({"action": action}, batch_size=[1]))
        recon = t.tokenizer.decode(td[ACTION_TOKENS_KEY])
        assert (recon - action).abs().max() <= (2.0 / (2 * 256)) + 1e-5

    def test_nested_keys_and_chunk(self):
        tok = UniformActionTokenizer(64, low=-1.0, high=1.0)
        t = ActionTokenizerTransform(
            tok, in_key="action_chunk", out_key=("tokens", "action")
        )
        td = TensorDict({"action_chunk": torch.zeros(2, 3, 4, 5)}, batch_size=[2, 3])
        out = t(td)
        assert out["tokens", "action"].shape == torch.Size([2, 3, 4, 5])
        # the inverse also resolves nested keys
        back = t.inv(
            TensorDict(
                {"tokens": {"action": torch.zeros(2, 4, 5, dtype=torch.long)}},
                batch_size=[2],
            )
        )
        assert back["action_chunk"].shape == torch.Size([2, 4, 5])

    def test_nested_action_key_env(self):
        # the spec rewrite handles nested (tuple) action keys on a real env
        tok = UniformActionTokenizer(8, low=-1.0, high=1.0)
        env = TransformedEnv(
            NestedCountingEnv(),
            ActionTokenizerTransform(
                tok, in_key=("data", "action"), out_key=("data", "tokens")
            ),
        )
        check_env_specs(env)
        assert ("data", "tokens") in env.full_action_spec.keys(True, True)
        assert ("data", "action") not in env.full_action_spec.keys(True, True)
        env.rollout(3)

    def test_env_missing_tokens_raises(self):
        # a policy mistakenly writing the raw action key must not silently
        # bypass the decode when the transform is attached to an env
        env = self._env()
        td = env.reset()
        td["action"] = torch.zeros(7)
        with pytest.raises(KeyError, match="vla_action.*tokens"):
            env.step(td)

    def test_flat_out_key_compatibility(self):
        tok = UniformActionTokenizer(256, low=-1.0, high=1.0)
        t = ActionTokenizerTransform(tok, out_key="action_tokens")
        td = t(TensorDict({"action": torch.tensor([[-1.0, 0.0, 1.0]])}, batch_size=[1]))
        assert td["action_tokens"].tolist() == [[0, 128, 255]]
        dec = t.inv(TensorDict({"action_tokens": td["action_tokens"]}, batch_size=[1]))
        assert dec["action"].shape == torch.Size([1, 3])

    def test_requires_tokenizer(self):
        with pytest.raises(TypeError, match="ActionTokenizerBase"):
            ActionTokenizerTransform(object())

    def test_invalid_mode(self):
        tok = UniformActionTokenizer(256, low=-1.0, high=1.0)
        with pytest.raises(ValueError, match="mode"):
            ActionTokenizerTransform(tok, mode="invalid")


def _make_last_action_env(
    env_cls: type[EnvBase] = ContinuousActionVecMockEnv,
) -> TransformedEnv:
    return TransformedEnv(env_cls(), LastAction())


class TestLastAction(TransformBase):
    def test_single_trans_env_check(self):
        env = TransformedEnv(ContinuousActionVecMockEnv(), LastAction())
        check_env_specs(env)

    def test_serial_trans_env_check(self):
        env = SerialEnv(2, partial(_make_last_action_env, ContinuousActionVecMockEnv))
        try:
            check_env_specs(env)
        finally:
            try:
                env.close()
            except RuntimeError:
                pass

    def test_parallel_trans_env_check(self, maybe_fork_ParallelEnv):
        env = maybe_fork_ParallelEnv(
            2, partial(_make_last_action_env, ContinuousActionVecMockEnv)
        )
        try:
            check_env_specs(env)
        finally:
            try:
                env.close()
            except RuntimeError:
                pass

    def test_trans_serial_env_check(self):
        env = TransformedEnv(SerialEnv(2, ContinuousActionVecMockEnv), LastAction())
        try:
            check_env_specs(env)
        finally:
            try:
                env.close()
            except RuntimeError:
                pass

    def test_trans_parallel_env_check(self, maybe_fork_ParallelEnv):
        env = TransformedEnv(
            maybe_fork_ParallelEnv(2, ContinuousActionVecMockEnv), LastAction()
        )
        try:
            check_env_specs(env)
        finally:
            try:
                env.close()
            except RuntimeError:
                pass

    def test_transform_no_env(self):
        t = LastAction(in_keys="action", out_keys="last_action")
        next_td = TensorDict({}, [])
        td = TensorDict({"action": torch.ones(3), "next": next_td}, [])
        out = t._step(td, next_td)
        assert (out["last_action"] == 1).all()

    def test_transform_compose(self):
        env = TransformedEnv(ContinuousActionVecMockEnv(), Compose(LastAction()))
        check_env_specs(env)
        with pytest.raises(
            NotImplementedError, match="LastAction cannot be executed without a parent"
        ):
            Compose(LastAction())(TensorDict({"action": torch.zeros(3)}, []))

    def test_transform_env(self):
        env = TransformedEnv(ContinuousActionVecMockEnv(), LastAction())
        td = env.reset()
        assert (td["last_action"] == 0).all()
        last_action_spec = env.observation_spec["last_action"]
        assert last_action_spec.shape == env.action_spec.shape
        assert isinstance(last_action_spec, Unbounded)
        last_action_spec.assert_is_in(td["last_action"])
        rollout = env.rollout(5)
        torch.testing.assert_close(rollout["next", "last_action"], rollout["action"])

    def test_transform_model(self):
        t = LastAction()
        with pytest.raises(
            NotImplementedError, match="LastAction cannot be executed without a parent"
        ):
            nn.Sequential(t)(TensorDict({"action": torch.zeros(3)}, []))

    def test_transform_rb(self):
        t = LastAction()
        rb = ReplayBuffer(storage=LazyTensorStorage(10))
        rb.append_transform(t)
        rb.extend(TensorDict({"action": torch.zeros(3, 1)}, [3]))
        with pytest.raises(
            NotImplementedError, match="LastAction cannot be executed without a parent"
        ):
            rb.sample(2)

    def test_transform_inverse(self):
        raise pytest.skip("No inverse for LastAction")

    def test_reset_default_nan(self):
        env = TransformedEnv(ContinuousActionVecMockEnv(), LastAction(default="nan"))
        td = env.reset()
        assert td["last_action"].isnan().all()
        env.observation_spec["last_action"].assert_is_in(td["last_action"])

    def test_onehot_reset_in_observation_spec(self):
        env = TransformedEnv(DiscreteActionVecMockEnv(), LastAction())
        td = env.reset()
        assert (td["last_action"] == 0).all()
        last_action_spec = env.observation_spec["last_action"]
        assert isinstance(last_action_spec, Unbounded)
        last_action_spec.assert_is_in(td["last_action"])
        check_env_specs(env)

    def test_reset_default_value(self):
        env = TransformedEnv(ContinuousActionVecMockEnv(), LastAction(default=-1.0))
        td = env.reset()
        assert (td["last_action"] == -1).all()

    def test_reset_default_tensor(self):
        fill = torch.full((7,), 0.5)
        env = TransformedEnv(ContinuousActionVecMockEnv(), LastAction(default=fill))
        td = env.reset()
        torch.testing.assert_close(td["last_action"], fill)

    def test_invalid_default(self):
        with pytest.raises(ValueError, match="default must be"):
            LastAction(default="ones")

    def test_nested_keys(self):
        base_env = NestedCountingEnv()
        env = TransformedEnv(
            base_env,
            LastAction(
                in_keys=("data", "action"),
                out_keys=("data", "last_action"),
            ),
        )
        assert env.transform.in_keys == [("data", "action")]
        assert env.transform.out_keys == [("data", "last_action")]
        td = env.reset()
        assert (td["data", "last_action"] == 0).all()
        policy = CountingEnvCountPolicy(
            action_spec=env.full_action_spec[env.action_key],
            action_key=env.action_key,
        )
        rollout = env.rollout(4, policy=policy, break_when_any_done=False)
        torch.testing.assert_close(
            rollout["next", "data", "last_action"], rollout["data", "action"]
        )

    def test_nested_keys_inferred(self):
        env = TransformedEnv(NestedCountingEnv(), LastAction())
        assert env.transform.in_keys == [("data", "action")]
        assert env.transform.out_keys == [("data", "last_action")]
        check_env_specs(env)
        policy = CountingEnvCountPolicy(
            action_spec=env.full_action_spec[env.action_key],
            action_key=env.action_key,
        )
        rollout = env.rollout(4, policy=policy, break_when_any_done=False)
        torch.testing.assert_close(
            rollout["next", "data", "last_action"], rollout["data", "action"]
        )

    def test_reset_unlocked_runtime_batch(self):
        env = TransformedEnv(TicTacToeEnv(), LastAction())
        td = env.reset(TensorDict(batch_size=[2]))
        action_feature = env.full_action_spec[env.action_key].shape
        assert td["last_action"].shape == torch.Size([2, *action_feature])
        assert (td["last_action"] == 0).all()
        td = env.rand_step(td)
        assert td["next", "last_action"].shape == torch.Size([2, *action_feature])

    def test_step_does_not_alias_action(self):
        env = TransformedEnv(ContinuousActionVecMockEnv(), LastAction())
        td = env.reset()
        td = env.rand_action(td)
        original = td["action"].clone()
        td = env.step(td)
        remembered = td["next", "last_action"]
        assert remembered is not td["action"]
        td["action"].fill_(123)
        torch.testing.assert_close(remembered, original)


def _make_sim2real_action_env(transform_cls, *args, **kwargs) -> TransformedEnv:
    return TransformedEnv(
        ContinuousActionVecMockEnv(), transform_cls(*args, **kwargs)
    )


class TestActionDelay:
    @pytest.mark.parametrize("delay", [2, (1, 3)])
    @pytest.mark.parametrize("batched", ["single", "serial", "parallel"])
    def test_env_specs(self, delay, batched, maybe_fork_ParallelEnv):
        make_env = partial(_make_sim2real_action_env, ActionDelay, delay)
        if batched == "single":
            env = make_env()
        elif batched == "serial":
            env = SerialEnv(2, make_env)
        else:
            env = maybe_fork_ParallelEnv(2, make_env)
        try:
            check_env_specs(env)
        finally:
            env.close(raise_if_closed=False)

    def test_delays_execution(self):
        # CountingEnv counts the executed actions: with a delay of 2, the
        # first two steps execute the zero-filled queue.
        env = TransformedEnv(CountingEnv(max_steps=10), ActionDelay(2))
        policy = CountingEnvCountPolicy(env.full_action_spec["action"])
        rollout = env.rollout(5, policy=policy)
        assert rollout["next", "observation"].flatten().tolist() == [0, 0, 1, 2, 3]
        # the returned action is the one the policy issued
        assert rollout["action"].all()
        assert rollout["next", "action_queue"][..., -1].all()

    def test_random_delay_per_env(self):
        torch.manual_seed(0)
        env = TransformedEnv(
            CountingEnv(max_steps=20, batch_size=[16]), ActionDelay((0, 3))
        )
        policy = CountingEnvCountPolicy(env.full_action_spec["action"])
        rollout = env.rollout(6, policy=policy)
        delay = rollout["action_delay"]
        assert (delay == delay[:, :1]).all(), "the delay is fixed for an episode"
        assert set(delay[:, 0].tolist()) == {0, 1, 2, 3}
        steps = torch.arange(1, 7)
        expected = (steps - delay).clamp_min(0)
        torch.testing.assert_close(
            rollout["next", "observation"].squeeze(-1), expected.to(torch.int32)
        )

    def test_partial_reset(self):
        env = TransformedEnv(CountingEnv(max_steps=20, batch_size=[2]), ActionDelay(2))
        policy = CountingEnvCountPolicy(env.full_action_spec["action"])
        td = env.rollout(3, policy=policy, return_contiguous=False)[..., -1]
        td = step_mdp(td)
        assert td["action_queue"].all()
        td["_reset"] = torch.tensor([[True], [False]])
        td = env.reset(td)
        assert not td["action_queue"][0].any()
        assert td["action_queue"][1].all()

    def test_nested_key(self):
        env = TransformedEnv(
            NestedCountingEnv(nest_obs_action=True, batch_size=[2], nested_dim=3),
            ActionDelay(1),
        )
        check_env_specs(env)
        assert env.transform.out_keys == [("data", "action_queue")]
        policy = CountingEnvCountPolicy(
            env.full_action_spec[env.action_key], action_key=env.action_key
        )
        rollout = env.rollout(3, policy=policy)
        assert (rollout["next", "data", "states"][:, 0] == 0).all()
        assert (rollout["next", "data", "states"][:, 1:] > 0).all()

    @pytest.mark.parametrize("delay", [0, -1, (3, 1), 1.5])
    def test_invalid_delay(self, delay):
        with pytest.raises((ValueError, TypeError)):
            ActionDelay(delay)


class TestActuatorModel:
    @staticmethod
    def _make_env(transform, num_envs=None):
        # The inner LastAction records the action the base env executes.
        base_env = (
            ContinuousActionVecMockEnv()
            if num_envs is None
            else SerialEnv(num_envs, ContinuousActionVecMockEnv)
        )
        base_env = TransformedEnv(base_env, LastAction(out_keys=["executed_action"]))
        return TransformedEnv(base_env, transform)

    @pytest.mark.parametrize("gain", [0.5, (0.2, 0.4)])
    @pytest.mark.parametrize("batched", ["single", "serial", "parallel"])
    def test_env_specs(self, gain, batched, maybe_fork_ParallelEnv):
        make_env = partial(_make_sim2real_action_env, ActuatorModel, gain)
        if batched == "single":
            env = make_env()
        elif batched == "serial":
            env = SerialEnv(2, make_env)
        else:
            env = maybe_fork_ParallelEnv(2, make_env)
        try:
            check_env_specs(env)
        finally:
            env.close(raise_if_closed=False)

    def test_first_order_lag(self):
        env = self._make_env(ActuatorModel(0.25))
        policy = CountingEnvCountPolicy(env.full_action_spec["action"])
        rollout = env.rollout(4, policy=policy)
        expected = 1 - 0.75 ** torch.arange(1, 5, dtype=torch.float32)
        expected = expected.unsqueeze(-1).expand(4, 7)
        torch.testing.assert_close(rollout["next", "applied_action"], expected)
        torch.testing.assert_close(rollout["next", "executed_action"], expected)
        assert (rollout["action"] == 1).all()

    def test_rate_limit_and_default(self):
        env = self._make_env(ActuatorModel(max_delta=0.25, default=-1.0))
        assert env.reset()["applied_action"].eq(-1).all()
        policy = CountingEnvCountPolicy(env.full_action_spec["action"])
        rollout = env.rollout(4, policy=policy)
        expected = torch.tensor([-0.75, -0.5, -0.25, 0.0]).unsqueeze(-1).expand(4, 7)
        torch.testing.assert_close(rollout["next", "executed_action"], expected)

    def test_random_gain(self):
        env = self._make_env(ActuatorModel((0.2, 0.4)), num_envs=8)
        policy = CountingEnvCountPolicy(env.full_action_spec["action"])
        rollout = env.rollout(2, policy=policy)
        gain = rollout["actuator_gain"][:, 0]
        assert ((gain >= 0.2) & (gain <= 0.4)).all()
        assert gain.unique().numel() > 1
        # from a zero state, the first applied action is gain * command
        torch.testing.assert_close(
            rollout["next", "executed_action"][:, 0],
            gain.unsqueeze(-1).expand(8, 7),
        )

    def test_composes_after_delay(self):
        # Inverse transforms run last-to-first: the delayed command reaches
        # the actuator.
        env = self._make_env(Compose(ActuatorModel(0.5), ActionDelay(1)))
        policy = CountingEnvCountPolicy(env.full_action_spec["action"])
        rollout = env.rollout(3, policy=policy)
        expected = torch.tensor([0.0, 0.5, 0.75]).unsqueeze(-1).expand(3, 7)
        torch.testing.assert_close(rollout["next", "executed_action"], expected)

    def test_rejects_discrete_actions(self):
        env = TransformedEnv(CountingEnv(), ActuatorModel(0.5))
        with pytest.raises(TypeError, match="floating-point action"):
            env.observation_spec

    @pytest.mark.parametrize("gain", [0.0, 1.5, (0.5, 0.2)])
    def test_invalid_gain(self, gain):
        with pytest.raises(ValueError):
            ActuatorModel(gain)


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
