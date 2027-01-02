# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import contextlib
import functools

import pytest
import torch
from packaging import version
from pyvers import implement_for

from tensordict import assert_allclose_td, TensorDict
from tensordict.nn import (
    InteractionType,
    set_composite_lp_aggregate,
    TensorDictModule,
    TensorDictModule as Mod,
    TensorDictSequential as Seq,
)
from torch import nn

from torchrl.envs import GymEnv, InitTracker, SerialEnv
from torchrl.envs.libs.gym import _has_gym
from torchrl.envs.transforms import TransformedEnv
from torchrl.modules import (
    GRUModule,
    LSTMModule,
    NormalParamExtractor,
    OneHotCategorical,
    set_recurrent_mode,
    TanhNormal,
)
from torchrl.modules.models.models import MLP
from torchrl.modules.tensordict_module.actors import ProbabilisticActor
from torchrl.objectives import A2CLoss, ClipPPOLoss, ReinforceLoss, ValueEstimators
from torchrl.objectives.common import LossModule
from torchrl.objectives.value.advantages import (
    GAE,
    TD0Estimator,
    TD1Estimator,
    TDLambdaEstimator,
    VTrace,
)
from torchrl.objectives.value.functional import (
    generalized_advantage_estimate,
    td0_advantage_estimate,
    td1_advantage_estimate,
    td_lambda_advantage_estimate,
    vec_generalized_advantage_estimate,
    vec_td1_advantage_estimate,
    vec_td_lambda_advantage_estimate,
    vtrace_advantage_estimate,
)
from torchrl.objectives.value.utils import _custom_conv1d, _make_gammas_tensor

from torchrl.testing import (  # noqa
    call_value_nets as _call_value_nets,
    dtype_fixture,
    get_available_devices,
    get_default_devices,
    PENDULUM_VERSIONED,
)

_TORCH_VERSION = version.parse(version.parse(torch.__version__).base_version)

_VALUE_CHUNK_KWARGS = [
    {"value_chunk_size": 3},
    {"num_chunks": 3},
    {"num_chunk": 3},
    {"value_chunk_size": 3, "value_chunk_dim": 1},
    {"num_chunks": 3, "value_chunk_dim": 1},
]


class TestValues:
    @implement_for("torch", None, "2.7", compilable=True)
    @pytest.mark.parametrize(
        "estimator_cls,kwargs",
        [
            (TD0Estimator, {"gamma": 0.9}),
            (TD1Estimator, {"gamma": 0.9}),
            (TDLambdaEstimator, {"gamma": 0.9, "lmbda": 0.95}),
            (GAE, {"gamma": 0.9, "lmbda": 0.95}),
        ],
    )
    @pytest.mark.parametrize("shifted", [False, True])
    @pytest.mark.parametrize("deactivate_vmap", [False])
    @pytest.mark.parametrize("chunk_kwargs", _VALUE_CHUNK_KWARGS)
    def test_chunked_value_calls_match_unchunked(
        self, estimator_cls, kwargs, shifted, deactivate_vmap, chunk_kwargs
    ):
        self._test_chunked_value_calls_match_unchunked(
            estimator_cls, kwargs, shifted, deactivate_vmap, chunk_kwargs
        )

    @implement_for("torch", "2.7", compilable=True)
    @pytest.mark.parametrize(
        "estimator_cls,kwargs",
        [
            (TD0Estimator, {"gamma": 0.9}),
            (TD1Estimator, {"gamma": 0.9}),
            (TDLambdaEstimator, {"gamma": 0.9, "lmbda": 0.95}),
            (GAE, {"gamma": 0.9, "lmbda": 0.95}),
        ],
    )
    @pytest.mark.parametrize("shifted", [False, True])
    @pytest.mark.parametrize("deactivate_vmap", [False, True])
    @pytest.mark.parametrize("chunk_kwargs", _VALUE_CHUNK_KWARGS)
    def test_chunked_value_calls_match_unchunked(  # noqa: F811
        self, estimator_cls, kwargs, shifted, deactivate_vmap, chunk_kwargs
    ):
        self._test_chunked_value_calls_match_unchunked(
            estimator_cls, kwargs, shifted, deactivate_vmap, chunk_kwargs
        )

    def _test_chunked_value_calls_match_unchunked(
        self, estimator_cls, kwargs, shifted, deactivate_vmap, chunk_kwargs
    ):
        torch.manual_seed(0)
        value_net = TensorDictModule(
            nn.Linear(3, 1),
            in_keys=["obs"],
            out_keys=["state_value"],
        )
        td = TensorDict(
            {
                "obs": torch.randn(4, 5, 3),
                "next": {
                    "obs": torch.randn(4, 5, 3),
                    "reward": torch.randn(4, 5, 1),
                    "done": torch.zeros(4, 5, 1, dtype=torch.bool),
                    "terminated": torch.zeros(4, 5, 1, dtype=torch.bool),
                },
            },
            [4, 5],
        )
        td["next", "done"][:, -1] = True
        td["next", "terminated"][:, -1] = True

        unchunked = estimator_cls(
            **kwargs,
            value_network=value_net,
            shifted=shifted,
            deactivate_vmap=deactivate_vmap,
        )
        chunked = estimator_cls(
            **kwargs,
            value_network=value_net,
            shifted=shifted,
            deactivate_vmap=deactivate_vmap,
            **chunk_kwargs,
        )

        expected = unchunked(td.clone())
        actual = chunked(td.clone())
        torch.testing.assert_close(actual["advantage"], expected["advantage"])
        torch.testing.assert_close(actual["value_target"], expected["value_target"])

    def test_value_chunk_options_are_mutually_exclusive(self):
        value_net = TensorDictModule(
            nn.Linear(3, 1),
            in_keys=["obs"],
            out_keys=["state_value"],
        )
        with pytest.raises(ValueError, match="value_chunk_size and num_chunks"):
            GAE(
                gamma=0.9,
                lmbda=0.95,
                value_network=value_net,
                value_chunk_size=3,
                num_chunks=2,
            )
        with pytest.raises(ValueError, match="num_chunks and num_chunk"):
            GAE(
                gamma=0.9,
                lmbda=0.95,
                value_network=value_net,
                num_chunks=2,
                num_chunk=3,
            )

    def test_num_chunks_splits_into_requested_number_of_chunks(self):
        value_net = TensorDictModule(
            nn.Linear(3, 1),
            in_keys=["obs"],
            out_keys=["state_value"],
        )
        estimator = GAE(
            gamma=0.9,
            lmbda=0.95,
            value_network=value_net,
            num_chunks=3,
        )
        td = TensorDict({"obs": torch.randn(4, 3)}, [4])
        assert len(estimator._split_value_net_input(td)) == 3
        empty_td = TensorDict({"obs": torch.randn(0, 3)}, [0])
        assert estimator._split_value_net_input(empty_td) == (empty_td,)

    def test_value_chunk_dim_is_supported_and_validated(self):
        value_net = TensorDictModule(
            nn.Linear(3, 1),
            in_keys=["obs"],
            out_keys=["state_value"],
        )
        estimator = GAE(
            gamma=0.9,
            lmbda=0.95,
            value_network=value_net,
            num_chunks=3,
            value_chunk_dim=1,
        )
        td = TensorDict({"obs": torch.randn(4, 5, 3)}, [4, 5])
        chunks = estimator._split_value_net_input(td)
        assert [chunk.batch_size for chunk in chunks] == [
            torch.Size([4, 2]),
            torch.Size([4, 2]),
            torch.Size([4, 1]),
        ]

        bad_estimator = GAE(
            gamma=0.9,
            lmbda=0.95,
            value_network=value_net,
            num_chunks=3,
            value_chunk_dim=2,
        )
        with pytest.raises(ValueError, match="value_chunk_dim"):
            bad_estimator._split_value_net_input(td)

    @implement_for("torch", None, "2.7", compilable=True)
    @pytest.mark.parametrize("vectorized", [False, True])
    @pytest.mark.parametrize("deactivate_vmap", [False])
    @pytest.mark.parametrize("method", ["forward", "value_estimate"])
    @pytest.mark.parametrize("chunk_kwargs", _VALUE_CHUNK_KWARGS)
    def test_gae_chunked_functional_calls_match_unchunked(
        self, vectorized, deactivate_vmap, method, chunk_kwargs
    ):
        self._test_gae_chunked_functional_calls_match_unchunked(
            vectorized, deactivate_vmap, method, chunk_kwargs
        )

    @implement_for("torch", "2.7", compilable=True)
    @pytest.mark.parametrize("vectorized", [False, True])
    @pytest.mark.parametrize("deactivate_vmap", [False, True])
    @pytest.mark.parametrize("method", ["forward", "value_estimate"])
    @pytest.mark.parametrize("chunk_kwargs", _VALUE_CHUNK_KWARGS)
    def test_gae_chunked_functional_calls_match_unchunked(  # noqa: F811
        self, vectorized, deactivate_vmap, method, chunk_kwargs
    ):
        self._test_gae_chunked_functional_calls_match_unchunked(
            vectorized, deactivate_vmap, method, chunk_kwargs
        )

    def _test_gae_chunked_functional_calls_match_unchunked(
        self, vectorized, deactivate_vmap, method, chunk_kwargs
    ):
        torch.manual_seed(0)
        value_net = TensorDictModule(
            nn.Linear(3, 1),
            in_keys=["obs"],
            out_keys=["state_value"],
        )
        td = TensorDict(
            {
                "obs": torch.randn(4, 5, 3),
                "next": {
                    "obs": torch.randn(4, 5, 3),
                    "reward": torch.randn(4, 5, 1),
                    "done": torch.zeros(4, 5, 1, dtype=torch.bool),
                    "terminated": torch.zeros(4, 5, 1, dtype=torch.bool),
                },
            },
            [4, 5],
        )
        td["next", "done"][:, -1] = True
        td["next", "terminated"][:, -1] = True
        params = TensorDict.from_module(value_net)
        target_params = params.clone(False)

        unchunked = GAE(
            gamma=0.9,
            lmbda=0.95,
            value_network=value_net,
            vectorized=vectorized,
            deactivate_vmap=deactivate_vmap,
        )
        chunked = GAE(
            gamma=0.9,
            lmbda=0.95,
            value_network=value_net,
            vectorized=vectorized,
            deactivate_vmap=deactivate_vmap,
            **chunk_kwargs,
        )
        if method == "forward":
            expected = unchunked(td.clone(), params=params, target_params=target_params)
            actual = chunked(td.clone(), params=params, target_params=target_params)
            torch.testing.assert_close(actual["advantage"], expected["advantage"])
            torch.testing.assert_close(actual["value_target"], expected["value_target"])
        else:
            expected = unchunked.value_estimate(
                td.clone(), params=params, target_params=target_params
            )
            actual = chunked.value_estimate(
                td.clone(), params=params, target_params=target_params
            )
            torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize(
        "estimator_cls,kwargs",
        [
            (TD0Estimator, {"gamma": 0.9}),
            (TD1Estimator, {"gamma": 0.9}),
            (TDLambdaEstimator, {"gamma": 0.9, "lmbda": 0.95}),
            (GAE, {"gamma": 0.9, "lmbda": 0.95}),
        ],
    )
    @pytest.mark.parametrize("shifted", [False, True])
    def test_nan_next_obs_at_done_is_safe(self, estimator_cls, kwargs, shifted):
        """``("next", obs)`` may be ``NaN`` at trajectory ends.

        That happens by design when the buffer is fed by
        :class:`~torchrl.collectors.Collector` configured with
        ``compact_obs=True`` and rehydrated via
        :class:`~torchrl.envs.transforms.NextStateReconstructor`. Without the
        sanitizer in
        :meth:`~torchrl.objectives.value.advantages.ValueEstimatorBase._call_value_nets`,
        ``V(NaN) = NaN`` propagates through the TD / GAE kernels because
        ``0 * NaN = NaN`` in IEEE 754 (the canonical ``(1 - done) * V_next``
        masking does not save us). Assert that the advantage and value target
        are finite everywhere, and that the terminated step gets the
        no-bootstrap target ``reward - V(s)``.
        """
        torch.manual_seed(0)
        value_net = TensorDictModule(
            nn.Linear(3, 1, bias=False),
            in_keys=["obs"],
            out_keys=["state_value"],
        )
        B, T, F = 2, 5, 3
        obs = torch.randn(B, T, F)
        next_obs = torch.empty(B, T, F)
        next_obs[:, :-1] = obs[:, 1:]
        next_obs[:, -1] = float("nan")  # mimic NextStateReconstructor at traj end
        done = torch.zeros(B, T, 1, dtype=torch.bool)
        done[:, -1] = True
        reward = torch.ones(B, T, 1)
        td = TensorDict(
            {
                "obs": obs,
                "next": {
                    "obs": next_obs,
                    "reward": reward,
                    "done": done.clone(),
                    "terminated": done.clone(),
                },
            },
            [B, T],
        )

        est = estimator_cls(**kwargs, value_network=value_net, shifted=shifted)
        out = est(td.clone())
        adv = out["advantage"]
        vt = out["value_target"]
        assert torch.isfinite(adv).all(), f"advantage contains non-finite: {adv}"
        assert torch.isfinite(vt).all(), f"value_target contains non-finite: {vt}"

        # At the terminated step the bootstrap is masked out: value_target
        # equals reward (advantage = reward - V(s)). Use the (uncorrupted)
        # raw value net to compute the expected V(s) at the last step.
        with torch.no_grad():
            v_s = value_net(td[..., -1].clone()).get("state_value")
        torch.testing.assert_close(vt[..., -1, :], reward[..., -1, :])
        torch.testing.assert_close(adv[..., -1, :], reward[..., -1, :] - v_s)

    @pytest.mark.parametrize(
        "estimator_cls,kwargs",
        [
            (TD0Estimator, {"gamma": 0.9}),
            (TD1Estimator, {"gamma": 0.9}),
            (TDLambdaEstimator, {"gamma": 0.9, "lmbda": 0.95}),
            (GAE, {"gamma": 0.9, "lmbda": 0.95}),
        ],
    )
    def test_missing_next_obs_shifted_is_safe(self, estimator_cls, kwargs):
        torch.manual_seed(0)
        value_net = TensorDictModule(
            nn.Linear(3, 1, bias=False),
            in_keys=["obs"],
            out_keys=["state_value"],
        )
        B, T, F = 2, 5, 3
        obs = torch.randn(B, T, F)
        done = torch.zeros(B, T, 1, dtype=torch.bool)
        done[:, 2] = True
        done[:, -1] = True
        reward = torch.ones(B, T, 1)
        td_missing_next = TensorDict(
            {
                "obs": obs,
                "next": {
                    "reward": reward,
                    "done": done.clone(),
                    "terminated": done.clone(),
                },
            },
            [B, T],
        )

        next_obs = torch.empty_like(obs)
        next_obs[:, :-1] = obs[:, 1:]
        next_obs[:, -1] = float("nan")
        next_obs[done.expand_as(next_obs)] = float("nan")
        td_reference = td_missing_next.clone()
        td_reference["next", "obs"] = next_obs

        est = estimator_cls(**kwargs, value_network=value_net, shifted=True)
        td_actual = td_missing_next.clone()
        actual = est(td_actual)
        expected = est(td_reference.clone())

        assert td_actual.get(("next", "obs"), default=None) is None
        torch.testing.assert_close(actual["advantage"], expected["advantage"])
        torch.testing.assert_close(actual["value_target"], expected["value_target"])
        assert torch.isfinite(actual["advantage"]).all()
        assert torch.isfinite(actual["value_target"]).all()

    def test_shifted_gae_accepts_noncanonical_strides(self):
        torch.manual_seed(0)
        value_net = TensorDictModule(
            nn.Linear(3, 1, bias=False),
            in_keys=["obs"],
            out_keys=["state_value"],
        )
        B, T, F = 2, 5, 3
        obs = torch.randn(B, T, F)
        done = torch.zeros(B, T, 1, dtype=torch.bool)
        done[:, -1] = True
        reward = torch.ones(B, T, 1)
        td = TensorDict(
            {
                "obs": obs,
                "next": {
                    "obs": torch.randn(B, T, F),
                    "reward": reward,
                    "done": done.clone(),
                    "terminated": done.clone(),
                },
            },
            [B, T],
        ).transpose(0, 1)

        assert not td["obs"].is_contiguous()
        est = GAE(gamma=0.9, lmbda=0.95, value_network=value_net, shifted=True)
        out = est(td)
        assert torch.isfinite(out["advantage"]).all()
        assert torch.isfinite(out["value_target"]).all()

    @pytest.mark.skipif(not _has_gym, reason="requires gym")
    def test_gae_multi_done(self):

        # constants
        batch_size = 10
        seq_size = 5
        n_dims = batch_size
        gamma = 0.99
        lmbda = 0.98

        env = SerialEnv(
            batch_size, [functools.partial(GymEnv, "CartPole-v1")] * batch_size
        )
        obs_size = env.full_observation_spec[env.observation_keys[0]].shape[-1]

        td = env.rollout(seq_size, break_when_any_done=False)
        # make the magic happen: swap dims and create an artificial ndim done state
        done = td["next", "done"].transpose(0, -1)
        terminated = td["next", "terminated"].transpose(0, -1)
        reward = td["next", "reward"].transpose(0, -1)
        td = td[:1]
        td["next", "done"] = done
        td["next", "terminated"] = terminated
        td["next", "reward"] = reward

        critic = TensorDictModule(
            nn.Linear(obs_size, n_dims),
            in_keys=[("observation",)],
            out_keys=[("state_value",)],
        )

        gae_shifted = GAE(gamma=gamma, lmbda=lmbda, value_network=critic, shifted=True)
        gae_no_shifted = GAE(
            gamma=gamma, lmbda=lmbda, value_network=critic, shifted=False
        )

        torch.testing.assert_close(
            gae_shifted(td.clone())["advantage"],
            gae_no_shifted(td.clone())["advantage"],
        )

    @pytest.mark.skipif(not _has_gym, reason="requires gym")
    @pytest.mark.parametrize("module", ["lstm", "gru"])
    @pytest.mark.parametrize("vectorized", [False, True])
    def test_gae_recurrent(self, module, vectorized):
        # Checks that shifted=True and False produce the same advantages
        # when an RNN value net is used, across both vectorized and
        # non-vectorized GAE — vectorized and shifted are orthogonal and
        # should all agree.
        env = SerialEnv(
            2,
            [
                functools.partial(
                    TransformedEnv, GymEnv(PENDULUM_VERSIONED()), InitTracker()
                )
                for _ in range(2)
            ],
        )
        env.set_seed(0)
        torch.manual_seed(0)
        if module == "lstm":
            recurrent_module = LSTMModule(
                input_size=env.observation_spec["observation"].shape[-1],
                hidden_size=64,
                in_keys=["observation", "rs_h", "rs_c"],
                out_keys=["intermediate", ("next", "rs_h"), ("next", "rs_c")],
                python_based=True,
                dropout=0,
            )
        elif module == "gru":
            recurrent_module = GRUModule(
                input_size=env.observation_spec["observation"].shape[-1],
                hidden_size=64,
                in_keys=["observation", "rs_h"],
                out_keys=["intermediate", ("next", "rs_h")],
                python_based=True,
                dropout=0,
            )
        else:
            raise NotImplementedError
        recurrent_module.eval()
        mlp_value = MLP(num_cells=[64], out_features=1)
        value_net = Seq(
            recurrent_module,
            Mod(mlp_value, in_keys=["intermediate"], out_keys=["state_value"]),
        )
        mlp_policy = MLP(num_cells=[64], out_features=1)
        policy_net = Seq(
            recurrent_module,
            Mod(mlp_policy, in_keys=["intermediate"], out_keys=["action"]),
        )
        env = env.append_transform(recurrent_module.make_tensordict_primer())
        vals = env.rollout(1000, policy_net, break_when_any_done=False)
        value_net(vals.copy())

        # Shifted
        gae_shifted = GAE(
            gamma=0.9,
            lmbda=0.99,
            value_network=value_net,
            shifted=True,
            shifted_budget=vals.shape[-1],
            vectorized=vectorized,
        )
        with set_recurrent_mode(True):
            r0 = gae_shifted(vals.copy())
        a0 = r0["advantage"]

        gae = GAE(
            gamma=0.9,
            lmbda=0.99,
            value_network=value_net,
            shifted=False,
            vectorized=vectorized,
            deactivate_vmap=True,
        )
        with pytest.raises(
            NotImplementedError,
            match="This implementation is not supported for torch<2.7",
        ) if torch.__version__ < "2.7" else contextlib.nullcontext():
            with set_recurrent_mode(True):
                r1 = gae(vals.copy())
            a1 = r1["advantage"]
            torch.testing.assert_close(a0, a1)

    @staticmethod
    def _build_recurrent_gae_case(module, batched, shifted=False):
        torch.manual_seed(0)
        time, obs_dim, hidden = 5, 3, 4
        batch_size = [2, time] if batched else [time]
        state_shape = [*batch_size, 1, hidden]
        if module == "gru":
            recurrent_module = GRUModule(
                input_size=obs_dim,
                hidden_size=hidden,
                in_keys=["observation", ("recurrent", "h")],
                out_keys=["features", ("next", "recurrent", "h")],
            )
            state_names = ["h"]
        else:
            recurrent_module = LSTMModule(
                input_size=obs_dim,
                hidden_size=hidden,
                in_keys=[
                    "observation",
                    ("recurrent", "h"),
                    ("recurrent", "c"),
                ],
                out_keys=[
                    "features",
                    ("next", "recurrent", "h"),
                    ("next", "recurrent", "c"),
                ],
            )
            state_names = ["h", "c"]
        value_network = Seq(
            recurrent_module,
            Mod(nn.Linear(hidden, 1), ["features"], ["state_value"]),
        )
        is_init = torch.zeros(*batch_size, 1, dtype=torch.bool)
        is_init[..., 0, 0] = True
        valid = torch.ones(batch_size, dtype=torch.bool)
        valid[..., -1] = False
        if batched:
            groups = torch.arange(batch_size[0]).unsqueeze(-1).expand(batch_size)
        else:
            groups = torch.zeros(batch_size, dtype=torch.long)
        state = {name: torch.zeros(state_shape) for name in state_names}
        next_state = {name: torch.zeros(state_shape) for name in state_names}
        tensordict = TensorDict(
            {
                "observation": torch.randn(*batch_size, obs_dim),
                "is_init": is_init,
                "recurrent": state,
                "collector": {"mask": valid},
                "metadata": {"task_id": groups},
                "next": {
                    "observation": torch.randn(*batch_size, obs_dim),
                    "is_init": torch.zeros_like(is_init),
                    "recurrent": next_state,
                    "reward": torch.randn(*batch_size, 1),
                    "done": torch.zeros(*batch_size, 1, dtype=torch.bool),
                    "terminated": torch.zeros(*batch_size, 1, dtype=torch.bool),
                },
            },
            batch_size,
        )
        tensordict.refine_names(*([None] if batched else []), "time")
        estimator = GAE.for_recurrent(
            gamma=0.99,
            lmbda=0.95,
            value_network=value_network,
            shifted=shifted,
            group_key=("metadata", "task_id"),
            valid=("collector", "mask"),
        )
        return estimator, tensordict, valid, groups

    @pytest.mark.parametrize(
        "module,batched,shifted",
        [
            ("gru", False, False),
            ("lstm", False, False),
            ("gru", True, False),
            ("lstm", True, False),
            ("gru", True, True),
        ],
    )
    def test_gae_for_recurrent(self, module, batched, shifted):
        estimator, tensordict, valid, groups = self._build_recurrent_gae_case(
            module, batched, shifted
        )

        with set_recurrent_mode(True), torch.no_grad():
            output = estimator(tensordict)

        assert estimator.shifted is shifted
        assert estimator.deactivate_vmap
        assert estimator.average_gae
        assert estimator.time_dim is None
        assert estimator.tensor_keys.valid == ("collector", "mask")
        advantage = output["advantage"].squeeze(-1)
        assert torch.isfinite(advantage).all()
        assert not advantage[~valid].any()
        for group in groups.unique():
            mask = valid & (groups == group)
            torch.testing.assert_close(advantage[mask].mean(), torch.zeros(()))

    @pytest.mark.parametrize("missing_key", ["is_init", ("recurrent", "h")])
    def test_gae_for_recurrent_missing_input(self, missing_key):
        estimator, tensordict, _, _ = self._build_recurrent_gae_case(
            "gru", batched=True
        )
        tensordict.del_(missing_key)

        with pytest.raises(KeyError, match="missing keys"):
            estimator(tensordict)

    def test_gae_for_recurrent_requires_time_last(self):
        estimator, tensordict, _, _ = self._build_recurrent_gae_case(
            "gru", batched=True
        )
        tensordict = tensordict.transpose(0, 1)

        with pytest.raises(RuntimeError, match="time to be the last batch dimension"):
            estimator(tensordict)

    def _build_shifted_test_td(self, *, with_internal_done: bool):
        """Build a rollout-shaped tensordict for shifted-mode tests."""
        B, T, obs_dim = 4, 8, 6
        all_obs = torch.randn(B, T + 1, obs_dim)
        obs = all_obs[:, :T].clone()
        next_obs = all_obs[:, 1:].clone()
        reward = torch.randn(B, T, 1)
        done = torch.zeros(B, T, 1, dtype=torch.bool)
        terminated = torch.zeros(B, T, 1, dtype=torch.bool)
        if with_internal_done:
            done[0, 3, 0] = True
            next_obs[0, 3] = torch.randn(obs_dim)
        done[:, -1, 0] = True
        td = TensorDict(
            {
                "observation": obs,
                "next": TensorDict(
                    {
                        "observation": next_obs,
                        "reward": reward,
                        "done": done,
                        "terminated": terminated,
                        "truncated": done & ~terminated,
                    },
                    batch_size=[B, T],
                ),
            },
            batch_size=[B, T],
        )
        td.refine_names(..., "time")
        return td, obs_dim

    def test_gae_shifted_requires_bool(self):
        torch.manual_seed(0)
        _, obs_dim = self._build_shifted_test_td(with_internal_done=True)
        value_net = TensorDictModule(
            nn.Linear(obs_dim, 1),
            in_keys=["observation"],
            out_keys=["state_value"],
        )
        with pytest.raises(ValueError, match="shifted must be a boolean"):
            GAE(
                gamma=0.9,
                lmbda=0.95,
                value_network=value_net,
                shifted="unexpected",
            )

    def test_gae_shifted_true_uses_budgeted_backend(self):
        torch.manual_seed(0)
        td, obs_dim = self._build_shifted_test_td(with_internal_done=True)
        value_net = TensorDictModule(
            nn.Linear(obs_dim, 1),
            in_keys=["observation"],
            out_keys=["state_value"],
        )
        gae = GAE(gamma=0.9, lmbda=0.95, value_network=value_net, shifted=True)
        out = gae(td.copy())
        assert gae.shifted is True
        assert out["shifted_valid"].shape == td.shape

    def _shifted_reference(self, td, shifted_budget=1):
        done = td["next", "done"]
        terminated = td["next", "terminated"]
        reset = done.squeeze(-1) & ~terminated.squeeze(-1)
        reset = reset.clone()
        reset[..., -1] = False
        reset_cs = reset.to(torch.long).cumsum(-1)
        reset_before = torch.cat(
            [reset_cs.new_zeros((*reset.shape[:-1], 1)), reset_cs[..., :-1]], -1
        )
        root_slot = torch.arange(reset.shape[-1], device=reset.device) + reset_before
        valid = root_slot + 1 < reset.shape[-1] + shifted_budget
        next_valid = torch.cat(
            [valid[..., 1:], valid.new_ones((*valid.shape[:-1], 1))], -1
        )
        last_valid = valid & ~next_valid
        td = td.clone()
        done = done.clone()
        done[last_valid] = True
        td["next", "done"] = done
        return td, valid

    @pytest.mark.parametrize("reset_steps", [[2], [1, 3]])
    @pytest.mark.parametrize("shifted_budget", [1, 2])
    def test_gae_shifted_retained_matches_unshifted(self, reset_steps, shifted_budget):
        torch.manual_seed(0)
        B, T, obs_dim = 2, 6, 6
        all_obs = torch.randn(B, T + 1, obs_dim)
        obs = all_obs[:, :T].clone()
        next_obs = all_obs[:, 1:].clone()
        done = torch.zeros(B, T, 1, dtype=torch.bool)
        for reset_step in reset_steps:
            done[:, reset_step, 0] = True
            next_obs[:, reset_step] = torch.randn(B, obs_dim)
        done[:, -1, 0] = True
        terminated = torch.zeros_like(done)
        reward = torch.randn(B, T, 1)
        td = TensorDict(
            {
                "observation": obs,
                "next": TensorDict(
                    {
                        "observation": next_obs,
                        "reward": reward,
                        "done": done,
                        "terminated": terminated,
                    },
                    [B, T],
                ),
            },
            [B, T],
        )
        value_net = TensorDictModule(
            nn.Linear(obs_dim, 1),
            in_keys=["observation"],
            out_keys=["state_value"],
        )
        ref_td, valid = self._shifted_reference(td, shifted_budget=shifted_budget)
        gae_unshifted = GAE(
            gamma=0.9,
            lmbda=0.95,
            value_network=value_net,
            shifted=False,
        )
        gae_drop = GAE(
            gamma=0.9,
            lmbda=0.95,
            value_network=value_net,
            shifted=True,
            shifted_budget=shifted_budget,
        )
        ref_td = gae_unshifted(ref_td)
        ref = ref_td["advantage"]
        out = gae_drop(td.clone())
        mask = valid.unsqueeze(-1)
        torch.testing.assert_close(out["advantage"][mask], ref[mask])
        torch.testing.assert_close(
            out["value_target"][mask], ref_td["value_target"][mask]
        )
        assert out["shifted_valid"].equal(valid)
        internal_resets = done.squeeze(-1) & ~terminated.squeeze(-1)
        internal_resets = internal_resets.clone()
        internal_resets[..., -1] = False
        expected_drops = (internal_resets.sum(-1) + 1 - shifted_budget).clamp_min(0)
        assert (~valid).sum() == expected_drops.sum()
        assert (out["advantage"][~mask] == 0).all()

    @pytest.mark.parametrize(
        "estimator,kwargs",
        [
            (TD0Estimator, {}),
            (TD1Estimator, {}),
            (TDLambdaEstimator, {"lmbda": 0.95}),
            (GAE, {"lmbda": 0.95}),
        ],
    )
    def test_shifted_keeps_termination_on_last_retained_step(self, estimator, kwargs):
        # A truncation at t=1 uses up the shifted budget, so the last transition
        # (t=5) is dropped and t=4 becomes the last retained step. t=4 is a real
        # termination: its target must not bootstrap from the terminal state.
        torch.manual_seed(0)
        B, T, obs_dim = 2, 6, 6
        all_obs = torch.randn(B, T + 1, obs_dim)
        obs = all_obs[:, :T].clone()
        next_obs = all_obs[:, 1:].clone()
        done = torch.zeros(B, T, 1, dtype=torch.bool)
        for reset_step in (1, 4):
            done[:, reset_step, 0] = True
            next_obs[:, reset_step] = torch.randn(B, obs_dim)
        terminated = torch.zeros_like(done)
        terminated[:, 4, 0] = True
        td = TensorDict(
            {
                "observation": obs,
                "next": TensorDict(
                    {
                        "observation": next_obs,
                        "reward": torch.randn(B, T, 1),
                        "done": done,
                        "terminated": terminated,
                    },
                    [B, T],
                ),
            },
            [B, T],
        )
        value_net = TensorDictModule(
            nn.Linear(obs_dim, 1),
            in_keys=["observation"],
            out_keys=["state_value"],
        )
        ref = estimator(gamma=0.9, value_network=value_net, shifted=False, **kwargs)(
            td.clone()
        )
        out = estimator(gamma=0.9, value_network=value_net, shifted=True, **kwargs)(
            td.clone()
        )
        valid = out["shifted_valid"]
        assert not valid[:, -1].any() and valid[:, :-1].all()
        mask = valid.unsqueeze(-1)
        torch.testing.assert_close(out["value_target"][mask], ref["value_target"][mask])
        torch.testing.assert_close(out["advantage"][mask], ref["advantage"][mask])

    def test_gae_shifted_terminal_done_does_not_drop_samples(self):
        torch.manual_seed(0)
        B, T, obs_dim = 2, 6, 6
        all_obs = torch.randn(B, T + 1, obs_dim)
        obs = all_obs[:, :T].clone()
        next_obs = all_obs[:, 1:].clone()
        done = torch.zeros(B, T, 1, dtype=torch.bool)
        done[:, 2, 0] = True
        done[:, -1, 0] = True
        terminated = done.clone()
        reward = torch.randn(B, T, 1)
        td = TensorDict(
            {
                "observation": obs,
                "next": TensorDict(
                    {
                        "observation": next_obs,
                        "reward": reward,
                        "done": done,
                        "terminated": terminated,
                    },
                    [B, T],
                ),
            },
            [B, T],
        )
        value_net = TensorDictModule(
            nn.Linear(obs_dim, 1),
            in_keys=["observation"],
            out_keys=["state_value"],
        )
        gae_unshifted = GAE(
            gamma=0.9,
            lmbda=0.95,
            value_network=value_net,
            shifted=False,
        )
        gae_shifted = GAE(
            gamma=0.9,
            lmbda=0.95,
            value_network=value_net,
            shifted=True,
        )
        ref = gae_unshifted(td.clone())
        out = gae_shifted(td.clone())
        assert out["shifted_valid"].all()
        torch.testing.assert_close(out["advantage"], ref["advantage"])
        torch.testing.assert_close(out["value_target"], ref["value_target"])

    @pytest.mark.parametrize("shifted_budget", [1, 2])
    def test_gae_shifted_mixed_terminal_truncation_per_row(self, shifted_budget):
        # Mixed-reset regression: each row in the batch carries a different
        # internal-reset pattern. Only ``done & ~terminated`` (truncations)
        # consume ``shifted_budget``; rows with terminal-only or no internal
        # resets must retain every sample, and rows with truncations must
        # drop exactly ``max(0, n_trunc + 1 - budget)`` samples from the
        # tail. On the retained mask, advantages must match the shifted=False
        # reference computed on the forward-shifted td bit-exactly.
        torch.manual_seed(0)
        B, T, obs_dim = 4, 8, 4
        dtype = torch.float64
        all_obs = torch.randn(B, T + 1, obs_dim, dtype=dtype)
        obs = all_obs[:, :T].clone()
        next_obs = all_obs[:, 1:].clone()
        done = torch.zeros(B, T, 1, dtype=torch.bool)
        terminated = torch.zeros(B, T, 1, dtype=torch.bool)
        # Row 0: 2 truncations at t=2, t=5. Decouple next_obs at truncation
        # positions (env returned the pre-reset obs).
        done[0, 2, 0] = True
        next_obs[0, 2] = torch.randn(obs_dim, dtype=dtype)
        done[0, 5, 0] = True
        next_obs[0, 5] = torch.randn(obs_dim, dtype=dtype)
        # Row 1: 2 terminations at t=2, t=5. V_next is masked by
        # (1 - terminated) so leaving next_obs[t]==obs[t+1] is fine.
        done[1, 2, 0] = True
        terminated[1, 2, 0] = True
        done[1, 5, 0] = True
        terminated[1, 5, 0] = True
        # Row 2: no internal resets, only the final rollout-boundary done.
        # Row 3: mixed - truncation at t=2, termination at t=5.
        done[3, 2, 0] = True
        next_obs[3, 2] = torch.randn(obs_dim, dtype=dtype)
        done[3, 5, 0] = True
        terminated[3, 5, 0] = True
        done[:, -1, 0] = True
        terminated[:, -1, 0] = True
        reward = torch.randn(B, T, 1, dtype=dtype)
        td = TensorDict(
            {
                "observation": obs,
                "next": TensorDict(
                    {
                        "observation": next_obs,
                        "reward": reward,
                        "done": done,
                        "terminated": terminated,
                    },
                    [B, T],
                ),
            },
            [B, T],
        )
        value_net = TensorDictModule(
            nn.Linear(obs_dim, 1, dtype=dtype),
            in_keys=["observation"],
            out_keys=["state_value"],
        )
        ref_td, valid = self._shifted_reference(td, shifted_budget=shifted_budget)
        gae_shifted = GAE(
            gamma=torch.tensor(0.9, dtype=dtype),
            lmbda=torch.tensor(0.95, dtype=dtype),
            value_network=value_net,
            shifted=True,
            shifted_budget=shifted_budget,
        )
        gae_unshifted = GAE(
            gamma=torch.tensor(0.9, dtype=dtype),
            lmbda=torch.tensor(0.95, dtype=dtype),
            value_network=value_net,
            shifted=False,
        )
        with torch.no_grad():
            out = gae_shifted(td.clone())
            ref = gae_unshifted(ref_td.clone())
        # Per-row drop pattern: only truncations in [0..T-2] consume budget.
        n_trunc_per_row = (done.squeeze(-1) & ~terminated.squeeze(-1))[..., :-1].sum(-1)
        expected_drops = (n_trunc_per_row + 1 - shifted_budget).clamp_min(0)
        actual_drops = (~valid).sum(-1)
        assert actual_drops.equal(expected_drops), (
            f"expected per-row drops {expected_drops.tolist()}, got "
            f"{actual_drops.tolist()}"
        )
        # Terminal-only and no-reset rows must retain everything regardless
        # of budget; only the truncation-bearing rows can lose samples.
        assert valid[1].all() and valid[2].all()
        assert (~valid[0]).any()
        assert (valid[3].all()) == (shifted_budget >= 2)
        # Retained samples must match the unshifted reference bit-exactly.
        mask = valid.unsqueeze(-1)
        torch.testing.assert_close(
            out["advantage"][mask],
            ref["advantage"][mask],
            atol=1e-10,
            rtol=1e-10,
        )
        torch.testing.assert_close(
            out["value_target"][mask],
            ref["value_target"][mask],
            atol=1e-10,
            rtol=1e-10,
        )
        assert (out["advantage"][~mask] == 0).all()

    def test_gae_shifted_without_next_observation(self):
        torch.manual_seed(0)
        B, T, obs_dim = 2, 6, 6
        obs = torch.randn(B, T, obs_dim)
        done = torch.zeros(B, T, 1, dtype=torch.bool)
        done[:, 2, 0] = True
        done[:, -1, 0] = True
        terminated = torch.zeros_like(done)
        reward = torch.randn(B, T, 1)
        td = TensorDict(
            {
                "observation": obs,
                "next": TensorDict(
                    {
                        "reward": reward,
                        "done": done,
                        "terminated": terminated,
                    },
                    [B, T],
                ),
            },
            [B, T],
        )
        value_net = TensorDictModule(
            nn.Linear(obs_dim, 1),
            in_keys=["observation"],
            out_keys=["state_value"],
        )
        out = GAE(
            gamma=0.9,
            lmbda=0.95,
            value_network=value_net,
            shifted=True,
        )(td.clone())
        assert torch.isfinite(out["advantage"]).all()
        assert out["shifted_valid"].shape == td.shape
        assert (~out["shifted_valid"]).sum() == done[..., :-1, :].sum()

    def test_gae_shifted_does_not_keep_stale_valid_mask(self):
        torch.manual_seed(0)
        B, T, obs_dim = 2, 6, 6
        value_net = TensorDictModule(
            nn.Linear(obs_dim, 1),
            in_keys=["observation"],
            out_keys=["state_value"],
        )
        gae = GAE(
            gamma=0.9,
            lmbda=0.95,
            value_network=value_net,
            shifted=True,
        )
        td_with_reset, _ = self._build_shifted_test_td(with_internal_done=True)
        out_with_reset = gae(td_with_reset.clone())
        assert out_with_reset.get("shifted_valid", default=None) is not None

        all_obs = torch.randn(B, T + 1, obs_dim)
        td_without_reset = TensorDict(
            {
                "observation": all_obs[:, :T].clone(),
                "next": TensorDict(
                    {
                        "observation": all_obs[:, 1:].clone(),
                        "reward": torch.randn(B, T, 1),
                        "done": torch.zeros(B, T, 1, dtype=torch.bool),
                        "terminated": torch.zeros(B, T, 1, dtype=torch.bool),
                    },
                    [B, T],
                ),
            },
            [B, T],
        )
        td_without_reset["next", "done"][:, -1, 0] = True
        out_without_reset = gae(td_without_reset)
        assert out_without_reset["shifted_valid"].shape == td_without_reset.shape
        assert out_without_reset["shifted_valid"].all()

    def test_gae_shifted_average_gae_uses_valid_only(self):
        torch.manual_seed(0)
        B, T, obs_dim = 2, 6, 4
        all_obs = torch.randn(B, T + 1, obs_dim)
        done = torch.zeros(B, T, 1, dtype=torch.bool)
        done[:, 2, 0] = True
        done[:, -1, 0] = True
        td = TensorDict(
            {
                "observation": all_obs[:, :T].clone(),
                "next": TensorDict(
                    {
                        "observation": all_obs[:, 1:].clone(),
                        "reward": torch.randn(B, T, 1),
                        "done": done,
                        "terminated": torch.zeros_like(done),
                    },
                    [B, T],
                ),
            },
            [B, T],
        )
        td["next", "observation"][:, 2] = torch.randn(B, obs_dim)
        value_net = TensorDictModule(
            nn.Linear(obs_dim, 1),
            in_keys=["observation"],
            out_keys=["state_value"],
        )
        out = GAE(
            gamma=0.9,
            lmbda=0.95,
            value_network=value_net,
            shifted=True,
            average_gae=True,
        )(td)
        valid = out["shifted_valid"].unsqueeze(-1)
        torch.testing.assert_close(
            out["advantage"][valid].mean(),
            torch.zeros((), dtype=out["advantage"].dtype),
        )

    def test_gae_group_key_standardizes_within_groups(self):
        torch.manual_seed(0)
        B, T, obs_dim = 4, 5, 3
        task = torch.tensor([0, 1, 1, 0]).view(B, 1, 1).expand(B, T, 1)
        # Task 1 earns rewards ten times larger, so its advantages dominate a
        # global standardization.
        reward = torch.randn(B, T, 1) * torch.where(task == 1, 10.0, 1.0)
        td = TensorDict(
            {
                "observation": torch.randn(B, T, obs_dim),
                "metadata": TensorDict({"task_id": task.clone()}, [B, T]),
                "next": TensorDict(
                    {
                        "observation": torch.randn(B, T, obs_dim),
                        "reward": reward,
                        "done": torch.zeros(B, T, 1, dtype=torch.bool),
                        "terminated": torch.zeros(B, T, 1, dtype=torch.bool),
                    },
                    [B, T],
                ),
            },
            [B, T],
        )
        value_net = TensorDictModule(
            nn.Linear(obs_dim, 1), in_keys=["observation"], out_keys=["state_value"]
        )
        kwargs = {"gamma": 0.9, "lmbda": 0.95, "value_network": value_net}
        group_key = ("metadata", "task_id")
        grouped_module = GAE(**kwargs, average_gae=True, group_key=group_key)
        assert group_key in grouped_module.in_keys
        grouped = grouped_module(td.clone())
        for group in (0, 1):
            adv = grouped["advantage"][task == group]
            torch.testing.assert_close(adv.mean(), torch.zeros(()), atol=1e-5, rtol=0)
            torch.testing.assert_close(adv.std(), torch.ones(()), atol=1e-3, rtol=0)
        # Global standardization leaves the two groups at different scales.
        global_adv = GAE(**kwargs, average_gae=True)(td.clone())["advantage"]
        assert global_adv[task == 0].std() < 0.5 < global_adv[task == 1].std()
        # A single group matches the global standardization.
        td[group_key].fill_(3)
        torch.testing.assert_close(
            GAE(**kwargs, average_gae=True, group_key=group_key)(td.clone())[
                "advantage"
            ],
            global_adv,
        )
        with pytest.raises(KeyError, match="group_key"):
            GAE(
                **kwargs,
                average_gae=True,
                group_key=("metadata", "missing"),
            )(td.clone())

    @pytest.mark.parametrize("vectorized", [False, True])
    def test_gae_valid_mask_isolates_and_normalizes(self, vectorized):
        batch, time = 2, 5
        valid = torch.tensor(
            [[True, True, True, False, False], [True, True, False, False, False]]
        )
        td = TensorDict(
            {
                "state_value": torch.zeros(batch, time, 1),
                "collector": {"valid": valid},
                "next": {
                    "state_value": torch.ones(batch, time, 1),
                    "reward": torch.arange(batch * time, dtype=torch.float).reshape(
                        batch, time, 1
                    ),
                    "done": torch.zeros(batch, time, 1, dtype=torch.bool),
                    "terminated": torch.zeros(batch, time, 1, dtype=torch.bool),
                },
            },
            [batch, time],
        )
        gae = GAE(
            gamma=0.9,
            lmbda=0.95,
            value_network=None,
            vectorized=vectorized,
            average_gae=True,
        )
        gae.set_keys(valid=("collector", "valid"))

        output = gae(td.clone())
        changed_padding = td.clone()
        invalid = ~valid
        changed_padding["state_value"][invalid] = torch.nan
        changed_padding["next", "state_value"][invalid] = torch.nan
        changed_padding["next", "reward"][invalid] = torch.nan
        changed_output = gae(changed_padding)

        torch.testing.assert_close(
            output["advantage"][valid], changed_output["advantage"][valid]
        )
        torch.testing.assert_close(
            output["value_target"][valid], changed_output["value_target"][valid]
        )
        assert not output["advantage"][invalid].any()
        assert not output["value_target"][invalid].any()
        torch.testing.assert_close(
            output["value_target"], gae.value_estimate(td.clone())
        )
        torch.testing.assert_close(output["advantage"][valid].mean(), torch.zeros(()))

        all_valid = td.clone()
        all_valid["collector", "valid"].fill_(True)
        masked = gae(all_valid.clone())
        unmasked = GAE(
            gamma=0.9,
            lmbda=0.95,
            value_network=None,
            vectorized=vectorized,
            average_gae=True,
        )(all_valid.exclude(("collector", "valid")))
        torch.testing.assert_close(masked["advantage"], unmasked["advantage"])

    @pytest.mark.parametrize(
        "estimator_cls,estimator_kwargs",
        [
            (TD0Estimator, {}),
            (TD1Estimator, {}),
            (TDLambdaEstimator, {"lmbda": 0.95}),
        ],
    )
    def test_td_group_key_standardizes_rewards_within_groups(
        self, estimator_cls, estimator_kwargs
    ):
        torch.manual_seed(0)
        B, T, obs_dim = 4, 5, 3
        task = torch.tensor([0, 0, 1, 1]).view(B, 1, 1).expand(B, T, 1)
        reward = torch.where(task == 1, 100.0, 0.0) + torch.randn(B, T, 1)
        td = TensorDict(
            {
                "observation": torch.randn(B, T, obs_dim),
                "task_id": task.clone(),
                "next": TensorDict(
                    {
                        "observation": torch.randn(B, T, obs_dim),
                        "reward": reward,
                        "done": torch.zeros(B, T, 1, dtype=torch.bool),
                        "terminated": torch.zeros(B, T, 1, dtype=torch.bool),
                    },
                    [B, T],
                ),
            },
            [B, T],
        )
        value_net = TensorDictModule(
            nn.Linear(obs_dim, 1), in_keys=["observation"], out_keys=["state_value"]
        )
        out = estimator_cls(
            gamma=0.9,
            value_network=value_net,
            average_rewards=True,
            group_key="task_id",
            **estimator_kwargs,
        )(td)
        standardized = out["next", "reward"]
        for group in (0, 1):
            torch.testing.assert_close(
                standardized[task == group].mean(), torch.zeros(()), atol=1e-5, rtol=0
            )

    def test_shifted_valid_masks_loss_reduction(self):
        loss = LossModule()
        loss.reduction = "mean"
        td = TensorDict(
            {"shifted_valid": torch.tensor([True, False, True])},
            [3],
        )
        value = torch.tensor([1.0, 100.0, 3.0])
        torch.testing.assert_close(loss._reduce_loss(value, td), torch.tensor(2.0))

    @pytest.mark.skipif(
        _TORCH_VERSION < version.parse("2.7"),
        reason="GAE shifted recurrent path uses torch.vmap chunked semantics that fall "
        "back to _pseudo_vmap on torch<2.7 (NotImplementedError).",
    )
    @pytest.mark.parametrize("module", ["lstm", "gru"])
    @pytest.mark.parametrize("terminal", [False, True])
    @pytest.mark.parametrize("shifted_budget", [1, 2])
    def test_gae_recurrent_shifted_matches_unshifted_isaac_shape(
        self, module, terminal, shifted_budget
    ):
        # Isaac-shaped regression test: recurrent value network, multi-trajectory
        # rollout with internal resets every `episode_len` steps,
        # and ``compact_obs=False`` semantics — ``("next", obs)`` is populated
        # everywhere, in particular at internal-done positions where it carries
        # the true pre-reset terminal observation (not the post-reset first obs
        # of the new episode).
        #
        # Under these conditions shifted=True should agree with the reference
        # path on retained samples and mark displaced suffix samples invalid.
        torch.manual_seed(0)
        B, T, obs_dim, hidden = 4, 16, 6, 8
        dtype = torch.float64
        episode_len = 4  # internal truncation every 4 steps
        g = torch.Generator(device="cpu").manual_seed(0)
        all_obs = torch.randn(B, T + 1, obs_dim, dtype=dtype, generator=g)
        obs = all_obs[:, :T].clone()
        next_obs = all_obs[:, 1:].clone()
        done = torch.zeros(B, T, 1, dtype=torch.bool)
        for t in range(episode_len - 1, T, episode_len):
            done[:, t, 0] = True
            if t < T - 1:
                # Decouple next_obs[t] from obs[t+1]: env returned the true
                # truncation obs, then auto-reset gave a fresh obs[t+1].
                next_obs[:, t] = torch.randn(B, obs_dim, dtype=dtype, generator=g)
        terminated = done.clone() if terminal else torch.zeros_like(done)
        truncated = done & ~terminated
        is_init = torch.zeros(B, T, 1, dtype=torch.bool)
        is_init[:, 0, 0] = True
        is_init[:, 1:][done[:, :-1]] = True
        next_is_init = done.clone()
        reward = torch.randn(B, T, 1, dtype=dtype, generator=g) * 0.1
        td = TensorDict(
            {
                "observation": obs,
                "is_init": is_init,
                "next": TensorDict(
                    {
                        "observation": next_obs,
                        "reward": reward,
                        "done": done,
                        "terminated": terminated,
                        "truncated": truncated,
                        "is_init": next_is_init,
                    },
                    [B, T],
                ),
            },
            [B, T],
        )

        if module == "lstm":
            recurrent_module = LSTMModule(
                input_size=obs_dim,
                hidden_size=hidden,
                num_layers=1,
                in_keys=["observation", "rs_h", "rs_c"],
                out_keys=["intermediate", ("next", "rs_h"), ("next", "rs_c")],
                python_based=True,
                recurrent_backend="pad",
                dropout=0,
            )
        else:
            recurrent_module = GRUModule(
                input_size=obs_dim,
                hidden_size=hidden,
                num_layers=1,
                in_keys=["observation", "rs_h"],
                out_keys=["intermediate", ("next", "rs_h")],
                python_based=True,
                recurrent_backend="pad",
                dropout=0,
            )
        recurrent_module = recurrent_module.to(dtype=dtype)
        recurrent_module.eval()
        value_net = Seq(
            recurrent_module,
            Mod(
                nn.Linear(hidden, 1, dtype=dtype),
                in_keys=["intermediate"],
                out_keys=["state_value"],
            ),
        )
        hidden_shape = (B, 1, hidden)
        rs_h = torch.zeros(B, T, *hidden_shape[1:], dtype=dtype)
        next_rs_h = torch.zeros_like(rs_h)
        h = torch.zeros(hidden_shape, dtype=dtype)
        if module == "lstm":
            rs_c = torch.zeros_like(rs_h)
            next_rs_c = torch.zeros_like(rs_h)
            c = torch.zeros_like(h)
        with torch.no_grad():
            for t in range(T):
                init = is_init[:, t]
                init_hidden = init.unsqueeze(-1)
                h = torch.where(init_hidden, torch.zeros_like(h), h)
                step_data = {
                    "observation": obs[:, t],
                    "is_init": init,
                    "rs_h": h,
                }
                rs_h[:, t] = h
                if module == "lstm":
                    c = torch.where(init_hidden, torch.zeros_like(c), c)
                    step_data["rs_c"] = c
                    rs_c[:, t] = c
                step_td = TensorDict(step_data, [B])
                step_td = recurrent_module(step_td)
                h = step_td["next", "rs_h"]
                next_rs_h[:, t] = h
                if module == "lstm":
                    c = step_td["next", "rs_c"]
                    next_rs_c[:, t] = c
        td["rs_h"] = rs_h
        td["next", "rs_h"] = next_rs_h
        if module == "lstm":
            td["rs_c"] = rs_c
            td["next", "rs_c"] = next_rs_c

        ref_td, valid = self._shifted_reference(td, shifted_budget=shifted_budget)
        gae_unshifted_drop_ref = GAE(
            gamma=torch.tensor(0.99, dtype=dtype),
            lmbda=torch.tensor(0.95, dtype=dtype),
            value_network=value_net,
            shifted=False,
            deactivate_vmap=True,
            average_gae=False,
            vectorized=False,
        )
        gae_shifted = GAE(
            gamma=torch.tensor(0.99, dtype=dtype),
            lmbda=torch.tensor(0.95, dtype=dtype),
            value_network=value_net,
            shifted=True,
            shifted_budget=shifted_budget,
            deactivate_vmap=False,
            average_gae=False,
            vectorized=False,
        )
        with set_recurrent_mode(True), torch.no_grad():
            ref_drop = gae_unshifted_drop_ref(ref_td.clone())
            out_drop = gae_shifted(td.clone())
        mask = valid.unsqueeze(-1)
        torch.testing.assert_close(
            out_drop["advantage"][mask],
            ref_drop["advantage"][mask],
            atol=1e-10,
            rtol=1e-10,
        )
        torch.testing.assert_close(
            out_drop["value_target"][mask],
            ref_drop["value_target"][mask],
            atol=1e-10,
            rtol=1e-10,
        )
        assert out_drop["shifted_valid"].equal(valid)
        internal_resets = done.squeeze(-1) & ~terminated.squeeze(-1)
        internal_resets = internal_resets.clone()
        internal_resets[..., -1] = False
        expected_drops = (internal_resets.sum(-1) + 1 - shifted_budget).clamp_min(0)
        assert (~valid).sum() == expected_drops.sum()
        assert (out_drop["advantage"][~mask] == 0).all()

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("gamma", [0.1, 0.5, 0.99])
    @pytest.mark.parametrize("lmbda", [0.1, 0.5, 0.99])
    @pytest.mark.parametrize("N", [(3,), (7, 3)])
    @pytest.mark.parametrize("T", [200, 5, 3])
    # @pytest.mark.parametrize("random_gamma,rolling_gamma", [[True, False], [True, True], [False, None]])
    @pytest.mark.parametrize("random_gamma,rolling_gamma", [[False, None]])
    def test_tdlambda(self, device, gamma, lmbda, N, T, random_gamma, rolling_gamma):
        torch.manual_seed(0)

        done = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        terminated = done.clone().bernoulli_(0.1)
        done = done.bernoulli_(0.1) | terminated
        reward = torch.randn(*N, T, 1, device=device)
        state_value = torch.randn(*N, T, 1, device=device)
        if random_gamma:
            gamma = torch.rand_like(reward) * gamma

        next_state_value = torch.cat(
            [state_value[..., 1:, :], torch.randn_like(state_value[..., -1:, :])], -2
        )
        r1 = vec_td_lambda_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            rolling_gamma=rolling_gamma,
        )
        r2 = td_lambda_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            rolling_gamma=rolling_gamma,
        )
        r3, *_ = vec_generalized_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )
        torch.testing.assert_close(r3, r2, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(r1, r2, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(r1, r3, rtol=1e-4, atol=1e-4)

        # test when v' is not v from next step (not working with gae)
        next_state_value = torch.randn_like(next_state_value)
        r1 = vec_td_lambda_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            rolling_gamma=rolling_gamma,
        )
        r2 = td_lambda_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            rolling_gamma=rolling_gamma,
        )
        torch.testing.assert_close(r1, r2, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("gamma", [0.1, 0.99])
    @pytest.mark.parametrize("lmbda", [0.1, 0.99])
    @pytest.mark.parametrize("N", [(3,), (7, 3)])
    @pytest.mark.parametrize("T", [3, 100])
    @pytest.mark.parametrize("feature_dim", [[5], [2, 5]])
    @pytest.mark.parametrize("random_gamma,rolling_gamma", [[False, None]])
    def test_tdlambda_multi(
        self, device, gamma, lmbda, N, T, random_gamma, rolling_gamma, feature_dim
    ):
        torch.manual_seed(0)
        D = feature_dim
        time_dim = -1 - len(D)
        done = torch.zeros(*N, T, *D, device=device, dtype=torch.bool)
        terminated = done.clone().bernoulli_(0.1)
        done = done.bernoulli_(0.1) | terminated
        reward = torch.randn(*N, T, *D, device=device)
        state_value = torch.randn(*N, T, *D, device=device)
        next_state_value = torch.randn(*N, T, *D, device=device)
        if random_gamma:
            gamma = torch.rand_like(reward) * gamma

        r1 = vec_td_lambda_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            rolling_gamma=rolling_gamma,
            time_dim=time_dim,
        )
        r2 = td_lambda_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            rolling_gamma=rolling_gamma,
            time_dim=time_dim,
        )
        if len(D) == 2:
            r3 = torch.cat(
                [
                    vec_td_lambda_advantage_estimate(
                        gamma,
                        lmbda,
                        state_value[..., i : i + 1, j],
                        next_state_value[..., i : i + 1, j],
                        reward[..., i : i + 1, j],
                        done=done[..., i : i + 1, j],
                        terminated=terminated[..., i : i + 1, j],
                        rolling_gamma=rolling_gamma,
                        time_dim=-2,
                    )
                    for i in range(D[0])
                    for j in range(D[1])
                ],
                -1,
            ).unflatten(-1, D)
            r4 = torch.cat(
                [
                    td_lambda_advantage_estimate(
                        gamma,
                        lmbda,
                        state_value[..., i : i + 1, j],
                        next_state_value[..., i : i + 1, j],
                        reward[..., i : i + 1, j],
                        done=done[..., i : i + 1, j],
                        terminated=terminated[..., i : i + 1, j],
                        rolling_gamma=rolling_gamma,
                        time_dim=-2,
                    )
                    for i in range(D[0])
                    for j in range(D[1])
                ],
                -1,
            ).unflatten(-1, D)
        else:
            r3 = torch.cat(
                [
                    vec_td_lambda_advantage_estimate(
                        gamma,
                        lmbda,
                        state_value[..., i : i + 1],
                        next_state_value[..., i : i + 1],
                        reward[..., i : i + 1],
                        done=done[..., i : i + 1],
                        terminated=terminated[..., i : i + 1],
                        rolling_gamma=rolling_gamma,
                        time_dim=-2,
                    )
                    for i in range(D[0])
                ],
                -1,
            )
            r4 = torch.cat(
                [
                    td_lambda_advantage_estimate(
                        gamma,
                        lmbda,
                        state_value[..., i : i + 1],
                        next_state_value[..., i : i + 1],
                        reward[..., i : i + 1],
                        done=done[..., i : i + 1],
                        terminated=terminated[..., i : i + 1],
                        rolling_gamma=rolling_gamma,
                        time_dim=-2,
                    )
                    for i in range(D[0])
                ],
                -1,
            )

        torch.testing.assert_close(r4, r2, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(r3, r1, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(r1, r2, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("gamma", [0.1, 0.5, 0.99])
    @pytest.mark.parametrize("N", [(3,), (7, 3)])
    @pytest.mark.parametrize("T", [3, 100])
    @pytest.mark.parametrize("random_gamma,rolling_gamma", [[False, None]])
    def test_td1(self, device, gamma, N, T, random_gamma, rolling_gamma):
        torch.manual_seed(0)

        done = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        terminated = done.clone().bernoulli_(0.1)
        done = done.bernoulli_(0.1) | terminated
        reward = torch.randn(*N, T, 1, device=device)
        state_value = torch.randn(*N, T, 1, device=device)
        next_state_value = torch.randn(*N, T, 1, device=device)
        if random_gamma:
            gamma = torch.rand_like(reward) * gamma

        r1 = vec_td1_advantage_estimate(
            gamma,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            rolling_gamma=rolling_gamma,
        )
        r2 = td1_advantage_estimate(
            gamma,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            rolling_gamma=rolling_gamma,
        )
        torch.testing.assert_close(r1, r2, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("gamma", [0.1, 0.99])
    @pytest.mark.parametrize("N", [(3,), (7, 3)])
    @pytest.mark.parametrize("T", [3, 5])
    @pytest.mark.parametrize("feature_dim", [[5], [2, 5]])
    @pytest.mark.parametrize("random_gamma,rolling_gamma", [[False, None]])
    def test_td1_multi(
        self, device, gamma, N, T, random_gamma, rolling_gamma, feature_dim
    ):
        torch.manual_seed(0)

        D = feature_dim
        time_dim = -1 - len(D)
        done = torch.zeros(*N, T, *D, device=device, dtype=torch.bool)
        terminated = done.clone().bernoulli_(0.1)
        done = done.bernoulli_(0.1) | terminated
        reward = torch.randn(*N, T, *D, device=device)
        state_value = torch.randn(*N, T, *D, device=device)
        next_state_value = torch.randn(*N, T, *D, device=device)
        if random_gamma:
            gamma = torch.rand_like(reward) * gamma

        r1 = vec_td1_advantage_estimate(
            gamma,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            rolling_gamma=rolling_gamma,
            time_dim=time_dim,
        )
        r2 = td1_advantage_estimate(
            gamma,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            rolling_gamma=rolling_gamma,
            time_dim=time_dim,
        )
        if len(D) == 2:
            r3 = torch.cat(
                [
                    vec_td1_advantage_estimate(
                        gamma,
                        state_value[..., i : i + 1, j],
                        next_state_value[..., i : i + 1, j],
                        reward[..., i : i + 1, j],
                        done=done[..., i : i + 1, j],
                        terminated=terminated[..., i : i + 1, j],
                        rolling_gamma=rolling_gamma,
                        time_dim=-2,
                    )
                    for i in range(D[0])
                    for j in range(D[1])
                ],
                -1,
            ).unflatten(-1, D)
            r4 = torch.cat(
                [
                    td1_advantage_estimate(
                        gamma,
                        state_value[..., i : i + 1, j],
                        next_state_value[..., i : i + 1, j],
                        reward[..., i : i + 1, j],
                        done=done[..., i : i + 1, j],
                        terminated=terminated[..., i : i + 1, j],
                        rolling_gamma=rolling_gamma,
                        time_dim=-2,
                    )
                    for i in range(D[0])
                    for j in range(D[1])
                ],
                -1,
            ).unflatten(-1, D)
        else:
            r3 = torch.cat(
                [
                    vec_td1_advantage_estimate(
                        gamma,
                        state_value[..., i : i + 1],
                        next_state_value[..., i : i + 1],
                        reward[..., i : i + 1],
                        done=done[..., i : i + 1],
                        terminated=terminated[..., i : i + 1],
                        rolling_gamma=rolling_gamma,
                        time_dim=-2,
                    )
                    for i in range(D[0])
                ],
                -1,
            )
            r4 = torch.cat(
                [
                    td1_advantage_estimate(
                        gamma,
                        state_value[..., i : i + 1],
                        next_state_value[..., i : i + 1],
                        reward[..., i : i + 1],
                        done=done[..., i : i + 1],
                        terminated=terminated[..., i : i + 1],
                        rolling_gamma=rolling_gamma,
                        time_dim=-2,
                    )
                    for i in range(D[0])
                ],
                -1,
            )

        torch.testing.assert_close(r4, r2, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(r3, r1, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(r1, r2, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("gamma", [0.99, 0.5, 0.1])
    @pytest.mark.parametrize("lmbda", [0.99, 0.5, 0.1])
    @pytest.mark.parametrize("N", [(1,), (3,), (7, 3)])
    @pytest.mark.parametrize("T", [200, 5, 3])
    @pytest.mark.parametrize("dtype", [torch.float, torch.double])
    @pytest.mark.parametrize("has_done", [False, True])
    def test_gae(self, device, gamma, lmbda, N, T, dtype, has_done):
        torch.manual_seed(0)

        done = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        terminated = done.clone()
        if has_done:
            terminated = terminated.bernoulli_(0.1)
            done = done.bernoulli_(0.1) | terminated
        reward = torch.randn(*N, T, 1, device=device, dtype=dtype)
        state_value = torch.randn(*N, T, 1, device=device, dtype=dtype)
        next_state_value = torch.randn(*N, T, 1, device=device, dtype=dtype)

        r1 = vec_generalized_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )
        r2 = generalized_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )

        torch.testing.assert_close(r1, r2, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("N", [(1,), (8,), (7, 3)])
    @pytest.mark.parametrize("dtype", [torch.float, torch.double])
    @pytest.mark.parametrize("has_done", [True, False])
    @pytest.mark.parametrize(
        "gamma_tensor", ["scalar", "tensor", "tensor_single_element"]
    )
    @pytest.mark.parametrize(
        "lmbda_tensor",
        ["scalar", "tensor", "tensor_zero_dim", "tensor_single_element"],
    )
    def test_gae_param_as_tensor(
        self, device, N, dtype, has_done, gamma_tensor, lmbda_tensor
    ):
        torch.manual_seed(0)

        gamma = 0.95
        lmbda = 0.90
        T = 200

        done = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        terminated = done.clone()
        if has_done:
            terminated = terminated.bernoulli_(0.1)
            done = done.bernoulli_(0.1) | terminated
        reward = torch.randn(*N, T, 1, device=device, dtype=dtype)
        state_value = torch.randn(*N, T, 1, device=device, dtype=dtype)
        next_state_value = torch.randn(*N, T, 1, device=device, dtype=dtype)

        if gamma_tensor == "tensor":
            gamma_vec = torch.full_like(reward, gamma)
        elif gamma_tensor == "tensor_single_element":
            gamma_vec = torch.as_tensor([gamma], device=device)
        else:
            gamma_vec = gamma

        if lmbda_tensor == "tensor":
            lmbda_vec = torch.full_like(reward, lmbda)
        elif lmbda_tensor == "tensor_zero_dim":
            lmbda_vec = torch.as_tensor(lmbda, device=device)
        elif lmbda_tensor == "tensor_single_element":
            lmbda_vec = torch.as_tensor([lmbda], device=device)
        else:
            lmbda_vec = lmbda

        r1 = vec_generalized_advantage_estimate(
            gamma_vec,
            lmbda_vec,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )
        r2 = generalized_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )
        torch.testing.assert_close(r1, r2, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("gamma", [0.99, 0.5, 0.1])
    @pytest.mark.parametrize("lmbda", [0.99, 0.5, 0.1])
    @pytest.mark.parametrize("N", [(3,), (7, 3)])
    @pytest.mark.parametrize("T", [100, 3])
    @pytest.mark.parametrize("dtype", [torch.float, torch.double])
    @pytest.mark.parametrize("feature_dim", [[5], [2, 5]])
    @pytest.mark.parametrize("has_done", [True, False])
    def test_gae_multidim(
        self, device, gamma, lmbda, N, T, dtype, has_done, feature_dim
    ):
        D = feature_dim
        time_dim = -1 - len(D)

        torch.manual_seed(0)

        done = torch.zeros(*N, T, *D, device=device, dtype=torch.bool)
        terminated = done.clone()
        if has_done:
            terminated = terminated.bernoulli_(0.1)
            done = done.bernoulli_(0.1) | terminated
        reward = torch.randn(*N, T, *D, device=device, dtype=dtype)
        state_value = torch.randn(*N, T, *D, device=device, dtype=dtype)
        next_state_value = torch.randn(*N, T, *D, device=device, dtype=dtype)

        r1 = vec_generalized_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            time_dim=time_dim,
        )
        r2 = generalized_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            time_dim=time_dim,
        )
        if len(D) == 2:
            r3 = [
                vec_generalized_advantage_estimate(
                    gamma,
                    lmbda,
                    state_value[..., i : i + 1, j],
                    next_state_value[..., i : i + 1, j],
                    reward[..., i : i + 1, j],
                    done=done[..., i : i + 1, j],
                    terminated=terminated[..., i : i + 1, j],
                    time_dim=-2,
                )
                for i in range(D[0])
                for j in range(D[1])
            ]
            r4 = [
                generalized_advantage_estimate(
                    gamma,
                    lmbda,
                    state_value[..., i : i + 1, j],
                    next_state_value[..., i : i + 1, j],
                    reward[..., i : i + 1, j],
                    terminated=terminated[..., i : i + 1, j],
                    done=done[..., i : i + 1, j],
                    time_dim=-2,
                )
                for i in range(D[0])
                for j in range(D[1])
            ]
        else:
            r3 = [
                vec_generalized_advantage_estimate(
                    gamma,
                    lmbda,
                    state_value[..., i : i + 1],
                    next_state_value[..., i : i + 1],
                    reward[..., i : i + 1],
                    done=done[..., i : i + 1],
                    terminated=terminated[..., i : i + 1],
                    time_dim=-2,
                )
                for i in range(D[0])
            ]
            r4 = [
                generalized_advantage_estimate(
                    gamma,
                    lmbda,
                    state_value[..., i : i + 1],
                    next_state_value[..., i : i + 1],
                    reward[..., i : i + 1],
                    done=done[..., i : i + 1],
                    terminated=terminated[..., i : i + 1],
                    time_dim=-2,
                )
                for i in range(D[0])
            ]

        list3 = list(zip(*r3))
        list4 = list(zip(*r4))
        r3 = [torch.cat(list3[0], -1), torch.cat(list3[1], -1)]
        r4 = [torch.cat(list4[0], -1), torch.cat(list4[1], -1)]
        if len(D) == 2:
            r3 = [r3[0].unflatten(-1, D), r3[1].unflatten(-1, D)]
            r4 = [r4[0].unflatten(-1, D), r4[1].unflatten(-1, D)]
        torch.testing.assert_close(r2, r4, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(r1, r3, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(r1, r2, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("gamma", [0.99, 0.5, 0.1])
    @pytest.mark.parametrize("N", [(1,), (3,), (7, 3)])
    @pytest.mark.parametrize("T", [200, 5, 3])
    @pytest.mark.parametrize("dtype", [torch.float, torch.double])
    @pytest.mark.parametrize("has_done", [False, True])
    def test_vtrace(self, device, gamma, N, T, dtype, has_done):
        torch.manual_seed(0)

        done = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        terminated = done.clone()
        if has_done:
            terminated = terminated.bernoulli_(0.1)
            done = done.bernoulli_(0.1) | terminated
        reward = torch.randn(*N, T, 1, device=device, dtype=dtype)
        state_value = torch.randn(*N, T, 1, device=device, dtype=dtype)
        next_state_value = torch.randn(*N, T, 1, device=device, dtype=dtype)
        log_pi = torch.log(torch.rand(*N, T, 1, device=device, dtype=dtype))
        log_mu = torch.log(torch.rand(*N, T, 1, device=device, dtype=dtype))

        _, value_target = vtrace_advantage_estimate(
            gamma,
            log_pi,
            log_mu,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )

        assert not torch.isnan(value_target).any()
        assert not torch.isinf(value_target).any()

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("gamma", [0.99, 0.5, 0.1])
    @pytest.mark.parametrize("N", [(3,), (7, 3)])
    @pytest.mark.parametrize("T", [100, 3])
    @pytest.mark.parametrize("dtype", [torch.float, torch.double])
    @pytest.mark.parametrize("feature_dim", [[5], [2, 5]])
    @pytest.mark.parametrize("has_done", [True, False])
    def test_vtrace_multidim(self, device, gamma, N, T, dtype, has_done, feature_dim):
        D = feature_dim
        time_dim = -1 - len(D)

        torch.manual_seed(0)

        done = torch.zeros(*N, T, *D, device=device, dtype=torch.bool)
        terminated = done.clone()
        if has_done:
            terminated = terminated.bernoulli_(0.1)
            done = done.bernoulli_(0.1) | terminated
        reward = torch.randn(*N, T, *D, device=device, dtype=dtype)
        state_value = torch.randn(*N, T, *D, device=device, dtype=dtype)
        next_state_value = torch.randn(*N, T, *D, device=device, dtype=dtype)
        log_pi = torch.log(torch.rand(*N, T, *D, device=device, dtype=dtype))
        log_mu = torch.log(torch.rand(*N, T, *D, device=device, dtype=dtype))

        r1 = vtrace_advantage_estimate(
            gamma,
            log_pi,
            log_mu,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            time_dim=time_dim,
        )
        if len(D) == 2:
            r2 = [
                vtrace_advantage_estimate(
                    gamma,
                    log_pi[..., i : i + 1, j],
                    log_mu[..., i : i + 1, j],
                    state_value[..., i : i + 1, j],
                    next_state_value[..., i : i + 1, j],
                    reward[..., i : i + 1, j],
                    terminated=terminated[..., i : i + 1, j],
                    done=done[..., i : i + 1, j],
                    time_dim=-2,
                )
                for i in range(D[0])
                for j in range(D[1])
            ]
        else:
            r2 = [
                vtrace_advantage_estimate(
                    gamma,
                    log_pi[..., i : i + 1],
                    log_mu[..., i : i + 1],
                    state_value[..., i : i + 1],
                    next_state_value[..., i : i + 1],
                    reward[..., i : i + 1],
                    done=done[..., i : i + 1],
                    terminated=terminated[..., i : i + 1],
                    time_dim=-2,
                )
                for i in range(D[0])
            ]

        list2 = list(zip(*r2))
        r2 = [torch.cat(list2[0], -1), torch.cat(list2[1], -1)]
        if len(D) == 2:
            r2 = [r2[0].unflatten(-1, D), r2[1].unflatten(-1, D)]
        torch.testing.assert_close(r1, r2, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    def test_vtrace_truncated_uses_next_value(self, device):
        done = torch.tensor([[False], [True], [False], [False]], device=device)
        terminated = torch.zeros_like(done)
        reward = torch.zeros(4, 1, device=device)
        state_value = torch.tensor([[1.0], [1.0], [100.0], [100.0]], device=device)
        next_state_value = state_value.clone()
        log_pi = log_mu = torch.zeros_like(state_value)

        advantage, _ = vtrace_advantage_estimate(
            1.0,
            log_pi,
            log_mu,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )
        torch.testing.assert_close(advantage, torch.zeros_like(advantage))

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("gamma", [0.5, 0.99, 0.1])
    @pytest.mark.parametrize("lmbda", [0.1, 0.5, 0.99])
    @pytest.mark.parametrize("N", [(3,), (7, 3)])
    @pytest.mark.parametrize("T", [200, 5, 3])
    @pytest.mark.parametrize("has_done", [True, False])
    def test_tdlambda_tensor_gamma(self, device, gamma, lmbda, N, T, has_done):
        """Tests vec_td_lambda_advantage_estimate against itself with
        gamma being a tensor or a scalar

        """
        torch.manual_seed(0)

        done = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        terminated = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        if has_done:
            terminated = terminated.bernoulli_(0.1)
            done = done.bernoulli_(0.1) | terminated
        reward = torch.randn(*N, T, 1, device=device)
        state_value = torch.randn(*N, T, 1, device=device)
        next_state_value = torch.randn(*N, T, 1, device=device)

        gamma_tensor = torch.full((*N, T, 1), gamma, device=device)
        v1 = vec_td_lambda_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )
        v2 = vec_td_lambda_advantage_estimate(
            gamma_tensor,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )

        torch.testing.assert_close(v1, v2, rtol=1e-4, atol=1e-4)

        # # same with last done being true
        done[..., -1, :] = True  # terminating trajectory
        terminated[..., -1, :] = True  # terminating trajectory
        gamma_tensor[..., -1, :] = 0.0

        v1 = vec_td_lambda_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )
        v2 = vec_td_lambda_advantage_estimate(
            gamma_tensor,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )

        torch.testing.assert_close(v1, v2, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("gamma", [0.5, 0.99])
    @pytest.mark.parametrize("lmbda", [0.25, 0.99])
    @pytest.mark.parametrize("N", [(3,), (7, 3)])
    @pytest.mark.parametrize("T", [3, 100])
    @pytest.mark.parametrize("F", [1, 4])
    @pytest.mark.parametrize("has_done", [True, False])
    @pytest.mark.parametrize(
        "gamma_tensor", ["scalar", "tensor", "tensor_single_element"]
    )
    @pytest.mark.parametrize(
        "lmbda_tensor", ["scalar", "tensor_zero_dim", "tensor_single_element"]
    )
    def test_tdlambda_tensor_gamma_single_element(
        self, device, gamma, lmbda, N, T, F, has_done, gamma_tensor, lmbda_tensor
    ):
        """Tests vec_td_lambda_advantage_estimate against itself with
        gamma being a tensor or a scalar

        """
        torch.manual_seed(0)

        done = torch.zeros(*N, T, F, device=device, dtype=torch.bool)
        terminated = torch.zeros(*N, T, F, device=device, dtype=torch.bool)
        if has_done:
            terminated = terminated.bernoulli_(0.1)
            done = done.bernoulli_(0.1) | terminated
        reward = torch.randn(*N, T, F, device=device)
        state_value = torch.randn(*N, T, F, device=device)
        next_state_value = torch.randn(*N, T, F, device=device)

        if gamma_tensor == "tensor":
            gamma_vec = torch.full_like(reward, gamma)
        elif gamma_tensor == "tensor_single_element":
            gamma_vec = torch.as_tensor([gamma], device=device)
        else:
            gamma_vec = gamma

        if lmbda_tensor == "tensor_zero_dim":
            lmbda_vec = torch.as_tensor(lmbda, device=device)
        elif lmbda_tensor == "tensor_single_element":
            lmbda_vec = torch.as_tensor([lmbda], device=device)
        else:
            lmbda_vec = lmbda

        v1 = vec_td_lambda_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )
        v2 = vec_td_lambda_advantage_estimate(
            gamma_vec,
            lmbda_vec,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )

        torch.testing.assert_close(v1, v2, rtol=1e-4, atol=1e-4)

        # # same with last done being true
        done[..., -1, :] = True  # terminating trajectory
        terminated[..., -1, :] = True  # terminating trajectory

        v1 = vec_td_lambda_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )
        v2 = vec_td_lambda_advantage_estimate(
            gamma_vec,
            lmbda_vec,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )

        torch.testing.assert_close(v1, v2, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("gamma", [0.5, 0.99, 0.1])
    @pytest.mark.parametrize("N", [(3,), (7, 3)])
    @pytest.mark.parametrize("T", [3, 5, 200])
    @pytest.mark.parametrize("has_done", [True, False])
    def test_td1_tensor_gamma(self, device, gamma, N, T, has_done):
        """Tests vec_td_lambda_advantage_estimate against itself with
        gamma being a tensor or a scalar

        """
        torch.manual_seed(0)

        done = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        terminated = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        if has_done:
            terminated = terminated.bernoulli_(0.1)
            done = done.bernoulli_(0.1) | terminated
        reward = torch.randn(*N, T, 1, device=device)
        state_value = torch.randn(*N, T, 1, device=device)
        next_state_value = torch.randn(*N, T, 1, device=device)

        gamma_tensor = torch.full((*N, T, 1), gamma, device=device)

        v1 = vec_td1_advantage_estimate(
            gamma,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )
        v2 = vec_td1_advantage_estimate(
            gamma_tensor,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )

        torch.testing.assert_close(v1, v2, rtol=1e-4, atol=1e-4)

        # # same with last done being true
        done[..., -1, :] = True  # terminating trajectory
        terminated[..., -1, :] = True  # terminating trajectory
        gamma_tensor[..., -1, :] = 0.0

        v1 = vec_td1_advantage_estimate(
            gamma,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )
        v2 = vec_td1_advantage_estimate(
            gamma_tensor,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )

        torch.testing.assert_close(v1, v2, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("gamma", [0.5, 0.99, 0.1])
    @pytest.mark.parametrize("lmbda", [0.1, 0.5, 0.99])
    @pytest.mark.parametrize("N", [(3,), (7, 3)])
    @pytest.mark.parametrize("T", [3, 5, 50])
    @pytest.mark.parametrize("has_done", [True, False])
    def test_vectdlambda_tensor_gamma(
        self, device, gamma, lmbda, N, T, dtype_fixture, has_done  # noqa
    ):
        """Tests td_lambda_advantage_estimate against vec_td_lambda_advantage_estimate
        with gamma being a tensor or a scalar

        """

        torch.manual_seed(0)

        done = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        terminated = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        if has_done:
            terminated = terminated.bernoulli_(0.1)
            done = done.bernoulli_(0.1) | terminated
        reward = torch.randn(*N, T, 1, device=device)
        state_value = torch.randn(*N, T, 1, device=device)
        next_state_value = torch.randn(*N, T, 1, device=device)

        gamma_tensor = torch.full((*N, T, 1), gamma, device=device)

        v1 = td_lambda_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )
        v2 = vec_td_lambda_advantage_estimate(
            gamma_tensor,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )

        torch.testing.assert_close(v1, v2, rtol=1e-4, atol=1e-4)

        # same with last done being true
        done[..., -1, :] = True  # terminating trajectory
        terminated[..., -1, :] = True  # terminating trajectory
        gamma_tensor[..., -1, :] = 0.0

        v1 = td_lambda_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )
        v2 = vec_td_lambda_advantage_estimate(
            gamma_tensor,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )

        torch.testing.assert_close(v1, v2, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("gamma", [0.5, 0.99, 0.1])
    @pytest.mark.parametrize("N", [(3,), (7, 3)])
    @pytest.mark.parametrize("T", [3, 5, 50])
    @pytest.mark.parametrize("has_done", [True, False])
    def test_vectd1_tensor_gamma(
        self, device, gamma, N, T, dtype_fixture, has_done  # noqa
    ):
        """Tests td_lambda_advantage_estimate against vec_td_lambda_advantage_estimate
        with gamma being a tensor or a scalar

        """

        torch.manual_seed(0)

        done = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        terminated = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        if has_done:
            terminated = terminated.bernoulli_(0.1)
            done = done.bernoulli_(0.1) | terminated
        reward = torch.randn(*N, T, 1, device=device)
        state_value = torch.randn(*N, T, 1, device=device)
        next_state_value = torch.randn(*N, T, 1, device=device)

        gamma_tensor = torch.full((*N, T, 1), gamma, device=device)

        v1 = td1_advantage_estimate(
            gamma,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )
        v2 = vec_td1_advantage_estimate(
            gamma_tensor,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )

        torch.testing.assert_close(v1, v2, rtol=1e-4, atol=1e-4)

        # same with last done being true
        done[..., -1, :] = True  # terminating trajectory
        terminated[..., -1, :] = True  # terminating trajectory
        gamma_tensor[..., -1, :] = 0.0

        v1 = td1_advantage_estimate(
            gamma,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )
        v2 = vec_td1_advantage_estimate(
            gamma_tensor,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )

        torch.testing.assert_close(v1, v2, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("lmbda", [0.1, 0.5, 0.99])
    @pytest.mark.parametrize("N", [(3,), (7, 3)])
    @pytest.mark.parametrize("T", [50, 3])
    @pytest.mark.parametrize("rolling_gamma", [True, False, None])
    @pytest.mark.parametrize("has_done", [True, False])
    @pytest.mark.parametrize("seed", range(1))
    def test_vectdlambda_rand_gamma(
        self, device, lmbda, N, T, rolling_gamma, dtype_fixture, has_done, seed  # noqa
    ):
        """Tests td_lambda_advantage_estimate against vec_td_lambda_advantage_estimate
        with gamma being a random tensor

        """
        torch.manual_seed(seed)

        done = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        terminated = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        if has_done:
            terminated = terminated.bernoulli_(0.1)
            done = done.bernoulli_(0.1) | terminated
        reward = torch.randn(*N, T, 1, device=device)
        state_value = torch.randn(*N, T, 1, device=device)
        next_state_value = torch.randn(*N, T, 1, device=device)

        # avoid low values of gamma
        gamma_tensor = 0.5 + torch.rand_like(next_state_value) / 2

        v1 = td_lambda_advantage_estimate(
            gamma_tensor,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            rolling_gamma=rolling_gamma,
        )
        if rolling_gamma is False and not done[..., 1:, :][done[..., :-1, :]].all():
            # if a not-done follows a done, then rolling_gamma=False cannot be used
            with pytest.raises(
                NotImplementedError, match="When using rolling_gamma=False"
            ):
                vec_td_lambda_advantage_estimate(
                    gamma_tensor,
                    lmbda,
                    state_value,
                    next_state_value,
                    reward,
                    done=done,
                    terminated=terminated,
                    rolling_gamma=rolling_gamma,
                )
            return
        elif rolling_gamma is False:
            with pytest.raises(
                NotImplementedError, match=r"The vectorized version of TD"
            ):
                vec_td_lambda_advantage_estimate(
                    gamma_tensor,
                    lmbda,
                    state_value,
                    next_state_value,
                    reward,
                    done=done,
                    terminated=terminated,
                    rolling_gamma=rolling_gamma,
                )
            return
        v2 = vec_td_lambda_advantage_estimate(
            gamma_tensor,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            rolling_gamma=rolling_gamma,
        )
        torch.testing.assert_close(v1, v2, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("N", [(3,), (7, 3)])
    @pytest.mark.parametrize("T", [50, 3])
    @pytest.mark.parametrize("rolling_gamma", [True, False, None])
    @pytest.mark.parametrize("has_done", [True, False])
    @pytest.mark.parametrize("seed", range(1))
    def test_vectd1_rand_gamma(
        self, device, N, T, rolling_gamma, dtype_fixture, has_done, seed  # noqa
    ):
        """Tests td_lambda_advantage_estimate against vec_td_lambda_advantage_estimate
        with gamma being a random tensor

        """
        torch.manual_seed(seed)

        done = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        terminated = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        if has_done:
            terminated = terminated.bernoulli_(0.1)
            done = done.bernoulli_(0.1) | terminated
        reward = torch.randn(*N, T, 1, device=device)
        state_value = torch.randn(*N, T, 1, device=device)
        next_state_value = torch.randn(*N, T, 1, device=device)

        # avoid low values of gamma
        gamma_tensor = 0.5 + torch.rand_like(next_state_value) / 2

        v1 = td1_advantage_estimate(
            gamma_tensor,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            rolling_gamma=rolling_gamma,
        )
        if (
            rolling_gamma is False
            and not terminated[..., 1:, :][terminated[..., :-1, :]].all()
        ):
            # if a not-done follows a done, then rolling_gamma=False cannot be used
            with pytest.raises(
                NotImplementedError, match="When using rolling_gamma=False"
            ):
                vec_td1_advantage_estimate(
                    gamma_tensor,
                    state_value,
                    next_state_value,
                    reward,
                    done=done,
                    terminated=terminated,
                    rolling_gamma=rolling_gamma,
                )
            return
        elif rolling_gamma is False:
            with pytest.raises(
                NotImplementedError, match="The vectorized version of TD"
            ):
                vec_td1_advantage_estimate(
                    gamma_tensor,
                    state_value,
                    next_state_value,
                    reward,
                    done=done,
                    terminated=terminated,
                    rolling_gamma=rolling_gamma,
                )
            return
        v2 = vec_td1_advantage_estimate(
            gamma_tensor,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            rolling_gamma=rolling_gamma,
        )
        torch.testing.assert_close(v1, v2, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("gamma", [0.99, "rand"])
    @pytest.mark.parametrize("N", [(3,), (3, 7)])
    @pytest.mark.parametrize("T", [3, 5, 200])
    @pytest.mark.parametrize("rolling_gamma", [True, False])
    def test_custom_conv1d_tensor(self, device, gamma, N, T, rolling_gamma):
        """
        Tests the _custom_conv1d logic against a manual for-loop implementation
        """
        torch.manual_seed(0)

        if gamma == "rand":
            gamma = torch.rand(*N, T, 1, device=device)
            rand_gamma = True
        else:
            gamma = torch.full((*N, T, 1), gamma, device=device)
            rand_gamma = False

        values = torch.randn(*N, 1, T, device=device)
        out = torch.zeros(*N, 1, T, device=device)
        if rand_gamma and not rolling_gamma:
            for i in range(T):
                for j in reversed(range(i, T)):
                    out[..., i] = out[..., i] * gamma[..., i, :] + values[..., j]
        else:
            prev_val = 0.0
            for i in reversed(range(T)):
                prev_val = out[..., i] = prev_val * gamma[..., i, :] + values[..., i]

        gammas = _make_gammas_tensor(gamma, T, rolling_gamma)
        gammas = gammas.cumprod(-2)
        out_custom = _custom_conv1d(values.view(-1, 1, T), gammas).reshape(values.shape)

        torch.testing.assert_close(out, out_custom, rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("N", [(3,), (3, 7)])
    @pytest.mark.parametrize("T", [3, 5, 200])
    @pytest.mark.parametrize("rolling_gamma", [True, False])
    def test_successive_traj_tdlambda(self, device, N, T, rolling_gamma):
        """Tests td_lambda_advantage_estimate against vec_td_lambda_advantage_estimate
        with gamma being a random tensor

        """
        torch.manual_seed(0)

        lmbda = torch.rand([]).item()

        terminated = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        terminated[..., T // 2 - 1, :] = 1
        done = terminated.clone()
        done[..., -1, :] = 1

        reward = torch.randn(*N, T, 1, device=device)
        state_value = torch.randn(*N, T, 1, device=device)
        next_state_value = torch.randn(*N, T, 1, device=device)

        # avoid low values of gamma
        gamma_tensor = 0.5 + torch.rand_like(next_state_value) / 2

        v1 = td_lambda_advantage_estimate(
            gamma_tensor,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            rolling_gamma=rolling_gamma,
        )
        v1a = td_lambda_advantage_estimate(
            gamma_tensor[..., : T // 2, :],
            lmbda,
            state_value[..., : T // 2, :],
            next_state_value[..., : T // 2, :],
            reward[..., : T // 2, :],
            done=done[..., : T // 2, :],
            terminated=terminated[..., : T // 2, :],
            rolling_gamma=rolling_gamma,
        )
        v1b = td_lambda_advantage_estimate(
            gamma_tensor[..., T // 2 :, :],
            lmbda,
            state_value[..., T // 2 :, :],
            next_state_value[..., T // 2 :, :],
            reward[..., T // 2 :, :],
            done=done[..., T // 2 :, :],
            terminated=terminated[..., T // 2 :, :],
            rolling_gamma=rolling_gamma,
        )
        torch.testing.assert_close(v1, torch.cat([v1a, v1b], -2), rtol=1e-4, atol=1e-4)

        if not rolling_gamma:
            with pytest.raises(
                NotImplementedError, match="When using rolling_gamma=False"
            ):
                vec_td_lambda_advantage_estimate(
                    gamma_tensor,
                    lmbda,
                    state_value,
                    next_state_value,
                    reward,
                    done=done,
                    terminated=terminated,
                    rolling_gamma=rolling_gamma,
                )
            return
        v2 = vec_td_lambda_advantage_estimate(
            gamma_tensor,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            rolling_gamma=rolling_gamma,
        )
        v2a = vec_td_lambda_advantage_estimate(
            gamma_tensor[..., : T // 2, :],
            lmbda,
            state_value[..., : T // 2, :],
            next_state_value[..., : T // 2, :],
            reward[..., : T // 2, :],
            done=done[..., : T // 2, :],
            terminated=terminated[..., : T // 2, :],
            rolling_gamma=rolling_gamma,
        )
        v2b = vec_td_lambda_advantage_estimate(
            gamma_tensor[..., T // 2 :, :],
            lmbda,
            state_value[..., T // 2 :, :],
            next_state_value[..., T // 2 :, :],
            reward[..., T // 2 :, :],
            done=done[..., T // 2 :, :],
            terminated=terminated[..., T // 2 :, :],
            rolling_gamma=rolling_gamma,
        )

        torch.testing.assert_close(v1, v2, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(v1a, v2a, rtol=1e-4, atol=1e-4)

        torch.testing.assert_close(v1b, v2b, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(v2, torch.cat([v2a, v2b], -2), rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("N", [(3,), (3, 7)])
    @pytest.mark.parametrize("T", [3, 5, 200])
    def test_successive_traj_tdadv(self, device, N, T):
        """Tests td_lambda_advantage_estimate against vec_td_lambda_advantage_estimate
        with gamma being a random tensor

        """
        torch.manual_seed(0)

        # for td0, a done that is not terminated has no effect
        done = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        done[..., T // 2 - 1, :] = 1
        terminated = done.clone()

        reward = torch.randn(*N, T, 1, device=device)
        state_value = torch.randn(*N, T, 1, device=device)
        next_state_value = torch.randn(*N, T, 1, device=device)

        # avoid low values of gamma
        gamma_tensor = 0.5 + torch.rand_like(next_state_value) / 2

        v1 = td0_advantage_estimate(
            gamma_tensor,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )
        v1a = td0_advantage_estimate(
            gamma_tensor[..., : T // 2, :],
            state_value[..., : T // 2, :],
            next_state_value[..., : T // 2, :],
            reward[..., : T // 2, :],
            done=done[..., : T // 2, :],
            terminated=terminated[..., : T // 2, :],
        )
        v1b = td0_advantage_estimate(
            gamma_tensor[..., T // 2 :, :],
            state_value[..., T // 2 :, :],
            next_state_value[..., T // 2 :, :],
            reward[..., T // 2 :, :],
            done=done[..., T // 2 :, :],
            terminated=terminated[..., T // 2 :, :],
        )
        torch.testing.assert_close(v1, torch.cat([v1a, v1b], -2), rtol=1e-4, atol=1e-4)

    @pytest.mark.parametrize("device", get_default_devices())
    def test_args_kwargs_timedim(self, device):
        torch.manual_seed(0)

        lmbda = 0.95
        N = (2, 3)
        B = (4,)
        T = 20

        terminated = torch.zeros(*N, T, *B, 1, device=device, dtype=torch.bool)
        terminated[..., T // 2 - 1, :, :] = 1
        done = terminated.clone()
        done[..., -1, :, :] = 1

        reward = torch.randn(*N, T, *B, 1, device=device)
        state_value = torch.randn(*N, T, *B, 1, device=device)
        next_state_value = torch.randn(*N, T, *B, 1, device=device)

        # avoid low values of gamma
        gamma = 0.95

        v1 = vec_generalized_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
            time_dim=-3,
        )[0]

        v2 = vec_generalized_advantage_estimate(
            gamma=gamma,
            lmbda=lmbda,
            state_value=state_value,
            next_state_value=next_state_value,
            reward=reward,
            done=done,
            terminated=terminated,
            time_dim=-3,
        )[0]

        with pytest.raises(TypeError, match="positional arguments"):
            v3 = vec_generalized_advantage_estimate(
                gamma,
                lmbda,
                state_value,
                next_state_value,
                reward,
                done,
                terminated,
                -3,
            )[0]

        v3 = vec_generalized_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done,
            terminated,
            time_dim=-3,
        )[0]

        v4 = vec_generalized_advantage_estimate(
            gamma,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done,
            terminated,
            time_dim=2,
        )[0]

        v5 = vec_generalized_advantage_estimate(
            gamma=gamma,
            lmbda=lmbda,
            state_value=state_value,
            next_state_value=next_state_value,
            reward=reward,
            done=done,
            terminated=terminated,
            time_dim=-3,
        )[0]
        torch.testing.assert_close(v1, v2)
        torch.testing.assert_close(v1, v3)
        torch.testing.assert_close(v1, v4)
        torch.testing.assert_close(v1, v5)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("N", [(3,), (3, 7)])
    @pytest.mark.parametrize("T", [3, 5, 200])
    def test_successive_traj_gae(
        self,
        device,
        N,
        T,
    ):
        """Tests td_lambda_advantage_estimate against vec_td_lambda_advantage_estimate
        with gamma being a random tensor

        """
        torch.manual_seed(0)

        lmbda = torch.rand([]).item()

        terminated = torch.zeros(*N, T, 1, device=device, dtype=torch.bool)
        terminated[..., T // 2 - 1, :] = 1
        done = terminated.clone()
        done[..., -1, :] = 1

        reward = torch.randn(*N, T, 1, device=device)
        state_value = torch.randn(*N, T, 1, device=device)
        next_state_value = torch.randn(*N, T, 1, device=device)

        # avoid low values of gamma
        gamma_tensor = 0.95

        v1 = generalized_advantage_estimate(
            gamma_tensor,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )[0]
        v1a = generalized_advantage_estimate(
            gamma_tensor,
            lmbda,
            state_value[..., : T // 2, :],
            next_state_value[..., : T // 2, :],
            reward[..., : T // 2, :],
            done=done[..., : T // 2, :],
            terminated=terminated[..., : T // 2, :],
        )[0]
        v1b = generalized_advantage_estimate(
            gamma_tensor,
            lmbda,
            state_value[..., T // 2 :, :],
            next_state_value[..., T // 2 :, :],
            reward[..., T // 2 :, :],
            done=done[..., T // 2 :, :],
            terminated=terminated[..., T // 2 :, :],
        )[0]
        torch.testing.assert_close(v1, torch.cat([v1a, v1b], -2), rtol=1e-4, atol=1e-4)

        v2 = vec_generalized_advantage_estimate(
            gamma_tensor,
            lmbda,
            state_value,
            next_state_value,
            reward,
            done=done,
            terminated=terminated,
        )[0]
        v2a = vec_generalized_advantage_estimate(
            gamma_tensor,
            lmbda,
            state_value[..., : T // 2, :],
            next_state_value[..., : T // 2, :],
            reward[..., : T // 2, :],
            done=done[..., : T // 2, :],
            terminated=terminated[..., : T // 2, :],
        )[0]
        v2b = vec_generalized_advantage_estimate(
            gamma_tensor,
            lmbda,
            state_value[..., T // 2 :, :],
            next_state_value[..., T // 2 :, :],
            reward[..., T // 2 :, :],
            done=done[..., T // 2 :, :],
            terminated=terminated[..., T // 2 :, :],
        )[0]
        torch.testing.assert_close(v1, v2, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(v2, torch.cat([v2a, v2b], -2), rtol=1e-4, atol=1e-4)


class TestAdv:
    @pytest.fixture(scope="class", autouse=True)
    def _composite_log_prob(self):
        setter = set_composite_lp_aggregate(False)
        setter.set()
        yield
        setter.unset()

    @pytest.mark.parametrize(
        "adv,kwargs",
        [
            [GAE, {"lmbda": 0.95}],
            [TD1Estimator, {}],
            [TDLambdaEstimator, {"lmbda": 0.95}],
            [VTrace, {}],
        ],
    )
    def test_dispatch(
        self,
        adv,
        kwargs,
    ):
        value_net = TensorDictModule(
            nn.Linear(3, 1), in_keys=["obs"], out_keys=["state_value"]
        )
        if adv is VTrace:
            actor_net = TensorDictModule(
                nn.Linear(3, 4), in_keys=["obs"], out_keys=["logits"]
            )
            actor_net = ProbabilisticActor(
                module=actor_net,
                in_keys=["logits"],
                out_keys=["action"],
                distribution_class=OneHotCategorical,
                return_log_prob=True,
            )
            module = adv(
                gamma=0.98,
                actor_network=actor_net,
                value_network=value_net,
                differentiable=False,
                **kwargs,
            )
            kwargs = {
                "obs": torch.randn(1, 10, 3),
                "action": nn.functional.one_hot(torch.randint(4, (1, 10)), 4),
                "action_log_prob": torch.log(torch.rand(1, 10, 1)),
                "next_reward": torch.randn(1, 10, 1, requires_grad=True),
                "next_done": torch.zeros(1, 10, 1, dtype=torch.bool),
                "next_terminated": torch.zeros(1, 10, 1, dtype=torch.bool),
                "next_obs": torch.randn(1, 10, 3),
            }
        else:
            module = adv(
                gamma=0.98,
                value_network=value_net,
                differentiable=False,
                **kwargs,
            )
            kwargs = {
                "obs": torch.randn(1, 10, 3),
                "next_reward": torch.randn(1, 10, 1, requires_grad=True),
                "next_done": torch.zeros(1, 10, 1, dtype=torch.bool),
                "next_terminated": torch.zeros(1, 10, 1, dtype=torch.bool),
                "next_obs": torch.randn(1, 10, 3),
            }
        advantage, value_target = module(**kwargs)
        assert advantage.shape == torch.Size([1, 10, 1])
        assert value_target.shape == torch.Size([1, 10, 1])

    @pytest.mark.parametrize("dist", [OneHotCategorical, TanhNormal])
    def test_vtrace_scores_stored_action(self, dist):
        """On on-policy data the importance weights are 1 and V-trace reduces to TD(1)."""
        torch.manual_seed(0)
        if dist is OneHotCategorical:
            net, params = nn.Linear(3, 4), ["logits"]
        else:
            net = nn.Sequential(nn.Linear(3, 4), NormalParamExtractor())
            params = ["loc", "scale"]
        actor_net = ProbabilisticActor(
            module=TensorDictModule(net, in_keys=["obs"], out_keys=params),
            in_keys=params,
            out_keys=["action"],
            distribution_class=dist,
            return_log_prob=True,
            default_interaction_type=InteractionType.RANDOM,
        )
        value_net = TensorDictModule(
            nn.Linear(3, 1), in_keys=["obs"], out_keys=["state_value"]
        )
        obs = torch.randn(2, 11, 3)
        td = TensorDict(
            {
                "obs": obs[:, :-1],
                "next": {
                    "obs": obs[:, 1:],
                    "reward": torch.randn(2, 10, 1),
                    "done": torch.zeros(2, 10, 1, dtype=torch.bool),
                    "terminated": torch.zeros(2, 10, 1, dtype=torch.bool),
                },
            },
            [2, 10],
            names=[None, "time"],
        )
        with torch.no_grad():
            td = actor_net(td)
        vtrace = VTrace(gamma=0.98, actor_network=actor_net, value_network=value_net)
        td1 = TD1Estimator(gamma=0.98, value_network=value_net)
        expected = td1(td.clone())["value_target"]
        torch.testing.assert_close(vtrace(td.clone())["value_target"], expected)

        # a renamed action key is read instead of the key of the actor
        td.rename_key_("action", "taken")
        vtrace.set_keys(action="taken")
        assert "taken" in vtrace.in_keys
        torch.testing.assert_close(vtrace(td)["value_target"], expected)

    @pytest.mark.parametrize(
        "loss_cls,action_key",
        [
            [A2CLoss, "taken"],
            [A2CLoss, ["taken"]],
            [ClipPPOLoss, "taken"],
            [ClipPPOLoss, ["taken"]],
            [ReinforceLoss, "taken"],
        ],
    )
    def test_vtrace_reads_action_key_of_loss(self, loss_cls, action_key):
        actor_net = ProbabilisticActor(
            module=TensorDictModule(
                nn.Linear(3, 4), in_keys=["obs"], out_keys=["logits"]
            ),
            in_keys=["logits"],
            out_keys=["action"],
            distribution_class=OneHotCategorical,
            return_log_prob=True,
        )
        value_net = TensorDictModule(
            nn.Linear(3, 1), in_keys=["obs"], out_keys=["state_value"]
        )
        loss = loss_cls(actor_net, value_net)
        loss.make_value_estimator(ValueEstimators.VTrace)
        loss.set_keys(action=action_key)
        assert loss.value_estimator.in_keys[-1] == "taken"
        # keys set before the estimator is built are forwarded too
        loss.make_value_estimator(ValueEstimators.VTrace)
        assert loss.value_estimator.in_keys[-1] == "taken"

    def test_vtrace_group_key_standardizes_within_groups(self):
        torch.manual_seed(0)
        B, T, obs_dim = 4, 5, 3
        task = torch.tensor([0, 0, 1, 1]).view(B, 1, 1).expand(B, T, 1)
        value_net = TensorDictModule(
            nn.Linear(obs_dim, 1), in_keys=["obs"], out_keys=["state_value"]
        )
        actor_net = ProbabilisticActor(
            module=TensorDictModule(
                nn.Linear(obs_dim, 4), in_keys=["obs"], out_keys=["logits"]
            ),
            in_keys=["logits"],
            out_keys=["action"],
            distribution_class=OneHotCategorical,
            return_log_prob=True,
        )
        td = TensorDict(
            {
                "obs": torch.randn(B, T, obs_dim),
                "task_id": task,
                "action": nn.functional.one_hot(torch.randint(4, (B, T)), 4),
                "action_log_prob": torch.randn(B, T, 1),
                "next": {
                    "obs": torch.randn(B, T, obs_dim),
                    "reward": torch.randn(B, T, 1),
                    "done": torch.zeros(B, T, 1, dtype=torch.bool),
                    "terminated": torch.zeros(B, T, 1, dtype=torch.bool),
                },
            },
            [B, T],
        )
        out = VTrace(
            gamma=0.98,
            actor_network=actor_net,
            value_network=value_net,
            average_adv=True,
            group_key="task_id",
        )(td)
        for group in (0, 1):
            advantage = out["advantage"][task == group]
            torch.testing.assert_close(
                advantage.mean(), torch.zeros(()), atol=1e-5, rtol=0
            )
            torch.testing.assert_close(
                advantage.std(), torch.ones(()), atol=1e-5, rtol=0
            )

    @pytest.mark.parametrize(
        "adv,kwargs",
        [
            [GAE, {"lmbda": 0.95}],
            [TD1Estimator, {}],
            [TDLambdaEstimator, {"lmbda": 0.95}],
            [VTrace, {}],
        ],
    )
    def test_diff_reward(
        self,
        adv,
        kwargs,
    ):
        value_net = TensorDictModule(
            nn.Linear(3, 1), in_keys=["obs"], out_keys=["state_value"]
        )
        if adv is VTrace:
            actor_net = TensorDictModule(
                nn.Linear(3, 4), in_keys=["obs"], out_keys=["logits"]
            )
            actor_net = ProbabilisticActor(
                module=actor_net,
                in_keys=["logits"],
                out_keys=["action"],
                distribution_class=OneHotCategorical,
                return_log_prob=True,
            )
            module = adv(
                gamma=0.98,
                actor_network=actor_net,
                value_network=value_net,
                differentiable=True,
                **kwargs,
            )
            td = TensorDict(
                {
                    "obs": torch.randn(1, 10, 3),
                    "action": nn.functional.one_hot(torch.randint(4, (1, 10)), 4),
                    "action_log_prob": torch.log(torch.rand(1, 10, 1)),
                    "next": {
                        "obs": torch.randn(1, 10, 3),
                        "reward": torch.randn(1, 10, 1, requires_grad=True),
                        "done": torch.zeros(1, 10, 1, dtype=torch.bool),
                        "terminated": torch.zeros(1, 10, 1, dtype=torch.bool),
                    },
                },
                [1, 10],
            )
        else:
            module = adv(
                gamma=0.98,
                value_network=value_net,
                differentiable=True,
                **kwargs,
            )
            td = TensorDict(
                {
                    "obs": torch.randn(1, 10, 3),
                    "next": {
                        "obs": torch.randn(1, 10, 3),
                        "reward": torch.randn(1, 10, 1, requires_grad=True),
                        "done": torch.zeros(1, 10, 1, dtype=torch.bool),
                    },
                },
                [1, 10],
            )
        td = module(td.clone(False))
        # check that the advantage can't backprop to the value params
        td["advantage"].sum().backward()
        for p in value_net.parameters():
            assert p.grad is None or (p.grad == 0).all()
        # check that rewards have a grad
        assert td["next", "reward"].grad.norm() > 0

    @pytest.mark.parametrize(
        "adv,kwargs",
        [
            [GAE, {"lmbda": 0.95}],
            [TD1Estimator, {}],
            [TDLambdaEstimator, {"lmbda": 0.95}],
            [VTrace, {}],
        ],
    )
    @pytest.mark.parametrize("shifted", [True, False])
    def test_non_differentiable(self, adv, shifted, kwargs):
        value_net = TensorDictModule(
            nn.Linear(3, 1), in_keys=["obs"], out_keys=["state_value"]
        )

        if adv is VTrace:
            actor_net = TensorDictModule(
                nn.Linear(3, 4), in_keys=["obs"], out_keys=["logits"]
            )
            actor_net = ProbabilisticActor(
                module=actor_net,
                in_keys=["logits"],
                out_keys=["action"],
                distribution_class=OneHotCategorical,
                return_log_prob=True,
            )
            module = adv(
                gamma=0.98,
                actor_network=actor_net,
                value_network=value_net,
                differentiable=False,
                shifted=shifted,
                **kwargs,
            )
            td = TensorDict(
                {
                    "obs": torch.randn(1, 10, 3),
                    "action": nn.functional.one_hot(torch.randint(4, (1, 10)), 4),
                    "action_log_prob": torch.log(torch.rand(1, 10, 1)),
                    "next": {
                        "obs": torch.randn(1, 10, 3),
                        "reward": torch.randn(1, 10, 1, requires_grad=True),
                        "done": torch.zeros(1, 10, 1, dtype=torch.bool),
                        "terminated": torch.zeros(1, 10, 1, dtype=torch.bool),
                    },
                },
                [1, 10],
                names=[None, "time"],
            )
        else:
            module = adv(
                gamma=0.98,
                value_network=value_net,
                differentiable=False,
                shifted=shifted,
                **kwargs,
            )
            td = TensorDict(
                {
                    "obs": torch.randn(1, 10, 3),
                    "next": {
                        "obs": torch.randn(1, 10, 3),
                        "reward": torch.randn(1, 10, 1, requires_grad=True),
                        "done": torch.zeros(1, 10, 1, dtype=torch.bool),
                    },
                },
                [1, 10],
                names=[None, "time"],
            )
        td = module(td.clone(False))
        assert td["advantage"].is_leaf

    @pytest.mark.parametrize(
        "adv,kwargs",
        [
            [GAE, {"lmbda": 0.95}],
            [TD1Estimator, {}],
            [TDLambdaEstimator, {"lmbda": 0.95}],
            [VTrace, {}],
        ],
    )
    def test_time_dim(self, adv, kwargs, shifted=True):
        value_net = TensorDictModule(
            nn.Linear(3, 1), in_keys=["obs"], out_keys=["state_value"]
        )

        if adv is VTrace:
            actor_net = TensorDictModule(
                nn.Linear(3, 4), in_keys=["obs"], out_keys=["logits"]
            )
            actor_net = ProbabilisticActor(
                module=actor_net,
                in_keys=["logits"],
                out_keys=["action"],
                distribution_class=OneHotCategorical,
                return_log_prob=True,
            )
            module_make = functools.partial(
                adv,
                gamma=0.98,
                actor_network=actor_net,
                value_network=value_net,
                differentiable=False,
                shifted=shifted,
                **kwargs,
            )
            td = TensorDict(
                {
                    "obs": torch.randn(1, 10, 3),
                    "action": nn.functional.one_hot(torch.randint(4, (1, 10)), 4),
                    "action_log_prob": torch.log(torch.rand(1, 10, 1)),
                    "next": {
                        "obs": torch.randn(1, 10, 3),
                        "reward": torch.randn(1, 10, 1, requires_grad=True),
                        "done": torch.zeros(1, 10, 1, dtype=torch.bool),
                        "terminated": torch.zeros(1, 10, 1, dtype=torch.bool),
                    },
                },
                [1, 10],
                names=[None, "time"],
            )
        else:
            module_make = functools.partial(
                adv,
                gamma=0.98,
                value_network=value_net,
                differentiable=False,
                shifted=shifted,
                **kwargs,
            )
            td = TensorDict(
                {
                    "obs": torch.randn(1, 10, 3),
                    "next": {
                        "obs": torch.randn(1, 10, 3),
                        "reward": torch.randn(1, 10, 1, requires_grad=True),
                        "done": torch.zeros(1, 10, 1, dtype=torch.bool),
                    },
                },
                [1, 10],
                names=[None, "time"],
            )

        module_none = module_make(time_dim=None)
        module_0 = module_make(time_dim=0)
        module_1 = module_make(time_dim=1)

        td_none = module_none(td.clone(False))
        td_1 = module_1(td.clone(False))
        td_0 = module_0(td.transpose(0, 1).clone(False))
        assert_allclose_td(td_none, td_1)
        assert_allclose_td(td_none, td_0.transpose(0, 1))

        if adv is not VTrace:
            vt = module_none.value_estimate(td.clone(False))
            vt_patch = module_0.value_estimate(td.clone(False), time_dim=1)
            vt_patch2 = module_0.value_estimate(td.clone(False), time_dim=-1)
            torch.testing.assert_close(vt, vt_patch)

    @pytest.mark.parametrize(
        "adv,kwargs",
        [
            [GAE, {"lmbda": 0.95}],
            [TD1Estimator, {}],
            [TDLambdaEstimator, {"lmbda": 0.95}],
            [VTrace, {}],
        ],
    )
    @pytest.mark.parametrize("has_value_net", [True, False])
    @pytest.mark.parametrize("skip_existing", [True, False, None])
    @pytest.mark.parametrize("shifted", [True, False])
    def test_skip_existing(
        self,
        adv,
        kwargs,
        has_value_net,
        skip_existing,
        shifted,
    ):
        if has_value_net:
            value_net = TensorDictModule(
                lambda x: torch.zeros(*x.shape[:-1], 1),
                in_keys=["obs"],
                out_keys=["state_value"],
            )
        else:
            value_net = None

        if adv is VTrace:
            actor_net = TensorDictModule(
                nn.Linear(3, 4), in_keys=["obs"], out_keys=["logits"]
            )
            actor_net = ProbabilisticActor(
                module=actor_net,
                in_keys=["logits"],
                out_keys=["action"],
                distribution_class=OneHotCategorical,
                return_log_prob=True,
            )
            module = adv(
                gamma=0.98,
                actor_network=actor_net,
                value_network=value_net,
                differentiable=True,
                shifted=shifted,
                skip_existing=skip_existing,
                **kwargs,
            )
            td = TensorDict(
                {
                    "obs": torch.randn(1, 10, 3),
                    "action": nn.functional.one_hot(torch.randint(4, (1, 10)), 4),
                    "action_log_prob": torch.log(torch.rand(1, 10, 1)),
                    "state_value": torch.ones(1, 10, 1),
                    "next": {
                        "obs": torch.randn(1, 10, 3),
                        "state_value": torch.ones(1, 10, 1),
                        "reward": torch.randn(1, 10, 1, requires_grad=True),
                        "done": torch.zeros(1, 10, 1, dtype=torch.bool),
                        "terminated": torch.zeros(1, 10, 1, dtype=torch.bool),
                    },
                },
                [1, 10],
                names=[None, "time"],
            )
        else:
            module = adv(
                gamma=0.98,
                value_network=value_net,
                differentiable=True,
                shifted=shifted,
                skip_existing=skip_existing,
                **kwargs,
            )
            td = TensorDict(
                {
                    "obs": torch.randn(1, 10, 3),
                    "state_value": torch.ones(1, 10, 1),
                    "next": {
                        "obs": torch.randn(1, 10, 3),
                        "state_value": torch.ones(1, 10, 1),
                        "reward": torch.randn(1, 10, 1, requires_grad=True),
                        "done": torch.zeros(1, 10, 1, dtype=torch.bool),
                    },
                },
                [1, 10],
                names=[None, "time"],
            )
        td = module(td.clone(False))
        if has_value_net and not skip_existing:
            exp_val = 0
        elif has_value_net and skip_existing:
            exp_val = 1
        elif not has_value_net:
            exp_val = 1
        assert (td["state_value"] == exp_val).all()
        # assert (td["next", "state_value"] == exp_val).all()

    @pytest.mark.parametrize("value", ["state_value", "state_value_test"])
    @pytest.mark.parametrize(
        "adv,kwargs",
        [
            [GAE, {"lmbda": 0.95}],
            [TD1Estimator, {}],
            [TDLambdaEstimator, {"lmbda": 0.95}],
            [VTrace, {}],
        ],
    )
    def test_set_keys(self, value, adv, kwargs):
        value_net = TensorDictModule(nn.Linear(3, 1), in_keys=["obs"], out_keys=[value])
        if adv is VTrace:
            actor_net = TensorDictModule(
                nn.Linear(3, 4), in_keys=["obs"], out_keys=["logits"]
            )
            actor_net = ProbabilisticActor(
                module=actor_net,
                in_keys=["logits"],
                out_keys=["action"],
                distribution_class=OneHotCategorical,
                return_log_prob=True,
            )
            module = adv(
                gamma=0.98,
                actor_network=actor_net,
                value_network=value_net,
                **kwargs,
            )
        else:
            module = adv(
                gamma=0.98,
                value_network=value_net,
                **kwargs,
            )
        module.set_keys(value=value)
        assert module.tensor_keys.value == value

        with pytest.raises(KeyError) as excinfo:
            module.set_keys(unknown_key="unknown_value")
            assert "unknown_value not found" in str(excinfo.value)

    @pytest.mark.parametrize(
        "adv,kwargs",
        [
            [GAE, {"lmbda": 0.95}],
            [TD1Estimator, {}],
            [TDLambdaEstimator, {"lmbda": 0.95}],
            [VTrace, {}],
        ],
    )
    def test_set_deprecated_keys(self, adv, kwargs):
        value_net = TensorDictModule(
            nn.Linear(3, 1), in_keys=["obs"], out_keys=["test_value"]
        )

        with pytest.raises(RuntimeError, match="via constructor is deprecated"):
            if adv is VTrace:
                actor_net = TensorDictModule(
                    nn.Linear(3, 4), in_keys=["obs"], out_keys=["logits"]
                )
                actor_net = ProbabilisticActor(
                    module=actor_net,
                    in_keys=["logits"],
                    out_keys=["action"],
                    distribution_class=OneHotCategorical,
                    return_log_prob=True,
                )
                module = adv(
                    gamma=0.98,
                    actor_network=actor_net,
                    value_network=value_net,
                    value_key="test_value",
                    advantage_key="advantage_test",
                    value_target_key="value_target_test",
                    **kwargs,
                )
            else:
                module = adv(
                    gamma=0.98,
                    value_network=value_net,
                    value_key="test_value",
                    advantage_key="advantage_test",
                    value_target_key="value_target_test",
                    **kwargs,
                )
            assert module.tensor_keys.value == "test_value"
            assert module.tensor_keys.advantage == "advantage_test"
            assert module.tensor_keys.value_target == "value_target_test"
