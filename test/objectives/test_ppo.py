# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import contextlib
import functools
import itertools
import sys
from dataclasses import asdict

import pytest
import torch
from _objectives_common import (
    _has_functorch,
    _has_transformers,
    FUNCTORCH_ERR,
    LossModuleTestBase,
    MARLEnv,
)

from tensordict import assert_allclose_td, is_tensor_collection, TensorDict
from tensordict.nn import (
    composite_lp_aggregate,
    CompositeDistribution,
    InteractionType,
    NormalParamExtractor,
    ProbabilisticTensorDictModule,
    ProbabilisticTensorDictModule as ProbMod,
    ProbabilisticTensorDictSequential,
    ProbabilisticTensorDictSequential as ProbSeq,
    set_composite_lp_aggregate,
    TensorDictModule,
    TensorDictModule as Mod,
    TensorDictSequential as Seq,
    WrapModule,
)
from torch import autograd, distributions as d, nn

from torchrl._utils import rl_warnings
from torchrl.data import Bounded, Composite, Unbounded
from torchrl.modules.distributions.continuous import IndependentNormal, TanhNormal
from torchrl.modules.models.models import MLP
from torchrl.modules.tensordict_module.actors import (
    ActorValueOperator,
    ProbabilisticActor,
    ValueOperator,
)
from torchrl.modules.value_norm import PercentileValueNorm
from torchrl.objectives import (
    A2CLoss,
    ClipPPOLoss,
    KLAdaptiveLR,
    KLPENPPOLoss,
    PPOLoss,
    SoftUpdate,
)
from torchrl.objectives.reinforce import ReinforceLoss
from torchrl.objectives.utils import _sum_td_features, ValueEstimators
from torchrl.objectives.value.advantages import (
    GAE,
    TD1Estimator,
    TDLambdaEstimator,
    VTrace,
)

from torchrl.testing import (  # noqa
    call_value_nets as _call_value_nets,
    dtype_fixture,
    get_available_devices,
    get_default_devices,
    PENDULUM_VERSIONED,
)


class _NormalWithoutEntropy(d.Normal):
    """Normal that keeps the base ``Distribution.entropy`` stub."""

    entropy = d.Distribution.entropy


class _NormalWithNonfiniteEntropy(d.Normal):
    """Normal with an unusable analytic entropy implementation."""

    def entropy(self):
        return torch.full_like(self.loc, float("nan"))


def _analytic_entropy_case(kind: str) -> tuple[d.Distribution, torch.Tensor]:
    if kind == "normal":
        loc = torch.zeros(3, 4)
        scale = torch.ones(3, 4)
        dist = d.Normal(loc, scale)
        return dist, dist.entropy()
    if kind == "independent":
        loc = torch.zeros(3, 4)
        scale = torch.ones(3, 4)
        dist = d.Independent(d.Normal(loc, scale), 1)
        return dist, dist.entropy()
    if kind == "categorical":
        dist = d.Categorical(logits=torch.zeros(3, 5))
        return dist, dist.entropy()
    raise ValueError(kind)


@pytest.mark.skipif(not _has_transformers, reason="requires transformers lib")
class TestPPO(LossModuleTestBase):
    seed = 0

    def _create_mock_actor(
        self,
        batch=2,
        obs_dim=3,
        action_dim=4,
        device="cpu",
        action_key=None,
        observation_key="observation",
        sample_log_prob_key=None,
        composite_action_dist=False,
    ):
        # Actor
        action_spec = Bounded(
            -torch.ones(action_dim), torch.ones(action_dim), (action_dim,)
        )
        net = nn.Sequential(nn.Linear(obs_dim, 2 * action_dim), NormalParamExtractor())
        if composite_action_dist:
            if action_key is None:
                action_key = ("action", "action1")
            else:
                action_key = (action_key, "action1")
            action_spec = Composite({action_key: {"action1": action_spec}})
            distribution_class = functools.partial(
                CompositeDistribution,
                distribution_map={
                    "action1": TanhNormal,
                },
                name_map={
                    "action1": action_key,
                },
                log_prob_key=sample_log_prob_key,
            )
            module_out_keys = [
                ("params", "action1", "loc"),
                ("params", "action1", "scale"),
            ]
            actor_in_keys = ["params"]
        else:
            if action_key is None:
                action_key = "action"
            distribution_class = TanhNormal
            module_out_keys = actor_in_keys = ["loc", "scale"]
        module = TensorDictModule(
            net, in_keys=[observation_key], out_keys=module_out_keys
        )
        actor = ProbabilisticActor(
            module=module,
            distribution_class=distribution_class,
            in_keys=actor_in_keys,
            out_keys=[action_key],
            spec=action_spec,
            return_log_prob=True,
            log_prob_key=sample_log_prob_key,
        )
        return actor.to(device)

    def _create_mock_value(
        self,
        batch=2,
        obs_dim=3,
        action_dim=4,
        device="cpu",
        out_keys=None,
        observation_key="observation",
    ):
        module = nn.Linear(obs_dim, 1)
        value = ValueOperator(
            module=module,
            in_keys=[observation_key],
            out_keys=out_keys,
        )
        return value.to(device)

    def _create_mock_actor_value(
        self,
        batch=2,
        obs_dim=3,
        action_dim=4,
        device="cpu",
        composite_action_dist=False,
        sample_log_prob_key="action_log_prob",
    ):
        # Actor
        action_spec = Bounded(
            -torch.ones(action_dim), torch.ones(action_dim), (action_dim,)
        )
        if composite_action_dist:
            action_spec = Composite({"action": {"action1": action_spec}})
        base_layer = nn.Linear(obs_dim, 5)
        net = nn.Sequential(
            base_layer, nn.Linear(5, 2 * action_dim), NormalParamExtractor()
        )
        if composite_action_dist:
            distribution_class = functools.partial(
                CompositeDistribution,
                distribution_map={
                    "action1": TanhNormal,
                },
                name_map={
                    "action1": ("action", "action1"),
                },
                log_prob_key=sample_log_prob_key,
            )
            module_out_keys = [
                ("params", "action1", "loc"),
                ("params", "action1", "scale"),
            ]
            actor_in_keys = ["params"]
        else:
            distribution_class = TanhNormal
            module_out_keys = actor_in_keys = ["loc", "scale"]
        module = TensorDictModule(
            net, in_keys=["observation"], out_keys=module_out_keys
        )
        actor = ProbabilisticActor(
            module=module,
            distribution_class=distribution_class,
            in_keys=actor_in_keys,
            spec=action_spec,
            return_log_prob=True,
        )
        module = nn.Sequential(base_layer, nn.Linear(5, 1))
        value = ValueOperator(
            module=module,
            in_keys=["observation"],
        )
        return actor.to(device), value.to(device)

    def _create_mock_actor_value_shared(
        self,
        batch=2,
        obs_dim=3,
        action_dim=4,
        device="cpu",
        composite_action_dist=False,
        sample_log_prob_key="action_log_prob",
    ):
        # Actor
        action_spec = Bounded(
            -torch.ones(action_dim), torch.ones(action_dim), (action_dim,)
        )
        if composite_action_dist:
            action_spec = Composite({"action": {"action1": action_spec}})
        base_layer = nn.Linear(obs_dim, 5)
        common = TensorDictModule(
            base_layer, in_keys=["observation"], out_keys=["hidden"]
        )
        net = nn.Sequential(nn.Linear(5, 2 * action_dim), NormalParamExtractor())
        if composite_action_dist:
            distribution_class = functools.partial(
                CompositeDistribution,
                distribution_map={
                    "action1": TanhNormal,
                },
                name_map={
                    "action1": ("action", "action1"),
                },
                log_prob_key=sample_log_prob_key,
            )
            module_out_keys = [
                ("params", "action1", "loc"),
                ("params", "action1", "scale"),
            ]
            actor_in_keys = ["params"]
        else:
            distribution_class = TanhNormal
            module_out_keys = actor_in_keys = ["loc", "scale"]
        module = TensorDictModule(net, in_keys=["hidden"], out_keys=module_out_keys)
        actor_head = ProbabilisticActor(
            module=module,
            distribution_class=distribution_class,
            in_keys=actor_in_keys,
            spec=action_spec,
            return_log_prob=True,
        )
        module = nn.Linear(5, 1)
        value_head = ValueOperator(
            module=module,
            in_keys=["hidden"],
        )
        model = ActorValueOperator(common, actor_head, value_head).to(device)
        return model, model.get_policy_operator(), model.get_value_operator()

    def _create_mock_distributional_actor(
        self, batch=2, obs_dim=3, action_dim=4, atoms=0, vmin=1, vmax=5
    ):
        raise NotImplementedError

    def _create_mock_data_ppo(
        self,
        batch=2,
        obs_dim=3,
        action_dim=4,
        atoms=None,
        device="cpu",
        observation_key="observation",
        action_key="action",
        reward_key="reward",
        done_key="done",
        terminated_key="terminated",
        sample_log_prob_key="action_log_prob",
        composite_action_dist=False,
    ):
        # create a tensordict
        obs = torch.randn(batch, obs_dim, device=device)
        next_obs = torch.randn(batch, obs_dim, device=device)
        if atoms:
            raise NotImplementedError
        else:
            action = torch.randn(batch, action_dim, device=device).clamp(-1, 1)
        reward = torch.randn(batch, 1, device=device)
        done = torch.zeros(batch, 1, dtype=torch.bool, device=device)
        terminated = torch.zeros(batch, 1, dtype=torch.bool, device=device)
        loc_key = "loc"
        scale_key = "scale"
        loc = torch.randn(batch, 4, device=device)
        scale = torch.rand(batch, 4, device=device)
        td = TensorDict(
            batch_size=(batch,),
            source={
                observation_key: obs,
                "next": {
                    observation_key: next_obs,
                    done_key: done,
                    terminated_key: terminated,
                    reward_key: reward,
                },
                action_key: {"action1": action} if composite_action_dist else action,
                sample_log_prob_key: torch.randn_like(action[..., 1]) / 10,
            },
            device=device,
        )
        if composite_action_dist:
            td[("params", "action1", loc_key)] = loc
            td[("params", "action1", scale_key)] = scale
        else:
            td[loc_key] = loc
            td[scale_key] = scale
        return td

    def _create_seq_mock_data_ppo(
        self,
        batch=2,
        T=4,
        obs_dim=3,
        action_dim=4,
        atoms=None,
        device="cpu",
        sample_log_prob_key=None,
        action_key=None,
        composite_action_dist=False,
    ):
        # create a tensordict
        total_obs = torch.randn(batch, T + 1, obs_dim, device=device)
        obs = total_obs[:, :T]
        next_obs = total_obs[:, 1:]
        if atoms:
            action = torch.randn(batch, T, atoms, action_dim, device=device).clamp(
                -1, 1
            )
        else:
            action = torch.randn(batch, T, action_dim, device=device).clamp(-1, 1)
        reward = torch.randn(batch, T, 1, device=device)
        done = torch.zeros(batch, T, 1, dtype=torch.bool, device=device)
        terminated = torch.zeros(batch, T, 1, dtype=torch.bool, device=device)
        mask = torch.ones(batch, T, dtype=torch.bool, device=device)
        action = action.masked_fill_(~mask.unsqueeze(-1), 0.0)
        params_mean = torch.randn_like(action) / 10
        params_scale = torch.rand_like(action) / 10
        loc = params_mean.masked_fill_(~mask.unsqueeze(-1), 0.0)
        scale = params_scale.masked_fill_(~mask.unsqueeze(-1), 0.0)
        if sample_log_prob_key is None:
            if composite_action_dist:
                sample_log_prob_key = ("action", "action1_log_prob")
            else:
                # conforming to composite_lp_aggregate(False)
                sample_log_prob_key = "action_log_prob"

        if action_key is None:
            if composite_action_dist:
                action_key = ("action", "action1")
            else:
                action_key = "action"
        td = TensorDict(
            batch_size=(batch, T),
            source={
                "observation": obs.masked_fill_(~mask.unsqueeze(-1), 0.0),
                "next": {
                    "observation": next_obs.masked_fill_(~mask.unsqueeze(-1), 0.0),
                    "done": done,
                    "terminated": terminated,
                    "reward": reward.masked_fill_(~mask.unsqueeze(-1), 0.0),
                },
                "collector": {"mask": mask},
                action_key: action,
                sample_log_prob_key: (
                    torch.randn_like(action[..., 1]) / 10
                ).masked_fill_(~mask, 0.0),
            },
            device=device,
            names=[None, "time"],
        )
        if composite_action_dist:
            td[("params", "action1", "loc")] = loc
            td[("params", "action1", "scale")] = scale
        else:
            td["loc"] = loc
            td["scale"] = scale

        return td

    @pytest.mark.parametrize("loss_class", (PPOLoss, ClipPPOLoss, KLPENPPOLoss))
    def test_reset_parameters_recursive(self, loss_class):
        actor = self._create_mock_actor()
        value = self._create_mock_value()
        loss_fn = loss_class(actor, value)
        self.reset_parameters_recursive_test(loss_fn)

    @pytest.mark.parametrize("loss_class", (PPOLoss, ClipPPOLoss, KLPENPPOLoss))
    @pytest.mark.parametrize("gradient_mode", (True, False))
    @pytest.mark.parametrize("advantage", ("gae", "vtrace", "td", "td_lambda", None))
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("td_est", list(ValueEstimators) + [None])
    @pytest.mark.parametrize("functional", [True, False])
    @pytest.mark.parametrize("composite_action_dist", [True, False])
    def test_ppo(
        self,
        loss_class,
        device,
        gradient_mode,
        advantage,
        td_est,
        functional,
        composite_action_dist,
    ):
        torch.manual_seed(self.seed)
        td = self._create_seq_mock_data_ppo(
            device=device, composite_action_dist=composite_action_dist
        )

        actor = self._create_mock_actor(
            device=device, composite_action_dist=composite_action_dist
        )
        value = self._create_mock_value(device=device)
        if advantage == "gae":
            advantage = GAE(
                gamma=0.9, lmbda=0.9, value_network=value, differentiable=gradient_mode
            )
        elif advantage == "vtrace":
            advantage = VTrace(
                gamma=0.9,
                value_network=value,
                actor_network=actor,
                differentiable=gradient_mode,
            )
        elif advantage == "td":
            advantage = TD1Estimator(
                gamma=0.9, value_network=value, differentiable=gradient_mode
            )
        elif advantage == "td_lambda":
            advantage = TDLambdaEstimator(
                gamma=0.9, lmbda=0.9, value_network=value, differentiable=gradient_mode
            )
        elif advantage is None:
            pass
        else:
            raise NotImplementedError

        loss_fn = loss_class(
            actor,
            value,
            loss_critic_type="l2",
            functional=functional,
            device=device,
        )
        if composite_action_dist:
            loss_fn.set_keys(
                action=("action", "action1"),
                sample_log_prob=[("action", "action1_log_prob")],
            )
            if advantage is not None:
                advantage.set_keys(sample_log_prob=[("action", "action1_log_prob")])
        if advantage is not None:
            assert not composite_lp_aggregate()
            advantage(td)
        else:
            if td_est is not None:
                loss_fn.make_value_estimator(td_est)

        loss = loss_fn(td)
        if isinstance(loss_fn, KLPENPPOLoss):
            if composite_action_dist:
                kl = loss.pop("kl_approx")
            else:
                kl = loss.pop("kl")
            assert (kl != 0).any()

        loss_critic = loss["loss_critic"]
        loss_objective = loss["loss_objective"] + loss.get("loss_entropy", 0.0)
        loss_critic.backward(retain_graph=True)
        # check that grads are independent and non null
        named_parameters = loss_fn.named_parameters()
        counter = 0
        for name, p in named_parameters:
            if p.grad is not None and p.grad.norm() > 0.0:
                counter += 1
                assert "actor" not in name
                assert "critic" in name
            if p.grad is None:
                assert ("actor" in name) or ("target_" in name)
                assert ("critic" not in name) or ("target_" in name)
        assert counter == 2

        value.zero_grad()
        loss_objective.backward()
        counter = 0
        named_parameters = loss_fn.named_parameters()
        for name, p in named_parameters:
            if p.grad is not None and p.grad.norm() > 0.0:
                counter += 1
                assert "actor" in name
                assert "critic" not in name
            if p.grad is None:
                assert ("actor" not in name) or ("target_" in name)
                assert ("critic" in name) or ("target_" in name)
        assert counter == 2
        actor.zero_grad()

    @pytest.mark.parametrize("loss_class", (PPOLoss, ClipPPOLoss, KLPENPPOLoss))
    @pytest.mark.parametrize("gradient_mode", (True, False))
    @pytest.mark.parametrize("advantage", ("gae", "vtrace", "td", "td_lambda", None))
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("td_est", list(ValueEstimators) + [None])
    @pytest.mark.parametrize("functional", [True, False])
    def test_ppo_composite_no_aggregate(
        self, loss_class, device, gradient_mode, advantage, td_est, functional
    ):
        torch.manual_seed(self.seed)
        td = self._create_seq_mock_data_ppo(device=device, composite_action_dist=True)

        actor = self._create_mock_actor(
            device=device,
            composite_action_dist=True,
        )
        value = self._create_mock_value(device=device)
        if advantage == "gae":
            advantage = GAE(
                gamma=0.9, lmbda=0.9, value_network=value, differentiable=gradient_mode
            )
        elif advantage == "vtrace":
            advantage = VTrace(
                gamma=0.9,
                value_network=value,
                actor_network=actor,
                differentiable=gradient_mode,
            )
        elif advantage == "td":
            advantage = TD1Estimator(
                gamma=0.9, value_network=value, differentiable=gradient_mode
            )
        elif advantage == "td_lambda":
            advantage = TDLambdaEstimator(
                gamma=0.9, lmbda=0.9, value_network=value, differentiable=gradient_mode
            )
        elif advantage is None:
            pass
        else:
            raise NotImplementedError

        loss_fn = loss_class(
            actor,
            value,
            loss_critic_type="l2",
            functional=functional,
            device=device,
        )
        loss_fn.set_keys(
            action=("action", "action1"),
            sample_log_prob=[("action", "action1_log_prob")],
        )
        if advantage is not None:
            advantage.set_keys(sample_log_prob=[("action", "action1_log_prob")])
            advantage(td)
        else:
            if td_est is not None:
                loss_fn.make_value_estimator(td_est)

        loss = loss_fn(td)
        if isinstance(loss_fn, KLPENPPOLoss):
            kl = loss.pop("kl_approx")
            assert (kl != 0).any()
        loss_critic = loss["loss_critic"]
        loss_objective = loss["loss_objective"] + loss.get("loss_entropy", 0.0)
        loss_critic.backward(retain_graph=True)
        # check that grads are independent and non null
        named_parameters = loss_fn.named_parameters()
        counter = 0
        for name, p in named_parameters:
            if p.grad is not None and p.grad.norm() > 0.0:
                counter += 1
                assert "actor" not in name
                assert "critic" in name
            if p.grad is None:
                assert ("actor" in name) or ("target_" in name)
                assert ("critic" not in name) or ("target_" in name)
        assert counter == 2

        value.zero_grad()
        loss_objective.backward()
        counter = 0
        named_parameters = loss_fn.named_parameters()
        for name, p in named_parameters:
            if p.grad is not None and p.grad.norm() > 0.0:
                counter += 1
                assert "actor" in name
                assert "critic" not in name
            if p.grad is None:
                assert ("actor" not in name) or ("target_" in name)
                assert ("critic" in name) or ("target_" in name)
        assert counter == 2
        actor.zero_grad()

    @pytest.mark.parametrize("loss_class", (PPOLoss, ClipPPOLoss, KLPENPPOLoss))
    @pytest.mark.parametrize("gradient_mode", (True,))
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("composite_action_dist", [True, False])
    def test_ppo_state_dict(
        self, loss_class, device, gradient_mode, composite_action_dist
    ):
        torch.manual_seed(self.seed)

        actor = self._create_mock_actor(
            device=device, composite_action_dist=composite_action_dist
        )
        value = self._create_mock_value(device=device)
        loss_fn = loss_class(
            actor,
            value,
            loss_critic_type="l2",
            device=device,
        )
        sd = loss_fn.state_dict()
        loss_fn2 = loss_class(
            actor,
            value,
            loss_critic_type="l2",
            device=device,
        )
        loss_fn2.load_state_dict(sd)

    @pytest.mark.parametrize("loss_class", (PPOLoss, ClipPPOLoss, KLPENPPOLoss))
    @pytest.mark.parametrize("advantage", ("gae", "vtrace", "td", "td_lambda", None))
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("composite_action_dist", [True, False])
    def test_ppo_shared(self, loss_class, device, advantage, composite_action_dist):
        torch.manual_seed(self.seed)
        td = self._create_seq_mock_data_ppo(
            device=device, composite_action_dist=composite_action_dist
        )

        actor, value = self._create_mock_actor_value(
            device=device, composite_action_dist=composite_action_dist
        )
        if advantage == "gae":
            advantage = GAE(
                gamma=0.9,
                lmbda=0.9,
                value_network=value,
            )
        elif advantage == "vtrace":
            advantage = VTrace(
                gamma=0.9,
                value_network=value,
                actor_network=actor,
            )
        elif advantage == "td":
            advantage = TD1Estimator(
                gamma=0.9,
                value_network=value,
            )
        elif advantage == "td_lambda":
            advantage = TDLambdaEstimator(
                gamma=0.9,
                lmbda=0.9,
                value_network=value,
            )
        elif advantage is None:
            pass
        else:
            raise NotImplementedError
        loss_fn = loss_class(
            actor,
            value,
            loss_critic_type="l2",
            separate_losses=True,
            device=device,
        )

        if advantage is not None:
            if composite_action_dist:
                advantage.set_keys(sample_log_prob=[("action", "action1_log_prob")])
            advantage(td)

        if composite_action_dist:
            loss_fn.set_keys(
                action=("action", "action1"),
                sample_log_prob=[("action", "action1_log_prob")],
            )
        loss = loss_fn(td)

        loss_critic = loss["loss_critic"]
        loss_objective = loss["loss_objective"] + loss.get("loss_entropy", 0.0)
        loss_critic.backward(retain_graph=True)
        # check that grads are independent and non null
        named_parameters = loss_fn.named_parameters()
        counter = 0
        for name, p in named_parameters:
            if p.grad is not None and p.grad.norm() > 0.0:
                counter += 1
                assert "actor" not in name
                assert "critic" in name
            if p.grad is None:
                assert ("actor" in name) or ("target_" in name)
                assert ("critic" not in name) or ("target_" in name)
        assert counter == 2

        value.zero_grad()
        loss_objective.backward()
        named_parameters = loss_fn.named_parameters()
        counter = 0
        for name, p in named_parameters:
            if p.grad is not None and p.grad.norm() > 0.0:
                counter += 1
                assert "actor" in name
                assert "critic" not in name
            if p.grad is None:
                assert ("actor" not in name) or ("target_" in name)
                assert ("critic" in name) or ("target_" in name)
        actor.zero_grad()
        assert counter == 4

    @pytest.mark.parametrize("loss_class", (PPOLoss, ClipPPOLoss, KLPENPPOLoss))
    @pytest.mark.parametrize(
        "advantage",
        (
            "gae",
            "vtrace",
            "td",
            "td_lambda",
        ),
    )
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("separate_losses", [True, False])
    @pytest.mark.parametrize("composite_action_dist", [True, False])
    def test_ppo_shared_seq(
        self,
        loss_class,
        device,
        advantage,
        separate_losses,
        composite_action_dist,
    ):
        """Tests PPO with shared module with and without passing twice across the common module."""
        torch.manual_seed(self.seed)
        td = self._create_seq_mock_data_ppo(
            device=device, composite_action_dist=composite_action_dist
        )

        model, actor, value = self._create_mock_actor_value_shared(
            device=device, composite_action_dist=composite_action_dist
        )
        value2 = value[-1]  # prune the common module
        if advantage == "gae":
            advantage = GAE(
                gamma=0.9,
                lmbda=0.9,
                value_network=value,
            )
        elif advantage == "vtrace":
            advantage = VTrace(
                gamma=0.9,
                value_network=value,
                actor_network=actor,
            )
        elif advantage == "td":
            advantage = TD1Estimator(
                gamma=0.9,
                value_network=value,
            )
        elif advantage == "td_lambda":
            advantage = TDLambdaEstimator(
                gamma=0.9,
                lmbda=0.9,
                value_network=value,
            )
        else:
            raise NotImplementedError
        loss_fn = loss_class(
            actor,
            value,
            loss_critic_type="l2",
            separate_losses=separate_losses,
            entropy_coeff=0.0,
            device=device,
        )

        loss_fn2 = loss_class(
            actor,
            value2,
            loss_critic_type="l2",
            separate_losses=separate_losses,
            entropy_coeff=0.0,
            device=device,
        )

        if advantage is not None:
            if composite_action_dist:
                advantage.set_keys(sample_log_prob=[("action", "action1_log_prob")])
            advantage(td)

        if composite_action_dist:
            loss_fn.set_keys(
                action=("action", "action1"),
                sample_log_prob=[("action", "action1_log_prob")],
            )
            loss_fn2.set_keys(
                action=("action", "action1"),
                sample_log_prob=[("action", "action1_log_prob")],
            )

        loss = loss_fn(td).exclude("entropy")
        if composite_action_dist:
            loss = loss.exclude("composite_entropy")

        sum(val for key, val in loss.items() if key.startswith("loss_")).backward()
        grad = TensorDict(dict(model.named_parameters()), []).apply(
            lambda x: x.grad.clone()
        )
        loss2 = loss_fn2(td).exclude("entropy")
        if composite_action_dist:
            loss2 = loss2.exclude("composite_entropy")

        model.zero_grad()
        sum(val for key, val in loss2.items() if key.startswith("loss_")).backward()
        grad2 = TensorDict(dict(model.named_parameters()), []).apply(
            lambda x: x.grad.clone()
        )
        if composite_action_dist and loss_class is KLPENPPOLoss:
            # KL computation for composite dist is based on randomly
            # sampled data, thus will not be the same.
            # Similarly, objective loss depends on the KL, so ir will
            # not be the same either.
            # Finally, gradients will be different too.
            loss.pop("kl", None)
            loss2.pop("kl", None)
            loss.pop("loss_objective", None)
            loss2.pop("loss_objective", None)
            assert_allclose_td(loss, loss2)
        else:
            assert_allclose_td(loss, loss2)
            assert_allclose_td(grad, grad2)
        model.zero_grad()

    @pytest.mark.skipif(
        not _has_functorch, reason=f"functorch not found, {FUNCTORCH_ERR}"
    )
    @pytest.mark.parametrize("loss_class", (PPOLoss, ClipPPOLoss, KLPENPPOLoss))
    @pytest.mark.parametrize("gradient_mode", (True, False))
    @pytest.mark.parametrize("advantage", ("gae", "vtrace", "td", "td_lambda", None))
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("composite_action_dist", [True, False])
    def test_ppo_diff(
        self, loss_class, device, gradient_mode, advantage, composite_action_dist
    ):
        torch.manual_seed(self.seed)
        td = self._create_seq_mock_data_ppo(
            device=device, composite_action_dist=composite_action_dist
        )

        actor = self._create_mock_actor(
            device=device, composite_action_dist=composite_action_dist
        )
        value = self._create_mock_value(device=device)
        if advantage == "gae":
            advantage = GAE(
                gamma=0.9, lmbda=0.9, value_network=value, differentiable=gradient_mode
            )
        elif advantage == "vtrace":
            advantage = VTrace(
                gamma=0.9,
                value_network=value,
                actor_network=actor,
                differentiable=gradient_mode,
            )
        elif advantage == "td":
            advantage = TD1Estimator(
                gamma=0.9, value_network=value, differentiable=gradient_mode
            )
        elif advantage == "td_lambda":
            advantage = TDLambdaEstimator(
                gamma=0.9, lmbda=0.9, value_network=value, differentiable=gradient_mode
            )
        elif advantage is None:
            pass
        else:
            raise NotImplementedError

        loss_fn = loss_class(
            actor,
            value,
            loss_critic_type="l2",
            device=device,
        )

        params = TensorDict.from_module(loss_fn, as_module=True)

        # fill params with zero
        def zero_param(p):
            if isinstance(p, nn.Parameter):
                p.data.zero_()

        params.apply(zero_param, filter_empty=True)

        # assert len(list(floss_fn.parameters())) == 0
        with params.to_module(loss_fn):
            if advantage is not None:
                if composite_action_dist:
                    advantage.set_keys(sample_log_prob=[("action", "action1_log_prob")])
                advantage(td)
            if composite_action_dist:
                loss_fn.set_keys(
                    action=("action", "action1"),
                    sample_log_prob=[("action", "action1_log_prob")],
                )
            loss = loss_fn(td)

        loss_critic = loss["loss_critic"]
        loss_objective = loss["loss_objective"] + loss.get("loss_entropy", 0.0)
        loss_critic.backward(retain_graph=True)
        # check that grads are independent and non null
        named_parameters = loss_fn.named_parameters()
        for name, p in params.items(True, True):
            if isinstance(name, tuple):
                name = "-".join(name)
            if not isinstance(p, nn.Parameter):
                continue
            if p.grad is not None and p.grad.norm() > 0.0:
                assert "actor" not in name
                assert "critic" in name
            if p.grad is None:
                assert "actor" in name
                assert "critic" not in name

        for p in params.values(True, True):
            p.grad = None
        loss_objective.backward()
        named_parameters = loss_fn.named_parameters()
        for name, other_p in named_parameters:
            p = params.get(tuple(name.split(".")))
            assert other_p.shape == p.shape
            assert other_p.dtype == p.dtype
            assert other_p.device == p.device
            if p.grad is not None and p.grad.norm() > 0.0:
                assert "actor" in name
                assert "critic" not in name
            if p.grad is None:
                assert "actor" not in name
                assert "critic" in name
        for param in params.values(True, True):
            param.grad = None

    @pytest.mark.parametrize("loss_class", (PPOLoss, ClipPPOLoss, KLPENPPOLoss))
    @pytest.mark.parametrize(
        "td_est",
        [
            ValueEstimators.TD1,
            ValueEstimators.TD0,
            ValueEstimators.GAE,
            ValueEstimators.VTrace,
            ValueEstimators.TDLambda,
        ],
    )
    @pytest.mark.parametrize("composite_action_dist", [True, False])
    def test_ppo_tensordict_keys(self, loss_class, td_est, composite_action_dist):
        assert not composite_lp_aggregate()
        actor = self._create_mock_actor(composite_action_dist=composite_action_dist)
        value = self._create_mock_value()

        loss_fn = loss_class(actor, value, loss_critic_type="l2")

        default_keys = {
            "advantage": "advantage",
            "value_target": "value_target",
            "value": "state_value",
            "sample_log_prob": "action_log_prob"
            if not composite_action_dist
            else ("action", "action1_log_prob"),
            "action": "action" if not composite_action_dist else ("action", "action1"),
            "reward": "reward",
            "done": "done",
            "terminated": "terminated",
        }

        self.tensordict_keys_test(
            loss_fn,
            default_keys=default_keys,
            td_est=td_est,
        )

        value_key = "state_value_test"
        value = self._create_mock_value(out_keys=[value_key])
        loss_fn = loss_class(actor, value, loss_critic_type="l2")

        key_mapping = {
            "advantage": ("advantage", "advantage_new"),
            "value_target": ("value_target", "value_target_new"),
            "value": ("value", value_key),
            "reward": ("reward", "reward_test"),
            "done": ("done", ("done", "test")),
            "terminated": ("terminated", ("terminated", "test")),
        }
        self.set_advantage_keys_through_loss_test(loss_fn, td_est, key_mapping)

    @pytest.mark.parametrize("loss_class", (PPOLoss, ClipPPOLoss, KLPENPPOLoss))
    @pytest.mark.parametrize("advantage", ("gae", "vtrace", "td", "td_lambda", None))
    @pytest.mark.parametrize("td_est", list(ValueEstimators) + [None])
    def test_ppo_tensordict_keys_run(self, loss_class, advantage, td_est):
        """Test PPO loss module with non-default tensordict keys."""
        torch.manual_seed(self.seed)
        gradient_mode = True
        tensor_keys = {
            "advantage": "advantage_test",
            "value_target": "value_target_test",
            "value": "state_value_test",
            "sample_log_prob": "action_log_prob_test",
            "action": "action_test",
        }

        td = self._create_seq_mock_data_ppo(
            sample_log_prob_key=tensor_keys["sample_log_prob"],
            action_key=tensor_keys["action"],
        )
        actor = self._create_mock_actor(
            sample_log_prob_key=tensor_keys["sample_log_prob"],
            action_key=tensor_keys["action"],
        )
        value = self._create_mock_value(out_keys=[tensor_keys["value"]])

        if advantage == "gae":
            advantage = GAE(
                gamma=0.9,
                lmbda=0.9,
                value_network=value,
                differentiable=gradient_mode,
            )
        elif advantage == "vtrace":
            advantage = VTrace(
                gamma=0.9,
                value_network=value,
                actor_network=actor,
                differentiable=gradient_mode,
            )
        elif advantage == "td":
            advantage = TD1Estimator(
                gamma=0.9,
                value_network=value,
                differentiable=gradient_mode,
            )
        elif advantage == "td_lambda":
            advantage = TDLambdaEstimator(
                gamma=0.9,
                lmbda=0.9,
                value_network=value,
                differentiable=gradient_mode,
            )
        elif advantage is None:
            pass
        else:
            raise NotImplementedError

        loss_fn = loss_class(actor, value, loss_critic_type="l2")
        loss_fn.set_keys(**tensor_keys)
        if advantage is not None:
            # collect tensordict key names for the advantage module
            adv_keys = {
                key: value
                for key, value in tensor_keys.items()
                if key in asdict(GAE._AcceptedKeys()).keys()
            }
            advantage.set_keys(**adv_keys)
            advantage(td)
        else:
            if td_est is not None:
                loss_fn.make_value_estimator(td_est)

        loss = loss_fn(td)

        loss_critic = loss["loss_critic"]
        loss_objective = loss["loss_objective"] + loss.get("loss_entropy", 0.0)
        loss_critic.backward(retain_graph=True)
        # check that grads are independent and non null
        named_parameters = loss_fn.named_parameters()
        counter = 0
        for name, p in named_parameters:
            if p.grad is not None and p.grad.norm() > 0.0:
                counter += 1
                assert "actor" not in name
                assert "critic" in name
            if p.grad is None:
                assert ("actor" in name) or ("target" in name)
                assert ("critic" not in name) or ("target" in name)
        assert counter == 2

        value.zero_grad()
        loss_objective.backward()
        counter = 0
        named_parameters = loss_fn.named_parameters()
        for name, p in named_parameters:
            if p.grad is not None and p.grad.norm() > 0.0:
                counter += 1
                assert "actor" in name
                assert "critic" not in name
            if p.grad is None:
                assert ("actor" not in name) or ("target" in name)
                assert ("critic" in name) or ("target" in name)
        assert counter == 2
        actor.zero_grad()

    @pytest.mark.parametrize("loss_class", (PPOLoss, ClipPPOLoss, KLPENPPOLoss))
    @pytest.mark.parametrize("action_key", ["action", "action2"])
    @pytest.mark.parametrize("sample_log_prob_key", ["samplelogprob", "samplelogprob2"])
    @pytest.mark.parametrize("observation_key", ["observation", "observation2"])
    @pytest.mark.parametrize("reward_key", ["reward", "reward2"])
    @pytest.mark.parametrize("done_key", ["done", "done2"])
    @pytest.mark.parametrize("terminated_key", ["terminated", "terminated2"])
    @pytest.mark.parametrize(
        "composite_action_dist",
        [False],
    )
    def test_ppo_notensordict(
        self,
        loss_class,
        action_key,
        sample_log_prob_key,
        observation_key,
        reward_key,
        done_key,
        terminated_key,
        composite_action_dist,
    ):
        torch.manual_seed(self.seed)
        td = self._create_mock_data_ppo(
            observation_key=observation_key,
            action_key=action_key,
            sample_log_prob_key=sample_log_prob_key,
            reward_key=reward_key,
            done_key=done_key,
            terminated_key=terminated_key,
            composite_action_dist=composite_action_dist,
        )

        actor = self._create_mock_actor(
            observation_key=observation_key,
            sample_log_prob_key=sample_log_prob_key,
            composite_action_dist=composite_action_dist,
            action_key=action_key,
        )
        value = self._create_mock_value(observation_key=observation_key)

        loss = loss_class(actor_network=actor, critic_network=value)
        loss.set_keys(
            action=action_key,
            reward=reward_key,
            done=done_key,
            terminated=terminated_key,
            sample_log_prob=sample_log_prob_key,
        )

        kwargs = {
            action_key: td.get(action_key),
            observation_key: td.get(observation_key),
            sample_log_prob_key: td.get(sample_log_prob_key),
            f"next_{reward_key}": td.get(("next", reward_key)),
            f"next_{done_key}": td.get(("next", done_key)),
            f"next_{terminated_key}": td.get(("next", terminated_key)),
            f"next_{observation_key}": td.get(("next", observation_key)),
        }
        if loss_class is KLPENPPOLoss:
            loc_key = "params" if composite_action_dist else "loc"
            scale_key = "params" if composite_action_dist else "scale"
            kwargs.update({loc_key: td.get(loc_key), scale_key: td.get(scale_key)})

        td = TensorDict(kwargs, td.batch_size, names=["time"]).unflatten_keys("_")

        # setting the seed for each loss so that drawing the random samples from
        # value network leads to same numbers for both runs
        torch.manual_seed(self.seed)
        beta = getattr(loss, "beta", None)
        if beta is not None:
            beta = beta.clone()
        loss_val = loss(**kwargs)
        torch.manual_seed(self.seed)
        if beta is not None:
            loss.beta = beta.clone()
        loss_val_td = loss(td)

        for i, out_key in enumerate(loss.out_keys):
            torch.testing.assert_close(
                loss_val_td.get(out_key), loss_val[i], msg=out_key
            )

        # test select
        torch.manual_seed(self.seed)
        if beta is not None:
            loss.beta = beta.clone()
        loss.select_out_keys("loss_objective", "loss_critic")
        if torch.__version__ >= "2.0.0":
            loss_obj, loss_crit = loss(**kwargs)
        else:
            with pytest.raises(
                RuntimeError,
                match="You are likely using tensordict.nn.dispatch with keyword arguments",
            ):
                loss_obj, loss_crit = loss(**kwargs)
            return
        assert loss_obj == loss_val_td.get("loss_objective")
        assert loss_crit == loss_val_td.get("loss_critic")

    @pytest.mark.parametrize("loss_class", (PPOLoss, ClipPPOLoss, KLPENPPOLoss))
    @pytest.mark.parametrize("reduction", [None, "none", "mean", "sum"])
    @pytest.mark.parametrize("composite_action_dist", [True, False])
    def test_ppo_reduction(self, reduction, loss_class, composite_action_dist):
        torch.manual_seed(self.seed)
        device = (
            torch.device("cpu")
            if torch.cuda.device_count() == 0
            else torch.device("cuda")
        )
        td = self._create_seq_mock_data_ppo(
            device=device, composite_action_dist=composite_action_dist
        )
        actor = self._create_mock_actor(
            device=device, composite_action_dist=composite_action_dist
        )
        value = self._create_mock_value(device=device)
        advantage = GAE(
            gamma=0.9,
            lmbda=0.9,
            value_network=value,
        )
        loss_fn = loss_class(
            actor,
            value,
            loss_critic_type="l2",
            reduction=reduction,
        )
        advantage(td)
        if composite_action_dist:
            loss_fn.set_keys(
                action=("action", "action1"),
                sample_log_prob=[("action", "action1_log_prob")],
            )
        loss = loss_fn(td)
        if reduction == "none":
            for key in loss.keys():
                if key.startswith("loss_"):
                    assert loss[key].shape == td.shape, key
        else:
            for key in loss.keys():
                if not key.startswith("loss_"):
                    continue
                assert loss[key].shape == torch.Size([])

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("loss_class", (PPOLoss, ClipPPOLoss, KLPENPPOLoss))
    @pytest.mark.parametrize("clip_value", [True, False, None, 0.5, torch.tensor(0.5)])
    @pytest.mark.parametrize("composite_action_dist", [True, False])
    def test_ppo_value_clipping(
        self, clip_value, loss_class, device, composite_action_dist
    ):
        torch.manual_seed(self.seed)
        td = self._create_seq_mock_data_ppo(
            device=device, composite_action_dist=composite_action_dist
        )
        actor = self._create_mock_actor(
            device=device, composite_action_dist=composite_action_dist
        )
        value = self._create_mock_value(device=device)
        advantage = GAE(
            gamma=0.9,
            lmbda=0.9,
            value_network=value,
        )

        if isinstance(clip_value, bool) and loss_class is not ClipPPOLoss:
            with pytest.raises(
                ValueError,
                match=f"clip_value must be a float or a scalar tensor, got {clip_value}.",
            ):
                loss_fn = loss_class(
                    actor,
                    value,
                    loss_critic_type="l2",
                    clip_value=clip_value,
                    device=device,
                )

        else:
            loss_fn = loss_class(
                actor,
                value,
                loss_critic_type="l2",
                clip_value=clip_value,
                device=device,
            )
            advantage(td)
            if composite_action_dist:
                loss_fn.set_keys(
                    action=("action", "action1"),
                    sample_log_prob=[("action", "action1_log_prob")],
                )

            value = td.pop(loss_fn.tensor_keys.value)

            if clip_value:
                # Test it fails without value key
                with pytest.raises(
                    KeyError,
                    match=f"clip_value is set to {loss_fn.clip_value}, but the key "
                    "state_value was not found in the input tensordict. "
                    "Make sure that the.*passed to PPO exists in "
                    "the input tensordict.",
                ):
                    loss = loss_fn(td)

            # Add value back to td
            td.set(loss_fn.tensor_keys.value, value)

            # Test it works with value key
            loss = loss_fn(td)
            assert "loss_critic" in loss.keys()

    def test_ppo_asymmetric_clip_epsilon(self):
        # a (low, high) clip_epsilon pair registers DAPO-style separate
        # bounds; a float keeps the legacy schedulable clip_epsilon buffer
        torch.manual_seed(self.seed)
        td = self._create_mock_data_ppo()
        actor = self._create_mock_actor()
        value = self._create_mock_value()
        advantage = GAE(gamma=0.9, lmbda=0.9, value_network=value)
        advantage(td)
        with torch.no_grad():
            current_log_prob = actor.get_dist(td).log_prob(td["action"])
        td["action_log_prob"] = current_log_prob - torch.tensor(1.25).log()
        td["advantage"] = torch.ones_like(td["advantage"])

        loss_sym = ClipPPOLoss(actor, value, clip_epsilon=0.2)
        loss_asym = ClipPPOLoss(actor, value, clip_epsilon=(0.2, 0.28))
        sym_buffers = dict(loss_sym.named_buffers())
        asym_buffers = dict(loss_asym.named_buffers())
        assert "clip_epsilon" in sym_buffers
        assert "clip_epsilon_low" not in sym_buffers
        assert "clip_epsilon" not in asym_buffers
        assert asym_buffers["clip_epsilon_low"] == 0.2
        assert asym_buffers["clip_epsilon_high"] == 0.28
        low, high = loss_asym._clip_bounds
        torch.testing.assert_close(low, torch.tensor(0.8).log())
        torch.testing.assert_close(high, torch.tensor(1.28).log())

        # an equal-bounds tuple matches the symmetric float exactly
        loss_eq = ClipPPOLoss(actor, value, clip_epsilon=(0.2, 0.2))
        torch.manual_seed(self.seed)
        out_sym = loss_sym(td.clone())
        torch.manual_seed(self.seed)
        out_eq = loss_eq(td.clone())
        torch.testing.assert_close(out_sym["loss_objective"], out_eq["loss_objective"])
        out_asym = loss_asym(td.clone())
        torch.testing.assert_close(out_sym["loss_objective"], torch.tensor(-1.2))
        torch.testing.assert_close(out_asym["loss_objective"], torch.tensor(-1.25))
        torch.testing.assert_close(out_sym["clip_fraction"], torch.tensor(1.0))
        torch.testing.assert_close(out_asym["clip_fraction"], torch.tensor(0.0))

        # both buffer flavors accept scheduled scalar assignment
        loss_sym.clip_epsilon = 0.1
        assert loss_sym.clip_epsilon == 0.1
        loss_asym.clip_epsilon_high = 0.5
        assert loss_asym.clip_epsilon_high == 0.5
        assert isinstance(loss_asym.clip_epsilon_high, torch.Tensor)
        # scheduling the wrong flavor fails loudly instead of silently
        # creating a shadow attribute that the clipping never reads
        with pytest.raises(AttributeError, match="asymmetric"):
            loss_asym.clip_epsilon = 0.1
        with pytest.raises(AttributeError, match="symmetric"):
            loss_sym.clip_epsilon_low = 0.1

    def test_ppo_asymmetric_clip_epsilon_validation(self):
        actor = self._create_mock_actor()
        value = self._create_mock_value()
        with pytest.raises(ValueError, match="length 2"):
            ClipPPOLoss(actor, value, clip_epsilon=(0.1, 0.2, 0.3))
        with pytest.raises(ValueError, match="non-negative"):
            ClipPPOLoss(actor, value, clip_epsilon=(-0.1, 0.2))
        with pytest.raises(ValueError, match="must be < 1"):
            ClipPPOLoss(actor, value, clip_epsilon=(1.0, 0.2))
        with pytest.raises(ValueError, match="clip_value=True"):
            ClipPPOLoss(actor, value, clip_epsilon=(0.2, 0.28), clip_value=True)

    @pytest.mark.parametrize("composite_action_dist", [False, True])
    def test_ppo_decoupled_proximal_policy(self, composite_action_dist):
        # delay_actor=True: the clipping acts on r = pi_theta / pi_prox, with
        # pi_prox running on the target params, and the surrogate is
        # re-weighted by pi_prox / pi_behav (decoupled clipped objective of
        # Hilton et al. 2021, https://arxiv.org/abs/2110.00641)
        torch.manual_seed(self.seed)
        batch = 16
        td = self._create_mock_data_ppo(
            batch=batch, composite_action_dist=composite_action_dist
        )
        actor = self._create_mock_actor(composite_action_dist=composite_action_dist)
        value = self._create_mock_value()
        advantage = torch.randn(batch, 1)
        td["advantage"] = advantage
        td["value_target"] = torch.randn(batch, 1)
        if composite_action_dist:
            action = td.select(("action", "action1"))
            lp_key = ("action", "action1_log_prob")
        else:
            action = td["action"]
            lp_key = "action_log_prob"

        def make_loss(**kwargs):
            loss = ClipPPOLoss(
                actor, value, clip_epsilon=0.2, entropy_bonus=False, **kwargs
            )
            if composite_action_dist:
                loss.set_keys(action=("action", "action1"), sample_log_prob=[lp_key])
            return loss

        def log_prob_with(params):
            with torch.no_grad(), params.to_module(actor, preserve_module_state=False):
                lp = actor.get_dist(td.clone()).log_prob(action)
            return _sum_td_features(lp) if is_tensor_collection(lp) else lp

        def decoupled_objective(lp_cur, lp_prox, lp_behav):
            ratio = (lp_cur - lp_prox).exp().unsqueeze(-1)
            weight = (lp_prox - lp_behav).exp().unsqueeze(-1)
            gain = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
            return -(weight * gain).mean()

        loss_fn = make_loss(delay_actor=True)
        # only the actor gets a proximal copy
        assert "target_actor_network_params" in dict(loss_fn.named_children())
        assert "target_critic_network_params" not in dict(loss_fn.named_children())
        updater = SoftUpdate(loss_fn, eps=0.5)
        # move the policy away from the proximal snapshot taken at construction
        with torch.no_grad():
            for p in actor.parameters():
                p.add_(0.5 * torch.randn_like(p))
        lp_cur = log_prob_with(loss_fn.actor_network_params)
        lp_prox = log_prob_with(loss_fn.target_actor_network_params)
        assert not torch.allclose(lp_cur, lp_prox)

        # proximal == behavior policy: the decoupled loss is the standard one
        td[lp_key] = lp_prox
        out = loss_fn(td.clone())
        out_std = make_loss()(td.clone())
        for key in (
            "loss_objective",
            "clip_fraction",
            "ESS",
            "kl_approx",
            "max_ratio",
            "mean_ratio",
        ):
            torch.testing.assert_close(out[key], out_std[key], msg=key)

        # proximal != behavior policy: hand-computed decoupled objective
        lp_behav = lp_prox - 0.3 * torch.randn(batch)
        td[lp_key] = lp_behav
        out = loss_fn(td.clone())
        torch.testing.assert_close(
            out["loss_objective"], decoupled_objective(lp_cur, lp_prox, lp_behav)
        )
        ratio = (lp_cur - lp_prox).exp()
        torch.testing.assert_close(
            out["clip_fraction"], ((ratio < 0.8) | (ratio > 1.2)).float().mean()
        )
        torch.testing.assert_close(out["kl_approx"], (lp_prox - lp_cur).mean())
        # the ratio statistics describe the weights the data is multiplied by
        torch.testing.assert_close(out["mean_ratio"], (lp_cur - lp_behav).exp().mean())

        # stepping the updater moves the proximal policy and the loss follows
        source_before = loss_fn.actor_network_params.clone()
        target_before = loss_fn.target_actor_network_params.clone()
        updater.step()
        for key, target_after in loss_fn.target_actor_network_params.items(True, True):
            torch.testing.assert_close(
                target_after,
                target_before.get(key).lerp(source_before.get(key), 0.5),
            )
        lp_prox_new = log_prob_with(loss_fn.target_actor_network_params)
        assert not torch.allclose(lp_prox_new, lp_prox)
        torch.testing.assert_close(
            loss_fn(td.clone())["loss_objective"],
            decoupled_objective(lp_cur, lp_prox_new, lp_behav),
        )

    def test_ppo_max_importance_ratio(self):
        # the behavior ratio pi_theta / pi_behav is capped at max_importance_ratio
        # by lifting the detached behavior log-prob: a capped sample keeps a
        # policy gradient (scaled by the cap) rather than the zero gradient a
        # clamp on the ratio would give
        torch.manual_seed(self.seed)
        batch = 4
        td = self._create_mock_data_ppo(batch=batch)
        actor = self._create_mock_actor()
        value = self._create_mock_value()
        td["value_target"] = torch.randn(batch, 1)
        with torch.no_grad():
            lp_orig = actor.get_dist(td.clone()).log_prob(td["action"])
        td["action_log_prob"] = lp_orig - torch.tensor(10.0).log()  # ratio = 10
        with pytest.raises(ValueError, match="max_importance_ratio"):
            ClipPPOLoss(actor, value, max_importance_ratio=0.0)
        loss_capped = ClipPPOLoss(
            actor, value, entropy_bonus=False, max_importance_ratio=4.0
        )
        loss_plain = ClipPPOLoss(actor, value, entropy_bonus=False)
        tol = {"rtol": 1e-4, "atol": 1e-4}

        # negative advantage: the unclipped branch is selected
        td["advantage"] = -torch.ones(batch, 1)
        torch.testing.assert_close(
            loss_plain(td.clone())["loss_objective"], torch.tensor(10.0), **tol
        )
        out = loss_capped(td.clone())
        torch.testing.assert_close(out["loss_objective"], torch.tensor(4.0), **tol)
        torch.testing.assert_close(out["max_ratio"], torch.tensor(4.0), **tol)
        out["loss_objective"].backward()
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in actor.parameters()
        )
        # positive advantage: the clipped branch is selected, 1.2 * 4 / 10
        td["advantage"] = torch.ones(batch, 1)
        torch.testing.assert_close(
            loss_plain(td.clone())["loss_objective"], torch.tensor(-1.2), **tol
        )
        torch.testing.assert_close(
            loss_capped(td.clone())["loss_objective"], torch.tensor(-0.48), **tol
        )

        # with a decoupled proximal policy the cap acts on the total ratio
        # pi_theta / pi_behav = r * (pi_prox / pi_behav)
        loss_dec = ClipPPOLoss(
            actor,
            value,
            entropy_bonus=False,
            delay_actor=True,
            max_importance_ratio=4.0,
        )
        SoftUpdate(loss_dec, eps=0.9)
        with torch.no_grad():
            for p in actor.parameters():
                p.add_(0.5 * torch.randn_like(p))
            lp_cur = actor.get_dist(td.clone()).log_prob(td["action"])
        advantage = torch.randn(batch, 1)
        td["advantage"] = advantage
        ratio = (lp_cur - lp_orig).exp().unsqueeze(-1)
        weight = torch.minimum(torch.tensor(10.0), 4.0 / ratio)
        gain = torch.minimum(
            ratio * weight * advantage, ratio.clamp(0.8, 1.2) * weight * advantage
        )
        torch.testing.assert_close(
            loss_dec(td.clone())["loss_objective"], -gain.mean(), **tol
        )

    def test_ppo_kl_pen_decoupled_proximal_policy(self):
        # delay_actor=True: the KL penalty is measured against the proximal
        # policy held in the target params rather than against the behavior
        # distribution parameters stored in the data, while the surrogate keeps
        # the behavior ratio pi_theta / pi_behav
        torch.manual_seed(self.seed)
        batch = 16
        td = self._create_mock_data_ppo(batch=batch)
        actor = self._create_mock_actor()
        value = self._create_mock_value()
        advantage = torch.randn(batch, 1)
        td["advantage"] = advantage
        td["value_target"] = torch.randn(batch, 1)
        loss_fn = KLPENPPOLoss(
            actor, value, entropy_bonus=False, beta=1.0, delay_actor=True
        )
        SoftUpdate(loss_fn, eps=0.9)
        with torch.no_grad():
            for p in actor.parameters():
                p.add_(0.5 * torch.randn_like(p))
            dist_cur = actor.get_dist(td.clone())
            lp_cur = dist_cur.log_prob(td["action"])
            with loss_fn.target_actor_network_params.to_module(
                actor, preserve_module_state=False
            ):
                dist_prox = actor.get_dist(td.clone())
            lp_prox = dist_prox.log_prob(td["action"])
            kl = torch.distributions.kl.kl_divergence(dist_prox, dist_cur)
        lp_behav = lp_prox - 0.3 * torch.randn(batch)
        td["action_log_prob"] = lp_behav
        # the behavior distribution parameters stored in the data are far off
        # and must not enter the penalty
        td["loc"] = td["loc"] + 100.0
        out = loss_fn(td.clone())
        torch.testing.assert_close(out["kl"], kl.unsqueeze(-1))
        ratio_behav = (lp_cur - lp_behav).exp().unsqueeze(-1)
        torch.testing.assert_close(
            out["loss_objective"], -(ratio_behav * advantage - kl.unsqueeze(-1)).mean()
        )

    def test_ppo_delay_actor_requires_functional(self):
        actor = self._create_mock_actor()
        value = self._create_mock_value()
        with pytest.raises(ValueError, match="functional=True"):
            ClipPPOLoss(actor, value, delay_actor=True, functional=False)

    @pytest.mark.parametrize("loss_class", (PPOLoss, ClipPPOLoss, KLPENPPOLoss))
    def test_ppo_flat_advantage_raises(self, loss_class):
        # a flat [B] advantage against the [B, 1] log-weight would silently
        # broadcast to a [B, B] outer product: the loss must refuse it
        torch.manual_seed(self.seed)
        td = self._create_mock_data_ppo()
        actor = self._create_mock_actor()
        value = self._create_mock_value()
        loss_fn = loss_class(actor, value)
        td["advantage"] = torch.randn(td.shape)
        td["value_target"] = torch.randn(*td.shape, 1)
        td["state_value"] = torch.randn(*td.shape, 1)
        with pytest.raises(ValueError, match="outer\\s+product"):
            loss_fn(td)
        # the canonical [B, 1] advantage passes
        td["advantage"] = td["advantage"].unsqueeze(-1)
        loss_fn(td)

    def test_broadcast_advantage_to_log_weight(self):
        # per-token objectives carry a [*B, *token_dims, 1] log-weight; a
        # decision-level [*B, 1] advantage is broadcast over the token dims so
        # the surrogate stays elementwise (no caller-side expand).
        from torchrl.objectives.ppo import _broadcast_advantage_to_log_weight

        adv = torch.randn(4, 1)
        lw = torch.randn(4, 3, 7, 1)  # [B, chunk, dims, 1]
        out = _broadcast_advantage_to_log_weight(adv, lw)
        assert out.shape == lw.shape
        # every token shares its decision's advantage
        torch.testing.assert_close(out, adv.reshape(4, 1, 1, 1).expand(4, 3, 7, 1))
        # no-op when shapes already match (the standard one-ratio-per-sample case)
        match = torch.randn(4, 1)
        assert _broadcast_advantage_to_log_weight(match, torch.randn(4, 1)) is match
        # a flat [B] advantage (no trailing value dim) is left untouched, so the
        # outer-product guard still fires on it
        flat = torch.randn(4)
        assert _broadcast_advantage_to_log_weight(flat, torch.randn(4, 1)) is flat
        # a non-prefix batch is left untouched (guard catches genuine mismatches)
        bad = torch.randn(5, 1)
        assert _broadcast_advantage_to_log_weight(bad, torch.randn(4, 3, 1)) is bad

    def test_ppo_composite_dists(self):
        d = torch.distributions

        make_params = TensorDictModule(
            lambda: (
                torch.ones(4),
                torch.ones(4),
                torch.ones(4),
                torch.ones(4),
                torch.ones(4),
                torch.ones(4),
                torch.ones(4, 2),
                torch.ones(4, 2),
                torch.ones(4, 10) / 10,
                torch.zeros(4, 10),
                torch.ones(4, 10),
            ),
            in_keys=[],
            out_keys=[
                ("params", "gamma1", "concentration"),
                ("params", "gamma1", "rate"),
                ("params", "gamma2", "concentration"),
                ("params", "gamma2", "rate"),
                ("params", "gamma3", "concentration"),
                ("params", "gamma3", "rate"),
                ("params", "Kumaraswamy", "concentration0"),
                ("params", "Kumaraswamy", "concentration1"),
                ("params", "mixture", "logits"),
                ("params", "mixture", "loc"),
                ("params", "mixture", "scale"),
            ],
        )

        def mixture_constructor(logits, loc, scale):
            return d.MixtureSameFamily(
                d.Categorical(logits=logits), d.Normal(loc=loc, scale=scale)
            )

        dist_constructor = functools.partial(
            CompositeDistribution,
            distribution_map={
                "gamma1": d.Gamma,
                "gamma2": d.Gamma,
                "gamma3": d.Gamma,
                "Kumaraswamy": d.Kumaraswamy,
                "mixture": mixture_constructor,
            },
            name_map={
                "gamma1": ("agent0", "action", "action1", "sub_action1"),
                "gamma2": ("agent0", "action", "action1", "sub_action2"),
                "gamma3": ("agent0", "action", "action2"),
                "Kumaraswamy": ("agent1", "action"),
                "mixture": ("agent2"),
            },
        )
        policy = ProbSeq(
            make_params,
            ProbabilisticTensorDictModule(
                in_keys=["params"],
                out_keys=[
                    ("agent0", "action", "action1", "sub_action1"),
                    ("agent0", "action", "action1", "sub_action2"),
                    ("agent0", "action", "action2"),
                    ("agent1", "action"),
                    ("agent2"),
                ],
                distribution_class=dist_constructor,
                return_log_prob=True,
                default_interaction_type=InteractionType.RANDOM,
            ),
        )
        # We want to make sure there is no warning
        td = policy(TensorDict(batch_size=[4]))
        assert isinstance(
            policy.get_dist(td).log_prob(td),
            TensorDict,
        )
        assert isinstance(
            policy.log_prob(td),
            TensorDict,
        )
        value_operator = Seq(
            WrapModule(
                lambda td: td.set("state_value", torch.ones((*td.shape, 1))),
                out_keys=["state_value"],
            )
        )
        for cls in (PPOLoss, ClipPPOLoss, KLPENPPOLoss):
            data = policy(TensorDict(batch_size=[4]))
            data.set(
                "next",
                TensorDict(
                    reward=torch.randn(4, 1), done=torch.zeros(4, 1, dtype=torch.bool)
                ),
            )
            scalar_entropy = 0.07
            ppo = cls(policy, value_operator, entropy_coeff=scalar_entropy)
            ppo.set_keys(
                action=[
                    ("agent0", "action", "action1", "sub_action1"),
                    ("agent0", "action", "action1", "sub_action2"),
                    ("agent0", "action", "action2"),
                    ("agent1", "action"),
                    ("agent2"),
                ],
                sample_log_prob=[
                    ("agent0", "action", "action1", "sub_action1_log_prob"),
                    ("agent0", "action", "action1", "sub_action2_log_prob"),
                    ("agent0", "action", "action2_log_prob"),
                    ("agent1", "action_log_prob"),
                    ("agent2_log_prob"),
                ],
            )
            loss = ppo(data)
            composite_entropy = loss["composite_entropy"]
            entropy = _sum_td_features(composite_entropy)
            expected_loss = -(scalar_entropy * entropy).mean()  # batch mean
            torch.testing.assert_close(
                loss["loss_entropy"], expected_loss, rtol=1e-5, atol=1e-7
            )
            loss.sum(reduce=True)

            # keep per-head entropies instead of the aggregated tensor
            set_composite_lp_aggregate(False).set()
            coef_map = {
                ("agent0", "action", "action1", "sub_action1_log_prob"): 0.02,
                ("agent0", "action", "action1", "sub_action2_log_prob"): 0.01,
                ("agent0", "action", "action2_log_prob"): 0.01,
                ("agent1", "action_log_prob"): 0.01,
                "agent2_log_prob": 0.01,
            }
            ppo_weighted = cls(policy, value_operator, entropy_coeff=coef_map)
            ppo_weighted.set_keys(
                action=[
                    ("agent0", "action", "action1", "sub_action1"),
                    ("agent0", "action", "action1", "sub_action2"),
                    ("agent0", "action", "action2"),
                    ("agent1", "action"),
                    ("agent2"),
                ],
                sample_log_prob=[
                    ("agent0", "action", "action1", "sub_action1_log_prob"),
                    ("agent0", "action", "action1", "sub_action2_log_prob"),
                    ("agent0", "action", "action2_log_prob"),
                    ("agent1", "action_log_prob"),
                    ("agent2_log_prob"),
                ],
            )
            loss = ppo_weighted(data)
            composite_entropy = loss["composite_entropy"]

            # sanity check: loss_entropy is scalar + finite
            assert loss["loss_entropy"].ndim == 0
            assert torch.isfinite(loss["loss_entropy"])
            # Check individual loss is computed with the right weights
            expected_loss = 0.0
            for i, (_, head_entropy) in enumerate(
                composite_entropy.items(include_nested=True, leaves_only=True)
            ):
                expected_loss -= (
                    coef_map[list(coef_map.keys())[i]] * head_entropy
                ).mean()
            torch.testing.assert_close(
                loss["loss_entropy"], expected_loss, rtol=1e-5, atol=1e-7
            )

    def test_ppo_marl_aggregate(self):
        env = MARLEnv()

        def primer(td):
            params = TensorDict(
                agents=TensorDict(
                    dirich=TensorDict(
                        concentration=env.action_spec["agents", "dirich"].one()
                    ),
                    categ=TensorDict(logits=env.action_spec["agents", "categ"].one()),
                    batch_size=env.action_spec["agents"].shape,
                ),
                batch_size=td.batch_size,
            )
            td.set("params", params)
            return td

        policy = ProbabilisticTensorDictSequential(
            primer,
            env.make_composite_dist(),
            # return_composite=True,
        )
        output = policy(env.fake_tensordict())
        assert output.shape == env.batch_size
        assert (
            output["agents", "dirich_log_prob"].shape == env.batch_size + env.n_agents
        )
        assert output["agents", "categ_log_prob"].shape == env.batch_size + env.n_agents

        output["advantage"] = output["next", "agents", "reward"].clone()
        output["value_target"] = output["next", "agents", "reward"].clone()
        critic = TensorDictModule(
            lambda obs: obs.new_zeros((*obs.shape[:-1], 1)),
            in_keys=list(env.full_observation_spec.keys(True, True)),
            out_keys=["state_value"],
        )
        ppo = ClipPPOLoss(actor_network=policy, critic_network=critic)
        ppo.set_keys(action=list(env.full_action_spec.keys(True, True)))
        assert isinstance(ppo.tensor_keys.action, list)
        ppo(output)

    def _make_entropy_loss(self, entropy_coeff):
        actor, critic = self._create_mock_actor_value()
        return PPOLoss(actor, critic, entropy_coeff=entropy_coeff)

    def test_weighted_entropy_scalar(self):
        loss = self._make_entropy_loss(entropy_coeff=0.5)
        entropy = torch.tensor(2.0)
        out = loss._weighted_loss_entropy(entropy)
        torch.testing.assert_close(out, torch.tensor(-1.0))

    def test_weighted_entropy_mapping(self):
        coef = {("head_0", "action_log_prob"): 0.3, ("head_1", "action_log_prob"): 0.7}
        loss = self._make_entropy_loss(entropy_coeff=coef)
        entropy = TensorDict(
            {
                "head_0": {"action_log_prob": torch.tensor(1.0)},
                "head_1": {"action_log_prob": torch.tensor(2.0)},
            },
            [],
        )
        out = loss._weighted_loss_entropy(entropy)
        expected = -(
            coef[("head_0", "action_log_prob")] * 1.0
            + coef[("head_1", "action_log_prob")] * 2.0
        )
        torch.testing.assert_close(out, torch.tensor(expected))

    def test_weighted_entropy_mapping_missing_key(self):
        loss = self._make_entropy_loss(entropy_coeff={"head_not_present": 0.5})
        entropy = TensorDict({"head_0": {"action_log_prob": torch.tensor(1.0)}}, [])
        with pytest.raises(KeyError):
            loss._weighted_loss_entropy(entropy)

    def test_critic_loss_tensordict(self):
        # Creates a dummy actor.
        actor, _ = self._create_mock_actor_value()

        # Creates a critic that produces a tensordict of values.
        class CompositeValueNetwork(nn.Module):
            def forward(self, _) -> tuple[torch.Tensor, torch.Tensor]:
                return torch.tensor([0.0]), torch.tensor([0.0])

        critic = TensorDictModule(
            CompositeValueNetwork(),
            in_keys=["state"],
            out_keys=[("state_value", "value_0"), ("state_value", "value_1")],
        )

        # Creates the loss and its input tensordict.
        loss = ClipPPOLoss(actor, critic, loss_critic_type="l2", clip_value=0.1)
        td = TensorDict(
            {
                "state": torch.tensor([0.0]),
                "value_target": TensorDict(
                    {"value_0": torch.tensor([-1.0]), "value_1": torch.tensor([2.0])}
                ),
                # Log an existing 'state_value' for the 'clip_fraction'
                "state_value": TensorDict(
                    {"value_0": torch.tensor([0.0]), "value_1": torch.tensor([0.0])}
                ),
            },
            batch_size=(1,),
        )

        critic_loss, clip_fraction, explained_variance = loss.loss_critic(td)

        assert isinstance(critic_loss, TensorDict)
        assert "value_0" in critic_loss.keys() and "value_1" in critic_loss.keys()
        torch.testing.assert_close(critic_loss["value_0"], torch.tensor([1.0]))
        torch.testing.assert_close(critic_loss["value_1"], torch.tensor([4.0]))

        assert isinstance(clip_fraction, TensorDict)
        assert isinstance(explained_variance, TensorDict)

    @pytest.mark.parametrize("loss_class", (PPOLoss, ClipPPOLoss, KLPENPPOLoss))
    def test_ppo_advantage_norm(self, loss_class):
        """advantage_norm must update once on the freshly computed value target
        and divide the advantage by the resulting scale (no re-centering)."""
        torch.manual_seed(self.seed)
        td = self._create_mock_data_ppo()
        actor = self._create_mock_actor()
        value = self._create_mock_value()

        norm = PercentileValueNorm(shape=1, rate=1.0, min_scale=1e-6)
        loss_fn = loss_class(actor, value, advantage_norm=norm)

        # Independent probe of the value target the estimator will produce.
        probe = loss_class(actor, value)
        td_probe = td.clone()
        probe.value_estimator(
            td_probe,
            params=probe._cached_critic_network_params_detached,
            target_params=probe.target_critic_network_params,
        )
        expected_low, expected_high = torch.quantile(
            td_probe.get("value_target").reshape(-1), torch.tensor([0.05, 0.95])
        )
        loss_fn(td.clone())
        torch.testing.assert_close(norm.low, expected_low.reshape(1))
        torch.testing.assert_close(norm.high, expected_high.reshape(1))

        # A precomputed advantage is scaled by the frozen statistics without
        # updating them (the fresh loss shares the same norm module).
        advantage = torch.randn(td.batch_size[0], 1)
        value_target = 100 * torch.rand(td.batch_size[0], 1)
        td_pre = td.clone()
        td_pre.set("advantage", advantage)
        td_pre.set("value_target", value_target)
        loss_pre_fn = loss_class(actor, value, advantage_norm=norm)
        loss_scaled = loss_pre_fn(td_pre)
        torch.testing.assert_close(norm.low, expected_low.reshape(1))
        torch.testing.assert_close(norm.high, expected_high.reshape(1))

        scale = (expected_high - expected_low).clamp_min(1e-6)
        loss_ref_fn = loss_class(actor, value)
        td_ref = td.clone()
        td_ref.set("advantage", advantage / scale)
        td_ref.set("value_target", value_target)
        loss_ref = loss_ref_fn(td_ref)
        torch.testing.assert_close(
            loss_scaled["loss_objective"], loss_ref["loss_objective"]
        )

    def test_ppo_advantage_norm_eval_mode_keeps_statistics(self):
        torch.manual_seed(self.seed)
        td = self._create_mock_data_ppo()
        norm = PercentileValueNorm(shape=1)
        loss_fn = ClipPPOLoss(
            self._create_mock_actor(), self._create_mock_value(), advantage_norm=norm
        )
        loss_fn.eval()
        loss_fn(td)
        torch.testing.assert_close(norm.low, torch.zeros(1))
        torch.testing.assert_close(norm.high, torch.zeros(1))

    def test_ppo_advantage_norm_exclusive_with_normalize_advantage(self):
        with pytest.raises(ValueError, match="mutually"):
            ClipPPOLoss(
                self._create_mock_actor(),
                self._create_mock_value(),
                normalize_advantage=True,
                advantage_norm=PercentileValueNorm(shape=1),
            )

    def test_ppo_advantage_norm_precomputed_advantage_skips_update(self):
        """Repeated forwards over a precomputed rollout must not skew the
        moving average: the statistics only update when the loss computes the
        value target itself (or when the user calls update() explicitly)."""
        torch.manual_seed(self.seed)
        td = self._create_mock_data_ppo()
        td.set("advantage", torch.randn(td.batch_size[0], 1))
        td.set("value_target", 100 * torch.rand(td.batch_size[0], 1))
        norm = PercentileValueNorm(shape=1, rate=1.0)
        loss_fn = ClipPPOLoss(
            self._create_mock_actor(), self._create_mock_value(), advantage_norm=norm
        )
        loss_fn(td.clone())
        loss_fn(td.clone())
        torch.testing.assert_close(norm.low, torch.zeros(1))
        torch.testing.assert_close(norm.high, torch.zeros(1))

    def test_ppo_advantage_norm_nested_value_target_key(self):
        torch.manual_seed(self.seed)
        td = self._create_mock_data_ppo()
        td.set(("nested", "value_target"), 100 * torch.rand(td.batch_size[0], 1))
        norm = PercentileValueNorm(shape=1, rate=1.0)
        loss_fn = ClipPPOLoss(
            self._create_mock_actor(), self._create_mock_value(), advantage_norm=norm
        )
        loss_fn.set_keys(value_target=("nested", "value_target"))
        advantage = torch.randn(td.batch_size[0], 1)
        scaled = loss_fn._scale_advantage(advantage, td, update=True)
        assert (norm.high != 0).any()
        torch.testing.assert_close(scaled, advantage / norm.scale())

    def test_ppo_advantage_norm_excludes_masked_rows(self):
        """Rows marked invalid by ("collector", "mask") (e.g. SliceSampler
        padding filled with sentinel values) must not pollute the statistics."""
        torch.manual_seed(self.seed)
        batch = 16
        value_target = torch.rand(batch, 1)
        value_target[-2:] = 1e9
        mask = torch.ones(batch, 1, dtype=torch.bool)
        mask[-2:] = False
        td = TensorDict(
            {"value_target": value_target, ("collector", "mask"): mask}, [batch]
        )
        norm = PercentileValueNorm(shape=1, rate=1.0)
        loss_fn = ClipPPOLoss(
            self._create_mock_actor(), self._create_mock_value(), advantage_norm=norm
        )
        loss_fn._scale_advantage(torch.randn(batch, 1), td, update=True)
        expected_low, expected_high = torch.quantile(
            value_target[:-2].reshape(-1), torch.tensor([0.05, 0.95])
        )
        torch.testing.assert_close(norm.low, expected_low.reshape(1))
        torch.testing.assert_close(norm.high, expected_high.reshape(1))

    @pytest.mark.parametrize("loss_class", (PPOLoss, ClipPPOLoss, KLPENPPOLoss))
    @pytest.mark.parametrize("loss_mask_key", ["auto", ("my_masks", "valid")])
    def test_ppo_normalize_advantage_excludes_masked_rows(
        self, loss_class, loss_mask_key
    ):
        """A padded batch must give the same loss as its valid steps alone,
        even if the padding holds non-finite values."""
        torch.manual_seed(self.seed)
        batch, n_valid = 16, 10
        td = self._create_mock_data_ppo(batch=batch)
        td["advantage"] = 1 + torch.randn(batch, 1)
        td["value_target"] = torch.randn(batch, 1)
        valid_steps = td[:n_valid].clone()
        td["advantage"][n_valid:] = float("nan")
        mask_key = ("collector", "mask") if loss_mask_key == "auto" else loss_mask_key
        td[mask_key] = torch.arange(batch).unsqueeze(-1) < n_valid

        actor, value = self._create_mock_actor(), self._create_mock_value()
        objective = []
        for data in (td, valid_steps):
            # a new loss each time, as KLPENPPOLoss updates its beta in forward
            loss_fn = loss_class(actor, value, normalize_advantage=True)
            loss_fn.loss_mask_key = loss_mask_key
            objective.append(loss_fn(data)["loss_objective"])
        torch.testing.assert_close(*objective)


def test_ppo_normalize_advantage_per_token_mask():
    """With one advantage per decision and one mask entry per action token, a
    decision counts in the statistics unless all its tokens are masked."""
    torch.manual_seed(0)
    batch, n_valid, n_tokens, vocab_size = 6, 4, 3, 5
    actor = ProbabilisticActor(
        TensorDictModule(nn.Identity(), in_keys=["scores"], out_keys=["logits"]),
        in_keys=["logits"],
        distribution_class=d.Categorical,
        return_log_prob=True,
    )
    td = actor(
        TensorDict(scores=torch.randn(batch, n_tokens, vocab_size), batch_size=[batch])
    )
    td["action_log_prob"] = torch.randn(batch, n_tokens)
    td["advantage"] = torch.randn(batch, 1)
    mask = torch.ones(batch, n_tokens, dtype=torch.bool)
    mask[0, 1:] = False
    mask[n_valid:] = False
    td["collector", "mask"] = mask

    loss_fn = ClipPPOLoss(actor, critic_network=None, normalize_advantage=True)
    torch.testing.assert_close(
        loss_fn(td)["loss_objective"], loss_fn(td[:n_valid])["loss_objective"]
    )


def test_ppo_ess_preserves_feature_shape_for_singleton_batch():
    class TokenActor(nn.Module):
        def __init__(self, vocab_size):
            super().__init__()
            self.bias = nn.Parameter(torch.zeros(vocab_size))
            self.in_keys = ["logits"]

        def get_dist(self, tensordict):
            return torch.distributions.Categorical(
                logits=tensordict["logits"] + self.bias
            )

    chunk_size, action_dim, vocab_size = 8, 7, 4
    actor = TokenActor(vocab_size)
    loss = ClipPPOLoss(actor, critic_network=None, entropy_bonus=False)
    loss.set_keys(
        action="action",
        sample_log_prob="sample_log_prob",
        advantage="advantage",
    )

    ess = []
    for batch_size in (2, 1):
        logits = torch.randn(batch_size, chunk_size, action_dim, vocab_size)
        action = torch.randint(vocab_size, (batch_size, chunk_size, action_dim))
        sample_log_prob = torch.distributions.Categorical(logits=logits).log_prob(
            action
        )
        data = TensorDict(
            {
                "logits": logits,
                "action": action,
                "sample_log_prob": sample_log_prob,
                "advantage": torch.ones(batch_size, chunk_size, action_dim, 1),
            },
            batch_size=[batch_size],
        )

        output = loss(data)
        assert output["ESS"].shape == (chunk_size, action_dim)
        torch.testing.assert_close(output["ESS"], torch.ones(chunk_size, action_dim))
        ess.append(output["ESS"])

    assert torch.stack(ess).shape == (2, chunk_size, action_dim)


class TestPPOValueClipSchedule:
    @pytest.mark.parametrize("initial", [None, False, torch.tensor([0.2])])
    @pytest.mark.parametrize("compiled", [False, True])
    def test_enable_value_clipping_after_init(self, compiled, initial):
        actor, _ = TestPPO()._create_mock_actor_value()
        critic = TensorDictModule(nn.Identity(), ["state"], ["state_value"])
        loss = ClipPPOLoss(actor, critic, loss_critic_type="l2", clip_value=initial)
        loss.clip_value = 0.2
        batch = TensorDict(
            {
                "state": torch.ones(4, 1),
                "state_value": torch.zeros(4, 1),
                "value_target": torch.ones(4, 1),
            },
            [4],
        )
        evaluate = loss.loss_critic
        if compiled:
            evaluate = torch.compile(evaluate, backend="eager")
        value_loss, fraction, _ = evaluate(batch)
        torch.testing.assert_close(value_loss, torch.full_like(value_loss, 0.64))
        torch.testing.assert_close(fraction, torch.ones(()))

    def test_compiled_pause_without_old_values(self):
        actor, critic = TestPPO()._create_mock_actor_value()
        loss = ClipPPOLoss(actor, critic, clip_value=0.2, entropy_bonus=False)
        compiled = torch.compile(loss, backend="eager")
        batch = TestPPO()._create_mock_data_ppo()
        batch.update(advantage=torch.ones(2, 1), value_target=torch.ones(2, 1))
        loss.clip_value = 0.0
        result = compiled(batch)
        torch.testing.assert_close(result["value_clip_fraction"], torch.zeros(()))
        torch.testing.assert_close(result["loss_critic"], loss(batch)["loss_critic"])
        loss.clip_value = 0.2
        with pytest.raises(KeyError, match="state_value"):
            compiled(batch)

    @pytest.mark.parametrize(
        "dtype,old_dtype,old_value,target",
        [
            (torch.float32, torch.float64, 0.0, 2.0),
            (torch.float16, torch.float32, 1000.0, 2.0),
            (torch.float16, torch.float32, 1000.0, 301.0),
            (torch.float16, torch.float16, 1000.0, 301.0),
        ],
    )
    def test_compiled_mixed_dtype_schedule(self, dtype, old_dtype, old_value, target):
        actor, _ = TestPPO()._create_mock_actor_value()
        critic = TensorDictModule(nn.Identity(), ["state"], ["state_value"])
        loss = ClipPPOLoss(actor, critic, clip_value=0.25, loss_critic_type="l2")
        compiled = torch.compile(loss.loss_critic, backend="eager", fullgraph=True)
        state = torch.ones(2, 1, dtype=dtype, requires_grad=True)
        batch = TensorDict(
            {
                "state": state,
                "state_value": torch.full((2, 1), old_value, dtype=old_dtype),
                "value_target": torch.full_like(state, target),
            },
            [2],
        )
        clipped = 0.25 if old_value == 0 else old_value - 0.25
        for threshold, expected, grad in [
            (0.0, (1 - target) ** 2, 2 * (1 - target)),
            (0.25, (clipped - target) ** 2, 0.0),
        ]:
            loss.clip_value = threshold
            value, _, _ = compiled(batch.clone())
            torch.testing.assert_close(
                value,
                torch.full_like(
                    state, expected, dtype=torch.promote_types(old_dtype, torch.float32)
                ),
            )
            (gradient,) = torch.autograd.grad(value.sum(), state)
            torch.testing.assert_close(gradient, torch.full_like(state, grad))

    def test_compiled_mixed_dtype_value_heads(self):
        actor, _ = TestPPO()._create_mock_actor_value()
        critic = TensorDictModule(nn.Identity(), ["state"], ["state_value"])
        loss = ClipPPOLoss(actor, critic, clip_value=0.25, loss_critic_type="l2")
        state = TensorDict(
            {"a": torch.ones(2, 1), "b": torch.ones(2, 1, dtype=torch.double)}, [2]
        )
        batch = TensorDict(
            {
                "state": state,
                "state_value": state.double() * 0,
                "value_target": state * 2,
            },
            [2],
        )
        compiled = torch.compile(loss.loss_critic, backend="eager")
        loss.clip_value = 0.0
        state.requires_grad_()
        for data in (batch.exclude("state_value"), batch):
            expected = state.double() if "state_value" in data.keys() else state
            value, fraction, explained = compiled(data)
            grads = torch.autograd.grad(value.sum(reduce=True), tuple(state.values()))
            for key, grad in zip(state.keys(), grads):
                torch.testing.assert_close(value[key], expected[key])
                torch.testing.assert_close(grad, torch.full_like(state[key], -2.0))
                torch.testing.assert_close(fraction[key], state[key].new_zeros(()))
                torch.testing.assert_close(explained[key], state[key].new_ones(1))

    @pytest.mark.parametrize("initial", [0.0, 0.2])
    def test_value_clip_fraction_dispatch(self, initial):
        actor, critic = TestPPO()._create_mock_actor_value()
        loss = ClipPPOLoss(actor, critic, clip_value=initial, entropy_bonus=False)
        batch = TestPPO()._create_mock_data_ppo()
        kwargs = batch.exclude("loc", "scale").flatten_keys("_").to_dict()
        declared = list(loss.out_keys)
        assert ("value_clip_fraction" in declared) == bool(initial)
        compiled = torch.compile(loss, backend="eager")
        for threshold in (initial, 0.2, 0.0):
            loss.clip_value = threshold
            eager = loss(batch)
            assert ("value_clip_fraction" in eager.keys()) == bool(threshold)
            assert ("value_clip_fraction" in loss.out_keys) == bool(threshold)
            assert len(loss(**kwargs)) == len(loss.out_keys)
            actual = compiled(batch)
            assert ("value_clip_fraction" in actual.keys()) == bool(initial)
            outputs = compiled(**kwargs)
            assert len(outputs) == len(declared)
            for key, value in zip(declared, outputs):
                torch.testing.assert_close(value, actual[key])
            torch.testing.assert_close(actual["loss_critic"], eager["loss_critic"])
            if initial and not threshold:
                assert actual["value_clip_fraction"].item() == 0.0


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(
    "initial,old_dtype",
    [(0.0, torch.float32), (0.2, torch.float32), (0.2, torch.float64)],
)
def test_ppo_capture_scheduled_clipping(initial, old_dtype):
    actor = ProbabilisticActor(
        Mod(
            nn.Sequential(nn.Linear(3, 4, device="cuda"), NormalParamExtractor()),
            in_keys=["obs"],
            out_keys=["loc", "scale"],
        ),
        in_keys=["loc", "scale"],
        distribution_class=IndependentNormal,
        return_log_prob=True,
    )
    critic = ValueOperator(nn.Linear(3, 1, device="cuda"), in_keys=["obs"])
    loss = ClipPPOLoss(
        actor, critic, clip_value=initial, device=torch.device("cuda"), functional=False
    )
    batch = TensorDict(
        {
            "obs": torch.randn(8, 3, device="cuda"),
            "advantage": torch.randn(8, 1, device="cuda"),
            "value_target": torch.randn(8, 1, device="cuda"),
            "state_value": torch.ones(8, 1, device="cuda", dtype=old_dtype),
        },
        [8],
        device="cuda",
    )
    with torch.no_grad():
        actor(batch)

    def update():
        loss.zero_grad(set_to_none=True)
        out = loss(batch)
        (out["loss_critic"] + out["loss_objective"] + out["loss_entropy"]).backward()
        return out.detach(), [p.grad for p in loss.parameters()]

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        update()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        observed, grads = update()
    for threshold in (0.2, 0.0, 0.05):
        loss.clip_value = threshold
        if threshold == 0:
            # Reconstructing a small prediction from this value loses precision.
            batch["state_value"].fill_(1e8)
            with torch.no_grad():
                batch["value_target"].copy_(critic(batch.clone())["state_value"])
        else:
            batch["state_value"].fill_(1.0)
        expected, expected_grads = update()
        rng = torch.cuda.get_rng_state()
        graph.replay()
        assert torch.equal(rng, torch.cuda.get_rng_state())
        assert ("value_clip_fraction" in observed.keys()) == bool(initial)
        for key, value in expected.items():
            if key == "loss_critic":
                value = value.to(dtype=old_dtype)
            if key != "value_clip_fraction" or initial:
                torch.testing.assert_close(observed[key], value)
        torch.testing.assert_close(grads, expected_grads)
        if initial and threshold == 0:
            assert observed["value_clip_fraction"].item() == 0.0

    loss.clip_value = 0.0
    with pytest.raises(KeyError, match="Scheduled clipping requires state_value"):
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            loss(batch.exclude("state_value"))


class TestObjectiveEntropy:
    """Closed-form vs Monte Carlo entropy without try/except (issue #2403)."""

    def _ppo_loss(self):
        return TestPPO()._make_entropy_loss(entropy_coeff=0.01)

    def _a2c_loss(self):
        helper = TestA2C()
        return A2CLoss(helper._create_mock_actor(), helper._create_mock_value())

    @pytest.mark.parametrize("compiled", [False, True])
    @pytest.mark.parametrize("nested", [False, True])
    def test_ppo_gaussian_entropy_preserves_rng(self, compiled, nested):
        loss = self._ppo_loss()

        def get_entropy(loc, scale):
            if nested:
                dist = d.Independent(d.Independent(d.Normal(loc, scale), 1), 1)
            else:
                dist = IndependentNormal(loc, scale)
            return loss._get_entropy(dist, dist.batch_shape)

        if compiled:
            get_entropy = torch.compile(get_entropy, backend="eager", fullgraph=True)
        loc, scale = torch.zeros(3, 2, 4), torch.ones(3, 2, 4)
        rng = torch.get_rng_state()
        result = get_entropy(loc, scale)
        expected = d.Normal(loc, scale).entropy().sum(-1)
        if nested:
            expected = expected.sum(-1)
        torch.testing.assert_close(result, expected.unsqueeze(-1))
        assert torch.equal(rng, torch.get_rng_state())

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_ppo_composite_entropy_cuda_graph(self):
        loss = self._ppo_loss()
        loc = torch.zeros(3, 2, device="cuda")
        scale = torch.ones_like(loc)
        params = TensorDict({"action": {"loc": loc, "scale": scale}}, [3])
        dist = CompositeDistribution(params, distribution_map={"action": d.Normal})
        with set_composite_lp_aggregate(True):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = loss._get_entropy(dist, torch.Size([3]))
            scale.fill_(2.0)
            rng = torch.cuda.get_rng_state()
            graph.replay()
            assert torch.equal(rng, torch.cuda.get_rng_state())
            expected = d.Normal(loc, scale).entropy().sum(-1, keepdim=True)
            torch.testing.assert_close(actual, expected)

    def test_ppo_entropy_mc_without_analytic(self):
        loss = self._ppo_loss()
        loc = torch.zeros(3, 4)
        scale = torch.ones(3, 4)
        dist = _NormalWithoutEntropy(loc, scale)
        entropy = loss._get_entropy(dist, adv_shape=loc.shape)
        assert torch.isfinite(entropy).all()
        assert entropy.shape == loc.shape + (1,)

    @pytest.mark.parametrize("compiled", [False, True])
    def test_ppo_entropy_mc_when_analytic_is_nonfinite(self, compiled):
        if compiled and sys.version_info >= (3, 14):
            pytest.skip("torch.compile requires Python < 3.14")
        loss = self._ppo_loss()

        def get_entropy(loc, scale):
            dist = _NormalWithNonfiniteEntropy(loc, scale)
            return loss._get_entropy(dist, adv_shape=loc.shape)

        if compiled:
            get_entropy = torch.compile(get_entropy, backend="eager", fullgraph=True)
        entropy = get_entropy(torch.zeros(3, 4), torch.ones(3, 4))
        assert torch.isfinite(entropy).all()
        assert entropy.shape == (3, 4, 1)

    @pytest.mark.parametrize("kind", ["normal", "independent", "categorical"])
    def test_ppo_entropy_matches_analytic(self, kind):
        loss = self._ppo_loss()
        dist, expected = _analytic_entropy_case(kind)
        entropy = loss._get_entropy(dist, adv_shape=expected.shape)
        torch.testing.assert_close(entropy, expected.unsqueeze(-1))

    @pytest.mark.parametrize(
        "distribution_class", [d.Normal, _NormalWithNonfiniteEntropy]
    )
    def test_ppo_entropy_composite_matches_analytic(self, distribution_class):
        loss = self._ppo_loss()
        loc = torch.zeros(3, 2)
        scale = torch.ones(3, 2)
        params = TensorDict(
            {"action": TensorDict({"loc": loc, "scale": scale}, [3])},
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={"action": distribution_class},
            name_map={"action": "action"},
        )
        expected = d.Normal(loc, scale).entropy().sum(-1).unsqueeze(-1)
        with set_composite_lp_aggregate(True):
            entropy = loss._get_entropy(dist, adv_shape=torch.Size([3]))
        if distribution_class is d.Normal:
            torch.testing.assert_close(entropy, expected)
        else:
            assert torch.isfinite(entropy).all()

    def test_a2c_entropy_mc_without_analytic(self):
        loss = self._a2c_loss()
        loc = torch.zeros(3, 4)
        scale = torch.ones(3, 4)
        dist = _NormalWithoutEntropy(loc, scale)
        entropy = loss.get_entropy_bonus(dist)
        assert torch.isfinite(entropy).all()
        assert entropy.shape == loc.shape + (1,)

    @pytest.mark.parametrize("kind", ["normal", "independent", "categorical"])
    def test_a2c_entropy_matches_analytic(self, kind):
        loss = self._a2c_loss()
        dist, expected = _analytic_entropy_case(kind)
        entropy = loss.get_entropy_bonus(dist)
        torch.testing.assert_close(entropy, expected.unsqueeze(-1))

    def test_a2c_entropy_composite_is_finite(self):
        # CompositeDistribution.entropy() is not a closed-form tensor; A2C
        # must take the MC path and still return a finite entropy tensor.
        loss = self._a2c_loss()
        loc = torch.zeros(3, 2)
        scale = torch.ones(3, 2)
        params = TensorDict(
            {"action": TensorDict({"loc": loc, "scale": scale}, [3])},
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={"action": TanhNormal},
            name_map={"action": "action"},
        )
        entropy = loss.get_entropy_bonus(dist)
        assert torch.isfinite(entropy).all()
        assert not isinstance(entropy, TensorDict)


class TestA2C(LossModuleTestBase):
    seed = 0

    def _create_mock_actor(
        self,
        batch=2,
        obs_dim=3,
        action_dim=4,
        device="cpu",
        action_key="action",
        observation_key="observation",
        composite_action_dist=False,
        sample_log_prob_key=None,
    ):
        # Actor
        action_spec = Bounded(
            -torch.ones(action_dim), torch.ones(action_dim), (action_dim,)
        )
        if composite_action_dist:
            action_spec = Composite({action_key: {"action1": action_spec}})
        net = nn.Sequential(nn.Linear(obs_dim, 2 * action_dim), NormalParamExtractor())
        if composite_action_dist:
            distribution_class = functools.partial(
                CompositeDistribution,
                distribution_map={
                    "action1": TanhNormal,
                },
                name_map={
                    "action1": (action_key, "action1"),
                },
            )
            module_out_keys = [
                ("params", "action1", "loc"),
                ("params", "action1", "scale"),
            ]
            actor_in_keys = ["params"]
        else:
            distribution_class = TanhNormal
            module_out_keys = actor_in_keys = ["loc", "scale"]
        module = TensorDictModule(
            net, in_keys=[observation_key], out_keys=module_out_keys
        )
        actor = ProbabilisticActor(
            module=module,
            in_keys=actor_in_keys,
            out_keys=[action_key],
            spec=action_spec,
            distribution_class=distribution_class,
            return_log_prob=True,
            log_prob_key=sample_log_prob_key,
        )
        return actor.to(device)

    def _create_mock_value(
        self,
        batch=2,
        obs_dim=3,
        action_dim=4,
        device="cpu",
        out_keys=None,
        observation_key="observation",
    ):
        module = nn.Linear(obs_dim, 1)
        value = ValueOperator(
            module=module,
            in_keys=[observation_key],
            out_keys=out_keys,
        )
        return value.to(device)

    def _create_mock_common_layer_setup(
        self,
        n_obs=3,
        n_act=4,
        ncells=4,
        batch=2,
        n_hidden=2,
        T=10,
        composite_action_dist=False,
    ):
        common_net = MLP(
            num_cells=ncells,
            in_features=n_obs,
            depth=3,
            out_features=n_hidden,
        )
        actor_net = MLP(
            num_cells=ncells,
            in_features=n_hidden,
            depth=1,
            out_features=2 * n_act,
        )
        value_net = MLP(
            in_features=n_hidden,
            num_cells=ncells,
            depth=1,
            out_features=1,
        )
        batch = [batch, T]
        action = torch.randn(*batch, n_act)
        td = TensorDict(
            {
                "obs": torch.randn(*batch, n_obs),
                "action": {"action1": action} if composite_action_dist else action,
                "action_log_prob": torch.randn(*batch),
                "done": torch.zeros(*batch, 1, dtype=torch.bool),
                "terminated": torch.zeros(*batch, 1, dtype=torch.bool),
                "next": {
                    "obs": torch.randn(*batch, n_obs),
                    "reward": torch.randn(*batch, 1),
                    "done": torch.zeros(*batch, 1, dtype=torch.bool),
                    "terminated": torch.zeros(*batch, 1, dtype=torch.bool),
                },
            },
            batch,
            names=[None, "time"],
        )
        common = Mod(common_net, in_keys=["obs"], out_keys=["hidden"])

        if composite_action_dist:
            distribution_class = functools.partial(
                CompositeDistribution,
                distribution_map={
                    "action1": TanhNormal,
                },
                name_map={
                    "action1": ("action", "action1"),
                },
            )
            module_out_keys = [
                ("params", "action1", "loc"),
                ("params", "action1", "scale"),
            ]
            actor_in_keys = ["params"]
        else:
            distribution_class = TanhNormal
            module_out_keys = actor_in_keys = ["loc", "scale"]

        actor = ProbSeq(
            common,
            Mod(actor_net, in_keys=["hidden"], out_keys=["param"]),
            Mod(NormalParamExtractor(), in_keys=["param"], out_keys=module_out_keys),
            ProbMod(
                in_keys=actor_in_keys,
                out_keys=["action"],
                distribution_class=distribution_class,
            ),
        )
        critic = Seq(
            common, Mod(value_net, in_keys=["hidden"], out_keys=["state_value"])
        )
        actor(td.clone())
        critic(td.clone())
        return actor, critic, common, td

    def _create_seq_mock_data_a2c(
        self,
        batch=2,
        T=4,
        obs_dim=3,
        action_dim=4,
        atoms=None,
        device="cpu",
        action_key="action",
        observation_key="observation",
        reward_key="reward",
        done_key="done",
        terminated_key="terminated",
        sample_log_prob_key="action_log_prob",
        composite_action_dist=False,
    ):
        # create a tensordict
        total_obs = torch.randn(batch, T + 1, obs_dim, device=device)
        obs = total_obs[:, :T]
        next_obs = total_obs[:, 1:]
        if atoms:
            action = torch.randn(batch, T, atoms, action_dim, device=device).clamp(
                -1, 1
            )
        else:
            action = torch.randn(batch, T, action_dim, device=device).clamp(-1, 1)
        reward = torch.randn(batch, T, 1, device=device)
        done = torch.zeros(batch, T, 1, dtype=torch.bool, device=device)
        terminated = torch.zeros(batch, T, 1, dtype=torch.bool, device=device)
        mask = ~torch.zeros(batch, T, dtype=torch.bool, device=device)
        action = action.masked_fill_(~mask.unsqueeze(-1), 0.0)
        params_mean = torch.randn_like(action) / 10
        params_scale = torch.rand_like(action) / 10
        loc = params_mean.masked_fill_(~mask.unsqueeze(-1), 0.0)
        scale = params_scale.masked_fill_(~mask.unsqueeze(-1), 0.0)
        td = TensorDict(
            batch_size=(batch, T),
            source={
                observation_key: obs.masked_fill_(~mask.unsqueeze(-1), 0.0),
                "next": {
                    observation_key: next_obs.masked_fill_(~mask.unsqueeze(-1), 0.0),
                    done_key: done,
                    terminated_key: terminated,
                    reward_key: reward.masked_fill_(~mask.unsqueeze(-1), 0.0),
                },
                "collector": {"mask": mask},
                action_key: {"action1": action} if composite_action_dist else action,
                sample_log_prob_key: torch.randn_like(action[..., 1]).masked_fill_(
                    ~mask, 0.0
                )
                / 10,
            },
            device=device,
            names=[None, "time"],
        )
        if composite_action_dist:
            td[("params", "action1", "loc")] = loc
            td[("params", "action1", "scale")] = scale
        else:
            td["loc"] = loc
            td["scale"] = scale
        return td

    def test_reset_parameters_recursive(self):
        actor = self._create_mock_actor()
        value = self._create_mock_value()
        loss_fn = A2CLoss(actor, value)
        self.reset_parameters_recursive_test(loss_fn)

    @pytest.mark.parametrize("gradient_mode", (True, False))
    @pytest.mark.parametrize("advantage", ("gae", "vtrace", "td", "td_lambda", None))
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("td_est", list(ValueEstimators) + [None])
    @pytest.mark.parametrize("functional", (True, False))
    @pytest.mark.parametrize("composite_action_dist", [True, False])
    def test_a2c(
        self,
        device,
        gradient_mode,
        advantage,
        td_est,
        functional,
        composite_action_dist,
    ):
        torch.manual_seed(self.seed)
        td = self._create_seq_mock_data_a2c(
            device=device, composite_action_dist=composite_action_dist
        )

        actor = self._create_mock_actor(
            device=device, composite_action_dist=composite_action_dist
        )
        value = self._create_mock_value(device=device)
        if advantage == "gae":
            advantage = GAE(
                gamma=0.9, lmbda=0.9, value_network=value, differentiable=gradient_mode
            )
        elif advantage == "vtrace":
            advantage = VTrace(
                gamma=0.9,
                value_network=value,
                actor_network=actor,
                differentiable=gradient_mode,
            )
        elif advantage == "td":
            advantage = TD1Estimator(
                gamma=0.9, value_network=value, differentiable=gradient_mode
            )
        elif advantage == "td_lambda":
            advantage = TDLambdaEstimator(
                gamma=0.9, lmbda=0.9, value_network=value, differentiable=gradient_mode
            )
        elif advantage is None:
            pass
        else:
            raise NotImplementedError

        loss_fn = A2CLoss(
            actor,
            value,
            loss_critic_type="l2",
            functional=functional,
        )

        def set_requires_grad(tensor, requires_grad):
            tensor.requires_grad = requires_grad
            return tensor

        # Check error is raised when actions require grads
        if composite_action_dist:
            td["action"].apply_(lambda x: set_requires_grad(x, True))
        else:
            td["action"].requires_grad = True
        with pytest.raises(
            RuntimeError,
            match="tensordict stored action requires grad.",
        ):
            _ = loss_fn._log_probs(td)
        if composite_action_dist:
            td["action"].apply_(lambda x: set_requires_grad(x, False))
        else:
            td["action"].requires_grad = False

        td = td.exclude(loss_fn.tensor_keys.value_target)
        if advantage is not None:
            advantage.set_keys(
                sample_log_prob=actor.log_prob_keys
                if composite_action_dist
                else "action_log_prob"
            )
            advantage(td)
        elif td_est is not None:
            loss_fn.make_value_estimator(td_est)
        loss = loss_fn(td)

        loss_critic = loss["loss_critic"]
        loss_objective = loss["loss_objective"] + loss.get("loss_entropy", 0.0)
        loss_critic.backward(retain_graph=True)
        # check that grads are independent and non null
        named_parameters = loss_fn.named_parameters()
        for name, p in named_parameters:
            if p.grad is not None and p.grad.norm() > 0.0:
                assert "actor" not in name
                assert "critic" in name
            if p.grad is None:
                assert ("actor" in name) or ("target_" in name)
                assert ("critic" not in name) or ("target_" in name)

        value.zero_grad()
        for n, p in loss_fn.named_parameters():
            assert p.grad is None or p.grad.norm() == 0, n
        loss_objective.backward()
        named_parameters = loss_fn.named_parameters()
        for name, p in named_parameters:
            if p.grad is not None and p.grad.norm() > 0.0:
                assert "actor" in name
                assert "critic" not in name
            if p.grad is None:
                assert ("actor" not in name) or ("target_" in name)
                assert ("critic" in name) or ("target_" in name)
        actor.zero_grad()

        # test reset
        loss_fn.reset()

    @pytest.mark.parametrize("gradient_mode", (True, False))
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("composite_action_dist", [True, False])
    def test_a2c_state_dict(self, device, gradient_mode, composite_action_dist):
        torch.manual_seed(self.seed)
        actor = self._create_mock_actor(
            device=device, composite_action_dist=composite_action_dist
        )
        value = self._create_mock_value(device=device)
        loss_fn = A2CLoss(actor, value, loss_critic_type="l2")
        sd = loss_fn.state_dict()
        loss_fn2 = A2CLoss(actor, value, loss_critic_type="l2")
        loss_fn2.load_state_dict(sd)

    @pytest.mark.parametrize("separate_losses", [False, True])
    @pytest.mark.parametrize("composite_action_dist", [True, False])
    def test_a2c_separate_losses(self, separate_losses, composite_action_dist):
        torch.manual_seed(self.seed)
        actor, critic, common, td = self._create_mock_common_layer_setup(
            composite_action_dist=composite_action_dist
        )
        loss_fn = A2CLoss(
            actor_network=actor,
            critic_network=critic,
            separate_losses=separate_losses,
        )

        def set_requires_grad(tensor, requires_grad):
            tensor.requires_grad = requires_grad
            return tensor

        # Check error is raised when actions require grads
        if composite_action_dist:
            td["action"].apply_(lambda x: set_requires_grad(x, True))
        else:
            td["action"].requires_grad = True
        with pytest.raises(
            RuntimeError,
            match="tensordict stored action requires grad.",
        ):
            _ = loss_fn._log_probs(td)
        if composite_action_dist:
            td["action"].apply_(lambda x: set_requires_grad(x, False))
        else:
            td["action"].requires_grad = False

        td = td.exclude(loss_fn.tensor_keys.value_target)
        loss = loss_fn(td)
        loss_critic = loss["loss_critic"]
        loss_objective = loss["loss_objective"] + loss.get("loss_entropy", 0.0)
        loss_critic.backward(retain_graph=True)
        # check that grads are independent and non null
        named_parameters = loss_fn.named_parameters()
        for name, p in named_parameters:
            if separate_losses:
                if p.grad is not None and p.grad.norm() > 0.0:
                    assert "actor" not in name
                    assert "critic" in name
                if p.grad is None:
                    assert ("actor" in name) or ("target_" in name)
                    assert ("critic" not in name) or ("target_" in name)
            else:
                if p.grad is not None and p.grad.norm() > 0.0:
                    assert ("actor" in name) or ("critic" in name)
                if p.grad is None:
                    assert ("actor" in name) or ("critic" in name)

        critic.zero_grad()
        loss_objective.backward()
        named_parameters = loss_fn.named_parameters()
        for name, p in named_parameters:
            if p.grad is not None and p.grad.norm() > 0.0:
                assert "actor" in name
                assert "critic" not in name
            if p.grad is None:
                assert ("actor" not in name) or ("target_" in name)
                assert ("critic" in name) or ("target_" in name)
        actor.zero_grad()

        # test reset
        loss_fn.reset()

    @pytest.mark.skipif(
        not _has_functorch, reason=f"functorch not found, {FUNCTORCH_ERR}"
    )
    @pytest.mark.skip(reason="make_functional_with_buffers needs to be changed")
    @pytest.mark.parametrize("gradient_mode", (True, False))
    @pytest.mark.parametrize("advantage", ("gae", "vtrace", "td", "td_lambda", None))
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("composite_action_dist", [True, False])
    def test_a2c_diff(self, device, gradient_mode, advantage, composite_action_dist):
        torch.manual_seed(self.seed)
        td = self._create_seq_mock_data_a2c(
            device=device, composite_action_dist=composite_action_dist
        )

        actor = self._create_mock_actor(
            device=device, composite_action_dist=composite_action_dist
        )
        value = self._create_mock_value(device=device)
        if advantage == "gae":
            advantage = GAE(
                gamma=0.9, lmbda=0.9, value_network=value, differentiable=gradient_mode
            )
        elif advantage == "td":
            advantage = TD1Estimator(
                gamma=0.9, value_network=value, differentiable=gradient_mode
            )
        elif advantage == "vtrace":
            advantage = VTrace(
                gamma=0.9,
                value_network=value,
                actor_network=actor,
                differentiable=gradient_mode,
            )
        elif advantage == "td_lambda":
            advantage = TDLambdaEstimator(
                gamma=0.9, lmbda=0.9, value_network=value, differentiable=gradient_mode
            )
        elif advantage is None:
            pass
        else:
            raise NotImplementedError

        loss_fn = A2CLoss(actor, value, loss_critic_type="l2")

        from functorch import make_functional_with_buffers

        floss_fn, params, buffers = make_functional_with_buffers(loss_fn)

        if advantage is not None:
            advantage(td)
        loss = floss_fn(params, buffers, td)
        loss_critic = loss["loss_critic"]
        loss_objective = loss["loss_objective"] + loss.get("loss_entropy", 0.0)
        loss_critic.backward(retain_graph=True)
        # check that grads are independent and non null
        named_parameters = loss_fn.named_parameters()
        for (name, _), p in zip(named_parameters, params):
            if p.grad is not None and p.grad.norm() > 0.0:
                assert "actor" not in name
                assert "critic" in name
            if p.grad is None:
                assert ("actor" in name) or ("target_" in name)
                assert ("critic" not in name) or ("target_" in name)

        for param in params:
            param.grad = None
        loss_objective.backward()
        named_parameters = loss_fn.named_parameters()
        for (name, _), p in zip(named_parameters, params):
            if p.grad is not None and p.grad.norm() > 0.0:
                assert "actor" in name
                assert "critic" not in name
            if p.grad is None:
                assert ("actor" not in name) or ("target_" in name)
                assert ("critic" in name) or ("target_" in name)
        for param in params:
            param.grad = None

    @pytest.mark.parametrize(
        "td_est",
        [
            ValueEstimators.TD1,
            ValueEstimators.TD0,
            ValueEstimators.GAE,
            ValueEstimators.VTrace,
            ValueEstimators.TDLambda,
        ],
    )
    @pytest.mark.parametrize("composite_action_dist", [True, False])
    def test_a2c_tensordict_keys(self, td_est, composite_action_dist):
        actor = self._create_mock_actor(composite_action_dist=composite_action_dist)
        value = self._create_mock_value()

        loss_fn = A2CLoss(actor, value, loss_critic_type="l2")

        default_keys = {
            "advantage": "advantage",
            "value_target": "value_target",
            "value": "state_value",
            "action": "action",
            "reward": "reward",
            "done": "done",
            "terminated": "terminated",
            "sample_log_prob": "action_log_prob",
        }

        self.tensordict_keys_test(
            loss_fn,
            default_keys=default_keys,
            td_est=td_est,
        )

        value = self._create_mock_value(out_keys=["value_state_test"])

        loss_fn = A2CLoss(actor, value, loss_critic_type="l2")

        key_mapping = {
            "advantage": ("advantage", "advantage_test"),
            "value_target": ("value_target", "value_target_test"),
            "value": ("value", "value_state_test"),
            "reward": ("reward", "reward_test"),
            "done": ("done", ("done", "test")),
            "terminated": ("terminated", ("terminated", "test")),
        }
        self.set_advantage_keys_through_loss_test(loss_fn, td_est, key_mapping)

    @pytest.mark.parametrize(
        "td_est",
        [
            ValueEstimators.GAE,
            ValueEstimators.VTrace,
        ],
    )
    @pytest.mark.parametrize("advantage", ("gae", "vtrace", None))
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("composite_action_dist", [True, False])
    def test_a2c_tensordict_keys_run(
        self, device, advantage, td_est, composite_action_dist
    ):
        """Test A2C loss module with non-default tensordict keys."""
        torch.manual_seed(self.seed)
        gradient_mode = True
        advantage_key = "advantage_test"
        value_target_key = "value_target_test"
        value_key = "state_value_test"
        action_key = "action_test"
        reward_key = "reward_test"
        sample_log_prob_key = "action_log_prob_test"
        done_key = ("done", "test")
        terminated_key = ("terminated", "test")

        td = self._create_seq_mock_data_a2c(
            device=device,
            action_key=action_key,
            reward_key=reward_key,
            done_key=done_key,
            terminated_key=terminated_key,
            sample_log_prob_key=sample_log_prob_key,
            composite_action_dist=composite_action_dist,
        )

        actor = self._create_mock_actor(
            device=device,
            sample_log_prob_key=sample_log_prob_key,
            composite_action_dist=composite_action_dist,
            action_key=action_key,
        )
        value = self._create_mock_value(device=device, out_keys=[value_key])
        if advantage == "gae":
            advantage = GAE(
                gamma=0.9, lmbda=0.9, value_network=value, differentiable=gradient_mode
            )
        elif advantage == "vtrace":
            advantage = VTrace(
                gamma=0.9,
                value_network=value,
                actor_network=actor,
                differentiable=gradient_mode,
            )
        elif advantage is None:
            pass
        else:
            raise NotImplementedError

        loss_fn = A2CLoss(actor, value, loss_critic_type="l2")
        loss_fn.set_keys(
            advantage=advantage_key,
            value_target=value_target_key,
            value=value_key,
            action=action_key,
            reward=reward_key,
            done=done_key,
            terminated=done_key,
            sample_log_prob=sample_log_prob_key,
        )

        if advantage is not None:
            advantage.set_keys(
                advantage=advantage_key,
                value_target=value_target_key,
                value=value_key,
                reward=reward_key,
                done=done_key,
                terminated=terminated_key,
                sample_log_prob=sample_log_prob_key,
            )
            advantage(td)
        else:
            if td_est is not None:
                loss_fn.make_value_estimator(td_est)

        loss = loss_fn(td)
        loss_critic = loss["loss_critic"]
        loss_objective = loss["loss_objective"] + loss.get("loss_entropy", 0.0)
        loss_critic.backward(retain_graph=True)
        # check that grads are independent and non null
        named_parameters = loss_fn.named_parameters()
        for name, p in named_parameters:
            if p.grad is not None and p.grad.norm() > 0.0:
                assert "actor" not in name
            if p.grad is None:
                assert ("actor" in name) or ("target_" in name)
                assert ("critic" not in name) or ("target_" in name)

        value.zero_grad()
        loss_objective.backward()
        named_parameters = loss_fn.named_parameters()
        for name, p in named_parameters:
            if p.grad is not None and p.grad.norm() > 0.0:
                assert "actor" in name
                assert "critic" not in name
            if p.grad is None:
                assert ("actor" not in name) or ("target_" in name)
                assert ("critic" in name) or ("target_" in name)
        actor.zero_grad()

        # test reset
        loss_fn.reset()

    @pytest.mark.parametrize("action_key", ["action", "action2"])
    @pytest.mark.parametrize("observation_key", ["observation", "observation2"])
    @pytest.mark.parametrize("reward_key", ["reward", "reward2"])
    @pytest.mark.parametrize("done_key", ["done", "done2"])
    @pytest.mark.parametrize("terminated_key", ["terminated", "terminated2"])
    @pytest.mark.parametrize(
        "composite_action_dist",
        [
            False,
        ],
    )
    def test_a2c_notensordict(
        self,
        action_key,
        observation_key,
        reward_key,
        done_key,
        terminated_key,
        composite_action_dist,
    ):
        torch.manual_seed(self.seed)

        actor = self._create_mock_actor(
            observation_key=observation_key, composite_action_dist=composite_action_dist
        )
        value = self._create_mock_value(observation_key=observation_key)
        td = self._create_seq_mock_data_a2c(
            action_key=action_key,
            observation_key=observation_key,
            reward_key=reward_key,
            done_key=done_key,
            terminated_key=terminated_key,
            composite_action_dist=composite_action_dist,
        )

        loss = A2CLoss(actor, value)
        loss.set_keys(
            action=action_key,
            reward=reward_key,
            done=done_key,
            terminated=terminated_key,
        )

        kwargs = {
            observation_key: td.get(observation_key),
            f"next_{observation_key}": td.get(observation_key),
            f"next_{reward_key}": td.get(("next", reward_key)),
            f"next_{done_key}": td.get(("next", done_key)),
            f"next_{terminated_key}": td.get(("next", terminated_key)),
            action_key: td.get(action_key),
        }
        td = TensorDict(kwargs, td.batch_size).unflatten_keys("_")

        loss_val = loss(**kwargs)
        loss_val_td = loss(td)

        torch.testing.assert_close(loss_val_td.get("loss_objective"), loss_val[0])
        torch.testing.assert_close(loss_val_td.get("loss_critic"), loss_val[1])
        # don't test entropy and loss_entropy, since they depend on a random sample
        # from distribution
        assert len(loss_val) == 4
        # test select
        torch.manual_seed(self.seed)
        loss.select_out_keys("loss_objective", "loss_critic")
        if torch.__version__ >= "2.0.0":
            loss_objective, loss_critic = loss(**kwargs)
        else:
            with pytest.raises(
                RuntimeError,
                match="You are likely using tensordict.nn.dispatch with keyword arguments",
            ):
                loss_obj, loss_crit = loss(**kwargs)
            return
        assert loss_objective == loss_val_td["loss_objective"]
        assert loss_critic == loss_val_td["loss_critic"]

    @pytest.mark.parametrize("reduction", [None, "none", "mean", "sum"])
    @pytest.mark.parametrize("composite_action_dist", [True, False])
    def test_a2c_reduction(self, reduction, composite_action_dist):
        torch.manual_seed(self.seed)
        device = (
            torch.device("cpu")
            if torch.cuda.device_count() == 0
            else torch.device("cuda")
        )
        td = self._create_seq_mock_data_a2c(
            device=device, composite_action_dist=composite_action_dist
        )
        actor = self._create_mock_actor(
            device=device, composite_action_dist=composite_action_dist
        )
        value = self._create_mock_value(device=device)
        advantage = GAE(
            gamma=0.9,
            lmbda=0.9,
            value_network=value,
        )
        loss_fn = A2CLoss(
            actor,
            value,
            loss_critic_type="l2",
            reduction=reduction,
        )
        advantage(td)
        loss = loss_fn(td)
        if reduction == "none":
            for key in loss.keys():
                if key.startswith("loss_"):
                    assert loss[key].shape == td.shape
        else:
            for key in loss.keys():
                if not key.startswith("loss_"):
                    continue
                assert loss[key].shape == torch.Size([])

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("clip_value", [True, None, 0.5, torch.tensor(0.5)])
    @pytest.mark.parametrize("composite_action_dist", [True, False])
    def test_a2c_value_clipping(self, clip_value, device, composite_action_dist):
        torch.manual_seed(self.seed)
        td = self._create_seq_mock_data_a2c(
            device=device, composite_action_dist=composite_action_dist
        )
        actor = self._create_mock_actor(
            device=device, composite_action_dist=composite_action_dist
        )
        value = self._create_mock_value(device=device)
        advantage = GAE(
            gamma=0.9,
            lmbda=0.9,
            value_network=value,
        )

        if isinstance(clip_value, bool):
            with pytest.raises(
                ValueError,
                match=f"clip_value must be a float or a scalar tensor, got {clip_value}.",
            ):
                loss_fn = A2CLoss(
                    actor,
                    value,
                    loss_critic_type="l2",
                    clip_value=clip_value,
                )
        else:
            loss_fn = A2CLoss(
                actor,
                value,
                loss_critic_type="l2",
                clip_value=clip_value,
            )
            advantage(td)

            value = td.pop(loss_fn.tensor_keys.value)

            if clip_value:
                # Test it fails without value key
                with pytest.raises(
                    KeyError,
                    match=f"clip_value is set to {clip_value}, but the key "
                    "state_value was not found in the input tensordict. "
                    "Make sure that the value_key passed to A2C exists in "
                    "the input tensordict.",
                ):
                    loss = loss_fn(td)

            # Add value back to td
            td.set(loss_fn.tensor_keys.value, value)

            # Test it works with value key
            loss = loss_fn(td)
            assert "loss_critic" in loss.keys()

    def test_a2c_advantage_norm(self):
        """advantage_norm must update once on the freshly computed value target
        and divide the advantage by the resulting scale."""
        torch.manual_seed(self.seed)
        td = self._create_seq_mock_data_a2c()
        actor = self._create_mock_actor()
        value = self._create_mock_value()

        norm = PercentileValueNorm(shape=1, rate=1.0, min_scale=1e-6)
        loss_fn = A2CLoss(actor, value, advantage_norm=norm)

        # Independent probe of the value target the estimator will produce.
        probe = A2CLoss(actor, value)
        td_probe = td.clone()
        probe.value_estimator(
            td_probe,
            params=probe._cached_detach_critic_network_params,
            target_params=probe.target_critic_network_params,
        )
        expected_low, expected_high = torch.quantile(
            td_probe.get("value_target").reshape(-1), torch.tensor([0.05, 0.95])
        )
        loss_fn(td.clone())
        torch.testing.assert_close(norm.low, expected_low.reshape(1))
        torch.testing.assert_close(norm.high, expected_high.reshape(1))

        # A precomputed advantage is scaled by the frozen statistics without
        # updating them.
        advantage = torch.randn(*td.batch_size, 1)
        value_target = 100 * torch.rand(*td.batch_size, 1)
        td_pre = td.clone()
        td_pre.set("advantage", advantage)
        td_pre.set("value_target", value_target)
        loss_scaled = A2CLoss(actor, value, advantage_norm=norm)(td_pre)
        torch.testing.assert_close(norm.low, expected_low.reshape(1))
        torch.testing.assert_close(norm.high, expected_high.reshape(1))

        scale = (expected_high - expected_low).clamp_min(1e-6)
        loss_ref_fn = A2CLoss(actor, value)
        td_ref = td.clone()
        td_ref.set("advantage", advantage / scale)
        td_ref.set("value_target", value_target)
        loss_ref = loss_ref_fn(td_ref)
        torch.testing.assert_close(
            loss_scaled["loss_objective"], loss_ref["loss_objective"]
        )


class TestReinforce(LossModuleTestBase):
    seed = 0

    def test_reset_parameters_recursive(self):
        n_obs = 3
        n_act = 5
        value_net = ValueOperator(nn.Linear(n_obs, 1), in_keys=["observation"])
        net = nn.Sequential(nn.Linear(n_obs, 2 * n_act), NormalParamExtractor())
        module = TensorDictModule(
            net, in_keys=["observation"], out_keys=["loc", "scale"]
        )
        actor_net = ProbabilisticActor(
            module,
            distribution_class=TanhNormal,
            return_log_prob=True,
            in_keys=["loc", "scale"],
            spec=Unbounded(n_act),
        )
        loss_fn = ReinforceLoss(
            actor_net,
            critic_network=value_net,
        )
        self.reset_parameters_recursive_test(loss_fn)

    @pytest.mark.parametrize("gradient_mode", [True, False])
    @pytest.mark.parametrize("advantage", ["gae", "td", "td_lambda", None])
    @pytest.mark.parametrize(
        "td_est",
        [
            ValueEstimators.TD1,
            ValueEstimators.TD0,
            ValueEstimators.GAE,
            ValueEstimators.TDLambda,
            None,
        ],
    )
    @pytest.mark.parametrize(
        "delay_value,functional", [[False, True], [False, False], [True, True]]
    )
    def test_reinforce_value_net(
        self, advantage, gradient_mode, delay_value, td_est, functional
    ):
        n_obs = 3
        n_act = 5
        batch = 4
        gamma = 0.9
        value_net = ValueOperator(nn.Linear(n_obs, 1), in_keys=["observation"])
        net = nn.Sequential(nn.Linear(n_obs, 2 * n_act), NormalParamExtractor())
        module = TensorDictModule(
            net, in_keys=["observation"], out_keys=["loc", "scale"]
        )
        actor_net = ProbabilisticActor(
            module,
            distribution_class=TanhNormal,
            return_log_prob=True,
            in_keys=["loc", "scale"],
            spec=Unbounded(n_act),
        )
        if advantage == "gae":
            advantage = GAE(
                gamma=gamma,
                lmbda=0.9,
                value_network=value_net,
                differentiable=gradient_mode,
            )
        elif advantage == "td":
            advantage = TD1Estimator(
                gamma=gamma,
                value_network=value_net,
                differentiable=gradient_mode,
            )
        elif advantage == "td_lambda":
            advantage = TDLambdaEstimator(
                gamma=0.9,
                lmbda=0.9,
                value_network=value_net,
                differentiable=gradient_mode,
            )
        elif advantage is None:
            pass
        else:
            raise NotImplementedError

        loss_fn = ReinforceLoss(
            actor_net,
            critic_network=value_net,
            delay_value=delay_value,
            functional=functional,
        )

        td = TensorDict(
            {
                "observation": torch.randn(batch, n_obs),
                "next": {
                    "observation": torch.randn(batch, n_obs),
                    "reward": torch.randn(batch, 1),
                    "done": torch.zeros(batch, 1, dtype=torch.bool),
                    "terminated": torch.zeros(batch, 1, dtype=torch.bool),
                },
                "action": torch.randn(batch, n_act),
            },
            [batch],
            names=["time"],
        )
        with (
            pytest.warns(UserWarning, match="No target network updater has been")
            if delay_value and rl_warnings()
            else contextlib.nullcontext()
        ):
            if advantage is not None:
                params = TensorDict.from_module(value_net)
                if delay_value:
                    target_params = loss_fn.target_critic_network_params
                else:
                    target_params = None
                advantage(td, params=params, target_params=target_params)
            elif td_est is not None:
                loss_fn.make_value_estimator(td_est)
            loss_td = loss_fn(td)
            autograd.grad(
                loss_td.get("loss_actor"),
                actor_net.parameters(),
                retain_graph=True,
            )
            autograd.grad(
                loss_td.get("loss_value"),
                value_net.parameters(),
                retain_graph=True,
            )
            with pytest.raises(
                RuntimeError,
                # torch < nightly 2026-05-05: "One of the differentiated Tensors appears to not have been used in the graph"
                # torch >= nightly 2026-05-05 (pytorch/pytorch#181917): "The differentiated Tensor at index N appears to not have been used in the graph"
                match=r"One of the differentiated Tensors|differentiated Tensor at index",
            ):
                autograd.grad(
                    loss_td.get("loss_actor"),
                    value_net.parameters(),
                    retain_graph=True,
                    allow_unused=False,
                )
            with pytest.raises(
                RuntimeError,
                # torch < nightly 2026-05-05: "One of the differentiated Tensors appears to not have been used in the graph"
                # torch >= nightly 2026-05-05 (pytorch/pytorch#181917): "The differentiated Tensor at index N appears to not have been used in the graph"
                match=r"One of the differentiated Tensors|differentiated Tensor at index",
            ):
                autograd.grad(
                    loss_td.get("loss_value"),
                    actor_net.parameters(),
                    retain_graph=True,
                    allow_unused=False,
                )

    @pytest.mark.parametrize(
        "td_est",
        [
            ValueEstimators.TD1,
            ValueEstimators.TD0,
            ValueEstimators.GAE,
            ValueEstimators.TDLambda,
        ],
    )
    def test_reinforce_tensordict_keys(self, td_est):
        n_obs = 3
        n_act = 5
        value_net = ValueOperator(nn.Linear(n_obs, 1), in_keys=["observation"])
        net = nn.Sequential(nn.Linear(n_obs, 2 * n_act), NormalParamExtractor())
        module = TensorDictModule(
            net, in_keys=["observation"], out_keys=["loc", "scale"]
        )
        actor_net = ProbabilisticActor(
            module,
            distribution_class=TanhNormal,
            return_log_prob=True,
            in_keys=["loc", "scale"],
            spec=Unbounded(n_act),
        )

        loss_fn = ReinforceLoss(
            actor_net,
            critic_network=value_net,
        )

        default_keys = {
            "advantage": "advantage",
            "value_target": "value_target",
            "value": "state_value",
            "sample_log_prob": "action_log_prob",
            "reward": "reward",
            "done": "done",
            "terminated": "terminated",
        }

        self.tensordict_keys_test(
            loss_fn,
            default_keys=default_keys,
            td_est=td_est,
        )

        value_net = ValueOperator(
            nn.Linear(n_obs, 1), in_keys=["observation"], out_keys=["state_value_test"]
        )

        loss_fn = ReinforceLoss(
            actor_net,
            critic_network=value_net,
        )

        key_mapping = {
            "advantage": ("advantage", "advantage_test"),
            "value_target": ("value_target", "value_target_test"),
            "value": ("value", "state_value_test"),
            "reward": ("reward", "reward_test"),
            "done": ("done", ("done", "test")),
            "terminated": ("terminated", ("terminated", "test")),
        }
        self.set_advantage_keys_through_loss_test(loss_fn, td_est, key_mapping)

    @pytest.mark.parametrize()
    def _create_mock_common_layer_setup(
        self, n_obs=3, n_act=4, ncells=4, batch=2, n_hidden=2, T=10
    ):
        common_net = MLP(
            num_cells=ncells,
            in_features=n_obs,
            depth=3,
            out_features=n_hidden,
        )
        actor_net = MLP(
            num_cells=ncells,
            in_features=n_hidden,
            depth=2,
            out_features=2 * n_act,
        )
        value_net = MLP(
            in_features=n_hidden,
            num_cells=ncells,
            depth=2,
            out_features=1,
        )
        batch = [batch, T]
        td = TensorDict(
            {
                "obs": torch.randn(*batch, n_obs),
                "action": torch.randn(*batch, n_act),
                "action_log_prob": torch.randn(*batch),
                "done": torch.zeros(*batch, 1, dtype=torch.bool),
                "terminated": torch.zeros(*batch, 1, dtype=torch.bool),
                "next": {
                    "obs": torch.randn(*batch, n_obs),
                    "reward": torch.randn(*batch, 1),
                    "done": torch.zeros(*batch, 1, dtype=torch.bool),
                    "terminated": torch.zeros(*batch, 1, dtype=torch.bool),
                },
            },
            batch,
            names=[None, "time"],
        )
        common = Mod(common_net, in_keys=["obs"], out_keys=["hidden"])
        actor = ProbSeq(
            common,
            Mod(actor_net, in_keys=["hidden"], out_keys=["param"]),
            Mod(NormalParamExtractor(), in_keys=["param"], out_keys=["loc", "scale"]),
            ProbMod(
                in_keys=["loc", "scale"],
                out_keys=["action"],
                distribution_class=TanhNormal,
            ),
        )
        critic = Seq(
            common, Mod(value_net, in_keys=["hidden"], out_keys=["state_value"])
        )
        return actor, critic, common, td

    @pytest.mark.parametrize("separate_losses", [False, True])
    def test_reinforce_tensordict_separate_losses(self, separate_losses):
        torch.manual_seed(self.seed)
        actor, critic, common, td = self._create_mock_common_layer_setup()
        loss_fn = ReinforceLoss(
            actor_network=actor,
            critic_network=critic,
            separate_losses=separate_losses,
        )

        loss = loss_fn(td)

        assert all(
            (p.grad is None) or (p.grad == 0).all()
            for p in loss_fn.critic_network_params.values(True, True)
        )
        assert all(
            (p.grad is None) or (p.grad == 0).all()
            for p in loss_fn.actor_network_params.values(True, True)
        )
        # check that losses are independent
        for k in loss.keys():
            # can't sum over loss_actor as it is a scalar ()
            if not k.startswith("loss") or k == "loss_actor":
                continue
            loss[k].sum().backward(retain_graph=True)
            if k == "loss_value":
                common_layers_no = len(list(common.parameters()))
                if separate_losses:
                    assert all(
                        (p.grad is None) or (p.grad == 0).all()
                        for p in loss_fn.actor_network_params.values(True, True)
                    )
                    common_layers = itertools.islice(
                        loss_fn.critic_network_params.values(True, True),
                        common_layers_no,
                    )
                    assert all(
                        (p.grad is None) or (p.grad == 0).all() for p in common_layers
                    )
                    critic_layers = itertools.islice(
                        loss_fn.critic_network_params.values(True, True),
                        common_layers_no,
                        None,
                    )
                    assert not any(
                        (p.grad is None) or (p.grad == 0).all() for p in critic_layers
                    )
                else:
                    common_layers = itertools.islice(
                        loss_fn.critic_network_params.values(True, True),
                        common_layers_no,
                    )
                    assert not any(
                        (p.grad is None) or (p.grad == 0).all() for p in common_layers
                    )
                    actor_layers = itertools.islice(
                        loss_fn.actor_network_params.values(True, True),
                        common_layers_no,
                        None,
                    )
                    assert all(
                        (p.grad is None) or (p.grad == 0).all() for p in actor_layers
                    )
                    assert not any(
                        (p.grad is None) or (p.grad == 0).all()
                        for p in loss_fn.critic_network_params.values(True, True)
                    )

            else:
                raise NotImplementedError(k)
            loss_fn.zero_grad()

    @pytest.mark.parametrize("action_key", ["action", "action2"])
    @pytest.mark.parametrize("observation_key", ["observation", "observation2"])
    @pytest.mark.parametrize("reward_key", ["reward", "reward2"])
    @pytest.mark.parametrize("done_key", ["done", "done2"])
    @pytest.mark.parametrize("terminated_key", ["terminated", "terminated2"])
    def test_reinforce_notensordict(
        self, action_key, observation_key, reward_key, done_key, terminated_key
    ):
        torch.manual_seed(self.seed)
        n_obs = 3
        n_act = 5
        batch = 4
        value_net = ValueOperator(nn.Linear(n_obs, 1), in_keys=[observation_key])
        net = nn.Sequential(nn.Linear(n_obs, 2 * n_act), NormalParamExtractor())
        module = TensorDictModule(
            net, in_keys=[observation_key], out_keys=["loc", "scale"]
        )
        actor_net = ProbabilisticActor(
            module,
            distribution_class=TanhNormal,
            return_log_prob=True,
            in_keys=["loc", "scale"],
            spec=Unbounded(n_act),
        )
        loss = ReinforceLoss(actor_network=actor_net, critic_network=value_net)
        loss.set_keys(
            reward=reward_key,
            done=done_key,
            action=action_key,
            terminated=terminated_key,
        )

        observation = torch.randn(batch, n_obs)
        action = torch.randn(batch, n_act)
        next_reward = torch.randn(batch, 1)
        next_observation = torch.randn(batch, n_obs)
        next_done = torch.zeros(batch, 1, dtype=torch.bool)
        next_terminated = torch.zeros(batch, 1, dtype=torch.bool)

        kwargs = {
            action_key: action,
            observation_key: observation,
            f"next_{reward_key}": next_reward,
            f"next_{done_key}": next_done,
            f"next_{terminated_key}": next_terminated,
            f"next_{observation_key}": next_observation,
        }
        td = TensorDict(kwargs, [batch]).unflatten_keys("_")
        loss_val = loss(**kwargs)
        loss_val_td = loss(td)
        torch.testing.assert_close(loss_val_td.get("loss_actor"), loss_val[0])
        torch.testing.assert_close(loss_val_td.get("loss_value"), loss_val[1])
        # test select
        torch.manual_seed(self.seed)
        loss.select_out_keys("loss_actor")
        if torch.__version__ >= "2.0.0":
            loss_actor = loss(**kwargs)
        else:
            with pytest.raises(
                RuntimeError,
                match="You are likely using tensordict.nn.dispatch with keyword arguments",
            ):
                loss_actor = loss(**kwargs)
            return
        assert loss_actor == loss_val_td["loss_actor"]

    @pytest.mark.parametrize("reduction", [None, "none", "mean", "sum"])
    def test_reinforce_reduction(self, reduction):
        torch.manual_seed(self.seed)
        actor, critic, common, td = self._create_mock_common_layer_setup()
        loss_fn = ReinforceLoss(
            actor_network=actor,
            critic_network=critic,
            reduction=reduction,
        )
        loss = loss_fn(td)
        if reduction == "none":
            for key in loss.keys():
                if key.startswith("loss_"):
                    assert loss[key].shape == td.shape
        else:
            for key in loss.keys():
                if not key.startswith("loss_"):
                    continue
                assert loss[key].shape == torch.Size([])

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("clip_value", [True, None, 0.5, torch.tensor(0.5)])
    def test_reinforce_value_clipping(self, clip_value, device):
        torch.manual_seed(self.seed)
        actor, critic, common, td = self._create_mock_common_layer_setup()
        actor = actor.to(device)
        critic = critic.to(device)
        td = td.to(device)
        advantage = GAE(
            gamma=0.9,
            lmbda=0.9,
            value_network=critic,
        )
        if isinstance(clip_value, bool):
            with pytest.raises(
                ValueError,
                match=f"clip_value must be a float or a scalar tensor, got {clip_value}.",
            ):
                loss_fn = ReinforceLoss(
                    actor_network=actor,
                    critic_network=critic,
                    clip_value=clip_value,
                )
                return
        else:
            loss_fn = ReinforceLoss(
                actor_network=actor,
                critic_network=critic,
                clip_value=clip_value,
            )
            advantage(td)

            value = td.pop(loss_fn.tensor_keys.value)

            if clip_value:
                # Test it fails without value key
                with pytest.raises(
                    KeyError,
                    match=f"clip_value is set to {loss_fn.clip_value}, but the key "
                    "state_value was not found in the input tensordict. "
                    "Make sure that the value_key passed to Reinforce exists in "
                    "the input tensordict.",
                ):
                    loss = loss_fn(td)

            # Add value back to td
            td.set(loss_fn.tensor_keys.value, value)

            # Test it works with value key
            loss = loss_fn(td)
            assert "loss_value" in loss.keys()

    def test_reinforce_scores_stored_actions(self):
        torch.manual_seed(self.seed)
        n_obs, n_act, batch = 3, 4, 64
        logits_net = nn.Linear(n_obs, n_act)
        actor = ProbabilisticActor(
            Mod(logits_net, in_keys=["observation"], out_keys=["logits"]),
            in_keys=["logits"],
            distribution_class=d.Categorical,
            return_log_prob=True,
            default_interaction_type=InteractionType.RANDOM,
        )
        critic = ValueOperator(nn.Linear(n_obs, 1), in_keys=["observation"])
        loss_fn = ReinforceLoss(actor, critic)

        observation = torch.randn(batch, n_obs)
        action = torch.arange(batch) % n_act
        advantage = torch.randn(batch, 1)
        td = TensorDict(
            {
                "observation": observation,
                "action": action.clone(),
                "advantage": advantage,
                "value_target": torch.randn(batch, 1),
            },
            [batch],
        )
        loss = loss_fn(td)

        torch.testing.assert_close(td["action"], action)
        with torch.no_grad():
            log_prob = d.Categorical(logits=logits_net(observation)).log_prob(action)
        expected = -(log_prob.unsqueeze(-1) * advantage).mean()
        torch.testing.assert_close(loss["loss_actor"].detach(), expected)

    def test_reinforce_composite_action(self):
        torch.manual_seed(self.seed)
        net1, net2 = nn.Linear(3, 4), nn.Linear(3, 3)
        actor = ProbabilisticActor(
            Seq(
                Mod(net1, ["observation"], [("params", "a1", "logits")]),
                Mod(net2, ["observation"], [("params", "a2", "logits")]),
            ),
            in_keys=["params"],
            distribution_class=CompositeDistribution,
            distribution_kwargs={
                "distribution_map": {"a1": d.Categorical, "a2": d.Categorical},
                "name_map": {"a1": ("action", "a1"), "a2": ("action", "a2")},
            },
            out_keys=[("action", "a1"), ("action", "a2")],
        )
        loss_fn = ReinforceLoss(actor, ValueOperator(nn.Linear(3, 1), ["observation"]))
        obs, a1, a2, adv = (
            torch.randn(8, 3),
            torch.arange(8) % 4,
            torch.arange(8) % 3,
            torch.randn(8, 1),
        )
        td = TensorDict(
            {
                "observation": obs,
                "action": {"a1": a1, "a2": a2},
                "advantage": adv,
                "value_target": torch.randn(8, 1),
            },
            [8],
        )
        loss = loss_fn(td)
        with torch.no_grad():
            log_prob = d.Categorical(logits=net1(obs)).log_prob(a1) + d.Categorical(
                logits=net2(obs)
            ).log_prob(a2)
        expected = -(log_prob.unsqueeze(-1) * adv).mean()
        torch.testing.assert_close(loss["loss_actor"].detach(), expected)


class TestKLAdaptiveLR:
    def test_rescales_outside_the_kl_band_only(self):
        optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1e-3)
        scheduler = KLAdaptiveLR(optimizer, target_kl=0.01, factor=2.0)
        scheduler.step(0.05)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(5e-4)
        scheduler.step(0.01)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(5e-4)
        scheduler.step(torch.tensor(0.001))
        assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)
        scheduler.step(0.0)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)
        assert scheduler.last_kl == 0.0
        assert scheduler.get_last_lr() == [pytest.approx(1e-3)]

    def test_clamps_every_parameter_group(self):
        optimizer = torch.optim.SGD(
            [
                {"params": [nn.Parameter(torch.zeros(1))], "lr": 1e-3},
                {"params": [nn.Parameter(torch.zeros(1))], "lr": 5e-3},
            ]
        )
        scheduler = KLAdaptiveLR(
            optimizer, target_kl=0.01, factor=10.0, min_lr=2e-4, max_lr=8e-3
        )
        scheduler.step(1.0)
        assert scheduler.get_last_lr() == [pytest.approx(2e-4), pytest.approx(5e-4)]
        scheduler.step(1e-6)
        scheduler.step(1e-6)
        assert scheduler.get_last_lr() == [pytest.approx(8e-3), pytest.approx(8e-3)]

    def test_rejects_invalid_configuration_and_kl(self):
        optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1e-3)
        with pytest.raises(ValueError, match="target_kl"):
            KLAdaptiveLR(optimizer, target_kl=0.0)
        with pytest.raises(ValueError, match="factor"):
            KLAdaptiveLR(optimizer, target_kl=0.01, factor=1.0)
        with pytest.raises(ValueError, match="min_lr"):
            KLAdaptiveLR(optimizer, target_kl=0.01, min_lr=1e-2, max_lr=1e-3)
        scheduler = KLAdaptiveLR(optimizer, target_kl=0.01)
        with pytest.raises(ValueError, match="finite"):
            scheduler.step(float("nan"))
        assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)

    def test_state_dict_roundtrip(self):
        optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1e-3)
        scheduler = KLAdaptiveLR(optimizer, target_kl=0.02, factor=3.0)
        scheduler.step(0.1)
        restored = KLAdaptiveLR(optimizer, target_kl=0.01)
        restored.load_state_dict(scheduler.state_dict())
        assert restored.target_kl == 0.02
        assert restored.factor == 3.0
        assert restored.last_kl == 0.1


if __name__ == "__main__":
    pytest.main([__file__])
