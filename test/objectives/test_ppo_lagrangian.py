# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse

import pytest
import torch
from tensordict import TensorDict
from tensordict.nn import NormalParamExtractor, TensorDictModule, TensorDictSequential
from torch import nn

from torchrl.modules import ProbabilisticActor, TanhNormal, ValueOperator
from torchrl.objectives import ClipPPOLoss, PPOLagrangianLoss

OBSERVATION_DIM = 3
ACTION_DIM = 2
BATCH = 8


def _make_actor() -> ProbabilisticActor:
    """Build a small Gaussian policy over a 2-dim action."""
    module = TensorDictModule(
        nn.Sequential(
            nn.Linear(OBSERVATION_DIM, 2 * ACTION_DIM), NormalParamExtractor()
        ),
        in_keys=["observation"],
        out_keys=["loc", "scale"],
    )
    return ProbabilisticActor(
        module,
        in_keys=["loc", "scale"],
        distribution_class=TanhNormal,
        return_log_prob=True,
    )


def _make_critic(out_key) -> ValueOperator:
    """Build a linear value operator writing to ``out_key``."""
    return ValueOperator(
        nn.Linear(OBSERVATION_DIM, 1), in_keys=["observation"], out_keys=[out_key]
    )


def _make_batch(actor, cost_advantage_key="cost_advantage") -> TensorDict:
    """Build a batch with actions from ``actor`` and fixed reward and cost advantages and targets."""
    batch = TensorDict(
        {
            "observation": torch.randn(BATCH, OBSERVATION_DIM),
            "advantage": torch.randn(BATCH, 1),
            "value_target": torch.randn(BATCH, 1),
            cost_advantage_key: torch.randn(BATCH, 1),
            "cost_value_target": torch.rand(BATCH, 1),
        },
        batch_size=[BATCH],
    )
    with torch.no_grad():
        batch = actor(batch)
    # Make the stored log-prob differ from the current policy, so the ratio
    # is not 1 everywhere.
    batch["action_log_prob"] = batch["action_log_prob"] - 0.1
    return batch


@pytest.fixture
def seeded():
    """Seed torch so the networks and batches are the same in every run."""
    torch.manual_seed(0)


class TestPPOLagrangian:
    @pytest.mark.parametrize("lagrange_multiplier", [0.0, 1.5])
    def test_objective_uses_combined_advantage(self, seeded, lagrange_multiplier):
        """The policy loss equals clipped PPO on (A_r - lambda A_c) / (1 + lambda)."""
        actor = _make_actor()
        critic = _make_critic("state_value")
        cost_critic = _make_critic("cost_value")
        loss = PPOLagrangianLoss(
            actor,
            critic,
            cost_critic,
            cost_limit=10.0,
            lagrange_multiplier_init=lagrange_multiplier,
            entropy_bonus=False,
        )
        reference_loss = ClipPPOLoss(actor, critic, entropy_bonus=False)
        batch = _make_batch(actor)

        expected_batch = batch.clone()
        expected_batch["advantage"] = (
            batch["advantage"] - lagrange_multiplier * batch["cost_advantage"]
        ) / (1 + lagrange_multiplier)
        expected = reference_loss(expected_batch)
        result = loss(batch)
        torch.testing.assert_close(result["loss_objective"], expected["loss_objective"])
        torch.testing.assert_close(result["loss_critic"], expected["loss_critic"])
        assert result["lagrange_multiplier"] == lagrange_multiplier

    def test_normalize_advantage_standardizes_each_advantage(self, seeded):
        """With normalize_advantage, each advantage is standardized before the two are combined."""
        actor = _make_actor()
        critic = _make_critic("state_value")
        loss = PPOLagrangianLoss(
            actor,
            critic,
            _make_critic("cost_value"),
            cost_limit=10.0,
            lagrange_multiplier_init=1.0,
            normalize_advantage=True,
            entropy_bonus=False,
        )
        reference_loss = ClipPPOLoss(actor, critic, entropy_bonus=False)
        batch = _make_batch(actor)

        def standardize(advantage):
            """Center and scale ``advantage`` to unit population std."""
            return (advantage - advantage.mean()) / advantage.std(correction=0)

        expected_batch = batch.clone()
        expected_batch["advantage"] = (
            standardize(batch["advantage"]) - standardize(batch["cost_advantage"])
        ) / 2
        torch.testing.assert_close(
            loss(batch)["loss_objective"],
            reference_loss(expected_batch)["loss_objective"],
        )

    def test_cost_critic_loss_trains_cost_critic(self, seeded):
        """loss_cost_critic is the squared error of the cost critic and only reaches its parameters."""
        actor = _make_actor()
        cost_critic = _make_critic("cost_value")
        loss = PPOLagrangianLoss(
            actor,
            _make_critic("state_value"),
            cost_critic,
            cost_limit=10.0,
            loss_critic_type="l2",
            critic_coeff=0.5,
        )
        batch = _make_batch(actor)
        with torch.no_grad():
            predicted_cost = cost_critic(batch.clone())["cost_value"]
        expected = 0.5 * (batch["cost_value_target"] - predicted_cost).pow(2).mean()

        loss_cost_critic = loss(batch)["loss_cost_critic"]
        torch.testing.assert_close(loss_cost_critic, expected)
        loss_cost_critic.backward()
        assert all(
            parameter.grad is not None and parameter.grad.abs().sum() > 0
            for parameter in loss.cost_critic_network_params.values(True, True)
        )
        assert all(
            parameter.grad is None
            for parameter in loss.actor_network_params.values(True, True)
        )

    @pytest.mark.parametrize("separate_losses", [True, False])
    def test_separate_losses_keeps_cost_critic_off_shared_actor_params(
        self, seeded, separate_losses
    ):
        """With separate_losses, the cost critic loss does not train a trunk shared with the actor."""
        trunk = TensorDictModule(
            nn.Linear(OBSERVATION_DIM, 8), in_keys=["observation"], out_keys=["hidden"]
        )
        actor = ProbabilisticActor(
            TensorDictSequential(
                trunk,
                TensorDictModule(
                    nn.Sequential(nn.Linear(8, 2 * ACTION_DIM), NormalParamExtractor()),
                    in_keys=["hidden"],
                    out_keys=["loc", "scale"],
                ),
            ),
            in_keys=["loc", "scale"],
            distribution_class=TanhNormal,
            return_log_prob=True,
        )
        cost_critic = TensorDictSequential(
            trunk,
            ValueOperator(nn.Linear(8, 1), in_keys=["hidden"], out_keys=["cost_value"]),
        )
        loss = PPOLagrangianLoss(
            actor,
            _make_critic("state_value"),
            cost_critic,
            cost_limit=10.0,
            separate_losses=separate_losses,
        )
        loss(_make_batch(actor))["loss_cost_critic"].backward()
        actor_params_trained = any(
            parameter.grad is not None and parameter.grad.abs().sum() > 0
            for parameter in loss.actor_network_params.values(True, True)
        )
        assert actor_params_trained is not separate_losses

    def test_clip_value_clips_cost_critic(self, seeded):
        """clip_value bounds the cost critic update around the stored cost value, as for the reward critic."""
        actor = _make_actor()
        cost_critic = _make_critic("cost_value")
        loss = PPOLagrangianLoss(
            actor,
            _make_critic("state_value"),
            cost_critic,
            cost_limit=10.0,
            loss_critic_type="l2",
            critic_coeff=1.0,
            clip_value=0.1,
        )
        batch = _make_batch(actor)
        batch["state_value"] = torch.zeros(BATCH, 1)
        with torch.no_grad():
            predicted_cost = cost_critic(batch.clone())["cost_value"]
        # Stored values 1.0 away from the prediction, so the 0.1 clip binds.
        batch["cost_value"] = predicted_cost + torch.where(
            torch.arange(BATCH).unsqueeze(-1) % 2 == 0, 1.0, -1.0
        )
        target = batch["cost_value_target"]
        clipped_cost = batch["cost_value"] + (
            predicted_cost - batch["cost_value"]
        ).clamp(-0.1, 0.1)
        expected = torch.maximum(
            (target - predicted_cost).pow(2), (target - clipped_cost).pow(2)
        ).mean()
        torch.testing.assert_close(loss(batch)["loss_cost_critic"], expected)

    def test_logged_multiplier_keeps_the_value_used_by_the_loss(self, seeded):
        """The logged multiplier is not rewritten by a later multiplier update."""
        actor = _make_actor()
        loss = PPOLagrangianLoss(
            actor,
            _make_critic("state_value"),
            _make_critic("cost_value"),
            cost_limit=10.0,
            lagrange_multiplier_init=0.5,
        )
        logged = loss(_make_batch(actor))["lagrange_multiplier"]
        loss.update_lagrange_multiplier(torch.tensor([100.0]))
        assert logged == 0.5

    def test_nested_cost_advantage_key(self, seeded):
        """A nested cost advantage key set with set_keys is read instead of the default one."""
        actor = _make_actor()
        loss = PPOLagrangianLoss(
            actor,
            _make_critic("state_value"),
            _make_critic("cost_value"),
            cost_limit=10.0,
            lagrange_multiplier_init=1.0,
        )
        loss.set_keys(cost_advantage=("cost", "advantage"))
        batch = _make_batch(actor, cost_advantage_key=("cost", "advantage"))
        default_key_batch = batch.clone()
        default_key_batch["cost_advantage"] = batch["cost", "advantage"]
        default_key_loss = PPOLagrangianLoss(
            actor,
            _make_critic("state_value"),
            _make_critic("cost_value"),
            cost_limit=10.0,
            lagrange_multiplier_init=1.0,
        )
        torch.testing.assert_close(
            loss(batch)["loss_objective"],
            default_key_loss(default_key_batch)["loss_objective"],
        )

    def test_missing_cost_advantage_raises(self, seeded):
        """A batch without the cost advantage raises instead of silently training on the reward alone."""
        actor = _make_actor()
        loss = PPOLagrangianLoss(
            actor,
            _make_critic("state_value"),
            _make_critic("cost_value"),
            cost_limit=1.0,
        )
        batch = _make_batch(actor).exclude("cost_advantage")
        with pytest.raises(KeyError, match="cost_advantage"):
            loss(batch)

    @pytest.mark.parametrize(
        "initial_multiplier,episode_costs,expected_multiplier",
        [
            # Mean cost 35 is above the limit 25: the multiplier grows by 0.1 * 10.
            (0.5, [30.0, 40.0], 1.5),
            # Mean cost 15 is below the limit: it shrinks by 0.1 * 10.
            (2.0, [10.0, 20.0], 1.0),
            # It would go below zero, so it stops at zero.
            (0.5, [0.0, 10.0], 0.0),
            # No episode finished in the batch: nothing to estimate, no change.
            (0.5, [], 0.5),
        ],
    )
    def test_update_lagrange_multiplier(
        self, seeded, initial_multiplier, episode_costs, expected_multiplier
    ):
        """The multiplier follows the episode cost against the limit and never goes negative."""
        loss = PPOLagrangianLoss(
            _make_actor(),
            _make_critic("state_value"),
            _make_critic("cost_value"),
            cost_limit=25.0,
            lagrange_multiplier_init=initial_multiplier,
            lagrange_multiplier_lr=0.1,
        )
        returned = loss.update_lagrange_multiplier(torch.tensor(episode_costs))
        torch.testing.assert_close(returned, torch.tensor(expected_multiplier))
        torch.testing.assert_close(
            loss.lagrange_multiplier, torch.tensor(expected_multiplier)
        )

    @pytest.mark.parametrize("clip_value", [None, 0.1])
    @pytest.mark.parametrize("nested", [False, True])
    def test_keyword_call_matches_tensordict_call(self, seeded, clip_value, nested):
        """Calling the loss with keyword tensors gives the tensordict result; catches undeclared advantage and cost keys."""
        actor = _make_actor()
        loss = PPOLagrangianLoss(
            actor,
            _make_critic("state_value"),
            _make_critic("cost_value"),
            cost_limit=10.0,
            lagrange_multiplier_init=0.5,
            clip_value=clip_value,
            entropy_bonus=False,
        )
        cost_advantage_key = ("cost", "advantage") if nested else "cost_advantage"
        if nested:
            loss.set_keys(cost_advantage=cost_advantage_key)
        batch = _make_batch(actor, cost_advantage_key=cost_advantage_key)
        input_keys = [
            "observation",
            "action",
            "action_log_prob",
            "advantage",
            "value_target",
            cost_advantage_key,
            "cost_value_target",
        ]
        if clip_value is not None:
            batch["state_value"] = torch.zeros(BATCH, 1)
            batch["cost_value"] = torch.zeros(BATCH, 1)
            input_keys.extend(["state_value", "cost_value"])
        batch = batch.select(*input_keys)

        expected = loss(batch.clone())
        actual = loss(**batch.flatten_keys("_").to_dict())

        assert len(actual) == len(loss.out_keys)
        for out_key, value in zip(loss.out_keys, actual):
            torch.testing.assert_close(value, expected[out_key])


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
