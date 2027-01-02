# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import math

import pytest
import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torch import nn

from torchrl.modules import MLP
from torchrl.objectives import AMPLoss


def transitions(observation, next_observation):
    return TensorDict(
        observation=observation,
        next=TensorDict(
            observation=next_observation, batch_size=observation.shape[:-1]
        ),
        batch_size=observation.shape[:-1],
    )


def make_loss(weight, out_features=1, **kwargs):
    linear = MLP(in_features=4, out_features=out_features, depth=0)
    with torch.no_grad():
        linear[0].weight.copy_(weight)
        linear[0].bias.zero_()
    discriminator = TensorDictModule(
        linear,
        in_keys=["observation", ("next", "observation")],
        out_keys=["discriminator_score"],
    )
    return AMPLoss(discriminator, **kwargs)


class TestAMP:
    weight = torch.tensor([[1.0, -2.0, 0.5, 3.0]])

    @pytest.mark.parametrize("out_features", [1, torch.Size([])])
    @pytest.mark.parametrize(
        "variant, expected",
        [
            ("least_squares", (2 - 1) ** 2 + (4 + 1) ** 2),
            ("logistic", math.log1p(math.exp(-2)) + math.log1p(math.exp(4))),
        ],
    )
    def test_objective(self, out_features, variant, expected):
        loss = make_loss(
            self.weight,
            out_features,
            gradient_penalty=4.0,
            variant=variant,
            reduction="none",
        )
        policy = transitions(torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]]))
        policy["expert"] = transitions(
            torch.tensor([[2.0, 0.0]]), torch.tensor([[0.0, 0.0]])
        )
        losses = loss(policy)
        torch.testing.assert_close(
            losses["loss_discriminator"], torch.tensor([float(expected)])
        )
        torch.testing.assert_close(
            losses["loss_gradient_penalty"], torch.tensor([4.0 / 2 * 14.25])
        )

    def test_penalty_ignores_policy_samples(self):
        class Quadratic(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.tensor(1.5))

            def forward(self, x):
                return self.w * x.pow(2)

        quadratic = Quadratic()
        loss = AMPLoss(
            TensorDictModule(
                quadratic, in_keys=["observation"], out_keys=["discriminator_score"]
            ),
            gradient_penalty=4.0,
        )
        data = TensorDict(observation=torch.full((2,), 3.0), batch_size=[2])
        data["collector", "mask"] = torch.tensor([True, False])
        data["expert"] = TensorDict(
            observation=torch.tensor([1.0, 2.0]), batch_size=[2]
        )
        losses = loss(data)
        torch.testing.assert_close(
            losses["loss_discriminator"], torch.tensor((0.25 + 25.0) / 2 + 14.5**2)
        )
        torch.testing.assert_close(losses["loss_gradient_penalty"], torch.tensor(45.0))
        torch.testing.assert_close(
            torch.autograd.grad(losses["loss_gradient_penalty"], quadratic.w)[0],
            torch.tensor(60.0),
        )
        assert loss.style_reward(data)["style_reward"].shape == (2, 1)

    def test_trains_discriminator(self):
        torch.manual_seed(0)
        discriminator = TensorDictModule(
            MLP(
                in_features=4, out_features=1, num_cells=[32], activation_class=nn.Tanh
            ),
            in_keys=["observation", ("next", "observation")],
            out_keys=["discriminator_score"],
        )
        loss = AMPLoss(discriminator, gradient_penalty=0.1)
        optim = torch.optim.Adam(loss.parameters(), lr=1e-2)
        for _ in range(200):
            data = transitions(torch.randn(64, 2) - 2, torch.randn(64, 2) - 2)
            data["expert"] = transitions(torch.randn(64, 2) + 2, torch.randn(64, 2) + 2)
            sum(loss(data).values()).backward()
            optim.step()
            optim.zero_grad()
        reward = loss.style_reward(data)["style_reward"]
        expert_reward = loss.style_reward(data["expert"])["style_reward"]
        assert reward.mean() < 0.2 < 0.8 < expert_reward.mean()

    @pytest.mark.parametrize(
        "variant, score, reward",
        [
            ("least_squares", [1.0, 0.0, 4.0, -1.0], [1.0, 0.75, 0.0, 0.0]),
            ("logistic", [0.0, 20.0], [math.log(2), -math.log(1e-4)]),
        ],
    )
    def test_style_reward(self, variant, score, reward):
        loss = make_loss(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), variant=variant)
        loss.set_keys(style_reward=("style", "reward"))
        score = torch.tensor(score).unsqueeze(-1)
        data = transitions(score.expand(-1, 2), torch.zeros(len(score), 2))
        torch.testing.assert_close(
            loss.style_reward(data)["style", "reward"], torch.tensor(reward)[:, None]
        )

    def test_nested_expert_key(self):
        loss = make_loss(self.weight)
        loss.set_keys(expert=("reference", "motion"))
        data = transitions(torch.randn(3, 2), torch.randn(3, 2))
        data["reference", "motion"] = transitions(torch.randn(3, 2), torch.randn(3, 2))
        assert ("reference", "motion", "next", "observation") in loss.in_keys
        assert loss(data)["loss_discriminator"].shape == ()


if __name__ == "__main__":
    pytest.main([__file__])
