# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from tensordict import TensorDict, TensorDictBase
from tensordict.nn import dispatch, TensorDictModule
from tensordict.utils import NestedKey, unravel_key

from torchrl.objectives.common import LossModule


class AMPLoss(LossModule):
    r"""Adversarial Motion Priors discriminator loss.

    The discriminator scores state transitions and the squared input-gradient
    norm on reference transitions is penalized. ``variant`` picks the
    discriminator objective and the style reward returned by
    :meth:`style_reward`, which the policy is trained on, usually blended
    with a task reward:

    - ``"least_squares"`` (the paper's): reference transitions are pushed to
      ``1`` and policy transitions to ``-1``, and the reward is
      :math:`\max(0, 1 - \frac{1}{4} (D - 1)^2)`.
    - ``"logistic"``: a logistic loss with reference transitions labelled
      ``1`` and policy transitions ``0``, and the reward is
      :math:`-\log(1 - \sigma(D))`, capped at :math:`-\log(10^{-4})`, as in
      the Isaac Gym and skrl AMP implementations.

    See `Peng et al. (2021), AMP: Adversarial Motion Priors for Stylized
    Physics-Based Character Control <https://arxiv.org/abs/2104.02180>`_.

    Args:
        discriminator_network (TensorDictModule): reads the transition features
            from its ``in_keys`` (for instance ``"observation"`` and
            ``("next", "observation")``) and writes one score per transition.

    Keyword Args:
        gradient_penalty (float, optional): weight :math:`w_{gp}` of the
            penalty :math:`\frac{w_{gp}}{2} \|\nabla D\|^2` on reference
            transitions. Defaults to ``10.0``.
        variant (str, optional): ``"least_squares"`` or ``"logistic"``.
            Defaults to ``"least_squares"``.
        reduction (str, optional): ``"none"``, ``"mean"`` or ``"sum"``.
            Defaults to ``"mean"``.

    The input tensordict holds policy transitions at the discriminator's
    ``in_keys`` and as many reference transitions under the ``"expert"``
    entry, with the same keys and batch size.

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict
        >>> from tensordict.nn import TensorDictModule
        >>> from torchrl.modules import MLP
        >>> from torchrl.objectives import AMPLoss
        >>> discriminator = TensorDictModule(
        ...     MLP(in_features=6, out_features=1, num_cells=[32, 32]),
        ...     in_keys=["observation", ("next", "observation")],
        ...     out_keys=["discriminator_score"],
        ... )
        >>> loss = AMPLoss(discriminator)
        >>> transitions = lambda: TensorDict(
        ...     observation=torch.randn(8, 3),
        ...     next=TensorDict(observation=torch.randn(8, 3), batch_size=[8]),
        ...     batch_size=[8],
        ... )
        >>> data = transitions()
        >>> data["expert"] = transitions()
        >>> losses = loss(data)
        >>> sorted(losses.keys())
        ['loss_discriminator', 'loss_gradient_penalty']
        >>> loss.style_reward(transitions())["style_reward"].shape
        torch.Size([8, 1])
    """

    @dataclass
    class _AcceptedKeys:
        """Maintains default values for all configurable tensordict keys.

        Attributes:
            expert (NestedKey): entry holding the reference transitions.
                Defaults to ``"expert"``.
            discriminator_score (NestedKey): discriminator output.
                Defaults to ``"discriminator_score"``.
            style_reward (NestedKey): entry written by :meth:`style_reward`.
                Defaults to ``"style_reward"``.
        """

        expert: NestedKey = "expert"
        discriminator_score: NestedKey = "discriminator_score"
        style_reward: NestedKey = "style_reward"

    tensor_keys: _AcceptedKeys
    default_keys = _AcceptedKeys
    out_keys = ["loss_discriminator", "loss_gradient_penalty"]

    def __init__(
        self,
        discriminator_network: TensorDictModule,
        *,
        gradient_penalty: float = 10.0,
        variant: Literal["least_squares", "logistic"] = "least_squares",
        reduction: Literal["mean", "sum", "none"] | None = None,
    ) -> None:
        super().__init__()
        self.discriminator_network = discriminator_network
        self.gradient_penalty = gradient_penalty
        if variant not in ("least_squares", "logistic"):
            raise ValueError(f"Unknown AMPLoss variant {variant!r}.")
        self.variant = variant
        self.reduction = "mean" if reduction is None else reduction

    def _forward_value_estimator_keys(self, **kwargs) -> None:
        pass

    @property
    def in_keys(self) -> list[NestedKey]:
        keys = self.discriminator_network.in_keys
        return [*keys, *(unravel_key((self.tensor_keys.expert, key)) for key in keys)]

    def _score(self, tensordict: TensorDictBase) -> torch.Tensor:
        score = self.discriminator_network(tensordict)
        return score.get(self.tensor_keys.discriminator_score).reshape(tensordict.shape)

    def _score_sum(
        self, tensordict: TensorDictBase
    ) -> tuple[torch.Tensor, torch.Tensor]:
        score = self._score(tensordict)
        return score.sum(), score

    @dispatch
    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        keys = self.discriminator_network.in_keys
        expert = tensordict.get(self.tensor_keys.expert)
        grads, expert_score = torch.func.grad(self._score_sum, has_aux=True)(
            expert.select(*keys)
        )
        policy_score = self._score(tensordict.select(*keys))
        penalty = sum(
            g.unsqueeze(-1).flatten(grads.ndim).pow(2).sum(-1)
            for g in grads.select(*keys).values(True, True)
        )
        if self.variant == "logistic":
            expert_loss = F.softplus(-expert_score)
            policy_loss = F.softplus(policy_score)
        else:
            expert_loss = (expert_score - 1).pow(2)
            policy_loss = (policy_score + 1).pow(2)
        return TensorDict(
            loss_discriminator=self._reduce_loss(expert_loss, expert)
            + self._reduce_loss(policy_loss, tensordict),
            loss_gradient_penalty=self._reduce_loss(
                self.gradient_penalty / 2 * penalty, expert
            ),
        )

    @torch.no_grad()
    def style_reward(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Writes the style reward of each transition in ``tensordict``.

        Args:
            tensordict (TensorDictBase): transitions at the discriminator's
                ``in_keys``, for instance a collected batch.

        Returns:
            the same tensordict, with the ``[*batch, 1]`` reward at
            ``tensor_keys.style_reward``.
        """
        score = self._score(tensordict.select(*self.discriminator_network.in_keys))
        if self.variant == "logistic":
            reward = F.softplus(score).clamp_max(-math.log(1e-4))
        else:
            reward = (1 - (score - 1).pow(2) / 4).clamp_min(0)
        return tensordict.set(self.tensor_keys.style_reward, reward.unsqueeze(-1))
