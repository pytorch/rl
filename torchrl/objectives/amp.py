# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from tensordict import TensorDict, TensorDictBase, TensorDictParams
from tensordict.nn import dispatch, TensorDictModule
from tensordict.utils import NestedKey, unravel_key

from torchrl.objectives.common import LossModule


class AMPLoss(LossModule):
    r"""Adversarial Motion Priors discriminator loss.

    The discriminator scores state transitions: reference transitions are
    pushed to ``1`` and policy transitions to ``-1`` with a least-squares
    objective, and the squared input-gradient norm on reference transitions is
    penalized. The policy is then trained on the bounded style reward
    :math:`\max(0, 1 - \frac{1}{4} (D - 1)^2)` returned by
    :meth:`style_reward`, usually blended with a task reward.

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

    discriminator_network: TensorDictModule
    discriminator_network_params: TensorDictParams
    target_discriminator_network_params: TensorDictParams

    def __init__(
        self,
        discriminator_network: TensorDictModule,
        *,
        gradient_penalty: float = 10.0,
        reduction: Literal["mean", "sum", "none"] | None = None,
    ) -> None:
        super().__init__()
        self.convert_to_functional(discriminator_network, "discriminator_network")
        self.gradient_penalty = gradient_penalty
        self.reduction = "mean" if reduction is None else reduction

    def _forward_value_estimator_keys(self, **kwargs) -> None:
        pass

    @property
    def in_keys(self) -> list[NestedKey]:
        keys = self.discriminator_network.in_keys
        return [*keys, *(unravel_key((self.tensor_keys.expert, key)) for key in keys)]

    def _score(self, tensordict: TensorDictBase) -> torch.Tensor:
        with self.discriminator_network_params.to_module(
            self.discriminator_network, preserve_module_state=False
        ):
            return self.discriminator_network(tensordict).get(
                self.tensor_keys.discriminator_score
            )

    def _score_sum(
        self, tensordict: TensorDictBase
    ) -> tuple[torch.Tensor, torch.Tensor]:
        score = self._score(tensordict)
        return score.sum(), score

    @dispatch
    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        keys = self.discriminator_network.in_keys
        grads, expert_score = torch.func.grad(self._score_sum, has_aux=True)(
            tensordict.get(self.tensor_keys.expert).select(*keys)
        )
        policy_score = self._score(tensordict.select(*keys))
        penalty = sum(
            g.flatten(grads.ndim).pow(2).sum(-1)
            for g in grads.select(*keys).values(True, True)
        )
        loss = (expert_score - 1).pow(2) + (policy_score + 1).pow(2)
        return TensorDict(
            loss_discriminator=self._reduce_loss(
                loss.reshape(tensordict.shape), tensordict
            ),
            loss_gradient_penalty=self._reduce_loss(
                self.gradient_penalty / 2 * penalty, tensordict
            ),
        )

    @torch.no_grad()
    def style_reward(self, tensordict: TensorDictBase) -> TensorDictBase:
        """Writes the style reward of each transition in ``tensordict``.

        Args:
            tensordict (TensorDictBase): transitions at the discriminator's
                ``in_keys``, for instance a collected batch.

        Returns:
            the same tensordict, with the reward at ``tensor_keys.style_reward``.
        """
        score = self._score(tensordict.select(*self.discriminator_network.in_keys))
        return tensordict.set(
            self.tensor_keys.style_reward, (1 - (score - 1).pow(2) / 4).clamp_min(0)
        )
