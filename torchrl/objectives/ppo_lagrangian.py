# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

from dataclasses import dataclass

import torch
from tensordict import TensorDictBase, TensorDictParams
from tensordict.nn import dispatch, ProbabilisticTensorDictSequential, TensorDictModule
from tensordict.utils import NestedKey

from torchrl.objectives.ppo import ClipPPOLoss
from torchrl.objectives.utils import (
    _clip_value_loss,
    _maybe_add_or_extend_key,
    distance_loss,
)


class PPOLagrangianLoss(ClipPPOLoss):
    r"""Clipped PPO with a Lagrangian penalty that keeps the expected episode cost under a limit.

    Constrained RL maximizes the return :math:`J_r(\pi)` subject to
    :math:`J_c(\pi) \le d`, where :math:`J_c` is the expected episode cost
    and :math:`d` the cost limit. PPO-Lagrangian solves the relaxed problem
    :math:`\min_{\lambda \ge 0} \max_\pi J_r(\pi) - \lambda (J_c(\pi) - d)`:

    - the policy is trained with the clipped PPO objective on the combined
      advantage :math:`(A_r - \lambda A_c) / (1 + \lambda)`, where :math:`A_c`
      is the advantage of the cost signal;
    - a cost critic is trained like the reward critic, on the cost value target;
    - the multiplier :math:`\lambda` is raised while the episode cost is above
      the limit and lowered (down to zero) while it is below, with
      :meth:`update_lagrange_multiplier`, typically once per collected batch.

    The reward and cost advantages are expected in the input tensordict. They
    can be computed with two :class:`~torchrl.objectives.value.GAE` modules, the
    second one reading the cost and writing the cost keys (see the example).

    Reference: Ray, Achiam and Amodei, "Benchmarking Safe Exploration in Deep
    Reinforcement Learning" (2019), https://cdn.openai.com/safexp-short.pdf.

    Args:
        actor_network (ProbabilisticTensorDictSequential): policy operator.
        critic_network (TensorDictModule): reward value operator.
        cost_critic_network (TensorDictModule): cost value operator. It
            writes the ``cost_value`` key (configurable with :meth:`set_keys`).

    Keyword Args:
        cost_limit (float): the episode cost limit :math:`d` the constraint
            enforces.
        lagrange_multiplier_init (float, optional): the initial value of
            :math:`\lambda`. Must be non-negative. Defaults to ``0.0``.
        lagrange_multiplier_lr (float, optional): the step size of the
            multiplier update. Defaults to ``0.035``.
        normalize_advantage (bool, optional): if ``True``, the reward and the
            cost advantages are each standardized before they are combined.
            Defaults to ``False``.
        **kwargs: forwarded to :class:`~torchrl.objectives.ClipPPOLoss`.
            ``critic_coeff``, ``loss_critic_type``, ``clip_value`` and
            ``separate_losses`` apply to the cost critic as to the reward
            critic. ``advantage_norm`` is not supported.

    The loss outputs the :class:`~torchrl.objectives.ClipPPOLoss` entries, plus
    ``"loss_cost_critic"`` and ``"lagrange_multiplier"`` (for logging).

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict
        >>> from tensordict.nn import NormalParamExtractor, TensorDictModule
        >>> from torch import nn
        >>> from torchrl.modules import ProbabilisticActor, TanhNormal, ValueOperator
        >>> from torchrl.objectives import PPOLagrangianLoss
        >>> from torchrl.objectives.value import GAE
        >>> actor = ProbabilisticActor(
        ...     TensorDictModule(
        ...         nn.Sequential(nn.Linear(3, 4), NormalParamExtractor()),
        ...         in_keys=["observation"],
        ...         out_keys=["loc", "scale"],
        ...     ),
        ...     in_keys=["loc", "scale"],
        ...     distribution_class=TanhNormal,
        ...     return_log_prob=True,
        ... )
        >>> critic = ValueOperator(nn.Linear(3, 1), in_keys=["observation"])
        >>> cost_critic = ValueOperator(
        ...     nn.Linear(3, 1), in_keys=["observation"], out_keys=["cost_value"]
        ... )
        >>> loss = PPOLagrangianLoss(actor, critic, cost_critic, cost_limit=25.0)
        >>> reward_gae = GAE(gamma=0.99, lmbda=0.95, value_network=critic)
        >>> cost_gae = GAE(gamma=0.99, lmbda=0.95, value_network=cost_critic)
        >>> cost_gae.set_keys(
        ...     reward="cost",
        ...     value="cost_value",
        ...     advantage="cost_advantage",
        ...     value_target="cost_value_target",
        ... )
        >>> batch = TensorDict(
        ...     {
        ...         "observation": torch.randn(10, 3),
        ...         "next": {
        ...             "observation": torch.randn(10, 3),
        ...             "reward": torch.randn(10, 1),
        ...             "cost": torch.rand(10, 1),
        ...             "done": torch.zeros(10, 1, dtype=torch.bool),
        ...             "terminated": torch.zeros(10, 1, dtype=torch.bool),
        ...         },
        ...     },
        ...     batch_size=[10],
        ... )
        >>> with torch.no_grad():
        ...     batch = actor(batch)
        ...     batch = cost_gae(reward_gae(batch))
        >>> losses = loss(batch)
        >>> total = losses["loss_objective"] + losses["loss_critic"] + losses["loss_cost_critic"]
        >>> # Once per collected batch, with the costs of the episodes it finished:
        >>> loss.update_lagrange_multiplier(torch.tensor([30.0, 40.0]))
        tensor(0.3500)
    """

    @dataclass
    class _AcceptedKeys(ClipPPOLoss._AcceptedKeys):
        """Maintains default values for all configurable tensordict keys.

        Extends the :class:`~torchrl.objectives.ClipPPOLoss` keys with the cost entries.

        Attributes:
            cost_advantage (NestedKey): The input tensordict key where the cost
                advantage is expected. Defaults to ``"cost_advantage"``.
            cost_value_target (NestedKey): The input tensordict key where the
                cost value target is expected. Defaults to ``"cost_value_target"``.
            cost_value (NestedKey): The key the cost critic writes its estimate
                to. Defaults to ``"cost_value"``.
        """

        cost_advantage: NestedKey = "cost_advantage"
        cost_value_target: NestedKey = "cost_value_target"
        cost_value: NestedKey = "cost_value"

    default_keys = _AcceptedKeys
    tensor_keys: _AcceptedKeys

    cost_critic_network: TensorDictModule
    cost_critic_network_params: TensorDictParams
    target_cost_critic_network_params: TensorDictParams

    def __init__(
        self,
        actor_network: ProbabilisticTensorDictSequential | None = None,
        critic_network: TensorDictModule | None = None,
        cost_critic_network: TensorDictModule | None = None,
        *,
        cost_limit: float,
        lagrange_multiplier_init: float = 0.0,
        lagrange_multiplier_lr: float = 0.035,
        normalize_advantage: bool = False,
        **kwargs,
    ):
        if kwargs.get("advantage_norm") is not None:
            raise ValueError(
                "PPOLagrangianLoss does not support advantage_norm. Use "
                "normalize_advantage=True to standardize both advantages."
            )
        if lagrange_multiplier_init < 0:
            raise ValueError(
                f"lagrange_multiplier_init must be non-negative, got {lagrange_multiplier_init}."
            )
        # The two advantages are normalized here before they are combined, so
        # the parent loss must not normalize the combined one again.
        super().__init__(
            actor_network, critic_network, normalize_advantage=False, **kwargs
        )
        self.normalize_cost_and_reward_advantages = normalize_advantage
        if cost_critic_network is None:
            raise ValueError("PPOLagrangianLoss requires a cost_critic_network.")
        if self.functional:
            self.convert_to_functional(
                cost_critic_network,
                "cost_critic_network",
                compare_against=(
                    list(actor_network.parameters()) if self.separate_losses else None
                ),
            )
        else:
            self.cost_critic_network = cost_critic_network
            self.cost_critic_network_params = None
        self._set_in_keys()
        device = self.entropy_coeff.device
        self.register_buffer(
            "cost_limit", torch.tensor(float(cost_limit), device=device)
        )
        self.register_buffer(
            "lagrange_multiplier",
            torch.tensor(float(lagrange_multiplier_init), device=device),
        )
        self.register_buffer(
            "lagrange_multiplier_lr",
            torch.tensor(float(lagrange_multiplier_lr), device=device),
        )

    def _set_in_keys(self):
        super()._set_in_keys()
        # The parent constructor calls this before the cost critic exists;
        # __init__ calls it again once it does.
        if not hasattr(self, "cost_critic_network"):
            return
        keys = list(self._in_keys)
        _maybe_add_or_extend_key(keys, self.cost_critic_network.in_keys)
        _maybe_add_or_extend_key(keys, self.tensor_keys.advantage)
        _maybe_add_or_extend_key(keys, self.tensor_keys.value_target)
        _maybe_add_or_extend_key(keys, self.tensor_keys.cost_advantage)
        _maybe_add_or_extend_key(keys, self.tensor_keys.cost_value_target)
        if self.clip_value:
            _maybe_add_or_extend_key(keys, self.tensor_keys.value)
            _maybe_add_or_extend_key(keys, self.tensor_keys.cost_value)
        self._in_keys = list(set(keys))

    @property
    def out_keys(self):
        if self._out_keys is None:
            keys = list(super().out_keys)
            keys.extend(["loss_cost_critic", "lagrange_multiplier"])
            self._out_keys = keys
        return self._out_keys

    @out_keys.setter
    def out_keys(self, values):
        self._out_keys = values

    def _get_required_advantage(self, tensordict: TensorDictBase, key: NestedKey):
        """Returns the advantage stored under ``key``, normalized if requested, or raises if it is missing."""
        advantage = tensordict.get(key, None)
        if advantage is None:
            raise KeyError(
                f"{type(self).__name__} expects {key!r} in the input tensordict. "
                "Compute the reward and cost advantages first, for instance with "
                "two GAE modules (see the class docstring)."
            )
        if self.normalize_cost_and_reward_advantages and advantage.numel() > 1:
            advantage = self._standardize_advantage(advantage, tensordict)
        return advantage

    def loss_cost_critic(self, tensordict: TensorDictBase) -> torch.Tensor:
        """Returns the unreduced distance between the cost critic estimate and the cost value target."""
        cost_value_target = tensordict.get(self.tensor_keys.cost_value_target, None)
        if cost_value_target is None:
            raise KeyError(
                f"{type(self).__name__} expects {self.tensor_keys.cost_value_target!r} "
                "in the input tensordict, as written by the cost GAE module."
            )
        if self.separate_losses:
            tensordict = tensordict.detach()
        old_cost_value = None
        if self.clip_value:
            old_cost_value = tensordict.get(self.tensor_keys.cost_value, None)
            if old_cost_value is None:
                raise KeyError(
                    f"clip_value is set, but {self.tensor_keys.cost_value!r} is not "
                    "in the input tensordict. The cost GAE module writes it."
                )
        if self.functional:
            with self.cost_critic_network_params.to_module(
                self.cost_critic_network, preserve_module_state=False
            ):
                cost_value = self.cost_critic_network(tensordict).get(
                    self.tensor_keys.cost_value
                )
        else:
            cost_value = self.cost_critic_network(tensordict).get(
                self.tensor_keys.cost_value
            )
        cost_value_target = cost_value_target.to(cost_value.dtype)
        loss = distance_loss(
            cost_value_target, cost_value, loss_function=self.loss_critic_type
        )
        if old_cost_value is not None:
            loss, _ = _clip_value_loss(
                old_cost_value,
                cost_value,
                self.clip_value,
                cost_value_target,
                loss,
                self.loss_critic_type,
            )
        if self.critic_coeff is not None:
            loss = self.critic_coeff * loss
        return loss

    @dispatch
    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        tensordict = tensordict.clone(False)
        reward_advantage = self._get_required_advantage(
            tensordict, self.tensor_keys.advantage
        )
        cost_advantage = self._get_required_advantage(
            tensordict, self.tensor_keys.cost_advantage
        ).to(reward_advantage.dtype)
        penalty = self.lagrange_multiplier.detach()
        combined_advantage = (reward_advantage - penalty * cost_advantage) / (
            1 + penalty
        )
        tensordict.set(self.tensor_keys.advantage, combined_advantage)
        td_out = super().forward(tensordict)
        td_out.set(
            "loss_cost_critic",
            self._reduce_loss(self.loss_cost_critic(tensordict), tensordict).squeeze(
                -1
            ),
        )
        td_out.set("lagrange_multiplier", penalty.clone())
        return td_out

    @torch.no_grad()
    def update_lagrange_multiplier(self, episode_cost: torch.Tensor) -> torch.Tensor:
        """Moves the multiplier toward satisfying the cost limit, in place, and returns its new value.

        Args:
            episode_cost (torch.Tensor): the total costs of the episodes
                finished in the latest batch. Their mean estimates :math:`J_c`.
                If it is empty (no episode finished), the multiplier is left
                unchanged.
        """
        # The costs come from the caller, so they are moved to the buffer.
        episode_cost = episode_cost.to(self.lagrange_multiplier)
        if episode_cost.numel():
            constraint_violation = episode_cost.mean() - self.cost_limit
            updated = self.lagrange_multiplier + (
                self.lagrange_multiplier_lr * constraint_violation
            )
            self.lagrange_multiplier.copy_(updated.clamp_min(0.0))
        return self.lagrange_multiplier.clone()
