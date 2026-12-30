# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import torch
from tensordict import NestedKey, TensorDictBase, unravel_key
from tensordict.nn import (
    TensorDictModule,
    TensorDictModuleBase,
    TensorDictModuleWrapper,
)
from tensordict.utils import expand_as_right, expand_right
from torch import nn

from torchrl.data.tensor_specs import Composite, TensorSpec
from torchrl.envs.utils import exploration_type, ExplorationType, set_exploration_type
from torchrl.modules.tensordict_module.common import _forward_hook_safe_action

if TYPE_CHECKING:
    from torchrl.envs import EnvBase

__all__ = [
    "EGreedyWrapper",
    "EGreedyModule",
    "InterventionModule",
    "DAggerIntervener",
    "AdditiveGaussianModule",
    "OrnsteinUhlenbeckProcessModule",
    "OrnsteinUhlenbeckProcessWrapper",
    "set_exploration_modules_spec_from_env",
]


class EGreedyModule(TensorDictModuleBase):
    """Epsilon-Greedy exploration module.

    This module randomly updates the action(s) in a tensordict given an epsilon greedy exploration strategy.
    At each call, random draws (one per action) are executed given a certain probability threshold. If successful,
    the corresponding actions are being replaced by random samples drawn from the action spec provided.
    Others are left unchanged.

    Args:
        spec (TensorSpec): the spec used for sampling actions.
        eps_init (scalar, optional): initial epsilon value.
            default: 1.0
        eps_end (scalar, optional): final epsilon value.
            default: 0.1
        annealing_num_steps (int, optional): number of steps it will take for epsilon to reach
            the ``eps_end`` value. Defaults to `1000`.

    Keyword Args:
        action_key (NestedKey, optional): the key where the action can be found in the input tensordict.
            Default is ``"action"``.
        action_mask_key (NestedKey, optional): the key where the action mask can be found in the input tensordict.
            Default is ``None`` (corresponding to no mask).
        device (torch.device, optional): the device of the exploration module.

    .. note::
        It is crucial to incorporate a call to :meth:`step` in the training loop
        to update the exploration factor.
        Since it is not easy to capture this omission no warning or exception
        will be raised if this is omitted!

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict
        >>> from tensordict.nn import TensorDictSequential
        >>> from torchrl.modules import EGreedyModule, Actor
        >>> from torchrl.data import Bounded
        >>> torch.manual_seed(0)
        >>> spec = Bounded(-1, 1, torch.Size([4]))
        >>> module = torch.nn.Linear(4, 4, bias=False)
        >>> policy = Actor(spec=spec, module=module)
        >>> explorative_policy = TensorDictSequential(policy,  EGreedyModule(eps_init=0.2))
        >>> td = TensorDict({"observation": torch.zeros(10, 4)}, batch_size=[10])
        >>> print(explorative_policy(td).get("action"))
        tensor([[ 0.0000,  0.0000,  0.0000,  0.0000],
                [ 0.0000,  0.0000,  0.0000,  0.0000],
                [ 0.9055, -0.9277, -0.6295, -0.2532],
                [ 0.0000,  0.0000,  0.0000,  0.0000],
                [ 0.0000,  0.0000,  0.0000,  0.0000],
                [ 0.0000,  0.0000,  0.0000,  0.0000],
                [ 0.0000,  0.0000,  0.0000,  0.0000],
                [ 0.0000,  0.0000,  0.0000,  0.0000],
                [ 0.0000,  0.0000,  0.0000,  0.0000],
                [ 0.0000,  0.0000,  0.0000,  0.0000]], grad_fn=<AddBackward0>)

    """

    def __init__(
        self,
        spec: TensorSpec,
        eps_init: float = 1.0,
        eps_end: float = 0.1,
        annealing_num_steps: int = 1000,
        *,
        action_key: NestedKey | None = "action",
        action_mask_key: NestedKey | None = None,
        device: torch.device | None = None,
    ):
        if not isinstance(eps_init, float):
            warnings.warn("eps_init should be a float.")
        if eps_end > eps_init:
            raise RuntimeError("eps should decrease over time or be constant")
        self.action_key = action_key
        self.action_mask_key = action_mask_key
        in_keys = [self.action_key]
        if self.action_mask_key is not None:
            in_keys.append(self.action_mask_key)
        self.in_keys = in_keys
        self.out_keys = [self.action_key]

        super().__init__()

        self.register_buffer("eps_init", torch.as_tensor(eps_init, device=device))
        self.register_buffer("eps_end", torch.as_tensor(eps_end, device=device))
        self.annealing_num_steps = annealing_num_steps
        self.register_buffer(
            "eps", torch.as_tensor(eps_init, dtype=torch.float32, device=device)
        )

        if spec is not None:
            if not isinstance(spec, Composite) and len(self.out_keys) >= 1:
                spec = Composite({action_key: spec}, shape=spec.shape[:-1])
            if device is not None:
                spec = spec.to(device)
        self._spec = spec

    @property
    def spec(self):
        return self._spec

    def step(self, frames: int = 1) -> None:
        """A step of epsilon decay.

        After `self.annealing_num_steps` calls to this method, calls result in no-op.

        Args:
            frames (int, optional): number of frames since last step. Defaults to ``1``.

        """
        for _ in range(frames):
            self.eps.data.copy_(
                torch.maximum(
                    self.eps_end,
                    (
                        self.eps
                        - (self.eps_init - self.eps_end) / self.annealing_num_steps
                    ),
                )
            )

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        expl = exploration_type()
        if expl in (ExplorationType.RANDOM, None):
            if isinstance(self.action_key, tuple) and len(self.action_key) > 1:
                action_tensordict = tensordict.get(self.action_key[:-1])
                action_key = self.action_key[-1]
            else:
                action_tensordict = tensordict
                action_key = self.action_key

            action = action_tensordict.get(action_key)
            eps = self.eps
            device = eps.device
            action_device = action.device
            if action_device is not None and action_device != device:
                raise RuntimeError(
                    f"Expected action and e-greedy module to be on the same device, but got {action.device=} and e-greedy device={device}."
                )
            cond = torch.rand(action_tensordict.shape, device=device) < eps
            # cond = torch.zeros(action_tensordict.shape, device=out.device, dtype=torch.bool).bernoulli_(eps)
            cond = expand_as_right(cond, action)
            spec = self.spec
            if spec is not None:
                if isinstance(spec, Composite):
                    spec = spec[self.action_key]
                # In batched envs if the spec is passed unbatched, the rand() will not
                # cover all batched dims
                batch_shape = action.shape[: action.ndim - spec.ndim]
                if spec.ndim and action.shape[-spec.ndim :] != spec.shape:
                    raise ValueError(
                        "Action spec shape does not match the action shape"
                    )
                if self.action_mask_key is not None:
                    action_mask = tensordict.get(self.action_mask_key, None)
                    if action_mask is None:
                        raise KeyError(
                            f"Action mask key {self.action_mask_key} not found in {tensordict}."
                        )
                    if batch_shape:
                        spec = spec.expand(action.shape)
                        batch_shape = ()
                    spec.update_mask(action_mask)
                r = spec.rand(batch_shape)
                if r.device != device:
                    r = r.to(device)
                action = torch.where(cond, r, action)
            else:
                raise RuntimeError("spec must be provided to the exploration wrapper.")
            action_tensordict.set(action_key, action)
        return tensordict


class InterventionModule(TensorDictModuleBase):
    """Lets a person or a script take over from the policy, as in HIL-SERL.

    Put it after the policy in a :class:`~tensordict.nn.TensorDictSequential`.
    At each step the intervener proposes an action and a take-over flag; where
    the flag is set, its action replaces the policy's. The policy's action and
    the flag are saved too, so intervened steps can be routed to a demo buffer.
    Like :class:`~torchrl.modules.EGreedyModule`, it only acts when the
    exploration type is ``RANDOM`` or unset; otherwise the intervener is not
    called.

    Reference: Luo et al., "Precise and Dexterous Robotic Manipulation via
    Human-in-the-Loop Reinforcement Learning", https://arxiv.org/abs/2410.21845.

    .. note::
        The saved action is the executed one, so this module suits off-policy
        losses.

    Args:
        intervener (TensorDictModuleBase): reads the policy's input and writes
            the proposed action and the take-over flag.

    Keyword Args:
        action_key (NestedKey, optional): the policy's action, replaced by the
            executed one. Defaults to ``"action"``.
        policy_action_key (NestedKey, optional): where the policy's action is
            saved. Defaults to ``"policy_action"``.
        intervention_key (NestedKey, optional): where the take-over flag is
            saved, with a trailing dimension of 1. Defaults to
            ``"intervention"``.
        intervener_action_key (NestedKey, optional): the intervener's action.
            Defaults to ``("intervener", "action")``.
        intervener_active_key (NestedKey, optional): the intervener's take-over
            flag, one value per element of the batch of the tensordict holding
            the action (for example one per agent). Defaults to
            ``("intervener", "active")``.
        spec (TensorSpec, optional): if given, the intervener's action is
            projected onto it; a :class:`~torchrl.data.Composite` is indexed
            with ``action_key``. Defaults to ``None``.

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict
        >>> from tensordict.nn import TensorDictModule, TensorDictSequential
        >>> from torchrl.envs.utils import ExplorationType, set_exploration_type
        >>> from torchrl.modules import InterventionModule
        >>> actor = TensorDictModule(torch.nn.Linear(3, 2), in_keys=["observation"], out_keys=["action"])
        >>> takeover = TensorDictModule(
        ...     lambda obs: (torch.zeros(*obs.shape[:-1], 2), obs[..., 0] > 0),
        ...     in_keys=["observation"],
        ...     out_keys=[("intervener", "action"), ("intervener", "active")],
        ... )
        >>> policy = TensorDictSequential(actor, InterventionModule(takeover))
        >>> td = TensorDict(observation=torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]), batch_size=[2])
        >>> with set_exploration_type(ExplorationType.RANDOM):
        ...     out = policy(td)
        >>> out["intervention"].squeeze(-1).tolist()
        [True, False]
        >>> out["action"][0].tolist()
        [0.0, 0.0]
    """

    def __init__(
        self,
        intervener: TensorDictModuleBase,
        *,
        action_key: NestedKey = "action",
        policy_action_key: NestedKey = "policy_action",
        intervention_key: NestedKey = "intervention",
        intervener_action_key: NestedKey = ("intervener", "action"),
        intervener_active_key: NestedKey = ("intervener", "active"),
        spec: TensorSpec | None = None,
    ) -> None:
        super().__init__()
        self.intervener = intervener
        self.action_key = unravel_key(action_key)
        self.policy_action_key = unravel_key(policy_action_key)
        self.intervention_key = unravel_key(intervention_key)
        self.intervener_action_key = unravel_key(intervener_action_key)
        self.intervener_active_key = unravel_key(intervener_active_key)
        if isinstance(spec, Composite):
            spec = spec[self.action_key]
        self.spec = spec
        intervener_out = [unravel_key(key) for key in intervener.out_keys]
        for key in (self.intervener_action_key, self.intervener_active_key):
            if key not in intervener_out:
                raise ValueError(
                    f"The intervener must write {key!r}; its out_keys are "
                    f"{intervener_out}."
                )
        in_keys = [self.action_key]
        for key in intervener.in_keys:
            key = unravel_key(key)
            if key not in in_keys:
                in_keys.append(key)
        self.in_keys = in_keys
        self.out_keys = [self.action_key, self.policy_action_key, self.intervention_key]

    def _action_holder(self, tensordict: TensorDictBase) -> TensorDictBase:
        """The tensordict holding the action, whose batch size is the batch of actions."""
        if isinstance(self.action_key, tuple):
            return tensordict.get(self.action_key[:-1])
        return tensordict

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        policy_action = tensordict.get(self.action_key)
        action_batch_shape = policy_action.shape[
            : self._action_holder(tensordict).batch_dims
        ]
        if exploration_type() not in (ExplorationType.RANDOM, None):
            tensordict.set(self.policy_action_key, policy_action.clone())
            tensordict.set(
                self.intervention_key,
                torch.zeros(
                    (*action_batch_shape, 1),
                    dtype=torch.bool,
                    device=policy_action.device,
                ),
            )
            return tensordict
        tensordict = self.intervener(tensordict)
        active = tensordict.get(self.intervener_active_key)
        active = active.to(device=policy_action.device, dtype=torch.bool).reshape(
            action_batch_shape
        )
        intervener_action = tensordict.get(self.intervener_action_key)
        if self.spec is not None:
            intervener_action = self.spec.project(intervener_action)
        intervener_action = intervener_action.to(
            device=policy_action.device, dtype=policy_action.dtype
        )
        action = torch.where(
            expand_as_right(active, policy_action), intervener_action, policy_action
        )
        tensordict.set(self.policy_action_key, policy_action)
        tensordict.set(self.action_key, action)
        tensordict.set(self.intervention_key, active.unsqueeze(-1))
        return tensordict


class DAggerIntervener(TensorDictModuleBase):
    """Lets an expert take over with probability ``beta``, as in DAgger.

    Use it as the intervener of an :class:`~torchrl.modules.InterventionModule`.
    At each step the expert's action is written to ``intervener_action_key``
    and the take-over flag is drawn with probability ``beta``, independently
    for each element of the batch. The expert's action is written whether or
    not it takes over, so it can label every state the policy visits.
    ``beta`` goes linearly from ``beta_init`` to ``beta_end`` over
    ``annealing_rounds`` rounds, one :meth:`step` at the end of each.

    Reference: Ross et al., "A Reduction of Imitation Learning and Structured
    Prediction to No-Regret Online Learning", https://arxiv.org/abs/1011.0686.

    .. note::
        Call :meth:`step` once per completed round of data collection,
        otherwise ``beta`` stays at ``beta_init``. ``beta`` is a buffer: when
        the workers of a collector hold their own copy of the policy, follow
        :meth:`step` with the collector's ``update_policy_weights_()``.

    Args:
        expert (TensorDictModuleBase): reads the policy's input and writes its
            action at ``action_key``. Its other outputs are discarded. It is
            called with the ``DETERMINISTIC`` exploration type, so the labels
            of a stochastic expert are not samples.

    Keyword Args:
        beta_init (scalar, optional): initial probability that the expert takes
            over. Defaults to ``1.0``.
        beta_end (scalar, optional): final probability that the expert takes
            over. Defaults to ``0.0``.
        annealing_rounds (int): number of rounds it takes ``beta`` to reach
            ``beta_end``. Must be at least 1.
        action_key (NestedKey, optional): where the expert writes its action.
            The policy's action at that key is left untouched. Defaults to
            ``"action"``.
        intervener_action_key (NestedKey, optional): where the expert's action
            is saved. Defaults to ``("intervener", "action")``.
        intervener_active_key (NestedKey, optional): where the take-over flag
            is saved, one value per element of the batch of the tensordict
            holding the action. Defaults to ``("intervener", "active")``.

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict
        >>> from tensordict.nn import TensorDictModule, TensorDictSequential
        >>> from torchrl.envs.utils import ExplorationType, set_exploration_type
        >>> from torchrl.modules import DAggerIntervener, InterventionModule
        >>> actor = TensorDictModule(torch.nn.Linear(3, 2), in_keys=["observation"], out_keys=["action"])
        >>> expert = TensorDictModule(lambda obs: obs[..., :2], in_keys=["observation"], out_keys=["action"])
        >>> intervener = DAggerIntervener(expert, annealing_rounds=2)
        >>> policy = TensorDictSequential(actor, InterventionModule(intervener))
        >>> td = TensorDict(observation=torch.ones(4, 3), batch_size=[4])
        >>> with set_exploration_type(ExplorationType.RANDOM):
        ...     out = policy(td)
        >>> out["intervention"].squeeze(-1).tolist()
        [True, True, True, True]
        >>> torch.equal(out["intervener", "action"], out["action"])
        True
        >>> intervener.step()
        >>> intervener.beta
        tensor(0.5000)
    """

    def __init__(
        self,
        expert: TensorDictModuleBase,
        *,
        beta_init: float = 1.0,
        beta_end: float = 0.0,
        annealing_rounds: int,
        action_key: NestedKey = "action",
        intervener_action_key: NestedKey = ("intervener", "action"),
        intervener_active_key: NestedKey = ("intervener", "active"),
    ) -> None:
        if not 0.0 <= beta_end <= beta_init <= 1.0:
            raise ValueError(
                "beta must stay in [0, 1] and decrease over time or be constant, "
                f"got beta_init={beta_init} and beta_end={beta_end}."
            )
        if annealing_rounds < 1:
            raise ValueError(
                f"annealing_rounds must be at least 1, got {annealing_rounds}."
            )
        super().__init__()
        self.expert = expert
        self.action_key = unravel_key(action_key)
        expert_out = [unravel_key(key) for key in expert.out_keys]
        if self.action_key not in expert_out:
            raise ValueError(
                f"The expert must write {self.action_key!r}; its out_keys are "
                f"{expert_out}."
            )
        self.intervener_action_key = unravel_key(intervener_action_key)
        self.intervener_active_key = unravel_key(intervener_active_key)
        self.annealing_rounds = annealing_rounds
        self.in_keys = list(expert.in_keys)
        self.out_keys = [self.intervener_action_key, self.intervener_active_key]
        self.register_buffer("beta_init", torch.as_tensor(beta_init))
        self.register_buffer("beta_end", torch.as_tensor(beta_end))
        self.register_buffer(
            "beta", torch.as_tensor(beta_init, dtype=torch.float32).clone()
        )

    def step(self, rounds: int = 1) -> None:
        """Decays beta at the end of a round.

        Once ``beta`` has reached ``beta_end``, calls result in no-op.

        Args:
            rounds (int, optional): number of completed rounds. Defaults to ``1``.

        """
        for _ in range(rounds):
            self.beta.data.copy_(
                torch.maximum(
                    self.beta_end,
                    self.beta
                    - (self.beta_init - self.beta_end) / self.annealing_rounds,
                )
            )

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        # the expert works on a shallow copy so the policy's action is kept
        with set_exploration_type(ExplorationType.DETERMINISTIC):
            labeled = self.expert(tensordict.copy())
        if isinstance(self.action_key, tuple):
            batch_size = labeled.get(self.action_key[:-1]).batch_size
        else:
            batch_size = labeled.batch_size
        active = torch.rand(batch_size, device=self.beta.device) < self.beta
        tensordict.set(self.intervener_action_key, labeled.get(self.action_key))
        tensordict.set(self.intervener_active_key, active)
        return tensordict


class EGreedyWrapper(TensorDictModuleWrapper):
    """[Deprecated] Epsilon-Greedy PO wrapper."""

    def __init__(
        self,
        policy: TensorDictModule,
        *,
        eps_init: float = 1.0,
        eps_end: float = 0.1,
        annealing_num_steps: int = 1000,
        action_key: NestedKey | None = "action",
        action_mask_key: NestedKey | None = None,
        spec: TensorSpec | None = None,
    ):
        raise RuntimeError(
            "This class has been deprecated in favor of torchrl.modules.EGreedyModule."
        )


class AdditiveGaussianWrapper(TensorDictModuleWrapper):
    """[Deprecated] Additive Gaussian PO wrapper."""

    def __init__(
        self,
        policy: TensorDictModule,
        *,
        sigma_init: float = 1.0,
        sigma_end: float = 0.1,
        annealing_num_steps: int = 1000,
        mean: float = 0.0,
        std: float = 1.0,
        action_key: NestedKey | None = "action",
        spec: TensorSpec | None = None,
        safe: bool | None = True,
        device: torch.device | None = None,
    ):
        raise RuntimeError(
            "This module has been removed from TorchRL. Please use torchrl.modules.AdditiveGaussianModule instead."
        )


class AdditiveGaussianModule(TensorDictModuleBase):
    """Additive Gaussian PO module.

    Args:
        spec (TensorSpec, optional): the spec used for sampling actions. The sampled
            action will be projected onto the valid action space once explored.
            Can be ``None`` for delayed initialization, in which case the spec
            must be set via the :attr:`spec` property setter before calling
            :meth:`forward`.
            default: None
        sigma_init (scalar, optional): initial epsilon value.
            default: 1.0
        sigma_end (scalar, optional): final epsilon value.
            default: 0.1
        annealing_num_steps (int, optional): number of steps it will take for
            sigma to reach the :obj:`sigma_end` value.
            default: 1000
        mean (:obj:`float`, optional): mean of each output element's normal distribution.
            default: 0.0
        std (:obj:`float`, optional): standard deviation of each output element's normal distribution.
            default: 1.0

    Keyword Args:
        action_key (NestedKey, optional): if the policy module has more than one output key,
            its output spec will be of type Composite. One needs to know where to
            find the action spec.
            default: "action"
        safe (bool): if ``True``, actions that are out of bounds given the action specs will be projected in the space
            given the :obj:`TensorSpec.project` heuristic.
            default: False
        device (torch.device, optional): the device where the buffers have to be stored.

    .. note::
        It is
        crucial to incorporate a call to :meth:`step` in the training loop
        to update the exploration factor.
        Since it is not easy to capture this omission no warning or exception
        will be raised if this is omitted!


    """

    def __init__(
        self,
        spec: TensorSpec | None = None,
        sigma_init: float = 1.0,
        sigma_end: float = 0.1,
        annealing_num_steps: int = 1000,
        mean: float = 0.0,
        std: float = 1.0,
        *,
        action_key: NestedKey | None = "action",
        # safe is already implemented because we project in the noise addition
        safe: bool = False,
        device: torch.device | None = None,
    ):
        if not isinstance(sigma_init, float):
            warnings.warn("eps_init should be a float.")
        if sigma_end > sigma_init:
            raise RuntimeError("sigma should decrease over time or be constant")
        self.action_key = action_key
        self.in_keys = [self.action_key]
        self.out_keys = [self.action_key]

        super().__init__()

        self.register_buffer("sigma_init", torch.tensor(sigma_init, device=device))
        self.register_buffer("sigma_end", torch.tensor(sigma_end, device=device))
        self.annealing_num_steps = annealing_num_steps
        self.register_buffer("mean", torch.tensor(mean, device=device))
        self.register_buffer("std", torch.tensor(std, device=device))
        self.register_buffer(
            "sigma", torch.tensor(sigma_init, dtype=torch.float32, device=device)
        )

        # spec can be None for delayed initialization. In this case, it must be
        # set via the spec property before forward() is called.
        if (
            spec is not None
            and not isinstance(spec, Composite)
            and len(self.out_keys) >= 1
        ):
            spec = Composite({action_key: spec}, shape=spec.shape[:-1])
        self._spec = spec
        self.safe = safe
        if self.safe:
            self.register_forward_hook(_forward_hook_safe_action)

    @property
    def spec(self):
        return self._spec

    @spec.setter
    def spec(self, value: TensorSpec) -> None:
        if not isinstance(value, Composite) and len(self.out_keys) >= 1:
            value = Composite({self.action_key: value}, shape=value.shape[:-1])
        self._spec = value

    def step(self, frames: int = 1) -> None:
        """A step of sigma decay.

        After `self.annealing_num_steps` calls to this method, calls result in no-op.

        Args:
            frames (int): number of frames since last step. Defaults to ``1``.

        """
        for _ in range(frames):
            self.sigma.data.copy_(
                torch.maximum(
                    self.sigma_end,
                    (
                        self.sigma
                        - (self.sigma_init - self.sigma_end) / self.annealing_num_steps
                    ),
                )
            )

    def _add_noise(self, action: torch.Tensor) -> torch.Tensor:
        if self._spec is None:
            raise RuntimeError(
                "spec has not been set. Pass spec at construction time or set it via "
                "the `spec` property before calling forward()."
            )
        sigma = self.sigma
        mean = self.mean.expand(action.shape)
        std = self.std.expand(action.shape)
        if not mean.dtype.is_floating_point:
            mean = mean.to(torch.get_default_dtype())
        if not std.dtype.is_floating_point:
            std = std.to(torch.get_default_dtype())
        noise = torch.normal(mean=mean, std=std)
        if noise.device != action.device:
            noise = noise.to(action.device)
        action = action + noise * sigma
        spec = self.spec[self.action_key]
        action = spec.project(action)
        return action

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        if exploration_type() is ExplorationType.RANDOM or exploration_type() is None:
            out = tensordict.get(self.action_key)
            out = self._add_noise(out)
            tensordict.set(self.action_key, out)
        return tensordict


class OrnsteinUhlenbeckProcessWrapper(TensorDictModuleWrapper):
    """[Deprecated] Ornstein-Uhlenbeck exploration policy wrapper."""

    def __init__(
        self,
        policy: TensorDictModule,
        *,
        eps_init: float = 1.0,
        eps_end: float = 0.1,
        annealing_num_steps: int = 1000,
        theta: float = 0.15,
        mu: float = 0.0,
        sigma: float = 0.2,
        dt: float = 1e-2,
        x0: torch.Tensor | np.ndarray | None = None,
        sigma_min: float | None = None,
        n_steps_annealing: int = 1000,
        action_key: NestedKey | None = "action",
        is_init_key: NestedKey | None = "is_init",
        spec: TensorSpec = None,
        safe: bool = True,
        key: NestedKey | None = None,
        device: torch.device | None = None,
    ):
        raise RuntimeError(
            "OrnsteinUhlenbeckProcessWrapper has been removed. Please use torchrl.modules.OrnsteinUhlenbeckProcessModule instead."
        )


class OrnsteinUhlenbeckProcessModule(TensorDictModuleBase):
    r"""Ornstein-Uhlenbeck exploration policy module.

    Presented in "CONTINUOUS CONTROL WITH DEEP REINFORCEMENT LEARNING", https://arxiv.org/pdf/1509.02971.pdf.

    The OU exploration is to be used with continuous control policies and introduces a auto-correlated exploration
    noise. This enables a sort of 'structured' exploration.

    Noise equation:

    .. math::
        noise_t = noise_{t-1} + \theta * (mu - noise_{t-1}) * dt + \sigma_t * \sqrt{dt} * W

    Sigma equation:

    .. math::
        \sigma_t = max(\sigma^{min, (-(\sigma_{t-1} - \sigma^{min}) / (n^{\text{steps annealing}}) * n^{\text{steps}} + \sigma))

    To keep track of the steps and noise from sample to sample, an :obj:`"ou_prev_noise{id}"` and :obj:`"ou_steps{id}"` keys
    will be written in the input/output tensordict. It is expected that the tensordict will be zeroed at reset,
    indicating that a new trajectory is being collected. If not, and is the same tensordict is used for consecutive
    trajectories, the step count will keep on increasing across rollouts. Note that the collector classes take care of
    zeroing the tensordict at reset time.

    .. note::
        It is
        crucial to incorporate a call to :meth:`step` in the training loop
        to update the exploration factor.
        Since it is not easy to capture this omission no warning or exception
        will be raised if this is omitted!

    Args:
        spec (TensorSpec): the spec used for sampling actions. The sampled
            action will be projected onto the valid action space once explored.
        eps_init (scalar): initial epsilon value, determining the amount of noise to be added.
            default: 1.0
        eps_end (scalar): final epsilon value, determining the amount of noise to be added.
            default: 0.1
        annealing_num_steps (int): number of steps it will take for epsilon to reach the eps_end value.
            default: 1000
        theta (scalar): theta factor in the noise equation
            default: 0.15
        mu (scalar): OU average (mu in the noise equation).
            default: 0.0
        sigma (scalar): sigma value in the sigma equation.
            default: 0.2
        dt (scalar): dt in the noise equation.
            default: 0.01
        x0 (Tensor, ndarray, optional): initial value of the process.
            default: 0.0
        sigma_min (number, optional): sigma_min in the sigma equation.
            default: None
        n_steps_annealing (int): number of steps for the sigma annealing.
            default: 1000

    Keyword Args:
        action_key (NestedKey, optional): key of the action to be modified.
            default: "action"
        is_init_key (NestedKey, optional): key where to find the is_init flag used to reset the noise steps.
            default: "is_init"
        safe (boolean, optional): if False, the TensorSpec can be None. If it
            is set to False but the spec is passed, the projection will still
            happen.
            Default is True.
        device (torch.device, optional): the device where the buffers have to be stored.

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict
        >>> from tensordict.nn import TensorDictSequential
        >>> from torchrl.data import Bounded
        >>> from torchrl.modules import OrnsteinUhlenbeckProcessModule, Actor
        >>> torch.manual_seed(0)
        >>> spec = Bounded(-1, 1, torch.Size([4]))
        >>> module = torch.nn.Linear(4, 4, bias=False)
        >>> policy = Actor(module=module, spec=spec)
        >>> ou = OrnsteinUhlenbeckProcessModule(spec=spec)
        >>> explorative_policy = TensorDictSequential(policy, ou)
        >>> td = TensorDict({"observation": torch.zeros(10, 4)}, batch_size=[10])
        >>> print(explorative_policy(td))
        TensorDict(
            fields={
                _ou_prev_noise: Tensor(shape=torch.Size([10, 4]), device=cpu, dtype=torch.float32, is_shared=False),
                _ou_steps: Tensor(shape=torch.Size([10]), device=cpu, dtype=torch.int64, is_shared=False),
                action: Tensor(shape=torch.Size([10, 4]), device=cpu, dtype=torch.float32, is_shared=False),
                observation: Tensor(shape=torch.Size([10, 4]), device=cpu, dtype=torch.float32, is_shared=False)},
            batch_size=torch.Size([10]),
            device=None,
            is_shared=False)
    """

    def __init__(
        self,
        spec: TensorSpec,
        eps_init: float = 1.0,
        eps_end: float = 0.1,
        annealing_num_steps: int = 1000,
        theta: float = 0.15,
        mu: float = 0.0,
        sigma: float = 0.2,
        dt: float = 1e-2,
        x0: torch.Tensor | np.ndarray | None = None,
        sigma_min: float | None = None,
        n_steps_annealing: int = 1000,
        *,
        action_key: NestedKey = "action",
        is_init_key: NestedKey = "is_init",
        safe: bool = True,
        device: torch.device | None = None,
    ):
        super().__init__()

        self.ou = _OrnsteinUhlenbeckProcess(
            theta=theta,
            mu=mu,
            sigma=sigma,
            dt=dt,
            x0=x0,
            sigma_min=sigma_min,
            n_steps_annealing=n_steps_annealing,
            key=action_key,
            device=device,
        )

        self.register_buffer("eps_init", torch.tensor(eps_init, device=device))
        self.register_buffer("eps_end", torch.tensor(eps_end, device=device))
        if self.eps_end > self.eps_init:
            raise ValueError(
                "eps should decrease over time or be constant, "
                f"got eps_init={eps_init} and eps_end={eps_end}"
            )
        self.annealing_num_steps = annealing_num_steps
        self.register_buffer(
            "eps", torch.tensor(eps_init, dtype=torch.float32, device=device)
        )

        self.in_keys = [self.ou.key]
        self.out_keys = [self.ou.key] + self.ou.out_keys
        self.is_init_key = is_init_key
        noise_key = self.ou.noise_key
        steps_key = self.ou.steps_key

        if spec is not None:
            if not isinstance(spec, Composite) and len(self.out_keys) >= 1:
                spec = Composite({action_key: spec}, shape=spec.shape[:-1])
            self._spec = spec
        else:
            raise RuntimeError("spec cannot be None.")
        ou_specs = {
            noise_key: None,
            steps_key: None,
        }
        self._spec.update(ou_specs)
        if len(set(self.out_keys)) != len(self.out_keys):
            raise RuntimeError(f"Got multiple identical output keys: {self.out_keys}")
        self.safe = safe
        if self.safe:
            self.register_forward_hook(_forward_hook_safe_action)

    @property
    def spec(self):
        return self._spec

    def step(self, frames: int = 1) -> None:
        """Updates the eps noise factor.

        Args:
            frames (int): number of frames of the current batch (corresponding to the number of updates to be made).

        """
        for _ in range(frames):
            if self.annealing_num_steps > 0:
                self.eps.data.copy_(
                    torch.maximum(
                        self.eps_end,
                        (
                            self.eps
                            - (self.eps_init - self.eps_end) / self.annealing_num_steps
                        ),
                    )
                )
            else:
                raise ValueError(
                    f"{self.__class__.__name__}.step() called when "
                    f"self.annealing_num_steps={self.annealing_num_steps}. Expected a strictly positive "
                    f"number of frames."
                )

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        if exploration_type() == ExplorationType.RANDOM or exploration_type() is None:
            is_init = tensordict.get(self.is_init_key, None)
            if is_init is None:
                warnings.warn(
                    f"The tensordict passed to {self.__class__.__name__} appears to be "
                    f"missing the '{self.is_init_key}' entry. This entry is used to "
                    f"reset the noise at the beginning of a trajectory, without it "
                    f"the behavior of this exploration method is undefined. "
                    f"This is allowed for BC compatibility purposes but it will be deprecated soon! "
                    f"To create a '{self.is_init_key}' entry, simply append an torchrl.envs.InitTracker "
                    f"transform to your environment with `env = TransformedEnv(env, InitTracker())`."
                )
            tensordict = self.ou.add_sample(tensordict, self.eps, is_init=is_init)
        return tensordict


# Based on http://math.stackexchange.com/questions/1287634/implementing-ornstein-uhlenbeck-in-matlab
class _OrnsteinUhlenbeckProcess(nn.Module):
    def __init__(
        self,
        theta: float,
        mu: float = 0.0,
        sigma: float = 0.2,
        dt: float = 1e-2,
        x0: torch.Tensor | np.ndarray | None = None,
        sigma_min: float | None = None,
        n_steps_annealing: int = 1000,
        key: NestedKey | None = "action",
        is_init_key: NestedKey | None = "is_init",
        device: torch.device | None = None,
    ):
        super().__init__()
        self.register_buffer("_empty_tensor_device", torch.zeros(0, device=device))

        self.mu = mu
        self.sigma = sigma

        if sigma_min is not None:
            self.m = -float(sigma - sigma_min) / float(n_steps_annealing)
            self.c = sigma
            self.sigma_min = sigma_min
        else:
            self.m = 0.0
            self.c = sigma
            self.sigma_min = sigma

        self.theta = theta
        self.mu = mu
        self.dt = dt
        self.x0 = x0 if x0 is not None else 0.0
        self.key = key
        self.is_init_key = is_init_key
        self._noise_key = "_ou_prev_noise"
        self._steps_key = "_ou_steps"
        self.out_keys = [self.noise_key, self.steps_key]
        self._auto_buffer()

    def _auto_buffer(self):
        for key, item in list(self.__dict__.items()):
            if isinstance(item, torch.Tensor):
                delattr(self, key)
                self.register_buffer(key, item)

    @property
    def noise_key(self):
        return self._noise_key  # + str(id(self))

    @property
    def steps_key(self):
        return self._steps_key  # + str(id(self))

    def _make_noise_pair(
        self,
        action_tensordict: TensorDictBase,
        tensordict: TensorDictBase,
        is_init: torch.Tensor,
    ):
        device = tensordict.device
        if device is None:
            device = self._empty_tensor_device.device

        if self.steps_key not in tensordict.keys():
            noise = torch.zeros(tensordict.get(self.key).shape, device=device)
            steps = torch.zeros(
                action_tensordict.batch_size, dtype=torch.long, device=device
            )
            tensordict.set(self.noise_key, noise)
            tensordict.set(self.steps_key, steps)
        else:
            # We must clone for cudagraph, otherwise the same tensor may re-enter the compiled region
            noise = tensordict.get(self.noise_key).clone()
            steps = tensordict.get(self.steps_key).clone()
        if is_init is not None:
            noise = torch.masked_fill(noise, expand_right(is_init, noise.shape), 0)
            steps = torch.masked_fill(steps, expand_right(is_init, steps.shape), 0)
        return noise, steps

    def add_sample(
        self,
        tensordict: TensorDictBase,
        eps: float = 1.0,
        is_init: torch.Tensor | None = None,
    ) -> TensorDictBase:

        # Get the nested tensordict where the action lives
        if isinstance(self.key, tuple) and len(self.key) > 1:
            action_tensordict = tensordict.get(self.key[:-1])
        else:
            action_tensordict = tensordict

        if is_init is None:
            is_init = tensordict.get(self.is_init_key, None)
        if (
            is_init is not None
        ):  # is_init has the shape of done_spec, let's bring it to the action_tensordict shape
            if is_init.ndim > 1 and is_init.shape[-1] == 1:
                is_init = is_init.squeeze(-1)  # Squeeze dangling dim
            if (
                action_tensordict.ndim >= is_init.ndim
            ):  # if is_init has fewer dimensions than action_tensordict we expand it
                is_init = expand_right(is_init, action_tensordict.shape)
            else:
                is_init = is_init.sum(
                    tuple(range(action_tensordict.batch_dims, is_init.ndim)),
                    dtype=torch.bool,
                )  # otherwise we reduce it to that batch_size
            if is_init.shape != action_tensordict.shape:
                raise ValueError(
                    f"'{self.is_init_key}' shape not compatible with action tensordict shape, "
                    f"got {tensordict.get(self.is_init_key).shape} and {action_tensordict.shape}"
                )

        prev_noise, n_steps = self._make_noise_pair(
            action_tensordict, tensordict, is_init
        )

        prev_noise = prev_noise + self.x0
        noise = (
            prev_noise
            + self.theta * (self.mu - prev_noise) * self.dt
            + self.current_sigma(expand_as_right(n_steps, prev_noise))
            * np.sqrt(self.dt)
            * torch.randn_like(prev_noise)
        )
        tensordict.set(self.noise_key, noise - self.x0)
        tensordict.set(self.key, tensordict.get(self.key) + eps * noise)
        tensordict.set(self.steps_key, n_steps + 1)
        return tensordict

    def current_sigma(self, n_steps: torch.Tensor) -> torch.Tensor:
        sigma = (self.m * n_steps + self.c).clamp_min(self.sigma_min)
        return sigma


class RandomPolicy:
    """A random policy for data collectors.

    This is a wrapper around the action_spec.rand method.

    Args:
        action_spec: TensorSpec object describing the action specs. If ``None``,
            the spec is initialized lazily (e.g. by a collector from
            ``env.full_action_spec``). A ``RandomPolicy`` with no spec will
            raise if called before the spec is set.
        action_key: key at which the action is written. Defaults to ``"action"``.

    Examples:
        >>> from tensordict import TensorDict
        >>> from torchrl.data.tensor_specs import Bounded
        >>> action_spec = Bounded(-torch.ones(3), torch.ones(3))
        >>> actor = RandomPolicy(action_spec=action_spec)
        >>> td = actor(TensorDict()) # selects a random action in the cube [-1; 1]

        Lazy initialization — let the collector fill in the spec from the env:

        >>> from torchrl.collectors import Collector
        >>> collector = Collector(env, RandomPolicy(), ...)  # doctest: +SKIP
    """

    def __init__(
        self,
        action_spec: TensorSpec | None = None,
        action_key: NestedKey = "action",
    ):
        super().__init__()
        self.action_spec = action_spec.clone() if action_spec is not None else None
        self.action_key = action_key

    def set_action_spec_from_env(self, env: EnvBase) -> None:
        """Initialize ``action_spec`` from ``env.full_action_spec``.

        No-op if the spec is already set. Intended for lazy initialization by
        data collectors.
        """
        if self.action_spec is None:
            self.action_spec = env.full_action_spec.clone()

    def __call__(self, td: TensorDictBase) -> TensorDictBase:
        if self.action_spec is None:
            raise RuntimeError(
                "RandomPolicy.action_spec is not set. Either pass `action_spec` "
                "to the constructor, or let a collector initialize it by passing "
                "the policy alongside an environment (e.g. `Collector(env, "
                "RandomPolicy())`)."
            )
        if isinstance(self.action_spec, Composite):
            return td.update(self.action_spec.rand())
        else:
            return td.set(self.action_key, self.action_spec.rand())


def set_exploration_modules_spec_from_env(policy: nn.Module, env: EnvBase) -> None:
    """Sets exploration module specs from an environment action spec.

    This is intended for cases where exploration modules (e.g. AdditiveGaussianModule)
    are instantiated with ``spec=None`` and must be configured once the environment
    is known (e.g. inside a collector).
    """
    action_spec = (
        env.action_spec_unbatched
        if hasattr(env, "action_spec_unbatched")
        else env.action_spec
    )

    for submodule in policy.modules():
        if isinstance(submodule, AdditiveGaussianModule) and submodule._spec is None:
            submodule.spec = action_spec
