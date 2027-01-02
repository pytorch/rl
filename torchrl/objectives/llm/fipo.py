# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import math
from numbers import Real
from typing import Any, Literal

import torch
from tensordict import NestedKey, TensorDict, TensorDictBase
from tensordict.nn import TensorDictModuleBase
from torchrl.modules.distributions import LLMMaskedCategorical
from torchrl.objectives.llm.grpo import GRPOLoss, LLMLossOutput

__all__ = [
    "FIPOLoss",
    "FIPOLossOutput",
    "compute_discounted_future_kl",
    "compute_fipo_influence",
    "compute_fipo_token_kl",
]


def _validate_kl_mode(kl_mode):
    if kl_mode not in ("k1", "k2", "k3"):
        raise ValueError(f"kl_mode must be 'k1', 'k2' or 'k3', got {kl_mode!r}.")


def _validate_real(name, value):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not -math.inf < value < math.inf
    ):
        raise ValueError(f"{name} must be a finite real number, got {value!r}.")


def _validate_scan(gamma, decay_rate, chunk_size):
    _validate_real("decay_rate", decay_rate)
    if decay_rate <= 0:
        raise ValueError("decay_rate must be positive.")
    if gamma is not None:
        _validate_real("gamma", gamma)
        if not 0 <= gamma <= 1:
            raise ValueError("gamma must be in [0, 1].")
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size <= 0
    ):
        raise ValueError("chunk_size must be a positive integer.")


def _validate_fipo(
    *,
    decay_rate,
    gamma,
    alpha,
    kl_mode,
    clip_low,
    clip_high,
    safety_threshold,
    safety_min_weight,
    dual_clip,
    dual_clip_participation_mask,
    max_future_kl,
    chunk_size,
):
    _validate_scan(gamma, decay_rate, chunk_size)
    _validate_kl_mode(kl_mode)
    _validate_real("alpha", alpha)
    if alpha < 0:
        raise ValueError("alpha must be non-negative.")
    for name, bound in (("clip_low", clip_low), ("clip_high", clip_high)):
        if bound is not None:
            _validate_real(name, bound)
            if bound < 0:
                raise ValueError(f"{name} must be non-negative.")
    if clip_low is not None and clip_high is not None and clip_low > clip_high:
        raise ValueError("clip_low must not exceed clip_high.")
    if safety_threshold is not None:
        _validate_real("safety_threshold", safety_threshold)
        if safety_threshold <= 0:
            raise ValueError("safety_threshold must be positive.")
    _validate_real("safety_min_weight", safety_min_weight)
    if not 0 <= safety_min_weight <= 1:
        raise ValueError("safety_min_weight must be in [0, 1].")
    if dual_clip is not None:
        _validate_real("dual_clip", dual_clip)
        if dual_clip <= 1:
            raise ValueError("dual_clip must be greater than 1.")
    if (
        dual_clip_participation_mask is not True
        and dual_clip_participation_mask is not False
    ):
        raise ValueError("dual_clip_participation_mask must be True or False.")
    _validate_real("max_future_kl", max_future_kl)
    if max_future_kl <= 0:
        raise ValueError("max_future_kl must be positive.")


def compute_fipo_token_kl(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    kl_mode: Literal["k1", "k2", "k3"] = "k1",
) -> torch.Tensor:
    """Compute the token contributions to FIPO's discounted future KL.

    Args:
        log_probs (torch.Tensor): floating-point current policy log probabilities.
        old_log_probs (torch.Tensor): floating-point behavior log probabilities on the
            same tokens, with the same shape.
        kl_mode (Literal["k1", "k2", "k3"], optional): use the signed log-ratio
            ``d = log_probs - old_log_probs`` (``"k1"``, default), ``0.5 * d**2`` (``"k2"``), or
            ``expm1(-d) + d`` (``"k3"``), with the exponent bounded for safety.

    Returns:
        Per-token contributions in float64 if either input is float64,
        otherwise float32.

    Examples:
        >>> import torch
        >>> from torchrl.objectives.llm import compute_fipo_token_kl
        >>> old = torch.tensor([-1., -2.])
        >>> current = torch.tensor([-1.5, -1.])
        >>> compute_fipo_token_kl(current, old)
        tensor([-0.5000,  1.0000])
        >>> compute_fipo_token_kl(current, old, "k2")
        tensor([0.1250, 0.5000])
    """
    if not log_probs.is_floating_point() or not old_log_probs.is_floating_point():
        raise ValueError("log_probs and old_log_probs must be floating-point tensors.")
    if log_probs.shape != old_log_probs.shape:
        raise ValueError("log_probs and old_log_probs must have the same shape.")
    _validate_kl_mode(kl_mode)
    dtype = (
        torch.float64
        if torch.float64 in (log_probs.dtype, old_log_probs.dtype)
        else torch.float32
    )
    delta = log_probs.to(dtype) - old_log_probs.to(dtype)
    if kl_mode == "k1":
        return delta
    if kl_mode == "k2":
        return 0.5 * delta.square()
    neg_delta = (-delta).clamp_max(0.9 * math.log(torch.finfo(dtype).max))
    # Subtracting the linear term loses even the leading quadratic term
    # for very small log-ratios. Use the series through fourth order there.
    small = neg_delta.abs() < 1e-3
    x = torch.where(small, neg_delta, 0.0)
    series = x.square() * (0.5 + x * (1 / 6 + x / 24))
    return torch.where(small, series, neg_delta.expm1() - neg_delta)


def compute_discounted_future_kl(
    token_kl: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    gamma: float | None = None,
    decay_rate: float = 32.0,
    participation_mask: torch.Tensor | None = None,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Sum discounted KL from each token to the end of its sequence.

    Token ``j >= t`` contributes ``gamma ** (j - t) * token_kl[..., j]``
    at position ``t``. Masked gaps still count toward the discount distance.

    Args:
        token_kl (torch.Tensor): per-token contributions of shape ``(*batch, L)``.
        mask (torch.Tensor or None, optional): positive entries select valid
            tokens. Other positions contribute zero and return zero. Must match
            ``token_kl`` in shape. Defaults to ``None`` (all tokens).

    Keyword Args:
        gamma (float or None, optional): per-token discount in ``[0, 1]``.
            Defaults to ``None``, which uses ``2 ** (-1 / decay_rate)``.
        decay_rate (float, optional): positive half-life in tokens. Defaults to ``32.0``.
        participation_mask (torch.Tensor or None, optional): additional mask
            of the same shape limiting which tokens contribute. Excluded valid
            tokens can still receive future KL. Defaults to ``None``.
        chunk_size (int, optional): maximum block width. The scan uses one
            square kernel of this width across the batch. Defaults to ``128``.

    Returns:
        Discounted sums with the input shape, in float64 for float64 inputs
        and float32 otherwise.

    Examples:
        >>> import torch
        >>> from torchrl.objectives.llm import compute_discounted_future_kl
        >>> kl = torch.tensor([[1., 9., 2.]])
        >>> mask = torch.tensor([[True, False, True]])
        >>> compute_discounted_future_kl(kl, mask, gamma=0.5, chunk_size=2)
        tensor([[1.5000, 0.0000, 2.0000]])
    """
    if token_kl.ndim < 1:
        raise ValueError("token_kl must have at least one dimension.")
    if mask is not None and mask.shape != token_kl.shape:
        raise ValueError("mask and token_kl must have the same shape.")
    if participation_mask is not None and participation_mask.shape != token_kl.shape:
        raise ValueError("participation_mask and token_kl must have the same shape.")
    _validate_scan(gamma, decay_rate, chunk_size)
    dtype = torch.float64 if token_kl.dtype == torch.float64 else torch.float32
    device = token_kl.device
    with torch.autocast(device_type=device.type, enabled=False):
        if token_kl.numel() == 0:
            return token_kl.to(dtype)
        active = (
            torch.ones_like(token_kl, dtype=torch.bool) if mask is None else mask > 0
        )
        participates = (
            active if participation_mask is None else active & (participation_mask > 0)
        )
        values = torch.where(participates, token_kl.to(dtype), 0.0)
        if gamma == 0:
            return values

        length = values.shape[-1]
        values = values.reshape(-1, length)
        width = min(length, chunk_size)
        # Keep the diagonal exactly one even if the half-life underflows.
        distances = torch.arange(1, width + 1, device=device, dtype=dtype)
        if gamma is None:
            discounts = torch.exp2(-distances / float(decay_rate))
        else:
            discounts = torch.pow(float(gamma), distances)
        powers = torch.cat([values.new_ones((1,)), discounts])
        positions = torch.arange(width, device=device)
        dist = positions.unsqueeze(0) - positions.unsqueeze(1)
        kernel = powers[dist.clamp_min(0)].triu()
        carry_discounts = powers[1:].flip(0)

        # The first suffix of the block on the right summarizes all later tokens.
        carry = values.new_zeros((values.shape[0], 1))
        chunks = []
        for end in range(length, 0, -width):
            start = max(0, end - width)
            size = end - start
            block = values[:, start:end] @ kernel[:size, :size].transpose(0, 1)
            block = block + carry * carry_discounts[-size:]
            chunks.append(block)
            carry = block[:, :1]
        result = torch.cat(chunks[::-1], dim=-1)
        return torch.where(active, result.reshape(token_kl.shape), 0.0)


@torch.no_grad()
def compute_fipo_influence(
    log_weight: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    decay_rate: float = 32.0,
    gamma: float | None = None,
    alpha: float = 1.0,
    kl_mode: Literal["k1", "k2", "k3"] = "k1",
    clip_low: float | None = 1.0,
    clip_high: float | None = 1.2,
    safety_threshold: float | None = 2.0,
    safety_min_weight: float = 0.8,
    dual_clip: float | None = 3.0,
    dual_clip_participation_mask: bool = True,
    max_future_kl: float = 20.0,
    chunk_size: int = 128,
    future_kl: torch.Tensor | None = None,
) -> tuple[torch.Tensor, TensorDict]:
    """Compute detached FIPO influence weights and per-token diagnostics.

    Args:
        log_weight (torch.Tensor): floating-point current minus behavior log probabilities
            of shape ``(*batch, L)``.
        advantages (torch.Tensor): signed advantages matching ``log_weight``.
        mask (torch.Tensor): matching mask with positive entries for valid tokens.

    Keyword Args:
        decay_rate (float, optional): discount half-life in tokens. Defaults to ``32.0``.
        gamma (float or None, optional): discount in ``[0, 1]`` overriding the
            half-life. Defaults to ``None``.
        alpha (float, optional): nonnegative multiplier of future KL before
            exponentiation. Defaults to ``1.0``.
        kl_mode (Literal["k1", "k2", "k3"], optional): estimator for
            :func:`compute_fipo_token_kl`. Defaults to ``"k1"``.
        clip_low (float or None, optional): influence floor, disabled by
            ``None``. Defaults to ``1.0``.
        clip_high (float or None, optional): influence ceiling, disabled by
            ``None``. Defaults to ``1.2``.
        safety_threshold (float or None, optional): importance ratio above
            which negative advantages use the safety interval instead.
            Defaults to ``2.0``. Set to ``None`` to disable.
        safety_min_weight (float, optional): lower end of the safety interval,
            which ends at one. Defaults to ``0.8``.
        dual_clip (float or None, optional): ratio above which tokens may be
            excluded from the sum. Defaults to ``3.0``. ``None`` disables exclusion.
        dual_clip_participation_mask (bool, optional): exclude tokens above
            ``dual_clip`` from KL contributions. Defaults to ``True``.
        max_future_kl (float, optional): absolute limit on the scaled exponent
            before applying a dtype-dependent ceiling. Defaults to ``20.0``.
        chunk_size (int, optional): maximum scan block width. Defaults to ``128``.
        future_kl (torch.Tensor or None, optional): precomputed suffix sums
            matching ``log_weight``. Defaults to ``None`` to compute them here.

    Returns:
        The weights in the input dtype (one outside the mask) and a TensorDict
        with the same batch shape, containing ``future_kl``, ``influence_weight``,
        ``clipped``, ``safety_triggered`` and ``participating``.

    Examples:
        >>> import torch
        >>> from torchrl.objectives.llm import compute_fipo_influence
        >>> ratios = torch.tensor([2.5, 2.5])
        >>> weights, stats = compute_fipo_influence(
        ...     ratios.log(), torch.tensor([1., -1.]), ratios > 0, gamma=0.)
        >>> weights
        tensor([1.2000, 1.0000])
        >>> stats["safety_triggered"]
        tensor([False,  True])
    """
    if not log_weight.is_floating_point():
        raise ValueError("log_weight must be a floating-point tensor.")
    if log_weight.ndim < 1:
        raise ValueError("log_weight must have at least one dimension.")
    if log_weight.shape != advantages.shape or mask.shape != log_weight.shape:
        raise ValueError("log_weight, advantages and mask must have the same shape.")
    if future_kl is not None and future_kl.shape != log_weight.shape:
        raise ValueError("future_kl and log_weight must have the same shape.")
    _validate_fipo(
        decay_rate=decay_rate,
        gamma=gamma,
        alpha=alpha,
        kl_mode=kl_mode,
        clip_low=clip_low,
        clip_high=clip_high,
        safety_threshold=safety_threshold,
        safety_min_weight=safety_min_weight,
        dual_clip=dual_clip,
        dual_clip_participation_mask=dual_clip_participation_mask,
        max_future_kl=max_future_kl,
        chunk_size=chunk_size,
    )
    active = mask > 0
    dtype = torch.float64 if log_weight.dtype == torch.float64 else torch.float32
    log_weight_f = log_weight.detach().to(dtype)
    participating = active
    if dual_clip_participation_mask and dual_clip is not None:
        participating = active & (log_weight_f <= math.log(float(dual_clip)))
    if future_kl is None:
        token_kl = compute_fipo_token_kl(
            log_weight_f, torch.zeros_like(log_weight_f), kl_mode
        )
        future_kl = compute_discounted_future_kl(
            token_kl,
            active,
            gamma=gamma,
            decay_rate=decay_rate,
            participation_mask=participating,
            chunk_size=chunk_size,
        )
    else:
        future_kl = torch.where(active, future_kl.detach().to(dtype), 0.0)

    target_max = min(torch.finfo(dtype).max, torch.finfo(log_weight.dtype).max)
    max_exp_input = min(float(max_future_kl), 0.5 * math.log(target_max))
    scaled = torch.zeros_like(future_kl) if alpha == 0 else float(alpha) * future_kl
    raw_weight = scaled.clamp(min=-float(max_future_kl), max=max_exp_input).exp()
    clipped = torch.zeros_like(active)
    weight = raw_weight
    if clip_low is not None:
        clipped = clipped | (raw_weight < clip_low)
        weight = weight.clamp_min(clip_low)
    if clip_high is not None:
        clipped = clipped | (raw_weight > clip_high)
        weight = weight.clamp_max(clip_high)

    # Safety clipping replaces the ordinary interval so negative advantages can
    # still be damped when the ordinary floor is one.
    if safety_threshold is not None:
        safety_triggered = (
            active
            & (advantages.detach() < 0)
            & (log_weight_f > math.log(float(safety_threshold)))
        )
        safety_weight = raw_weight.clamp(min=float(safety_min_weight), max=1.0)
        weight = torch.where(safety_triggered, safety_weight, weight)
    else:
        safety_triggered = torch.zeros_like(active)
    weight = torch.where(active, weight, 1.0).clamp_max(target_max).to(log_weight.dtype)
    return weight, TensorDict(
        future_kl=future_kl,
        influence_weight=weight.to(dtype),
        clipped=active & clipped,
        safety_triggered=safety_triggered,
        participating=participating,
        batch_size=log_weight.shape,
    )


class FIPOLossOutput(LLMLossOutput):
    """GRPO loss terms and detached FIPO statistics over valid tokens.

    Attributes:
        fipo_future_kl (torch.Tensor or None): mean discounted future KL.
            Defaults to ``None``.
        fipo_influence_weight (torch.Tensor or None): mean applied weight.
            Defaults to ``None``.
        fipo_clip_fraction (torch.Tensor or None): fraction outside the ordinary
            influence interval before the safety override. Defaults to ``None``.
        fipo_safety_fraction (torch.Tensor or None): fraction using the safety
            interval. Defaults to ``None``.
    """

    fipo_future_kl: torch.Tensor | None = None
    fipo_influence_weight: torch.Tensor | None = None
    fipo_clip_fraction: torch.Tensor | None = None
    fipo_safety_fraction: torch.Tensor | None = None


class FIPOLoss(GRPOLoss):
    """Future-KL Influenced Policy Optimization (FIPO) for language models.

    FIPO multiplies each clipped :class:`GRPOLoss` surrogate by a detached
    influence weight. It discounts the log-ratios of the current and later
    tokens, exponentiates their sum and clips the result. High-ratio tokens
    with negative advantage use a separate safety interval. The optional
    dual clip also bounds their surrogate loss.

    Supply sampled log probabilities of shape ``(*batch, L)`` and either
    per-token advantages of shape ``(*batch, L, 1)`` or trajectory advantages
    of shape ``(*batch, 1, 1)``. Use :meth:`set_keys` to remap inputs.
    With the default influence bounds, ``alpha=0.0`` and ``dual_clip=None``
    recover the GRPO objective with the same ``clip_epsilon``. ESS is computed
    in at least float32, including for half-precision log probabilities.

    Args:
        actor_network (TensorDictModuleBase or None, optional): policy scoring the
            sampled tokens. Defaults to ``None``. Supply a policy before use.

    Keyword Args:
        clip_epsilon (float or tuple[float, float], optional): symmetric ratio
            tolerance or pair of lower and upper tolerances. Defaults to
            ``(0.20, 0.28)``, giving the interval ``[0.8, 1.28]``.
        decay_rate (float, optional): discount half-life in tokens. Defaults to ``32.0``.
        gamma (float or None, optional): explicit discount in ``[0, 1]``.
            Defaults to ``None`` to use ``decay_rate``.
        alpha (float, optional): scale of future KL in the exponent. Defaults to ``1.0``.
        kl_mode (Literal["k1", "k2", "k3"], optional): token estimator for
            :func:`compute_fipo_token_kl`. Defaults to ``"k1"``, the signed log-ratio.
        fipo_clip_low (float or None, optional): ordinary influence floor.
            Defaults to ``1.0``. Set to ``None`` to disable.
        fipo_clip_high (float or None, optional): ordinary influence ceiling.
            Defaults to ``1.2``. Set to ``None`` to disable.
        safety_threshold (float or None, optional): ratio above which a negative
            advantage triggers the safety interval. Defaults to ``2.0``.
            Set to ``None`` to disable.
        safety_min_weight (float, optional): lower bound applied to the raw
            influence before ordinary clipping. Defaults to ``0.8``. Set to
            ``1.0`` to reset the weight to one as in the paper.
        dual_clip (float or None, optional): cap on the ratio for negative
            advantages. Defaults to ``3.0``. Set to ``None`` to disable.
        dual_clip_participation_mask (bool, optional): exclude ratios above
            ``dual_clip`` from the discounted sums. Defaults to ``True``.
        max_future_kl (float, optional): magnitude limit for the scaled
            exponent before dtype safeguards. Defaults to ``20.0``.
        chunk_size (int, optional): maximum scan block width. Defaults to ``128``.
        **kwargs (Any, optional): additional :class:`GRPOLoss` arguments,
            including entropy, KL penalties and reduction, with GRPO defaults.

    References:
        Qwen Pilot Team (2026), FIPO: Eliciting Deep Reasoning with
        Future-KL Influenced Policy Optimization,
        `arXiv:2603.19835 <https://arxiv.org/abs/2603.19835>`_.

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict
        >>> from tensordict.nn import ProbabilisticTensorDictModule, ProbabilisticTensorDictSequential
        >>> from torchrl.modules.distributions import LLMMaskedCategorical
        >>> from torchrl.objectives.llm import FIPOLoss
        >>> actor = ProbabilisticTensorDictSequential(ProbabilisticTensorDictModule(
        ...     in_keys=["logits", "mask"], out_keys=[("tokens", "full")],
        ...     distribution_class=LLMMaskedCategorical))
        >>> batch = TensorDict({
        ...     "logits": torch.zeros(2, 3, 4, requires_grad=True),
        ...     "mask": torch.tensor([[False, True, True], [True, True, True]]),
        ...     ("tokens", "full"): torch.tensor([[0, 1, 3], [1, 2, 0]]),
        ...     ("log_probs", "full"): torch.full((2, 3), -1.5),
        ...     "advantage": torch.tensor([1., -1.]).view(2, 1, 1),
        ... }, batch_size=[2])
        >>> loss = FIPOLoss(actor, entropy_bonus=False, gamma=0.5)
        >>> out = loss(batch)
        >>> out.loss_objective.backward()
        >>> bool(out.fipo_influence_weight > 1)
        True
    """

    output_type: type[LLMLossOutput] = FIPOLossOutput

    @property
    def out_keys(self) -> list[NestedKey]:
        """Return GRPO output keys and the four FIPO diagnostics."""
        if getattr(self, "_out_keys", None) is None:
            self._out_keys = super().out_keys + [
                "fipo_future_kl",
                "fipo_influence_weight",
                "fipo_clip_fraction",
                "fipo_safety_fraction",
            ]
        return self._out_keys

    @out_keys.setter
    def out_keys(self, values: list[NestedKey]) -> None:
        self._out_keys = values

    def __init__(
        self,
        actor_network: TensorDictModuleBase | None = None,
        *,
        clip_epsilon: float | tuple[float, float] = (0.20, 0.28),
        decay_rate: float = 32.0,
        gamma: float | None = None,
        alpha: float = 1.0,
        kl_mode: Literal["k1", "k2", "k3"] = "k1",
        fipo_clip_low: float | None = 1.0,
        fipo_clip_high: float | None = 1.2,
        safety_threshold: float | None = 2.0,
        safety_min_weight: float = 0.8,
        dual_clip: float | None = 3.0,
        dual_clip_participation_mask: bool = True,
        max_future_kl: float = 20.0,
        chunk_size: int = 128,
        **kwargs: Any,
    ) -> None:
        _validate_fipo(
            decay_rate=decay_rate,
            gamma=gamma,
            alpha=alpha,
            kl_mode=kl_mode,
            clip_low=fipo_clip_low,
            clip_high=fipo_clip_high,
            safety_threshold=safety_threshold,
            safety_min_weight=safety_min_weight,
            dual_clip=dual_clip,
            dual_clip_participation_mask=dual_clip_participation_mask,
            max_future_kl=max_future_kl,
            chunk_size=chunk_size,
        )
        super().__init__(actor_network, clip_epsilon=clip_epsilon, **kwargs)
        self.decay_rate = decay_rate
        self.gamma = gamma
        self.alpha = alpha
        self.kl_mode = kl_mode
        self.fipo_clip_low = fipo_clip_low
        self.fipo_clip_high = fipo_clip_high
        self.safety_threshold = safety_threshold
        self.safety_min_weight = safety_min_weight
        self.dual_clip = dual_clip
        self.dual_clip_participation_mask = dual_clip_participation_mask
        self.max_future_kl = max_future_kl
        self.chunk_size = chunk_size

    def _get_entropy(
        self, dist: torch.distributions.Distribution, adv_shape: torch.Size
    ) -> torch.Tensor | TensorDict:
        if torch.compiler.is_compiling() and type(dist) is LLMMaskedCategorical:
            # The sampling distribution branches on logits.isfinite().all().
            # Apply the same sanitization unconditionally for full-graph capture.
            logits = torch.nan_to_num(
                dist.masked_logits, nan=0.0, posinf=1e4, neginf=-1e4
            )
            categorical = torch.distributions.Categorical(
                logits=logits, validate_args=False
            )
            return categorical.entropy().unsqueeze(-1)
        return super()._get_entropy(dist, adv_shape)

    def _compute_fipo_policy_objective(
        self,
        log_weight: torch.Tensor,
        advantage: torch.Tensor,
        influence_weight: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        result_dtype = torch.promote_types(log_weight.dtype, advantage.dtype)
        dtype = torch.promote_types(result_dtype, torch.float32)
        mask_exp = mask.unsqueeze(-1)
        adv_f = torch.where(mask_exp, advantage.to(dtype), 0.0)
        weight = influence_weight.unsqueeze(-1).to(dtype)
        # An overflowing exponential can produce NaN gradients even when
        # the clipped branch wins the minimum.
        margin = 1.0 - 2.0 * torch.finfo(dtype).eps
        max_lr = math.log(torch.finfo(dtype).max) * margin
        safe_lw = torch.where(mask_exp, log_weight.to(dtype), 0.0).clamp_max(max_lr)
        if self.dual_clip is None:
            # Both the intermediate gain and the weighted gain must fit.
            scale = (adv_f.detach().abs() * weight.clamp_min(1)).clamp_min(
                torch.finfo(dtype).tiny
            )
            limit = math.log(torch.finfo(result_dtype).max) * margin - scale.log()
            safe_lw = torch.where(adv_f < 0, safe_lw.clamp_max(limit), safe_lw)
        gain1 = safe_lw.exp() * adv_f
        lw_clip = log_weight.clamp(*self._clip_bounds)
        clip_fraction = (
            (lw_clip != log_weight).to(log_weight.dtype).mean()
            if log_weight.numel()
            else log_weight.new_zeros(())
        )
        gain2 = lw_clip.to(dtype).exp() * adv_f
        if self.alpha == 0 and self.dual_clip is None and log_weight.dtype != dtype:
            # Match GRPO's native rounding where the ratio is representable.
            # A half-precision ratio may overflow even when its product fits.
            native = (safe_lw == log_weight) & (
                safe_lw < math.log(torch.finfo(log_weight.dtype).max)
            )
            native_lw = torch.where(native, log_weight, 0.0)
            adv = torch.where(mask_exp, advantage, 0.0)
            gain1 = torch.where(native, native_lw.exp() * adv, gain1)
            gain2 = lw_clip.exp() * adv
        # GRPO's stacked min takes the first branch on ties.
        gain = torch.where(gain1 <= gain2, gain1, gain2)
        if self.dual_clip is not None:
            gain_dual = float(self.dual_clip) * adv_f
            gain = torch.where(adv_f < 0, torch.maximum(gain, gain_dual), gain)
        return (-weight * gain).to(result_dtype), clip_fraction

    def _aggregate_loss_value(
        self,
        value: torch.Tensor,
        mask: torch.Tensor,
        tensordict: TensorDictBase | None = None,
    ) -> torch.Tensor:
        reduce = super()._aggregate_loss_value
        result = reduce(value, mask, tensordict)
        if (
            self.dual_clip is None
            and self.reduction == "mean"
            and self.aggregation != "none"
            and value.numel() > 1
        ):
            # Without dual clipping, several finite gains can overflow the
            # sum even though their mean fits. Retain GRPO rounding otherwise.
            scale = value.numel()
            scaled = value.to(torch.promote_types(value.dtype, torch.float32)) / scale
            fallback = reduce(scaled, mask, tensordict) * scale
            result = torch.where(result.isinf(), fallback.to(result.dtype), result)
        return result

    def forward(self, tensordict: TensorDictBase) -> FIPOLossOutput:
        """Evaluate the weighted policy loss and optional GRPO penalties.

        Args:
            tensordict (TensorDictBase): sampled tokens, behavior log probabilities,
                advantages and inputs required by the policy.

        Returns:
            A :class:`FIPOLossOutput` with loss terms and detached diagnostics.
        """
        if self.tensor_keys.action not in tensordict:
            raise ValueError(f"Action key {self.tensor_keys.action} not in tensordict.")
        tensordict = tensordict.copy()
        advantage = tensordict.get(
            self.tensor_keys.advantage,
            None,
            as_padded_tensor=True,
            padding_side="left",
            padding_value=0.0,
        )
        if advantage is None:
            raise ValueError(
                f"Advantage key {self.tensor_keys.advantage} not in tensordict."
            )
        log_weight, dist, kl_approx, mask = self._log_weight(
            tensordict, adv_shape=advantage.shape[:-1]
        )
        if advantage.ndim != log_weight.ndim:
            raise ValueError(
                "advantage and log_weight must have the same number of dimensions."
            )
        try:
            advantage = torch.broadcast_to(advantage, log_weight.shape)
        except RuntimeError as err:
            raise ValueError(
                f"advantage shape {advantage.shape} must be broadcastable to "
                f"log_weight shape {log_weight.shape}."
            ) from err
        # GRPO's log_weight already contains the masked current minus inference scores.
        lw = log_weight.squeeze(-1)
        if self.kl_mask_threshold is not None and self.kl_mask_threshold > 0:
            mask = mask & (0.5 * lw.square() <= self.kl_mask_threshold)
        with torch.no_grad():
            compute_dtype = (
                torch.float64 if lw.dtype == torch.float64 else torch.float32
            )
            num_valid = mask.sum()
            count = num_valid.clamp_min(1)
            lw_f = lw.to(compute_dtype)
            if (
                self.alpha == 0
                and self.dual_clip is None
                and not torch.compiler.is_compiling()
            ):
                # Match GRPO's reduction order in the unweighted limit.
                masked_lw = lw_f[mask]
            else:
                masked_lw = torch.where(mask, lw_f, float("-inf")).reshape(-1)
            if masked_lw.numel():
                # ESS is invariant under shifts. Remove extreme offsets before
                # doubling to avoid overflow and cancellation in log space.
                peak = masked_lw.max()
                shift = peak.abs() > math.log(torch.finfo(compute_dtype).max)
                masked_lw = masked_lw - torch.where(shift & (num_valid > 0), peak, 0.0)
                ess = (2 * masked_lw.logsumexp(0) - (2 * masked_lw).logsumexp(0)).exp()
                ess_ratio = torch.where(num_valid > 0, ess / count, 0.0)
            else:
                ess_ratio = lw_f.new_zeros(())

        influence_weight, diag = compute_fipo_influence(
            lw,
            advantage.squeeze(-1),
            mask,
            decay_rate=self.decay_rate,
            gamma=self.gamma,
            alpha=self.alpha,
            kl_mode=self.kl_mode,
            clip_low=self.fipo_clip_low,
            clip_high=self.fipo_clip_high,
            safety_threshold=self.safety_threshold,
            safety_min_weight=self.safety_min_weight,
            dual_clip=self.dual_clip,
            dual_clip_participation_mask=self.dual_clip_participation_mask,
            max_future_kl=self.max_future_kl,
            chunk_size=self.chunk_size,
        )
        loss_objective, clip_fraction = self._compute_fipo_policy_objective(
            log_weight, advantage, influence_weight, mask
        )
        td_out = TensorDict(
            loss_objective=loss_objective,
            clip_fraction=clip_fraction,
            kl_approx=kl_approx.detach().mean() if lw.numel() else lw.new_zeros(()),
            batch_size=[],
        )
        with torch.no_grad():
            mask_f = mask.to(diag["future_kl"].dtype)
            for name, key in (
                ("future_kl", "fipo_future_kl"),
                ("influence_weight", "fipo_influence_weight"),
                ("clipped", "fipo_clip_fraction"),
                ("safety_triggered", "fipo_safety_fraction"),
            ):
                td_out.set(key, (diag[name] * mask_f).sum() / count)
        return self._finish_loss(
            tensordict, td_out, dist, advantage.shape[:-1], mask, ess_ratio
        )
