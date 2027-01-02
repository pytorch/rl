# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import math
import sys
from itertools import product

import pytest
import torch
from tensordict import lazy_stack, TensorDict
from tensordict.nn import (
    ProbabilisticTensorDictModule,
    ProbabilisticTensorDictSequential,
    TensorDictModuleBase,
)
from torchrl.modules.distributions import LLMMaskedCategorical
from torchrl.objectives.llm import (
    compute_discounted_future_kl,
    compute_fipo_influence,
    compute_fipo_token_kl,
    DAPO,
    FIPOLoss,
    FIPOLossOutput,
    GRPOLoss,
)

_DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


class _FixedDistribution:
    def __init__(self, scores, mask):
        self.scores = scores
        self.mask = mask

    def log_prob(self, value):
        return self.scores


class _FixedPolicy(TensorDictModuleBase):
    in_keys = ("current_log_prob", "mask")
    out_keys = (("tokens", "full"),)

    def get_dist(self, tensordict, **kwargs):
        return _FixedDistribution(
            tensordict.get(
                "current_log_prob",
                as_padded_tensor=True,
                padding_side="left",
                padding_value=0.0,
            ),
            tensordict.get(
                "mask", as_padded_tensor=True, padding_side="left", padding_value=False
            ),
        )


def _data(current, advantage, mask=None, old=None):
    return TensorDict(
        {
            "current_log_prob": current,
            "mask": (
                torch.ones_like(current, dtype=torch.bool) if mask is None else mask
            ),
            ("tokens", "full"): torch.zeros_like(current, dtype=torch.long),
            ("log_probs", "full"): torch.zeros_like(current) if old is None else old,
            "advantage": advantage.unsqueeze(-1),
        },
        batch_size=current.shape[:-1],
    )


def _loss(**kwargs):
    return FIPOLoss(_FixedPolicy(), entropy_bonus=False, **kwargs)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_token_estimators(dtype):
    current = torch.tensor([-1.0, -3.0, -1.5], dtype=dtype)
    old = torch.tensor([-2.0, -2.0, -1.5], dtype=dtype)
    delta = torch.tensor(
        [1.0, -1.0, 0.0], dtype=torch.promote_types(dtype, torch.float32)
    )
    torch.testing.assert_close(compute_fipo_token_kl(current, old), delta)
    torch.testing.assert_close(
        compute_fipo_token_kl(current, old, "k2"), delta.square() / 2
    )
    torch.testing.assert_close(
        compute_fipo_token_kl(current, old, "k3"), (-delta).exp() - 1 + delta
    )


def test_k3_precision_and_overflow():
    tiny = torch.tensor([1e-8, -1e-8])
    torch.testing.assert_close(
        compute_fipo_token_kl(tiny, torch.zeros_like(tiny), "k3"),
        tiny.square() / 2,
        rtol=1e-6,
        atol=0.0,
    )
    delta = torch.tensor([1e-7, -1e4], dtype=torch.float64)
    k3 = compute_fipo_token_kl(torch.zeros(2), -delta, "k3")
    torch.testing.assert_close(k3[0], delta[0].square() / 2, rtol=1e-7, atol=0.0)
    torch.testing.assert_close(
        k3[1], delta.new_tensor(torch.finfo(delta.dtype).max ** 0.9)
    )
    assert compute_fipo_token_kl(delta.half(), torch.zeros(2), "k3").isfinite().all()


def _reference_scan(values, mask, gamma):
    length = values.shape[-1]
    positions = torch.arange(length, device=values.device)
    # Evaluate rows of the full quadratic reference in batches to bound
    # memory on the 4096-token case. Each row sees the entire sequence.
    values = torch.where(mask, values.double(), 0.0)
    rows = []
    for starts in positions.split(128):
        distances = positions[None, :] - starts[:, None]
        kernel = torch.where(
            distances >= 0, gamma ** distances.clamp_min(0).double(), 0.0
        )
        rows.append(values @ kernel.T)
    return torch.where(mask, torch.cat(rows, dim=-1), 0.0)


@pytest.mark.parametrize("shape", [(1,), (0, 7), (2, 0), (2, 3, 11)])
def test_scan_shapes_and_discount(shape):
    values = (
        torch.arange(math.prod(shape), dtype=torch.float64).reshape(shape) + 1
    ).requires_grad_()
    mask = torch.ones_like(values, dtype=torch.bool)
    expected = _reference_scan(values, mask, 2 ** (-1 / 32))
    actual = compute_discounted_future_kl(values, chunk_size=3)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), values),
        torch.autograd.grad(expected.sum(), values),
    )
    torch.testing.assert_close(
        compute_discounted_future_kl(values, gamma=2 ** (-1 / 32)), expected
    )


def test_long_scan_across_chunks():
    rng = torch.Generator().manual_seed(7)
    values = 0.01 * torch.randn(3, 4096, generator=rng)
    mask = torch.stack(
        [
            torch.ones(4096, dtype=torch.bool),
            torch.rand(4096, generator=rng) > 0.3,
            torch.zeros(4096, dtype=torch.bool),
        ]
    )
    expected = _reference_scan(values, mask, 2 ** (-1 / 32)).float()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for width in (16, 64, 128, 512):
            actual = compute_discounted_future_kl(values, mask, chunk_size=width)
            torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("gamma", [0.0, 0.5, 1.0])
def test_gaps_and_participation(gamma):
    values = torch.tensor(
        [1.0, math.nan, math.inf, 8.0], dtype=torch.float64, requires_grad=True
    )
    active = torch.tensor([1, 0, 1, 1])
    participants = torch.tensor([1, 1, 0, 1])
    for width in (1, 2, 9):
        result = compute_discounted_future_kl(
            values,
            active,
            gamma=gamma,
            participation_mask=participants,
            chunk_size=width,
        )
        torch.testing.assert_close(
            result, values.new_tensor([1 + 8 * gamma**3, 0.0, 8 * gamma, 8.0])
        )
        (grad,) = torch.autograd.grad(result.sum(), values)
        torch.testing.assert_close(
            grad, values.new_tensor([1, 0, 0, 1 + gamma + gamma**3])
        )


def test_scan_gradcheck_and_tiny_half_life():
    values = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x: compute_discounted_future_kl(x, chunk_size=2), (values,)
    )
    torch.testing.assert_close(
        compute_discounted_future_kl(values.float(), decay_rate=1e-320), values.float()
    )


def test_safety_uses_raw_weight_and_diagnostics_are_detached():
    log_ratio = torch.full((5,), math.log(2.5), requires_grad=True)
    raw = torch.tensor([0.85, 0.5, 1.5, 1.5, 2.0], requires_grad=True)
    adv = torch.tensor([-1.0, -1.0, -1.0, 1.0, -1.0], requires_grad=True)
    mask = torch.tensor([True, True, True, True, False])
    weight, diag = compute_fipo_influence(log_ratio, adv, mask, future_kl=raw.log())
    torch.testing.assert_close(weight, torch.tensor([0.85, 0.8, 1.0, 1.2, 1.0]))
    assert isinstance(diag, TensorDict) and diag.batch_size == weight.shape
    assert not weight.requires_grad and all(not t.requires_grad for t in diag.values())
    torch.testing.assert_close(diag["influence_weight"], weight)
    torch.testing.assert_close(diag["future_kl"], torch.where(mask, raw.log(), 0.0))
    assert torch.equal(diag["clipped"], mask)
    assert torch.equal(diag["participating"], mask)
    assert diag["safety_triggered"].tolist() == [True, True, True, False, False]


@pytest.mark.parametrize("exclude", [True, False])
def test_dual_clip_participation(exclude):
    lw = torch.tensor([0.0, math.log(4), 0.1])
    weight, diag = compute_fipo_influence(
        lw,
        torch.ones_like(lw),
        lw >= 0,
        gamma=0.5,
        alpha=0.5,
        dual_clip_participation_mask=exclude,
        clip_high=None,
    )
    middle = 0.05 if exclude else math.log(4) + 0.05
    expected = torch.tensor([middle / 2, middle, 0.1])
    torch.testing.assert_close(diag["future_kl"], expected)
    torch.testing.assert_close(weight, (expected / 2).exp())
    assert diag["participating"].tolist() == [True, not exclude, True]


@pytest.mark.parametrize("dtype", _DTYPES)
def test_extreme_ratios(dtype):
    lw = torch.tensor(
        [[40000.0, 40000.0, 1000.0, 1000.0, -1000.0, -1000.0]],
        dtype=dtype,
        requires_grad=True,
    )
    adv = lw.new_tensor([[1.0, -4.0, 1.0, -4.0, 1.0, -4.0]])
    weights, _ = compute_fipo_influence(
        lw,
        adv,
        lw > 0,
        dual_clip=None,
        clip_low=None,
        clip_high=None,
        max_future_kl=100.0,
    )
    assert weights.dtype == dtype and weights.isfinite().all()
    assert weights[0, 0] > 200 and weights[0, 1] == 1
    for dual_clip, alpha in ((3.0, 1.0), (None, 1.0), (None, 0.0)):
        out = _loss(dual_clip=dual_clip, alpha=alpha, reduction="none")(_data(lw, adv))
        assert out.ESS.isfinite()
        torch.testing.assert_close(out.ESS, out.ESS.new_tensor(1 / 3))
        assert out.loss_objective.isfinite().all()
        (grad,) = torch.autograd.grad(out.loss_objective.sum(), lw)
        assert grad.eq(0).all()
        if dual_clip is None:
            mean = _loss(dual_clip=None, alpha=alpha)(_data(lw, adv)).loss_objective
            assert mean.isfinite()
            torch.testing.assert_close(mean, (out.loss_objective / lw.numel()).sum())
            assert torch.autograd.grad(mean, lw)[0].eq(0).all()


def test_half_precision_representable_weighted_gain():
    # The ratio overflows float16, but its product with the advantage fits.
    lw = torch.tensor([[12.0]], dtype=torch.float16, requires_grad=True)
    adv = lw.new_tensor([[-0.01]])
    loss = _loss(dual_clip=None)(_data(lw, adv)).loss_objective
    expected = (-adv.float() * lw.float().exp()).half()
    torch.testing.assert_close(loss, expected.squeeze())
    torch.testing.assert_close(torch.autograd.grad(loss, lw)[0], expected)


@pytest.mark.parametrize("baseline", [GRPOLoss, DAPO])
@pytest.mark.parametrize("dtype", _DTYPES)
def test_grpo_parity(baseline, dtype):
    current = torch.tensor(
        [[0.1, -1.0, 0.3], [-2.0, -0.7, 0.8]], dtype=dtype, requires_grad=True
    )
    data = _data(
        current,
        current.new_tensor([[1.0, 2.0, -1.0], [-1.0, 1.0, -1.0]]),
        current > -2.0,
        old=torch.full_like(current, -0.1),
    )
    expected = baseline(_FixedPolicy(), entropy_bonus=False, clip_epsilon=(0.2, 0.28))(
        data
    )
    actual = _loss(alpha=0.0, dual_clip=None)(data)
    for key in ("loss_objective", "clip_fraction", "kl_approx"):
        torch.testing.assert_close(
            getattr(actual, key), getattr(expected, key), rtol=0, atol=0
        )
    expected_ess = expected.ESS
    if dtype in (torch.float16, torch.bfloat16):
        # Compare the same log-ratios in FIPO's ESS accumulation dtype.
        lw = (current - data["log_probs", "full"]).float()
        promoted = _data(lw, torch.ones_like(lw), data["mask"])
        expected_ess = baseline(_FixedPolicy(), entropy_bonus=False)(promoted).ESS
    torch.testing.assert_close(actual.ESS, expected_ess, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.loss_objective, current),
        torch.autograd.grad(expected.loss_objective, current),
        rtol=0,
        atol=0,
    )


def test_trajectory_advantage():
    current = torch.tensor([[0.1, -0.2, 0.5], [0.9, -0.1, 0.2]], requires_grad=True)
    advantage = torch.tensor([[1.0], [-1.0]])
    loss = _loss(reduction="none")
    actual = loss(_data(current, advantage))
    expected = loss(_data(current, advantage.expand_as(current)))
    torch.testing.assert_close(
        actual.to_tensordict(), expected.to_tensordict(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        torch.autograd.grad(actual.loss_objective.sum(), current),
        torch.autograd.grad(expected.loss_objective.sum(), current),
        rtol=0,
        atol=0,
    )
    with pytest.raises(ValueError, match="broadcastable"):
        loss(_data(current, advantage.expand(2, 2)))


def test_out_keys():
    loss = _loss()
    keys = loss.out_keys
    assert keys is loss.out_keys and "fipo_future_kl" in keys
    loss.out_keys = ["loss_objective", ("custom", "metric")]
    assert loss.out_keys == ["loss_objective", ("custom", "metric")]


def test_masked_nonfinite_inputs():
    mask = torch.tensor([[True, False, True, False]])
    current = torch.tensor([[0.1, math.nan, -0.1, math.inf]], requires_grad=True)
    adv = torch.tensor([[1.0, math.nan, -1.0, -math.inf]], requires_grad=True)
    old = torch.tensor([[0.0, math.nan, 0.0, -math.inf]])
    loss = _loss(kl_to_inference_coeff=0.3, aggregation="prompt_mean")
    out = loss(_data(current, adv, mask, old))
    clean = loss(_data(current.masked_fill(~mask, 0), adv.masked_fill(~mask, 0), mask))
    torch.testing.assert_close(
        out.to_tensordict(), clean.to_tensordict(), rtol=0, atol=0
    )
    for grad in torch.autograd.grad(
        out.loss_objective + out.loss_kl_to_inference, (current, adv)
    ):
        assert grad.isfinite().all() and grad[~mask].eq(0).all()
        assert grad[mask].ne(0).all()


def test_optional_influence_bounds():
    ratio = torch.tensor([[0.5, 1.5, 2.5, 4.0]])
    adv = torch.tensor([[1.0, 1.0, -1.0, -1.0]])
    for low, high, safety, dual in product(
        (None, 1.0), (None, 1.2), (None, 2.0), (None, 3.0)
    ):
        loss = _loss(
            fipo_clip_low=low,
            fipo_clip_high=high,
            safety_threshold=safety,
            dual_clip=dual,
            gamma=0.0,
            reduction="none",
        )
        out = loss(_data(ratio.log(), adv))
        weights = ratio.new_tensor(
            [
                [
                    low or 0.5,
                    high or 1.5,
                    1.0 if safety else high or 2.5,
                    1.0 if safety or dual else high or 4.0,
                ]
            ]
        )
        expected = weights * ratio.new_tensor([[-0.5, -1.28, 2.5, dual or 4.0]])
        torch.testing.assert_close(out.loss_objective.squeeze(-1), expected)


def test_dual_clip_and_masked_diagnostics():
    current = torch.tensor([[4.0, 4.0, 1.0, 1.0]]).log().requires_grad_()
    mask = torch.tensor([[True, True, True, False]])
    data = _data(current, current.new_tensor([[-1.0, 1.0, 1.0, 1.0]]), mask)
    loss = _loss(
        clip_epsilon=(0.2, 5.0),
        dual_clip_participation_mask=False,
        gamma=0.0,
        reduction="none",
    )
    out = loss(data)
    assert isinstance(out, FIPOLossOutput)
    torch.testing.assert_close(
        out.loss_objective.squeeze(-1), current.new_tensor([[3.0, -4.8, -1.0, 0.0]])
    )
    for name, expected in (
        ("fipo_future_kl", 2 * math.log(4) / 3),
        ("fipo_influence_weight", 3.2 / 3),
        ("fipo_clip_fraction", 2 / 3),
        ("fipo_safety_fraction", 1 / 3),
    ):
        stat = getattr(out, name)
        assert name in loss.out_keys and not stat.requires_grad
        torch.testing.assert_close(stat, current.new_tensor(expected))


def test_gradient_is_local():
    current = torch.tensor(
        [[0.01, 0.03, -0.1, 0.07]], dtype=torch.float64, requires_grad=True
    )
    adv = current.new_tensor([[1.0, -1.0, 3.0, 2.0]])
    data = _data(current, adv, current > 0)
    out = _loss(gamma=0.5, reduction="sum")(data)
    weights = current.new_tensor(
        [[0.01 + 0.03 / 2 + 0.07 / 8, 0.03 + 0.07 / 4, 0.0, 0.07]]
    ).exp()
    expected = torch.where(data["mask"], -weights * adv * current.exp(), 0.0)
    (grad,) = torch.autograd.grad(out.loss_objective, current)
    torch.testing.assert_close(grad, expected)
    assert grad[0, 2] == 0
    # Finite differences require a constant influence across perturbations.
    loss = _loss(fipo_clip_low=1.1, fipo_clip_high=1.1)
    assert torch.autograd.gradcheck(
        lambda x: loss(_data(x, adv)).loss_objective, (current,)
    )


@pytest.mark.parametrize(
    "aggregation,reduction,expected",
    [
        ("token_mean", "mean", -2.0),
        ("token_mean", "sum", -6.0),
        ("prompt_mean", "mean", [-2.25]),
        ("none", "mean", [[[-1.0], [-2.0]], [[0.0], [-3.0]]]),
        ("token_mean", "none", [[[-1.0], [-2.0]], [[0.0], [-3.0]]]),
    ],
)
def test_reduction(aggregation, reduction, expected):
    adv = torch.tensor([[1.0, 2.0], [99.0, 3.0]])
    data = _data(torch.zeros_like(adv), adv, adv < 99)
    out = _loss(aggregation=aggregation, reduction=reduction)(data)
    torch.testing.assert_close(out.loss_objective, torch.tensor(expected))


@pytest.mark.parametrize("shape", [(2, 3), (2, 0), (0, 3)])
def test_empty_mask(shape):
    current = torch.ones(shape, requires_grad=True)
    out = _loss()(_data(current, current.detach(), current < 0))
    for stat in (
        out.loss_objective,
        out.ESS,
        out.clip_fraction,
        out.kl_approx,
        out.fipo_future_kl,
        out.fipo_influence_weight,
        out.fipo_clip_fraction,
        out.fipo_safety_fraction,
    ):
        assert stat == 0
    (grad,) = torch.autograd.grad(out.loss_objective, current)
    assert torch.equal(grad, torch.zeros_like(current))


def test_ragged_matches_left_padded():
    current = torch.tensor([[0.0, 0.0, -1.0], [-1.0, -2.0, -0.5]])
    advantage = torch.tensor([[0.0, 0.0, -1.0], [2.0, 3.0, 4.0]])
    old = torch.tensor([[0.0, 0.0, -1.1], [-0.5, -2.2, -0.7]])
    dense = _data(current, advantage, current < 0, old)
    ragged = lazy_stack(
        [_data(current[0, -1:], advantage[0, -1:], old=old[0, -1:]), dense[1]]
    )
    loss = _loss(reduction="none", kl_to_inference_coeff=0.3)
    actual, expected = loss(ragged), loss(dense)
    torch.testing.assert_close(actual.to_tensordict(), expected.to_tensordict())


def test_nested_keys_kl_mask_and_entropy():
    actor = ProbabilisticTensorDictSequential(
        ProbabilisticTensorDictModule(
            in_keys=["logits", "mask"],
            out_keys=[("sample", "actions")],
            distribution_class=LLMMaskedCategorical,
        )
    )
    loss = FIPOLoss(
        actor,
        kl_to_ref_coeff=0.3,
        kl_to_inference_coeff=0.4,
        entropy_bonus=True,
        entropy_coeff=0.2,
        kl_mask_threshold=0.125,
    )
    loss.set_keys(
        action=("sample", "actions"),
        advantage=("sample", "adv"),
        sample_log_prob=("sample", "old"),
        ref_log_probs=("ref", "log_p"),
    )
    lp = -math.log(2)
    data = TensorDict(
        {
            "logits": torch.zeros(1, 2, 2, requires_grad=True),
            "mask": torch.ones(1, 2, dtype=torch.bool),
            ("sample", "actions"): torch.tensor([[1, 0]]),
            ("sample", "adv"): torch.ones(1, 2, 1),
            ("sample", "old"): torch.tensor([[lp - 0.05, lp - 1.0]]),
            ("ref", "log_p"): torch.tensor([[lp - 0.3, lp]]),
        },
        batch_size=[1],
    )
    out = loss(data)
    # The second token is outside the trust region, including for the suffix and ESS.
    compiled = torch.compile(loss, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(data).to_tensordict(), out.to_tensordict())
    for value, expected in (
        (out.loss_objective, -math.exp(0.1)),
        (out.ESS, 1.0),
        (out.fipo_future_kl, 0.05),
        (out.loss_entropy, 0.2 * lp),
        (out.entropy, -lp),
        (out.loss_kl_to_ref, 0.3 * (math.expm1(-0.3) + 0.3) / 2),
        (out.loss_kl_to_inference, 0.4 * (math.expm1(-0.05) + 0.05) / 2),
    ):
        torch.testing.assert_close(value, torch.tensor(expected))
    (
        out.loss_objective
        + out.loss_entropy
        + out.loss_kl_to_ref
        + out.loss_kl_to_inference
    ).backward()
    assert data["logits"].grad[0, 1].eq(0).all()


@pytest.mark.parametrize(
    "mode,dtype,gamma,dual_clip",
    [
        ("k1", torch.float64, 0.9, 3.0),
        ("k2", torch.float32, 0.0, None),
        ("k3", torch.float16, 0.4, 2.5),
        ("k1", torch.bfloat16, 1.0, 3.0),
    ],
)
def test_randomized_reference(mode, dtype, gamma, dual_clip):
    rng = torch.Generator().manual_seed(23)
    for batch, length in torch.randint(2, 14, (3, 2), generator=rng).tolist():
        shape = (batch, length)
        lw = torch.randn(shape, generator=rng).to(dtype)
        adv = torch.randn(shape, generator=rng).to(dtype)
        mask = torch.rand(shape, generator=rng) > 0.25
        out = _loss(
            kl_mode=mode,
            gamma=gamma,
            dual_clip=dual_clip,
            alpha=0.3,
            fipo_clip_low=0.9,
            chunk_size=3,
            reduction="none",
        )(_data(lw, adv, mask))
        d = lw.double()
        ratio = d.exp()
        kl = {"k1": d, "k2": d**2 / 2, "k3": 1 / ratio - 1 + d}[mode]
        if dual_clip is not None:
            kl = torch.where(ratio > dual_clip, 0.0, kl)
        future = _reference_scan(kl, mask, gamma)
        raw = (0.3 * future).exp()
        w = torch.where(
            (adv < 0) & (ratio > 2), raw.clamp(0.8, 1.0), raw.clamp(0.9, 1.2)
        )
        neg = ratio.clamp_min(0.8)
        if dual_clip is not None:
            neg = neg.clamp_max(dual_clip)
        gain = adv * torch.where(adv < 0, neg, ratio.clamp_max(1.28))
        expected = torch.where(mask, -w.to(dtype) * gain, 0.0).to(dtype)
        torch.testing.assert_close(out.loss_objective.squeeze(-1), expected)


def test_compile():
    lw = torch.tensor([[0.0, 0.1, -0.2, 0.05]], requires_grad=True)
    mask = lw != 0
    scan = torch.compile(compute_discounted_future_kl, backend="eager", fullgraph=True)
    torch.testing.assert_close(
        scan(lw, mask, chunk_size=3),
        compute_discounted_future_kl(lw, mask, chunk_size=3),
    )
    influence = torch.compile(compute_fipo_influence, backend="eager", fullgraph=True)
    args = (lw, lw.sign(), mask)
    torch.testing.assert_close(influence(*args), compute_fipo_influence(*args))
    data = _data(lw, torch.ones(1, 1), mask)
    for loss in (_loss(chunk_size=3), _loss(alpha=0.0, dual_clip=None)):
        compiled = torch.compile(loss, backend="eager", fullgraph=True)
        actual, expected = compiled(data), loss(data)
        torch.testing.assert_close(actual.to_tensordict(), expected.to_tensordict())
        torch.testing.assert_close(
            torch.autograd.grad(actual.loss_objective, lw),
            torch.autograd.grad(expected.loss_objective, lw),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"decay_rate": 0.0},
        {"decay_rate": math.inf},
        {"gamma": True},
        {"gamma": 1.1},
        {"gamma": -0.1},
        {"chunk_size": 0},
        {"chunk_size": False},
        {"chunk_size": 2.5},
        {"alpha": -1},
        {"alpha": math.nan},
        {"kl_mode": "unknown"},
        {"clip_low": -1},
        {"clip_high": -1},
        {"clip_low": 1.5, "clip_high": 1.0},
        {"safety_threshold": 0},
        {"safety_min_weight": 1.1},
        {"dual_clip": 1.0},
        {"dual_clip_participation_mask": 1},
        {"max_future_kl": 0.0},
    ],
)
def test_invalid_configuration(kwargs):
    x = torch.ones(2)
    with pytest.raises(ValueError):
        compute_fipo_influence(x, x, x, future_kl=x, **kwargs)
    with pytest.raises(ValueError):
        _loss(
            **{
                f"fipo_{k}" if k.startswith("clip_") else k: v
                for k, v in kwargs.items()
            }
        )
    if set(kwargs) <= {"gamma", "decay_rate", "chunk_size"}:
        with pytest.raises(ValueError):
            compute_discounted_future_kl(x, **kwargs)


def test_invalid_inputs():
    x, y = torch.ones(2), torch.ones(1)
    for current, old in ((x.long(), x), (x, x.bool())):
        with pytest.raises(ValueError, match="floating-point"):
            compute_fipo_token_kl(current, old)
    with pytest.raises(ValueError, match="floating-point"):
        compute_fipo_influence(x.long(), x, x)
    with pytest.raises(ValueError, match="shape"):
        compute_fipo_token_kl(x, y)
    with pytest.raises(ValueError, match="kl_mode"):
        compute_fipo_token_kl(x, x, "unknown")
    for kwargs in ({"mask": y}, {"participation_mask": y}):
        with pytest.raises(ValueError, match="shape"):
            compute_discounted_future_kl(x, **kwargs)
    with pytest.raises(ValueError, match="dimension"):
        compute_discounted_future_kl(x[0])
    for args in ((x, y, x), (x, x, y), (x[0], x[0], x[0])):
        with pytest.raises(ValueError):
            compute_fipo_influence(*args)
    with pytest.raises(ValueError, match="future_kl"):
        compute_fipo_influence(x, x, x, future_kl=y)
    data = _data(x, x)
    for key in ("advantage", ("tokens", "full")):
        with pytest.raises(ValueError, match="key"):
            _loss()(data.exclude(key))
    with pytest.raises(ValueError, match="dimensions"):
        _loss()(data.set("advantage", x))


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    sys.exit(pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown))
