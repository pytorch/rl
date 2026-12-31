# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import warnings
from functools import partial

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from pyvers import implement_for

from tensordict import TensorDict, TensorDictBase
from tensordict.nn import (
    CompositeDistribution,
    NormalParamExtractor,
    set_composite_lp_aggregate,
)
from torch import autograd, nn
from torch.utils._pytree import tree_map
from torchrl.data import OneHot
from torchrl.modules import (
    IndependentNormal,
    OneHotCategorical,
    OneHotOrdinal,
    Ordinal,
    ReparamGradientStrategy,
    TanhNormal,
    TruncatedNormal,
)
from torchrl.modules.distributions import (
    Delta,
    MaskedCategorical,
    MaskedOneHotCategorical,
    TanhDelta,
)
from torchrl.modules.distributions.continuous import SafeTanhTransform
from torchrl.modules.distributions.discrete import (
    _generate_ordinal_logits,
    LLMMaskedCategorical,
)
from torchrl.modules.distributions.utils import (
    composite_entropy,
    has_analytic_kl,
    rsample_and_log_prob,
    sample_and_log_prob,
)

from torchrl.testing import get_default_devices

_has_scipy = importlib.util.find_spec("scipy", None) is not None


def test_has_analytic_kl_observes_late_registration():
    class FirstDistribution(torch.distributions.Distribution):
        pass

    class SecondDistribution(torch.distributions.Distribution):
        pass

    first = FirstDistribution()
    second = SecondDistribution()
    assert not has_analytic_kl(first, second)

    @torch.distributions.register_kl(FirstDistribution, SecondDistribution)
    def _registered_kl(first, second):
        return torch.zeros(first.batch_shape)

    assert has_analytic_kl(first, second)


@pytest.mark.skipif(torch.__version__ < "2.0", reason="torch 2.0 is required")
@pytest.mark.parametrize("device", get_default_devices())
class TestDelta:
    def test_delta_logprob(self, device):
        x = torch.randn(1000000, 4, device=device, dtype=torch.double)
        d = Delta(x)
        assert d.log_prob(d.mode).shape == x.shape[:-1]
        assert (d.log_prob(d.mode) == float("inf")).all()

    def test_delta_multidimensional_event_shape(self, device):
        param = torch.zeros(2, 3, 4, device=device)
        dist = Delta(param, batch_shape=(2,), event_shape=(3, 4))

        assert dist.log_prob(dist.param).shape == (2,)
        mismatched = dist.param.clone()
        mismatched[1, 0, 0] = 1
        torch.testing.assert_close(
            dist.log_prob(mismatched),
            torch.tensor([float("inf"), -float("inf")], device=device),
        )

        expanded = dist.expand((5, 2))

        assert expanded.param.shape == (5, 2, 3, 4)
        assert expanded.batch_shape == (5, 2)
        assert expanded.event_shape == (3, 4)
        assert expanded.log_prob(expanded.param).shape == (5, 2)
        expanded_mismatched = expanded.param.clone()
        expanded_mismatched[3, 1, 0, 0] = 1
        expected = torch.full((5, 2), float("inf"), device=device)
        expected[3, 1] = -float("inf")
        torch.testing.assert_close(expanded.log_prob(expanded_mismatched), expected)

    @pytest.mark.parametrize("div_up", [1, 2])
    @pytest.mark.parametrize("div_down", [1, 2])
    def test_tanhdelta_logprob(self, device, div_up, div_down):
        x = torch.randn(1000000, 4, device=device, dtype=torch.double)
        d = TanhDelta(x, -1 / div_down, 1.0 / div_up, atol=1e-4, rtol=1e-4)
        xinv = d.transforms[0].inv(d.mode)
        assert d.base_dist._is_equal(xinv).all()
        assert d.log_prob(d.mode).shape == x.shape[:-1]
        assert (d.log_prob(d.mode) == float("inf")).all()

    @pytest.mark.parametrize("div_up", [1, 2])
    @pytest.mark.parametrize("div_down", [1, 2])
    def test_tanhdelta_inv(self, device, div_up, div_down):
        x = torch.randn(1000000, 4, device=device, dtype=torch.double)
        d = TanhDelta(
            x,
            -torch.ones_like(x) / div_down,
            torch.ones_like(x) / div_up,
            atol=1e-4,
            rtol=1e-4,
        )
        xinv = d.transforms[0].inv(d.mode)
        assert d.base_dist._is_equal(xinv).all()
        assert d.log_prob(d.mode).shape == x.shape[:-1]
        assert (d.log_prob(d.mode) == float("inf")).all()

    def test_tanhdelta_inv_ones(self, device):
        # Float32 ``tanh`` saturates well before the ``SafeTanhTransform`` clamp
        # limit (1 - finfo.resolution = 1 - 1e-6), so values where
        # ``|x| > atanh(1 - 1e-6) ≈ 7.25`` cannot roundtrip through inv∘fwd.
        # Seed for determinism and bound the inputs to the non-saturated region.
        torch.manual_seed(0)
        x = torch.randn(1000000, 4, device=device).clamp(-6.0, 6.0)
        d = TanhDelta(x, -torch.ones_like(x), torch.ones_like(x), atol=1e-4, rtol=1e-4)
        xinv = d.transforms[0].inv(d.mode)
        assert d.base_dist._is_equal(xinv).all()
        assert d.log_prob(d.mode).shape == x.shape[:-1]
        assert (d.log_prob(d.mode) == float("inf")).all()


def _map_all(*tensors_or_other, device):
    for t in tensors_or_other:
        if isinstance(t, (torch.Tensor, TensorDictBase)):
            yield t.to(device)
        else:
            yield t


class TestTanhNormal:
    def test_numpy_scalar_bounds_preserve_dtype(self):
        dist = TanhNormal(torch.zeros(3), 0.5, low=np.float64(-2), high=np.float64(3))
        assert dist.low.dtype == dist.high.dtype == torch.float64

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    @pytest.mark.parametrize("update", [False, True])
    def test_cuda_graph_scalar_parameters(self, update):
        loc = torch.zeros(8, 3, device="cuda")

        def sample():
            if update:
                dist = TanhNormal(loc, 0.5, low=-2.0, high=3.0)
                dist.update(loc, 0.75)
            else:
                dist = TanhNormal(loc, torch.ones_like(loc))
            return dist.rsample_and_log_prob()

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            sample()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = sample()
        for seed in (1, 2):
            loc.fill_(0.2 * seed)
            torch.manual_seed(seed)
            expected = sample()
            torch.manual_seed(seed)
            graph.replay()
            torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize(
        "low", [-torch.ones(3), -1, 3 * torch.tensor([-1.0, -2.0, -0.5]), -0.1]
    )
    @pytest.mark.parametrize(
        "high", [torch.ones(3), 1, 3 * torch.tensor([1.0, 2.0, 0.5]), 0.1]
    )
    @pytest.mark.parametrize(
        "vecs",
        [
            (torch.tensor([0.1, 10.0, 5.0]), torch.tensor([0.1, 10.0, 5.0])),
            (torch.zeros(7, 3), torch.ones(7, 3)),
        ],
    )
    @pytest.mark.parametrize(
        "upscale", [torch.ones(3), 1, 3 * torch.tensor([1.0, 2.0, 0.5]), 3]
    )
    @pytest.mark.parametrize("shape", [torch.Size([]), torch.Size([3, 4])])
    @pytest.mark.parametrize("device", get_default_devices())
    def test_tanhnormal(self, low, high, vecs, upscale, shape, device):
        torch.manual_seed(0)
        low, high, vecs, upscale, shape = _map_all(
            low, high, vecs, upscale, shape, device=device
        )
        torch.manual_seed(0)
        d = TanhNormal(
            *vecs,
            upscale=upscale,
            low=low,
            high=high,
        )
        for _ in range(100):
            a = d.rsample(shape)
            assert a.shape[: len(shape)] == shape
            assert (a >= d.low).all()
            assert (a <= d.high).all()
            lp = d.log_prob(a)
            assert torch.isfinite(lp).all()

    @implement_for("torch", None, "2.6.0", compilable=True)
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("low, high", [(-1.0, 1.0), (-2.0, 3.0)])
    @pytest.mark.parametrize("safe_tanh", [False, True])
    @pytest.mark.parametrize("compiled", [False])
    @pytest.mark.parametrize("device", get_default_devices())
    def test_tanhnormal_rsample_and_log_prob(
        self, dtype, low, high, safe_tanh, compiled, device
    ):
        self._test_tanhnormal_rsample_and_log_prob(
            dtype, low, high, safe_tanh, compiled, device
        )

    @implement_for("torch", "2.6.0", compilable=True)
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("low, high", [(-1.0, 1.0), (-2.0, 3.0)])
    @pytest.mark.parametrize("safe_tanh", [False, True])
    @pytest.mark.parametrize("compiled", [False, True])
    @pytest.mark.parametrize("device", get_default_devices())
    def test_tanhnormal_rsample_and_log_prob(  # noqa: F811
        self, dtype, low, high, safe_tanh, compiled, device
    ):
        self._test_tanhnormal_rsample_and_log_prob(
            dtype, low, high, safe_tanh, compiled, device
        )

    def _test_tanhnormal_rsample_and_log_prob(
        self, dtype, low, high, safe_tanh, compiled, device
    ):
        if compiled and sys.version_info >= (3, 14):
            pytest.skip("torch.compile requires Python < 3.14")

        magnitude = 20.0 if dtype is torch.float32 else 40.0
        loc = torch.tensor(
            [[magnitude, -magnitude], [-magnitude, magnitude]],
            dtype=dtype,
            device=device,
            requires_grad=True,
        )
        scale = torch.full_like(loc, 0.1, requires_grad=True)

        def sample_and_log_prob(loc, scale):
            dist = TanhNormal(
                loc=loc,
                scale=scale,
                low=low,
                high=high,
                event_dims=1,
                safe_tanh=safe_tanh,
            )
            return dist.rsample_and_log_prob()

        if compiled:
            sample_and_log_prob = torch.compile(
                sample_and_log_prob, backend="eager", fullgraph=True
            )

        torch.manual_seed(0)
        pre_tanh = torch.distributions.Normal(loc, scale).rsample()
        torch.manual_seed(0)
        sample, log_prob = sample_and_log_prob(loc, scale)
        assert sample.isfinite().all()
        assert (sample >= low).all() and (sample <= high).all()
        tanh_log_det = 2.0 * (math.log(2.0) - pre_tanh - F.softplus(-2.0 * pre_tanh))
        affine_log_det = math.log((high - low) / 2.0)
        expected = (
            torch.distributions.Normal(loc, scale).log_prob(pre_tanh)
            - tanh_log_det
            - affine_log_det
        ).sum(-1)
        torch.testing.assert_close(log_prob, expected)
        log_prob_grads = torch.autograd.grad(log_prob.sum(), (loc, scale))
        expected_grads = torch.autograd.grad(expected.sum(), (loc, scale))
        for actual_grad, expected_grad in zip(log_prob_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad)

    @pytest.mark.parametrize(
        "reparameterize, sample_shape", [(False, ()), (True, (3,))]
    )
    @pytest.mark.parametrize("device", get_default_devices())
    def test_composite_sample_and_log_prob(
        self, reparameterize, sample_shape, monkeypatch, device
    ):
        loc = torch.tensor([[20.0], [-20.0]], device=device, requires_grad=True)
        scale = torch.full_like(loc, 0.1, requires_grad=True)
        params = TensorDict(
            {
                "squashed": TensorDict({"loc": loc, "scale": scale}, batch_size=[2]),
                "normal": TensorDict(
                    {"loc": torch.zeros_like(loc), "scale": torch.ones_like(loc)},
                    batch_size=[2],
                ),
            },
            batch_size=[2],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={
                "squashed": TanhNormal,
                "normal": torch.distributions.Normal,
            },
            name_map={
                "squashed": ("agent", "action"),
                "normal": ("agent", "aux"),
            },
            extra_kwargs={"squashed": {"event_dims": 1}},
        )

        def fail_log_prob(*args, **kwargs):
            raise AssertionError("a freshly sampled TanhNormal was inverse-scored")

        monkeypatch.setattr(TanhNormal, "log_prob", fail_log_prob)
        helper = rsample_and_log_prob if reparameterize else sample_and_log_prob
        torch.manual_seed(0)
        with set_composite_lp_aggregate(False):
            sample, component_log_prob = helper(dist, sample_shape)
        torch.manual_seed(0)
        with set_composite_lp_aggregate(True):
            aggregate_sample, aggregate_log_prob = helper(dist, sample_shape)

        expected_batch = torch.Size(sample_shape) + torch.Size([2])
        assert sample.batch_size == expected_batch
        assert sample["agent", "action"].requires_grad is reparameterize
        torch.testing.assert_close(sample, aggregate_sample)
        assert set(component_log_prob.keys(True, True)) == {
            ("agent", "action_log_prob"),
            ("agent", "aux_log_prob"),
        }
        expected_aggregate = sum(
            component_log_prob.sum(dim="feature").values(True, True)
        )
        torch.testing.assert_close(aggregate_log_prob, expected_aggregate)

        torch.manual_seed(0)
        with set_composite_lp_aggregate(False):
            component_entropy = composite_entropy(dist, 3)
        torch.manual_seed(0)
        with set_composite_lp_aggregate(True):
            aggregate_entropy = composite_entropy(dist, 3)
        assert set(component_entropy.keys(True, True)) == {
            ("agent", "action_entropy"),
            ("agent", "aux_entropy"),
        }
        expected_entropy = sum(component_entropy.sum(dim="feature").values(True, True))
        torch.testing.assert_close(aggregate_entropy, expected_entropy)

        aggregate_log_prob.sum().backward()
        assert loc.grad is not None and loc.grad.isfinite().all()
        assert scale.grad is not None and scale.grad.isfinite().all()

    def test_tanhnormal_log_prob_is_history_independent(self):
        loc = torch.tensor([0.3], requires_grad=True)
        scale = torch.tensor([0.7])
        dist = TanhNormal(loc, scale, event_dims=0)
        torch.manual_seed(0)
        first = dist.rsample()
        dist.rsample()
        cloned = first.detach().clone().requires_grad_()
        first_log_prob = dist.log_prob(first)
        cloned_log_prob = dist.log_prob(cloned)

        torch.testing.assert_close(first_log_prob, cloned_log_prob)
        first_grad = torch.autograd.grad(first_log_prob.sum(), first)[0]
        cloned_grad = torch.autograd.grad(cloned_log_prob.sum(), cloned)[0]
        torch.testing.assert_close(first_grad, cloned_grad)

    def test_tanhnormal_mode(self):
        # Checks that the std of the mode computed by tanh normal is within a certain range
        # when starting from close points

        torch.manual_seed(0)
        # 10 start points with 1000 jitters around that
        # std of the loc is about 1e-4
        loc = torch.randn(10) + torch.randn(1000, 10) / 10000

        t = TanhNormal(loc=loc, scale=0.5, low=-1, high=1, event_dims=0)

        mode = t.get_mode()
        assert mode.shape == loc.shape
        empirical_mode, empirical_mode_lp = torch.zeros_like(loc), -float("inf")
        for v in torch.arange(-1, 1, step=0.01):
            lp = t.log_prob(v.expand_as(t.loc))
            empirical_mode = torch.where(lp > empirical_mode_lp, v, empirical_mode)
            empirical_mode_lp = torch.where(
                lp > empirical_mode_lp, lp, empirical_mode_lp
            )
        assert abs(empirical_mode - mode).max() < 0.1, abs(empirical_mode - mode).max()
        assert mode.shape == loc.shape
        assert (mode.std(0).max() < 0.1).all(), mode.std(0)

    @pytest.mark.parametrize("low, high", [(-1.0, 1.0), (-2.0, 3.0), (5.0, 10.0)])
    def test_tanhnormal_tanh_loc_bounds(self, low, high):
        # tanh_loc squashes the pre-tanh location; the bounds must not shift it
        upscale = 5.0
        loc = torch.tensor([-8.0, -0.5, 0.0, 0.5, 8.0], dtype=torch.double)
        scale = torch.full_like(loc, 0.1)
        dist = TanhNormal(
            loc, scale, upscale=upscale, low=low, high=high, tanh_loc=True
        )
        expected = torch.tensor(
            [
                low
                + (high - low) * (1 + math.tanh(upscale * math.tanh(x / upscale))) / 2
                for x in loc.tolist()
            ],
            dtype=torch.double,
        )
        torch.testing.assert_close(dist.deterministic_sample, expected)

    @pytest.mark.parametrize("event_dims", [0, 1, 2])
    def test_tanhnormal_event_dims(self, event_dims):
        scale = 1
        loc = torch.randn(1, 2, 3, 4)
        t = TanhNormal(loc=loc, scale=scale, event_dims=event_dims)
        sample = t.sample()
        assert sample.shape == loc.shape
        exp_shape = loc.shape[:-event_dims] if event_dims > 0 else loc.shape
        assert t.log_prob(sample).shape == exp_shape, (
            t.log_prob(sample).shape,
            event_dims,
            exp_shape,
        )

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize(
        "callable_scale",
        [torch.ones_like, partial(torch.full_like, fill_value=0.5)],
        ids=["ones_like", "full_like_partial"],
    )
    def test_tanhnormal_callable_scale(self, device, callable_scale):
        """Test that TanhNormal supports callable scale for compile-friendliness.

        Using a callable scale (e.g., torch.ones_like or partial(torch.full_like, fill_value=...))
        avoids explicit device transfers and prevents graph breaks in torch.compile.
        """
        torch.manual_seed(0)
        loc = torch.randn(3, 4, device=device)

        # Create distribution with callable scale
        dist = TanhNormal(loc=loc, scale=callable_scale, low=-1, high=1)

        # Check that the scale was properly resolved
        expected_scale = callable_scale(loc)
        torch.testing.assert_close(dist.scale, expected_scale)

        # Test sampling
        sample = dist.sample()
        assert sample.shape == loc.shape
        assert sample.device == loc.device
        assert (sample >= -1).all()
        assert (sample <= 1).all()

        # Test log_prob
        log_prob = dist.log_prob(sample)
        assert torch.isfinite(log_prob).all()

        # Test rsample with gradient
        loc_grad = torch.randn(3, 4, device=device, requires_grad=True)
        dist_grad = TanhNormal(loc=loc_grad, scale=callable_scale, low=-1, high=1)
        sample_grad = dist_grad.rsample()
        loss = sample_grad.sum()
        loss.backward()
        assert loc_grad.grad is not None
        assert torch.isfinite(loc_grad.grad).all()

    @pytest.mark.parametrize("device", get_default_devices())
    def test_tanhnormal_callable_scale_update(self, device):
        """Test that TanhNormal.update() works with callable scale."""
        torch.manual_seed(0)
        loc = torch.randn(3, 4, device=device)
        callable_scale = torch.ones_like

        dist = TanhNormal(loc=loc, scale=callable_scale, low=-1, high=1)

        # Update with new loc and callable scale
        new_loc = torch.randn(3, 4, device=device)
        dist.update(new_loc, callable_scale)

        # Check that scale was properly resolved
        torch.testing.assert_close(dist.scale, torch.ones_like(new_loc))

        # Verify distribution works after update
        sample = dist.sample()
        assert sample.shape == new_loc.shape
        assert torch.isfinite(dist.log_prob(sample)).all()


class TestIndependentNormal:
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize(
        "callable_scale",
        [torch.ones_like, partial(torch.full_like, fill_value=0.5)],
        ids=["ones_like", "full_like_partial"],
    )
    def test_independentnormal_callable_scale(self, device, callable_scale):
        """Test that IndependentNormal supports callable scale for compile-friendliness.

        Using a callable scale (e.g., torch.ones_like or partial(torch.full_like, fill_value=...))
        avoids explicit device transfers and prevents graph breaks in torch.compile.
        """
        torch.manual_seed(0)
        loc = torch.randn(3, 4, device=device)

        # Create distribution with callable scale
        dist = IndependentNormal(loc=loc, scale=callable_scale)

        # Check that the scale was properly resolved
        expected_scale = callable_scale(loc)
        torch.testing.assert_close(dist.base_dist.scale, expected_scale)

        # Test sampling
        sample = dist.sample()
        assert sample.shape == loc.shape
        assert sample.device == loc.device

        # Test log_prob
        log_prob = dist.log_prob(sample)
        assert torch.isfinite(log_prob).all()

        # Test rsample with gradient
        loc_grad = torch.randn(3, 4, device=device, requires_grad=True)
        dist_grad = IndependentNormal(loc=loc_grad, scale=callable_scale)
        sample_grad = dist_grad.rsample()
        loss = sample_grad.sum()
        loss.backward()
        assert loc_grad.grad is not None
        assert torch.isfinite(loc_grad.grad).all()

    @pytest.mark.parametrize("device", get_default_devices())
    def test_independentnormal_callable_scale_update(self, device):
        """Test that IndependentNormal.update() works with callable scale."""
        torch.manual_seed(0)
        loc = torch.randn(3, 4, device=device)
        callable_scale = torch.ones_like

        dist = IndependentNormal(loc=loc, scale=callable_scale)

        # Update with new loc and callable scale
        new_loc = torch.randn(3, 4, device=device)
        dist.update(new_loc, callable_scale)

        # Check that scale was properly resolved
        torch.testing.assert_close(dist.base_dist.scale, torch.ones_like(new_loc))

        # Verify distribution works after update
        sample = dist.sample()
        assert sample.shape == new_loc.shape
        assert torch.isfinite(dist.log_prob(sample)).all()

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("scale_type", ["tensor", "float", "callable"])
    def test_independentnormal_scale_types(self, device, scale_type):
        """Test that IndependentNormal supports all scale types: tensor, float, callable."""
        torch.manual_seed(0)
        loc = torch.randn(3, 4, device=device)

        if scale_type == "tensor":
            scale = torch.ones(3, 4, device=device)
        elif scale_type == "float":
            scale = 1.0
        else:  # callable
            scale = torch.ones_like

        dist = IndependentNormal(loc=loc, scale=scale)

        # Test sampling
        sample = dist.sample()
        assert sample.shape == loc.shape
        assert sample.device == loc.device

        # Test log_prob
        log_prob = dist.log_prob(sample)
        assert torch.isfinite(log_prob).all()

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("scale_type", ["tensor", "float", "callable"])
    def test_tanhnormal_scale_types(self, device, scale_type):
        """Test that TanhNormal supports all scale types: tensor, float, callable."""
        torch.manual_seed(0)
        loc = torch.randn(3, 4, device=device)

        if scale_type == "tensor":
            scale = torch.ones(3, 4, device=device)
        elif scale_type == "float":
            scale = 1.0
        else:  # callable
            scale = torch.ones_like

        dist = TanhNormal(loc=loc, scale=scale, low=-1, high=1)

        # Test sampling
        sample = dist.sample()
        assert sample.shape == loc.shape
        assert sample.device == loc.device
        assert (sample >= -1).all()
        assert (sample <= 1).all()

        # Test log_prob
        log_prob = dist.log_prob(sample)
        assert torch.isfinite(log_prob).all()


class TestTruncatedNormal:
    def test_log_prob_fullgraph(self):
        dist = TruncatedNormal(torch.zeros(3, 2), torch.ones(3, 2))
        value = torch.tensor(
            [[0.25, -0.5], [-1.25, 0.1], [0.4, 1.25]], requires_grad=True
        )
        eager = dist.log_prob(value)
        compiled = torch.compile(dist.log_prob, backend="aot_eager", fullgraph=True)(
            value
        )

        standard_normal = torch.distributions.Normal(0.0, 1.0)
        normalizer = standard_normal.cdf(torch.tensor(1.0)) - standard_normal.cdf(
            torch.tensor(-1.0)
        )
        expected = (standard_normal.log_prob(value[0]) - normalizer.log()).sum()
        torch.testing.assert_close(compiled, eager)
        torch.testing.assert_close(compiled[0], expected)
        assert torch.isneginf(compiled[1:]).all()
        grad = torch.autograd.grad(compiled[0], value)[0]
        torch.testing.assert_close(
            grad, torch.tensor([[-0.25, 0.5], [0.0, 0.0], [0.0, 0.0]])
        )

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
    @pytest.mark.parametrize("tensor_bounds", [False, True])
    def test_truncnormal_rsample_dtype(self, device, dtype, tensor_bounds):
        torch.manual_seed(0)
        loc = torch.zeros(3, device=device, dtype=dtype, requires_grad=True)
        scale = torch.ones(3, device=device, dtype=dtype, requires_grad=True)
        if tensor_bounds:
            low = torch.full_like(loc, -1)
            high = torch.full_like(loc, 1)
        else:
            low = -1.0
            high = 1.0

        dist = TruncatedNormal(loc, scale, low=low, high=high)
        sample = dist.rsample((4,))

        assert sample.dtype == dtype
        assert sample.isfinite().all()
        sample.sum().backward()
        for grad in (loc.grad, scale.grad):
            assert grad is not None and grad.dtype == dtype
            assert grad.isfinite().all()

    @pytest.mark.parametrize(
        "min", [-torch.ones(3), -1, 3 * torch.tensor([-1.0, -2.0, -0.5]), -0.1]
    )
    @pytest.mark.parametrize(
        "max", [torch.ones(3), 1, 3 * torch.tensor([1.0, 2.0, 0.5]), 0.1]
    )
    @pytest.mark.parametrize(
        "vecs",
        [
            (torch.tensor([0.1, 10.0, 5.0]), torch.tensor([0.1, 10.0, 5.0])),
            (torch.zeros(7, 3), torch.ones(7, 3)),
        ],
    )
    @pytest.mark.parametrize(
        "upscale", [torch.ones(3), 1, 3 * torch.tensor([1.0, 2.0, 0.5]), 3]
    )
    @pytest.mark.parametrize("shape", [torch.Size([]), torch.Size([3, 4])])
    @pytest.mark.parametrize("device", get_default_devices())
    def test_truncnormal(self, min, max, vecs, upscale, shape, device):
        torch.manual_seed(0)
        *vecs, min, max, vecs, upscale = tree_map(
            lambda t: torch.as_tensor(t, device=device),
            (*vecs, min, max, vecs, upscale),
        )
        assert all(t.device == device for t in vecs)
        d = TruncatedNormal(
            *vecs,
            upscale=upscale,
            low=min,
            high=max,
        )
        assert d.device == device
        for _ in range(100):
            a = d.rsample(shape)
            assert a.device == device
            assert a.shape[: len(shape)] == shape
            assert (a >= d.low).all()
            assert (a <= d.high).all()
            lp = d.log_prob(a)
            assert torch.isfinite(lp).all()
        oob_min = d.low.expand((*d.batch_shape, *d.event_shape)) - 1e-2
        assert not torch.isfinite(d.log_prob(oob_min)).any()
        oob_max = d.high.expand((*d.batch_shape, *d.event_shape)) + 1e-2
        assert not torch.isfinite(d.log_prob(oob_max)).any()

    @pytest.mark.skipif(not _has_scipy, reason="scipy not installed")
    def test_truncnormal_against_scipy(self):
        from scipy.stats import truncnorm as sp_truncnorm

        # torchrl version
        x = torch.linspace(-1.5, 2.5, 1000).view(-1, 1, 1)
        mu = torch.tensor([0.0], requires_grad=True)
        sigma = torch.tensor([1.0], requires_grad=True)
        high = 2
        low = -1
        log_pi_x = TruncatedNormal(
            mu, sigma, low=low, high=high, tanh_loc=False
        ).log_prob(x)
        pi_x = torch.exp(log_pi_x)
        log_pi_x.backward(torch.ones_like(log_pi_x))
        # plot pi_x
        x_numpy = x.view(-1).detach().numpy()
        pi_x = pi_x.view(-1).detach()

        # scipy version
        sigma = sigma.item()
        mu = mu.item()

        U, L = (high - mu) / sigma, (low - mu) / sigma
        scipy_truncnorm = sp_truncnorm(L, U, loc=mu, scale=sigma)
        pdf_scypi_truncnorm = scipy_truncnorm.pdf(x_numpy)

        torch.testing.assert_close(
            pi_x, torch.as_tensor(pdf_scypi_truncnorm, dtype=torch.float32)
        )

    @pytest.mark.parametrize(
        "min", [-torch.ones(3), -1, 3 * torch.tensor([-1.0, -2.0, -0.5]), -0.1]
    )
    @pytest.mark.parametrize(
        "max", [torch.ones(3), 1, 3 * torch.tensor([1.0, 2.0, 0.5]), 0.1]
    )
    @pytest.mark.parametrize(
        "vecs",
        [
            (torch.tensor([0.1, 10.0, 5.0]), torch.tensor([0.1, 10.0, 5.0])),
            (torch.zeros(7, 3), torch.ones(7, 3)),
        ],
    )
    @pytest.mark.parametrize(
        "upscale", [torch.ones(3), 1, 3 * torch.tensor([1.0, 2.0, 0.5]), 3]
    )
    @pytest.mark.parametrize("shape", [torch.Size([]), torch.Size([3, 4])])
    @pytest.mark.parametrize("device", get_default_devices())
    def test_truncnormal_mode(self, min, max, vecs, upscale, shape, device):
        torch.manual_seed(0)
        min, max, vecs, upscale, shape = _map_all(
            min, max, vecs, upscale, shape, device=device
        )
        d = TruncatedNormal(
            *vecs,
            upscale=upscale,
            low=min,
            high=max,
        )
        assert d.mode is not None
        assert d.entropy() is not None
        assert d.mean is not None


@pytest.mark.parametrize(
    "batch_size",
    [
        (3,),
        (
            5,
            7,
        ),
    ],
)
@pytest.mark.parametrize("device", get_default_devices())
@pytest.mark.parametrize(
    "scale_mapping",
    [
        "exp",
        "biased_softplus_1.0",
        "biased_softplus_0.11",
        "biased_softplus_1.0_1e-6",
        "expln",
        "relu",
        "softplus",
        "raise_error",
    ],
)
def test_normal_mapping(batch_size, device, scale_mapping, action_dim=11, state_dim=3):
    torch.manual_seed(0)
    for _ in range(100):
        module = nn.LazyLinear(2 * action_dim).to(device)
        if scale_mapping != "raise_error":
            module = nn.Sequential(
                module, NormalParamExtractor(scale_mapping=scale_mapping)
            ).to(device)
            loc, scale = module(torch.randn(*batch_size, state_dim, device=device))
            assert (scale > 0).all()
        else:
            with pytest.raises(
                NotImplementedError, match="Unknown mapping " "raise_error"
            ):
                module = nn.Sequential(
                    module, NormalParamExtractor(scale_mapping=scale_mapping)
                ).to(device)
                loc, scale = module(torch.randn(*batch_size, state_dim, device=device))


@pytest.mark.parametrize("shape", [torch.Size([]), torch.Size([3, 4])])
@pytest.mark.parametrize("device", get_default_devices())
def test_categorical(shape, device):
    torch.manual_seed(0)
    for i in range(100):
        logits = i * torch.randn(10)
        dist = OneHotCategorical(logits=logits)
        s = dist.sample(shape)
        assert s.shape[: len(shape)] == shape
        assert s.shape[-1] == logits.shape[-1]
        assert (s.sum(-1) == 1).all()
        assert torch.isfinite(dist.log_prob(s)).all()


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_tanhtrsf(dtype):
    torch.manual_seed(0)
    trsf = SafeTanhTransform()
    some_big_number = (
        torch.randn(10, dtype=dtype).sign() * torch.randn(10, dtype=dtype).pow(2) * 1e6
    )
    some_other_number = trsf(some_big_number)
    assert torch.isfinite(some_other_number).all()
    assert (some_big_number.sign() == some_other_number.sign()).all()

    ones = torch.ones(2, dtype=dtype)
    ones[1] = -1
    some_big_number = trsf.inv(ones)
    assert torch.isfinite(some_big_number).all()
    assert (some_big_number.sign() == ones.sign()).all()


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_tanhtrsf_grad(dtype):
    torch.manual_seed(0)
    trsf = SafeTanhTransform()
    x = torch.randn(100, requires_grad=True)
    y1 = trsf(x)
    y2 = x.tanh()
    g1 = autograd.grad(y1.sum(), x, retain_graph=True)[0]
    g2 = autograd.grad(y2.sum(), x, retain_graph=True)[0]
    torch.testing.assert_close(g1, g2)


class TestMaskedCategorical:
    def test_errs(self):
        with pytest.raises(
            ValueError,
            match="Either `probs` or `logits` must be specified, but not both",
        ):
            MaskedCategorical(
                logits=torch.tensor(()), probs=torch.tensor(()), mask=torch.tensor(())
            )
        with pytest.raises(ValueError, match="must be provided"):
            MaskedCategorical(probs=torch.tensor(()), mask=None)
        with pytest.raises(ValueError, match="must be provided"):
            MaskedCategorical(
                probs=torch.tensor(()), mask=torch.tensor(()), indices=torch.tensor(())
            )

    @pytest.mark.parametrize("neg_inf", [-float(10.0), -float("inf")])
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("sparse", [True, False], ids=["sparse", "dense"])
    @pytest.mark.parametrize("logits", [True, False], ids=["logits", "probs"])
    def test_construction(self, neg_inf, sparse, logits, device):
        torch.manual_seed(0)
        logits_vals = torch.randn(4, device=device) / 100  # almost equal probabilities
        if logits:
            logits = logits_vals
            probs = None
        else:
            probs = logits_vals.softmax(-1)
            logits = None

        if sparse:
            indices = torch.tensor([0, 2, 3], device=device)
            mask = None
        else:
            mask = torch.tensor([True, False, True, True], device=device)
            indices = None
        dist = MaskedCategorical(
            logits=logits, probs=probs, indices=indices, mask=mask, neg_inf=neg_inf
        )
        for _ in range(10):
            sample = dist.sample((100,))
            assert not (sample == 1).any()
            assert torch.isfinite(dist.log_prob(sample)).all()
            assert sample.device == device

        if neg_inf == -float("inf"):
            assert (dist.log_prob(torch.ones_like(sample)) == neg_inf).all()
        else:
            assert (dist.log_prob(torch.ones_like(sample)) > -float("inf")).all()

    @pytest.mark.parametrize("neg_inf", [-float(10.0), -float("inf")])
    @pytest.mark.parametrize("sparse", [True, False])
    @pytest.mark.parametrize("logits", [True, False])
    def test_backprop(self, neg_inf, sparse, logits):
        torch.manual_seed(0)
        logits_vals = (
            torch.randn(4).div_(100).requires_grad_()
        )  # almost equal probabilities
        if logits:
            logits = logits_vals
            probs = None
        else:
            probs = logits_vals.softmax(-1)
            logits = None

        if sparse:
            indices = torch.tensor([0, 2, 3])
            mask = None
        else:
            mask = torch.tensor([True, False, True, True])
            indices = None
        dist = MaskedCategorical(
            logits=logits, probs=probs, indices=indices, mask=mask, neg_inf=neg_inf
        )
        sample = dist.sample((100,))
        lp = dist.log_prob(sample)
        lp.sum().backward()
        assert logits_vals.grad is not None

    @pytest.mark.parametrize("neg_inf", [-1e20, float("-inf")])
    def test_sample(self, neg_inf: float) -> None:
        torch.manual_seed(0)
        logits = torch.randn(4)
        probs = F.softmax(logits, dim=-1)
        mask = torch.tensor([True, False, True, True])
        ref_probs = probs.masked_fill(~mask, 0.0)
        ref_probs /= ref_probs.sum(dim=-1, keepdim=True)

        dist = MaskedCategorical(
            probs=probs,
            mask=mask,
            neg_inf=neg_inf,
        )
        num_samples = 10000
        samples = dist.sample([num_samples])
        sample_probs = torch.bincount(samples) / num_samples
        torch.testing.assert_close(sample_probs, ref_probs, rtol=1e-5, atol=1e-2)

    @pytest.mark.parametrize("sparse", [False, True])
    @pytest.mark.parametrize("neg_inf", [-1e20, float("-inf")])
    def test_entropy(self, neg_inf: float, sparse: bool) -> None:
        torch.manual_seed(0)
        logits = torch.randn(4)
        probs = F.softmax(logits, dim=-1)
        mask = torch.tensor([True, False, True, True])
        ref_probs = probs.masked_fill(~mask, 0.0)
        ref_probs /= ref_probs.sum(dim=-1, keepdim=True)
        indices = mask.nonzero(as_tuple=True)[0]
        dist = MaskedCategorical(
            probs=probs,
            mask=mask if not sparse else None,
            indices=indices if sparse else None,
            neg_inf=neg_inf,
        )
        assert dist.entropy().isfinite().all()
        lp = torch.log(ref_probs)
        lp = lp.masked_fill(~mask, -1e20)
        entropy = lp * lp.exp()
        entropy = -entropy.sum(dim=-1)
        torch.testing.assert_close(dist.entropy(), entropy)

    @pytest.mark.parametrize("neg_inf", [-1e20, float("-inf")])
    def test_sample_sparse(self, neg_inf: float) -> None:
        torch.manual_seed(0)
        logits = torch.randn(4)
        probs = F.softmax(logits, dim=-1)
        mask = torch.tensor([True, False, True, True])
        indices = torch.tensor([0, 2, 3])
        ref_probs = probs.masked_fill(~mask, 0.0)
        ref_probs /= ref_probs.sum(dim=-1, keepdim=True)

        dist = MaskedCategorical(
            logits=logits,
            indices=indices,
            neg_inf=neg_inf,
        )
        num_samples = 10000
        samples = dist.sample([num_samples])
        sample_probs = torch.bincount(samples) / num_samples
        torch.testing.assert_close(sample_probs, ref_probs, rtol=1e-5, atol=1e-2)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("batch_shape", [(), (2,), (2, 3), (2, 3, 4)])
    @pytest.mark.parametrize("sample_shape", [(), (5,), (2, 3)])
    @pytest.mark.parametrize("use_probs", [False, True])
    def test_sparse_sample_batch_shapes(
        self, device, batch_shape, sample_shape, use_probs
    ):
        torch.manual_seed(0)
        logits = torch.randn(*batch_shape, 5, device=device)
        indices = torch.tensor([3, 0, 2], device=device).expand(*batch_shape, 3)
        params = {"probs": logits.softmax(-1)} if use_probs else {"logits": logits}
        dist = MaskedCategorical(**params, indices=indices)
        compact = torch.distributions.Categorical(logits=logits.gather(-1, indices))

        torch.manual_seed(1)
        sample = dist.sample(sample_shape)
        torch.manual_seed(1)
        compact_sample = compact.sample(sample_shape)
        expected = (
            indices.expand(*sample_shape, *batch_shape, 3)
            .gather(-1, compact_sample.unsqueeze(-1))
            .squeeze(-1)
        )
        assert sample.shape == torch.Size(sample_shape + batch_shape)
        torch.testing.assert_close(sample, expected)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("batch_shape", [(), (2,), (2, 3), (2, 3, 4)])
    @pytest.mark.parametrize("sample_shape", [(), (5,), (2, 3)])
    @pytest.mark.parametrize("use_cross_entropy", [False, True])
    def test_sparse_log_prob_batch_shapes(
        self, device, batch_shape, sample_shape, use_cross_entropy
    ):
        torch.manual_seed(0)
        logits = torch.randn(*batch_shape, 5, device=device, requires_grad=True)
        ref_logits = logits.detach().clone().requires_grad_()
        # Transposing the batch axes leaves the action indices non-contiguous.
        indices = torch.tensor([3, 0, 2], device=device).expand(*batch_shape, 3)
        if len(batch_shape) > 1:
            indices = indices.transpose(0, 1).contiguous().transpose(0, 1)
        dist = MaskedCategorical(
            logits=logits, indices=indices, use_cross_entropy=use_cross_entropy
        )
        compact = torch.distributions.Categorical(logits=ref_logits.gather(-1, indices))
        compact_sample = compact.sample(sample_shape)
        sample = (
            indices.expand(*sample_shape, *batch_shape, 3)
            .gather(-1, compact_sample.unsqueeze(-1))
            .squeeze(-1)
        )
        # Interleaving storage exercises non-contiguous values without changing shape.
        sample = torch.stack((sample, sample), -1)[..., 0]
        actual = dist.log_prob(sample)
        expected = compact.log_prob(compact_sample)
        assert actual.shape == torch.Size(sample_shape + batch_shape)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(logits.grad, ref_logits.grad)
        invalid = torch.ones_like(sample)
        assert torch.isneginf(dist.log_prob(invalid)).all()

    @pytest.mark.parametrize("use_cross_entropy", [False, True])
    def test_sparse_log_prob_broadcast_and_compile(self, use_cross_entropy):
        logits = torch.randn(2, 3, 4, 5)
        indices = torch.tensor([3, 0, 2]).expand(2, 3, 4, 3)
        dist = MaskedCategorical(
            logits=logits, indices=indices, use_cross_entropy=use_cross_entropy
        )
        reference = torch.distributions.Categorical(logits=logits.gather(-1, indices))
        expected = reference.log_prob(torch.tensor(1))
        torch.testing.assert_close(dist.log_prob(torch.tensor(0)), expected)
        value = torch.tensor(0).expand(5, 2, 3, 4)
        expected = expected.expand(5, 2, 3, 4)
        torch.testing.assert_close(dist.log_prob(value), expected)
        compiled = torch.compile(dist.log_prob, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(value), expected)

    def test_sparse_mode_uses_original_indices(self) -> None:
        logits = torch.tensor([[0.0, 1.0, 10.0, 2.0], [0.0, 9.0, 1.0, 8.0]])
        indices = torch.tensor([[0, 2], [1, 3]])
        dist = MaskedCategorical(logits=logits, indices=indices)
        expected = torch.tensor([2, 1])

        torch.testing.assert_close(dist.mode, expected)
        torch.testing.assert_close(dist.deterministic_sample, expected)
        assert torch.isfinite(dist.log_prob(dist.mode)).all()

    @pytest.mark.parametrize("neg_inf", [-1e20, float("-inf")])
    @pytest.mark.parametrize("sparse", [False, True])
    @pytest.mark.parametrize("ndim", [2, 1, 3])
    def test_crossentropy(self, sparse: bool, neg_inf: float, ndim: int):
        torch.manual_seed(0)
        logits = torch.randn(4).log_softmax(dim=-1)
        # probs = logits.exp()
        mask = torch.tensor([True, False, True, True])
        indices = torch.tensor([0, 2, 3])

        if ndim >= 2:
            mask = mask.unsqueeze(0)
            logits = logits.unsqueeze(0)
            indices = indices.unsqueeze(0)
        if ndim == 3:
            mask = mask.unsqueeze(0)
            logits = logits.unsqueeze(0)
            indices = indices.unsqueeze(0)

        dist_ce = MaskedCategorical(
            logits=logits,
            neg_inf=neg_inf,
            mask=mask if not sparse else None,
            indices=indices if sparse else None,
            use_cross_entropy=True,
        )
        dist = MaskedCategorical(
            logits=logits,
            neg_inf=neg_inf,
            mask=mask if not sparse else None,
            indices=indices if sparse else None,
            use_cross_entropy=False,
        )
        data = torch.tensor(0)
        if ndim >= 2:
            data = data.unsqueeze(0)
        if ndim == 3:
            data = data.unsqueeze(0)
        torch.testing.assert_close(dist.log_prob(data), dist_ce.log_prob(data))

    def test_cross_entropy_random(self):
        torch.manual_seed(0)
        logits = torch.randn(4)
        probs = F.softmax(logits, dim=-1)
        mask = torch.tensor([True, False, True, True])
        indices = torch.tensor([0, 2, 3])
        ref_probs = probs.masked_fill(~mask, 0.0)
        ref_probs /= ref_probs.sum(dim=-1, keepdim=True)

        dist0 = MaskedCategorical(
            logits=logits,
            indices=indices,
            use_cross_entropy=True,
        )
        dist1 = MaskedCategorical(
            logits=logits,
            indices=indices,
            use_cross_entropy=False,
        )
        r = dist0.sample()
        lp0 = dist0.log_prob(r)
        lp1 = dist1.log_prob(r)
        torch.testing.assert_close(lp0, lp1)

    def test_crossentropy_batch(self) -> None:
        batch_size = (
            2,
            3,
            4,
        )  # typical tensor shape [N, T, A] ie, (batch_size, sequence_length, num_agents)

        masks = torch.tensor([[True, False, True, False, True]], dtype=torch.bool)
        logits = torch.randn((5,)).expand(
            *batch_size, -1
        )  # has shape [N, T, A, num_actions] during train
        action = torch.tensor(0, dtype=torch.long).expand(
            *batch_size
        )  # has shape [N, T, A] during train

        fixed_cat = MaskedCategorical(
            logits=logits, mask=masks, use_cross_entropy=False
        )
        lp0 = fixed_cat.log_prob(action)

        cat = MaskedCategorical(logits=logits, mask=masks, use_cross_entropy=True)
        lp1 = cat.log_prob(action)
        torch.testing.assert_close(lp0, lp1)

    @pytest.mark.parametrize("sparse", [True, False])
    def test_log_prob_no_deprecated_reduce_kwarg(self, sparse: bool) -> None:
        # Non-regression test: MaskedCategorical.log_prob with use_cross_entropy=True
        # must call F.cross_entropy with `reduction="none"`, not the deprecated
        # `reduce=False` alias which emits a UserWarning under newer torch versions.
        torch.manual_seed(0)
        logits = torch.randn(1, 4).log_softmax(dim=-1)
        mask = torch.tensor([[True, False, True, True]])
        indices = torch.tensor([[0, 2, 3]])
        dist = MaskedCategorical(
            logits=logits,
            mask=None if sparse else mask,
            indices=indices if sparse else None,
            use_cross_entropy=True,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error",
                category=UserWarning,
                message=r".*size_average and reduce args.*",
            )
            dist.log_prob(torch.tensor([0]))


class TestOneHotCategorical:
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("batch_shape", [(), (2,), (2, 3)])
    @pytest.mark.parametrize("use_probs", [False, True])
    def test_tied_mode(self, batch_shape, use_probs, device):
        logits = torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 2.0, 2.0], [0.0, 1.0, 2.0]], device=device
        )
        logits = logits.expand(*batch_shape, 3, 3)
        params = {"probs": logits.softmax(-1)} if use_probs else {"logits": logits}
        dist = OneHotCategorical(**params)
        expected = F.one_hot(torch.tensor([0, 1, 2], device=device), 3).expand(
            *batch_shape, 3, 3
        )
        torch.testing.assert_close(dist.mode, expected)
        torch.testing.assert_close(dist.deterministic_sample, expected)
        torch.testing.assert_close(
            dist.log_prob(dist.mode),
            torch.distributions.Categorical(**params).log_prob(expected.argmax(-1)),
        )

    def test_ordinal_tied_mode(self):
        dist = OneHotOrdinal(torch.zeros(3))
        expected = torch.tensor([1, 0, 0])
        torch.testing.assert_close(dist.mode, expected)
        torch.testing.assert_close(dist.deterministic_sample, expected)

    @pytest.mark.parametrize("mask_type", ["unmasked", "dense"])
    def test_tied_mode_compile(self, mask_type):
        logits = torch.zeros(3)
        if mask_type == "unmasked":
            dist = OneHotCategorical(logits=logits)
            expected = torch.tensor([1, 0, 0])
        else:
            dist = MaskedOneHotCategorical(
                logits=logits, mask=torch.tensor([True, False, True])
            )
            expected = torch.tensor([1, 0, 0])
        torch.testing.assert_close(dist.mode, expected)
        compiled = torch.compile(lambda: dist.mode, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(), expected)

    def test_one_hot(self):
        torch.manual_seed(0)
        logits = torch.randn(1, 10)
        torch.manual_seed(0)
        d = OneHotCategorical(logits=logits)
        s_a = d.sample((1,))
        torch.manual_seed(0)
        d = OneHotCategorical(probs=torch.softmax(logits, -1))
        s_b = d.sample((1,))
        torch.testing.assert_close(s_a, s_b)
        assert s_a.dtype == torch.long
        assert s_b.dtype == torch.long
        assert s_a.sum(-1) == 1
        assert s_b.sum(-1) == 1
        assert s_a.shape[-1] == 10
        assert s_b.shape[-1] == 10

    @pytest.mark.parametrize(
        "reparam",
        (ReparamGradientStrategy.PassThrough, ReparamGradientStrategy.RelaxedOneHot),
    )
    def test_reparam(self, reparam):
        torch.manual_seed(0)
        logits = torch.randn(1, 10, requires_grad=True)
        torch.manual_seed(0)
        d = OneHotCategorical(logits=logits, grad_method=reparam)
        s_a = d.rsample((1,))
        torch.manual_seed(0)
        d = OneHotCategorical(probs=torch.softmax(logits, -1), grad_method=reparam)
        s_b = d.rsample((1,))
        s_a[s_a.detach().bool()].sum().backward()
        assert logits.grad is not None and logits.grad.norm() > 0
        logits.grad = None
        s_b[s_b.detach().bool()].sum().backward()
        assert logits.grad is not None and logits.grad.norm() > 0

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("dist_cls", [OneHotCategorical, OneHotOrdinal])
    def test_log_prob_spec_sample(self, dist_cls, device):
        dist = dist_cls(torch.randn(4, 3, device=device))
        action = OneHot(3, device=device).rand((4,))
        assert action.dtype == torch.bool
        torch.testing.assert_close(dist.log_prob(action), dist.log_prob(action.long()))


class TestMaskedOneHotCategorical:
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("sparse", [True, False])
    def test_log_prob_spec_sample(self, sparse, device):
        logits = torch.randn(4, 3, device=device)
        mask = torch.tensor([True, False, True], device=device).expand(4, 3)
        if sparse:
            indices = torch.tensor([0, 2], device=device).expand(4, 2)
            dist = MaskedOneHotCategorical(logits=logits, indices=indices)
        else:
            dist = MaskedOneHotCategorical(logits=logits, mask=mask)
        action = OneHot(3, shape=(4, 3), device=device, mask=mask).rand()
        assert action.dtype == torch.bool
        torch.testing.assert_close(dist.log_prob(action), dist.log_prob(action.long()))

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("batch_shape", [(), (2,), (2, 3)])
    @pytest.mark.parametrize("use_probs", [False, True])
    @pytest.mark.parametrize("sparse", [False, True])
    def test_tied_mode(self, batch_shape, use_probs, sparse, device):
        logits = torch.tensor(
            [[2.0, 9.0, 2.0, 0.0], [0.0, 9.0, 1.0, 2.0]], device=device
        )
        logits = logits.expand(*batch_shape, 2, 4)
        params = {"probs": logits.softmax(-1)} if use_probs else {"logits": logits}
        if sparse:
            params["indices"] = torch.tensor([2, 0, 3], device=device).expand(
                *batch_shape, 2, 3
            )
            expected_indices = torch.tensor([2, 3], device=device)
        else:
            params["mask"] = torch.tensor(
                [True, False, True, True], device=device
            ).expand(*batch_shape, 2, 4)
            expected_indices = torch.tensor([0, 3], device=device)
        dist = MaskedOneHotCategorical(**params)
        expected = F.one_hot(expected_indices, 4).expand(*batch_shape, 2, 4)
        torch.testing.assert_close(dist.mode, expected)
        torch.testing.assert_close(dist.deterministic_sample, expected)

    def test_errs(self):
        with pytest.raises(
            ValueError,
            match="Either `probs` or `logits` must be specified, but not both",
        ):
            MaskedOneHotCategorical(
                logits=torch.tensor(()), probs=torch.tensor(()), mask=torch.tensor(())
            )
        with pytest.raises(ValueError, match="must be provided"):
            MaskedOneHotCategorical(probs=torch.tensor(()), mask=None)
        with pytest.raises(ValueError, match="must be provided"):
            MaskedOneHotCategorical(
                probs=torch.tensor(()), mask=torch.tensor(()), indices=torch.tensor(())
            )

    @pytest.mark.parametrize("neg_inf", [-float(10.0), -float("inf")])
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("sparse", [True, False])
    @pytest.mark.parametrize("logits", [True, False])
    def test_construction(self, neg_inf, sparse, logits, device):
        torch.manual_seed(0)
        logits_vals = torch.randn(4, device=device) / 100  # almost equal probabilities
        if logits:
            logits = logits_vals
            probs = None
        else:
            probs = logits_vals.softmax(-1)
            logits = None

        if sparse:
            indices = torch.tensor([0, 2, 3], device=device)
            mask = None
        else:
            mask = torch.tensor([True, False, True, True], device=device)
            indices = None
        dist = MaskedOneHotCategorical(
            logits=logits, probs=probs, indices=indices, mask=mask, neg_inf=neg_inf
        )
        dist_categ = MaskedCategorical(
            logits=logits, probs=probs, indices=indices, mask=mask, neg_inf=neg_inf
        )
        for _ in range(10):
            sample = dist.sample((100,))
            assert not sample[..., 1].any()
            assert torch.isfinite(dist.log_prob(sample)).all()
            torch.testing.assert_close(
                dist.log_prob(sample), dist_categ.log_prob(sample.argmax(-1))
            )
            assert sample.device == device

        sample_unfeasible = torch.zeros_like(sample)
        sample_unfeasible[..., 1] = 1
        if neg_inf == -float("inf"):
            assert (dist.log_prob(sample_unfeasible) == neg_inf).all()
        else:
            assert (dist.log_prob(sample_unfeasible) > -float("inf")).all()

    @pytest.mark.parametrize("neg_inf", [-float(10.0), -float("inf")])
    @pytest.mark.parametrize("sparse", [True, False])
    @pytest.mark.parametrize("logits", [True, False])
    def test_backprop(self, neg_inf, sparse, logits):
        torch.manual_seed(0)
        logits_vals = (
            torch.randn(4).div_(100).requires_grad_()
        )  # almost equal probabilities
        if logits:
            logits = logits_vals
            probs = None
        else:
            probs = logits_vals.softmax(-1)
            logits = None

        if sparse:
            indices = torch.tensor([0, 2, 3])
            mask = None
        else:
            mask = torch.tensor([True, False, True, True])
            indices = None
        dist = MaskedOneHotCategorical(
            logits=logits, probs=probs, indices=indices, mask=mask, neg_inf=neg_inf
        )
        sample = dist.sample((100,))
        lp = dist.log_prob(sample)
        lp.sum().backward()
        assert logits_vals.grad is not None

    @pytest.mark.parametrize("neg_inf", [-1e20, float("-inf")])
    def test_sample(self, neg_inf: float) -> None:
        torch.manual_seed(0)
        logits = torch.randn(4)
        probs = F.softmax(logits, dim=-1)
        mask = torch.tensor([True, False, True, True])
        ref_probs = probs.masked_fill(~mask, 0.0)
        ref_probs /= ref_probs.sum(dim=-1, keepdim=True)

        dist = MaskedOneHotCategorical(
            probs=probs,
            mask=mask,
            neg_inf=neg_inf,
        )
        num_samples = 10000
        samples = dist.sample([num_samples]).argmax(-1)
        sample_probs = torch.bincount(samples) / num_samples
        torch.testing.assert_close(sample_probs, ref_probs, rtol=1e-5, atol=1e-2)

    def test_sparse_mode_uses_original_indices(self) -> None:
        logits = torch.tensor([[0.0, 1.0, 10.0, 2.0], [0.0, 9.0, 1.0, 8.0]])
        indices = torch.tensor([[0, 2], [1, 3]])
        dist = MaskedOneHotCategorical(logits=logits, indices=indices)
        expected = F.one_hot(torch.tensor([2, 1]), num_classes=4)

        torch.testing.assert_close(dist.mode, expected)
        torch.testing.assert_close(dist.deterministic_sample, expected)
        assert torch.isfinite(dist.log_prob(dist.mode)).all()

    @pytest.mark.parametrize("neg_inf", [-1e20, float("-inf")])
    def test_sample_sparse(self, neg_inf: float) -> None:
        torch.manual_seed(0)
        logits = torch.randn(4)
        probs = F.softmax(logits, dim=-1)
        mask = torch.tensor([True, False, True, True])
        indices = torch.tensor([0, 2, 3])
        ref_probs = probs.masked_fill(~mask, 0.0)
        ref_probs /= ref_probs.sum(dim=-1, keepdim=True)

        dist = MaskedOneHotCategorical(
            logits=logits,
            indices=indices,
            neg_inf=neg_inf,
        )
        num_samples = 10000
        samples = dist.sample([num_samples]).argmax(-1)
        sample_probs = torch.bincount(samples) / num_samples
        torch.testing.assert_close(sample_probs, ref_probs, rtol=1e-5, atol=1e-2)

    @pytest.mark.parametrize(
        "grad_method",
        [ReparamGradientStrategy.RelaxedOneHot, ReparamGradientStrategy.PassThrough],
    )
    @pytest.mark.parametrize("sparse", [True, False])
    def test_reparam(self, grad_method, sparse):
        torch.manual_seed(0)
        neg_inf = -float("inf")
        logits = torch.randn(100, requires_grad=True)
        probs = F.softmax(logits, dim=-1)
        # mask = torch.tensor([True, False, True, True])
        # indices = torch.tensor([0, 2, 3])
        if sparse:
            indices = torch.randint(100, (70,)).unique().view(-1)
            mask = None
        else:
            mask = torch.zeros(100, dtype=torch.bool).bernoulli_()
            indices = None

        dist = MaskedOneHotCategorical(
            logits=logits,
            indices=indices,
            neg_inf=neg_inf,
            grad_method=grad_method,
            mask=mask,
        )

        s = dist.rsample()
        assert s.shape[-1] == 100
        s[s.detach().bool()].sum().backward()
        assert logits.grad is not None and logits.grad.norm() > 0


class TestLLMMaskedCategorical:
    """Test the LLM-optimized masked categorical distribution."""

    @pytest.mark.parametrize("batched_value", [True, False])
    def test_log_prob_no_deprecated_reduce_kwarg(self, batched_value: bool) -> None:
        # Non-regression test: LLMMaskedCategorical.log_prob must call
        # F.cross_entropy with `reduction="none"`, not the deprecated
        # `reduce=False` alias which emits a UserWarning under newer torch
        # versions.
        torch.manual_seed(0)
        if batched_value:
            logits = torch.randn(2, 3, 5)
            mask = torch.tensor([[True, False, True], [True, True, False]])
            value = torch.randint(0, 5, (2, 3))
        else:
            logits = torch.randn(3, 5)
            mask = torch.tensor([True, False, True])
            value = torch.randint(0, 5, (3,))
        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error",
                category=UserWarning,
                message=r".*size_average and reduce args.*",
            )
            dist.log_prob(value)

    @pytest.mark.parametrize("batch_dims", [0, 1, 2])
    def test_construction_position_level_batch_dims(self, batch_dims):
        """Test basic construction and properties with position-level masking for different batch dimensions."""
        torch.manual_seed(0)

        # Create shapes with different batch dimensions
        if batch_dims == 0:
            logits = torch.randn(3, 4)  # [T=3, C=4]
            mask = torch.ones(3, dtype=torch.bool)  # [T=3]
            mask[:1] = False  # mask first position
        elif batch_dims == 1:
            logits = torch.randn(2, 3, 4)  # [B=2, T=3, C=4]
            mask = torch.ones(2, 3, dtype=torch.bool)  # [B=2, T=3]
            mask[0, :1] = False  # mask first position of first sequence
        else:  # batch_dims == 2
            logits = torch.randn(2, 3, 4, 5)  # [B1=2, B2=3, T=4, C=5]
            mask = torch.ones(2, 3, 4, dtype=torch.bool)  # [B1=2, B2=3, T=4]
            mask[0, 0, :1] = False  # mask first position of first sequence

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        # Check properties
        assert dist.mask.shape == mask.shape
        assert torch.equal(dist.mask, mask)
        assert dist.logits.shape == logits.shape
        assert torch.equal(dist.logits, logits)
        assert dist.ignore_index == -100
        assert dist.position_level_masking

        # Check that masked logits are created lazily
        assert not dist._masked_logits
        assert not dist._masked_dist

        # Access masked logits to trigger creation
        masked_logits = dist.masked_logits
        assert dist._masked_logits is not None
        assert masked_logits.shape == logits.shape

        # Check that masked positions have large negative values
        large_neg = torch.finfo(logits.dtype).min
        if batch_dims == 0:
            assert (masked_logits[:1] == large_neg).all()
            assert (masked_logits[1:] != large_neg).all()
        elif batch_dims == 1:
            assert (masked_logits[0, :1] == large_neg).all()
            assert (masked_logits[0, 1:] != large_neg).all()
        else:  # batch_dims == 2
            assert (masked_logits[0, 0, :1] == large_neg).all()
            assert (masked_logits[0, 0, 1:] != large_neg).all()

    @pytest.mark.parametrize("batch_dims", [0, 1, 2])
    def test_construction_token_level_batch_dims(self, batch_dims):
        """Test basic construction and properties with token-level masking for different batch dimensions."""
        torch.manual_seed(0)

        # Create shapes with different batch dimensions
        if batch_dims == 0:
            logits = torch.randn(3, 4)  # [T=3, C=4]
            mask = torch.ones(3, 4, dtype=torch.bool)  # [T=3, C=4]
            mask[:1, :2] = False  # mask first 2 tokens for first position
        elif batch_dims == 1:
            logits = torch.randn(2, 3, 4)  # [B=2, T=3, C=4]
            mask = torch.ones(2, 3, 4, dtype=torch.bool)  # [B=2, T=3, C=4]
            mask[
                0, :1, :2
            ] = False  # mask first 2 tokens for first position of first sequence
        else:  # batch_dims == 2
            logits = torch.randn(2, 3, 4, 5)  # [B1=2, B2=3, T=4, C=5]
            mask = torch.ones(2, 3, 4, 5, dtype=torch.bool)  # [B1=2, B2=3, T=4, C=5]
            mask[
                0, 0, :1, :2
            ] = False  # mask first 2 tokens for first position of first sequence

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        # Check properties
        assert dist.mask.shape == mask.shape
        assert torch.equal(dist.mask, mask)
        assert dist.logits.shape == logits.shape
        assert torch.equal(dist.logits, logits)
        assert dist.ignore_index == -100
        assert not dist.position_level_masking

        # Check that masked logits are created lazily
        assert dist._masked_logits is None
        assert dist._masked_dist is None

        # Access masked logits to trigger creation
        masked_logits = dist.masked_logits
        assert dist._masked_logits is not None
        assert masked_logits.shape == logits.shape

        # Check that masked tokens have large negative values
        large_neg = torch.finfo(logits.dtype).min
        if batch_dims == 0:
            assert (masked_logits[:1, :2] == large_neg).all()
            assert (masked_logits[:1, 2:] != large_neg).all()
        elif batch_dims == 1:
            assert (masked_logits[0, :1, :2] == large_neg).all()
            assert (masked_logits[0, :1, 2:] != large_neg).all()
        else:  # batch_dims == 2
            assert (masked_logits[0, 0, :1, :2] == large_neg).all()
            assert (masked_logits[0, 0, :1, 2:] != large_neg).all()

    @pytest.mark.parametrize("batch_dims", [0, 1, 2])
    def test_log_prob_efficiency_position_level_batch_dims(self, batch_dims):
        """Test that log_prob uses ignore_index approach efficiently with position-level masking for different batch dimensions."""
        torch.manual_seed(0)

        # Create shapes with different batch dimensions
        if batch_dims == 0:
            logits = torch.randn(3, 4, requires_grad=True)  # [T=3, C=4]
            mask = torch.ones(3, dtype=torch.bool)  # [T=3]
            mask[:1] = False  # mask first position
            target_tokens = torch.randint(0, 4, (3,))  # [T=3]
            target_tokens[~mask] = -100  # set masked positions to ignore_index
        elif batch_dims == 1:
            logits = torch.randn(2, 3, 4, requires_grad=True)  # [B=2, T=3, C=4]
            mask = torch.ones(2, 3, dtype=torch.bool)  # [B=2, T=3]
            mask[0, :1] = False  # mask first position
            target_tokens = torch.randint(0, 4, (2, 3))  # [B=2, T=3]
            target_tokens[~mask] = -100  # set masked positions to ignore_index
        else:  # batch_dims == 2
            logits = torch.randn(
                2, 3, 4, 5, requires_grad=True
            )  # [B1=2, B2=3, T=4, C=5]
            mask = torch.ones(2, 3, 4, dtype=torch.bool)  # [B1=2, B2=3, T=4]
            mask[0, 0, :1] = False  # mask first position
            target_tokens = torch.randint(0, 5, (2, 3, 4))  # [B1=2, B2=3, T=4]
            target_tokens[~mask] = -100  # set masked positions to ignore_index

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        # Compute log probabilities
        log_probs = dist.log_prob(target_tokens)

        # Check shapes
        assert log_probs.shape == target_tokens.shape

        # Check that masked positions have zero log probability
        assert (log_probs[~mask] == 0.0).all()

        # Check that valid positions have finite log probabilities
        assert torch.isfinite(log_probs[mask]).all()

        # Test backward pass
        loss = -log_probs.sum()
        loss.backward()
        assert logits.grad is not None

    @pytest.mark.parametrize("batch_dims", [0, 1, 2])
    def test_log_prob_efficiency_token_level_batch_dims(self, batch_dims):
        """Test that log_prob uses ignore_index approach efficiently with token-level masking for different batch dimensions."""
        torch.manual_seed(0)

        # Create shapes with different batch dimensions
        if batch_dims == 0:
            logits = torch.randn(3, 4, requires_grad=True)  # [T=3, C=4]
            mask = torch.ones(3, 4, dtype=torch.bool)  # [T=3, C=4]
            mask[:1, :2] = False  # mask first 2 tokens for first position
            # Create target tokens that are guaranteed to be valid at their positions
            target_tokens = torch.tensor(
                [2, 1, 3]
            )  # Use tokens that are valid at their positions
            position_mask = mask.any(
                dim=-1
            )  # True if any token is valid at this position
            target_tokens[~position_mask] = -100
        elif batch_dims == 1:
            logits = torch.randn(2, 3, 4, requires_grad=True)  # [B=2, T=3, C=4]
            mask = torch.ones(2, 3, 4, dtype=torch.bool)  # [B=2, T=3, C=4]
            mask[0, :1, :2] = False  # mask first 2 tokens for first position
            # Create target tokens that are guaranteed to be valid at their positions
            target_tokens = torch.tensor(
                [[2, 1, 1], [3, 2, 0]]
            )  # Use tokens that are valid at their positions
            position_mask = mask.any(
                dim=-1
            )  # True if any token is valid at this position
            target_tokens[~position_mask] = -100
        else:  # batch_dims == 2
            logits = torch.randn(
                2, 3, 4, 5, requires_grad=True
            )  # [B1=2, B2=3, T=4, C=5]
            mask = torch.ones(2, 3, 4, 5, dtype=torch.bool)  # [B1=2, B2=3, T=4, C=5]
            mask[0, 0, :1, :2] = False  # mask first 2 tokens for first position
            # Create target tokens that are guaranteed to be valid at their positions
            target_tokens = torch.tensor(
                [
                    [[2, 1, 1, 3], [3, 2, 0, 1], [4, 0, 2, 3]],
                    [[1, 3, 4, 0], [2, 1, 3, 4], [0, 2, 1, 3]],
                ]
            )  # Use tokens that are valid at their positions
            position_mask = mask.any(
                dim=-1
            )  # True if any token is valid at this position
            target_tokens[~position_mask] = -100

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        # Compute log probabilities
        log_probs = dist.log_prob(target_tokens)

        # Check shapes
        assert log_probs.shape == target_tokens.shape

        # Check that masked positions have -inf log probability
        assert (log_probs[~position_mask] == float("-inf")).all()

        # Check that valid positions have finite log probabilities
        assert torch.isfinite(log_probs[position_mask]).all()

        # Test backward pass
        loss = -log_probs.sum()
        loss.backward()
        assert logits.grad is not None

    @pytest.mark.parametrize("batch_dims", [0, 1, 2])
    def test_sampling_correctness_batch_dims(self, batch_dims):
        """Test that sampling works correctly for different batch dimensions."""
        torch.manual_seed(0)

        # Create shapes with different batch dimensions
        if batch_dims == 0:
            logits = torch.randn(3, 4)  # [T=3, C=4]
            mask = torch.ones(3, dtype=torch.bool)  # [T=3]
            mask[:1] = False  # mask first position
            expected_sample_shape = (3,)
        elif batch_dims == 1:
            logits = torch.randn(2, 3, 4)  # [B=2, T=3, C=4]
            mask = torch.ones(2, 3, dtype=torch.bool)  # [B=2, T=3]
            mask[0, :1] = False  # mask first position
            expected_sample_shape = (2, 3)
        else:  # batch_dims == 2
            logits = torch.randn(2, 3, 4, 5)  # [B1=2, B2=3, T=4, C=5]
            mask = torch.ones(2, 3, 4, dtype=torch.bool)  # [B1=2, B2=3, T=4]
            mask[0, 0, :1] = False  # mask first position
            expected_sample_shape = (2, 3, 4)

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        # Sample multiple times
        num_samples = 1000
        samples = dist.sample((num_samples,))

        # Check shapes
        expected_shape = (num_samples,) + expected_sample_shape
        assert samples.shape == expected_shape

        # Check that valid positions are sampled within valid range
        vocab_size = logits.shape[-1]
        assert (samples >= 0).all()
        assert (samples < vocab_size).all()

        # Check that sampling respects the mask (masked positions should have
        # very low probability of being sampled, but not impossible)
        # We'll just check that the distribution is valid for a single sample
        single_sample = samples[0]
        assert torch.isfinite(dist.log_prob(single_sample)).all()

    @pytest.mark.parametrize("batch_dims", [0, 1, 2])
    def test_mode_correctness_batch_dims(self, batch_dims):
        """Test that mode computation works correctly for different batch dimensions."""
        torch.manual_seed(0)

        # Create shapes with different batch dimensions
        if batch_dims == 0:
            logits = torch.randn(3, 4)  # [T=3, C=4]
            mask = torch.ones(3, dtype=torch.bool)  # [T=3]
            mask[:1] = False  # mask first position
            expected_mode_shape = (3,)
        elif batch_dims == 1:
            logits = torch.randn(2, 3, 4)  # [B=2, T=3, C=4]
            mask = torch.ones(2, 3, dtype=torch.bool)  # [B=2, T=3]
            mask[0, :1] = False  # mask first position
            expected_mode_shape = (2, 3)
        else:  # batch_dims == 2
            logits = torch.randn(2, 3, 4, 5)  # [B1=2, B2=3, T=4, C=5]
            mask = torch.ones(2, 3, 4, dtype=torch.bool)  # [B1=2, B2=3, T=4]
            mask[0, 0, :1] = False  # mask first position
            expected_mode_shape = (2, 3, 4)

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        mode = dist.mode

        # Check shapes
        assert mode.shape == expected_mode_shape

        # Check that mode values are valid indices
        vocab_size = logits.shape[-1]
        assert (mode >= 0).all()
        assert (mode < vocab_size).all()

        # Check that mode matches the argmax of masked logits
        masked_logits = dist.masked_logits
        expected_mode = masked_logits.argmax(dim=-1)
        torch.testing.assert_close(mode, expected_mode)

    @pytest.mark.parametrize("batch_dims", [0, 1, 2])
    def test_entropy_correctness_batch_dims(self, batch_dims):
        """Test that entropy computation works correctly for different batch dimensions."""
        torch.manual_seed(0)

        # Create shapes with different batch dimensions
        if batch_dims == 0:
            logits = torch.randn(3, 4)  # [T=3, C=4]
            mask = torch.ones(3, dtype=torch.bool)  # [T=3]
            mask[:1] = False  # mask first position
            expected_entropy_shape = (3,)
        elif batch_dims == 1:
            logits = torch.randn(2, 3, 4)  # [B=2, T=3, C=4]
            mask = torch.ones(2, 3, dtype=torch.bool)  # [B=2, T=3]
            mask[0, :1] = False  # mask first position
            expected_entropy_shape = (2, 3)
        else:  # batch_dims == 2
            logits = torch.randn(2, 3, 4, 5)  # [B1=2, B2=3, T=4, C=5]
            mask = torch.ones(2, 3, 4, dtype=torch.bool)  # [B1=2, B2=3, T=4]
            mask[0, 0, :1] = False  # mask first position
            expected_entropy_shape = (2, 3, 4)

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        entropy = dist.entropy()

        # Check shapes
        assert entropy.shape == expected_entropy_shape

        # Check that entropy is finite for valid positions
        assert torch.isfinite(entropy[mask]).all()

        # Check that entropy is reasonable (positive for valid positions)
        assert (entropy[mask] >= 0).all()

    def test_construction_position_level(self):
        """Test basic construction and properties with position-level masking."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4)  # batch=2, seq=3, vocab=4
        mask = torch.ones(2, 3, dtype=torch.bool)
        mask[0, :1] = False  # mask first position of first sequence

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        # Check properties
        assert dist.mask.shape == mask.shape
        assert torch.equal(dist.mask, mask)
        assert dist.logits.shape == logits.shape
        assert torch.equal(dist.logits, logits)
        assert dist.ignore_index == -100
        assert dist.position_level_masking

        # Check that masked logits are created lazily
        assert not dist._masked_logits
        assert not dist._masked_dist

        # Access masked logits to trigger creation
        masked_logits = dist.masked_logits
        assert dist._masked_logits is not None
        assert masked_logits.shape == logits.shape

        # Check that masked positions have large negative values
        large_neg = torch.finfo(logits.dtype).min
        assert (masked_logits[0, :1] == large_neg).all()
        assert (masked_logits[0, 1:] != large_neg).all()

    def test_construction_token_level(self):
        """Test basic construction and properties with token-level masking."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4)  # batch=2, seq=3, vocab=4
        mask = torch.ones(2, 3, 4, dtype=torch.bool)
        mask[
            0, :1, :2
        ] = False  # mask first 2 tokens for first position of first sequence

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        # Check properties
        assert dist.mask.shape == mask.shape
        assert torch.equal(dist.mask, mask)
        assert dist.logits.shape == logits.shape
        assert torch.equal(dist.logits, logits)
        assert dist.ignore_index == -100
        assert not dist.position_level_masking

        # Check that masked logits are created lazily
        assert not dist._masked_logits
        assert not dist._masked_dist

        # Access masked logits to trigger creation
        masked_logits = dist.masked_logits
        assert dist._masked_logits is not None
        assert masked_logits.shape == logits.shape

        # Check that masked tokens have large negative values
        large_neg = torch.finfo(logits.dtype).min
        assert (masked_logits[0, :1, :2] == large_neg).all()
        assert (masked_logits[0, :1, 2:] != large_neg).all()

    def test_log_prob_efficiency_position_level(self):
        """Test that log_prob uses ignore_index approach efficiently with position-level masking."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4, requires_grad=True)
        mask = torch.ones(2, 3, dtype=torch.bool)
        mask[0, :1] = False  # mask first position

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        # Create target tokens with ignore_index for masked positions
        target_tokens = torch.randint(0, 4, (2, 3))
        target_tokens[~mask] = -100  # set masked positions to ignore_index

        # Compute log probabilities
        log_probs = dist.log_prob(target_tokens)

        # Check shapes
        assert log_probs.shape == target_tokens.shape

        # Check that masked positions have zero log probability
        assert (log_probs[~mask] == 0.0).all()

        # Check that valid positions have finite log probabilities
        assert torch.isfinite(log_probs[mask]).all()

        # Test backward pass
        loss = -log_probs.sum()
        loss.backward()
        assert logits.grad is not None

    def test_log_prob_efficiency_token_level(self):
        """Test that log_prob uses ignore_index approach efficiently with token-level masking."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4, requires_grad=True)
        mask = torch.ones(2, 3, 4, dtype=torch.bool)
        mask[0, :1, :2] = False  # mask first 2 tokens for first position

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        # Create target tokens with ignore_index for masked positions
        target_tokens = torch.randint(0, 4, (2, 3))
        position_mask = mask.any(dim=-1)  # True if any token is valid at this position
        target_tokens[~position_mask] = -100

        # Compute log probabilities
        log_probs = dist.log_prob(target_tokens)

        # Check shapes
        assert log_probs.shape == target_tokens.shape

        # Check that masked positions have -inf log probability
        assert (log_probs[~position_mask] == float("-inf")).all()

        # Check that valid positions have finite log probabilities
        assert torch.isfinite(log_probs[position_mask]).all()

        # Test backward pass
        loss = -log_probs.sum()
        loss.backward()
        assert logits.grad is not None

    def test_sampling_correctness_position_level(self):
        """Test that sampling works correctly with position-level masking."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4)
        mask = torch.ones(2, 3, dtype=torch.bool)
        mask[0, :1] = False  # mask first position

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        # Sample multiple times
        num_samples = 1000
        samples = dist.sample((num_samples,))

        # Check shapes
        assert samples.shape == (num_samples, 2, 3)

        # Check that valid positions are sampled within valid range
        assert (samples >= 0).all()
        assert (samples < 4).all()

        # Check that sampling respects the mask (masked positions should have
        # very low probability of being sampled, but not impossible)
        # We'll just check that the distribution is valid for a single sample
        single_sample = samples[0]
        assert torch.isfinite(dist.log_prob(single_sample)).all()

    def test_sampling_correctness_token_level(self):
        """Test that sampling works correctly with token-level masking."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4)
        mask = torch.ones(2, 3, 4, dtype=torch.bool)
        mask[0, :1, :2] = False  # mask first 2 tokens for first position

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        # Sample multiple times
        num_samples = 1000
        samples = dist.sample((num_samples,))

        # Check shapes
        assert samples.shape == (num_samples, 2, 3)

        # Check that valid positions are sampled within valid range
        assert (samples >= 0).all()
        assert (samples < 4).all()

        # Check that sampling respects the mask (masked tokens should have
        # very low probability of being sampled, but not impossible)
        # We'll just check that the distribution is valid for a single sample
        single_sample = samples[0]
        assert torch.isfinite(dist.log_prob(single_sample)).all()

    def test_mode_correctness_position_level(self):
        """Test that mode computation works correctly with position-level masking."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4)
        mask = torch.ones(2, 3, dtype=torch.bool)
        mask[0, :1] = False

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        mode = dist.mode

        # Check shapes
        assert mode.shape == (2, 3)

        # Check that mode values are valid indices
        assert (mode >= 0).all()
        assert (mode < 4).all()

        # Check that mode matches the argmax of masked logits
        masked_logits = dist.masked_logits
        expected_mode = masked_logits.argmax(dim=-1)
        torch.testing.assert_close(mode, expected_mode)

    def test_mode_correctness_token_level(self):
        """Test that mode computation works correctly with token-level masking."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4)
        mask = torch.ones(2, 3, 4, dtype=torch.bool)
        mask[0, :1, :2] = False

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        mode = dist.mode

        # Check shapes
        assert mode.shape == (2, 3)

        # Check that mode values are valid indices
        assert (mode >= 0).all()
        assert (mode < 4).all()

        # Check that mode matches the argmax of masked logits
        masked_logits = dist.masked_logits
        expected_mode = masked_logits.argmax(dim=-1)
        torch.testing.assert_close(mode, expected_mode)

    @pytest.mark.parametrize("token_level", [False, True])
    def test_deterministic_sample_matches_mode(self, token_level):
        """deterministic_sample must exist and equal the argmax of the masked logits."""
        logits = torch.tensor(
            [
                [[1.0, 3.0, 2.0, 0.0], [4.0, 0.0, 1.0, 2.0], [0.0, 1.0, 5.0, 2.0]],
                [[2.0, 0.0, 1.0, 4.0], [1.0, 6.0, 0.0, 2.0], [3.0, 1.0, 0.0, 2.0]],
            ]
        )
        large_neg = torch.finfo(logits.dtype).min
        if token_level:
            mask = torch.ones_like(logits, dtype=torch.bool)
            mask[0, 0, :2] = False
            expected = logits.masked_fill(~mask, large_neg).argmax(dim=-1)
        else:
            mask = torch.ones(logits.shape[:-1], dtype=torch.bool)
            mask[0, 0] = False
            expected = logits.masked_fill(~mask.unsqueeze(-1), large_neg).argmax(dim=-1)

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)
        torch.testing.assert_close(dist.mode, expected)
        torch.testing.assert_close(dist.deterministic_sample, expected)
        torch.testing.assert_close(dist.deterministic_sample, dist.mode)

    def test_entropy_correctness_position_level(self):
        """Test that entropy computation works correctly with position-level masking."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4)
        mask = torch.ones(2, 3, dtype=torch.bool)
        mask[0, :1] = False

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        entropy = dist.entropy()

        # Check shapes
        assert entropy.shape == (2, 3)

        # Check that entropy is finite for valid positions
        assert torch.isfinite(entropy[mask]).all()

        # Check that entropy is reasonable (positive for valid positions)
        assert (entropy[mask] >= 0).all()

    def test_entropy_correctness_token_level(self):
        """Test that entropy computation works correctly with token-level masking."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4)
        mask = torch.ones(2, 3, 4, dtype=torch.bool)
        mask[0, :1, :2] = False

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        entropy = dist.entropy()

        # Check shapes
        assert entropy.shape == (2, 3)

        # Check that entropy is finite for valid positions
        position_mask = mask.any(dim=-1)  # True if any token is valid at this position
        assert torch.isfinite(entropy[position_mask]).all()

        # Check that entropy is reasonable (positive for valid positions)
        assert (entropy[position_mask] >= 0).all()

    def test_clear_cache(self):
        """Test that cache clearing works correctly."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4)
        mask = torch.ones(2, 3, dtype=torch.bool)

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        # Access masked logits to populate cache
        _ = dist.masked_logits
        _ = dist.masked_dist

        # Check that cache is populated
        assert dist._masked_logits is not None
        assert dist._masked_dist is not None

        # Clear cache
        dist.clear_cache()

        # Check that cache is cleared
        assert dist._masked_logits is None
        assert dist._masked_dist is None

    def test_ignore_index_variations_position_level(self):
        """Test with different ignore_index values for position-level masking."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4)
        mask = torch.ones(2, 3, dtype=torch.bool)
        mask[0, :1] = False

        # Test with different ignore_index values
        for ignore_idx in [-100, -1, 999]:
            dist = LLMMaskedCategorical(
                logits=logits, mask=mask, ignore_index=ignore_idx
            )

            target_tokens = torch.randint(0, 4, (2, 3))
            target_tokens[~mask] = ignore_idx

            log_probs = dist.log_prob(target_tokens)

            # Check that ignored positions have zero log probability
            assert (log_probs[~mask] == 0.0).all()

            # Check that valid positions have finite log probabilities
            assert torch.isfinite(log_probs[mask]).all()

    def test_ignore_index_variations_token_level(self):
        """Test with different ignore_index values for token-level masking."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4)
        mask = torch.ones(2, 3, 4, dtype=torch.bool)
        mask[0, :1, :2] = False

        # Test with different ignore_index values
        for ignore_idx in [-100, -1, 999]:
            dist = LLMMaskedCategorical(
                logits=logits, mask=mask, ignore_index=ignore_idx
            )

            # Create target tokens that respect the token-level masking
            target_tokens = torch.randint(0, 4, (2, 3))

            # For token-level masking, we need to ensure we only use valid tokens
            # at each position. Let's create a more controlled test
            target_tokens = torch.tensor(
                [[2, 1, 1], [3, 2, 0]]
            )  # Use tokens that are valid at their positions

            position_mask = mask.any(
                dim=-1
            )  # True if any token is valid at this position
            target_tokens[~position_mask] = ignore_idx

            log_probs = dist.log_prob(target_tokens)

            # Check that ignored positions have -inf log probability
            assert (log_probs[~position_mask] == float("-inf")).all()

            # Check that valid positions have finite log probabilities
            assert torch.isfinite(log_probs[position_mask]).all()

    def test_large_vocabulary_position_level(self):
        """Test with large vocabulary size to ensure scalability for position-level masking."""
        torch.manual_seed(0)
        vocab_size = 50000  # Large vocabulary like in LLMs
        logits = torch.randn(2, 10, vocab_size)
        mask = torch.ones(2, 10, dtype=torch.bool)
        mask[0, :3] = False  # mask first 3 positions of first sequence

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        # Test log_prob
        target_tokens = torch.randint(0, vocab_size, (2, 10))
        target_tokens[~mask] = -100

        log_probs = dist.log_prob(target_tokens)
        assert log_probs.shape == (2, 10)
        assert (log_probs[~mask] == 0.0).all()
        assert torch.isfinite(log_probs[mask]).all()

        # Test sampling
        samples = dist.sample()
        assert samples.shape == (2, 10)
        assert (samples >= 0).all()
        assert (samples < vocab_size).all()

        # Test mode
        mode = dist.mode
        assert mode.shape == (2, 10)
        assert (mode >= 0).all()
        assert (mode < vocab_size).all()

    def test_large_vocabulary_token_level(self):
        """Test with large vocabulary size to ensure scalability for token-level masking."""
        torch.manual_seed(0)
        vocab_size = 50000  # Large vocabulary like in LLMs
        logits = torch.randn(2, 10, vocab_size)
        mask = torch.ones(2, 10, vocab_size, dtype=torch.bool)
        mask[
            0, :3, :1000
        ] = False  # mask first 1000 tokens for first 3 positions of first sequence

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        # Test log_prob
        target_tokens = torch.randint(0, vocab_size, (2, 10))
        position_mask = mask.any(dim=-1)  # True if any token is valid at this position
        target_tokens[~position_mask] = -100

        log_probs = dist.log_prob(target_tokens)
        assert log_probs.shape == (2, 10)
        assert (log_probs[~position_mask] == 0.0).all()
        assert torch.isfinite(log_probs[position_mask]).all()

        # Test sampling
        samples = dist.sample()
        assert samples.shape == (2, 10)
        assert (samples >= 0).all()
        assert (samples < vocab_size).all()

        # Test mode
        mode = dist.mode
        assert mode.shape == (2, 10)
        assert (mode >= 0).all()
        assert (mode < vocab_size).all()

    def test_error_handling(self):
        """Test error handling for invalid inputs."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4)

        # Test with mismatched shapes
        with pytest.raises(ValueError):
            LLMMaskedCategorical(logits=logits, mask=torch.ones(3, 4, dtype=torch.bool))

        # Test with invalid ignore_index (should be fine since we don't validate this)
        # The current implementation doesn't validate ignore_index, so this should work
        dist = LLMMaskedCategorical(
            logits=logits, mask=torch.ones(2, 3, dtype=torch.bool), ignore_index=5
        )
        assert dist.ignore_index == 5

    def test_log_prob_masked_tokens(self):
        """Test that log_prob returns -inf for masked tokens with token-level masking."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4)
        mask = torch.ones(2, 3, 4, dtype=torch.bool)

        # Mask specific tokens
        mask[0, 0, 1] = False  # Mask token 1 at position (0, 0)
        mask[1, 1, 2] = False  # Mask token 2 at position (1, 1)

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        # Test with masked tokens
        target_tokens = torch.tensor(
            [[0, 1, 2], [3, 2, 1]]
        )  # token 1 at (0,1) and token 2 at (1,1) are masked

        log_probs = dist.log_prob(target_tokens)

        # Check that masked tokens have -inf log probability
        assert log_probs[1, 1].item() == torch.finfo().min  # token 2 at (1,1) is masked

        # Check that unmasked tokens have finite log probability
        assert torch.isfinite(log_probs[0, 0]).all()  # token 0 at (0,0) is not masked
        assert torch.isfinite(
            log_probs[0, 1]
        ).all()  # token 1 at (0,1) is not masked (masked at (0,0) but not at (0,1))
        assert torch.isfinite(log_probs[0, 2]).all()  # token 2 at (0,2) is not masked
        assert torch.isfinite(log_probs[1, 0]).all()  # token 3 at (1,0) is not masked
        assert torch.isfinite(log_probs[1, 2]).all()  # token 1 at (1,2) is not masked

        # Test with ignore_index
        target_tokens_with_ignore = torch.tensor([[0, -100, 2], [3, -100, 1]])
        log_probs_ignore = dist.log_prob(target_tokens_with_ignore)

        # Check that ignore_index positions have zero log probability
        assert log_probs_ignore[0, 1] == 0.0
        assert log_probs_ignore[1, 1] == 0.0

        # Check that other positions have finite log probability
        assert torch.isfinite(log_probs_ignore[0, 0]).all()
        assert torch.isfinite(log_probs_ignore[0, 2]).all()
        assert torch.isfinite(log_probs_ignore[1, 0]).all()
        assert torch.isfinite(log_probs_ignore[1, 2]).all()

    def test_entropy_comprehensive_position_level(self):
        """Comprehensive test for entropy with position-level masking."""
        torch.manual_seed(0)

        # Test case 1: Simple case with some positions masked
        logits = torch.randn(2, 3, 4)
        mask = torch.ones(2, 3, dtype=torch.bool)
        mask[0, :1] = False  # mask first position of first sequence

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)
        entropy = dist.entropy()

        # Check shapes
        assert entropy.shape == (2, 3)

        # Check that entropy is finite for valid positions
        assert torch.isfinite(entropy[mask]).all()

        # Check that entropy is reasonable (positive for valid positions)
        assert (entropy[mask] >= 0).all()

        # Test case 2: All positions valid
        logits2 = torch.randn(2, 3, 4)
        mask2 = torch.ones(2, 3, dtype=torch.bool)

        dist2 = LLMMaskedCategorical(logits=logits2, mask=mask2, ignore_index=-100)
        entropy2 = dist2.entropy()

        assert entropy2.shape == (2, 3)
        assert torch.isfinite(entropy2).all()
        assert (entropy2 >= 0).all()

        # Test case 3: All positions masked
        logits3 = torch.randn(2, 3, 4)
        mask3 = torch.zeros(2, 3, dtype=torch.bool)

        dist3 = LLMMaskedCategorical(logits=logits3, mask=mask3, ignore_index=-100)
        entropy3 = dist3.entropy()

        assert entropy3.shape == (2, 3)
        # Entropy should be 0 for all masked positions
        assert (entropy3 == 0.0).all()

    def test_entropy_comprehensive_token_level(self):
        """Comprehensive test for entropy with token-level masking."""
        torch.manual_seed(0)

        # Test case 1: Some tokens masked at some positions
        logits = torch.randn(2, 3, 4)
        mask = torch.ones(2, 3, 4, dtype=torch.bool)
        mask[
            0, :1, :2
        ] = False  # mask first 2 tokens for first position of first sequence

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)
        entropy = dist.entropy()

        # Check shapes
        assert entropy.shape == (2, 3)

        # Check that entropy is finite for positions with valid tokens
        position_mask = mask.any(dim=-1)
        assert torch.isfinite(entropy[position_mask]).all()

        # Check that entropy is reasonable (positive for valid positions)
        assert (entropy[position_mask] >= 0).all()

        # Test case 2: All tokens valid
        logits2 = torch.randn(2, 3, 4)
        mask2 = torch.ones(2, 3, 4, dtype=torch.bool)

        dist2 = LLMMaskedCategorical(logits=logits2, mask=mask2, ignore_index=-100)
        entropy2 = dist2.entropy()

        assert entropy2.shape == (2, 3)
        assert torch.isfinite(entropy2).all()
        assert (entropy2 >= 0).all()

        # Test case 3: Some positions with no valid tokens
        logits3 = torch.randn(2, 3, 4)
        mask3 = torch.ones(2, 3, 4, dtype=torch.bool)
        mask3[0, 1, :] = False  # mask all tokens at position (0, 1)

        dist3 = LLMMaskedCategorical(logits=logits3, mask=mask3, ignore_index=-100)
        entropy3 = dist3.entropy()

        assert entropy3.shape == (2, 3)
        # Entropy should be 0 for position with no valid tokens
        assert entropy3[0, 1] == 0.0
        # Other positions should have finite entropy
        assert torch.isfinite(entropy3[0, 0]).all()
        assert torch.isfinite(entropy3[0, 2]).all()
        assert torch.isfinite(entropy3[1, :]).all()

    def test_entropy_gradient_position_level(self):
        """Test that entropy is differentiable with position-level masking."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4, requires_grad=True)
        mask = torch.ones(2, 3, dtype=torch.bool)
        mask[0, :1] = False

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)
        entropy = dist.entropy()

        # Compute loss and backward pass
        loss = entropy.sum()
        loss.backward()

        # Check that gradients exist and are finite
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()

    def test_entropy_gradient_token_level(self):
        """Test that entropy is differentiable with token-level masking."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4, requires_grad=True)
        mask = torch.ones(2, 3, 4, dtype=torch.bool)
        mask[0, :1, :2] = False

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)
        entropy = dist.entropy()

        # Compute loss and backward pass
        loss = entropy.sum()
        loss.backward()

        # Check that gradients exist and are finite
        assert logits.grad is not None
        assert torch.isfinite(logits.grad).all()

    def test_entropy_consistency_with_sampling(self):
        """Test that entropy is consistent with sampling behavior."""
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 4)
        mask = torch.ones(2, 3, dtype=torch.bool)
        mask[0, :1] = False

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)

        # Get entropy
        entropy = dist.entropy()

        # Sample many times and compute empirical entropy
        num_samples = 10000
        samples = dist.sample((num_samples,))

        # Compute empirical entropy for valid positions
        empirical_entropy = torch.zeros_like(entropy)
        for i in range(2):
            for j in range(3):
                if mask[i, j]:
                    # Count occurrences of each token
                    token_counts = torch.bincount(samples[:, i, j], minlength=4)
                    probs = token_counts.float() / num_samples
                    # Compute empirical entropy: -sum(p * log(p)) where p > 0
                    log_probs = torch.log(
                        probs + 1e-10
                    )  # Add small epsilon to avoid log(0)
                    empirical_entropy[i, j] = -(probs * log_probs).sum()

        # Check that theoretical and empirical entropy are reasonably close
        # (within 0.5 for this number of samples)
        assert torch.allclose(entropy[mask], empirical_entropy[mask], atol=0.5)

    def test_entropy_edge_cases(self):
        """Test entropy with edge cases."""
        torch.manual_seed(0)

        # Test case 1: Single token vocabulary
        logits = torch.randn(2, 3, 1)
        mask = torch.ones(2, 3, dtype=torch.bool)

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)
        entropy = dist.entropy()

        # With single token, entropy should be 0
        assert (entropy == 0.0).all()

        # Test case 2: Very large logits (should still work)
        logits2 = torch.randn(2, 3, 4) * 1000
        mask2 = torch.ones(2, 3, dtype=torch.bool)

        dist2 = LLMMaskedCategorical(logits=logits2, mask=mask2, ignore_index=-100)
        entropy2 = dist2.entropy()

        assert torch.isfinite(entropy2).all()
        assert (entropy2 >= 0).all()

        # Test case 3: Very small logits (should still work)
        logits3 = torch.randn(2, 3, 4) * 0.001
        mask3 = torch.ones(2, 3, dtype=torch.bool)

        dist3 = LLMMaskedCategorical(logits=logits3, mask=mask3, ignore_index=-100)
        entropy3 = dist3.entropy()

        assert torch.isfinite(entropy3).all()
        assert (entropy3 >= 0).all()

    def test_entropy_large_vocabulary(self):
        """Test entropy with large vocabulary size."""
        torch.manual_seed(0)
        vocab_size = 10000
        logits = torch.randn(2, 10, vocab_size)
        mask = torch.ones(2, 10, dtype=torch.bool)
        mask[0, :3] = False  # mask first 3 positions of first sequence

        dist = LLMMaskedCategorical(logits=logits, mask=mask, ignore_index=-100)
        entropy = dist.entropy()

        # Check shapes
        assert entropy.shape == (2, 10)

        # Check that entropy is finite for valid positions
        assert torch.isfinite(entropy[mask]).all()

        # Check that entropy is reasonable (positive for valid positions)
        assert (entropy[mask] >= 0).all()

        # With large vocabulary, entropy should be reasonably high for uniform-like distributions
        # but this depends on the specific logits, so we just check it's finite and positive


class TestOrdinal:
    @pytest.mark.parametrize("dtype", [torch.float, torch.double])
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("logit_shape", [(10,), (1, 1), (10, 10), (5, 10, 20)])
    def test_correct_sampling_shape(
        self, logit_shape: tuple[int, ...], dtype: torch.dtype, device: str
    ) -> None:
        logits = torch.testing.make_tensor(logit_shape, dtype=dtype, device=device)

        sampler = Ordinal(scores=logits)
        actions = sampler.sample()  # type: ignore[no-untyped-call]
        log_probs = sampler.log_prob(actions)  # type: ignore[no-untyped-call]

        expected_log_prob_shape = logit_shape[:-1]
        expected_action_shape = logit_shape[:-1]

        assert actions.size() == torch.Size(expected_action_shape)
        assert log_probs.size() == torch.Size(expected_log_prob_shape)

    @pytest.mark.parametrize("num_categories", [1, 10, 20])
    def test_correct_range(self, num_categories: int) -> None:
        seq_size = 10
        batch_size = 100
        logits = torch.ones((batch_size, seq_size, num_categories))

        sampler = Ordinal(scores=logits)

        actions = sampler.sample()  # type: ignore[no-untyped-call]

        assert actions.min() >= 0
        assert actions.max() < num_categories

    def test_bounded_gradients(self) -> None:
        logits = torch.tensor(
            [[1.0, 0.0, torch.finfo().max], [1.0, 0.0, torch.finfo().min]],
            requires_grad=True,
            dtype=torch.float32,
        )

        sampler = Ordinal(scores=logits)

        actions = sampler.sample()
        log_probs = sampler.log_prob(actions)

        dummy_objective = log_probs.sum()
        dummy_objective.backward()

        assert logits.grad is not None
        assert not torch.isnan(logits.grad).any()

    def test_generate_ordinal_logits_numerical(self) -> None:
        logits = torch.ones((3, 4))

        ordinal_logits = _generate_ordinal_logits(scores=logits)

        expected_ordinal_logits = torch.tensor(
            [
                [-4.2530, -3.2530, -2.2530, -1.2530],
                [-4.2530, -3.2530, -2.2530, -1.2530],
                [-4.2530, -3.2530, -2.2530, -1.2530],
            ]
        )

        torch.testing.assert_close(
            ordinal_logits, expected_ordinal_logits, atol=1e-4, rtol=1e-6
        )


class TestOneHotOrdinal:
    @pytest.mark.parametrize("dtype", [torch.float, torch.double])
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("logit_shape", [(10,), (10, 10), (5, 10, 20)])
    def test_correct_sampling_shape(
        self, logit_shape: tuple[int, ...], dtype: torch.dtype, device: str
    ) -> None:
        logits = torch.testing.make_tensor(logit_shape, dtype=dtype, device=device)

        sampler = OneHotOrdinal(scores=logits)
        actions = sampler.sample()  # type: ignore[no-untyped-call]
        log_probs = sampler.log_prob(actions)  # type: ignore[no-untyped-call]
        expected_log_prob_shape = logit_shape[:-1]

        expected_action_shape = logit_shape

        assert actions.size() == torch.Size(expected_action_shape)
        assert log_probs.size() == torch.Size(expected_log_prob_shape)

    @pytest.mark.parametrize("num_categories", [2, 10, 20])
    def test_correct_range(self, num_categories: int) -> None:
        seq_size = 10
        batch_size = 100
        logits = torch.ones((batch_size, seq_size, num_categories))

        sampler = OneHotOrdinal(scores=logits)

        actions = sampler.sample()  # type: ignore[no-untyped-call]

        assert torch.all(actions.sum(-1))
        assert actions.shape[-1] == num_categories

    def test_bounded_gradients(self) -> None:
        logits = torch.tensor(
            [[1.0, 0.0, torch.finfo().max], [1.0, 0.0, torch.finfo().min]],
            requires_grad=True,
            dtype=torch.float32,
        )

        sampler = OneHotOrdinal(scores=logits)

        actions = sampler.sample()
        log_probs = sampler.log_prob(actions)

        dummy_objective = log_probs.sum()
        dummy_objective.backward()

        assert logits.grad is not None
        assert not torch.isnan(logits.grad).any()


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
