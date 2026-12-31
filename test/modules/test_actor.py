# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import warnings

import numpy as np
import pytest
import torch
from _modules_common import _has_lerobot, _has_transformers
from pyvers import implement_for
from tensordict import NonTensorData, NonTensorStack, TensorDict
from tensordict.nn import (
    AddStateIndependentNormalScale,
    CompositeDistribution,
    InteractionType,
    TensorDictModule,
    TensorDictSequential,
)
from tensordict.nn.distributions import NormalParamExtractor

from torch import distributions as dist, nn

from torchrl.data import Bounded, Composite
from torchrl.data.vla import (
    UniformActionTokenizer,
    VLAAction,
    VLAImages,
    VLAObservation,
)
from torchrl.envs import (
    CatFrames,
    Compose,
    InitTracker,
    ObservationNorm,
    SerialEnv,
    TransformedEnv,
)
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import (
    DiffusionActor,
    export_onnx_policy,
    FlowMatchingModel,
    FlowMatchingPolicy,
    GRUModule,
    LSTMModule,
    MLP,
    MultiStepActorWrapper,
    OneStepPolicy,
    ProbabilisticActor,
    SafeModule,
    SafeProbabilisticModule,
    set_recurrent_mode,
    TanhDelta,
    TanhModule,
    TanhNormal,
    ValueOperator,
)
from torchrl.modules.distributions.utils import safeatanh, safetanh
from torchrl.modules.models import NoisyLazyLinear, NoisyLinear
from torchrl.modules.tensordict_module.actors import (
    ActorValueOperator,
    LMHeadActorValueOperator,
)
from torchrl.modules.vla import LeRobotPolicyWrapper, TinyVLA, VLAWrapperBase

from torchrl.testing import get_default_devices
from torchrl.testing.mocking_classes import CountingEnv, NestedCountingEnv

_compile_backend = "eager" if sys.platform == "win32" else "inductor"

_has_onnx_export = all(
    importlib.util.find_spec(name) is not None
    for name in ("onnx", "onnxscript", "onnxruntime")
)
if _has_onnx_export:
    import onnxruntime


@pytest.mark.parametrize("device", get_default_devices())
@pytest.mark.parametrize("num_samples", [None, 3])
def test_probabilistic_module_tanhnormal_joint_log_prob(
    device, num_samples, monkeypatch
):
    loc = torch.tensor([[20.0, -20.0]], device=device)
    scale = torch.full_like(loc, 0.1)
    module = SafeProbabilisticModule(
        in_keys=["loc", "scale"],
        out_keys=["action"],
        distribution_class=TanhNormal,
        default_interaction_type=InteractionType.RANDOM,
        return_log_prob=True,
        log_prob_key="sample_log_prob",
        num_samples=num_samples,
        generator=torch.Generator(device=device).manual_seed(0),
    )

    sample_shape = torch.Size() if num_samples is None else (num_samples,)
    torch.manual_seed(0)
    expected_action, expected_log_prob = TanhNormal(loc, scale).rsample_and_log_prob(
        sample_shape
    )

    def fail_log_prob(*args, **kwargs):
        raise AssertionError("a freshly sampled TanhNormal was inverse-scored")

    monkeypatch.setattr(TanhNormal, "log_prob", fail_log_prob)
    result = module(TensorDict({"loc": loc, "scale": scale}, batch_size=[1]))

    torch.testing.assert_close(result["action"], expected_action)
    torch.testing.assert_close(result["sample_log_prob"], expected_log_prob)


@pytest.mark.parametrize(
    "log_prob_key",
    [
        None,
        "sample_log_prob",
        ("nested", "sample_log_prob"),
        ("data", "sample_log_prob"),
    ],
)
def test_probabilistic_actor_nested_delta(log_prob_key, nested_dim=5, n_actions=1):
    env = NestedCountingEnv(nested_dim=nested_dim)
    action_spec = Bounded(shape=torch.Size((nested_dim, n_actions)), high=1, low=-1)
    policy_module = TensorDictModule(
        nn.Linear(1, 1), in_keys=[("data", "states")], out_keys=[("data", "param")]
    )
    policy = ProbabilisticActor(
        module=policy_module,
        spec=action_spec,
        in_keys=[("data", "param")],
        out_keys=[("data", "action")],
        distribution_class=TanhDelta,
        distribution_kwargs={
            "low": action_spec.space.low,
            "high": action_spec.space.high,
        },
        log_prob_key=log_prob_key,
        return_log_prob=True,
    )

    td = env.reset()
    td["data", "states"] = td["data", "states"].to(torch.float)
    td_out = policy(td)
    assert td_out["data", "action"].shape == (5, 1)
    if log_prob_key:
        assert td_out[log_prob_key].shape == (5,)
    else:
        assert td_out["data", "action_log_prob"].shape == (5,)

    policy = ProbabilisticActor(
        module=policy_module,
        spec=action_spec,
        in_keys={"param": ("data", "param")},
        out_keys=[("data", "action")],
        distribution_class=TanhDelta,
        distribution_kwargs={
            "low": action_spec.space.low,
            "high": action_spec.space.high,
        },
        log_prob_key=log_prob_key,
        return_log_prob=True,
    )
    td_out = policy(td)
    assert td_out["data", "action"].shape == (5, 1)
    if log_prob_key:
        assert td_out[log_prob_key].shape == (5,)
    else:
        assert td_out["data", "action_log_prob"].shape == (5,)


@pytest.mark.parametrize(
    "log_prob_key",
    [
        None,
        "sample_log_prob",
        ("nested", "sample_log_prob"),
        ("data", "sample_log_prob"),
    ],
)
def test_probabilistic_actor_nested_normal(log_prob_key, nested_dim=5, n_actions=3):
    env = NestedCountingEnv(nested_dim=nested_dim)
    action_spec = Bounded(shape=torch.Size((nested_dim, n_actions)), high=1, low=-1)
    actor_net = nn.Sequential(
        nn.Linear(1, 2),
        NormalParamExtractor(),
    )
    policy_module = TensorDictModule(
        actor_net,
        in_keys=[("data", "states")],
        out_keys=[("data", "loc"), ("data", "scale")],
    )
    policy = ProbabilisticActor(
        module=policy_module,
        spec=action_spec,
        in_keys=[("data", "loc"), ("data", "scale")],
        out_keys=[("data", "action")],
        distribution_class=TanhNormal,
        distribution_kwargs={
            "low": action_spec.space.low,
            "high": action_spec.space.high,
        },
        log_prob_key=log_prob_key,
        return_log_prob=True,
    )

    td = env.reset()
    td["data", "states"] = td["data", "states"].to(torch.float)
    td_out = policy(td)
    assert td_out["data", "action"].shape == (5, 1)
    if log_prob_key:
        assert td_out[log_prob_key].shape == (5,)
    else:
        assert td_out["data", "action_log_prob"].shape == (5,)

    policy = ProbabilisticActor(
        module=policy_module,
        spec=action_spec,
        in_keys={"loc": ("data", "loc"), "scale": ("data", "scale")},
        out_keys=[("data", "action")],
        distribution_class=TanhNormal,
        distribution_kwargs={
            "low": action_spec.space.low,
            "high": action_spec.space.high,
        },
        log_prob_key=log_prob_key,
        return_log_prob=True,
    )
    td_out = policy(td)
    assert td_out["data", "action"].shape == (5, 1)
    if log_prob_key:
        assert td_out[log_prob_key].shape == (5,)
    else:
        assert td_out["data", "action_log_prob"].shape == (5,)


class TestProbabilisticActorGenerator:
    """Tests for the ``generator`` kwarg on ``ProbabilisticActor``.

    The actual sampling logic lives in ``tensordict.nn`` and is exhaustively tested there;
    these tests just verify the kwarg threads through ``ProbabilisticActor`` →
    ``SafeProbabilisticModule`` → ``ProbabilisticTensorDictModule``.
    """

    @staticmethod
    def _make_actor(generator=None):
        module = TensorDictModule(
            lambda x: (x, torch.ones_like(x)),
            in_keys=["obs"],
            out_keys=["loc", "scale"],
        )
        return ProbabilisticActor(
            module=module,
            in_keys=["loc", "scale"],
            out_keys=["action"],
            distribution_class=dist.Normal,
            default_interaction_type="random",
            generator=generator,
        )

    def test_generator_object(self):
        """Two same-seeded Generators must produce identical actions."""
        a1 = self._make_actor(torch.Generator().manual_seed(0))
        a2 = self._make_actor(torch.Generator().manual_seed(0))
        # Set the global RNG to a different state to make sure it's not consulted.
        torch.manual_seed(999)
        s1 = a1(TensorDict(obs=torch.zeros(4)))["action"].clone()
        s2 = a2(TensorDict(obs=torch.zeros(4)))["action"].clone()
        assert torch.equal(s1, s2)

    def test_generator_int_seed(self):
        """Module-level int is shorthand for ``Generator().manual_seed(int)``."""
        a_int = self._make_actor(generator=0)
        a_gen = self._make_actor(generator=torch.Generator().manual_seed(0))
        s_int = a_int(TensorDict(obs=torch.zeros(4)))["action"].clone()
        s_gen = a_gen(TensorDict(obs=torch.zeros(4)))["action"].clone()
        assert torch.equal(s_int, s_gen)

    def test_generator_isolates_global_rng(self):
        """Sampling with a generator must not advance the global RNG."""
        a = self._make_actor(torch.Generator().manual_seed(0))
        torch.manual_seed(1234)
        before = torch.get_rng_state()
        a(TensorDict(obs=torch.zeros(4)))
        after = torch.get_rng_state()
        assert torch.equal(before, after)

    def test_generator_advances_in_place(self):
        a = self._make_actor(torch.Generator().manual_seed(0))
        s1 = a(TensorDict(obs=torch.zeros(4)))["action"].clone()
        s2 = a(TensorDict(obs=torch.zeros(4)))["action"].clone()
        assert not torch.equal(s1, s2)

    def test_generator_td_key_int_writeback(self):
        """Int seed in the input tensordict is treated as a stream-key (JAX-style)."""
        a = self._make_actor(generator="rng")

        def run(seed, n_steps):
            td = TensorDict(obs=torch.zeros(4))
            td["rng"] = NonTensorData(seed)
            samples = []
            for _ in range(n_steps):
                samples.append(a(td)["action"].clone())
            return samples

        traj_a = run(42, 3)
        traj_b = run(42, 3)
        for x, y in zip(traj_a, traj_b):
            assert torch.equal(x, y)
        assert not torch.equal(traj_a[0], traj_a[1])

    def test_generator_td_key_generator_form(self):
        """A Generator placed in the input tensordict is used in place."""
        a = self._make_actor(generator="rng")
        td = TensorDict(obs=torch.zeros(4))
        td["rng"] = NonTensorData(torch.Generator().manual_seed(0))
        s_key = a(td)["action"].clone()
        a_ref = self._make_actor(torch.Generator().manual_seed(0))
        s_ref = a_ref(TensorDict(obs=torch.zeros(4)))["action"].clone()
        assert torch.equal(s_key, s_ref)

    def test_generator_default_unchanged(self):
        """generator=None preserves existing global-RNG behaviour."""
        a = self._make_actor(generator=None)
        torch.manual_seed(0)
        s1 = a(TensorDict(obs=torch.zeros(4)))["action"].clone()
        torch.manual_seed(0)
        s2 = a(TensorDict(obs=torch.zeros(4)))["action"].clone()
        assert torch.equal(s1, s2)


@pytest.mark.parametrize(
    "layer_class",
    [
        NoisyLinear,
        NoisyLazyLinear,
    ],
)
@pytest.mark.parametrize("device", get_default_devices())
def test_noisy(layer_class, device, seed=0):
    torch.manual_seed(seed)
    layer = layer_class(3, 4, device=device, use_exploration_type=False)
    x = torch.randn(10, 3, device=device)
    y1 = layer(x)
    layer.reset_noise()
    y2 = layer(x)
    y3 = layer(x)
    torch.testing.assert_close(y2, y3)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(y1, y2)


class TestTanh:
    def test_errors(self):
        with pytest.raises(
            ValueError, match="in_keys and out_keys should have the same length"
        ):
            TanhModule(in_keys=["a", "b"], out_keys=["a"])
        with pytest.raises(ValueError, match=r"The minimum value \(-2\) provided"):
            spec = Bounded(-1, 1, shape=())
            TanhModule(in_keys=["act"], low=-2, spec=spec)
        with pytest.raises(ValueError, match=r"The maximum value \(-2\) provided to"):
            spec = Bounded(-1, 1, shape=())
            TanhModule(in_keys=["act"], high=-2, spec=spec)
        with pytest.raises(ValueError, match="Got high < low"):
            TanhModule(in_keys=["act"], high=-2, low=-1)

    def test_minmax(self):
        mod = TanhModule(
            in_keys=["act"],
            high=2,
        )
        assert isinstance(mod.act_high, torch.Tensor)
        mod = TanhModule(
            in_keys=["act"],
            low=-2,
        )
        assert isinstance(mod.act_low, torch.Tensor)
        mod = TanhModule(
            in_keys=["act"],
            high=np.ones((1,)),
        )
        assert isinstance(mod.act_high, torch.Tensor)
        mod = TanhModule(
            in_keys=["act"],
            low=-np.ones((1,)),
        )
        assert isinstance(mod.act_low, torch.Tensor)

    @pytest.mark.parametrize("clamp", [True, False])
    def test_boundaries(self, clamp):
        torch.manual_seed(0)
        eps = torch.finfo(torch.float).resolution
        for _ in range(10):
            min, max = (5 * torch.randn(2)).sort()[0]
            mod = TanhModule(in_keys=["act"], low=min, high=max, clamp=clamp)
            assert mod.non_trivial
            td = TensorDict({"act": (2 * torch.rand(100) - 1) * 10}, [])
            mod(td)
            # we should have a good proportion of samples close to the boundaries
            assert torch.isclose(td["act"], max).any()
            assert torch.isclose(td["act"], min).any()
            if not clamp:
                assert (td["act"] <= max + eps).all()
                assert (td["act"] >= min - eps).all()
            else:
                assert (td["act"] < max + eps).all()
                assert (td["act"] > min - eps).all()

    @pytest.mark.parametrize("out_keys", [[("a", "c"), "b"], None])
    @pytest.mark.parametrize("has_spec", [[True, True], [True, False], [False, False]])
    def test_multi_inputs(self, out_keys, has_spec):
        in_keys = [("x", "z"), "y"]
        real_out_keys = out_keys if out_keys is not None else in_keys

        if any(has_spec):
            spec = {}
            if has_spec[0]:
                spec.update({real_out_keys[0]: Bounded(-2.0, 2.0, shape=())})
                low, high = -2.0, 2.0
            if has_spec[1]:
                spec.update({real_out_keys[1]: Bounded(-3.0, 3.0, shape=())})
                low, high = None, None
            spec = Composite(spec)
        else:
            spec = None
            low, high = -2.0, 2.0

        mod = TanhModule(
            in_keys=in_keys,
            out_keys=out_keys,
            low=low,
            high=high,
            spec=spec,
            clamp=False,
        )
        data = TensorDict({in_key: torch.randn(100) * 100 for in_key in in_keys}, [])
        mod(data)
        assert all(out_key in data.keys(True, True) for out_key in real_out_keys)
        eps = torch.finfo(torch.float).resolution

        for out_key in real_out_keys:
            key = out_key if isinstance(out_key, str) else "_".join(out_key)
            low_key = f"{key}_low"
            high_key = f"{key}_high"
            min, max = getattr(mod, low_key), getattr(mod, high_key)
            assert torch.isclose(data[out_key], max).any()
            assert torch.isclose(data[out_key], min).any()
            assert (data[out_key] <= max + eps).all()
            assert (data[out_key] >= min - eps).all()


@pytest.mark.skipif(torch.__version__ < "2.0", reason="torch 2.0 is required")
@pytest.mark.parametrize("use_vmap", [False, True])
@pytest.mark.parametrize("scale", range(10))
def test_tanh_atanh(use_vmap, scale):
    if use_vmap:
        try:
            from torch import vmap
        except ImportError:
            try:
                from functorch import vmap
            except ImportError:
                raise pytest.skip("functorch not found")

    torch.manual_seed(0)
    x = (torch.randn(10, dtype=torch.double) * scale).requires_grad_(True)
    if not use_vmap:
        y = safetanh(x, 1e-6)
    else:
        y = vmap(safetanh, (0, None))(x, 1e-6)

    if not use_vmap:
        xp = safeatanh(y, 1e-6)
    else:
        xp = vmap(safeatanh, (0, None))(y, 1e-6)

    xp.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


class TestFlow:
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("compiled", [False, True])
    @pytest.mark.parametrize("batch", [(), (2, 3)])
    @pytest.mark.parametrize("num_steps", [1, 2, 10])
    def test_euler(self, device, compiled, batch, num_steps):
        network = nn.Linear(5, 2, bias=False, device=device, dtype=torch.float64)
        with torch.no_grad():
            network.weight.copy_(
                torch.tensor([[1, 0, 1, 0, -8], [0, 1, 0, 1, 8]], device=device)
            )
        low = torch.tensor([-0.75, -1.5], device=device)
        high = -low
        policy = FlowMatchingPolicy(network, 2, num_steps, low=low, high=high)
        observation = torch.tensor(
            [2.0, -2.0], device=device, dtype=torch.float64
        ).expand(*batch, 2)
        noise = torch.tensor([0.0, 2.0], device=device, dtype=torch.float64).expand(
            *batch, 2
        )
        td = TensorDict({"observation": observation, "noise": noise}, batch)
        original = td.clone()
        ratio = (1 + 1 / num_steps) ** num_steps
        expected = (
            ratio * noise
            + (ratio - 1) * observation
            + (ratio - 2) * torch.tensor([-8, 8], device=device)
        ).clamp(low, high)
        if compiled:
            torch._dynamo.reset()
            call = torch.compile(policy, backend="aot_eager", fullgraph=True)
        else:
            call = policy
        with torch.no_grad():
            result = call(td)
        assert result is td
        assert policy.in_keys == ["observation", "noise"]
        assert policy.out_keys == ["action"]
        torch.testing.assert_close(td["action"], expected)
        torch.testing.assert_close(td.select("observation", "noise"), original)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("kind", [FlowMatchingPolicy, OneStepPolicy])
    @pytest.mark.parametrize("compiled", [False, True])
    def test_keys(self, device, kind, compiled):
        network = nn.Linear(
            5 if kind is FlowMatchingPolicy else 4, 2, bias=False, device=device
        )
        with torch.no_grad():
            network.weight.zero_()
            network.weight[:, :2].copy_(torch.eye(2, device=device))
            if kind is OneStepPolicy:
                network.weight[:, 2:].copy_(torch.eye(2, device=device))
        obs_key, noise_key, action_key = (
            ("agent", "obs"),
            ("latent", "noise"),
            ("agent", "action"),
        )
        policy = kind(
            network,
            2,
            low=-0.5,
            high=torch.tensor([0.4, 0.7], device=device),
            in_keys=[obs_key, noise_key],
            out_keys=[action_key],
        )
        observation = torch.tensor([[-2.0, 0.25], [0.5, 2.0]], device=device)
        noise = torch.zeros_like(observation, requires_grad=True)
        td = TensorDict({obs_key: observation, noise_key: noise}, [2])
        assert isinstance(policy, TensorDictModule)
        if compiled:
            torch._dynamo.reset()
            call = torch.compile(policy, backend="aot_eager", fullgraph=True)
        else:
            call = policy
        action = call(td)[action_key]
        torch.testing.assert_close(
            action, torch.tensor([[-0.5, 0.25], [0.4, 0.7]], device=device)
        )
        action.sum().backward()
        mask = torch.tensor([[0.0, 1.0], [0.0, 0.0]], device=device)
        torch.testing.assert_close(noise.grad, mask)
        torch.testing.assert_close(network.weight.grad[:, :2], mask.T @ observation)
        if kind is OneStepPolicy:
            noise.grad = None
            network.zero_grad()
            raw = policy.module(observation, noise, clamp=False)
            torch.testing.assert_close(raw, observation)
            raw.sum().backward()
            torch.testing.assert_close(noise.grad, torch.ones_like(noise))
            torch.testing.assert_close(
                network.weight.grad[:, :2], observation.sum(0).expand(2, 2)
            )

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("kind", [FlowMatchingPolicy, OneStepPolicy])
    @pytest.mark.parametrize("in_keys", [None, ["observation"]])
    def test_noise(self, device, kind, in_keys):
        network = nn.Linear(
            5 if kind is FlowMatchingPolicy else 4, 2, bias=False, device=device
        )
        with torch.no_grad():
            network.weight.zero_()
            if kind is OneStepPolicy:
                network.weight[:, 2:].copy_(torch.eye(2, device=device))
        policy = kind(network, 2, in_keys=in_keys)
        observation = torch.zeros(4, 2, device=device)
        td = TensorDict({"observation": observation}, [4])
        torch.manual_seed(17)
        expected = torch.randn_like(observation).clamp(-1, 1)
        torch.manual_seed(17)
        torch.testing.assert_close(policy(td)["action"], expected)
        assert "noise" not in td
        if in_keys is not None:
            return
        noise = torch.full_like(observation, 0.25)
        td["noise"] = noise
        torch.testing.assert_close(policy(td)["action"], noise)
        torch.testing.assert_close(policy(observation, noise), noise)
        torch.manual_seed(18)
        expected = torch.randn_like(noise)
        torch.manual_seed(18)
        policy(td)
        torch.testing.assert_close(torch.randn_like(noise), expected)

    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("compiled", [False, True])
    @pytest.mark.parametrize("grad", [False, True])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("steps", [1, 5])
    def test_parity(self, device, compiled, grad, dtype, steps):
        torch.manual_seed(17)
        network = nn.Sequential(
            nn.Linear(7, 16, device=device, dtype=dtype),
            nn.Tanh(),
            nn.Linear(16, 2, device=device, dtype=dtype),
        )
        policy = FlowMatchingPolicy(network, 2, steps)
        observation = (
            torch.randn(3, 2, 4, device=device, dtype=dtype)
            .transpose(0, 1)
            .requires_grad_()
        )
        noise = torch.randn(2, 3, 2, device=device, dtype=dtype).requires_grad_()
        expected = noise
        for step in range(steps):
            time = expected.new_full((*expected.shape[:-1], 1), step / steps)
            expected = (
                expected + network(torch.cat((observation, expected, time), -1)) / steps
            )
        expected = expected.clamp(
            policy.module.low.to(expected), policy.module.high.to(expected)
        )
        torch._dynamo.reset()
        call = (
            torch.compile(policy, backend=_compile_backend, fullgraph=True)
            if compiled
            else policy
        )
        with torch.set_grad_enabled(grad):
            actual = call(
                TensorDict({"observation": observation, "noise": noise}, [2, 3])
            )["action"]
        torch.testing.assert_close(actual, expected)
        if grad:
            tensors = (observation, noise, *network.parameters())
            for left, right in zip(
                torch.autograd.grad(actual.square().sum(), tensors),
                torch.autograd.grad(expected.square().sum(), tensors),
            ):
                torch.testing.assert_close(left, right)

    @implement_for("torch", None, "2.14")
    def test_scan(self):
        pytest.skip("scan requires PyTorch 2.14")

    @implement_for("torch", "2.14")
    def test_scan(self):  # noqa: F811
        policy = FlowMatchingModel(nn.Linear(5, 2), 2, num_steps=5)
        observation = torch.zeros(3, 2, requires_grad=True)
        noise = torch.zeros_like(observation, requires_grad=True)
        action = policy(observation, noise)
        pending = [action.grad_fn]
        visited = set()
        while pending:
            node = pending.pop()
            if node is None or node in visited:
                continue
            visited.add(node)
            pending.extend(child for child, _ in node.next_functions)
        assert any("ScanAutograd" in type(node).__name__ for node in visited)
        with torch.no_grad():
            explanation = torch._dynamo.explain(policy)(observation, noise)
        assert explanation.graph_break_count == 0
        assert any(
            node.target == torch.ops.higher_order.scan
            for graph in explanation.graphs
            for node in graph.graph.nodes
        )

    def test_steps(self):
        with pytest.raises(ValueError, match="must be positive"):
            FlowMatchingPolicy(nn.Identity(), 2, num_steps=0)

    @pytest.mark.parametrize("kind", [FlowMatchingPolicy, OneStepPolicy])
    @pytest.mark.parametrize("low,high", [(1, 1), (2, 1), ([-1, 2], 1)])
    def test_bounds(self, kind, low, high):
        with pytest.raises(ValueError, match="low.*high"):
            kind(nn.Identity(), 2, low=low, high=high)

    @pytest.mark.parametrize("kind", [FlowMatchingPolicy, OneStepPolicy])
    @pytest.mark.parametrize("keys", [[], ["obs", "noise", "extra"]])
    def test_invalid_keys(self, kind, keys):
        with pytest.raises(ValueError, match="in_keys"):
            kind(nn.Identity(), 2, in_keys=keys)


class TestDiffusionActor:
    def test_output_shape(self):
        actor = DiffusionActor(action_dim=2, obs_dim=3, num_steps=5)
        td = TensorDict({"observation": torch.randn(4, 3)}, batch_size=[4])
        td = actor(td)
        assert td["action"].shape == torch.Size([4, 2])

    def test_unbatched(self):
        actor = DiffusionActor(action_dim=4, obs_dim=6, num_steps=3)
        td = TensorDict({"observation": torch.randn(6)}, batch_size=[])
        td = actor(td)
        assert td["action"].shape == torch.Size([4])

    def test_custom_in_out_keys(self):
        actor = DiffusionActor(
            action_dim=2,
            obs_dim=3,
            num_steps=3,
            in_keys=["obs"],
            out_keys=["act"],
        )
        assert actor.in_keys == ["obs"]
        assert actor.out_keys == ["act"]
        td = TensorDict({"obs": torch.randn(4, 3)}, batch_size=[4])
        td = actor(td)
        assert td["act"].shape == torch.Size([4, 2])

    def test_custom_score_network(self):
        score_net = nn.Linear(2 + 3 + 1, 2)
        actor = DiffusionActor(
            action_dim=2, obs_dim=3, score_network=score_net, num_steps=3
        )
        td = TensorDict({"observation": torch.randn(4, 3)}, batch_size=[4])
        td = actor(td)
        assert td["action"].shape == torch.Size([4, 2])

    def test_spec_wrapping(self):
        spec = Bounded(low=-1.0, high=1.0, shape=(2,))
        actor = DiffusionActor(action_dim=2, obs_dim=3, num_steps=3, spec=spec)
        assert actor.spec is not None

    def test_gradients_flow(self):
        actor = DiffusionActor(action_dim=2, obs_dim=3, num_steps=3)
        obs = torch.randn(4, 3)
        td = TensorDict({"observation": obs}, batch_size=[4])
        td = actor(td)
        td["action"].sum().backward()
        for p in actor.parameters():
            assert p.grad is not None

    @implement_for("torch", None, "2.2.0", compilable=True)
    @pytest.mark.parametrize("dtype", [torch.bfloat16])
    def test_reduced_precision_schedule(self, dtype):
        self._test_reduced_precision_schedule(dtype)

    @implement_for("torch", "2.2.0", compilable=True)
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_reduced_precision_schedule(self, dtype):  # noqa: F811
        self._test_reduced_precision_schedule(dtype)

    def _test_reduced_precision_schedule(self, dtype):
        actor = DiffusionActor(action_dim=2, obs_dim=3, num_steps=3).to(dtype)
        assert actor.module.alphas_cumprod.dtype is torch.float32
        td = TensorDict({"observation": torch.randn(4, 3, dtype=dtype)}, batch_size=[4])
        action = actor(td)["action"]
        assert action.dtype is dtype
        assert action.isfinite().all()

    def test_deterministic(self):
        actor = DiffusionActor(action_dim=2, obs_dim=3, num_steps=3)
        observation = torch.randn(4, 3)
        with set_exploration_type(ExplorationType.DETERMINISTIC):
            action0 = actor(
                TensorDict({"observation": observation.clone()}, batch_size=[4])
            )["action"]
            action1 = actor(
                TensorDict({"observation": observation.clone()}, batch_size=[4])
            )["action"]
        torch.testing.assert_close(action0, action1, rtol=0, atol=0)

    @pytest.mark.parametrize(
        ("dtype", "num_steps"),
        [(torch.bfloat16, 258), (torch.float16, 2050)],
    )
    def test_timestep_dtype_resolution(self, dtype, num_steps):
        actor = DiffusionActor(action_dim=2, obs_dim=3, num_steps=num_steps).to(dtype)
        td = TensorDict({"observation": torch.randn(4, 3, dtype=dtype)}, [4])
        with pytest.raises(ValueError, match="cannot be represented"):
            actor(td)

    def test_schedule_buffers_are_authoritative(self):
        actor = DiffusionActor(action_dim=2, obs_dim=3, num_steps=3)
        actor.module.alphas_cumprod.fill_(1)
        clean_action = torch.randn(4, 2)
        noisy_action, _ = actor.module.add_noise(
            clean_action, torch.zeros(4, dtype=torch.long)
        )
        torch.testing.assert_close(noisy_action, clean_action)


@pytest.mark.parametrize("device", get_default_devices())
def test_actorcritic(device):
    common_module = SafeModule(
        module=nn.Linear(3, 4), in_keys=["obs"], out_keys=["hidden"], spec=None
    ).to(device)
    module = SafeModule(nn.Linear(4, 5), in_keys=["hidden"], out_keys=["param"])
    policy_operator = ProbabilisticActor(
        module=module, in_keys=["param"], spec=None, return_log_prob=True
    ).to(device)
    value_operator = ValueOperator(nn.Linear(4, 1), in_keys=["hidden"]).to(device)
    op = ActorValueOperator(
        common_operator=common_module,
        policy_operator=policy_operator,
        value_operator=value_operator,
    ).to(device)
    td = TensorDict(
        source={"obs": torch.randn(4, 3)},
        batch_size=[
            4,
        ],
    ).to(device)
    td_total = op(td.clone())
    policy_op = op.get_policy_operator()
    td_policy = policy_op(td.clone())
    value_op = op.get_value_operator()
    td_value = value_op(td)
    torch.testing.assert_close(td_total.get("action"), td_policy.get("action"))
    torch.testing.assert_close(
        td_total.get("sample_log_prob"), td_policy.get("sample_log_prob")
    )
    torch.testing.assert_close(td_total.get("state_value"), td_value.get("state_value"))

    value_params = set(
        list(op.get_value_operator().parameters()) + list(op.module[0].parameters())
    )
    value_params2 = set(value_op.parameters())
    assert len(value_params.difference(value_params2)) == 0 and len(
        value_params.intersection(value_params2)
    ) == len(value_params)

    policy_params = set(
        list(op.get_policy_operator().parameters()) + list(op.module[0].parameters())
    )
    policy_params2 = set(policy_op.parameters())
    assert len(policy_params.difference(policy_params2)) == 0 and len(
        policy_params.intersection(policy_params2)
    ) == len(policy_params)


@pytest.mark.parametrize("name_map", [True, False])
def test_compound_actor(name_map):
    class Module(nn.Module):
        def forward(self, x):
            return x[..., :3], x[..., 3:6], x[..., 6:]

    module = TensorDictModule(
        Module(),
        in_keys=["x"],
        out_keys=[
            ("params", "normal", "loc"),
            ("params", "normal", "scale"),
            ("params", "categ", "logits"),
        ],
    )
    distribution_kwargs = {
        "distribution_map": {"normal": dist.Normal, "categ": dist.Categorical}
    }
    if name_map:
        distribution_kwargs.update(
            {
                "name_map": {
                    "normal": ("action", "normal"),
                    "categ": ("action", "categ"),
                },
            }
        )
    actor = ProbabilisticActor(
        module,
        in_keys=["params"],
        distribution_class=CompositeDistribution,
        distribution_kwargs=distribution_kwargs,
    )
    if not name_map:
        assert actor.out_keys == module.out_keys + ["normal", "categ"]
    else:
        assert actor.out_keys == module.out_keys + [
            ("action", "normal"),
            ("action", "categ"),
        ]

    data = TensorDict({"x": torch.rand(10)}, [])
    actor(data)
    assert set(data.keys(True, True)) == {
        "categ" if not name_map else ("action", "categ"),
        "normal" if not name_map else ("action", "normal"),
        ("params", "categ", "logits"),
        ("params", "normal", "loc"),
        ("params", "normal", "scale"),
        "x",
    }


@pytest.mark.skipif(not _has_transformers, reason="missing dependencies")
@pytest.mark.parametrize("device", get_default_devices())
def test_lmhead_actorvalueoperator(device):
    from transformers import AutoModelForCausalLM, GPT2Config

    config = GPT2Config(return_dict=False)
    base_model = AutoModelForCausalLM.from_config(config).eval()
    aco = LMHeadActorValueOperator(base_model).to(device)

    # check common
    assert aco.module[0][0].module is base_model.transformer
    assert aco.module[0][1].in_keys == ["x"]
    assert aco.module[0][1].out_keys == ["x"]

    # check actor
    assert aco.module[1].in_keys == ["x"]
    assert aco.module[1].out_keys == ["logits", "action", "action_log_prob"]
    assert aco.module[1][0].module is base_model.lm_head

    # check critic
    assert aco.module[2].in_keys == ["x"]
    assert aco.module[2].out_keys == ["state_value"]
    assert isinstance(aco.module[2].module, nn.Linear)
    assert aco.module[2].module.in_features == base_model.transformer.embed_dim
    assert aco.module[2].module.out_features == 1

    td = TensorDict(
        source={
            "input_ids": torch.randint(50257, (4, 3)),
            "attention_mask": torch.ones((4, 3)),
        },
        batch_size=[
            4,
        ],
        device=device,
    )
    td_total = aco(td.clone())
    policy_op = aco.get_policy_operator()
    td_policy = policy_op(td.clone())
    value_op = aco.get_value_operator()
    td_value = value_op(td)
    torch.testing.assert_close(td_total.get("action"), td_policy.get("action"))
    torch.testing.assert_close(
        td_total.get("sample_log_prob"), td_policy.get("sample_log_prob")
    )
    torch.testing.assert_close(td_total.get("state_value"), td_value.get("state_value"))

    value_params = set(
        list(aco.get_value_operator().parameters()) + list(aco.module[0].parameters())
    )
    value_params2 = set(value_op.parameters())
    assert len(value_params.difference(value_params2)) == 0 and len(
        value_params.intersection(value_params2)
    ) == len(value_params)

    policy_params = set(
        list(aco.get_policy_operator().parameters()) + list(aco.module[0].parameters())
    )
    policy_params2 = set(policy_op.parameters())
    assert len(policy_params.difference(policy_params2)) == 0 and len(
        policy_params.intersection(policy_params2)
    ) == len(policy_params)


class TestBatchedActor:
    def test_batched_actor_exceptions(self):
        time_steps = 5
        actor_base = TensorDictModule(
            lambda x: torch.ones(
                x.shape[0], time_steps, 1, device=x.device, dtype=x.dtype
            ),
            in_keys=["observation_cat"],
            out_keys=["action"],
        )
        with pytest.raises(ValueError, match="Only a single init_key can be passed"):
            MultiStepActorWrapper(actor_base, n_steps=time_steps, init_key=["init_key"])

        batch = 2

        # The second env has frequent resets, the first none
        base_env = SerialEnv(
            batch,
            [lambda: CountingEnv(max_steps=5000), lambda: CountingEnv(max_steps=5)],
        )
        env = TransformedEnv(
            base_env,
            CatFrames(
                N=time_steps,
                in_keys=["observation"],
                out_keys=["observation_cat"],
                dim=-1,
            ),
        )
        actor = MultiStepActorWrapper(actor_base, n_steps=time_steps)
        with pytest.raises(KeyError, match="No init key was passed"):
            env.rollout(2, actor)

        env = TransformedEnv(
            base_env,
            Compose(
                InitTracker(),
                CatFrames(
                    N=time_steps,
                    in_keys=["observation"],
                    out_keys=["observation_cat"],
                    dim=-1,
                ),
            ),
        )
        td = env.rollout(10)[..., -1]["next"]
        actor = MultiStepActorWrapper(actor_base, n_steps=time_steps)
        with pytest.raises(RuntimeError, match="Cannot initialize the wrapper"):
            env.rollout(10, actor, tensordict=td, auto_reset=False)

        actor = MultiStepActorWrapper(actor_base, n_steps=time_steps - 1)
        with pytest.raises(RuntimeError, match="The action's time dimension"):
            env.rollout(10, actor)

    @pytest.mark.parametrize("time_steps", [3, 5])
    def test_batched_actor_simple(self, time_steps):

        batch = 2

        # The second env has frequent resets, the first none
        base_env = SerialEnv(
            batch,
            [lambda: CountingEnv(max_steps=5000), lambda: CountingEnv(max_steps=5)],
        )
        env = TransformedEnv(
            base_env,
            Compose(
                InitTracker(),
                CatFrames(
                    N=time_steps,
                    in_keys=["observation"],
                    out_keys=["observation_cat"],
                    dim=-1,
                ),
            ),
        )

        actor_base = TensorDictModule(
            lambda x: torch.ones(
                x.shape[0], time_steps, 1, device=x.device, dtype=x.dtype
            ),
            in_keys=["observation_cat"],
            out_keys=["action"],
        )
        actor = MultiStepActorWrapper(actor_base, n_steps=time_steps)
        # rollout = env.rollout(100, break_when_any_done=False)
        rollout = env.rollout(50, actor, break_when_any_done=False)
        unique = rollout[0]["observation"].unique()
        predicted = torch.arange(unique.numel())
        assert (unique == predicted).all()
        assert (
            rollout[1]["observation"]
            == (torch.arange(50) % 6).reshape_as(rollout[1]["observation"])
        ).all()

    @pytest.mark.parametrize("replan_interval", [1, 2, None])
    def test_replan_interval(self, replan_interval):
        # the actor is re-queried every `replan_interval` actions (receding
        # horizon) and skipped in between; None consumes the whole cache
        n_steps = 4
        calls = []

        def make_chunk(x):
            calls.append(1)
            value = float(len(calls))
            chunk = torch.full((x.shape[0], n_steps, 1), value)
            chunk += torch.arange(n_steps).view(1, n_steps, 1) / 10
            return chunk

        actor_base = TensorDictModule(
            make_chunk, in_keys=["observation"], out_keys=["action"]
        )
        actor = MultiStepActorWrapper(
            actor_base, n_steps=n_steps, replan_interval=replan_interval
        )
        td = TensorDict(
            {
                "observation": torch.zeros(2, 1),
                "is_init": torch.ones(2, 1, dtype=torch.bool),
            },
            batch_size=[2],
        )
        executed = []
        for _ in range(6):
            td = actor(td.exclude("action"))
            executed.append(round(td["action"][0, 0].item(), 1))
            td["is_init"] = torch.zeros(2, 1, dtype=torch.bool)
        interval = replan_interval if replan_interval is not None else n_steps
        expected = [
            (step // interval + 1) + (step % interval) / 10 for step in range(6)
        ]
        assert executed == expected
        assert len(calls) == -(-6 // interval)  # ceil division

    def test_replan_interval_vla_chunk_key_autodiscovery(self):
        # VLA-style policies write ("vla_action", "chunk") while the
        # environment consumes action: no extra TensorDictModule or explicit
        # chunk_keys should be needed to bridge the keys.
        n_steps, calls = 4, []

        def make_chunk(x):
            calls.append(1)
            chunk = torch.full((x.shape[0], n_steps, 1), float(len(calls)))
            chunk += torch.arange(n_steps).view(1, n_steps, 1) / 10
            return chunk

        actor_base = TensorDictModule(
            make_chunk, in_keys=["observation"], out_keys=[("vla_action", "chunk")]
        )
        actor = MultiStepActorWrapper(actor_base, n_steps=n_steps)
        td = TensorDict(
            {
                "observation": torch.zeros(2, 1),
                "is_init": torch.ones(2, 1, dtype=torch.bool),
            },
            batch_size=[2],
        )
        executed = []
        for _ in range(6):
            td = actor(td.exclude("action"))
            executed.append(round(td["action"][0, 0].item(), 1))
            assert td["vla_action", "chunk"].shape == torch.Size([2, n_steps, 1])
            assert "action_orig" not in td.keys(True, True)
            td["is_init"] = torch.zeros(2, 1, dtype=torch.bool)
        assert executed == [1.0, 1.1, 1.2, 1.3, 2.0, 2.1]
        assert len(calls) == 2
        assert actor.out_keys == [
            ("vla_action", "chunk"),
            "action",
            "counter",
        ]

    def test_replan_interval_chunk_key_to_custom_action_key(self):
        n_steps = 3
        actor_base = TensorDictModule(
            lambda x: torch.zeros(x.shape[0], n_steps, 1),
            in_keys=["observation"],
            out_keys=[("vla_action", "chunk")],
        )
        actor = MultiStepActorWrapper(
            actor_base,
            n_steps=n_steps,
            action_keys=["motor_action"],
            chunk_keys=[("vla_action", "chunk")],
        )
        td = TensorDict(
            {
                "observation": torch.zeros(2, 1),
                "is_init": torch.ones(2, 1, dtype=torch.bool),
            },
            batch_size=[2],
        )
        td = actor(td)
        assert td["motor_action"].shape == torch.Size([2, 1])
        assert td["vla_action", "chunk"].shape == torch.Size([2, n_steps, 1])
        assert "motor_action_orig" not in td.keys(True, True)

    def test_replan_interval_validation(self):
        actor_base = TensorDictModule(
            lambda x: x, in_keys=["observation"], out_keys=["action"]
        )
        with pytest.raises(ValueError, match="replan_interval"):
            MultiStepActorWrapper(actor_base, n_steps=3, replan_interval=4)
        with pytest.raises(ValueError, match="replan_interval"):
            MultiStepActorWrapper(actor_base, n_steps=3, replan_interval=0)

    def test_replan_interval_chunk_length_guard(self):
        # with n_steps=None the constructor cannot bound replan_interval;
        # a chunk shorter than the interval must raise instead of silently
        # replaying stale actions when the rolled cache wraps around
        def make_chunk(x):
            return torch.zeros(x.shape[0], 2, 1)

        actor = MultiStepActorWrapper(
            TensorDictModule(make_chunk, in_keys=["observation"], out_keys=["action"]),
            n_steps=None,
            replan_interval=4,
        )
        td = TensorDict(
            {
                "observation": torch.zeros(2, 1),
                "is_init": torch.ones(2, 1, dtype=torch.bool),
            },
            batch_size=[2],
        )
        with pytest.raises(RuntimeError, match="chunk length"):
            actor(td)

    def test_replan_interval_nested_init_key(self):
        # the per-env counter lives next to the init key: a nested init_key
        # must keep the replan cadence working (counter read/write key match)
        n_steps, calls = 4, []

        def make_chunk(x):
            calls.append(1)
            chunk = torch.full((x.shape[0], n_steps, 1), float(len(calls)))
            chunk += torch.arange(n_steps).view(1, n_steps, 1) / 10
            return chunk

        actor = MultiStepActorWrapper(
            TensorDictModule(make_chunk, in_keys=["observation"], out_keys=["action"]),
            n_steps=n_steps,
            init_key=("agent", "is_init"),
            replan_interval=2,
        )
        td = TensorDict(
            {
                "observation": torch.zeros(2, 1),
                "agent": {"is_init": torch.ones(2, 1, dtype=torch.bool)},
            },
            batch_size=[2],
        )
        executed = []
        for _ in range(6):
            td = actor(td.exclude("action"))
            executed.append(round(td["action"][0, 0].item(), 1))
            td["agent", "is_init"] = torch.zeros(2, 1, dtype=torch.bool)
        assert executed == [1.0, 1.1, 2.0, 2.1, 3.0, 3.1]
        assert len(calls) == 3
        assert ("agent", "counter") in td.keys(True)

    def test_replan_interval_resets(self):
        # an env reset re-plans regardless of the replan cadence
        n_steps, calls = 3, []

        def make_chunk(x):
            calls.append(1)
            chunk = torch.full((x.shape[0], n_steps, 1), float(len(calls)))
            chunk += torch.arange(n_steps).view(1, n_steps, 1) / 10
            return chunk

        actor = MultiStepActorWrapper(
            TensorDictModule(make_chunk, in_keys=["observation"], out_keys=["action"]),
            n_steps=n_steps,
        )
        td = TensorDict(
            {
                "observation": torch.zeros(2, 1),
                "is_init": torch.ones(2, 1, dtype=torch.bool),
            },
            batch_size=[2],
        )
        td = actor(td.exclude("action"))
        assert td["action"][0, 0] == 1.0
        # reset only env 0: it re-plans (fresh chunk), env 1 keeps its cache
        td["is_init"] = torch.tensor([[True], [False]])
        td = actor(td.exclude("action"))
        assert td["action"][0, 0] == 2.0
        assert round(td["action"][1, 0].item(), 1) == 1.1


def _make_obs_td(batch=2, h=16, state_dim=5, with_state=True):
    obs = {"image": torch.zeros(batch, 3, h, h, dtype=torch.uint8)}
    if with_state:
        obs["state"] = torch.randn(batch, state_dim)
    data = {
        "observation": obs,
        "language_instruction": NonTensorStack(*[f"task {i}" for i in range(batch)]),
    }
    return TensorDict(data, batch_size=[batch])


class TestVLAWrapperBase:
    def test_token_head_requires_vocab(self):
        with pytest.raises(ValueError, match="vocab_size"):
            VLAWrapperBase(action_dim=2, chunk_size=2, action_head="tokens")

    def test_invalid_action_head(self):
        with pytest.raises(ValueError, match="action_head"):
            VLAWrapperBase(action_dim=2, chunk_size=2, action_head="diffusion")

    def test_invalid_modes(self):
        with pytest.raises(ValueError, match="input_mode"):
            VLAWrapperBase(action_dim=2, chunk_size=2, input_mode="features")
        with pytest.raises(ValueError, match="output_mode"):
            VLAWrapperBase(action_dim=2, chunk_size=2, output_mode="actions")

    def test_invalid_interaction_type(self):
        with pytest.raises(ValueError, match="default_interaction_type"):
            VLAWrapperBase(action_dim=2, chunk_size=2, default_interaction_type="beam")

    def test_hook_not_implemented(self):
        base = VLAWrapperBase(action_dim=2, chunk_size=2)
        with pytest.raises(NotImplementedError):
            base._predict(TensorDict({}, batch_size=[]))

    def test_invalid_log_probs_mode(self):
        with pytest.raises(ValueError, match="log_probs_mode"):
            VLAWrapperBase(
                action_dim=2,
                chunk_size=2,
                action_head="tokens",
                vocab_size=8,
                log_probs_mode="word",
            )


class TestTinyVLA:
    def test_continuous(self):
        policy = TinyVLA(action_dim=7, chunk_size=4)
        out = policy(_make_obs_td())
        assert isinstance(out["vla_action"], VLAAction)
        assert out["vla_action"].chunk.shape == torch.Size([2, 4, 7])
        assert out["vla_action", "chunk"].shape == torch.Size([2, 4, 7])
        assert "action_chunk" not in out.keys(True, True)
        assert policy.out_keys == [("vla_action", "chunk")]
        assert ("observation", "image") in policy.in_keys

    def test_plain_vla_action_fields(self):
        policy = TinyVLA(
            action_dim=7,
            chunk_size=4,
            return_vla_action_container=False,
        )
        out = policy(_make_obs_td())
        assert not isinstance(out["vla_action"], VLAAction)
        assert out["vla_action", "chunk"].shape == torch.Size([2, 4, 7])
        assert policy.out_keys == [("vla_action", "chunk")]

    def test_multistep_actor_uses_vla_chunk_as_cache(self):
        policy = TinyVLA(action_dim=3, chunk_size=2)
        actor = MultiStepActorWrapper(policy, n_steps=2)
        td = _make_obs_td()
        td["is_init"] = torch.ones(2, 1, dtype=torch.bool)
        out = actor(td)
        assert isinstance(out["vla_action"], VLAAction)
        assert out["vla_action", "chunk"].shape == torch.Size([2, 2, 3])
        assert out["action"].shape == torch.Size([2, 3])
        assert "action_orig" not in out.keys(True, True)

    def test_tokens(self):
        policy = TinyVLA(
            action_dim=7, chunk_size=4, action_head="tokens", vocab_size=64
        )
        out = policy(_make_obs_td())
        assert isinstance(out["vla_action"], VLAAction)
        assert out["vla_action"].tokens.shape == torch.Size([2, 4, 7])
        assert out["vla_action", "tokens"].shape == torch.Size([2, 4, 7])
        # one sequence-level log-prob per sample (summed over the chunk): the
        # contract PPO-style objectives expect from sample_log_prob
        assert out["vla_action", "log_probs"].shape == torch.Size([2])
        assert (out["vla_action", "tokens"] >= 0).all()
        assert (out["vla_action", "tokens"] < 64).all()
        dist = policy.get_dist(_make_obs_td())
        assert dist.base_dist.logits.shape == torch.Size([2, 4, 7, 64])
        assert dist.log_prob(out["vla_action", "tokens"]).shape == torch.Size([2])

    def test_tokens_per_token_log_probs(self):
        # log_probs_mode="token": per-token log-probabilities, the groundwork
        # for token-level (DAPO-style) importance ratios
        policy = TinyVLA(
            action_dim=7,
            chunk_size=4,
            action_head="tokens",
            vocab_size=64,
            log_probs_mode="token",
        )
        obs = _make_obs_td()
        out = policy(obs.clone())
        assert out["vla_action", "tokens"].shape == torch.Size([2, 4, 7])
        assert out["vla_action", "log_probs"].shape == torch.Size([2, 4, 7])
        dist = policy.get_dist(obs.clone())
        per_token = dist.log_prob(out["vla_action", "tokens"])
        assert per_token.shape == torch.Size([2, 4, 7])
        # per-token log-probs sum to the sequence-level ones for the same
        # weights, observations and tokens
        policy_seq = TinyVLA(
            action_dim=7, chunk_size=4, action_head="tokens", vocab_size=64
        )
        policy_seq.load_state_dict(policy.state_dict())
        seq = policy_seq.get_dist(obs.clone()).log_prob(out["vla_action", "tokens"])
        torch.testing.assert_close(per_token.sum((-2, -1)), seq)

    def test_get_dist_continuous_raises(self):
        policy = TinyVLA(action_dim=3, chunk_size=2)
        with pytest.raises(RuntimeError, match="tokens"):
            policy.get_dist(_make_obs_td())

    def test_no_state(self):
        policy = TinyVLA(action_dim=3, chunk_size=2, use_state=False)
        assert ("observation", "state") not in policy.in_keys
        out = policy(_make_obs_td(with_state=False))
        assert out["vla_action", "chunk"].shape == torch.Size([2, 2, 3])

    def test_set_keys(self):
        policy = TinyVLA(action_dim=3, chunk_size=2)
        policy.set_keys(
            instruction="instr",
            vla_action=("pred", "vla_action"),
        )
        assert "instr" in policy.in_keys
        assert policy.out_keys == [("pred", "vla_action", "chunk")]
        td = TensorDict(
            {
                "observation": {
                    "image": torch.zeros(2, 3, 16, 16, dtype=torch.uint8),
                    "state": torch.randn(2, 5),
                },
                "instr": NonTensorStack("a", "b"),
            },
            batch_size=[2],
        )
        out = policy(td)
        assert out["pred", "vla_action", "chunk"].shape == torch.Size([2, 2, 3])
        assert out["pred", "vla_action"].chunk.shape == torch.Size([2, 2, 3])

    def test_preprocessed_vla_observation(self):
        obs = VLAObservation(
            images=VLAImages(
                image=torch.zeros(2, 3, 16, 16, dtype=torch.uint8),
                batch_size=[2],
            ),
            state=torch.randn(2, 5),
            instruction=NonTensorStack("a", "b"),
            batch_size=[2],
        )
        td = TensorDict({"vla_observation": obs}, batch_size=[2])
        policy = TinyVLA(action_dim=3, chunk_size=2, input_mode="preprocessed")
        out = policy(td)
        assert policy.in_keys == ["vla_observation"]
        assert out["vla_action", "chunk"].shape == torch.Size([2, 2, 3])

    def test_tensordict_out_and_inplace_false(self):
        policy = TinyVLA(action_dim=3, chunk_size=2, inplace=False)
        td = _make_obs_td()
        out = policy(td)
        assert "action_chunk" not in td.keys(True, True)
        assert out["vla_action", "chunk"].shape == torch.Size([2, 2, 3])
        td_out = TensorDict({}, batch_size=[2])
        result = policy(td, tensordict_out=td_out)
        assert result is td_out
        assert td_out["vla_action"].chunk.shape == torch.Size([2, 2, 3])

    def test_logits_only_and_log_prob(self):
        policy = TinyVLA(
            action_dim=3,
            chunk_size=2,
            action_head="tokens",
            vocab_size=16,
            return_logits=False,
        )
        td = _make_obs_td()
        logits_only = policy(td.clone(), logits_only=True)
        assert logits_only["vla_action", "logits"].shape == torch.Size([2, 2, 3, 16])
        assert "action_tokens" not in logits_only.keys(True, True)
        rollout = policy(td.clone())
        data = td.clone()
        data["vla_action", "tokens"] = rollout["vla_action", "tokens"]
        data = policy.log_prob(data)
        torch.testing.assert_close(
            data["vla_action", "log_probs"],
            policy.get_dist(td.clone()).log_prob(rollout["vla_action", "tokens"]),
        )

    def test_logits_only_constructor(self):
        policy = TinyVLA(
            action_dim=3,
            chunk_size=2,
            action_head="tokens",
            vocab_size=16,
            logits_only=True,
        )
        out = policy(_make_obs_td())
        assert policy.out_keys == [("vla_action", "logits")]
        assert out["vla_action", "logits"].shape == torch.Size([2, 2, 3, 16])
        assert "action_tokens" not in out.keys(True, True)

    def test_num_samples(self):
        policy = TinyVLA(
            action_dim=3,
            chunk_size=2,
            action_head="tokens",
            vocab_size=16,
            num_samples=4,
            inplace=False,
        )
        out = policy(_make_obs_td())
        assert out.batch_size == torch.Size([2, 4])
        assert out["vla_action", "tokens"].shape == torch.Size([2, 4, 2, 3])
        assert out["vla_action", "log_probs"].shape == torch.Size([2, 4])

    def test_num_samples_inplace(self):
        policy = TinyVLA(
            action_dim=3,
            chunk_size=2,
            action_head="tokens",
            vocab_size=16,
            num_samples=4,
            inplace=True,
        )
        td = _make_obs_td()
        out = policy(td)
        assert out is td
        assert out.batch_size == torch.Size([2])
        assert out["vla_action", "tokens"].shape == torch.Size([2, 4, 2, 3])
        assert out["vla_action", "log_probs"].shape == torch.Size([2, 4])

    def test_num_samples_log_prob_recompute(self):
        policy = TinyVLA(
            action_dim=3,
            chunk_size=2,
            action_head="tokens",
            vocab_size=16,
            num_samples=4,
            inplace=False,
        )
        td = _make_obs_td()
        out = policy(td.clone())
        data = td.clone()
        data["vla_action", "tokens"] = out["vla_action", "tokens"]
        data = policy.log_prob(data)
        assert data["vla_action", "log_probs"].shape == torch.Size([2, 4])

    def test_output_mode_both_decodes_tokens(self):
        policy = TinyVLA(
            action_dim=3,
            chunk_size=2,
            action_head="tokens",
            vocab_size=16,
            output_mode="both",
            action_tokenizer=UniformActionTokenizer(16, low=-1.0, high=1.0),
        )
        out = policy(_make_obs_td())
        assert out["vla_action", "tokens"].shape == torch.Size([2, 2, 3])
        assert out["vla_action", "chunk"].shape == torch.Size([2, 2, 3])
        assert out["vla_action"].chunk.shape == torch.Size([2, 2, 3])

    def test_token_output_mode_chunk_only(self):
        policy = TinyVLA(
            action_dim=3,
            chunk_size=2,
            action_head="tokens",
            vocab_size=16,
            output_mode="chunk",
            action_tokenizer=UniformActionTokenizer(16, low=-1.0, high=1.0),
        )
        out = policy(_make_obs_td())
        assert out["vla_action", "chunk"].shape == torch.Size([2, 2, 3])
        assert "action_tokens" not in out.keys(True, True)

    def test_get_new_version(self):
        policy = TinyVLA(action_dim=3, chunk_size=2)
        other = policy.get_new_version(inplace=False, action_chunk_key=("pred", "a"))
        assert other is not policy
        assert other.inplace is False
        assert other.tensor_keys.action_chunk == ("pred", "a")
        assert policy.tensor_keys.action_chunk == ("vla_action", "chunk")

    def test_greedy_deterministic(self):
        policy = TinyVLA(
            action_dim=3, chunk_size=2, action_head="tokens", vocab_size=16
        )
        td = _make_obs_td()
        torch.testing.assert_close(
            policy(td.clone())["vla_action", "tokens"],
            policy(td.clone())["vla_action", "tokens"],
        )

    def test_exploration_type_dispatch(self):
        # the token head follows the ambient exploration context (set by
        # collectors / set_exploration_type), not a mutable policy attribute:
        # RANDOM samples (stochastic), DETERMINISTIC and the default argmax.
        torch.manual_seed(0)
        policy = TinyVLA(
            action_dim=4, chunk_size=3, action_head="tokens", vocab_size=32
        )
        td = _make_obs_td()
        with set_exploration_type(ExplorationType.RANDOM):
            a, b = (
                policy(td.clone())["vla_action", "tokens"],
                policy(td.clone())["vla_action", "tokens"],
            )
        assert not torch.equal(a, b)  # sampled -> differs across calls
        with set_exploration_type(ExplorationType.DETERMINISTIC):
            c, d = (
                policy(td.clone())["vla_action", "tokens"],
                policy(td.clone())["vla_action", "tokens"],
            )
        assert torch.equal(c, d)  # argmax -> deterministic
        # no active context -> the default (DETERMINISTIC) argmax
        assert policy.default_interaction_type == InteractionType.DETERMINISTIC
        torch.testing.assert_close(policy(td.clone())["vla_action", "tokens"], c)

    def test_gradient_flow(self):
        policy = TinyVLA(action_dim=3, chunk_size=2)
        out = policy(_make_obs_td())
        out["vla_action", "chunk"].sum().backward()
        grads = [p.grad for p in policy.parameters() if p.requires_grad]
        assert any(g is not None and g.abs().sum() > 0 for g in grads)


class _DummyChunkPolicy:
    """A stand-in for a LeRobot action-chunk policy."""

    def __init__(self, chunk_size, action_dim, value=0.0):
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.value = value
        self.last_batch = None

    def predict_action_chunk(self, batch):
        self.last_batch = batch
        b = batch["observation.state"].shape[0]
        return torch.full((b, self.chunk_size, self.action_dim), self.value)


class TestLeRobotPolicyWrapper:
    def test_wraps_external_policy(self):
        policy = LeRobotPolicyWrapper(
            _DummyChunkPolicy(4, 7), action_dim=7, chunk_size=4
        )
        out = policy(_make_obs_td())
        assert out["vla_action"].chunk.shape == torch.Size([2, 4, 7])
        assert policy.out_keys == [("vla_action", "chunk")]

    def test_builds_lerobot_batch(self):
        dummy = _DummyChunkPolicy(2, 3)
        policy = LeRobotPolicyWrapper(
            dummy, action_dim=3, chunk_size=2, camera_name="top"
        )
        policy(_make_obs_td())
        batch = dummy.last_batch
        assert "observation.images.top" in batch
        assert "observation.state" in batch
        assert batch["task"] == ["task 0", "task 1"]

    def test_predict_fn_override(self):
        called = {}

        def predict_fn(model, batch):
            called["yes"] = True
            b = batch["observation.state"].shape[0]
            return torch.zeros(b, 2, 3)

        policy = LeRobotPolicyWrapper(
            object(), action_dim=3, chunk_size=2, predict_fn=predict_fn
        )
        out = policy(_make_obs_td())
        assert called.get("yes")
        assert out["vla_action", "chunk"].shape == torch.Size([2, 2, 3])

    def test_callable_policy(self):
        def model(batch):
            b = batch["observation.state"].shape[0]
            return torch.zeros(b, 2, 3)

        policy = LeRobotPolicyWrapper(model, action_dim=3, chunk_size=2)
        assert policy(_make_obs_td())["vla_action", "chunk"].shape == torch.Size(
            [2, 2, 3]
        )

    def test_bad_policy_raises(self):
        policy = LeRobotPolicyWrapper(object(), action_dim=3, chunk_size=2)
        with pytest.raises(TypeError, match="predict_action_chunk"):
            policy(_make_obs_td())

    def test_wrong_chunk_shape_raises(self):
        # a single-step [B, action_dim] output (e.g. LeRobot select_action) is
        # not a chunk and must fail loudly, even when B == chunk_size
        def model(batch):
            b = batch["observation.state"].shape[0]
            return torch.zeros(b, 3)

        policy = LeRobotPolicyWrapper(model, action_dim=3, chunk_size=2)
        with pytest.raises(ValueError, match="action chunk of shape"):
            policy(_make_obs_td())

    def test_wrist_camera(self):
        no_wrist = LeRobotPolicyWrapper(
            _DummyChunkPolicy(2, 3), action_dim=3, chunk_size=2
        )
        assert ("observation", "wrist_image") not in no_wrist.in_keys
        dummy = _DummyChunkPolicy(2, 3)
        policy = LeRobotPolicyWrapper(
            dummy, action_dim=3, chunk_size=2, wrist_camera_name="image2"
        )
        assert ("observation", "wrist_image") in policy.in_keys
        td = _make_obs_td()
        td["observation", "wrist_image"] = torch.ones(2, 3, 16, 16, dtype=torch.uint8)
        policy(td)
        assert set(dummy.last_batch) >= {
            "observation.images.image",
            "observation.images.image2",
        }
        assert (dummy.last_batch["observation.images.image2"] == 1).all()

    def test_pre_and_postprocessor(self):
        dummy = _DummyChunkPolicy(2, 3, value=1.0)

        def preprocessor(batch):
            return {**batch, "observation.state": batch["observation.state"] * 0}

        policy = LeRobotPolicyWrapper(
            dummy,
            action_dim=3,
            chunk_size=2,
            preprocessor=preprocessor,
            postprocessor=lambda chunk: chunk * 2 + 10,
        )
        out = policy(_make_obs_td())
        assert (dummy.last_batch["observation.state"] == 0).all()
        assert (out["vla_action", "chunk"] == 12).all()

    def test_from_pretrained_requires_lerobot(self, monkeypatch):
        monkeypatch.setattr("torchrl.modules.vla.wrappers._has_lerobot", False)
        with pytest.raises(ImportError, match="package is required"):
            LeRobotPolicyWrapper.from_pretrained(
                "fake/repo", action_dim=7, chunk_size=4
            )

    @pytest.mark.skipif(not _has_lerobot, reason="lerobot not installed")
    def test_from_pretrained_rejects_processors(self):
        with pytest.raises(TypeError, match="LeRobotPolicyWrapper\\(policy"):
            LeRobotPolicyWrapper.from_pretrained(
                "fake/repo", action_dim=7, chunk_size=4, preprocessor=lambda b: b
            )

    @pytest.mark.skipif(not _has_lerobot, reason="lerobot not installed")
    def test_from_pretrained_loads_policy_and_processors(self, tmp_path):
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        torch.manual_seed(0)
        state_dim, action_dim, chunk_size = 5, 3, 2
        config = ACTConfig(
            input_features={
                "observation.state": PolicyFeature(FeatureType.STATE, (state_dim,)),
                "observation.images.image": PolicyFeature(
                    FeatureType.VISUAL, (3, 16, 16)
                ),
            },
            output_features={
                "action": PolicyFeature(FeatureType.ACTION, (action_dim,))
            },
            chunk_size=chunk_size,
            n_action_steps=chunk_size,
            dim_model=16,
            n_heads=2,
            dim_feedforward=32,
            n_encoder_layers=1,
            n_decoder_layers=1,
            use_vae=False,
            pretrained_backbone_weights=None,
            device="cpu",
        )
        stats = {
            "observation.state": {
                "mean": torch.full((state_dim,), 1.0),
                "std": torch.full((state_dim,), 3.0),
            },
            "observation.images.image": {
                "mean": torch.full((3, 1, 1), 0.5),
                "std": torch.full((3, 1, 1), 0.25),
            },
            "action": {
                "mean": torch.full((action_dim,), 10.0),
                "std": torch.full((action_dim,), 2.0),
            },
        }
        lerobot_policy = ACTPolicy(config)
        preprocessor, postprocessor = make_pre_post_processors(
            config, dataset_stats=stats
        )
        lerobot_policy.save_pretrained(tmp_path)
        preprocessor.save_pretrained(tmp_path)
        postprocessor.save_pretrained(tmp_path)
        # Hub checkpoints are often saved with a CUDA device processor; loading
        # must still work on a CPU-only host.
        preprocessor_file = tmp_path / "policy_preprocessor.json"
        saved = json.loads(preprocessor_file.read_text())
        for step in saved["steps"]:
            if step.get("registry_name") == "device_processor":
                step["config"]["device"] = "cuda"
        preprocessor_file.write_text(json.dumps(saved))

        policy = LeRobotPolicyWrapper.from_pretrained(
            str(tmp_path), action_dim=action_dim, chunk_size=chunk_size
        )
        td = TensorDict(
            {
                "observation": {
                    "image": torch.rand(2, 3, 16, 16),
                    "state": torch.randn(2, state_dim),
                },
                "language_instruction": NonTensorStack("pick", "place"),
            },
            batch_size=[2],
        )
        chunk = policy(td.clone())["vla_action", "chunk"]

        batch = {
            "observation.images.image": td["observation", "image"],
            "observation.state": td["observation", "state"],
            "task": ["pick", "place"],
        }
        with torch.no_grad():
            expected = postprocessor(
                lerobot_policy.predict_action_chunk(preprocessor(dict(batch)))
            )
            raw = lerobot_policy.predict_action_chunk(dict(batch))
        assert chunk.shape == (2, chunk_size, action_dim)
        torch.testing.assert_close(chunk.detach(), expected)
        # the processors changed the result: inputs were normalized and the
        # actions unnormalized
        assert not torch.allclose(chunk.detach(), raw)


@pytest.mark.skipif(
    not _has_onnx_export, reason="onnx, onnxscript and onnxruntime are needed"
)
class TestExportOnnxPolicy:
    observation_key = ("robot", "observation")

    def _make_policy(self, rnn):
        torch.manual_seed(0)
        layers, width, in_key = [], 5, self.observation_key
        if rnn is not None:
            layers.append(
                rnn(
                    input_size=5,
                    hidden_size=8,
                    num_layers=2,
                    in_key=self.observation_key,
                    out_key="features",
                )
            )
            width, in_key = 8, "features"
        head = TensorDictModule(
            nn.Sequential(
                MLP(in_features=width, out_features=3, num_cells=[16]),
                AddStateIndependentNormalScale(3),
            ),
            in_keys=[in_key],
            out_keys=["loc", "scale"],
        )
        actor = ProbabilisticActor(
            TensorDictSequential(*layers, head),
            in_keys=["loc", "scale"],
            distribution_class=TanhNormal,
        )
        with torch.no_grad():
            for parameter in actor.parameters():
                parameter.normal_(0.0, 0.5)
        norm = ObservationNorm(
            loc=torch.linspace(-1.0, 1.0, 5),
            scale=torch.linspace(0.5, 2.0, 5),
            in_keys=[self.observation_key],
            standard_normal=True,
        )
        return TensorDictSequential(norm, actor)

    @pytest.mark.parametrize("rnn", [None, LSTMModule, GRUModule])
    def test_graph_matches_policy_over_an_episode(self, tmp_path, rnn):
        policy = self._make_policy(rnn)
        states = {
            None: [],
            LSTMModule: ["recurrent_state_h", "recurrent_state_c"],
            GRUModule: ["recurrent_state"],
        }[rnn]
        example = TensorDict({self.observation_key: torch.zeros(5)})
        example.update({name: torch.zeros(2, 8) for name in states})
        if states:
            example["is_init"] = torch.zeros(1, dtype=torch.bool)
        with set_exploration_type(ExplorationType.DETERMINISTIC), set_recurrent_mode(
            False
        ):
            path = export_onnx_policy(policy.eval(), tmp_path / "policy.onnx", example)
        session = onnxruntime.InferenceSession(str(path))
        assert [(i.name, i.shape) for i in session.get_inputs()] == [
            ("robot_observation", [5])
        ] + [(name, [2, 8]) for name in states] + ([("is_init", [1])] if states else [])
        assert [(o.name, o.shape) for o in session.get_outputs()] == [
            ("action", [3])
        ] + [(f"next_{name}", [2, 8]) for name in states]

        observations = torch.randn(1, 6, 5)
        episode = TensorDict(
            {
                self.observation_key: observations,
                "is_init": torch.arange(6).eq(0).view(1, 6, 1),
            },
            batch_size=[1, 6],
        )
        with set_exploration_type(ExplorationType.DETERMINISTIC), set_recurrent_mode(
            True
        ), torch.no_grad():
            expected = policy(episode)["action"][0]

        feed = {
            name: value.numpy() for name, value in example.flatten_keys("_").items()
        }
        exported = []
        for observation in observations[0]:
            feed["robot_observation"] = observation.numpy()
            outputs = dict(
                zip(
                    [o.name for o in session.get_outputs()],
                    session.run(None, feed),
                )
            )
            exported.append(torch.as_tensor(outputs["action"]))
            for name in states:
                feed[name] = outputs[f"next_{name}"]
        torch.testing.assert_close(
            torch.stack(exported), expected, atol=1e-5, rtol=1e-5
        )

    @pytest.mark.parametrize("training", [True, False])
    def test_training_warning_follows_policy_mode(self, tmp_path, training):
        policy = self._make_policy(None).train(training)
        example = TensorDict({self.observation_key: torch.zeros(5)})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            export_onnx_policy(policy, tmp_path / "policy.onnx", example)
        assert any("training mode" in str(w.message) for w in caught) == training
        assert all(module.training == training for module in policy.modules())

    def test_name_clash_is_rejected(self, tmp_path):
        example = TensorDict(
            {self.observation_key: torch.zeros(5), "robot_observation": torch.zeros(5)}
        )
        two_inputs = TensorDictModule(
            torch.add,
            in_keys=["robot_observation", self.observation_key],
            out_keys=["action"],
        )
        with pytest.raises(ValueError, match="robot_observation"):
            export_onnx_policy(two_inputs, tmp_path / "policy.onnx", example)
        with pytest.raises(ValueError, match="robot_observation"):
            export_onnx_policy(
                self._make_policy(None),
                tmp_path / "policy.onnx",
                example,
                out_keys=[self.observation_key],
            )

    def test_graph_names_follow_keys(self, tmp_path):
        torch.manual_seed(0)
        policy = TensorDictSequential(
            TensorDictModule(
                nn.Sequential(nn.Linear(5, 5), nn.Linear(5, 3)),
                in_keys=[self.observation_key],
                out_keys=["linear"],
            ),
            TensorDictModule(
                nn.Identity(), in_keys=[self.observation_key], out_keys=["copy"]
            ),
        ).eval()
        observation = torch.randn(5)
        example = TensorDict({self.observation_key: observation})
        path = export_onnx_policy(
            policy, tmp_path / "policy.onnx", example, out_keys=["linear", "copy"]
        )
        session = onnxruntime.InferenceSession(str(path))
        assert [i.name for i in session.get_inputs()] == ["robot_observation"]
        assert [o.name for o in session.get_outputs()] == ["linear", "copy"]
        linear, copy = session.run(None, {"robot_observation": observation.numpy()})
        with torch.no_grad():
            expected = policy(example.clone())
        torch.testing.assert_close(torch.as_tensor(linear), expected["linear"])
        torch.testing.assert_close(torch.as_tensor(copy), observation)

    def test_batched_example_is_rejected(self, tmp_path):
        example = TensorDict({self.observation_key: torch.zeros(1, 5)}, [1])
        with pytest.raises(ValueError, match="unbatched"):
            export_onnx_policy(
                self._make_policy(None), tmp_path / "policy.onnx", example
            )


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
