# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Tests for MAPPOLoss, IPPOLoss, MultiAgentGAE, and the ValueNorm family.

These tests use synthetic tensordicts so they don't depend on any external
MARL env (VMAS / PettingZoo). They follow the layout pattern from
``test/test_cost.py::TestQMixer`` — per-agent observations under
``("agents", "observation")`` and team-shared reward / done at the root.
"""
from __future__ import annotations

import functools

import pytest
import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule

from torchrl.modules import (
    MultiAgentMLP,
    PercentileValueNorm,
    PopArtValueNorm,
    ProbabilisticActor,
    RunningValueNorm,
    ValueNorm,
)
from torchrl.modules.distributions import NormalParamExtractor, TanhNormal
from torchrl.objectives import IPPOLoss, MAPPOLoss
from torchrl.objectives.utils import ValueEstimators
from torchrl.objectives.value import GAE, MultiAgentGAE


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _make_actor(n_agents=3, obs_dim=6, action_dim=2, share_params=True):
    backbone = torch.nn.Sequential(
        MultiAgentMLP(
            n_agent_inputs=obs_dim,
            n_agent_outputs=2 * action_dim,
            n_agents=n_agents,
            centralized=False,
            share_params=share_params,
        ),
        NormalParamExtractor(),
    )
    module = TensorDictModule(
        backbone,
        in_keys=[("agents", "observation")],
        out_keys=[("agents", "loc"), ("agents", "scale")],
    )
    return ProbabilisticActor(
        module=module,
        in_keys={"loc": ("agents", "loc"), "scale": ("agents", "scale")},
        out_keys=[("agents", "action")],
        distribution_class=TanhNormal,
        return_log_prob=True,
    )


def _make_critic(n_agents=3, obs_dim=6, centralized=True, share_params=True):
    return TensorDictModule(
        MultiAgentMLP(
            n_agent_inputs=obs_dim,
            n_agent_outputs=1,
            n_agents=n_agents,
            centralized=centralized,
            share_params=share_params,
        ),
        in_keys=[("agents", "observation")],
        out_keys=[("agents", "state_value")],
    )


def _make_data(
    B=2, T=10, n_agents=3, obs_dim=6, action_dim=2, per_agent_reward=False, device="cpu"
):
    torch.manual_seed(0)
    obs = torch.randn(B, T, n_agents, obs_dim, device=device)
    next_obs = torch.randn(B, T, n_agents, obs_dim, device=device)
    if per_agent_reward:
        reward_shape = (B, T, n_agents, 1)
    else:
        reward_shape = (B, T, 1)
    reward = torch.randn(*reward_shape, device=device)
    done = torch.zeros(B, T, 1, dtype=torch.bool, device=device)
    terminated = torch.zeros(B, T, 1, dtype=torch.bool, device=device)
    return TensorDict(
        {
            "agents": TensorDict({"observation": obs}, [B, T, n_agents]),
            "next": TensorDict(
                {
                    "agents": TensorDict({"observation": next_obs}, [B, T, n_agents]),
                    "reward": reward,
                    "done": done,
                    "terminated": terminated,
                },
                [B, T],
            ),
        },
        [B, T],
        device=device,
    )


def _attach_action_and_logprob(td: TensorDict, actor: ProbabilisticActor, loss):
    with torch.no_grad():
        sampled = actor(td.clone())
    td[("agents", "action")] = sampled[("agents", "action")]
    td[loss.tensor_keys.sample_log_prob] = sampled[loss.tensor_keys.sample_log_prob]
    return td


# --------------------------------------------------------------------------
# MultiAgentGAE
# --------------------------------------------------------------------------


class TestMultiAgentGAE:
    def test_team_reward_broadcast(self):
        n_agents = 3
        critic = _make_critic(n_agents=n_agents)
        gae = MultiAgentGAE(gamma=0.99, lmbda=0.95, value_network=critic)
        gae.set_keys(value=("agents", "state_value"))
        td = _make_data(n_agents=n_agents, per_agent_reward=False)
        gae(td)
        # advantage matches the critic's per-agent value shape
        assert td[gae.tensor_keys.advantage].shape[-2] == n_agents
        assert td[gae.tensor_keys.advantage].shape[-1] == 1
        assert (
            td[gae.tensor_keys.value_target].shape
            == td[gae.tensor_keys.advantage].shape
        )

    def test_per_agent_reward_passthrough(self):
        n_agents = 3
        critic = _make_critic(n_agents=n_agents, centralized=False)
        gae = MultiAgentGAE(gamma=0.99, lmbda=0.95, value_network=critic)
        gae.set_keys(value=("agents", "state_value"))
        td = _make_data(n_agents=n_agents, per_agent_reward=True)
        gae(td)
        assert td[gae.tensor_keys.advantage].shape[-2] == n_agents

    def test_grouped_advantage_keeps_agents_independent(self):
        n_agents = 3
        critic = _make_critic(n_agents=n_agents)
        group = torch.tensor([0, 0, 1, 1]).view(4, 1, 1).expand(4, 5, 1)
        td = _make_data(B=4, T=5, n_agents=n_agents)
        td["task_id"] = group
        gae = MultiAgentGAE(
            gamma=0.99,
            lmbda=0.95,
            value_network=critic,
            average_gae=True,
            group_key="task_id",
        )
        gae.set_keys(value=("agents", "state_value"))
        gae(td)
        advantage = td[gae.tensor_keys.advantage]
        for group_id in (0, 1):
            for agent in range(n_agents):
                values = advantage[..., agent, :][group == group_id]
                torch.testing.assert_close(
                    values.mean(), torch.zeros(()), atol=1e-5, rtol=0
                )
                torch.testing.assert_close(
                    values.std(), torch.ones(()), atol=1e-5, rtol=0
                )

    def test_valid_mask_keeps_agents_independent(self):
        batch, time, n_agents = 2, 4, 3
        valid = torch.tensor([[True, True, False, False], [True, True, True, False]])
        value = torch.randn(batch, time, n_agents, 1)
        next_value = torch.randn_like(value)
        invalid = ~valid[..., None, None].expand_as(value)
        value[invalid] = torch.nan
        next_value[invalid] = torch.nan
        td = TensorDict(
            {
                "state_value": value,
                "collector": {"mask": valid},
                "next": {
                    "state_value": next_value,
                    "reward": torch.randn(batch, time, 1),
                    "done": torch.zeros(batch, time, 1, dtype=torch.bool),
                    "terminated": torch.zeros(batch, time, 1, dtype=torch.bool),
                },
            },
            [batch, time],
        )
        td["next", "reward"][~valid] = torch.nan
        gae = MultiAgentGAE(
            gamma=0.99,
            lmbda=0.95,
            value_network=None,
            average_gae=True,
        )
        gae.set_keys(valid=("collector", "mask"))
        gae(td)

        advantage = td[gae.tensor_keys.advantage]
        assert not advantage[invalid].any()
        assert not td[gae.tensor_keys.value_target][invalid].any()
        for agent in range(n_agents):
            values = advantage[..., agent, :][valid]
            torch.testing.assert_close(
                values.mean(), torch.zeros(()), atol=1e-5, rtol=0
            )
            torch.testing.assert_close(values.std(), torch.ones(()), atol=1e-5, rtol=0)

    def test_broadcast_error_on_bad_shape(self):
        gae = MultiAgentGAE(gamma=0.99, lmbda=0.95, value_network=None, agent_dim=-2)
        # value has ndim=4 (B, T, n_agents, 1); a 2-D reward is neither
        # per-agent nor team-shared, so the helper must reject it.
        bad_tensor = torch.zeros(4, 5)
        target = torch.zeros(4, 5, 3, 1)
        with pytest.raises(ValueError, match="expected the reward/done/terminated"):
            gae._broadcast_to_agents(bad_tensor, target, agent_dim=-2)

    def test_value_estimator_enum_registered(self):
        # MAGAE is wired up in default_value_kwargs and the enum.
        from torchrl.objectives.utils import default_value_kwargs

        kw = default_value_kwargs(ValueEstimators.MAGAE)
        assert "gamma" in kw and "lmbda" in kw


# --------------------------------------------------------------------------
# ValueNorm — abstract base + the two concrete implementations
# --------------------------------------------------------------------------


class TestValueNormBase:
    def test_abstract_base_is_not_instantiable(self):
        with pytest.raises(TypeError):
            ValueNorm(shape=1)  # type: ignore[abstract]

    def test_legacy_subclass_without_scale_still_instantiates(self):
        """Subclasses written before scale() existed must keep working (with a
        deprecation warning) until scale() becomes abstract in v0.16."""

        class LegacyNorm(ValueNorm):
            def update(self, value_target):
                pass

            def normalize(self, value_target):
                return value_target

            def denormalize(self, normalised_value):
                return normalised_value

        with pytest.warns(DeprecationWarning, match="abstract in v0.16"):
            vn = LegacyNorm(shape=1)
        x = torch.randn(4, 1)
        vn.update(x)
        torch.testing.assert_close(vn.denormalize(vn.normalize(x)), x)
        with pytest.raises(NotImplementedError, match="scale"):
            vn.scale()

    @pytest.mark.parametrize(
        "cls", [PopArtValueNorm, RunningValueNorm, PercentileValueNorm]
    )
    def test_scale_is_normalize_slope(self, cls):
        """scale() must be the multiplicative factor applied by normalize():
        normalize(a) - normalize(b) == (a - b) / scale()."""
        torch.manual_seed(0)
        vn = cls(shape=1)
        for _ in range(5):
            vn.update(torch.randn(256, 1) * 3.0 + 1.0)
        a = torch.randn(16, 1)
        b = torch.randn(16, 1)
        torch.testing.assert_close(
            (vn.normalize(a) - vn.normalize(b)) * vn.scale(), a - b
        )


class TestPopArtValueNorm:
    def test_running_stats_converge(self):
        torch.manual_seed(0)
        vn = PopArtValueNorm(shape=1)
        x = torch.randn(4096, 1) * 5.0 + 2.0
        for _ in range(200):
            vn.update(x)
        mean, var = vn._running_stats()
        assert abs(mean.item() - 2.0) < 0.2
        assert abs(var.sqrt().item() - 5.0) < 0.5

    def test_denormalize_inverts_normalize(self):
        torch.manual_seed(0)
        vn = PopArtValueNorm(shape=1)
        x = torch.randn(512, 1) * 3.0 + 1.0
        for _ in range(50):
            vn.update(x)
        y = torch.randn(64, 1) * 3.0 + 1.0
        recovered = vn.denormalize(vn.normalize(y))
        torch.testing.assert_close(recovered, y, rtol=1e-4, atol=1e-4)

    def test_bad_shape_raises(self):
        vn = PopArtValueNorm(shape=1)
        with pytest.raises(ValueError, match="trailing shape"):
            vn.update(torch.randn(4, 8))  # trailing 8 != 1


class TestRunningValueNorm:
    def test_running_stats_converge(self):
        """Exact running stats should be very tight even after few updates."""
        torch.manual_seed(0)
        vn = RunningValueNorm(shape=1)
        x = torch.randn(4096, 1) * 5.0 + 2.0
        for _ in range(20):
            vn.update(x)
        assert abs(vn.mean.item() - 2.0) < 0.1
        assert abs(vn._var().sqrt().item() - 5.0) < 0.1

    def test_denormalize_inverts_normalize(self):
        torch.manual_seed(0)
        vn = RunningValueNorm(shape=1)
        for _ in range(10):
            vn.update(torch.randn(256, 1) * 3.0 + 1.0)
        y = torch.randn(64, 1) * 3.0 + 1.0
        recovered = vn.denormalize(vn.normalize(y))
        torch.testing.assert_close(recovered, y, rtol=1e-4, atol=1e-4)

    def test_no_decay(self):
        """RunningValueNorm should not be biased by sample order (no EMA)."""
        torch.manual_seed(0)
        vn = RunningValueNorm(shape=1)
        # Feed two batches with very different scales; running stats should
        # land at the true combined mean rather than getting dominated by
        # whichever batch came last (which is what an EMA would do).
        a = torch.full((1000, 1), 1.0)
        b = torch.full((1000, 1), 5.0)
        vn.update(a)
        vn.update(b)
        # Combined mean of 1000 ones + 1000 fives = 3.0 exactly.
        assert abs(vn.mean.item() - 3.0) < 1e-4


class TestPercentileValueNorm:
    def test_ema_tracks_batch_quantiles(self):
        vn = PercentileValueNorm(shape=1, rate=0.5)
        # linspace(0, 100, 101) has exact 5th / 95th percentiles at 5 and 95.
        x = torch.linspace(0.0, 100.0, steps=101).unsqueeze(-1)
        vn.update(x)
        torch.testing.assert_close(vn.low, torch.tensor([2.5]))
        torch.testing.assert_close(vn.high, torch.tensor([47.5]))
        vn.update(x)
        torch.testing.assert_close(vn.low, torch.tensor([3.75]))
        torch.testing.assert_close(vn.high, torch.tensor([71.25]))

    def test_min_scale_clamps_degenerate_span(self):
        """Constant targets give a zero span; normalize must not blow up."""
        vn = PercentileValueNorm(shape=1, rate=1.0)
        vn.update(torch.full((100, 1), 0.5))
        torch.testing.assert_close(vn.scale(), torch.tensor([1.0]))
        torch.testing.assert_close(
            vn.normalize(torch.tensor([0.25])), torch.tensor([0.25])
        )

    def test_scale_only_by_default(self):
        """center=False (default) must rescale without shifting."""
        vn = PercentileValueNorm(shape=1, rate=1.0)
        vn.update(torch.linspace(0.0, 200.0, steps=201).unsqueeze(-1))
        # low=10, high=190 -> span 180
        torch.testing.assert_close(
            vn.normalize(torch.tensor([90.0])), torch.tensor([0.5])
        )
        torch.testing.assert_close(
            vn.normalize(torch.tensor([0.0])), torch.tensor([0.0])
        )
        y = torch.randn(32, 1)
        torch.testing.assert_close(vn.denormalize(vn.normalize(y)), y)

    def test_center_maps_percentile_range_to_unit_interval(self):
        vn = PercentileValueNorm(shape=1, rate=1.0, center=True)
        vn.update(torch.linspace(0.0, 200.0, steps=201).unsqueeze(-1))
        torch.testing.assert_close(
            vn.normalize(torch.tensor([10.0])), torch.tensor([0.0])
        )
        torch.testing.assert_close(
            vn.normalize(torch.tensor([190.0])), torch.tensor([1.0])
        )
        y = torch.randn(32, 1)
        torch.testing.assert_close(vn.denormalize(vn.normalize(y)), y)

    def test_per_element_shape(self):
        """Quantiles are tracked per trailing element (e.g. per agent)."""
        vn = PercentileValueNorm(shape=(2, 1), rate=1.0)
        a = torch.linspace(0.0, 100.0, steps=101)
        b = torch.linspace(0.0, 200.0, steps=101)
        x = torch.stack([a, b], dim=-1).unsqueeze(-1)  # (101, 2, 1)
        vn.update(x)
        torch.testing.assert_close(vn.scale(), torch.tensor([[90.0], [180.0]]))

    def test_bad_args_raise(self):
        with pytest.raises(ValueError, match="quantiles"):
            PercentileValueNorm(quantiles=(0.9, 0.1))
        with pytest.raises(ValueError, match="rate"):
            PercentileValueNorm(rate=1.5)
        with pytest.raises(ValueError, match="min_scale"):
            PercentileValueNorm(min_scale=0.0)
        vn = PercentileValueNorm(shape=1)
        with pytest.raises(ValueError, match="trailing shape"):
            vn.update(torch.randn(4, 8))


# --------------------------------------------------------------------------
# ValueNorm with validity masks
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "make_norm",
    [
        functools.partial(PopArtValueNorm, beta=0.9),
        RunningValueNorm,
        functools.partial(PercentileValueNorm, rate=0.5, min_scale=1e-3, center=True),
    ],
    ids=["popart", "running", "percentile"],
)
class TestValueNormMask:
    def test_masked_targets_are_excluded(self, make_norm):
        """Each agent must get the stats of its own valid targets."""
        torch.manual_seed(0)
        n_agents = 3
        vn = make_norm(shape=(n_agents, 1))
        agent_norms = [make_norm(shape=1) for _ in range(n_agents)]
        for step in range(4):
            target = torch.randn(4, 5, n_agents, 1) * 3.0 + 1.0
            mask = torch.rand(4, 5, n_agents, 1) > 0.5
            if step < n_agents:
                mask[..., step, :] = False  # no valid target for this agent
            target[~mask] = torch.nan
            vn.update(target, mask=mask)
            for agent, agent_norm in enumerate(agent_norms):
                valid = target[..., agent, :][mask[..., agent, 0]]
                if valid.numel():
                    agent_norm.update(valid)
        x = torch.randn(n_agents, 1)
        expected = torch.stack([vn_.normalize(x_) for vn_, x_ in zip(agent_norms, x)])
        torch.testing.assert_close(vn.normalize(x), expected)
        torch.testing.assert_close(
            vn.scale(), torch.stack([vn_.scale() for vn_ in agent_norms])
        )

    def test_full_mask_matches_no_mask(self, make_norm):
        torch.manual_seed(0)
        vn, vn_mask = make_norm(shape=1), make_norm(shape=1)
        for _ in range(3):
            target = torch.randn(4, 5, 1)
            vn.update(target)
            vn_mask.update(target, mask=torch.ones_like(target, dtype=torch.bool))
        for key, value in vn.state_dict().items():
            torch.testing.assert_close(vn_mask.state_dict()[key], value)

    @pytest.mark.parametrize("warm_up", [True, False])
    def test_empty_mask_keeps_stats(self, make_norm, warm_up):
        torch.manual_seed(0)
        vn = make_norm(shape=1)
        if warm_up:
            vn.update(torch.randn(64, 1) * 3.0 + 1.0)
        before = {key: value.clone() for key, value in vn.state_dict().items()}
        target = torch.randn(8, 1)
        vn.update(target, mask=torch.zeros_like(target, dtype=torch.bool))
        for key, value in vn.state_dict().items():
            assert torch.equal(value, before[key])


@pytest.mark.parametrize(
    "cls,key", [(PopArtValueNorm, "debiasing_term"), (RunningValueNorm, "count")]
)
def test_value_norm_loads_scalar_weight(cls, key):
    """Older checkpoints store one weight for all the elements."""
    vn = cls(shape=(3, 1))
    vn.update(torch.randn(16, 3, 1))
    state_dict = vn.state_dict()
    state_dict[key] = state_dict[key][0, 0].clone()
    vn_loaded = cls(shape=(3, 1))
    vn_loaded.load_state_dict(state_dict)
    torch.testing.assert_close(vn_loaded.scale(), vn.scale())


# --------------------------------------------------------------------------
# MAPPOLoss
# --------------------------------------------------------------------------


class TestMAPPOLoss:
    def test_forward_shapes_and_backward(self):
        actor = _make_actor()
        critic = _make_critic(centralized=True)
        loss_mod = MAPPOLoss(actor, critic)
        loss_mod.set_keys(value=("agents", "state_value"), action=("agents", "action"))

        td = _make_data()
        _attach_action_and_logprob(td, actor, loss_mod)
        out = loss_mod(td)

        for k in ("loss_objective", "loss_entropy", "loss_critic"):
            assert k in out, f"missing key {k}"
            assert out[k].shape == torch.Size(
                []
            ), f"{k} should be scalar, got {out[k].shape}"

        # Gradients reach both actor and critic.
        total = out["loss_objective"] + out["loss_entropy"] + out["loss_critic"]
        total.backward()
        actor_grads = [
            p.grad
            for p in loss_mod.actor_network_params.values(True, True)
            if isinstance(p, torch.nn.Parameter) and p.grad is not None
        ]
        critic_grads = [
            p.grad
            for p in loss_mod.critic_network_params.values(True, True)
            if isinstance(p, torch.nn.Parameter) and p.grad is not None
        ]
        assert len(actor_grads) > 0, "actor received no grads"
        assert len(critic_grads) > 0, "critic received no grads"

    def test_centralized_critic_uses_full_team_obs(self):
        """Perturbing one agent's obs must change every agent's value."""
        actor = _make_actor()
        critic = _make_critic(centralized=True)
        loss_mod = MAPPOLoss(actor, critic)
        loss_mod.set_keys(value=("agents", "state_value"), action=("agents", "action"))

        td = _make_data()
        with torch.no_grad():
            v_before = critic(td.clone())[("agents", "state_value")]
            td2 = td.clone()
            td2["agents", "observation"][..., 0, :] += 5.0  # perturb agent 0
            v_after = critic(td2)[("agents", "state_value")]

        # Other agents' values must change (centralised critic saw the perturb).
        diff = (v_before - v_after).abs().mean(dim=(0, 1, 3))
        assert diff[1] > 1e-6, "Centralised critic ignored cross-agent obs change"
        assert diff[2] > 1e-6, "Centralised critic ignored cross-agent obs change"

    @pytest.mark.parametrize("share_params", [True, False])
    def test_share_params_modes(self, share_params):
        actor = _make_actor(share_params=share_params)
        critic = _make_critic(centralized=True, share_params=share_params)
        loss_mod = MAPPOLoss(actor, critic)
        loss_mod.set_keys(value=("agents", "state_value"), action=("agents", "action"))
        td = _make_data()
        _attach_action_and_logprob(td, actor, loss_mod)
        out = loss_mod(td)
        assert out["loss_objective"].shape == torch.Size([])

    def test_value_norm_round_trip(self):
        """With PopArtValueNorm, critic loss should remain bounded across many updates."""
        torch.manual_seed(0)
        actor = _make_actor()
        critic = _make_critic(centralized=True)
        vn = PopArtValueNorm(shape=1)
        loss_mod = MAPPOLoss(actor, critic, value_norm=vn)
        loss_mod.set_keys(value=("agents", "state_value"), action=("agents", "action"))

        critic_losses = []
        for step in range(8):
            td = _make_data(B=2, T=10)
            # inflate reward scale over time to stress normalisation
            td["next", "reward"] *= (step + 1) * 10.0
            _attach_action_and_logprob(td, actor, loss_mod)
            out = loss_mod(td)
            critic_losses.append(out["loss_critic"].item())

        # Without ValueNorm a 10x reward inflation would blow critic loss up
        # quadratically; with ValueNorm it should stay roughly bounded.
        assert max(critic_losses) < 10.0, f"critic loss exploded: {critic_losses}"

    def test_default_value_estimator_is_magae(self):
        actor = _make_actor()
        critic = _make_critic(centralized=True)
        loss_mod = MAPPOLoss(actor, critic)
        loss_mod.set_keys(value=("agents", "state_value"), action=("agents", "action"))
        loss_mod.make_value_estimator()
        assert loss_mod.value_type == ValueEstimators.MAGAE
        assert isinstance(loss_mod._value_estimator, MultiAgentGAE)

    def test_make_value_estimator_falls_through_for_non_magae(self):
        """Selecting a non-MAGAE estimator goes through the parent class."""
        actor = _make_actor()
        critic = _make_critic(centralized=False)
        loss_mod = MAPPOLoss(actor, critic)
        loss_mod.set_keys(value=("agents", "state_value"), action=("agents", "action"))
        loss_mod.make_value_estimator(ValueEstimators.GAE)
        assert isinstance(loss_mod._value_estimator, GAE)
        assert not isinstance(loss_mod._value_estimator, MultiAgentGAE)

    # -- bug-fix regression tests ------------------------------------------

    def test_value_norm_not_double_registered(self):
        """``value_norm`` must show up exactly once in ``state_dict()``.

        Regression: the original PR called both ``self.value_norm = vn`` and
        ``self.add_module("_value_norm_module", vn)``, so the ValueNorm's
        buffers ended up serialised twice and ``load_state_dict`` could
        silently load stale stats from the duplicate prefix.
        """
        actor = _make_actor()
        critic = _make_critic(centralized=True)
        vn = PopArtValueNorm(shape=1)
        loss_mod = MAPPOLoss(actor, critic, value_norm=vn)
        sd = loss_mod.state_dict()
        vn_keys = [k for k in sd.keys() if "value_norm" in k]
        # Exactly the three buffers from PopArtValueNorm, each appearing once.
        assert sorted(vn_keys) == [
            "value_norm.debiasing_term",
            "value_norm.running_mean",
            "value_norm.running_mean_sq",
        ]

    def test_value_norm_state_dict_round_trip(self):
        """``state_dict`` save / load with ``value_norm`` round-trips cleanly."""
        torch.manual_seed(0)
        actor = _make_actor()
        critic = _make_critic(centralized=True)
        vn1 = PopArtValueNorm(shape=1)
        loss_a = MAPPOLoss(actor, critic, value_norm=vn1)
        for _ in range(20):
            vn1.update(torch.randn(64, 1) * 3.0 + 2.0)

        # Build a sibling, load weights, confirm the running stats arrived.
        vn2 = PopArtValueNorm(shape=1)
        loss_b = MAPPOLoss(
            _make_actor(), _make_critic(centralized=True), value_norm=vn2
        )
        loss_b.load_state_dict(loss_a.state_dict())
        torch.testing.assert_close(vn2.running_mean, vn1.running_mean)
        torch.testing.assert_close(vn2.running_mean_sq, vn1.running_mean_sq)
        torch.testing.assert_close(vn2.debiasing_term, vn1.debiasing_term)

    def test_value_norm_composes_with_clip_value(self):
        """``clip_value`` must keep working when ``value_norm`` is attached.

        Regression: the original ``loss_critic`` override silently dropped
        the parent's value-clipping branch (no ``value_clip_fraction`` in
        the output dict) whenever a ``ValueNorm`` was set.
        """
        torch.manual_seed(0)
        actor = _make_actor()
        critic = _make_critic(centralized=True)
        vn = PopArtValueNorm(shape=1)
        loss_mod = MAPPOLoss(actor, critic, value_norm=vn, clip_value=0.2)
        loss_mod.set_keys(value=("agents", "state_value"), action=("agents", "action"))
        td = _make_data()
        _attach_action_and_logprob(td, actor, loss_mod)
        out = loss_mod(td)
        # ``clip_fraction`` (PPO ratio) is always present; the value-clip
        # fraction is the one that disappeared in the regression.
        assert "value_clip_fraction" in out

    def test_value_norm_separate_losses_detaches_actor_grads(self):
        """``separate_losses=True`` must still detach when ``value_norm`` is on.

        Regression: the original override skipped the ``tensordict.detach()``
        step from the parent's ``loss_critic``, so gradients from the critic
        loss flowed back into the actor params — the opposite of what
        ``separate_losses=True`` asks for.
        """
        torch.manual_seed(0)
        actor = _make_actor()
        critic = _make_critic(centralized=True)
        vn = PopArtValueNorm(shape=1)
        loss_mod = MAPPOLoss(
            actor,
            critic,
            value_norm=vn,
            separate_losses=True,
        )
        loss_mod.set_keys(value=("agents", "state_value"), action=("agents", "action"))
        td = _make_data()
        _attach_action_and_logprob(td, actor, loss_mod)
        out = loss_mod(td)
        # Only the critic loss is asked to backprop — actor params must end
        # up with zero / None grads because ``separate_losses=True`` should
        # have detached the tensordict before the critic forward.
        out["loss_critic"].backward()
        actor_grads = [
            p.grad
            for p in loss_mod.actor_network_params.values(True, True)
            if isinstance(p, torch.nn.Parameter)
        ]
        for g in actor_grads:
            assert g is None or torch.all(
                g == 0
            ), "actor params received critic-loss gradients despite separate_losses=True"

    def test_no_spurious_annotation_warnings_on_instantiation(self):
        """No ``actor_network_params wasn't part of the annotations`` warnings.

        Regression: declaring ``actor_network: TensorDictModule`` /
        ``critic_network: TensorDictModule`` at MAPPOLoss class level
        shadowed the parent's annotations dict (which is *not* inherited),
        and ``LossModule.convert_to_functional`` warned about the missing
        ``*_network_params`` names on every instantiation.
        """
        import warnings as _warnings

        actor = _make_actor()
        critic = _make_critic(centralized=True)
        with _warnings.catch_warnings(record=True) as caught:
            _warnings.simplefilter("always")
            MAPPOLoss(actor, critic)
        annotation_warnings = [
            w for w in caught if "wasn't part of the annotations" in str(w.message)
        ]
        assert not annotation_warnings, (
            f"got annotation warnings during MAPPOLoss instantiation: "
            f"{[str(w.message) for w in annotation_warnings]}"
        )


# --------------------------------------------------------------------------
# IPPOLoss
# --------------------------------------------------------------------------


class TestIPPOLoss:
    def test_forward_shapes_and_backward(self):
        actor = _make_actor()
        critic = _make_critic(centralized=False)
        loss_mod = IPPOLoss(actor, critic)
        loss_mod.set_keys(value=("agents", "state_value"), action=("agents", "action"))

        td = _make_data()
        _attach_action_and_logprob(td, actor, loss_mod)
        out = loss_mod(td)

        for k in ("loss_objective", "loss_entropy", "loss_critic"):
            assert out[k].shape == torch.Size([])

        (out["loss_objective"] + out["loss_critic"]).backward()

    def test_decentralized_critic_ignores_other_agents(self):
        """IPPO critic must depend only on the agent's own observation."""
        critic = _make_critic(centralized=False)
        td = _make_data()
        with torch.no_grad():
            v_before = critic(td.clone())[("agents", "state_value")]
            td2 = td.clone()
            td2["agents", "observation"][..., 0, :] += 5.0  # perturb agent 0
            v_after = critic(td2)[("agents", "state_value")]

        diff = (v_before - v_after).abs().mean(dim=(0, 1, 3))
        # Agent 0's value changed.
        assert diff[0] > 1e-6
        # Agents 1, 2 must be unaffected.
        assert diff[1] < 1e-6
        assert diff[2] < 1e-6


# --------------------------------------------------------------------------
# MAPPOLoss and IPPOLoss with value_norm and validity masks
# --------------------------------------------------------------------------


@pytest.mark.parametrize("loss_cls", [MAPPOLoss, IPPOLoss])
class TestMultiAgentValueNormMask:
    def _make_loss_and_data(self, loss_cls, value_norm, mask_key=None):
        torch.manual_seed(0)
        actor = _make_actor()
        critic = _make_critic(centralized=loss_cls is MAPPOLoss)
        loss_mod = loss_cls(actor, critic, value_norm=value_norm)
        loss_mod.set_keys(value=("agents", "state_value"), action=("agents", "action"))
        if mask_key is not None:
            loss_mod.loss_mask_key = mask_key
        td = _make_data(B=2, T=10)
        _attach_action_and_logprob(td, actor, loss_mod)
        td["advantage"] = torch.randn(2, 10, 3, 1)
        td["value_target"] = 3.0 + torch.randn(2, 10, 3, 1)
        return loss_mod, td

    @staticmethod
    def _make_mask(per_agent=False):
        mask = torch.ones(2, 10, 3, 1, dtype=torch.bool)
        mask[1, 4:] = False
        if per_agent:
            mask[0, 2:, 1] = False
            return mask
        return mask[..., 0, 0]

    @pytest.mark.parametrize("mask_key", [None, "custom_mask"])
    def test_step_mask(self, loss_cls, mask_key):
        """Padded steps must change neither the running stats nor the critic loss."""
        mask = self._make_mask()

        def critic_loss_and_norm(select):
            vn = PopArtValueNorm(shape=1)
            loss_mod, td = self._make_loss_and_data(loss_cls, vn, mask_key)
            td[mask_key or ("collector", "mask")] = mask
            td["value_target"][~mask] = 0.0
            return loss_mod(td[select])["loss_critic"], vn

        loss_padded, vn_padded = critic_loss_and_norm(slice(None))
        loss_valid, vn_valid = critic_loss_and_norm(mask)
        torch.testing.assert_close(loss_padded, loss_valid)
        for key, value in vn_valid.state_dict().items():
            torch.testing.assert_close(vn_padded.state_dict()[key], value)

    @pytest.mark.parametrize("shape", [(1,), (3, 1)])
    def test_per_agent_mask(self, loss_cls, shape):
        vn = PopArtValueNorm(shape=shape)
        loss_mod, td = self._make_loss_and_data(loss_cls, vn)
        mask = self._make_mask(per_agent=True)
        td["collector", "mask"] = mask
        target = td["value_target"]
        target[~mask] = 1000.0
        loss_mod(td)
        if shape == (1,):
            expected = target[mask].mean(0, keepdim=True)
        else:
            expected = torch.stack(
                [target[..., i, :][mask[..., i, 0]].mean(0) for i in range(3)]
            )
        torch.testing.assert_close(vn.denormalize(torch.zeros(shape)), expected)

    @pytest.mark.parametrize("per_agent", [False, True])
    def test_compile(self, loss_cls, per_agent):
        losses = []
        for compiled in (False, True):
            vn = PopArtValueNorm(shape=(3, 1))
            loss_mod, td = self._make_loss_and_data(loss_cls, vn)
            td["collector", "mask"] = self._make_mask(per_agent)
            loss_critic = loss_mod.loss_critic
            if compiled:
                loss_critic = torch.compile(
                    loss_critic, backend="eager", fullgraph=True
                )
            losses.append((loss_critic(td)[0], vn.scale()))
        torch.testing.assert_close(losses[0], losses[1])

    def test_eval_mode_keeps_stats(self, loss_cls):
        vn = PopArtValueNorm(shape=1)
        loss_mod, td = self._make_loss_and_data(loss_cls, vn)
        loss_mod(td)
        before = {key: value.clone() for key, value in vn.state_dict().items()}
        loss_mod.eval()
        loss_mod(td)
        for key, value in vn.state_dict().items():
            assert torch.equal(value, before[key])

    def test_subclass_without_mask(self, loss_cls):
        """Normalisers whose update() doesn't take a mask must keep working."""

        class NoMaskNorm(PopArtValueNorm):
            def update(self, value_target):
                super().update(value_target)

        vn = NoMaskNorm(shape=1)
        loss_mod, td = self._make_loss_and_data(loss_cls, vn)
        td["collector", "mask"] = self._make_mask()
        loss_mod(td)
        torch.testing.assert_close(
            vn.denormalize(torch.zeros(1)), td["value_target"].mean().unsqueeze(0)
        )


if __name__ == "__main__":
    import argparse

    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
