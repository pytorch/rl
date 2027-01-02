# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import pytest
import torch
from tensordict import TensorDict
from tensordict.nn import (
    CompositeDistribution,
    set_composite_lp_aggregate,
    TensorDictModule,
    TensorDictSequential,
)
from torch import nn

from torchrl.data.tensor_specs import Bounded
from torchrl.modules.distributions import (
    Delta,
    NormalParamExtractor,
    TanhDelta,
    TanhNormal,
)
from torchrl.modules.tensordict_module.actors import Actor, ProbabilisticActor
from torchrl.objectives import BCLoss


class TestBCLoss:
    def _make_deterministic_actor(self, action_dim=2, obs_dim=4):
        spec = Bounded(-torch.ones(action_dim), torch.ones(action_dim), (action_dim,))
        module = torch.nn.Linear(obs_dim, action_dim)
        return Actor(module=module, spec=spec)

    def _make_stochastic_actor(self, action_dim=2, obs_dim=4):
        spec = Bounded(-torch.ones(action_dim), torch.ones(action_dim), (action_dim,))
        net = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, 2 * action_dim),
            NormalParamExtractor(),
        )
        module = TensorDictModule(
            net, in_keys=["observation"], out_keys=["loc", "scale"]
        )
        return ProbabilisticActor(
            module=module,
            distribution_class=TanhNormal,
            return_log_prob=True,
            in_keys=["loc", "scale"],
            spec=spec,
        )
        module = torch.nn.Sequential(net)
        return ProbabilisticActor(
            module=module,
            distribution_class=TanhNormal,
            return_log_prob=True,
            in_keys=["loc", "scale"],
            spec=spec,
        )

    def _make_batch(self, batch_size=8, action_dim=2, obs_dim=4):
        return TensorDict(
            {
                "observation": torch.randn(batch_size, obs_dim),
                "action": torch.randn(batch_size, action_dim),
            },
            batch_size=[batch_size],
        )

    def test_output_keys(self):
        actor = self._make_deterministic_actor()
        loss_fn = BCLoss(actor)
        td = self._make_batch()
        loss_td = loss_fn(td)
        assert "loss_bc" in loss_td.keys()

    def test_deterministic_loss_is_scalar(self):
        actor = self._make_deterministic_actor()
        loss_fn = BCLoss(actor)
        td = self._make_batch()
        loss_td = loss_fn(td)
        assert loss_td["loss_bc"].shape == torch.Size([])

    def test_stochastic_loss_is_scalar(self):
        actor = self._make_stochastic_actor()
        loss_fn = BCLoss(actor)
        td = self._make_batch()
        loss_td = loss_fn(td)
        assert loss_td["loss_bc"].shape == torch.Size([])

    def test_deterministic_loss_is_positive(self):
        actor = self._make_deterministic_actor()
        loss_fn = BCLoss(actor)
        td = self._make_batch()
        loss_td = loss_fn(td)
        assert loss_td["loss_bc"].item() >= 0.0

    def test_deterministic_backward(self):
        actor = self._make_deterministic_actor()
        loss_fn = BCLoss(actor)
        td = self._make_batch()
        loss_td = loss_fn(td)
        loss_td["loss_bc"].backward()
        grads = [p.grad for p in actor.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_stochastic_backward(self):
        actor = self._make_stochastic_actor()
        loss_fn = BCLoss(actor)
        td = self._make_batch()
        loss_td = loss_fn(td)
        loss_td["loss_bc"].backward()
        grads = [p.grad for p in actor.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_deterministic_gradients_nonzero(self):
        actor = self._make_deterministic_actor()
        loss_fn = BCLoss(actor)
        td = self._make_batch()
        loss_td = loss_fn(td)
        loss_td["loss_bc"].backward()
        for p in actor.parameters():
            if p.grad is not None:
                assert p.grad.abs().sum() > 0

    def test_stochastic_gradients_nonzero(self):
        actor = self._make_stochastic_actor()
        loss_fn = BCLoss(actor)
        td = self._make_batch()
        loss_td = loss_fn(td)
        loss_td["loss_bc"].backward()
        for p in actor.parameters():
            if p.grad is not None:
                assert p.grad.abs().sum() > 0

    @pytest.mark.parametrize(
        ("loss_function", "expected"),
        [("l1", 1.75), ("l2", 5.25), ("smooth_l1", 1.375)],
    )
    def test_loss_functions_deterministic(self, loss_function, expected):
        module = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            module.weight.copy_(torch.eye(2))
        actor = TensorDictModule(module, in_keys=["observation"], out_keys=["action"])
        loss_fn = BCLoss(actor, loss_function=loss_function)
        td = TensorDict(
            {
                "observation": torch.tensor([[0.0, 0.0], [1.0, -2.0]]),
                "action": torch.tensor([[2.0, 0.0], [0.0, 2.0]]),
            },
            batch_size=[2],
        )
        loss = loss_fn(td)["loss_bc"]
        torch.testing.assert_close(loss, loss.new_tensor(expected))

    @pytest.mark.parametrize("batch", [(8,), (4, 5)])
    @pytest.mark.parametrize("keys", [("mu", "sigma"), (("p", "loc"), ("p", "scale"))])
    def test_continuous_nll_param_keys(self, keys, batch):
        net = nn.Sequential(nn.Linear(4, 4), NormalParamExtractor())
        actor = ProbabilisticActor(
            TensorDictModule(net, in_keys=["observation"], out_keys=list(keys)),
            in_keys=dict(zip(("loc", "scale"), keys)),
            distribution_class=TanhNormal,
        )
        td = TensorDict(
            observation=torch.randn(*batch, 4),
            action=torch.rand(*batch, 2) - 0.5,
            batch_size=batch,
        )
        expected = -actor.get_dist(td.clone()).log_prob(td["action"]).mean()
        torch.testing.assert_close(BCLoss(actor)(td)["loss_bc"], expected)

    @pytest.mark.parametrize("batch", [(8,), (4, 5)])
    def test_categorical_nll(self, batch):
        actor = ProbabilisticActor(
            TensorDictModule(
                nn.Linear(4, 3), in_keys=["observation"], out_keys=["logits"]
            ),
            in_keys=["logits"],
            distribution_class=torch.distributions.Categorical,
        )
        td = TensorDict(
            observation=torch.randn(*batch, 4),
            action=torch.randint(3, batch),
            batch_size=batch,
        )
        expected = -actor.get_dist(td.clone()).log_prob(td["action"]).mean()
        torch.testing.assert_close(BCLoss(actor)(td)["loss_bc"], expected)

    @pytest.mark.parametrize("dist_cls", [Delta, TanhDelta])
    def test_delta_actor_mse(self, dist_cls):
        actor = ProbabilisticActor(
            TensorDictModule(
                nn.Linear(4, 2), in_keys=["observation"], out_keys=["param"]
            ),
            in_keys=["param"],
            distribution_class=dist_cls,
        )
        td = self._make_batch()
        expected = nn.functional.mse_loss(actor(td.clone())["action"], td["action"])
        torch.testing.assert_close(BCLoss(actor)(td)["loss_bc"], expected)

    @pytest.mark.parametrize("aggregate", [False, True])
    def test_composite_nll(self, aggregate):
        params = TensorDictSequential(
            TensorDictModule(
                nn.Linear(4, 7), in_keys=["observation"], out_keys=["hidden"]
            ),
            TensorDictModule(
                lambda x: (x[..., :2], x[..., 2:4].exp(), x[..., 4:]),
                in_keys=["hidden"],
                out_keys=[
                    ("params", "cont", "loc"),
                    ("params", "cont", "scale"),
                    ("params", "disc", "logits"),
                ],
            ),
        )
        actor = ProbabilisticActor(
            params,
            in_keys=["params"],
            distribution_class=CompositeDistribution,
            distribution_kwargs={
                "distribution_map": {
                    "cont": TanhNormal,
                    "disc": torch.distributions.Categorical,
                },
                "name_map": {"cont": ("action", "cont"), "disc": ("action", "disc")},
            },
        )
        action = TensorDict(
            cont=torch.rand(8, 2) - 0.5, disc=torch.randint(3, (8,)), batch_size=[8]
        )
        td = TensorDict(observation=torch.randn(8, 4), action=action, batch_size=[8])
        out = params(td.clone())["params"]
        expected = TanhNormal(**out["cont"]).log_prob(action["cont"])
        expected += torch.distributions.Categorical(**out["disc"]).log_prob(
            action["disc"]
        )
        with set_composite_lp_aggregate(aggregate):
            loss = BCLoss(actor)(td)["loss_bc"]
        torch.testing.assert_close(loss, -expected.mean())

    @pytest.mark.parametrize("loss_function", ["cross_entropy", None])
    @pytest.mark.parametrize("trailing_dim", [False, True])
    @pytest.mark.parametrize("batch", [(8,), (4, 5), (4, 3)])
    def test_cross_entropy_batch_dims(self, batch, trailing_dim, loss_function):
        actor = TensorDictModule(
            nn.Linear(4, 3), in_keys=["observation"], out_keys=["action"]
        )
        observation = torch.randn(*batch, 4)
        action = torch.randint(3, batch)
        expected = nn.functional.cross_entropy(
            actor.module(observation).reshape(-1, 3), action.reshape(-1)
        )
        td = TensorDict(
            observation=observation,
            action=action.unsqueeze(-1) if trailing_dim else action,
            batch_size=batch,
        )
        loss = BCLoss(actor, loss_function=loss_function)
        torch.testing.assert_close(loss(td)["loss_bc"], expected)

    def test_custom_keys(self):
        actor = self._make_deterministic_actor()
        loss_fn = BCLoss(actor)
        loss_fn.set_keys(action="demo_action")
        td = TensorDict(
            {
                "observation": torch.randn(8, 4),
                "demo_action": torch.randn(8, 2),
            },
            batch_size=[8],
        )
        loss_td = loss_fn(td)
        assert "loss_bc" in loss_td.keys()

    def test_in_keys_deterministic(self):
        actor = self._make_deterministic_actor()
        loss_fn = BCLoss(actor)
        assert "observation" in loss_fn.in_keys
        assert "action" in loss_fn.in_keys

    def test_in_keys_stochastic(self):
        actor = self._make_stochastic_actor()
        loss_fn = BCLoss(actor)
        assert "observation" in loss_fn.in_keys
        assert "action" in loss_fn.in_keys

    def test_out_keys(self):
        actor = self._make_deterministic_actor()
        loss_fn = BCLoss(actor)
        assert "loss_bc" in loss_fn.out_keys

    @pytest.mark.parametrize("batch_size", [1, 4, 16])
    def test_batch_sizes(self, batch_size):
        actor = self._make_deterministic_actor()
        loss_fn = BCLoss(actor)
        td = self._make_batch(batch_size=batch_size)
        loss_td = loss_fn(td)
        assert loss_td["loss_bc"].shape == torch.Size([])

    @pytest.mark.parametrize("action_dim,obs_dim", [(2, 4), (4, 8), (6, 12)])
    def test_various_dims(self, action_dim, obs_dim):
        actor = self._make_deterministic_actor(action_dim=action_dim, obs_dim=obs_dim)
        loss_fn = BCLoss(actor)
        td = self._make_batch(action_dim=action_dim, obs_dim=obs_dim)
        loss_td = loss_fn(td)
        assert loss_td["loss_bc"].isfinite()

    def test_loss_changes_with_training_deterministic(self):
        """Loss should decrease after a few gradient steps on a fixed batch (deterministic)."""
        actor = self._make_deterministic_actor()
        loss_fn = BCLoss(actor)
        optimizer = torch.optim.Adam(actor.parameters(), lr=1e-3)
        td = self._make_batch(batch_size=32)

        torch.manual_seed(0)
        initial_loss = loss_fn(td)["loss_bc"].item()

        for _ in range(20):
            optimizer.zero_grad()
            loss = loss_fn(td)["loss_bc"]
            loss.backward()
            optimizer.step()

        final_loss = loss_fn(td)["loss_bc"].item()
        assert (
            final_loss < initial_loss
        ), f"Loss did not decrease: {initial_loss:.4f} -> {final_loss:.4f}"

    def test_loss_changes_with_training_stochastic(self):
        """Loss should decrease after a few gradient steps on a fixed batch (stochastic)."""
        actor = self._make_stochastic_actor()
        loss_fn = BCLoss(actor)
        optimizer = torch.optim.Adam(actor.parameters(), lr=1e-3)
        td = self._make_batch(batch_size=32)

        torch.manual_seed(0)
        initial_loss = loss_fn(td)["loss_bc"].item()

        for _ in range(20):
            optimizer.zero_grad()
            loss = loss_fn(td)["loss_bc"]
            loss.backward()
            optimizer.step()

        final_loss = loss_fn(td)["loss_bc"].item()
        assert (
            final_loss < initial_loss
        ), f"Loss did not decrease: {initial_loss:.4f} -> {final_loss:.4f}"

    def test_custom_action_key(self):
        # set_keys(action=...) must drive BOTH the expert read and the
        # prediction read (the latter used to be hardcoded to "action")
        n_obs, n_act = 3, 4
        actor = TensorDictModule(
            nn.Linear(n_obs, n_act), in_keys=["observation"], out_keys=["my_action"]
        )
        loss = BCLoss(actor, loss_function="l2")
        loss.set_keys(action="my_action")
        assert "my_action" in loss.in_keys
        td = TensorDict(
            {"observation": torch.randn(2, n_obs), "my_action": torch.randn(2, n_act)},
            batch_size=[2],
        )
        out = loss(td)["loss_bc"]
        assert torch.isfinite(out)
        out.backward()

    def test_pad_mask(self):
        # padded elements (pad_mask=True) are excluded from the loss; the mask
        # broadcasts over trailing dims
        n_obs, n_act = 3, 4
        actor = TensorDictModule(
            nn.Linear(n_obs, n_act), in_keys=["observation"], out_keys=["action"]
        )
        loss = BCLoss(actor, loss_function="l1")
        loss.set_keys(pad_mask="is_pad")
        assert "is_pad" in loss.in_keys
        td = TensorDict(
            {"observation": torch.randn(2, n_obs), "action": torch.randn(2, n_act)},
            batch_size=[2],
        )
        td["action"][1] = 1e6  # huge target on the padded sample
        td["is_pad"] = torch.tensor([False, True])
        masked = loss(td)["loss_bc"]
        unmasked = loss(td.exclude("is_pad"))["loss_bc"]
        assert masked < unmasked
        # a missing mask entry behaves exactly like a loss with no pad_mask
        no_mask_loss = BCLoss(actor, loss_function="l1")
        torch.testing.assert_close(
            unmasked, no_mask_loss(td.exclude("is_pad"))["loss_bc"]
        )
        # set_keys(pad_mask=None) resets the key and disables masking
        loss.set_keys(pad_mask=None)
        assert "is_pad" not in loss.in_keys
        torch.testing.assert_close(loss(td)["loss_bc"], unmasked)

    def test_collector_mask(self):
        # ("collector", "mask"), as written by SliceSampler(pad_output=True),
        # is honored without any set_keys() call: padding rows (mask=False) do
        # not contribute, so the loss matches the one over the real rows only.
        n_obs, n_act = 3, 4
        actor = TensorDictModule(
            nn.Linear(n_obs, n_act), in_keys=["observation"], out_keys=["action"]
        )
        loss = BCLoss(actor, loss_function="l1")
        obs = torch.randn(3, n_obs)
        action = torch.randn(3, n_act)
        action[2] = 1e6  # garbage target on the padding row
        td = TensorDict(
            {"observation": obs.clone(), "action": action.clone()}, batch_size=[3]
        )
        td["collector", "mask"] = torch.tensor([True, True, False])
        real = TensorDict(
            {"observation": obs[:2].clone(), "action": action[:2].clone()},
            batch_size=[2],
        )
        torch.testing.assert_close(loss(td)["loss_bc"], loss(real)["loss_bc"])

    def test_collector_mask_can_be_disabled(self):
        n_obs, n_act = 3, 4
        actor = TensorDictModule(
            nn.Linear(n_obs, n_act), in_keys=["observation"], out_keys=["action"]
        )
        loss = BCLoss(actor, loss_function="l1")
        action = torch.randn(3, n_act)
        action[2] = 1e6  # padding row, far from anything the actor can predict
        td = TensorDict(
            {"observation": torch.randn(3, n_obs), "action": action}, batch_size=[3]
        )
        td["collector", "mask"] = torch.tensor([True, True, False])
        masked = loss(td)["loss_bc"]
        loss.loss_mask_key = None
        unmasked = loss(td)["loss_bc"]
        assert masked < unmasked
        torch.testing.assert_close(
            unmasked, loss(td.exclude(("collector", "mask")))["loss_bc"]
        )

    def test_pad_mask_reduction_none(self):
        # with a mask, reduction="none" returns the flat 1D tensor of
        # unmasked loss elements (the _reduce convention)
        n_obs, n_act = 3, 4
        actor = TensorDictModule(
            nn.Linear(n_obs, n_act), in_keys=["observation"], out_keys=["action"]
        )
        loss = BCLoss(actor, loss_function="l1", reduction="none")
        loss.set_keys(pad_mask="is_pad")
        td = TensorDict(
            {
                "observation": torch.randn(2, n_obs),
                "action": torch.randn(2, n_act),
                "is_pad": torch.tensor([False, True]),
            },
            batch_size=[2],
        )
        assert loss(td)["loss_bc"].shape == torch.Size([n_act])
        assert loss(td.exclude("is_pad"))["loss_bc"].shape == torch.Size([2, n_act])

    def test_pad_mask_requires_elementwise_loss(self):
        # a [B, H]-style mask cannot apply to a distribution-based loss whose
        # log_prob has consumed the event dims: expect an informative error
        n_obs, n_act = 3, 4
        actor = TensorDictModule(
            nn.Linear(n_obs, n_act), in_keys=["observation"], out_keys=["action"]
        )
        loss = BCLoss(actor, loss_function="l1")
        loss.set_keys(pad_mask="is_pad")
        td = TensorDict(
            {
                "observation": torch.randn(2, n_obs),
                "action": torch.randn(2, n_act),
                "is_pad": torch.zeros(2, n_act, 2, dtype=torch.bool),
            },
            batch_size=[2],
        )
        with pytest.raises(RuntimeError, match="more\\s+dimensions"):
            loss(td)

    def test_mismatched_action_key_raises(self):
        # an actor that writes neither the configured action key nor the
        # legacy "action" key must raise on every loss path, not silently
        # regress the expert onto itself
        n_obs, n_act = 3, 4
        actor = TensorDictModule(
            nn.Linear(n_obs, n_act), in_keys=["observation"], out_keys=["prediction"]
        )
        td = TensorDict(
            {
                "observation": torch.randn(2, n_obs),
                "expert_action": torch.randn(2, n_act),
            },
            batch_size=[2],
        )
        for kwargs in ({"loss_function": "l2"}, {}):  # explicit and autodetect
            loss = BCLoss(actor, **kwargs)
            loss.set_keys(action="expert_action")
            with pytest.raises(RuntimeError, match="did not write a prediction"):
                loss(td)

    def test_legacy_action_key_fallback_warns(self):
        # released behavior: expert at a custom key, actor writing "action";
        # still works (prediction read from "action") but warns until v0.16
        n_obs, n_act = 3, 4
        actor = TensorDictModule(
            nn.Linear(n_obs, n_act), in_keys=["observation"], out_keys=["action"]
        )
        td = TensorDict(
            {
                "observation": torch.randn(2, n_obs),
                "expert_action": torch.randn(2, n_act),
            },
            batch_size=[2],
        )
        for kwargs in ({"loss_function": "l2"}, {}):  # explicit and autodetect
            loss = BCLoss(actor, **kwargs)
            loss.set_keys(action="expert_action")
            with pytest.warns(FutureWarning, match="hardcoded 'action' key"):
                out = loss(td)["loss_bc"]
            assert torch.isfinite(out)
            assert out.requires_grad

    def test_pad_mask_nested_key(self):
        n_obs, n_act = 3, 4
        actor = TensorDictModule(
            nn.Linear(n_obs, n_act), in_keys=["observation"], out_keys=["action"]
        )
        loss = BCLoss(actor, loss_function="l1")
        loss.set_keys(pad_mask=("masks", "pad"))
        td = TensorDict(
            {
                "observation": torch.randn(2, n_obs),
                "action": torch.zeros(2, n_act),
                "masks": {"pad": torch.tensor([False, True])},
            },
            batch_size=[2],
        )
        td["action"][1] = 100.0
        full = loss(td.exclude("masks"))["loss_bc"]
        masked = loss(td)["loss_bc"]
        assert masked < full
