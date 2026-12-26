# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import copy

import pytest
import torch
from _modules_common import _has_transformers
from tensordict import TensorDict, unravel_key_list
from tensordict.nn import TensorDictModule
from torchrl.modules import (
    DecisionTransformerInferenceWrapper,
    DTActor,
    OnlineDTActor,
    ProbabilisticActor,
    TanhDelta,
    TanhNormal,
)
from torchrl.modules.models.decision_transformer import (
    _DecoupledDT,
    DecisionTransformer,
)
from torchrl.objectives import DTLoss


@pytest.mark.skipif(
    not _has_transformers, reason="transformers needed for TestDecisionTransformer"
)
class TestDecisionTransformer:
    def test_init(self):
        DecisionTransformer(
            3,
            4,
        )
        with pytest.raises(TypeError):
            DecisionTransformer(3, 4, config="some_str")
        DecisionTransformer(
            3,
            4,
            config=DecisionTransformer.DTConfig(
                n_layer=2, n_embd=16, n_positions=16, n_inner=16, n_head=2
            ),
        )

    @pytest.mark.parametrize("batch_dims", [[], [3], [3, 4]])
    def test_exec(self, batch_dims, T=5):
        observations = torch.randn(*batch_dims, T, 3)
        actions = torch.randn(*batch_dims, T, 4)
        r2go = torch.randn(*batch_dims, T, 1)
        model = DecisionTransformer(
            3,
            4,
            config=DecisionTransformer.DTConfig(
                n_layer=2, n_embd=16, n_positions=16, n_inner=16, n_head=2
            ),
        )
        out = model(observations, actions, r2go)
        assert out.shape == torch.Size([*batch_dims, T, 16])

    @pytest.mark.parametrize("batch_dims", [[], [3], [3, 4]])
    def test_dtactor(self, batch_dims, T=5):
        dtactor = DTActor(
            3,
            4,
            transformer_config=DecisionTransformer.DTConfig(
                n_layer=2, n_embd=16, n_positions=16, n_inner=16, n_head=2
            ),
        )
        observations = torch.randn(*batch_dims, T, 3)
        actions = torch.randn(*batch_dims, T, 4)
        r2go = torch.randn(*batch_dims, T, 1)
        out = dtactor(observations, actions, r2go)
        assert out.shape == torch.Size([*batch_dims, T, 4])

    @pytest.mark.parametrize("batch_dims", [[], [3], [3, 4]])
    def test_onlinedtactor(self, batch_dims, T=5):
        dtactor = OnlineDTActor(
            3,
            4,
            transformer_config=DecisionTransformer.DTConfig(
                n_layer=2, n_embd=16, n_positions=16, n_inner=16, n_head=2
            ),
        )
        observations = torch.randn(*batch_dims, T, 3)
        actions = torch.randn(*batch_dims, T, 4)
        r2go = torch.randn(*batch_dims, T, 1)
        mu, sig = dtactor(observations, actions, r2go)
        assert mu.shape == torch.Size([*batch_dims, T, 4])
        assert sig.shape == torch.Size([*batch_dims, T, 4])
        assert (dtactor.log_std_min < sig.log()).all()
        assert (dtactor.log_std_max > sig.log()).all()


@pytest.mark.skipif(
    not _has_transformers, reason="transformers needed to test DT classes"
)
class TestDecisionTransformerInferenceWrapper:
    @pytest.mark.parametrize("online", [True, False])
    def test_dt_inference_wrapper(self, online):
        action_key = ("nested", ("action",))
        if online:
            dtactor = OnlineDTActor(
                state_dim=4, action_dim=2, transformer_config=DTActor.default_config()
            )
            in_keys = ["loc", "scale"]
            actor_module = TensorDictModule(
                dtactor,
                in_keys=["observation", action_key, "return_to_go"],
                out_keys=in_keys,
            )
            dist_class = TanhNormal
        else:
            dtactor = DTActor(
                state_dim=4, action_dim=2, transformer_config=DTActor.default_config()
            )
            in_keys = ["param"]
            actor_module = TensorDictModule(
                dtactor,
                in_keys=["observation", action_key, "return_to_go"],
                out_keys=in_keys,
            )
            dist_class = TanhDelta
        dist_kwargs = {
            "low": -1.0,
            "high": 1.0,
        }
        actor = ProbabilisticActor(
            in_keys=in_keys,
            out_keys=[action_key],
            module=actor_module,
            distribution_class=dist_class,
            distribution_kwargs=dist_kwargs,
        )
        inference_actor = DecisionTransformerInferenceWrapper(actor)
        sequence_length = 20
        td = TensorDict(
            {
                "observation": torch.randn(1, sequence_length, 4),
                action_key: torch.randn(1, sequence_length, 2),
                "return_to_go": torch.randn(1, sequence_length, 1),
            },
            [1],
        )
        with pytest.raises(
            ValueError,
            match="The value of out_action_key",
        ):
            result = inference_actor(td)
        inference_actor.set_tensor_keys(action=action_key, out_action=action_key)
        result = inference_actor(td)
        # checks that the seq length has disappeared
        assert result.get(action_key).shape == torch.Size([1, 2])
        assert inference_actor.out_keys == unravel_key_list(
            sorted([action_key, *in_keys, "observation", "return_to_go"], key=str)
        )
        assert set(result.keys(True, True)) - set(td.keys(True, True)) == set(
            inference_actor.out_keys
        ) - set(inference_actor.in_keys)


@pytest.mark.skipif(not _has_transformers, reason="transformers needed for DDT")
class TestDecoupledDT:
    @pytest.fixture
    def policy(self):
        torch.manual_seed(7)
        return TensorDictModule(
            _DecoupledDT(
                3,
                2,
                DecisionTransformer.DTConfig(
                    n_embd=16, n_layer=2, n_head=2, n_inner=32, n_positions=32
                ),
            ),
            in_keys=[
                "observation",
                "action_cat",
                "return_to_go",
                ("collector", "mask"),
                "is_init",
            ],
            out_keys=["action"],
        ).eval()

    @pytest.fixture
    def data(self):
        return TensorDict(
            {
                "observation": torch.randn(2, 3, 6, 3),
                "action_cat": torch.randn(2, 3, 6, 2),
                "return_to_go": torch.randn(2, 3, 6, 1),
                ("collector", "mask"): torch.ones(2, 3, 6, 1, dtype=torch.bool),
                "is_init": torch.zeros(2, 3, 6, 1, dtype=torch.bool),
            },
            [2, 3, 6],
        )

    def test_capacity(self, policy, data):
        window = torch.cat([data] * 3, dim=-1)
        policy(window[..., :16].clone())
        with pytest.raises(ValueError, match="2T=34.*n_positions=32"):
            policy(window[..., :17].clone())

    def test_causality(self, policy, data):
        shifted = data.clone()
        shifted["return_to_go"] += 10
        initial = policy(data.copy())["action"]
        torch.testing.assert_close(initial, policy(shifted)["action"], atol=0, rtol=0)
        modulation = policy.module.embed_return(data["return_to_go"])
        assert not modulation.any()

        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
        policy.train()
        prediction = policy(data.copy())["action"]
        (prediction - data["action_cat"]).square().mean().backward()
        optimizer.step()
        policy.eval()
        rtg = data["return_to_go"].requires_grad_()
        expected = policy(data.copy())["action"]
        grad = torch.autograd.grad(expected[..., 3, 0].sum(), rtg)[0]
        assert (grad[..., 3, :].abs() > 1e-7).all()
        assert not grad[..., [0, 1, 2, 4, 5], :].any()
        for key, index in [
            ("action_cat", 3),
            ("action_cat", slice(4, None)),
            ("observation", slice(4, None)),
            ("return_to_go", slice(4, None)),
            ("return_to_go", slice(0, 3)),
            ("return_to_go", 3),
        ]:
            changed = data.detach().clone()
            changed[key][..., index, :] += 10
            actual = policy(changed)["action"]
            if key == "return_to_go":
                assert (
                    actual[..., index, :] - expected[..., index, :]
                ).abs().max() > 1e-5
                unchanged = torch.ones(6, dtype=torch.bool)
                unchanged[index] = False
                torch.testing.assert_close(
                    actual[..., unchanged, :], expected[..., unchanged, :]
                )
            else:
                torch.testing.assert_close(actual[..., :4, :], expected[..., :4, :])
                assert (actual[..., 4:, :] - expected[..., 4:, :]).abs().max() > 1e-6

    def test_packed_prefixes(self, policy, data):
        valid = data["collector", "mask"]
        valid[:, 0] = False
        valid[:, 1, :2] = False
        data["is_init"][:, 2, 3] = True
        expected = policy(data.copy())["action"]
        assert not expected[~valid.squeeze(-1)].any()
        for row, start, end in [(1, 2, 6), (2, 0, 3), (2, 3, 6)]:
            for stop in range(start + 1, end + 1):
                prefix = data[:, row, start:stop].clone()
                prefix["action_cat"][:, -1] = 0
                torch.testing.assert_close(
                    policy(prefix)["action"][:, -1], expected[:, row, stop - 1]
                )

    def test_update_and_reload(self, policy, data, tmp_path):
        data["collector", "mask"][0] = False
        loss = DTLoss(policy, loss_function="l2")
        loss.set_keys(action_target="action_cat")
        optimizer = torch.optim.Adam(loss.parameters(), lr=1e-3)
        policy.train()
        torch.manual_seed(42)
        before = policy(data.copy())["action"].detach()
        torch.manual_seed(42)
        value = loss(data)["loss"]
        torch.testing.assert_close(
            value, (before[1] - data["action_cat"][1]).square().mean()
        )
        value.backward()
        optimizer.step()
        torch.manual_seed(42)
        after = policy(data.copy())["action"]
        assert torch.isfinite(after).all() and not torch.allclose(before, after)
        path = tmp_path / "policy.pt"
        torch.save(policy.state_dict(), path)
        restored = copy.deepcopy(policy)
        with torch.no_grad():
            for parameter in restored.parameters():
                parameter.zero_()
        restored.load_state_dict(torch.load(path, weights_only=True))
        torch.manual_seed(42)
        torch.testing.assert_close(restored(data)["action"], after)


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
