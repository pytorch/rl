# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import contextlib

import pytest
import torch
from _objectives_common import _check_td_steady, get_devices, LossModuleTestBase

from tensordict import assert_allclose_td, TensorDict
from tensordict.nn import TensorDictModule
from tensordict.utils import unravel_key
from torch import nn

from torchrl._utils import rl_warnings
from torchrl.data import (
    Categorical,
    Composite,
    LazyTensorStorage,
    MultiOneHot,
    OneHot,
    TensorDictPrioritizedReplayBuffer,
)
from torchrl.data.postprocs.postprocs import MultiStep
from torchrl.modules import DistributionalQValueActor, QValueActor, SafeSequential
from torchrl.modules.models import QMixer
from torchrl.modules.models.models import MLP
from torchrl.modules.tensordict_module.actors import QValueModule
from torchrl.objectives import DistributionalDQNLoss, DQNLoss, QMixerLoss
from torchrl.objectives.utils import SoftUpdate, ValueEstimators

from torchrl.testing import (  # noqa
    call_value_nets as _call_value_nets,
    dtype_fixture,
    get_available_devices,
    get_default_devices,
    PENDULUM_VERSIONED,
)


class TestDQN(LossModuleTestBase):
    seed = 0

    def _create_mock_actor(
        self,
        action_spec_type,
        batch=2,
        obs_dim=3,
        action_dim=4,
        device="cpu",
        is_nn_module=False,
        action_value_key=None,
    ):
        # Actor
        if action_spec_type == "one_hot":
            action_spec = OneHot(action_dim)
        elif action_spec_type == "categorical":
            action_spec = Categorical(action_dim)
        # elif action_spec_type == "nd_bounded":
        #     action_spec = Bounded(
        #         -torch.ones(action_dim), torch.ones(action_dim), (action_dim,)
        #     )
        else:
            raise ValueError(f"Wrong {action_spec_type}")

        module = nn.Linear(obs_dim, action_dim)
        if is_nn_module:
            return module.to(device)
        actor = QValueActor(
            spec=Composite(
                {
                    "action": action_spec,
                    (
                        "action_value" if action_value_key is None else action_value_key
                    ): None,
                    "chosen_action_value": None,
                },
                shape=[],
            ),
            action_space=action_spec_type,
            module=module,
            action_value_key=action_value_key,
        ).to(device)
        return actor

    def _create_mock_distributional_actor(
        self,
        action_spec_type,
        batch=2,
        obs_dim=3,
        action_dim=4,
        atoms=5,
        vmin=1,
        vmax=5,
        is_nn_module=False,
        action_value_key="action_value",
    ):
        # Actor
        var_nums = None
        if action_spec_type == "mult_one_hot":
            action_spec = MultiOneHot([action_dim // 2, action_dim // 2])
            var_nums = action_spec.nvec
        elif action_spec_type == "one_hot":
            action_spec = OneHot(action_dim)
        elif action_spec_type == "categorical":
            action_spec = Categorical(action_dim)
        else:
            raise ValueError(f"Wrong {action_spec_type}")
        support = torch.linspace(vmin, vmax, atoms, dtype=torch.float)
        module = MLP(obs_dim, (atoms, action_dim))
        # TODO: Fails tests with
        # TypeError: __init__() missing 1 required keyword-only argument: 'support'
        # DistributionalQValueActor initializer expects additional inputs.
        # if is_nn_module:
        #     return module
        actor = DistributionalQValueActor(
            spec=Composite(
                {
                    "action": action_spec,
                    action_value_key: None,
                },
                shape=[],
            ),
            module=module,
            support=support,
            action_space=action_spec_type,
            var_nums=var_nums,
            action_value_key=action_value_key,
        )
        return actor

    def _create_mock_data_dqn(
        self,
        action_spec_type,
        batch=2,
        obs_dim=3,
        action_dim=4,
        atoms=None,
        device="cpu",
        action_key="action",
        action_value_key="action_value",
    ):
        # create a tensordict
        obs = torch.randn(batch, obs_dim)
        next_obs = torch.randn(batch, obs_dim)
        if atoms:
            action_value = torch.randn(batch, atoms, action_dim).softmax(-2)
            action = (
                action_value[..., 0, :] == action_value[..., 0, :].max(-1, True)[0]
            ).to(torch.long)
        else:
            action_value = torch.randn(batch, action_dim)
            action = (action_value == action_value.max(-1, True)[0]).to(torch.long)

        if action_spec_type == "categorical":
            action_value = torch.max(action_value, -1, keepdim=True)[0]
            action = torch.argmax(action, -1, keepdim=False)
        reward = torch.randn(batch, 1)
        done = torch.zeros(batch, 1, dtype=torch.bool)
        terminated = torch.zeros(batch, 1, dtype=torch.bool)
        td = TensorDict(
            batch_size=(batch,),
            source={
                "observation": obs,
                "next": {
                    "observation": next_obs,
                    "done": done,
                    "terminated": terminated,
                    "reward": reward,
                },
                action_key: action,
                action_value_key: action_value,
            },
            device=device,
        )
        return td

    def _create_seq_mock_data_dqn(
        self,
        action_spec_type,
        batch=2,
        T=4,
        obs_dim=3,
        action_dim=4,
        atoms=None,
        device="cpu",
    ):
        # create a tensordict
        total_obs = torch.randn(batch, T + 1, obs_dim, device=device)
        obs = total_obs[:, :T]
        next_obs = total_obs[:, 1:]
        if atoms:
            action_value = torch.randn(
                batch, T, atoms, action_dim, device=device
            ).softmax(-2)
            action = (
                action_value[..., 0, :] == action_value[..., 0, :].max(-1, True)[0]
            ).to(torch.long)
        else:
            action_value = torch.randn(batch, T, action_dim, device=device)
            action = (action_value == action_value.max(-1, True)[0]).to(torch.long)

        # action_value = action_value.unsqueeze(-1)
        reward = torch.randn(batch, T, 1, device=device)
        done = torch.zeros(batch, T, 1, dtype=torch.bool, device=device)
        terminated = torch.zeros(batch, T, 1, dtype=torch.bool, device=device)
        mask = ~torch.zeros(batch, T, dtype=torch.bool, device=device)
        if action_spec_type == "categorical":
            action_value = torch.max(action_value, -1, keepdim=True)[0]
            action = torch.argmax(action, -1, keepdim=False)
            action = action.masked_fill_(~mask, 0.0)
        else:
            action = action.masked_fill_(~mask.unsqueeze(-1), 0.0)
        td = TensorDict(
            batch_size=(batch, T),
            source={
                "observation": obs.masked_fill_(~mask.unsqueeze(-1), 0.0),
                "next": {
                    "observation": next_obs.masked_fill_(~mask.unsqueeze(-1), 0.0),
                    "done": done,
                    "terminated": terminated,
                    "reward": reward.masked_fill_(~mask.unsqueeze(-1), 0.0),
                },
                "collector": {"mask": mask},
                "action": action,
                "action_value": action_value.masked_fill_(~mask.unsqueeze(-1), 0.0),
            },
            names=[None, "time"],
        )
        return td

    def test_reset_parameters_recursive(self):
        actor = self._create_mock_actor(action_spec_type="one_hot")
        loss_fn = DQNLoss(actor)
        self.reset_parameters_recursive_test(loss_fn)

    @pytest.mark.parametrize(
        "delay_value,double_dqn", ([False, False], [True, False], [True, True])
    )
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("action_spec_type", ("one_hot", "categorical"))
    @pytest.mark.parametrize("td_est", list(ValueEstimators) + [None])
    def test_dqn(self, delay_value, double_dqn, device, action_spec_type, td_est):
        torch.manual_seed(self.seed)
        actor = self._create_mock_actor(
            action_spec_type=action_spec_type, device=device
        )
        td = self._create_mock_data_dqn(
            action_spec_type=action_spec_type, device=device
        )
        loss_fn = DQNLoss(
            actor,
            loss_function="l2",
            delay_value=delay_value,
            double_dqn=double_dqn,
        )
        if td_est in (
            ValueEstimators.GAE,
            ValueEstimators.MAGAE,
            ValueEstimators.VTrace,
        ):
            with pytest.raises(NotImplementedError):
                loss_fn.make_value_estimator(td_est)
            return
        if td_est is not None:
            loss_fn.make_value_estimator(td_est)
        with (
            pytest.warns(UserWarning, match="No target network updater has been")
            if delay_value and rl_warnings()
            else contextlib.nullcontext()
        ), _check_td_steady(td):
            loss = loss_fn(td)

        if delay_value:
            # remove warning
            SoftUpdate(loss_fn, eps=0.5)

        assert loss_fn.tensor_keys.priority in td.keys()

        sum([item for name, item in loss.items() if name.startswith("loss")]).backward()
        assert torch.nn.utils.clip_grad.clip_grad_norm_(actor.parameters(), 1.0) > 0.0

        # Check param update effect on targets
        target_value = loss_fn.target_value_network_params.clone()
        for p in loss_fn.parameters():
            if p.requires_grad:
                p.data += torch.randn_like(p)
        target_value2 = loss_fn.target_value_network_params.clone()
        if loss_fn.delay_value:
            assert_allclose_td(target_value, target_value2)
        else:
            assert not (target_value == target_value2).any()

        # check that policy is updated after parameter update
        parameters = [p.clone() for p in actor.parameters()]
        for p in loss_fn.parameters():
            p.data += torch.randn_like(p)
        assert all((p1 != p2).all() for p1, p2 in zip(parameters, actor.parameters()))

    def test_dqn_tdlambda_uses_greedy_next_action_value(self):
        value_network = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            value_network.weight.copy_(torch.eye(2))
        action_spec = OneHot(2)
        actor = QValueActor(
            value_network,
            in_keys=["observation"],
            spec=action_spec,
            action_space="one-hot",
        )
        loss_fn = DQNLoss(actor, action_space=action_spec, delay_value=False)
        loss_fn.make_value_estimator(ValueEstimators.TDLambda, gamma=1.0, lmbda=0.5)
        td = TensorDict(
            {
                "observation": torch.zeros(1, 2, 2),
                # The behavior action is deliberately non-greedy at both steps.
                "action": torch.tensor([[[1, 0], [1, 0]]]),
                "next": {
                    "observation": torch.tensor([[[1.0, 4.0], [2.0, 8.0]]]),
                    "reward": torch.tensor([[[0.0], [3.0]]]),
                    "done": torch.tensor([[[False], [True]]]),
                    "terminated": torch.tensor([[[False], [True]]]),
                },
            },
            batch_size=[1, 2],
            names=[None, "time"],
        )

        target = loss_fn.value_estimator.value_estimate(
            td, target_params=loss_fn.target_value_network_params
        )

        greedy_target = torch.tensor([[[3.5], [3.0]]])
        behavior_action_target = torch.tensor([[[2.0], [3.0]]])
        torch.testing.assert_close(target, greedy_target)
        assert not torch.allclose(target, behavior_action_target)

    @pytest.mark.parametrize("delay_value", (False, True))
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("action_spec_type", ("one_hot", "categorical"))
    def test_dqn_state_dict(self, delay_value, device, action_spec_type):
        torch.manual_seed(self.seed)
        actor = self._create_mock_actor(
            action_spec_type=action_spec_type, device=device
        )
        loss_fn = DQNLoss(actor, loss_function="l2", delay_value=delay_value)
        sd = loss_fn.state_dict()
        loss_fn2 = DQNLoss(actor, loss_function="l2", delay_value=delay_value)
        loss_fn2.load_state_dict(sd)

    @pytest.mark.parametrize("n", range(1, 4))
    @pytest.mark.parametrize("delay_value", (False, True))
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("action_spec_type", ("one_hot", "categorical"))
    def test_dqn_batcher(self, n, delay_value, device, action_spec_type, gamma=0.9):
        torch.manual_seed(self.seed)
        actor = self._create_mock_actor(
            action_spec_type=action_spec_type, device=device
        )

        td = self._create_seq_mock_data_dqn(
            action_spec_type=action_spec_type, device=device
        )
        loss_fn = DQNLoss(actor, loss_function="l2", delay_value=delay_value)

        ms = MultiStep(gamma=gamma, n_steps=n).to(device)
        ms_td = ms(td.clone())

        with (
            pytest.warns(UserWarning, match="No target network updater has been")
            if delay_value and rl_warnings()
            else contextlib.nullcontext()
        ), _check_td_steady(ms_td):
            loss_ms = loss_fn(ms_td)
        assert loss_fn.tensor_keys.priority in ms_td.keys()

        if delay_value:
            # remove warning
            SoftUpdate(loss_fn, eps=0.5)

        with torch.no_grad():
            loss = loss_fn(td)
        if n == 1:
            assert_allclose_td(td, ms_td.select(*td.keys(True, True)))
            _loss = sum(
                [item for name, item in loss.items() if name.startswith("loss")]
            )
            _loss_ms = sum(
                [item for name, item in loss_ms.items() if name.startswith("loss")]
            )
            assert (
                abs(_loss - _loss_ms) < 1e-3
            ), f"found abs(loss-loss_ms) = {abs(loss - loss_ms):4.5f} for n=0"
        else:
            with pytest.raises(AssertionError):
                assert_allclose_td(loss, loss_ms)
        sum(
            [item for name, item in loss_ms.items() if name.startswith("loss")]
        ).backward()
        assert torch.nn.utils.clip_grad.clip_grad_norm_(actor.parameters(), 1.0) > 0.0

        # Check param update effect on targets
        target_value = loss_fn.target_value_network_params.clone()
        for p in loss_fn.parameters():
            if p.requires_grad:
                p.data += torch.randn_like(p)
        target_value2 = loss_fn.target_value_network_params.clone()
        if loss_fn.delay_value:
            assert_allclose_td(target_value, target_value2)
        else:
            assert not (target_value == target_value2).any()

        # check that policy is updated after parameter update
        parameters = [p.clone() for p in actor.parameters()]
        for p in loss_fn.parameters():
            p.data += torch.randn_like(p)
        assert all((p1 != p2).all() for p1, p2 in zip(parameters, actor.parameters()))

    @pytest.mark.parametrize(
        "td_est", [ValueEstimators.TD1, ValueEstimators.TD0, ValueEstimators.TDLambda]
    )
    def test_dqn_tensordict_keys(self, td_est):
        torch.manual_seed(self.seed)
        action_spec_type = "one_hot"
        actor = self._create_mock_actor(action_spec_type=action_spec_type)
        loss_fn = DQNLoss(actor, delay_value=True)

        default_keys = {
            "advantage": "advantage",
            "value_target": "value_target",
            "value": "chosen_action_value",
            "priority": "td_error",
            "action_value": "action_value",
            "action": "action",
            "reward": "reward",
            "done": "done",
            "terminated": "terminated",
        }

        self.tensordict_keys_test(loss_fn, default_keys=default_keys)

        loss_fn = DQNLoss(actor, delay_value=True)
        key_mapping = {
            "advantage": ("advantage", "advantage_2"),
            "value_target": ("value_target", ("value_target", "nested")),
            "reward": ("reward", "reward_test"),
            "done": ("done", ("done", "test")),
            "terminated": ("terminated", ("terminated", "test")),
        }
        self.set_advantage_keys_through_loss_test(loss_fn, td_est, key_mapping)

        actor = self._create_mock_actor(
            action_spec_type=action_spec_type, action_value_key="chosen_action_value_2"
        )
        loss_fn = DQNLoss(actor, delay_value=True)
        key_mapping = {
            "value": ("value", "chosen_action_value_2"),
        }
        self.set_advantage_keys_through_loss_test(loss_fn, td_est, key_mapping)

    @pytest.mark.parametrize("action_spec_type", ("categorical", "one_hot"))
    @pytest.mark.parametrize(
        "td_est", [ValueEstimators.TD1, ValueEstimators.TD0, ValueEstimators.TDLambda]
    )
    def test_dqn_tensordict_run(self, action_spec_type, td_est):
        torch.manual_seed(self.seed)
        tensor_keys = {
            "action_value": "action_value_test",
            "action": "action_test",
            "priority": "priority_test",
        }
        actor = self._create_mock_actor(
            action_spec_type=action_spec_type,
            action_value_key=tensor_keys["action_value"],
        )
        td = self._create_mock_data_dqn(
            action_spec_type=action_spec_type,
            action_key=tensor_keys["action"],
            action_value_key=tensor_keys["action_value"],
        )

        loss_fn = DQNLoss(actor, loss_function="l2", delay_value=True)
        loss_fn.set_keys(**tensor_keys)

        if td_est is not None:
            loss_fn.make_value_estimator(td_est)

        SoftUpdate(loss_fn, eps=0.5)

        with _check_td_steady(td):
            _ = loss_fn(td)
        assert loss_fn.tensor_keys.priority in td.keys()

    @pytest.mark.parametrize("atoms", range(4, 10))
    @pytest.mark.parametrize("delay_value", (False, True))
    @pytest.mark.parametrize("device", get_devices())
    @pytest.mark.parametrize(
        "action_spec_type", ("mult_one_hot", "one_hot", "categorical")
    )
    @pytest.mark.parametrize("td_est", list(ValueEstimators) + [None])
    def test_distributional_dqn(
        self, atoms, delay_value, device, action_spec_type, td_est, gamma=0.9
    ):
        torch.manual_seed(self.seed)
        actor = self._create_mock_distributional_actor(
            action_spec_type=action_spec_type, atoms=atoms
        ).to(device)

        td = self._create_mock_data_dqn(
            action_spec_type=action_spec_type, atoms=atoms
        ).to(device)
        loss_fn = DistributionalDQNLoss(
            actor,
            gamma=gamma,
            delay_value=delay_value,
        )

        if td_est not in (None, ValueEstimators.TD0):
            with pytest.raises(NotImplementedError):
                loss_fn.make_value_estimator(td_est)
            return
        elif td_est is not None:
            loss_fn.make_value_estimator(td_est)

        with _check_td_steady(td), (
            pytest.warns(
                UserWarning,
                match="No target network updater has been associated with this loss module",
            )
            if delay_value and rl_warnings()
            else contextlib.nullcontext()
        ):
            loss = loss_fn(td)

        assert loss_fn.tensor_keys.priority in td.keys()

        sum([item for name, item in loss.items() if name.startswith("loss")]).backward()
        assert torch.nn.utils.clip_grad.clip_grad_norm_(actor.parameters(), 1.0) > 0.0

        if delay_value:
            # remove warning
            SoftUpdate(loss_fn, eps=0.5)

        # Check param update effect on targets
        target_value = loss_fn.target_value_network_params.clone()
        for p in loss_fn.parameters():
            if p.requires_grad:
                p.data += torch.randn_like(p)
        target_value2 = loss_fn.target_value_network_params.clone()
        if loss_fn.delay_value:
            assert_allclose_td(target_value, target_value2)
        else:
            for key, val in target_value.flatten_keys(",").items():
                if "support" in key:
                    continue
                assert not (val == target_value2[tuple(key.split(","))]).any(), key

        # check that policy is updated after parameter update
        parameters = [p.clone() for p in actor.parameters()]
        for p in loss_fn.parameters():
            p.data += torch.randn_like(p)
        assert all((p1 != p2).all() for p1, p2 in zip(parameters, actor.parameters()))

    @pytest.mark.parametrize("actor_first", [False, True])
    def test_distributional_dqn_lazy_target(self, actor_first):
        torch.manual_seed(self.seed)
        atoms = 3
        action_dim = 2
        actor = DistributionalQValueActor(
            module=MLP(out_features=(atoms, action_dim), depth=2),
            spec=OneHot(action_dim),
            support=torch.arange(atoms),
        )
        loss_fn = DistributionalDQNLoss(actor, gamma=0.99, delay_value=True)
        updater = SoftUpdate(loss_fn, eps=0.5)
        td = self._create_mock_data_dqn(
            action_spec_type="one_hot",
            batch=5,
            obs_dim=4,
            action_dim=action_dim,
            atoms=atoms,
        )

        if actor_first:
            actor(td)
            updater.step()
        assert torch.isfinite(loss_fn(td)["loss"])

        source_params = loss_fn.value_network_params
        target_params = loss_fn.target_value_network_params
        for key, source in source_params.items(True, True):
            target = target_params.get(key)
            torch.testing.assert_close(target, source)
            assert not target.is_set_to(source.data)

        key, source = next(
            (key, source)
            for key, source in source_params.items(True, True)
            if source.requires_grad
        )
        target = target_params.get(key)
        expected = target + 0.5
        source.data.add_(1)
        updater.step()
        torch.testing.assert_close(target, expected)

    @pytest.mark.parametrize("observation_key", ["observation", "observation2"])
    @pytest.mark.parametrize("reward_key", ["reward", "reward2"])
    @pytest.mark.parametrize("done_key", ["done", "done2"])
    @pytest.mark.parametrize("terminated_key", ["terminated", "terminated2"])
    def test_dqn_notensordict(
        self, observation_key, reward_key, done_key, terminated_key
    ):
        n_obs = 3
        n_action = 4
        action_spec = OneHot(n_action)
        module = nn.Linear(n_obs, n_action)  # a simple value model
        actor = QValueActor(
            spec=action_spec,
            action_space="one_hot",
            module=module,
            in_keys=[observation_key],
        )
        dqn_loss = DQNLoss(actor, delay_value=True)
        dqn_loss.set_keys(reward=reward_key, done=done_key, terminated=terminated_key)
        # define data
        observation = torch.randn(n_obs)
        next_observation = torch.randn(n_obs)
        action = action_spec.rand()
        next_reward = torch.randn(1)
        next_done = torch.zeros(1, dtype=torch.bool)
        next_terminated = torch.zeros(1, dtype=torch.bool)
        kwargs = {
            observation_key: observation,
            f"next_{observation_key}": next_observation,
            f"next_{reward_key}": next_reward,
            f"next_{done_key}": next_done,
            f"next_{terminated_key}": next_terminated,
            "action": action,
        }
        td = TensorDict(kwargs, []).unflatten_keys("_")
        # Disable warning
        SoftUpdate(dqn_loss, eps=0.5)
        loss_val = dqn_loss(**kwargs)
        loss_val_td = dqn_loss(td)
        torch.testing.assert_close(loss_val_td.get("loss"), loss_val)

    def test_distributional_dqn_tensordict_keys(self):
        torch.manual_seed(self.seed)
        action_spec_type = "one_hot"
        atoms = 2
        gamma = 0.9
        actor = self._create_mock_distributional_actor(
            action_spec_type=action_spec_type, atoms=atoms
        )

        loss_fn = DistributionalDQNLoss(actor, gamma=gamma, delay_value=True)

        default_keys = {
            "priority": "td_error",
            "action_value": "action_value",
            "action": "action",
            "reward": "reward",
            "done": "done",
            "terminated": "terminated",
            "steps_to_next_obs": "steps_to_next_obs",
        }

        self.tensordict_keys_test(loss_fn, default_keys=default_keys)

    @pytest.mark.parametrize("action_spec_type", ("categorical", "one_hot"))
    @pytest.mark.parametrize("td_est", [ValueEstimators.TD0])
    def test_distributional_dqn_tensordict_run(self, action_spec_type, td_est):
        torch.manual_seed(self.seed)
        atoms = 4
        tensor_keys = {
            "action_value": "action_value_test",
            "action": "action_test",
            "priority": "priority_test",
        }
        actor = self._create_mock_distributional_actor(
            action_spec_type=action_spec_type,
            atoms=atoms,
            action_value_key=tensor_keys["action_value"],
        )
        td = self._create_mock_data_dqn(
            action_spec_type=action_spec_type,
            atoms=atoms,
            action_key=tensor_keys["action"],
            action_value_key=tensor_keys["action_value"],
        )
        loss_fn = DistributionalDQNLoss(actor, gamma=0.9, delay_value=True)
        loss_fn.set_keys(**tensor_keys)

        loss_fn.make_value_estimator(td_est)

        # remove warnings
        SoftUpdate(loss_fn, eps=0.5)

        with _check_td_steady(td):
            _ = loss_fn(td)
        assert loss_fn.tensor_keys.priority in td.keys()

    @pytest.mark.parametrize("reduction", [None, "none", "mean", "sum"])
    def test_dqn_reduction(self, reduction):
        torch.manual_seed(self.seed)
        device = (
            torch.device("cpu")
            if torch.cuda.device_count() == 0
            else torch.device("cuda")
        )
        actor = self._create_mock_actor(action_spec_type="categorical", device=device)
        td = self._create_mock_data_dqn(action_spec_type="categorical", device=device)
        loss_fn = DQNLoss(
            actor,
            loss_function="l2",
            delay_value=False,
            reduction=reduction,
        )
        loss_fn.make_value_estimator()
        loss = loss_fn(td)
        if reduction == "none":
            for key in loss.keys():
                if key.startswith("loss"):
                    assert loss[key].shape == td.shape
        else:
            for key in loss.keys():
                if not key.startswith("loss"):
                    continue
                assert loss[key].shape == torch.Size([])

    @pytest.mark.parametrize("atoms", range(4, 10))
    @pytest.mark.parametrize("reduction", [None, "none", "mean", "sum"])
    def test_distributional_dqn_reduction(self, reduction, atoms):
        torch.manual_seed(self.seed)
        device = (
            torch.device("cpu")
            if torch.cuda.device_count() == 0
            else torch.device("cuda")
        )
        actor = self._create_mock_distributional_actor(
            action_spec_type="categorical", atoms=atoms
        ).to(device)
        td = self._create_mock_data_dqn(action_spec_type="categorical", device=device)
        loss_fn = DistributionalDQNLoss(
            actor, gamma=0.9, delay_value=False, reduction=reduction
        )
        loss_fn.make_value_estimator()
        loss = loss_fn(td)
        if reduction == "none":
            for key in loss.keys():
                if key.startswith("loss"):
                    assert loss[key].shape == td.shape
        else:
            for key in loss.keys():
                if not key.startswith("loss"):
                    continue
                assert loss[key].shape == torch.Size([])

    def test_distributional_dqn_projection_bounds(self):
        # In float32, 53 / (53 / 50) rounds just above the last atom.
        torch.manual_seed(self.seed)
        actor = self._create_mock_distributional_actor(
            action_spec_type="categorical", atoms=51, vmin=0, vmax=53
        )
        td = self._create_mock_data_dqn(
            action_spec_type="categorical", batch=3, atoms=51
        )
        td["next", "reward"] = torch.tensor([[53.0], [13.25], [54.0]])
        td["next", "done"].fill_(True)
        td["next", "terminated"].fill_(True)
        actions = td["action"]
        with torch.no_grad():
            log_probs = actor(td.clone())["action_value"]
            # Terminal rewards put all mass at the upper bound or, at 13.25,
            # split it equally between atoms 12 and 13.
            expected = -torch.stack(
                [
                    log_probs[0, -1, actions[0]],
                    log_probs[1, 12:14, actions[1]].mean(),
                    log_probs[2, -1, actions[2]],
                ]
            )
        loss_fn = DistributionalDQNLoss(
            actor, gamma=0.99, delay_value=False, reduction="none"
        )

        torch.testing.assert_close(loss_fn(td)["loss"], expected)

    def test_distributional_dqn_multistep_discount(self):
        # MultiStep writes steps_to_next_obs with shape [B] while the reward has
        # shape [B, 1]: the loss must match the one obtained with aligned shapes.
        torch.manual_seed(self.seed)
        batch, atoms = 4, 5
        actor = self._create_mock_distributional_actor(
            action_spec_type="categorical", atoms=atoms
        )
        td = self._create_mock_data_dqn(
            action_spec_type="categorical", batch=batch, atoms=atoms
        )
        loss_fn = DistributionalDQNLoss(
            actor, gamma=0.9, delay_value=False, reduction="none"
        )
        steps_to_next_obs = torch.tensor([1, 2, 3, 3])

        loss = loss_fn(td.clone().set("steps_to_next_obs", steps_to_next_obs))
        loss_aligned = loss_fn(
            td.clone().set("steps_to_next_obs", steps_to_next_obs.unsqueeze(-1))
        )

        torch.testing.assert_close(loss["loss"], loss_aligned["loss"])

    def test_dqn_prioritized_weights(self):
        """Test DQN with prioritized replay buffer weighted loss reduction."""
        n_obs = 4
        n_actions = 3
        batch_size = 32
        buffer_size = 100

        # Create DQN value network using QValueActor
        module = nn.Linear(n_obs, n_actions)
        action_spec = Categorical(n_actions)
        value = QValueActor(
            spec=Composite(
                {
                    "action": action_spec,
                    "action_value": None,
                    "chosen_action_value": None,
                },
                shape=[],
            ),
            action_space="categorical",
            module=module,
        )

        # Create DQN loss
        loss_fn = DQNLoss(
            value_network=value, action_space="categorical", reduction="mean"
        )
        loss_fn.make_value_estimator()
        softupdate = SoftUpdate(loss_fn, eps=0.5)

        # Create prioritized replay buffer
        rb = TensorDictPrioritizedReplayBuffer(
            alpha=0.7,
            beta=0.9,
            storage=LazyTensorStorage(buffer_size),
            batch_size=batch_size,
            priority_key="td_error",
        )

        # Create initial data
        initial_data = TensorDict(
            {
                "observation": torch.randn(buffer_size, n_obs),
                "action": torch.randint(0, n_actions, (buffer_size,)),
                ("next", "observation"): torch.randn(buffer_size, n_obs),
                ("next", "reward"): torch.randn(buffer_size, 1),
                ("next", "done"): torch.zeros(buffer_size, 1, dtype=torch.bool),
                ("next", "terminated"): torch.zeros(buffer_size, 1, dtype=torch.bool),
            },
            batch_size=[buffer_size],
        )
        rb.extend(initial_data)

        # Sample (weights should all be identical initially)
        sample1 = rb.sample()
        assert "priority_weight" in sample1.keys()
        weights1 = sample1["priority_weight"]
        assert torch.allclose(weights1, weights1[0], atol=1e-5)

        # Run loss to get priorities
        loss_fn(sample1)
        assert "td_error" in sample1.keys()

        # Update replay buffer with new priorities
        rb.update_tensordict_priority(sample1)

        # Sample again - weights should now be non-equal
        sample2 = rb.sample()
        weights2 = sample2["priority_weight"]
        assert weights2.std() > 1e-6

        # Run loss again with varied weights
        loss_out2 = loss_fn(sample2)
        assert torch.isfinite(loss_out2["loss"])

        # Verify manual weighted average matches
        loss_fn_no_reduction = DQNLoss(
            value_network=value,
            action_space="categorical",
            reduction="none",
            use_prioritized_weights=False,
        )
        softupdate = SoftUpdate(loss_fn_no_reduction, eps=0.5)
        loss_fn_no_reduction.make_value_estimator()
        loss_fn_no_reduction.target_value_network_params = (
            loss_fn.target_value_network_params
        )

        loss_elements = loss_fn_no_reduction(sample2)["loss"]
        manual_weighted_loss = (loss_elements * weights2).sum() / weights2.sum()
        assert torch.allclose(loss_out2["loss"], manual_weighted_loss, rtol=1e-4)

    def test_dqn_nested_priority_weight_key(self):
        torch.manual_seed(self.seed)
        actor = self._create_mock_actor(action_spec_type="one_hot")
        td = self._create_mock_data_dqn(action_spec_type="one_hot", batch=4)
        weights = torch.arange(1.0, 5.0)
        per_sample_loss_fn = DQNLoss(
            actor, action_space="one_hot", delay_value=False, reduction="none"
        )
        per_sample = per_sample_loss_fn(td.clone())["loss"]
        loss_fn = DQNLoss(actor, action_space="one_hot", delay_value=False)
        loss_fn.set_keys(priority_weight=("sampler", "weight"))
        torch.testing.assert_close(loss_fn(td.clone())["loss"], per_sample.mean())
        weighted = loss_fn(td.clone().set(("sampler", "weight"), weights))["loss"]
        torch.testing.assert_close(
            weighted, (per_sample * weights).sum() / weights.sum()
        )

    @pytest.mark.parametrize("action_spec_type", ("one_hot", "categorical"))
    def test_load_lazy_estimator(self, action_spec_type):
        # A loss saved after its value estimator was created must restore into
        # a fresh loss whose estimator has not been built yet (trainer resume).
        torch.manual_seed(0)
        actor = self._create_mock_actor(action_spec_type=action_spec_type)
        loss_fn = DQNLoss(actor, action_space=action_spec_type)
        loss_fn.make_value_estimator(gamma=0.9)
        state = loss_fn.state_dict()
        assert "_value_estimator.gamma" in state

        fresh = DQNLoss(
            self._create_mock_actor(action_spec_type=action_spec_type),
            action_space=action_spec_type,
        )
        assert fresh._value_estimator is None
        fresh.load_state_dict(state)
        assert fresh.value_estimator.gamma.item() == pytest.approx(0.9)
        assert set(fresh.state_dict()) == set(state)

    def test_dqn_categorical_selects_correct_action_value(self):
        """DQNLoss must use only the Q-value of the taken action in the TD error.

        The Q-network is an identity matrix (obs_dim=action_dim=3), so
        observation [1.0, 0.0, 0.0] yields action_values [1.0, 0.0, 0.0].
        Taken action: index 0 -> selected Q-value = 1.0.
        Target (no reward, done=True, gamma=1.0): 0.0.
        Expected MSE loss = (1.0 - 0.0)^2 = 1.0.

        If gather selects the wrong index or squeeze is missing, the
        selected Q-value changes and the loss deviates from 1.0.
        """
        torch.manual_seed(0)
        actor = self._create_mock_actor(
            action_spec_type="categorical",
            obs_dim=3,
            action_dim=3,
            device="cpu",
        )
        with torch.no_grad():
            first_module = next(
                m for m in actor.modules() if isinstance(m, torch.nn.Linear)
            )
            first_module.weight.copy_(torch.eye(3))
            if getattr(first_module, "bias", None) is not None:
                first_module.bias.zero_()

        loss_fn = DQNLoss(
            actor,
            action_space="categorical",
            loss_function="l2",
            delay_value=False,
            use_prioritized_weights=False,
        )
        loss_fn.make_value_estimator(ValueEstimators.TD0, gamma=1.0)
        # Observation [1,0,0] -> action_values [1.0, 0.0, 0.0] via identity net
        # Taken action: index 0 (Q-value = 1.0)
        # Next obs [0,0,0] -> next action_values [0.0, 0.0, 0.0]; done=True so target=0.0
        # TD error = (1.0 - 0.0)^2 = 1.0
        td = TensorDict(
            {
                "observation": torch.tensor([[1.0, 0.0, 0.0]]),
                "action": torch.tensor([0]),
                "next": {
                    "observation": torch.tensor([[0.0, 0.0, 0.0]]),
                    "reward": torch.tensor([[0.0]]),
                    "done": torch.tensor([[True]]),
                    "terminated": torch.tensor([[True]]),
                },
            },
            batch_size=[1],
        )
        with torch.no_grad():
            out = loss_fn(td)
        torch.testing.assert_close(out["loss"], torch.tensor(1.0))

    def test_dqn_double_dqn_categorical_target_value_is_correct(self):
        """Double-DQN must select the *target-network* Q-value using the *online* action.

        The online network is an identity matrix; target starts equal (eps=0
        SoftUpdate).  We verify the loss equals the value computed by
        independently applying the Double-DQN update rule:

          1. online network selects greedy action from next-obs
          2. target network evaluates that action's Q-value
          3. TD target = reward + gamma * target_Q[online_action]
          4. TD error = (pred_Q[action] - TD_target)^2

        If the Double-DQN branch drops keepdim=True, the next_value tensor
        has shape (batch,) instead of (batch, 1), the value estimator
        broadcasts to a wrong target, and the loss differs.
        """
        torch.manual_seed(0)
        actor = self._create_mock_actor(
            action_spec_type="categorical",
            obs_dim=3,
            action_dim=3,
            device="cpu",
        )
        with torch.no_grad():
            first_module = next(
                m for m in actor.modules() if isinstance(m, torch.nn.Linear)
            )
            first_module.weight.copy_(torch.eye(3))
            if getattr(first_module, "bias", None) is not None:
                first_module.bias.zero_()

        loss_fn = DQNLoss(
            actor,
            action_space="categorical",
            loss_function="l2",
            delay_value=True,
            double_dqn=True,
            use_prioritized_weights=False,
        )
        gamma = 0.9
        loss_fn.make_value_estimator(ValueEstimators.TD0, gamma=gamma)
        SoftUpdate(loss_fn, eps=0.0)  # target params = online params (both identity)

        # Identity net: obs -> Q-values via I*obs
        # obs [0,1,0] -> Q = [0,1,0], greedy action=1, pred_Q[1] = 1.0
        # next_obs [0,0,1] -> online Q = [0,0,1], greedy action=2
        # target network Q[action=2] = 1.0
        # TD target = 0.5 + 0.9 * 1.0 = 1.4
        # MSE = (1.0 - 1.4)^2 = 0.16
        obs = torch.tensor([[0.0, 1.0, 0.0]])
        next_obs = torch.tensor([[0.0, 0.0, 1.0]])
        reward = torch.tensor([[0.5]])
        action = torch.tensor([1])  # greedy from identity net on obs
        gamma_val = 0.9

        # Independent derivation (no code-under-test involved):
        pred_q = obs[0, action[0].item()].item()  # identity: Q[1] = 1.0
        online_next_action = next_obs.argmax(-1).item()  # argmax([0,0,1]) = 2
        target_next_q = next_obs[0, online_next_action].item()  # identity: Q[2] = 1.0
        td_target = reward[0, 0].item() + gamma_val * target_next_q  # 0.5 + 0.9 = 1.4
        expected_loss = (pred_q - td_target) ** 2  # (1.0 - 1.4)^2 = 0.16

        td = TensorDict(
            {
                "observation": obs,
                "action": action,
                "next": {
                    "observation": next_obs,
                    "reward": reward,
                    "done": torch.tensor([[False]]),
                    "terminated": torch.tensor([[False]]),
                },
            },
            batch_size=[1],
        )
        with torch.no_grad():
            out = loss_fn(td)
        torch.testing.assert_close(
            out["loss"],
            torch.tensor(expected_loss, dtype=torch.float32),
            atol=1e-5,
            rtol=0.0,
        )


class TestQMixer(LossModuleTestBase):
    seed = 0

    def _create_mock_actor(
        self,
        action_spec_type,
        obs_dim=3,
        action_dim=4,
        device="cpu",
        observation_key=("agents", "observation"),
        action_key=("agents", "action"),
        action_value_key=("agents", "action_value"),
        chosen_action_value_key=("agents", "chosen_action_value"),
    ):
        # Actor
        if action_spec_type == "one_hot":
            action_spec = OneHot(action_dim)
        elif action_spec_type == "categorical":
            action_spec = Categorical(action_dim)
        else:
            raise ValueError(f"Wrong {action_spec_type}")

        module = nn.Linear(obs_dim, action_dim).to(device)

        module = TensorDictModule(
            module,
            in_keys=[observation_key],
            out_keys=[action_value_key],
        ).to(device)
        value_module = QValueModule(
            action_value_key=action_value_key,
            out_keys=[
                action_key,
                action_value_key,
                chosen_action_value_key,
            ],
            spec=action_spec,
            action_space=None,
        ).to(device)
        actor = SafeSequential(module, value_module)

        return actor

    def _create_mock_mixer(
        self,
        state_shape=(64, 64, 3),
        n_agents=4,
        device="cpu",
        chosen_action_value_key=("agents", "chosen_action_value"),
        state_key="state",
        global_chosen_action_value_key="chosen_action_value",
    ):
        qmixer = TensorDictModule(
            module=QMixer(
                state_shape=state_shape,
                mixing_embed_dim=32,
                n_agents=n_agents,
                device=device,
            ),
            in_keys=[chosen_action_value_key, state_key],
            out_keys=[global_chosen_action_value_key],
        ).to(device)

        return qmixer

    def _create_mock_data_dqn(
        self,
        action_spec_type,
        batch=(2,),
        T=None,
        n_agents=4,
        obs_dim=3,
        state_shape=(64, 64, 3),
        action_dim=4,
        device="cpu",
        action_key=("agents", "action"),
        action_value_key=("agents", "action_value"),
    ):
        if T is not None:
            batch = batch + (T,)
        # create a tensordict
        obs = torch.randn(*batch, n_agents, obs_dim, device=device)
        state = torch.randn(*batch, *state_shape, device=device)
        next_obs = torch.randn(*batch, n_agents, obs_dim, device=device)
        next_state = torch.randn(*batch, *state_shape, device=device)

        action_value = torch.randn(*batch, n_agents, action_dim, device=device)
        if action_spec_type == "one_hot":
            action = (action_value == action_value.max(dim=-1, keepdim=True)[0]).to(
                torch.long
            )
        elif action_spec_type == "categorical":
            action = torch.argmax(action_value, dim=-1).to(torch.long)

        reward = torch.randn(*batch, 1, device=device)
        done = torch.zeros(*batch, 1, dtype=torch.bool, device=device)
        terminated = torch.zeros(*batch, 1, dtype=torch.bool, device=device)
        td = TensorDict(
            {
                "agents": TensorDict(
                    {"observation": obs},
                    [*batch, n_agents],
                    device=device,
                ),
                "state": state,
                "collector": {
                    "mask": torch.ones(*batch, dtype=torch.bool, device=device)
                },
                "next": TensorDict(
                    {
                        "agents": TensorDict(
                            {"observation": next_obs},
                            [*batch, n_agents],
                            device=device,
                        ),
                        "state": next_state,
                        "reward": reward,
                        "done": done,
                        "terminated": terminated,
                    },
                    batch_size=batch,
                    device=device,
                ),
            },
            batch_size=batch,
            device=device,
        )
        td.set(action_key, action)
        td.set(action_value_key, action_value)
        if T is not None:
            td.refine_names(None, "time")
        return td

    def test_reset_parameters_recursive(self):
        actor = self._create_mock_actor(action_spec_type="one_hot")
        mixer = self._create_mock_mixer()
        loss_fn = QMixerLoss(actor, mixer)
        self.reset_parameters_recursive_test(loss_fn)

    @pytest.mark.parametrize("delay_value", (False, True))
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("action_spec_type", ("one_hot", "categorical"))
    @pytest.mark.parametrize("td_est", list(ValueEstimators) + [None])
    def test_qmixer(self, delay_value, device, action_spec_type, td_est):
        torch.manual_seed(self.seed)
        actor = self._create_mock_actor(
            action_spec_type=action_spec_type, device=device
        )
        mixer = self._create_mock_mixer(device=device)
        td = self._create_mock_data_dqn(
            action_spec_type=action_spec_type, device=device
        )
        loss_fn = QMixerLoss(actor, mixer, loss_function="l2", delay_value=delay_value)
        if td_est in (
            ValueEstimators.GAE,
            ValueEstimators.MAGAE,
            ValueEstimators.VTrace,
        ):
            with pytest.raises(NotImplementedError):
                loss_fn.make_value_estimator(td_est)
            return
        if td_est is not None:
            loss_fn.make_value_estimator(td_est)
        with (
            pytest.warns(UserWarning, match="No target network updater has been")
            if delay_value and rl_warnings()
            else contextlib.nullcontext()
        ), _check_td_steady(td):
            loss = loss_fn(td)
        assert loss_fn.tensor_keys.priority in td.keys()

        sum([item for name, item in loss.items() if name.startswith("loss")]).backward()
        assert torch.nn.utils.clip_grad.clip_grad_norm_(actor.parameters(), 1.0) > 0.0

        if delay_value:
            # remove warning
            SoftUpdate(loss_fn, eps=0.5)

        # Check param update effect on targets
        target_value = loss_fn.target_local_value_network_params.clone()
        for p in loss_fn.parameters():
            if p.requires_grad:
                p.data += 3
        target_value2 = loss_fn.target_local_value_network_params.clone()
        if loss_fn.delay_value:
            assert_allclose_td(target_value, target_value2)
        else:
            assert not (target_value == target_value2).any()

        # Check param update effect on targets
        target_value = loss_fn.target_mixer_network_params.clone()
        for p in loss_fn.parameters():
            if p.requires_grad:
                p.data += 3
        target_value2 = loss_fn.target_mixer_network_params.clone()
        if loss_fn.delay_value:
            assert_allclose_td(target_value, target_value2)
        else:
            assert not (target_value == target_value2).any()

        # check that policy is updated after parameter update
        parameters = [p.clone() for p in actor.parameters()]
        for p in loss_fn.parameters():
            if p.requires_grad:
                p.data += torch.randn_like(p)
        assert all((p1 != p2).all() for p1, p2 in zip(parameters, actor.parameters()))

    @pytest.mark.parametrize("delay_value", (False, True))
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("action_spec_type", ("one_hot", "categorical"))
    def test_qmixer_state_dict(self, delay_value, device, action_spec_type):
        torch.manual_seed(self.seed)
        actor = self._create_mock_actor(
            action_spec_type=action_spec_type, device=device
        )
        mixer = self._create_mock_mixer(device=device)
        loss_fn = QMixerLoss(actor, mixer, loss_function="l2", delay_value=delay_value)
        sd = loss_fn.state_dict()
        loss_fn2 = QMixerLoss(actor, mixer, loss_function="l2", delay_value=delay_value)
        loss_fn2.load_state_dict(sd)

    @pytest.mark.parametrize("n", range(1, 4))
    @pytest.mark.parametrize("delay_value", (False, True))
    @pytest.mark.parametrize("device", get_default_devices())
    @pytest.mark.parametrize("action_spec_type", ("one_hot", "categorical"))
    def test_qmix_batcher(self, n, delay_value, device, action_spec_type, gamma=0.9):
        torch.manual_seed(self.seed)
        actor = self._create_mock_actor(
            action_spec_type=action_spec_type, device=device
        )
        mixer = self._create_mock_mixer(device=device)
        td = self._create_mock_data_dqn(
            action_spec_type=action_spec_type, T=4, device=device
        )
        loss_fn = QMixerLoss(actor, mixer, loss_function="l2", delay_value=delay_value)

        ms = MultiStep(gamma=gamma, n_steps=n).to(device)
        ms_td = ms(td.clone())

        with (
            pytest.warns(UserWarning, match="No target network updater has been")
            if delay_value and rl_warnings()
            else contextlib.nullcontext()
        ), _check_td_steady(ms_td):
            loss_ms = loss_fn(ms_td)

        if delay_value:
            # remove warning
            SoftUpdate(loss_fn, eps=0.5)

        assert loss_fn.tensor_keys.priority in ms_td.keys()

        with torch.no_grad():
            loss = loss_fn(td)
        if n == 1:
            assert_allclose_td(td, ms_td.select(*td.keys(True, True)))
            _loss = sum(
                [item for name, item in loss.items() if name.startswith("loss")]
            )
            _loss_ms = sum(
                [item for name, item in loss_ms.items() if name.startswith("loss")]
            )
            assert (
                abs(_loss - _loss_ms) < 1e-3
            ), f"found abs(loss-loss_ms) = {abs(loss - loss_ms):4.5f} for n=0"
        else:
            with pytest.raises(AssertionError):
                assert_allclose_td(loss, loss_ms)
        sum(
            [item for name, item in loss_ms.items() if name.startswith("loss")]
        ).backward()
        assert torch.nn.utils.clip_grad.clip_grad_norm_(actor.parameters(), 1.0) > 0.0

        # Check param update effect on targets
        target_value = loss_fn.target_local_value_network_params.clone()
        for p in loss_fn.parameters():
            if p.requires_grad:
                p.data += 3
        target_value2 = loss_fn.target_local_value_network_params.clone()
        if loss_fn.delay_value:
            assert_allclose_td(target_value, target_value2)
        else:
            assert not (target_value == target_value2).any()

        # Check param update effect on targets
        target_value = loss_fn.target_mixer_network_params.clone()
        for p in loss_fn.parameters():
            if p.requires_grad:
                p.data += 3
        target_value2 = loss_fn.target_mixer_network_params.clone()
        if loss_fn.delay_value:
            assert_allclose_td(target_value, target_value2)
        else:
            assert not (target_value == target_value2).any()

        # check that policy is updated after parameter update
        parameters = [p.clone() for p in actor.parameters()]
        for p in loss_fn.parameters():
            if p.requires_grad:
                p.data += torch.randn_like(p)
        assert all((p1 != p2).all() for p1, p2 in zip(parameters, actor.parameters()))

    @pytest.mark.parametrize(
        "td_est", [ValueEstimators.TD1, ValueEstimators.TD0, ValueEstimators.TDLambda]
    )
    def test_qmix_tensordict_keys(self, td_est):
        torch.manual_seed(self.seed)
        action_spec_type = "one_hot"
        actor = self._create_mock_actor(action_spec_type=action_spec_type)
        mixer = self._create_mock_mixer()
        loss_fn = QMixerLoss(actor, mixer, delay_value=True)

        default_keys = {
            "advantage": "advantage",
            "value_target": "value_target",
            "local_value": ("agents", "chosen_action_value"),
            "global_value": "chosen_action_value",
            "priority": "td_error",
            "action_value": ("agents", "action_value"),
            "action": ("agents", "action"),
            "reward": "reward",
            "done": "done",
            "terminated": "terminated",
        }

        self.tensordict_keys_test(loss_fn, default_keys=default_keys)

        loss_fn = QMixerLoss(actor, mixer, delay_value=True)
        key_mapping = {
            "advantage": ("advantage", "advantage_2"),
            "value_target": ("value_target", ("value_target", "nested")),
            "reward": ("reward", "reward_test"),
            "done": ("done", ("done", "test")),
            "terminated": ("terminated", ("terminated", "test")),
        }
        self.set_advantage_keys_through_loss_test(loss_fn, td_est, key_mapping)

        actor = self._create_mock_actor(
            action_spec_type=action_spec_type,
        )
        mixer = self._create_mock_mixer(
            global_chosen_action_value_key=("some", "nested")
        )
        loss_fn = QMixerLoss(actor, mixer, delay_value=True)
        key_mapping = {
            "global_value": ("value", ("some", "nested")),
        }
        self.set_advantage_keys_through_loss_test(loss_fn, td_est, key_mapping)

    @pytest.mark.parametrize("action_spec_type", ("categorical", "one_hot"))
    @pytest.mark.parametrize(
        "td_est", [ValueEstimators.TD1, ValueEstimators.TD0, ValueEstimators.TDLambda]
    )
    def test_qmix_tensordict_run(self, action_spec_type, td_est):
        torch.manual_seed(self.seed)
        tensor_keys = {
            "action_value": ("other", "action_value_test"),
            "action": ("other", "action"),
            "local_value": ("some", "local_v"),
            "global_value": "global_v",
            "priority": "priority_test",
        }
        actor = self._create_mock_actor(
            action_spec_type=action_spec_type,
            action_value_key=tensor_keys["action_value"],
            action_key=tensor_keys["action"],
            chosen_action_value_key=tensor_keys["local_value"],
        )
        mixer = self._create_mock_mixer(
            chosen_action_value_key=tensor_keys["local_value"],
            global_chosen_action_value_key=tensor_keys["global_value"],
        )
        td = self._create_mock_data_dqn(
            action_spec_type=action_spec_type,
            action_key=tensor_keys["action"],
            action_value_key=tensor_keys["action_value"],
        )

        loss_fn = QMixerLoss(actor, mixer, loss_function="l2", delay_value=True)
        loss_fn.set_keys(**tensor_keys)
        SoftUpdate(loss_fn, eps=0.5)
        if td_est is not None:
            loss_fn.make_value_estimator(td_est)
        with _check_td_steady(td):
            _ = loss_fn(td)
        assert loss_fn.tensor_keys.priority in td.keys()

    @pytest.mark.parametrize(
        "mixer_local_chosen_action_value_key",
        [("agents", "chosen_action_value"), ("other")],
    )
    @pytest.mark.parametrize(
        "mixer_global_chosen_action_value_key",
        ["chosen_action_value", ("nested", "other")],
    )
    def test_mixer_keys(
        self,
        mixer_local_chosen_action_value_key,
        mixer_global_chosen_action_value_key,
        n_agents=4,
        obs_dim=3,
    ):
        torch.manual_seed(0)
        actor = self._create_mock_actor(
            action_spec_type="categorical",
        )
        mixer = self._create_mock_mixer(
            chosen_action_value_key=mixer_local_chosen_action_value_key,
            global_chosen_action_value_key=mixer_global_chosen_action_value_key,
            n_agents=n_agents,
        )

        td = TensorDict(
            {
                "agents": TensorDict(
                    {"observation": torch.zeros(32, n_agents, obs_dim)}, [32, n_agents]
                ),
                "state": torch.zeros(32, 64, 64, 3),
                "next": TensorDict(
                    {
                        "agents": TensorDict(
                            {"observation": torch.zeros(32, n_agents, obs_dim)},
                            [32, n_agents],
                        ),
                        "state": torch.zeros(32, 64, 64, 3),
                        "reward": torch.zeros(32, 1),
                        "done": torch.zeros(32, 1, dtype=torch.bool),
                        "terminated": torch.zeros(32, 1, dtype=torch.bool),
                    },
                    [32],
                ),
            },
            [32],
        )
        td = actor(td)

        loss = QMixerLoss(actor, mixer, delay_value=True)

        SoftUpdate(loss, eps=0.5)

        # Without setting the keys
        if mixer_local_chosen_action_value_key != ("agents", "chosen_action_value"):
            with pytest.raises(KeyError):
                loss(td)
        elif unravel_key(mixer_global_chosen_action_value_key) != "chosen_action_value":
            with pytest.raises(
                KeyError, match='key "chosen_action_value" not found in TensorDict'
            ):
                loss(td)
        else:
            loss(td)

        loss = QMixerLoss(actor, mixer, delay_value=True)

        SoftUpdate(loss, eps=0.5)

        # When setting the key
        loss.set_keys(global_value=mixer_global_chosen_action_value_key)
        if mixer_local_chosen_action_value_key != ("agents", "chosen_action_value"):
            with pytest.raises(
                KeyError
            ):  # The mixer in key still does not match the actor out_key
                loss(td)
        else:
            loss(td)

    def test_dqn_prioritized_weights(self):
        """Test DQN with prioritized replay buffer weighted loss reduction."""
        n_obs = 4
        n_actions = 3
        batch_size = 32
        buffer_size = 100

        # Create DQN value network using QValueActor
        module = nn.Linear(n_obs, n_actions)
        action_spec = Categorical(n_actions)
        value = QValueActor(
            spec=Composite(
                {
                    "action": action_spec,
                    "action_value": None,
                    "chosen_action_value": None,
                },
                shape=[],
            ),
            action_space="categorical",
            module=module,
        )

        # Create DQN loss
        loss_fn = DQNLoss(
            value_network=value, action_space="categorical", reduction="mean"
        )
        softupdate = SoftUpdate(loss_fn, eps=0.5)
        loss_fn.make_value_estimator()

        # Create prioritized replay buffer
        rb = TensorDictPrioritizedReplayBuffer(
            alpha=0.7,
            beta=0.9,
            storage=LazyTensorStorage(buffer_size),
            batch_size=batch_size,
            priority_key="td_error",
        )

        # Create initial data
        initial_data = TensorDict(
            {
                "observation": torch.randn(buffer_size, n_obs),
                "action": torch.randint(0, n_actions, (buffer_size,)),
                ("next", "observation"): torch.randn(buffer_size, n_obs),
                ("next", "reward"): torch.randn(buffer_size, 1),
                ("next", "done"): torch.zeros(buffer_size, 1, dtype=torch.bool),
                ("next", "terminated"): torch.zeros(buffer_size, 1, dtype=torch.bool),
            },
            batch_size=[buffer_size],
        )
        rb.extend(initial_data)

        # Sample (weights should all be identical initially)
        sample1 = rb.sample()
        assert "priority_weight" in sample1.keys()
        weights1 = sample1["priority_weight"]
        assert torch.allclose(weights1, weights1[0], atol=1e-5)

        # Run loss to get priorities
        loss_fn(sample1)
        assert "td_error" in sample1.keys()

        # Update replay buffer with new priorities
        rb.update_tensordict_priority(sample1)

        # Sample again - weights should now be non-equal
        sample2 = rb.sample()
        weights2 = sample2["priority_weight"]
        assert weights2.std() > 1e-6

        # Run loss again with varied weights
        loss_out2 = loss_fn(sample2)
        assert torch.isfinite(loss_out2["loss"])

        # Verify manual weighted average matches
        loss_fn_no_reduction = DQNLoss(
            value_network=value,
            action_space="categorical",
            reduction="none",
            use_prioritized_weights=False,
        )
        softupdate = SoftUpdate(loss_fn_no_reduction, eps=0.5)
        loss_fn_no_reduction.make_value_estimator()
        loss_fn_no_reduction.target_value_network_params = (
            loss_fn.target_value_network_params
        )

        loss_elements = loss_fn_no_reduction(sample2)["loss"]
        manual_weighted_loss = (loss_elements * weights2).sum() / weights2.sum()
        assert torch.allclose(loss_out2["loss"], manual_weighted_loss, rtol=1e-4)

    def test_qmixer_categorical_selects_correct_action_value(self):
        """QMixerLoss must index by the taken action, not a fixed or wrong element.

        Setup:
          obs[0] = 1.0, obs[1:] = 0.0, Q-network weight: Q[i] = obs[0] for all i.
          action=0 -> chosen Q = 1.0
          action=1 -> chosen Q = 1.0  (same obs, all Q equal, same mixer input)

        This same-Q scenario verifies that the loss is identical when both
        actions index equally-valued Q entries — which confirms the gather path
        is functioning, not selecting a constant zeroth element regardless of action.

        We additionally assert the full-forward pass raises no shape error.
        If keepdim=True is dropped, the mixer receives (*B, n_agents) instead of
        (*B, n_agents, 1) and a RuntimeError is raised before the assertion.

        For a stronger indexing test, we run with two distinct obs features so
        action=0 and action=1 yield different Q-values (1.0 vs 0.0).  The mixer
        is a monotonic function of its input, so distinct inputs produce distinct
        outputs and distinct losses.  If gather always selects the same element,
        both losses are equal — exposing the bug.
        """
        torch.manual_seed(0)
        n_agents = 1
        action_dim = 4
        obs_dim = 3
        batch = 2

        # Q-network: Q[i] = obs[i] (identity on first obs_dim actions).
        # obs = [1, 0, 0] -> Q = [1, 0, 0, 0]
        # action=0 -> chosen Q = 1.0 (high)
        # action=1 -> chosen Q = 0.0 (low)
        actor = self._create_mock_actor(
            action_spec_type="categorical",
            obs_dim=obs_dim,
            action_dim=action_dim,
            device="cpu",
        )
        with torch.no_grad():
            first_module = next(
                m for m in actor.modules() if isinstance(m, torch.nn.Linear)
            )
            # weight shape: (action_dim, obs_dim); set to identity on first obs_dim rows
            w = torch.zeros(action_dim, obs_dim)
            w[:obs_dim, :obs_dim] = torch.eye(obs_dim)
            first_module.weight.copy_(w)
            if getattr(first_module, "bias", None) is not None:
                first_module.bias.zero_()

        mixer = self._create_mock_mixer(n_agents=n_agents, device="cpu")

        loss_fn = QMixerLoss(
            actor,
            mixer,
            action_space="categorical",
            loss_function="l2",
            delay_value=False,
        )
        loss_fn.make_value_estimator(ValueEstimators.TD0, gamma=0.0)

        # Fixed obs = [1, 0, 0] -> Q = [1, 0, 0, 0]
        # action=0 -> chosen Q = 1.0; action=1 -> chosen Q = 0.0
        # QMixer uses absolute-value weights (always positive) so mixer(1.0) != mixer(0.0)
        # -> loss for action=0 differs from loss for action=1.
        # If gather always picks index 0, both losses equal loss for Q=1.0.
        obs = torch.zeros(batch, n_agents, obs_dim)
        obs[:, :, 0] = 1.0  # obs[0]=1, obs[1:]=0

        # Build one input TensorDict with a fixed random state.
        # We must reuse this exact state for both action evaluations because QMixer
        # uses the state to generate its hypernetwork weights. If we randomly generate
        # the state each time, the losses will differ purely due to different mixer weights.
        base_td = TensorDict(
            {
                "agents": TensorDict(
                    {
                        "observation": obs,
                        "action": torch.zeros((batch, n_agents), dtype=torch.long),
                    },
                    batch_size=[batch, n_agents],
                ),
                "state": torch.randn(batch, 64, 64, 3),
                "next": TensorDict(
                    {
                        "agents": TensorDict(
                            {"observation": obs.clone()},
                            batch_size=[batch, n_agents],
                        ),
                        "state": torch.randn(batch, 64, 64, 3),
                        "reward": torch.zeros(batch, 1),
                        "done": torch.ones(batch, 1, dtype=torch.bool),
                        "terminated": torch.ones(batch, 1, dtype=torch.bool),
                    },
                    batch_size=[batch],
                ),
            },
            batch_size=[batch],
        )

        td_action0 = base_td.clone()
        td_action0["agents", "action"] = torch.full(
            (batch, n_agents), 0, dtype=torch.long
        )

        td_action1 = base_td.clone()
        td_action1["agents", "action"] = torch.full(
            (batch, n_agents), 1, dtype=torch.long
        )

        with torch.no_grad():
            loss_action0 = loss_fn(td_action0)["loss"]  # chosen Q = 1.0
            loss_action1 = loss_fn(td_action1)["loss"]  # chosen Q = 0.0

        # The losses must differ: gather(action=0) picks Q=1.0, gather(action=1)
        # picks Q=0.0.  If gather always picks the same element, they are equal.
        assert not torch.isclose(loss_action0, loss_action1, atol=1e-4), (
            f"loss was identical for action=0 (Q=1.0, loss={loss_action0.item():.6f}) "
            f"and action=1 (Q=0.0, loss={loss_action1.item():.6f}); "
            "this indicates gather is not indexing by the action argument."
        )

    def test_qmixer_ignores_masked_steps(self):
        # A padded batch must give the same loss as its valid steps alone.
        torch.manual_seed(self.seed)
        loss_fn = QMixerLoss(
            self._create_mock_actor(action_spec_type="one_hot"),
            self._create_mock_mixer(),
            delay_value=False,
        )
        td = self._create_mock_data_dqn(action_spec_type="one_hot", T=4)
        valid = torch.tensor([[True, True, True, True], [True, True, False, False]])
        expected = loss_fn(td[valid])["loss"]
        td["next", "reward"][~valid] = 100.0
        td["collector", "mask"] = valid
        torch.testing.assert_close(loss_fn(td)["loss"], expected)

    @pytest.mark.parametrize(
        "priority_weight_key", ["priority_weight", ("sampler", "weight")]
    )
    def test_qmixer_priority_weights(self, priority_weight_key):
        torch.manual_seed(self.seed)
        actor = self._create_mock_actor(action_spec_type="one_hot")
        mixer = self._create_mock_mixer()
        td = self._create_mock_data_dqn(action_spec_type="one_hot", batch=(4,))
        weights = torch.arange(1.0, 5.0)
        loss_fn = QMixerLoss(actor, mixer, delay_value=False)
        loss_fn.set_keys(priority_weight=priority_weight_key)
        per_sample = torch.stack([loss_fn(td[i : i + 1])["loss"] for i in range(4)])
        weighted_td = td.clone().set(priority_weight_key, weights)
        expected = (per_sample * weights).sum() / weights.sum()
        assert not torch.isclose(expected, per_sample.mean())
        torch.testing.assert_close(loss_fn(weighted_td.clone())["loss"], expected)

        ignoring_loss_fn = QMixerLoss(
            actor, mixer, delay_value=False, use_prioritized_weights=False
        )
        ignoring_loss_fn.set_keys(priority_weight=priority_weight_key)
        torch.testing.assert_close(
            ignoring_loss_fn(weighted_td.clone())["loss"], per_sample.mean()
        )


if __name__ == "__main__":
    pytest.main([__file__])
