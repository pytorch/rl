# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import importlib.util
from functools import partial

import pytest
import torch
from tensordict.nn import (
    ProbabilisticTensorDictModule,
    TensorDictModule,
    TensorDictSequential,
)
from torch import nn

from torchrl.collectors import Collector
from torchrl.data import LazyTensorStorage, TensorDictReplayBuffer
from torchrl.envs.libs.gym import set_gym_backend
from torchrl.envs.libs.lbforaging import (
    _has_lbforaging,
    LBForagingEnv,
    LBForagingWrapper,
)
from torchrl.envs.libs.meltingpot import MeltingpotEnv, MeltingpotWrapper
from torchrl.envs.libs.pettingzoo import (
    _has_pettingzoo,
    PettingZooEnv,
    PettingZooWrapper,
)
from torchrl.envs.libs.smacv2 import _has_smacv2, SMACv2Env
from torchrl.envs.transforms import ActionMask, TransformedEnv
from torchrl.envs.utils import check_env_specs, MarlGroupMapType
from torchrl.modules import MaskedCategorical

_has_meltingpot = importlib.util.find_spec("meltingpot") is not None


@pytest.mark.skipif(not _has_pettingzoo, reason="PettingZoo not found")
class TestPettingZoo:
    @pytest.mark.parametrize("parallel", [True, False])
    @pytest.mark.parametrize("continuous_actions", [True, False])
    @pytest.mark.parametrize("use_mask", [True])
    @pytest.mark.parametrize("return_state", [True, False])
    @pytest.mark.parametrize(
        "group_map",
        [None, MarlGroupMapType.ALL_IN_ONE_GROUP, MarlGroupMapType.ONE_GROUP_PER_AGENT],
    )
    def test_pistonball(
        self, parallel, continuous_actions, use_mask, return_state, group_map
    ):
        kwargs = {"n_pistons": 21, "continuous": continuous_actions}

        env = PettingZooEnv(
            task="pistonball_v6",
            parallel=parallel,
            seed=0,
            return_state=return_state,
            use_mask=use_mask,
            group_map=group_map,
            **kwargs,
        )

        check_env_specs(env)

    def test_dead_agents_done(self, seed=0):
        scenario_args = {"n_walkers": 3, "terminate_on_fall": False}

        # With use_mask=False, a walker that falls (and is removed from
        # env.agents) before *all* walkers are done must raise a ValueError.
        # pettingzoo and its physics deps are pinned (pettingzoo[all]==1.24.3 ->
        # box2d-py==2.3.5, pymunk==6.2.0), so this is not a pettingzoo API change;
        # but the multiwalker trajectory still depends on numpy (unpinned) and
        # torch (installed as nightly), so whether a walker falls within a fixed
        # step budget drifts across CI runs. Sweep a few seeds with a larger
        # budget so a fall (and the error) is reliably triggered.
        raised = False
        for trial_seed in range(seed, seed + 5):
            env = PettingZooEnv(
                task="multiwalker_v9",
                parallel=True,
                seed=trial_seed,
                use_mask=False,
                done_on_any=False,
                **scenario_args,
            )
            td_reset = env.reset(seed=trial_seed)
            try:
                env.rollout(
                    max_steps=2000,
                    break_when_any_done=True,  # root done uses done_on_any
                    auto_reset=False,
                    tensordict=td_reset,
                )
            except ValueError as err:
                assert (
                    "Dead agents found in the environment, "
                    "you need to set use_mask=True to allow this." in str(err)
                )
                raised = True
                break
        assert raised, (
            "Expected a dead agent (use_mask=False) to raise ValueError within "
            "the step budget for at least one seed."
        )

        for done_on_any in [True, False]:
            env = PettingZooEnv(
                task="multiwalker_v9",
                parallel=True,
                seed=seed,
                use_mask=True,
                done_on_any=done_on_any,
                **scenario_args,
            )
            td_reset = env.reset(seed=seed)
            td = env.rollout(
                max_steps=2000,
                break_when_any_done=True,  # This looks at root done set with done_on_any
                auto_reset=False,
                tensordict=td_reset,
            )
            done = td.get(("next", "walker", "done"))
            mask = td.get(("next", "walker", "mask"))

            if done_on_any:
                assert not done[-1].all()  # Done triggered on any
            else:
                assert done[-1].all()  # Done triggered on all
            assert not done[
                mask
            ].any()  # When mask is true (alive agent), all agents are not done
            assert done[
                ~mask
            ].all()  # When mask is false (dead agent), all agents are done

    def test_action_mask_parallel_dead_agents(self):
        """Regression test for #3702.

        Parallel env + per-agent action mask + ``done_on_any=False``: when an
        agent is removed from ``env.agents`` mid-episode, PettingZoo also drops
        it from the observation dict, so ``_update_action_mask`` must skip
        agents missing from ``observation_dict`` instead of indexing it blindly.
        No stock PettingZoo env exercises this combination, so we use a tiny
        custom ``ParallelEnv``.
        """
        import numpy as np
        from gymnasium import spaces
        from pettingzoo.utils.env import ParallelEnv

        class _MaskedParallelEnv(ParallelEnv):
            metadata = {"name": "masked_parallel_v0", "is_parallelizable": True}

            def __init__(self):
                self.possible_agents = ["a_0", "a_1", "a_2"]
                self.agents = list(self.possible_agents)
                self._n_actions = 2
                self._obs_space = spaces.Dict(
                    {
                        "observation": spaces.Box(
                            low=0.0, high=1.0, shape=(3,), dtype=np.float32
                        ),
                        "action_mask": spaces.MultiBinary(self._n_actions),
                    }
                )
                self._act_space = spaces.Discrete(self._n_actions)
                self._step_count = 0

            def observation_space(self, agent):
                return self._obs_space

            def action_space(self, agent):
                return self._act_space

            def _agent_obs(self):
                return {
                    "observation": np.zeros(3, dtype=np.float32),
                    "action_mask": np.ones(self._n_actions, dtype=np.int8),
                }

            def reset(self, seed=None, options=None):
                self.agents = list(self.possible_agents)
                self._step_count = 0
                obs = {a: self._agent_obs() for a in self.agents}
                infos = {a: {} for a in self.agents}
                return obs, infos

            def step(self, actions):
                self._step_count += 1
                # Drop a_0 starting from the 2nd step — mirrors PettingZoo's
                # behavior when an agent terminates: it disappears from
                # self.agents and from every per-agent dict returned by step.
                if self._step_count >= 2 and "a_0" in self.agents:
                    self.agents.remove("a_0")
                obs = {a: self._agent_obs() for a in self.agents}
                rewards = {a: 0.0 for a in self.agents}
                terms = {a: False for a in self.agents}
                truncs = {a: False for a in self.agents}
                infos = {a: {} for a in self.agents}
                return obs, rewards, terms, truncs, infos

        env = PettingZooWrapper(
            env=_MaskedParallelEnv(),
            use_mask=True,
            done_on_any=False,
            seed=0,
        )
        try:
            assert env.has_action_mask["a"]
            # Pre-fix this rollout raises KeyError inside _update_action_mask
            # the first time a_0 is missing from observation_dict.
            td = env.rollout(max_steps=3, break_when_any_done=False)
            # a_0 (index 0) is alive in step 1, dead in steps 2 and 3.
            assert td["next", "a", "mask"][0, 0]
            assert not td["next", "a", "mask"][1:, 0].any()
            # The two surviving agents are alive throughout.
            assert td["next", "a", "mask"][:, 1:].all()
        finally:
            env.close()

    @pytest.mark.parametrize(
        "wins_player_0",
        [True, False],
    )
    def test_tic_tac_toe(self, wins_player_0):
        env = PettingZooEnv(
            task="tictactoe_v3",
            parallel=False,
            group_map={"player": ["player_1", "player_2"]},
            categorical_actions=False,
            seed=0,
            use_mask=True,
        )

        class Policy:
            action = 0
            t = 0

            def __call__(self, td):
                new_td = env.input_spec["full_action_spec"].zero()

                player_acting = 0 if self.t % 2 == 0 else 1
                other_player = 1 if self.t % 2 == 0 else 0
                # The acting player has "mask" True and "action_mask" set to the available actions
                assert td["player", "mask"][player_acting].all()
                assert td["player", "action_mask"][player_acting].any()
                # The non-acting player has "mask" False and "action_mask" set to all Trues
                assert not td["player", "mask"][other_player].any()
                assert td["player", "action_mask"][other_player].all()

                if self.t % 2 == 0:
                    if not wins_player_0 and self.t == 4:
                        new_td["player", "action"][0][self.action + 1] = 1
                    else:
                        new_td["player", "action"][0][self.action] = 1
                else:
                    new_td["player", "action"][1][self.action + 6] = 1
                if td["player", "mask"][1].all():
                    self.action += 1
                self.t += 1
                return td.update(new_td)

        td = env.rollout(100, policy=Policy())

        assert td.batch_size[0] == (5 if wins_player_0 else 6)
        assert (td[:-1]["next", "player", "reward"] == 0).all()
        if wins_player_0:
            assert (
                td[-1]["next", "player", "reward"] == torch.tensor([[1], [-1]])
            ).all()
        else:
            assert (
                td[-1]["next", "player", "reward"] == torch.tensor([[-1], [1]])
            ).all()

    def test_dead_agents_aec(self):
        """The episode must go on when an agent dies before the others."""
        import numpy as np
        from gymnasium import spaces
        from pettingzoo.utils.env import AECEnv

        class _EliminationEnv(AECEnv):
            """a_0 dies in its first turn, a_1 and a_2 after two turns."""

            metadata = {"name": "elimination_v0"}
            possible_agents = ["a_0", "a_1", "a_2"]

            def observation_space(self, agent):
                return spaces.Box(0, 10, (1,), np.float32)

            def action_space(self, agent):
                return spaces.Discrete(2)

            def observe(self, agent):
                return np.array([self.turns[agent]], dtype=np.float32)

            def reset(self, seed=None, options=None):
                self.agents = list(self.possible_agents)
                self.turns = dict.fromkeys(self.agents, 0)
                self.rewards = dict.fromkeys(self.agents, 0.0)
                self._cumulative_rewards = dict.fromkeys(self.agents, 0.0)
                self.terminations = dict.fromkeys(self.agents, False)
                self.truncations = dict.fromkeys(self.agents, False)
                self.infos = {agent: {} for agent in self.agents}
                self.agent_selection = "a_0"

            def step(self, action):
                agent = self.agent_selection
                if self.terminations[agent] or self.truncations[agent]:
                    self._was_dead_step(action)
                    return
                self.turns[agent] += 1
                self._clear_rewards()
                self.rewards[agent] = 1.0
                self.terminations[agent] = agent == "a_0" or self.turns[agent] == 2
                index = self.agents.index(agent)
                self.agent_selection = self.agents[(index + 1) % len(self.agents)]
                self._deads_step_first()

        env = PettingZooWrapper(
            _EliminationEnv(),
            use_mask=True,
            group_map=MarlGroupMapType.ALL_IN_ONE_GROUP,
        )
        try:
            td = env.rollout(max_steps=20)
        finally:
            env.close()

        # Nobody acts in the steps that remove a dead agent from the env
        acting = torch.tensor(
            [
                [1, 0, 0],
                [0, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
                [0, 1, 0],
                [0, 0, 0],
                [0, 0, 1],
            ]
        )
        assert (td["agents", "mask"] == acting.bool()).all()
        # The acting agent gets a reward of 1
        assert (td["next", "agents", "reward"].squeeze(-1) == acting).all()
        # a_0, a_1 and a_2 die in steps 0, 4 and 6, and stay done
        done = torch.arange(7).unsqueeze(-1) >= torch.tensor([0, 4, 6])
        assert (td["next", "agents", "done"].squeeze(-1) == done).all()
        assert (td["next", "done"].squeeze(-1) == done.all(-1)).all()

    @pytest.mark.parametrize("task", ["simple_v3"])
    def test_return_state(self, task):
        """Test return_state=True returns state properly from raw env.state().

        Regression test for handling PettingZoo state encoding.
        Verifies that the state returned in tensordict matches the raw state
        from env.state(), ensuring proper conversion of any state type.
        """
        env = PettingZooEnv(
            task=task,
            parallel=True,
            seed=0,
            use_mask=False,
            return_state=True,
        )
        check_env_specs(env)

        # Get raw environment to access .state() directly
        raw_env = env._env

        # Reset and check initial state
        td_reset = env.reset()
        assert "state" in td_reset.keys()

        # Get raw state from environment
        raw_state = raw_env.state()

        # Get encoded state from tensordict
        encoded_state = td_reset["state"]

        # Compare size, type, and values
        # Convert raw_state to tensor for comparison
        raw_state_tensor = torch.as_tensor(raw_state, dtype=torch.float32)

        # Verify shape matches
        assert encoded_state.shape == raw_state_tensor.shape, (
            f"Shape mismatch: tensordict state has shape {encoded_state.shape}, "
            f"but raw state has shape {raw_state_tensor.shape}"
        )

        # Verify dtype
        assert (
            encoded_state.dtype == torch.float32
        ), f"Encoded state dtype should be float32, got {encoded_state.dtype}"
        assert (
            str(raw_state.dtype) == "float32"
        ), f"Raw state dtype should be float32, got {raw_state.dtype}"

        # Verify values match
        assert torch.allclose(
            encoded_state, raw_state_tensor
        ), "State values mismatch: tensordict state differs from raw state"

        # Verify states are not all zeros
        r = env.rollout(10)
        assert (r["state"] != 0).any()
        assert (r["next", "state"] != 0).any()

    @pytest.mark.parametrize(
        "task",
        [
            "multiwalker_v9",
            "waterworld_v4",
            "pursuit_v4",
            "simple_spread_v3",
            "simple_v3",
            "rps_v2",
            "cooperative_pong_v5",
            "pistonball_v6",
        ],
    )
    def test_envs_one_group_parallel(self, task):
        env = PettingZooEnv(
            task=task,
            parallel=True,
            seed=0,
            use_mask=False,
        )
        check_env_specs(env)
        env.rollout(100, break_when_any_done=False)

    @pytest.mark.parametrize(
        "task",
        [
            "multiwalker_v9",
            "waterworld_v4",
            "pursuit_v4",
            "simple_spread_v3",
            "simple_v3",
            "rps_v2",
            "cooperative_pong_v5",
            "pistonball_v6",
            "connect_four_v3",
            "tictactoe_v3",
            "chess_v6",
            "gin_rummy_v4",
            "tictactoe_v3",
        ],
    )
    def test_envs_one_group_aec(self, task):
        env = PettingZooEnv(
            task=task,
            parallel=False,
            seed=0,
            use_mask=True,
        )
        check_env_specs(env)
        env.rollout(100, break_when_any_done=False)

    @pytest.mark.parametrize(
        "task",
        [
            "simple_adversary_v3",
            "simple_crypto_v3",
            "simple_push_v3",
            "simple_reference_v3",
            "simple_speaker_listener_v4",
            "simple_tag_v3",
            "simple_world_comm_v3",
            "knights_archers_zombies_v10",
            "basketball_pong_v3",
            "boxing_v2",
            "foozpong_v3",
        ],
    )
    def test_envs_more_groups_parallel(self, task):
        env = PettingZooEnv(
            task=task,
            parallel=True,
            seed=0,
            use_mask=False,
        )
        check_env_specs(env)
        env.rollout(100, break_when_any_done=False)

    @pytest.mark.parametrize(
        "task",
        [
            "simple_adversary_v3",
            "simple_crypto_v3",
            "simple_push_v3",
            "simple_reference_v3",
            "simple_speaker_listener_v4",
            "simple_tag_v3",
            "simple_world_comm_v3",
            "knights_archers_zombies_v10",
            "basketball_pong_v3",
            "boxing_v2",
            "foozpong_v3",
            "go_v5",
        ],
    )
    def test_envs_more_groups_aec(self, task):
        env = PettingZooEnv(
            task=task,
            parallel=False,
            seed=0,
            use_mask=True,
        )
        check_env_specs(env)
        env.rollout(100, break_when_any_done=False)

    @pytest.mark.parametrize("task", ["knights_archers_zombies_v10", "pistonball_v6"])
    @pytest.mark.parametrize("parallel", [True, False])
    def test_vec_env(self, task, parallel, maybe_fork_ParallelEnv):
        env_fun = partial(
            PettingZooEnv,
            task=task,
            parallel=parallel,
            seed=0,
            use_mask=not parallel,
        )
        vec_env = maybe_fork_ParallelEnv(2, create_env_fn=env_fun)
        vec_env.rollout(100, break_when_any_done=False)

    def test_reset_parallel_env(self, maybe_fork_ParallelEnv):
        def base_env_fn():
            return PettingZooEnv(
                task="multiwalker_v9",
                parallel=True,
                seed=0,
                n_walkers=3,
                max_cycles=1000,
            )

        collector = Collector(
            lambda: maybe_fork_ParallelEnv(
                num_workers=2,
                create_env_fn=base_env_fn,
                device="cpu",
            ),
            policy=None,
            frames_per_batch=100,
            max_frames_per_traj=50,
            total_frames=200,
            reset_at_each_iter=False,
        )
        for _ in collector:
            pass
        collector.shutdown()

    @pytest.mark.parametrize("task", ["knights_archers_zombies_v10", "pistonball_v6"])
    @pytest.mark.parametrize("parallel", [True, False])
    def test_collector(self, task, parallel):
        env_fun = partial(
            PettingZooEnv,
            task=task,
            parallel=parallel,
            seed=0,
            use_mask=not parallel,
        )
        collector = Collector(
            create_env_fn=env_fun, frames_per_batch=30, total_frames=60, policy=None
        )
        for _ in collector:
            break

    def test_single_agent_group_replay_buffer(self):
        """Regression test for gh#3515 - shape mismatch with single-agent group."""
        env = PettingZooEnv(
            task="simple_v3",
            parallel=True,
            seed=0,
            use_mask=False,
        )
        group = list(env.group_map.keys())[0]
        assert len(env.group_map[group]) == 1

        rollout = env.rollout(10)
        T = rollout.shape[0]
        n_agents = 1

        # Reshape to (1, T, n_agents) to reproduce the scenario from gh#3515
        # where a replay buffer Transform reshapes collector output to
        # (n_envs, traj_len, n_agents). When n_agents=1 the trailing dim of 1
        # caused _set_index_in_td to match the wrong number of batch dims.
        td = rollout.unsqueeze(0).unsqueeze(-1)
        assert td.shape == torch.Size([1, T, n_agents])

        rb = TensorDictReplayBuffer(
            storage=LazyTensorStorage(10_000, ndim=3),
            batch_size=4,
        )
        rb.extend(td)


@pytest.mark.skipif(not _has_smacv2, reason="SMACv2 not found")
class TestSmacv2:
    def test_env_procedural(self):
        distribution_config = {
            "n_units": 5,
            "n_enemies": 6,
            "team_gen": {
                "dist_type": "weighted_teams",
                "unit_types": ["marine", "marauder", "medivac"],
                "exception_unit_types": ["medivac"],
                "weights": [0.5, 0.2, 0.3],
                "observe": True,
            },
            "start_positions": {
                "dist_type": "surrounded_and_reflect",
                "p": 0.5,
                "n_enemies": 5,
                "map_x": 32,
                "map_y": 32,
            },
        }
        env = SMACv2Env(
            map_name="10gen_terran",
            capability_config=distribution_config,
            seed=0,
        )
        check_env_specs(env, seed=None)
        env.close()

    @pytest.mark.parametrize("categorical_actions", [True, False])
    @pytest.mark.parametrize("map", ["MMM2", "3s_vs_5z"])
    def test_env(self, map: str, categorical_actions):
        env = SMACv2Env(
            map_name=map,
            categorical_actions=categorical_actions,
            seed=0,
        )
        check_env_specs(env, seed=None)
        env.close()

    def test_parallel_env(self, maybe_fork_ParallelEnv):
        env = TransformedEnv(
            maybe_fork_ParallelEnv(
                num_workers=2,
                create_env_fn=lambda: SMACv2Env(
                    map_name="3s_vs_5z",
                    seed=0,
                ),
            ),
            ActionMask(
                action_key=("agents", "action"), mask_key=("agents", "action_mask")
            ),
        )
        check_env_specs(env, seed=None)
        env.close()

    def test_collector(self):
        env = SMACv2Env(map_name="MMM2", seed=0, categorical_actions=True)
        in_feats = env.observation_spec["agents", "observation"].shape[-1]
        out_feats = env.full_action_spec[env.action_key].space.n

        module = TensorDictModule(
            nn.Linear(in_feats, out_feats),
            in_keys=[("agents", "observation")],
            out_keys=[("agents", "logits")],
        )
        prob = ProbabilisticTensorDictModule(
            in_keys={"logits": ("agents", "logits"), "mask": ("agents", "action_mask")},
            out_keys=[("agents", "action")],
            distribution_class=MaskedCategorical,
        )
        actor = TensorDictSequential(module, prob)

        collector = Collector(env, policy=actor, frames_per_batch=20, total_frames=40)
        for _ in collector:
            break
        collector.shutdown()


@pytest.mark.skipif(not _has_lbforaging, reason="lbforaging not found")
class TestLBForaging:
    @pytest.mark.parametrize("categorical_actions", [True, False])
    @pytest.mark.parametrize(
        "env_name", ["Foraging-8x8-2p-3f-v3", "Foraging-5x5-3p-2f-v3"]
    )
    def test_env(self, env_name, categorical_actions):
        env = LBForagingEnv(env_name, categorical_actions=categorical_actions, seed=0)
        check_env_specs(env, seed=None)
        env.close()

    @pytest.mark.parametrize("backend", ["gym", "gymnasium"])
    def test_wrapper(self, backend):
        import gymnasium
        import lbforaging  # noqa: F401 - registers the Foraging-* Gymnasium environments.

        pytest.importorskip(backend)
        base_env = gymnasium.make("Foraging-8x8-2p-3f-v3", disable_env_checker=True)
        with set_gym_backend(backend):
            env = LBForagingWrapper(base_env, categorical_actions=False, seed=0)
            check_env_specs(env, seed=None)
            env.close()

    def test_reward_and_grouping(self):
        env = LBForagingEnv("Foraging-8x8-2p-3f-v3", seed=0)
        assert env.group_map == {"agents": ["0", "1"]}
        rollout = env.rollout(5)
        # Rewards are per-agent, not a single team-shared scalar.
        assert rollout["next", "agents", "reward"].shape == (5, env.n_agents, 1)
        # done/terminated/truncated are shared by the whole team.
        assert rollout["next", "done"].shape == (5, 1)
        env.close()

    @pytest.mark.parametrize("max_episode_steps", [None, 5, 50])
    @pytest.mark.parametrize("collect_food", [False, True])
    def test_truncation_vs_termination(self, max_episode_steps, collect_food):
        from lbforaging.foraging.environment import Action

        kwargs = (
            {}
            if max_episode_steps is None
            else {"max_episode_steps": max_episode_steps}
        )
        env = LBForagingEnv("Foraging-5x5-2p-1f-v3", seed=0, **kwargs)
        td = env.reset()
        # Put both agents beside the last food item so LOAD deterministically
        # completes the task on the final step, even when a time limit coincides.
        base_env = env._env.unwrapped
        base_env.field.fill(0)
        base_env.field[2, 2] = 1
        for player, position in zip(base_env.players, [(2, 1), (2, 3)]):
            player.position = position
        base_env._gen_valid_moves()

        horizon = 50 if max_episode_steps is None else max_episode_steps
        for step in range(horizon):
            action = (
                Action.LOAD if collect_food and step == horizon - 1 else Action.NONE
            )
            td["agents", "action"] = torch.full((env.n_agents,), action.value)
            td = env.step(td)["next"]
            assert td["done"].item() == (step == horizon - 1)
        assert td["terminated"].item() == collect_food
        assert td["truncated"].item() == (
            not collect_food or max_episode_steps is not None
        )
        if collect_food:
            assert td["agents", "reward"].sum() > 0
        env.close()

    def test_collector(self):
        env = LBForagingEnv("Foraging-8x8-2p-3f-v3", seed=0, categorical_actions=False)
        in_feats = env.observation_spec["agents", "observation"].shape[-1]
        out_feats = env.full_action_spec[env.action_key].shape[-1]

        module = TensorDictModule(
            nn.Linear(in_feats, out_feats),
            in_keys=[("agents", "observation")],
            out_keys=[("agents", "logits")],
        )
        prob = ProbabilisticTensorDictModule(
            in_keys={"logits": ("agents", "logits")},
            out_keys=[("agents", "action")],
            distribution_class=torch.distributions.OneHotCategorical,
        )
        actor = TensorDictSequential(module, prob)

        collector = Collector(env, policy=actor, frames_per_batch=20, total_frames=40)
        for _ in collector:
            break
        collector.shutdown()


@pytest.mark.skipif(not _has_meltingpot, reason="Meltingpot not found")
class TestMeltingpot:
    @pytest.mark.parametrize("substrate", MeltingpotWrapper.available_envs)
    def test_all_envs(self, substrate):
        env = MeltingpotEnv(substrate=substrate)
        check_env_specs(env)

    def test_passing_config(self, substrate="commons_harvest__open"):
        from meltingpot import substrate as mp_substrate

        substrate_config = mp_substrate.get_config(substrate)
        env_torchrl = MeltingpotEnv(substrate_config)
        env_torchrl.rollout(max_steps=5)

    def test_wrapper(self, substrate="commons_harvest__open"):
        from meltingpot import substrate as mp_substrate

        substrate_config = mp_substrate.get_config(substrate)
        mp_env = mp_substrate.build_from_config(
            substrate_config, roles=substrate_config.default_player_roles
        )
        env_torchrl = MeltingpotWrapper(env=mp_env)
        env_torchrl.rollout(max_steps=5)

    @pytest.mark.parametrize("max_steps", [1, 5])
    def test_max_steps(self, max_steps):
        env = MeltingpotEnv(substrate="commons_harvest__open", max_steps=max_steps)
        td = env.rollout(max_steps=100, break_when_any_done=True)
        assert td.batch_size[0] == max_steps

    @pytest.mark.parametrize("categorical_actions", [True, False])
    def test_categorical_actions(self, categorical_actions):
        env = MeltingpotEnv(
            substrate="commons_harvest__open", categorical_actions=categorical_actions
        )
        check_env_specs(env)

    @pytest.mark.parametrize("rollout_steps", [1, 3])
    def test_render(self, rollout_steps):
        env = MeltingpotEnv(substrate="commons_harvest__open")
        td = env.rollout(2)
        rollout_penultimate_image = td[-1].get("RGB")
        rollout_last_image = td[-1].get(("next", "RGB"))
        image_from_env = env.get_rgb_image()
        assert torch.equal(rollout_last_image, image_from_env)
        assert not torch.equal(rollout_penultimate_image, image_from_env)
