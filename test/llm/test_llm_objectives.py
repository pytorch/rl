# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import importlib.util
import multiprocessing as mp
import warnings

import numpy as np
import pytest
import tensordict
import torch
from tensordict import lazy_stack, MetaData, TensorDict
from tensordict.nn import TensorDictModule
from torchrl.data import History, LazyStackStorage, ReplayBuffer
from torchrl.data.llm.history import _CHAT_TEMPLATES
from torchrl.envs.llm.transforms.kl import RetrieveLogProb
from torchrl.modules.llm import TransformersWrapper, vLLMWrapper
from torchrl.modules.llm.policies.common import ChatHistory, Masks, Text, Tokens
from torchrl.objectives.llm import (
    reward_model_loss,
    RewardModelLoss,
    RewardModelLossOutput,
)
from torchrl.objectives.llm.distillation import (
    _distillation_loss,
    DistillationLoss,
    DistillationLossOutput,
    k3_kl_token_estimate,
)
from torchrl.objectives.llm.grpo import (
    CISPOLoss,
    DAPO,
    GRPOLoss,
    GRPOLossOutput,
    GSPOLoss,
    GSPOLossOutput,
    MCAdvantage,
    MCAdvantageSelector,
    RayMCAdvantage,
)
from torchrl.objectives.llm.sft import SFTLoss

_has_transformers = importlib.util.find_spec("transformers") is not None
_has_vllm = importlib.util.find_spec("vllm") is not None
_has_ray = importlib.util.find_spec("ray") is not None
prompts = [
    "Lorem ipsum dolor sit amet,",
    "consectetur adipiscing elit,",
    "sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.",
    "Ut enim ad minim veniam, quis nostrud exercitation",
    "ullamco laboris nisi ut aliquip ex ea commodo consequat.",
    "Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore",
    "eu fugiat nulla pariatur.",
]


class _NormalWithNonfiniteEntropy(torch.distributions.Normal):
    def entropy(self):
        return torch.full_like(self.loc, float("nan"))


@pytest.fixture(autouse=True, scope="module")
def set_list_to_stack():
    with tensordict.set_list_to_stack(True):
        yield


def _make_group_traj(group_id, rewards, group_key="group_id"):
    n_steps = len(rewards)
    return TensorDict(
        {
            group_key: torch.full((n_steps,), group_id),
            ("next", "reward"): torch.tensor(rewards).reshape(n_steps, 1),
            ("next", "done"): torch.tensor([False] * (n_steps - 1) + [True]).reshape(
                n_steps, 1
            ),
        },
        batch_size=[n_steps],
    )


def _mc_advantage_shared_worker(advantage, group_id, rewards, queue):
    out = advantage.inv(_make_group_traj(group_id, rewards))
    if out is None:
        queue.put(None)
    else:
        queue.put(out["advantage"].squeeze(-1).tolist())


class TestMCAdvantage:
    @pytest.mark.parametrize("ndim", [1, 2])
    def test_mc_advantage(self, ndim):
        # make trajectories
        def make_silly_trajectory(n_steps=None):
            while True:
                if n_steps is None:
                    n_steps = torch.randint(low=2, high=100, size=(1,)).item()
                tds = []
                for _ in range(n_steps):
                    n_tokens = torch.randint(low=1, high=100, size=(1,)).item()
                    rewards = [torch.randn(n_tokens, 1)]
                    prompt = np.random.choice(prompts)
                    td = TensorDict(
                        query=prompt,  # MCAdvantage expects "query" key, not "text"
                        next=TensorDict(
                            reward=rewards, done=torch.zeros(1, dtype=torch.bool)
                        ),
                    )
                    tds.append(td)
                tds[-1]["next", "done"] = torch.ones(1, dtype=torch.bool)
                yield lazy_stack(tds)

        rb = ReplayBuffer(storage=LazyStackStorage(100))
        rb.append_transform(MCAdvantage(grpo_size=4))
        if ndim == 1:
            gen = make_silly_trajectory()
            for _ in range(100):
                trajectory = next(gen)
                rb.extend(trajectory)
            assert len(rb)
            s = rb.sample(1)
            assert "advantage" in s.keys()
        else:
            gen = make_silly_trajectory(n_steps=5)
            for _ in range(100):
                trajectory = lazy_stack([next(gen) for _ in range(3)])
                trajectory = trajectory.view(-1)
                rb.extend(trajectory)
            assert len(rb)
            s = rb.sample(1)
            assert "advantage" in s.keys()

    @pytest.mark.parametrize("agg", ["sum", "max", "mean"])
    def test_mc_advantage_trajectory_return(self, agg):
        # trajectory-level semantics: returns normalized across the group,
        # advantage broadcast to every step of each trajectory
        adv_t = MCAdvantage(grpo_size=3, prompt_key="group_id", trajectory_return=agg)
        trajs = [
            _make_group_traj(0, [0.0, 0.0]),
            _make_group_traj(0, [0.0, 1.0, 1.0]),
            _make_group_traj(0, [1.0, 0.0]),
        ]
        assert adv_t.inv(trajs[0]) is None
        assert adv_t.inv(trajs[1]) is None
        out = adv_t.inv(trajs[2])
        reduce = {"sum": torch.sum, "max": torch.max, "mean": torch.mean}[agg]
        returns = torch.stack([reduce(traj["next", "reward"]) for traj in trajs])
        expected = (returns - returns.mean()) / returns.std().clamp_min(1e-6)
        assert out["advantage"].shape == out["next", "reward"].shape
        for chunk, exp in zip(out["advantage"].squeeze(-1).split([2, 3, 2]), expected):
            torch.testing.assert_close(chunk, exp.expand_as(chunk))

    @pytest.mark.parametrize("trajectory_return", [None, "sum"])
    def test_mc_advantage_uniform_fractional_rewards(self, trajectory_return):
        # A group where every reward is the same fraction carries no learning
        # signal. Its float32 mean is not exactly 0.7, and the rounding residue
        # divided by the clamped std used to give every sample an advantage of
        # about 0.06 (regression test).
        adv_t = MCAdvantage(
            grpo_size=8, prompt_key="group_id", trajectory_return=trajectory_return
        )
        for _ in range(7):
            assert adv_t.inv(_make_group_traj(0, [0.7, 0.7])) is None
        out = adv_t.inv(_make_group_traj(0, [0.7, 0.7]))
        assert out is not None
        assert (out["advantage"] == 0).all()

    def test_mc_advantage_same_length_trajectories(self):
        # Same-length trajectories concatenate into a regular TensorDict, whose
        # rewards must be read as a regular tensor. get(as_nested_tensor=True)
        # warns there with tensordict 0.15 and returns a nested tensor from
        # 0.17 on, which leaves a nested advantage in a regular TensorDict.
        adv_t = MCAdvantage(grpo_size=2, prompt_key="group_id")
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            assert adv_t.inv(_make_group_traj(0, [0.0, 1.0])) is None
            out = adv_t.inv(_make_group_traj(0, [1.0, 1.0]))
        rewards = torch.tensor([0.0, 1.0, 1.0, 1.0])
        expected = (rewards - rewards.mean()) / rewards.std()
        assert not out["advantage"].is_nested
        torch.testing.assert_close(out["advantage"].squeeze(-1), expected)
        # the group can be sliced, as a replay buffer does
        torch.testing.assert_close(out[:2]["advantage"].squeeze(-1), expected[:2])

    def test_mc_advantage_string_prompt_survives_contiguous(self):
        # String prompts are stored as NonTensorData in lazy-stacked
        # trajectories. TensorDict.contiguous() can silently turn those stacks
        # into empty TensorDicts, so the group id must be read from the lazy
        # input rather than the materialized trajectory (regression test).
        from tensordict import NonTensorData

        def traj(prompt, reward, n_steps=2, n_tokens=4):
            # tokens are uniform within a trajectory (contiguous() succeeds on
            # the single trajectory) but ragged across trajectories, like real
            # variable-length generations
            steps = [
                TensorDict(
                    {
                        "query": NonTensorData(prompt),
                        "tokens": torch.zeros(n_tokens, dtype=torch.long),
                        ("next", "reward"): torch.tensor([reward]),
                        ("next", "done"): torch.tensor([i == n_steps - 1]),
                    }
                )
                for i in range(n_steps)
            ]
            return lazy_stack(steps)

        adv_t = MCAdvantage(grpo_size=2, prompt_key="query")
        # uniform tensor shapes within a trajectory: contiguous() succeeds
        assert traj("p", 0.0).contiguous() is not None
        assert adv_t.inv(traj("prompt-a", 0.0, n_steps=2, n_tokens=4)) is None
        out = adv_t.inv(traj("prompt-a", 1.0, n_steps=3, n_tokens=6))
        assert out is not None
        assert "advantage" in out.keys()
        # the stored trajectories keep their prompt strings intact
        assert out[0]["query"] in ("prompt-a",)

    @pytest.mark.parametrize("group_key", ["group_id", ("meta", "group_id")])
    def test_mc_advantage_tensor_group_key(self, group_key):
        # tensor group identifiers (under a flat or nested key) are grouped by
        # value; interleaved groups complete independently
        adv_t = MCAdvantage(grpo_size=2, prompt_key=group_key, trajectory_return="sum")
        assert adv_t.inv(_make_group_traj(0, [1.0, 0.0], group_key=group_key)) is None
        assert adv_t.inv(_make_group_traj(1, [0.0, 0.0], group_key=group_key)) is None
        out0 = adv_t.inv(_make_group_traj(0, [0.0, 0.0], group_key=group_key))
        assert out0 is not None
        assert (out0[group_key] == 0).all()
        out1 = adv_t.inv(_make_group_traj(1, [0.0, 1.0], group_key=group_key))
        assert out1 is not None
        assert (out1[group_key] == 1).all()

    def test_mc_advantage_dynamic_sampling(self):
        adv_t = MCAdvantage(
            grpo_size=2,
            prompt_key="group_id",
            trajectory_return="sum",
            keep_return_bounds=(0.1, 0.9),
        )
        # all-failed group: dropped
        assert adv_t.inv(_make_group_traj(0, [0.0])) is None
        assert adv_t.inv(_make_group_traj(0, [0.0])) is None
        # all-succeeded group: dropped
        assert adv_t.inv(_make_group_traj(1, [1.0])) is None
        assert adv_t.inv(_make_group_traj(1, [1.0])) is None
        # mixed group: kept
        assert adv_t.inv(_make_group_traj(2, [0.0])) is None
        out = adv_t.inv(_make_group_traj(2, [1.0]))
        assert out is not None
        # processed groups (kept or dropped) do not linger in memory
        assert not adv_t.queues
        assert adv_t.completed_trajectories == 6
        assert adv_t.completed_decisions == 6
        assert adv_t.successful_trajectories == 3
        assert adv_t.trajectory_return_sum == 3.0
        assert adv_t.trajectory_return_max == 1.0
        assert adv_t.completed_groups == 3
        assert adv_t.written_groups == 1
        assert adv_t.dropped_groups == 2
        assert adv_t.queued_groups == 0
        assert adv_t.queued_trajectories == 0
        assert adv_t.max_queued_trajectories_per_group == 0
        adv_t.reset_stats()
        assert adv_t.completed_groups == 0
        assert adv_t.written_groups == 0
        assert adv_t.dropped_groups == 0
        assert adv_t.rescued_groups == 0
        assert adv_t.selected_trajectories == 0
        assert adv_t.unselected_trajectories == 0
        assert adv_t.completed_trajectories == 0
        assert adv_t.completed_decisions == 0

    def test_mc_advantage_clear_queues_preserves_stats(self):
        adv_t = MCAdvantage(
            grpo_size=2,
            prompt_key="group_id",
            trajectory_return="sum",
        )
        assert adv_t.inv(_make_group_traj(0, [1.0])) is None
        assert adv_t.queued_groups == 1
        assert adv_t.queued_trajectories == 1
        assert adv_t.completed_trajectories == 1
        stats = adv_t.get_stats()
        assert stats["queued_groups"] == 1
        assert stats["queued_trajectories"] == 1
        assert stats["completed_trajectories"] == 1
        adv_t.clear_queues()
        assert adv_t.queued_groups == 0
        assert adv_t.queued_trajectories == 0
        assert adv_t.completed_trajectories == 1

    def test_mc_advantage_candidate_selection_rescues_dynamic_sampling_group(self):
        selector = MCAdvantageSelector()
        assert selector.select(
            TensorDict({"return": torch.tensor([0.0, 0.0, 0.0, 1.0])}, [4]),
            group_size=2,
            keep_return_bounds=(0.1, 0.9),
        ) == [0, 3]
        adv_t = MCAdvantage(
            grpo_size=2,
            prompt_key="group_id",
            trajectory_return="sum",
            keep_return_bounds=(0.1, 0.9),
            candidate_group_size=4,
            candidate_selector=selector,
        )
        for _ in range(3):
            assert adv_t.inv(_make_group_traj(0, [0.0])) is None
        out = adv_t.inv(_make_group_traj(0, [1.0]))
        assert out is not None
        assert out.shape == (2,)
        assert out["advantage"].shape == out["next", "reward"].shape
        assert adv_t.completed_groups == 1
        assert adv_t.written_groups == 1
        assert adv_t.dropped_groups == 0
        assert adv_t.rescued_groups == 1
        assert adv_t.selected_trajectories == 2
        assert adv_t.unselected_trajectories == 2

    def test_mc_advantage_candidate_selector_reads_tensordict(self):
        class ScoreSelector(MCAdvantageSelector):
            def __init__(self):
                super().__init__(in_keys=[("trajectories", "selector_score")])

            def select(self, candidates, *, group_size, keep_return_bounds=None):
                trajectories = candidates.select(*self.in_keys, strict=True).get(
                    "trajectories"
                )
                scores = torch.stack(
                    [
                        trajectory.get("selector_score")[0]
                        for trajectory in trajectories.unbind(0)
                    ]
                )
                return scores.topk(group_size).indices.tolist()

        def make_scored_traj(score, rewards):
            traj = _make_group_traj(0, rewards)
            traj.set("selector_score", torch.full((len(rewards),), float(score)))
            return traj

        adv_t = MCAdvantage(
            grpo_size=2,
            prompt_key="group_id",
            trajectory_return="sum",
            candidate_group_size=3,
            candidate_selection_min_size=3,
            candidate_selector=ScoreSelector(),
        )
        assert adv_t.inv(make_scored_traj(0, [0.0])) is None
        assert adv_t.inv(make_scored_traj(2, [1.0])) is None
        out = adv_t.inv(make_scored_traj(1, [0.0]))
        assert out is not None
        assert out["selector_score"].tolist() == [2.0, 1.0]

    def test_mc_advantage_candidate_selection_writes_as_soon_as_useful(self):
        adv_t = MCAdvantage(
            grpo_size=2,
            prompt_key="group_id",
            trajectory_return="sum",
            keep_return_bounds=(0.1, 0.9),
            candidate_group_size=4,
        )
        assert adv_t.inv(_make_group_traj(0, [0.0])) is None
        out = adv_t.inv(_make_group_traj(0, [1.0]))
        assert out is not None
        assert out.shape == (2,)
        assert adv_t.completed_groups == 1
        assert adv_t.written_groups == 1
        assert adv_t.dropped_groups == 0
        assert adv_t.queued_groups == 0
        assert adv_t.selected_trajectories == 2
        assert adv_t.unselected_trajectories == 0

    def test_mc_advantage_candidate_selection_rescues_before_max_candidates(self):
        adv_t = MCAdvantage(
            grpo_size=2,
            prompt_key="group_id",
            trajectory_return="sum",
            keep_return_bounds=(0.1, 0.9),
            candidate_group_size=4,
        )
        assert adv_t.inv(_make_group_traj(0, [0.0])) is None
        assert adv_t.inv(_make_group_traj(0, [0.0])) is None
        out = adv_t.inv(_make_group_traj(0, [1.0]))
        assert out is not None
        assert out.shape == (2,)
        assert adv_t.completed_groups == 1
        assert adv_t.written_groups == 1
        assert adv_t.rescued_groups == 1
        assert adv_t.selected_trajectories == 2
        assert adv_t.unselected_trajectories == 1

    def test_mc_advantage_candidate_selection_drops_without_valid_subset(self):
        adv_t = MCAdvantage(
            grpo_size=2,
            prompt_key="group_id",
            trajectory_return="sum",
            keep_return_bounds=(0.1, 0.9),
            candidate_group_size=4,
        )
        assert adv_t.inv(_make_group_traj(0, [0.0])) is None
        assert adv_t.inv(_make_group_traj(0, [0.0])) is None
        assert adv_t.completed_groups == 0
        assert adv_t.queued_trajectories == 2
        assert adv_t.inv(_make_group_traj(0, [0.0])) is None
        assert adv_t.completed_groups == 0
        assert adv_t.queued_trajectories == 3
        assert adv_t.inv(_make_group_traj(0, [0.0])) is None
        assert adv_t.completed_groups == 1
        assert adv_t.written_groups == 0
        assert adv_t.dropped_groups == 1

    def test_mc_advantage_trajectory_return_rb(self):
        # write path through a replay buffer: complete mixed groups are written,
        # degenerate groups are filtered out
        rb = ReplayBuffer(storage=LazyStackStorage(100))
        rb.append_transform(
            MCAdvantage(
                grpo_size=2,
                prompt_key="group_id",
                trajectory_return="sum",
                keep_return_bounds=(0.1, 0.9),
            )
        )
        rb.extend(_make_group_traj(0, [0.0, 0.0]))
        assert len(rb) == 0
        rb.extend(_make_group_traj(0, [0.0, 1.0]))
        assert len(rb) == 4
        rb.extend(_make_group_traj(1, [0.0, 0.0]))
        rb.extend(_make_group_traj(1, [0.0, 0.0]))
        assert len(rb) == 4
        sample = rb.sample(4)
        assert "advantage" in sample.keys()

    def test_mc_advantage_multi_done_flat_batch(self):
        # a single inv call carrying several concatenated trajectories (the
        # layout a collector yields with trajs_per_batch + traj_format="cat") is
        # split on the done flags and processed per trajectory
        adv_t = MCAdvantage(grpo_size=2, prompt_key="group_id", trajectory_return="sum")
        flat = torch.cat(
            [
                _make_group_traj(0, [1.0, 0.0]),
                _make_group_traj(0, [0.0, 0.0, 0.0]),
                _make_group_traj(1, [0.0]),
            ],
            0,
        )
        out = adv_t.inv(flat)
        # group 0 completed (both trajectories come out), group 1 stays queued
        assert out.shape == (5,)
        returns = torch.tensor([1.0, 0.0])
        expected = (returns - returns.mean()) / returns.std().clamp_min(1e-6)
        torch.testing.assert_close(
            out["advantage"].squeeze(-1),
            torch.cat([expected[0].expand(2), expected[1].expand(3)]),
        )
        assert sum(len(q) for q in adv_t.queues.values()) == 1
        assert adv_t.max_queued_trajectories_per_group == 1

    def test_mc_advantage_mixed_lazy_plain_trajectories_return_plain_tensordict(self):
        # Collector/replay paths can hand MCAdvantage a mix of lazy/view
        # trajectories and plain TensorDicts. MCAdvantage should normalize its
        # queued trajectories and return a consistent concrete TensorDict.
        adv_t = MCAdvantage(grpo_size=2, prompt_key="group_id", trajectory_return="sum")
        assert adv_t.inv(_make_group_traj(0, [1.0])) is None
        lazy_traj = lazy_stack([_make_group_traj(1, [0.0])], 0).unbind(0)[0]
        assert adv_t.inv(lazy_traj) is None
        assert isinstance(adv_t._queue_list(0)[0], TensorDict)
        assert isinstance(adv_t._queue_list(1)[0], TensorDict)

        flat = torch.cat(
            [
                _make_group_traj(0, [0.0]),
                _make_group_traj(1, [1.0]),
            ],
            0,
        )
        out = adv_t.inv(flat)

        assert isinstance(out, TensorDict)
        assert out.shape == (4,)
        assert out["advantage"].shape == out["next", "reward"].shape
        assert adv_t.queued_groups == 0
        assert adv_t.max_queued_trajectories_per_group == 0

    def test_mc_advantage_share_memory(self):
        adv_t = MCAdvantage(grpo_size=2, prompt_key="group_id", trajectory_return="sum")
        assert not adv_t.is_shared
        assert adv_t.inv(_make_group_traj(0, [0.0])) is None
        adv_t.share_memory_()
        assert adv_t.is_shared
        assert adv_t.queued_groups == 1
        assert adv_t.queued_trajectories == 1
        out = adv_t.inv(_make_group_traj(0, [1.0]))
        assert out is not None
        assert adv_t.queued_groups == 0
        assert adv_t.completed_groups == 1
        assert adv_t.written_groups == 1
        adv_t.reset_stats()
        assert adv_t.completed_groups == 0
        assert adv_t.written_groups == 0
        assert adv_t.inv(_make_group_traj(1, [0.0])) is None
        assert adv_t.queued_groups == 1
        adv_t.queues.clear()
        assert adv_t.queued_groups == 0

    def test_mc_advantage_local_queues(self, monkeypatch):
        monkeypatch.setenv("TORCHRL_MC_ADVANTAGE_LOCAL_QUEUES", "1")
        adv_t = MCAdvantage(grpo_size=2, prompt_key="group_id", trajectory_return="sum")
        assert adv_t.share_memory_() is adv_t
        assert not adv_t.is_shared

    def test_mc_advantage_share_memory_multiprocessing(self):
        start_method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        ctx = mp.get_context(start_method)
        adv_t = MCAdvantage(
            grpo_size=2, prompt_key="group_id", trajectory_return="sum"
        ).share_memory_()
        queue = ctx.Queue()
        processes = [
            ctx.Process(
                target=_mc_advantage_shared_worker,
                args=(adv_t, 0, [0.0], queue),
            ),
            ctx.Process(
                target=_mc_advantage_shared_worker,
                args=(adv_t, 0, [1.0], queue),
            ),
        ]
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=20)
        for process in processes:
            assert process.exitcode == 0
        results = [queue.get(timeout=5) for _ in processes]
        assert sum(result is None for result in results) == 1
        advantage = next(result for result in results if result is not None)
        torch.testing.assert_close(
            torch.tensor(advantage).abs(),
            torch.full((2,), 2.0**-0.5),
        )
        assert adv_t.queued_groups == 0
        assert adv_t.completed_groups == 1
        assert adv_t.written_groups == 1
        assert adv_t.completed_trajectories == 2

    @pytest.mark.skipif(not _has_ray, reason="ray library required")
    def test_ray_mc_advantage(self):
        ray = pytest.importorskip("ray")
        was_initialized = ray.is_initialized()
        adv_t = RayMCAdvantage(
            grpo_size=2,
            prompt_key="group_id",
            trajectory_return="sum",
            ray_init_config={
                "ignore_reinit_error": True,
                "include_dashboard": False,
                "num_cpus": 1,
            },
            remote_config={"num_cpus": 0},
        )
        try:
            assert adv_t.is_shared
            assert adv_t.inv(_make_group_traj(0, [0.0])) is None
            out = adv_t.inv(_make_group_traj(0, [1.0]))
            assert out is not None
            assert adv_t.queued_groups == 0
            assert adv_t.completed_groups == 1
            assert adv_t.written_groups == 1
            adv_t.reset_stats()
            assert adv_t.completed_groups == 0
            assert adv_t.inv(_make_group_traj(1, [0.0])) is None
            assert adv_t.queued_groups == 1
            adv_t.queues.clear()
            assert adv_t.queued_groups == 0
        finally:
            adv_t.close()
            if not was_initialized:
                ray.shutdown()

    def test_mc_advantage_validation(self):
        with pytest.raises(ValueError, match="trajectory_return must be one of"):
            MCAdvantage(grpo_size=2, trajectory_return="prod")
        with pytest.raises(ValueError, match="dynamic sampling"):
            MCAdvantage(grpo_size=2, keep_return_bounds=(0.1, 0.9))
        with pytest.raises(ValueError, match="increasing"):
            MCAdvantage(
                grpo_size=2, trajectory_return="sum", keep_return_bounds=(0.9, 0.1)
            )
        # group-relative normalization over a single trajectory would silently
        # produce NaN advantages (std of one element)
        with pytest.raises(ValueError, match="grpo_size >= 2"):
            MCAdvantage(grpo_size=1, trajectory_return="sum")
        with pytest.raises(ValueError, match="candidate_group_size"):
            MCAdvantage(grpo_size=2, trajectory_return="sum", candidate_group_size=1)
        with pytest.raises(ValueError, match="candidate_group_size > grpo_size"):
            MCAdvantage(grpo_size=2, candidate_group_size=4)
        with pytest.raises(ValueError, match="candidate_selection_min_size"):
            MCAdvantage(
                grpo_size=2,
                trajectory_return="sum",
                candidate_group_size=4,
                candidate_selection_min_size=1,
            )
        with pytest.raises(ValueError, match="candidate_selection_min_size"):
            MCAdvantage(
                grpo_size=2,
                trajectory_return="sum",
                candidate_group_size=4,
                candidate_selection_min_size=5,
            )
        with pytest.raises(ValueError, match="strategy must be one of"):
            MCAdvantageSelector("unknown")


# Mock infrastructure moved to conftest.py


def _mock_data_grpo(vocab_size: int, device: torch.device | str = "cpu") -> TensorDict:
    from transformers import AutoTokenizer

    device = torch.device(device)

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    prompt = History(
        role=["system", "user"],
        content=["You are a useful assistant.", "What is 2+2?"],
        batch_size=(2,),
        device=device,
    )
    response = History(
        role=["assistant"],
        content=["2 + 2 = 4."],
        batch_size=(1,),
        device=device,
    )
    full_history = prompt.extend(response, inplace=False)
    history = ChatHistory(
        prompt=prompt,
        response=response,
        full=full_history,
        device=device,
    )
    batch_size = 1

    # Expand history to match batch size before getting tokens
    history = history.expand((batch_size,))
    next_history = ChatHistory(
        prompt=full_history,
        device=device,
    )
    next_history = next_history.expand((batch_size,))

    # Now get tokens from the expanded history objects
    tokens_full = history.to_tokens(tokenizer)
    next_tokens = next_history.to_tokens(tokenizer)

    # Get the actual sequence length from the tokens
    # tokens_full has structure with "full" key containing the actual tokens
    # We need to get the padded version to know the actual length
    tokens_input_ids = tokens_full.get(
        "full", as_padded_tensor=True, padding_side="left", padding_value=0
    )
    seq_len = tokens_input_ids.shape[-1]

    # Create tensors with proper shapes
    reward = torch.randn(batch_size, seq_len, 1, device=device)
    done = torch.zeros(batch_size, seq_len, 1, dtype=torch.bool, device=device)
    advantage = torch.randn(batch_size, seq_len, 1, device=device)
    log_probs = torch.randn_like(tokens_full, dtype=torch.float32, device=device)

    # Create attention mask (all ones for non-padded tokens)
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)

    # Import Masks to create proper mask structure
    masks = Masks(
        all_attention_mask=attention_mask,
        all_assistant_mask=None,  # Will be computed by the wrapper
        padded=MetaData(True),
        device=device,
    )

    data = TensorDict(
        {
            "advantage": advantage,
            "history": history,
            "tokens": tokens_full % vocab_size,
            "masks": masks,
            "next": {
                "history": next_history,
                "tokens": next_tokens % vocab_size,
                "reward": reward,
                "done": done,
            },
            "log_probs": log_probs,
        },
        batch_size=(batch_size,),
    )
    return data


class _FixedLogProbDistribution:
    def __init__(self, log_prob, mask):
        self.log_prob_value = log_prob
        self.mask = mask

    def log_prob(self, value):
        return self.log_prob_value


class _FixedLogProbPolicy(torch.nn.Module):
    in_keys = ()

    def get_dist(self, tensordict, **kwargs):
        return _FixedLogProbDistribution(
            tensordict["current_log_prob"], tensordict["mask"]
        )


def _policy_loss_data(current_log_prob, sample_log_prob, advantage):
    current_log_prob = torch.tensor([current_log_prob], dtype=torch.float32)
    sample_log_prob = torch.tensor([sample_log_prob], dtype=torch.float32)
    advantage = torch.tensor([advantage], dtype=torch.float32).unsqueeze(-1)
    return TensorDict(
        {
            "current_log_prob": current_log_prob,
            "mask": torch.ones_like(current_log_prob, dtype=torch.bool),
            ("tokens", "full"): torch.zeros_like(current_log_prob, dtype=torch.long),
            ("log_probs", "full"): sample_log_prob,
            "advantage": advantage,
        },
        batch_size=[1],
    )


def _gspo_loss_data(seq_log_ratio, advantage, seed=0):
    # Three rows with different padding; each row's mean log-ratio is seq_log_ratio[i].
    generator = torch.Generator().manual_seed(seed)
    mask = torch.tensor(
        [[False, True, True, True, True], [False, False, True, True, True], [True] * 5]
    )
    sample_log_prob = -torch.rand(3, 5, generator=generator) - 0.5
    noise = torch.where(mask, 0.3 * torch.randn(3, 5, generator=generator), 0.0)
    noise = torch.where(
        mask, noise - noise.sum(-1, keepdim=True) / mask.sum(-1, keepdim=True), 0.0
    )
    current_log_prob = (
        sample_log_prob + torch.tensor(seq_log_ratio).unsqueeze(-1) + noise
    )
    advantage = torch.tensor(advantage).view(3, 1, 1).expand(3, 5, 1).clone()
    data = TensorDict(
        {
            "current_log_prob": current_log_prob.requires_grad_(True),
            "mask": mask,
            ("tokens", "full"): torch.zeros(3, 5, dtype=torch.long),
            ("log_probs", "full"): torch.where(mask, sample_log_prob, 0.0),
            "advantage": advantage,
        },
        batch_size=[3],
    )
    return data, sample_log_prob


def _gspo_reference_loss(current_log_prob, sample_log_prob, mask, advantage, eps):
    # Sequence-level GSPO objective from the paper, written directly.
    eps_low, eps_high = eps
    log_ratio = torch.where(mask, current_log_prob - sample_log_prob, 0.0)
    ratio = (log_ratio.sum(-1) / mask.sum(-1)).exp()
    clipped = ratio.clamp(1 - eps_low, 1 + eps_high)
    return -torch.minimum(ratio * advantage, clipped * advantage).mean()


class TestLosses:
    @pytest.mark.parametrize("reduction", [None, "mean", "sum", "none"])
    @pytest.mark.parametrize("padding", [0, 2])
    def test_grpo_token_mean_reduction(self, reduction, padding):
        """Token reduction respects the requested loss and gradient scaling."""
        data = _policy_loss_data(
            current_log_prob=[-1.0] * (2 + padding),
            sample_log_prob=[-1.0] * (2 + padding),
            advantage=[1.0, 3.0] + [99.0] * padding,
        )
        data["mask"][..., 2:] = False
        current_log_prob = data["current_log_prob"].requires_grad_()
        loss_fn = GRPOLoss(
            _FixedLogProbPolicy(),
            reduction=reduction,
            entropy_bonus=False,
        )

        loss = loss_fn(data).loss_objective
        (gradient,) = torch.autograd.grad(loss.sum(), current_log_prob)

        # Ratios are one, so each valid token contributes -advantage to both
        # the loss and its derivative with respect to current log-probability.
        expected_gradient = current_log_prob.new_tensor(
            [[-1.0, -3.0] + [0.0] * padding]
        )
        if reduction == "none":
            expected_loss = expected_gradient.unsqueeze(-1)
        elif reduction == "sum":
            expected_loss = current_log_prob.new_tensor(-4.0)
        else:
            expected_loss = current_log_prob.new_tensor(-2.0)
            expected_gradient = expected_gradient / 2

        torch.testing.assert_close(loss, expected_loss)
        torch.testing.assert_close(gradient, expected_gradient)

    def test_grpo_entropy_mc_when_analytic_is_nonfinite(self):
        loss_fn = GRPOLoss(actor_network=None)
        loc = torch.zeros(3, 4)
        dist = _NormalWithNonfiniteEntropy(loc, torch.ones_like(loc))

        entropy = loss_fn._get_entropy(dist, adv_shape=loc.shape)

        assert torch.isfinite(entropy).all()
        assert entropy.shape == (3, 4, 1)

    def test_grpo_token_mean_expands_token_mask(self):
        """Test token_mean aggregation with per-token values and masks."""
        loss_fn = GRPOLoss(actor_network=None, aggregation="token_mean")
        value = torch.arange(6, dtype=torch.float32).view(2, 3, 1)
        mask = torch.tensor(
            [[True, False, True], [False, True, True]], dtype=torch.bool
        )

        result = loss_fn._aggregate_loss_value(value, mask)

        expected_mask = mask.unsqueeze(-1).expand_as(value)
        expected = value[expected_mask].mean()
        torch.testing.assert_close(result, expected)

    def test_grpo(self, mock_transformer_model):
        """Test GRPO loss computation with mock models."""
        vocab_size = 1024
        device = torch.device("cpu")
        # Create mock model and wrap it
        model = mock_transformer_model(vocab_size=vocab_size, device=device)
        actor_network = TransformersWrapper(
            model,
            generate=False,
            pad_output=True,
            input_mode="history",
        )

        # Create loss module
        loss_fn = GRPOLoss(actor_network, clip_epsilon=0.2)

        # Create fake data
        data = _mock_data_grpo(vocab_size=vocab_size, device=device)

        # Compute loss
        loss_vals = loss_fn(data)

        # Assertions: Check output type and structure

        assert isinstance(
            loss_vals, GRPOLossOutput
        ), f"Expected GRPOLossOutput, got {type(loss_vals)}"

        # Check that all expected keys are present
        assert hasattr(loss_vals, "loss_objective"), "Missing loss_objective"
        assert hasattr(loss_vals, "clip_fraction"), "Missing clip_fraction"
        assert hasattr(loss_vals, "kl_approx"), "Missing kl_approx"
        assert hasattr(loss_vals, "ESS"), "Missing ESS"
        assert hasattr(loss_vals, "entropy"), "Missing entropy"
        assert hasattr(loss_vals, "loss_entropy"), "Missing loss_entropy"

        # Check tensor shapes (all losses should be scalars after reduction)
        assert (
            loss_vals.loss_objective.shape == ()
        ), f"loss_objective should be scalar, got {loss_vals.loss_objective.shape}"
        assert (
            loss_vals.clip_fraction.shape == ()
        ), f"clip_fraction should be scalar, got {loss_vals.clip_fraction.shape}"
        assert (
            loss_vals.kl_approx.shape == ()
        ), f"kl_approx should be scalar, got {loss_vals.kl_approx.shape}"
        assert (
            loss_vals.ESS.shape == ()
        ), f"ESS should be scalar, got {loss_vals.ESS.shape}"

        # Check that losses are finite
        assert torch.isfinite(loss_vals.loss_objective), "loss_objective is not finite"
        assert torch.isfinite(loss_vals.ESS), "ESS is not finite"

        # Check that clip_fraction is in valid range [0, 1]
        assert (
            0 <= loss_vals.clip_fraction <= 1
        ), f"clip_fraction out of range: {loss_vals.clip_fraction}"

    def test_grpo_asymmetric_clipping(self):
        data = _policy_loss_data(
            current_log_prob=[torch.log(torch.tensor(1.25))],
            sample_log_prob=[0.0],
            advantage=[1.0],
        )
        loss = GRPOLoss(
            _FixedLogProbPolicy(),
            clip_epsilon=(0.20, 0.28),
            entropy_bonus=False,
        )(data)

        torch.testing.assert_close(loss.loss_objective, torch.tensor(-1.25))
        torch.testing.assert_close(loss.clip_fraction, torch.tensor(0.0))

    def test_kl_mask_threshold(self):
        data = _policy_loss_data(
            current_log_prob=[0.0, 1.0],
            sample_log_prob=[0.0, 0.0],
            advantage=[2.0, 10.0],
        )
        loss = GRPOLoss(
            _FixedLogProbPolicy(),
            clip_epsilon=(0.9, 2.0),
            kl_mask_threshold=0.125,
            entropy_bonus=False,
        )(data)

        torch.testing.assert_close(loss.loss_objective, torch.tensor(-2.0))

    def test_failure_missing_entries(self, mock_transformer_model):
        """Test that GRPO fails when required keys are missing but works without optional keys."""
        vocab_size = 1024
        device = torch.device("cpu")

        # Create mock model and wrap it
        model = mock_transformer_model(vocab_size=vocab_size, device=device)
        actor_network = TransformersWrapper(
            model,
            generate=False,
            pad_output=True,
            input_mode="history",
        )

        # Create loss module
        loss_fn = GRPOLoss(actor_network, clip_epsilon=0.2)

        # Create fake data
        data = _mock_data_grpo(vocab_size=vocab_size, device=device)

        # Test 1: Missing sample_log_prob (required) should fail
        data_missing_sample_log_prob = data.clone()
        data_missing_sample_log_prob.exclude(("log_probs", "full"), inplace=True)

        with pytest.raises(KeyError, match="Couldn't find the log-prob"):
            loss_fn(data_missing_sample_log_prob)

        # Test 2: Missing ref_log_probs (optional when kl_to_ref_coeff is None) should work
        data_missing_ref = data.clone()
        # Remove the ref_log_probs key if it exists
        if ("next", "ref_log_probs", "full") in data_missing_ref.keys(True):
            data_missing_ref.exclude(("next", "ref_log_probs", "full"), inplace=True)

        # Should work fine without ref_log_probs when kl_to_ref_coeff is None
        loss_vals = loss_fn(data_missing_ref)
        assert isinstance(loss_vals, GRPOLossOutput)
        assert torch.isfinite(loss_vals.loss_objective)

        # Test 3: Missing ref_log_probs when kl_to_ref_coeff is set should fail
        loss_fn_with_kl = GRPOLoss(actor_network, clip_epsilon=0.2, kl_to_ref_coeff=0.1)

        data_missing_ref_for_kl = data.clone()
        if ("next", "ref_log_probs", "full") in data_missing_ref_for_kl.keys(True):
            data_missing_ref_for_kl.exclude(
                ("next", "ref_log_probs", "full"), inplace=True
            )

        with pytest.raises(KeyError, match="Couldn't find the ref log-prob"):
            loss_fn_with_kl(data_missing_ref_for_kl)

    def test_cispo_clips_importance_weight(self):
        data = _policy_loss_data(
            current_log_prob=[torch.log(torch.tensor(0.5))],
            sample_log_prob=[0.0],
            advantage=[1.0],
        )
        loss = CISPOLoss(_FixedLogProbPolicy(), clip_epsilon=0.2, entropy_bonus=False)(
            data
        )

        torch.testing.assert_close(loss.loss_objective, torch.tensor(-0.8))

    @pytest.mark.parametrize(
        "seq_log_ratio,eps",
        [
            ([0.2, -0.25, 0.05], (0.2, 0.2)),
            ([0.2, -0.25, 0.0001], (3e-4, 4e-4)),
        ],
    )
    def test_gspo_matches_sequence_objective(self, seq_log_ratio, eps):
        advantage = [1.0, -0.5, 2.0]
        data, sample_log_prob = _gspo_loss_data(seq_log_ratio, advantage)
        loss_fn = GSPOLoss(
            _FixedLogProbPolicy(),
            clip_epsilon=eps,
            aggregation="prompt_mean",
            entropy_bonus=False,
        )
        loss = loss_fn(data)
        assert isinstance(loss, GSPOLossOutput)
        current_log_prob = data["current_log_prob"]
        (grad,) = torch.autograd.grad(loss.loss_objective.sum(), current_log_prob)

        current_ref = current_log_prob.detach().requires_grad_(True)
        expected = _gspo_reference_loss(
            current_ref, sample_log_prob, data["mask"], torch.tensor(advantage), eps
        )
        (expected_grad,) = torch.autograd.grad(expected, current_ref)

        torch.testing.assert_close(loss.loss_objective.reshape(()), expected)
        torch.testing.assert_close(grad, expected_grad)
        assert (grad[~data["mask"]] == 0).all()

    @pytest.mark.parametrize("bound", ["high", "low"])
    def test_gspo_clips_whole_sequence(self, bound):
        eps_low, eps_high = 3e-4, 4e-4
        if bound == "high":
            log_ratio = torch.tensor(eps_high).log1p().item() + 2e-5
            clipped_sign = 1.0
        else:
            log_ratio = torch.tensor(-eps_low).log1p().item() - 2e-5
            clipped_sign = -1.0
        # Rows 0 and 1 are out of bounds; only row 0's advantage sign is clipped.
        data, _ = _gspo_loss_data(
            [log_ratio, log_ratio, 0.0], [clipped_sign, -clipped_sign, 1.0]
        )
        loss_fn = GSPOLoss(
            _FixedLogProbPolicy(),
            clip_epsilon=(eps_low, eps_high),
            aggregation="prompt_mean",
            entropy_bonus=False,
        )
        loss = loss_fn(data)
        (grad,) = torch.autograd.grad(
            loss.loss_objective.sum(), data["current_log_prob"]
        )
        mask = data["mask"]
        assert (grad[0] == 0).all()
        assert (grad[1][mask[1]] != 0).all()
        assert (grad[2][mask[2]] != 0).all()

    def test_gspo_token_advantages(self):
        # Each token's gradient follows its own advantage: -A_t * s_i / |y_i|.
        data = _policy_loss_data(
            current_log_prob=[0.0, 0.0],
            sample_log_prob=[0.0, 0.0],
            advantage=[1.0, -1.0],
        )
        data["current_log_prob"].requires_grad_(True)
        loss = GSPOLoss(
            _FixedLogProbPolicy(), aggregation="prompt_mean", entropy_bonus=False
        )(data)
        (grad,) = torch.autograd.grad(
            loss.loss_objective.sum(), data["current_log_prob"]
        )
        torch.testing.assert_close(grad, torch.tensor([[-0.5, 0.5]]))

    def test_gspo_half_precision_long_sequence(self):
        # The per-sequence sum of log-ratios (3 * 32768) exceeds the fp16 range.
        data = _policy_loss_data(
            current_log_prob=[-1.0] * 32768,
            sample_log_prob=[-4.0] * 32768,
            advantage=[-0.01] * 32768,
        ).apply(lambda x: x.half() if x.is_floating_point() else x)
        loss = GSPOLoss(
            _FixedLogProbPolicy(), aggregation="prompt_mean", entropy_bonus=False
        )(data)
        assert torch.isfinite(loss.loss_objective).all()

    def test_gspo_paper_defaults(self):
        loss_fn = GSPOLoss(_FixedLogProbPolicy())
        assert loss_fn.aggregation == "prompt_mean"
        torch.testing.assert_close(loss_fn.clip_epsilon_low, torch.tensor(3e-4))
        torch.testing.assert_close(loss_fn.clip_epsilon_high, torch.tensor(4e-4))
        assert GSPOLoss(aggregation=None).aggregation == "prompt_mean"

    def test_gspo_rejects_kl_mask(self):
        with pytest.raises(ValueError, match="kl_mask_threshold"):
            GSPOLoss(_FixedLogProbPolicy(), kl_mask_threshold=0.1)


class _FixedSFTPolicy(torch.nn.Module):
    def __init__(self, log_probs):
        super().__init__()
        self.register_buffer("log_probs", log_probs)

    def forward(self, tensordict):
        return TensorDict(
            {("log_probs", "full"): self.log_probs},
            batch_size=[self.log_probs.shape[0]],
        )


def _sft_loss_data(ref_log_probs=None):
    data = TensorDict(
        {
            ("history", "full"): torch.zeros(2, 1),
            ("masks", "all_assistant_mask"): torch.tensor(
                [[True, False], [True, True]]
            ),
            ("masks", "all_attention_mask"): torch.ones(2, 2, dtype=torch.bool),
        },
        batch_size=[2],
    )
    if ref_log_probs is not None:
        data[("next", "ref_log_probs", "full")] = ref_log_probs
    return data


class TestSFT:
    @pytest.fixture(scope="class")
    def data(self):
        from transformers import AutoTokenizer

        chats = [
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hello, how are you?"},
                {"role": "assistant", "content": "I'm doing well, thank you!"},
            ],
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hello, how are you?"},
                {
                    "role": "assistant",
                    "content": "I'm doing well, thank you very much!",
                },
            ],
        ]
        history = History.from_chats(chats)
        assert history.shape == (2, 3)
        tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")
        tokenizer.pad_token = tokenizer.eos_token
        text = history[:, :-1].apply_chat_template(
            tokenizer=tokenizer, chat_template_name="qwen", add_generation_prompt=True
        )
        full_text = history.apply_chat_template(
            tokenizer=tokenizer, chat_template_name="qwen", add_generation_prompt=False
        )
        text_response = [
            txt[len(txt_start) :] for txt, txt_start in zip(full_text, text)
        ]
        td = TensorDict(
            text=Text(prompt=text, response=text_response, full=full_text),
            history=ChatHistory(
                full=history, prompt=history[..., :-1], response=history[..., -1:]
            ),
            next=TensorDict(
                reward=torch.randn(2, 1),
                done=torch.zeros(2, dtype=torch.bool),
                history=ChatHistory(prompt=history),
            ),
            batch_size=(2,),
        )
        yield lazy_stack(list(td.unbind(0)))

    def tokenizer(self):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")
        # tokenizer.pad_token = tokenizer.eos_token
        # tokenizer.chat_template = _CHAT_TEMPLATES["qwen"]
        return tokenizer

    @pytest.fixture(scope="class")
    def policy_train(self):
        from transformers import OPTConfig, OPTForCausalLM

        tokenizer = self.tokenizer()
        model = OPTForCausalLM(OPTConfig()).eval()
        policy_train = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            generate=False,
            chat_template_name="qwen",
            input_mode="history",
            pad_output=False,
        )

        return policy_train, tokenizer

    @pytest.mark.skipif(
        not _has_transformers, reason="transformers lib required to test SFT"
    )
    def test_sft(self, data, policy_train):
        policy_train, tokenizer = policy_train
        loss = SFTLoss(
            actor_network=policy_train,
            tokenizer=tokenizer,
            tokenizer_kwargs={"chat_template_name": "qwen"},
        )

        loss_vals = loss(data)
        assert loss_vals.loss_sft.shape == ()
        assert loss_vals.sum(reduce=True).shape == ()

    @pytest.mark.parametrize(
        "normalize_by_seq_length,reduction,expected",
        [
            (True, "none", [2.0, 2.0]),
            (False, "none", [2.0, 4.0]),
            (False, "mean", 3.0),
            (False, "sum", 6.0),
        ],
    )
    def test_sft_reduction_and_sequence_normalization(
        self, normalize_by_seq_length, reduction, expected
    ):
        policy = _FixedSFTPolicy(torch.tensor([[-2.0, -100.0], [-1.0, -3.0]]))
        loss = SFTLoss(
            policy,
            tokenizer=object(),
            normalize_by_seq_length=normalize_by_seq_length,
            reduction=reduction,
        )(_sft_loss_data())

        torch.testing.assert_close(loss.loss_sft, torch.tensor(expected))

    def test_minor_sft_uses_reference_log_probs(self):
        policy = _FixedSFTPolicy(torch.tensor([[-2.0, -100.0], [-1.0, -3.0]]))
        data = _sft_loss_data(ref_log_probs=torch.tensor([[-4.0, 0.0], [-1.0, -1.0]]))
        loss = SFTLoss(
            policy,
            tokenizer=object(),
            normalize_by_seq_length=False,
            reduction="none",
            loss_function="minor_sft",
            beta=0.5,
        )(data)

        torch.testing.assert_close(loss.loss_sft, torch.tensor([0.3132617, 1.3132617]))

    def test_sft_kl_to_reference(self):
        policy = _FixedSFTPolicy(torch.tensor([[-2.0, -100.0], [-1.0, -3.0]]))
        data = lazy_stack(
            list(
                _sft_loss_data(
                    ref_log_probs=torch.tensor([[-4.0, 0.0], [-1.0, -1.0]])
                ).unbind(0)
            )
        )
        kl_to_ref_coeff = 0.25
        loss = SFTLoss(
            policy,
            tokenizer=object(),
            kl_to_ref_coeff=kl_to_ref_coeff,
        )(data)

        expected_kl = (
            torch.exp(torch.tensor(-2.0)) + torch.exp(torch.tensor(2.0)) - 2
        ) / 4
        torch.testing.assert_close(loss.kl_to_ref, expected_kl)
        torch.testing.assert_close(loss.loss_kl_to_ref, kl_to_ref_coeff * expected_kl)

    def test_sft_assistant_only(self, data):
        from transformers import AutoTokenizer, OPTConfig, OPTForCausalLM

        tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.chat_template = _CHAT_TEMPLATES["chatml_format"]

        model = OPTForCausalLM(OPTConfig()).eval()
        policy_train = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            generate=False,
            chat_template_name="qwen",
        )
        policy_ref = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            generate=False,
            return_log_probs=True,
            chat_template_name="qwen",
        )
        transform = RetrieveLogProb(
            policy_ref,
            assistant_only=True,
            tokenizer_kwargs={"chat_template_name": "qwen"},
            tokenizer=tokenizer,
            log_probs_full_key=("ref_log_probs", "full"),
        )
        td = transform(data)
        assert td is data
        loss = SFTLoss(
            actor_network=policy_train,
            tokenizer=tokenizer,
            reduction="mean",
            normalize_by_seq_length=True,
            kl_to_ref_coeff=0.1,
            tokenizer_kwargs={"chat_template_name": "qwen"},
        )
        loss(td)

    def test_sft_constructor_device_does_not_move_actor(self):
        policy = _FixedSFTPolicy(torch.tensor([[-2.0, -100.0], [-1.0, -3.0]]))
        loss = SFTLoss(policy, tokenizer=object(), device="meta")
        assert policy.log_probs.device.type == "cpu"
        assert all(value.device.type == "cpu" for value in loss.state_dict().values())

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    @pytest.mark.skipif(
        not _has_transformers, reason="transformers lib required to test SFT"
    )
    def test_sft_to_follows_module_device(self, data):
        from transformers import AutoTokenizer, OPTConfig, OPTForCausalLM

        tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")
        tokenizer.pad_token = tokenizer.eos_token
        policy = TransformersWrapper(
            OPTForCausalLM(OPTConfig()).eval(),
            tokenizer=tokenizer,
            generate=False,
            chat_template_name="qwen",
            input_mode="history",
            pad_output=False,
        )
        loss = SFTLoss(
            actor_network=policy,
            tokenizer=tokenizer,
            tokenizer_kwargs={"chat_template_name": "qwen"},
            device="cpu",
        )
        loss.to(torch.device("cuda"))
        loss_vals = loss(data)
        assert loss_vals.loss_sft.device.type == "cuda"
        assert torch.isfinite(loss_vals.loss_sft)


class TestDistillation:
    @pytest.fixture(scope="class")
    def data(self):
        chats = [
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hello, how are you?"},
                {"role": "assistant", "content": "I'm doing well, thank you!"},
            ],
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hello, how are you?"},
                {
                    "role": "assistant",
                    "content": "I'm doing well, thank you very much!",
                },
            ],
        ]
        history = History.from_chats(chats)
        td = TensorDict(
            history=ChatHistory(
                full=history, prompt=history[..., :-1], response=history[..., -1:]
            ),
            next=TensorDict(
                done=torch.zeros(2, dtype=torch.bool),
                history=ChatHistory(prompt=history),
            ),
            batch_size=(2,),
        )
        yield lazy_stack(list(td.unbind(0)))

    @staticmethod
    def _make_student():
        from transformers import AutoTokenizer, OPTConfig, OPTForCausalLM

        tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.chat_template = _CHAT_TEMPLATES["chatml_format"]
        model = OPTForCausalLM(OPTConfig()).eval()
        student = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            generate=False,
            chat_template_name="qwen",
            input_mode="history",
            pad_output=False,
        )
        return student, tokenizer

    @staticmethod
    def _write_teacher_log_probs(
        td, model, tokenizer, log_probs_full_key=("teacher_log_probs", "full")
    ):
        teacher = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            generate=False,
            return_log_probs=True,
            chat_template_name="qwen",
            input_mode="history",
            pad_output=False,
        )
        transform = RetrieveLogProb(
            teacher,
            assistant_only=True,
            tokenizer_kwargs={"chat_template_name": "qwen"},
            tokenizer=tokenizer,
            log_probs_full_key=log_probs_full_key,
        )
        with torch.no_grad():
            transform(td)
        return td

    def test_k3_kl_token_estimate(self):
        log_prob = torch.full((4,), -1.0)
        torch.testing.assert_close(
            k3_kl_token_estimate(log_prob, log_prob), torch.zeros(4)
        )
        target = torch.randn(64)
        other = torch.randn(64)
        kl = k3_kl_token_estimate(target, other)
        assert kl.shape == (64,)
        assert (kl >= 0).all()
        with pytest.raises(ValueError, match="same shape"):
            k3_kl_token_estimate(torch.zeros(3), torch.zeros(4))

    def test_k3_kl_matches_closed_form(self):
        student = torch.tensor([-1.0, -2.0, -0.3])
        teacher = torch.tensor([-0.5, -2.5, -0.1])
        diff = teacher - student
        expected = diff.expm1() - diff
        torch.testing.assert_close(k3_kl_token_estimate(teacher, student), expected)

    def test_gradient_descends_toward_teacher(self):
        torch.manual_seed(0)
        teacher = torch.randn(64)
        student = torch.randn(64, requires_grad=True)
        kl_before = k3_kl_token_estimate(teacher, student).sum()
        kl_before.backward()
        with torch.no_grad():
            stepped = student - 0.1 * student.grad
        kl_after = k3_kl_token_estimate(teacher, stepped).sum()
        assert kl_after < kl_before

    @pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
    def test_distillation_loss_reduction_unit(self, reduction):
        summed_kl = torch.tensor([1.0, 2.0, 3.0])
        out = _distillation_loss(summed_kl, reduction)
        if reduction == "mean":
            torch.testing.assert_close(out, summed_kl.mean())
        elif reduction == "sum":
            torch.testing.assert_close(out, summed_kl.sum())
        else:
            torch.testing.assert_close(out, summed_kl)
        with pytest.raises(ValueError, match="Invalid reduction"):
            _distillation_loss(summed_kl, "not-a-reduction")

    def test_distillation_invalid_direction(self):
        with pytest.raises(ValueError, match="kl_direction"):
            DistillationLoss(actor_network=None, kl_direction="sideways")
        with pytest.raises(ValueError, match="reduction"):
            DistillationLoss(actor_network=None, reduction="average")

    def test_distillation_empty_sequence_in_multidimensional_batch_raises(self):
        mask = torch.ones(2, 2, 3, dtype=torch.bool)
        mask[0, 1] = False
        student_log_probs = torch.full((2, 2, 3), -1.0)
        data = TensorDict(
            {
                ("history", "full"): student_log_probs,
                ("masks", "all_attention_mask"): mask,
                ("masks", "all_assistant_mask"): mask,
                ("next", "teacher_log_probs", "full"): torch.full((2, 2, 3), -2.0),
            },
            batch_size=(2, 2),
        )
        student = TensorDictModule(
            torch.nn.Identity(),
            in_keys=[("history", "full")],
            out_keys=[("log_probs", "full")],
        )

        with pytest.raises(ValueError, match="Some sequences"):
            DistillationLoss(actor_network=student)(data)

    @pytest.mark.skipif(
        not _has_transformers, reason="transformers lib required to test distillation"
    )
    @pytest.mark.parametrize("kl_direction", ["reverse", "forward"])
    def test_distillation_loss(self, data, kl_direction):
        from transformers import OPTConfig, OPTForCausalLM

        student, tokenizer = self._make_student()
        teacher_model = OPTForCausalLM(OPTConfig()).eval()
        td = data.clone()
        self._write_teacher_log_probs(td, teacher_model, tokenizer)
        assert ("next", "teacher_log_probs", "full") in td.keys(True)
        loss_fn = DistillationLoss(
            actor_network=student,
            tokenizer=tokenizer,
            kl_direction=kl_direction,
            tokenizer_kwargs={"chat_template_name": "qwen"},
        )
        loss_vals = loss_fn(td)
        assert isinstance(loss_vals, DistillationLossOutput)
        assert loss_vals.loss_distill.shape == ()
        assert loss_vals.kl_to_teacher.shape == ()
        assert torch.isfinite(loss_vals.loss_distill)
        assert loss_vals.loss_distill.requires_grad
        assert not loss_vals.kl_to_teacher.requires_grad
        loss_vals.loss_distill.backward()
        assert any(
            param.grad is not None and param.grad.abs().sum() > 0
            for param in student.model.parameters()
        )

    @pytest.mark.skipif(
        not _has_transformers, reason="transformers lib required to test distillation"
    )
    @pytest.mark.parametrize("kl_direction", ["reverse", "forward"])
    def test_distillation_loss_zero_when_teacher_is_student(self, data, kl_direction):
        student, tokenizer = self._make_student()
        td = data.clone()
        self._write_teacher_log_probs(td, student.model, tokenizer)
        loss_fn = DistillationLoss(
            actor_network=student,
            tokenizer=tokenizer,
            kl_direction=kl_direction,
            tokenizer_kwargs={"chat_template_name": "qwen"},
        )
        loss_vals = loss_fn(td)
        torch.testing.assert_close(
            loss_vals.loss_distill, torch.zeros(()), atol=1e-5, rtol=0
        )

    @pytest.mark.skipif(
        not _has_transformers, reason="transformers lib required to test distillation"
    )
    def test_distillation_loss_reduction_and_normalization(self, data):
        from transformers import OPTConfig, OPTForCausalLM

        student, tokenizer = self._make_student()
        teacher_model = OPTForCausalLM(OPTConfig()).eval()
        td = data.clone()
        self._write_teacher_log_probs(td, teacher_model, tokenizer)
        outputs = {}
        for reduction in ("none", "mean", "sum"):
            loss_fn = DistillationLoss(
                actor_network=student,
                tokenizer=tokenizer,
                reduction=reduction,
                tokenizer_kwargs={"chat_template_name": "qwen"},
            )
            outputs[reduction] = loss_fn(td).loss_distill
        assert outputs["none"].shape == (2,)
        torch.testing.assert_close(outputs["mean"], outputs["none"].mean())
        torch.testing.assert_close(outputs["sum"], outputs["none"].sum())
        unnormalized = DistillationLoss(
            actor_network=student,
            tokenizer=tokenizer,
            reduction="none",
            normalize_by_seq_length=False,
            tokenizer_kwargs={"chat_template_name": "qwen"},
        )(td).loss_distill
        assert (unnormalized >= outputs["none"] - 1e-6).all()

    @pytest.mark.skipif(
        not _has_transformers, reason="transformers lib required to test distillation"
    )
    def test_distillation_loss_custom_teacher_key(self, data):
        from transformers import OPTConfig, OPTForCausalLM

        student, tokenizer = self._make_student()
        teacher_model = OPTForCausalLM(OPTConfig()).eval()
        td = data.clone()
        self._write_teacher_log_probs(
            td, teacher_model, tokenizer, log_probs_full_key=("kd_log_probs", "full")
        )
        loss_fn = DistillationLoss(
            actor_network=student,
            tokenizer=tokenizer,
            tokenizer_kwargs={"chat_template_name": "qwen"},
        )
        loss_fn.set_keys(teacher_log_prob=("next", "kd_log_probs", "full"))
        loss_vals = loss_fn(td)
        assert torch.isfinite(loss_vals.loss_distill)

    @pytest.mark.skipif(
        not _has_transformers, reason="transformers lib required to test distillation"
    )
    def test_distillation_loss_assistant_only_mismatch_raises(self, data):
        # RetrieveLogProb(assistant_only=True) zero-fills the teacher log-probs
        # of non-assistant tokens; pairing it with
        # DistillationLoss(assistant_only=False) must be rejected.
        from transformers import OPTConfig, OPTForCausalLM

        student, tokenizer = self._make_student()
        teacher_model = OPTForCausalLM(OPTConfig()).eval()
        td = data.clone()
        self._write_teacher_log_probs(td, teacher_model, tokenizer)
        loss_fn = DistillationLoss(
            actor_network=student,
            tokenizer=tokenizer,
            assistant_only=False,
            tokenizer_kwargs={"chat_template_name": "qwen"},
        )
        with pytest.raises(RuntimeError, match="assistant_only"):
            loss_fn(td)

    @pytest.mark.skipif(
        not _has_transformers, reason="transformers lib required to test distillation"
    )
    def test_distillation_loss_missing_teacher_raises(self, data):
        student, tokenizer = self._make_student()
        loss_fn = DistillationLoss(
            actor_network=student,
            tokenizer=tokenizer,
            tokenizer_kwargs={"chat_template_name": "qwen"},
        )
        with pytest.raises(KeyError, match="Teacher log-probs"):
            loss_fn(data.clone())

    def test_distillation_constructor_device_does_not_move_actor(self):
        student = TensorDictModule(
            torch.nn.Linear(3, 3, bias=False),
            in_keys=[("history", "full")],
            out_keys=[("log_probs", "full")],
        )
        loss_fn = DistillationLoss(actor_network=student, device="meta")
        assert next(student.parameters()).device.type == "cpu"
        assert all(
            value.device.type == "cpu" for value in loss_fn.state_dict().values()
        )

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    @pytest.mark.skipif(
        not _has_transformers, reason="transformers lib required to test distillation"
    )
    def test_distillation_to_follows_module_device(self, data):
        from transformers import OPTConfig, OPTForCausalLM

        student, tokenizer = self._make_student()
        teacher_model = OPTForCausalLM(OPTConfig()).eval()
        td = data.clone()
        self._write_teacher_log_probs(td, teacher_model, tokenizer)
        loss_fn = DistillationLoss(
            actor_network=student,
            tokenizer=tokenizer,
            tokenizer_kwargs={"chat_template_name": "qwen"},
            device="cpu",
        )
        loss_fn.to(torch.device("cuda"))
        td = td.to("cuda")
        loss_vals = loss_fn(td)
        assert loss_vals.loss_distill.device.type == "cuda"
        assert torch.isfinite(loss_vals.loss_distill)


class TestGRPOLossRefactorBehavior:
    """Regression tests covering the _kl_to_ref refactor and the DAPO bug fix.

    Each test is written so that it *fails* if the specific bug it covers is
    reintroduced, by asserting externally observable behavior rather than
    implementation details.
    """

    def test_set_keys_ref_log_probs_is_respected_by_kl_to_ref(self):
        """When a custom ref_log_probs key is configured but absent from the input,
        _kl_to_ref must raise KeyError naming the missing key rather than silently
        falling back to the hardcoded default key.

        Before the fix, forward() pre-fetched ref_log_probs and passed the result
        (None when the configured key is absent) to _kl_to_ref.  _kl_to_ref then
        fell back to its default key parameter ("next", "ref_log_probs") and silently
        read data the user never intended — producing a loss with no diagnostic.

        After the fix, _kl_to_ref fetches using the configured key directly and
        raises KeyError immediately when it is absent.

        Setup: data stored under the DEFAULT key ("next", "ref_log_probs", "full")
        only; custom_key is intentionally absent.  Old code: reads default key
        silently, no error.  New code: raises KeyError naming custom_key.
        """
        policy = _FixedLogProbPolicy()
        ref_lp = torch.log(torch.tensor([0.5]))

        data = _policy_loss_data(
            current_log_prob=ref_lp.tolist(),
            sample_log_prob=[0.0],
            advantage=[1.0],
        )
        # Populate the DEFAULT key so old code would silently read from it.
        data[("next", "ref_log_probs", "full")] = ref_lp.unsqueeze(-1)
        # The custom key below is intentionally ABSENT from data.
        custom_key = ("my_custom_ref", "log_probs")

        loss_fn = GRPOLoss(
            policy,
            clip_epsilon=0.2,
            entropy_bonus=False,
            kl_to_ref_coeff=0.1,
        )
        loss_fn.set_keys(ref_log_probs=custom_key)

        # Old code: silently reads ("next", "ref_log_probs") — no error raised.
        # New code: configured key is absent → KeyError naming custom_key.
        with pytest.raises(KeyError, match="my_custom_ref"):
            loss_fn(data)

    def test_kl_to_ref_single_token_sequence(self):
        """_kl_to_ref must not crash for single-token sequences (T == 1).

        Before the fix an unconditional squeeze(-1) on a ref_log_prob of shape
        [B, 1] collapsed the time axis to [B].  expand_as_right then received
        mask of shape [B, 1] and ref_log_prob of shape [B] and raised:

            RuntimeError: expand_as_right requires the destination tensor to have
            less dimensions than the input tensor

        The fix makes the squeeze conditional on ref having an extra trailing
        dimension relative to cur_log_prob.  This test will raise RuntimeError
        (not pass) if the unconditional squeeze is reintroduced.
        """
        cur_lp = torch.log(torch.tensor([0.5]))
        ref_lp = cur_lp.clone()  # cur == ref => KL = 0

        data = _policy_loss_data(
            current_log_prob=cur_lp.tolist(),
            sample_log_prob=[0.0],
            advantage=[1.0],
        )
        # Shape [1, 1]: batch=1, T=1 — the shape that exposed the squeeze bug.
        data[("next", "ref_log_probs", "full")] = ref_lp.unsqueeze(-1)

        loss_fn = GRPOLoss(
            _FixedLogProbPolicy(),
            clip_epsilon=0.2,
            entropy_bonus=False,
            kl_to_ref_coeff=1.0,
        )
        # Must not raise RuntimeError; cur == ref => KL penalty is 0.
        out = loss_fn(data)
        torch.testing.assert_close(out.kl_to_ref, torch.tensor(0.0))

    def test_kl_to_ref_hand_calculated_value(self):
        """Verify the KL formula (k3 estimator) is computed correctly end-to-end.

        This exercises the full path through forward() -> _kl_to_ref() with a
        precisely known ref_log_prob, so any regression in how ref_log_prob is
        fetched or used would produce a different numeric result.
        """
        cur_lp = torch.log(torch.tensor([0.5]))  # log(0.5) = -0.693...
        ref_lp = torch.log(torch.tensor([0.25]))  # log(0.25) = -1.386...
        # k3 KL estimator: (exp(ref - cur) - 1) - (ref - cur)
        diff = ref_lp - cur_lp  # log(0.25) - log(0.5) = log(0.5) = -0.693...
        expected_kl = (diff.expm1() - diff).mean()  # (0.5 - 1) - (-0.693) = 0.193...

        data = _policy_loss_data(
            current_log_prob=cur_lp.tolist(),
            sample_log_prob=cur_lp.tolist(),
            advantage=[1.0],
        )
        data[("next", "ref_log_probs", "full")] = ref_lp.unsqueeze(-1)

        kl_coeff = 0.5
        loss_fn = GRPOLoss(
            _FixedLogProbPolicy(),
            clip_epsilon=0.2,
            entropy_bonus=False,
            kl_to_ref_coeff=kl_coeff,
        )
        out = loss_fn(data)

        torch.testing.assert_close(out.kl_to_ref, expected_kl)
        torch.testing.assert_close(out.loss_kl_to_ref, kl_coeff * expected_kl)

    def test_dapo_can_be_instantiated_with_actor_network(self):
        """Before the fix, DAPO.__init__ took tensordict as its first positional
        argument (a copy-paste of _kl_to_ref body). Calling
        DAPO(actor_network, clip_epsilon=...) raised TypeError because 'clip_epsilon'
        was not in the bogus __init__ signature.

        This test will fail (TypeError) if the bogus __init__ is reintroduced.
        It further verifies that the resulting loss is numerically identical to
        GRPOLoss with the same asymmetric epsilon, confirming that DAPO actually
        runs its inherited _compute_policy_objective correctly.
        """
        cur_lp = torch.log(torch.tensor([1.25]))  # ratio > 1, within clip range
        data = _policy_loss_data(
            current_log_prob=cur_lp.tolist(),
            sample_log_prob=[0.0],
            advantage=[1.0],
        )

        # Both DAPO and GRPOLoss share _compute_policy_objective; with the same
        # asymmetric epsilon the numeric output must be identical.
        eps = (0.20, 0.28)
        dapo_out = DAPO(_FixedLogProbPolicy(), clip_epsilon=eps, entropy_bonus=False)(
            data
        )
        grpo_out = GRPOLoss(
            _FixedLogProbPolicy(), clip_epsilon=eps, entropy_bonus=False
        )(data)

        torch.testing.assert_close(dapo_out.loss_objective, grpo_out.loss_objective)
        torch.testing.assert_close(dapo_out.clip_fraction, grpo_out.clip_fraction)

    @pytest.mark.parametrize("pad_output", [True, False], ids=["padded", "unpadded"])
    def test_grpo_loss_uses_get_dist_with_mask_key(
        self, mock_transformer_model, pad_output
    ):
        vocab_size = 1024
        device = torch.device("cpu")
        torch.manual_seed(0)
        model = mock_transformer_model(vocab_size=vocab_size, device=device)
        batch_size, seq_len = 2, 6
        tokens = torch.randint(1, vocab_size, (batch_size, seq_len), device=device)
        attn_mask = torch.tensor(
            [
                [False, True, True, True, True, True],
                [True, True, True, True, True, True],
            ],
            dtype=torch.bool,
            device=device,
        )
        response_mask = torch.tensor(
            [
                [False, False, False, True, True, True],
                [False, False, False, False, True, True],
            ],
            dtype=torch.bool,
            device=device,
        )
        assistant_mask = torch.tensor(
            [
                [False, False, True, True, True, True],
                [False, True, False, True, True, True],
            ],
            dtype=torch.bool,
            device=device,
        )
        expected_masks = {
            "sft": response_mask,
            "rlhf": assistant_mask,
            "generic": attn_mask,
        }
        losses_by_strategy = {}
        for masking_strategy, expected_mask in expected_masks.items():
            actor_network = TransformersWrapper(
                model,
                tokenizer="Qwen/Qwen2.5-0.5B",
                generate=False,
                pad_output=pad_output,
                input_mode="tokens",
                masks_key="custom_masks",
            )
            actor_network.tokenizer.pad_token_id = 0
            tokens_in = tokens.clone()
            tokens_in[0, 0] = 0
            captured_masks = []
            orig_get_dist = actor_network.get_dist

            def _get_dist_spy(*args, _orig=orig_get_dist, _cap=captured_masks, **kw):
                dist = _orig(*args, **kw)
                _cap.append(dist.mask.detach().clone())
                return dist

            actor_network.get_dist = _get_dist_spy
            loss_fn = GRPOLoss(
                actor_network,
                clip_epsilon=0.2,
                masking_strategy=masking_strategy,
            )
            data = TensorDict(
                {
                    "tokens": Tokens(full=tokens_in),
                    "custom_masks": Masks(
                        all_attention_mask=attn_mask,
                        all_response_mask=response_mask,
                        all_assistant_mask=assistant_mask,
                    ),
                    "log_probs": TensorDict(
                        {
                            "full": torch.full(
                                (batch_size, seq_len), -0.5, device=device
                            )
                        },
                        batch_size=[batch_size],
                    ),
                    "advantage": torch.ones(batch_size, 1, 1, device=device),
                },
                batch_size=[batch_size],
            ).to_lazystack(0)
            if not pad_output:
                for _td in data.unbind(0):
                    m = _td["custom_masks"].all_attention_mask
                    _td["tokens"].full = _td["tokens"].full[m]
                    _td["log_probs", "full"] = _td["log_probs", "full"][m]
                    _td["custom_masks"].all_response_mask = _td[
                        "custom_masks"
                    ].all_response_mask[m]
                    _td["custom_masks"].all_assistant_mask = _td[
                        "custom_masks"
                    ].all_assistant_mask[m]
                    _td["custom_masks"].all_attention_mask = m[m]
            loss_vals = loss_fn(data)
            assert isinstance(loss_vals, GRPOLossOutput)
            assert len(captured_masks) == 1
            assert torch.equal(captured_masks[0], expected_mask)
            assert torch.isfinite(loss_vals.loss_objective)
            assert torch.isfinite(loss_vals.entropy)
            losses_by_strategy[masking_strategy] = loss_vals.loss_objective.item()

        assert len(set(losses_by_strategy.values())) == len(expected_masks)

    def test_grpo_sft_bos_equals_pad_ignores_prompt_ratio(
        self, mock_transformer_model, monkeypatch
    ):
        vocab_size = 1024
        device = torch.device("cpu")
        model = mock_transformer_model(vocab_size=vocab_size, device=device)
        monkeypatch.setattr(
            model,
            "forward",
            lambda input_ids, attention_mask=None, **kw: {
                "logits": torch.zeros(
                    input_ids.shape[0],
                    input_ids.shape[1],
                    vocab_size,
                    device=input_ids.device,
                )
            },
        )
        actor_network = TransformersWrapper(
            model,
            tokenizer="Qwen/Qwen2.5-0.5B",
            generate=False,
            pad_output=False,
            input_mode="tokens",
        )
        actor_network.tokenizer.pad_token_id = 2
        actor_network.tokenizer.bos_token_id = 2

        loss_fn = GRPOLoss(
            actor_network,
            clip_epsilon=0.2,
            masking_strategy="sft",
            entropy_bonus=False,
        )

        def _run_with_prompt_ratio(prompt_ratio: float) -> torch.Tensor:
            base_lp = -torch.log(torch.tensor(float(vocab_size), device=device))
            old_lp = torch.tensor(
                [
                    base_lp - torch.log(torch.tensor(prompt_ratio, device=device)),
                    base_lp,
                ],
                device=device,
            )
            td = TensorDict(
                {
                    "tokens": Tokens(
                        prompt=torch.tensor([[2]], dtype=torch.long),
                        full=torch.tensor([[2, 4]], dtype=torch.long),
                        padded=False,
                    ),
                    "masks": Masks(
                        all_attention_mask=torch.ones(1, 2, dtype=torch.bool)
                    ),
                    "log_probs": TensorDict(
                        {"full": old_lp.unsqueeze(0)}, batch_size=[1]
                    ),
                    "advantage": torch.ones(1, 1, 1, device=device),
                },
                batch_size=[1],
            ).to_lazystack(0)
            return loss_fn(td).loss_objective

        loss_half = _run_with_prompt_ratio(0.5)
        loss_one = _run_with_prompt_ratio(1.0)
        torch.testing.assert_close(loss_half, torch.tensor(-1.0))
        torch.testing.assert_close(loss_one, torch.tensor(-1.0))


@pytest.mark.slow
@pytest.mark.integration
class TestGRPOLossIntegration:
    """Integration tests for GRPOLoss with real models (vLLM + transformers)."""

    @pytest.fixture(scope="class")
    def transformers_instance(self):
        """Create transformers model and tokenizer for testing."""
        if not _has_transformers:
            pytest.skip("transformers not available")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
        tokenizer.pad_token = tokenizer.eos_token
        return model, tokenizer

    @pytest.fixture(scope="class")
    def vllm_instance(self):
        """Create vLLM model and tokenizer for testing."""
        if not _has_vllm:
            pytest.skip("vllm not available")

        import vllm.envs as envs
        from transformers import AutoTokenizer
        from vllm import LLM

        envs.VLLM_HOST_IP = "0.0.0.0" or "127.0.0.1"

        try:
            model = LLM("Qwen/Qwen2.5-0.5B")
            tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
            tokenizer.pad_token = tokenizer.eos_token
            return model, tokenizer
        except Exception as e:
            pytest.skip(f"Failed to load vLLM model: {e}")

    @pytest.mark.skipif(not _has_vllm, reason="vllm not available")
    @pytest.mark.parametrize("masking_strategy", ["sft", "rlhf"])
    @pytest.mark.skip(
        reason="GRPOLoss shape mismatch between masking strategies - needs investigation"
    )
    def test_grpo_loss_with_real_models(
        self,
        vllm_instance,
        transformers_instance,
        masking_strategy,
    ):
        """Test GRPOLoss with vLLM generation and transformers loss computation."""
        model, tokenizer = transformers_instance
        vllm_model, vllm_tokenizer = vllm_instance

        # Create sample input based on masking strategy
        if masking_strategy == "sft":
            # Use tokens input mode for SFT
            text = [
                "Are you happy? Say yes or no.",
                "What is 2+2?",
            ]
            tokenized = tokenizer(
                text, return_tensors="pt", padding=True, padding_side="left"
            )
            input_data = {
                "tokens": Tokens(prompt=tokenized["input_ids"]),
                "masks": Masks(all_attention_mask=tokenized["attention_mask"]),
            }
            input_mode = "tokens"
        else:
            # Use history input mode for RLHF
            chats = [
                [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Are you happy? Say yes or no."},
                ],
                [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "What is 2+2?"},
                ],
            ]
            sample_history = History.from_chats(chats)
            input_data = {"history": ChatHistory(prompt=sample_history)}
            input_mode = "history"

        # Generate responses with vLLM
        wrapper_gen = vLLMWrapper(
            vllm_model,
            tokenizer=vllm_tokenizer,
            input_mode=input_mode,
            generate=True,
            return_log_probs=True,
            pad_output=True,
            generate_kwargs={"max_tokens": 10},
        )

        td = TensorDict(input_data, batch_size=(2,)).to_lazystack(0)
        td = wrapper_gen(td)
        td["advantage"] = torch.randn(2, 1, 1)

        # Compute loss with transformers
        wrapper = TransformersWrapper(
            model,
            tokenizer=tokenizer,
            input_mode=input_mode,
            generate=False,
            return_log_probs=True,
            pad_output=True,
        )

        loss_fn = GRPOLoss(actor_network=wrapper, masking_strategy=masking_strategy)

        # Should successfully compute loss
        result = loss_fn(td)
        assert result is not None
        assert hasattr(result, "loss_objective")
        assert torch.isfinite(result.loss_objective)


class _Scorer(torch.nn.Module):
    """A tiny, dependency-free score network mapping tokens to a scalar score."""

    def __init__(self, vocab_size: int = 128, embed_dim: int = 8):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, embed_dim)
        self.head = torch.nn.Linear(embed_dim, 1)

    def forward(self, input_ids, attention_mask):
        hidden = self.embed(input_ids).float()
        mask = attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(-2) / mask.sum(-2).clamp_min(1)
        return self.head(pooled)


class TestRewardModel:
    """Tests for the model-agnostic Bradley-Terry :class:`RewardModelLoss`."""

    vocab_size = 128
    seq_len = 16
    batch_size = 4

    def _score_network(self):
        return TensorDictModule(
            _Scorer(self.vocab_size),
            in_keys=["input_ids", "attention_mask"],
            out_keys=["score"],
        )

    def _make_data(self, chosen_key="chosen", rejected_key="rejected"):
        def _response():
            attention_mask = torch.ones(self.batch_size, self.seq_len, dtype=torch.bool)
            attention_mask[:, -4:] = False
            return TensorDict(
                input_ids=torch.randint(
                    0, self.vocab_size, (self.batch_size, self.seq_len)
                ),
                attention_mask=attention_mask,
                batch_size=[self.batch_size],
            )

        return TensorDict(
            {
                chosen_key: _response(),
                rejected_key: _response(),
            },
            batch_size=[self.batch_size],
        )

    def test_reward_model_loss_fn_matches_formula(self):
        """The bare loss helper matches -log_sigmoid(chosen - rejected)."""
        chosen = torch.randn(8)
        rejected = torch.randn(8)
        expected = -torch.nn.functional.logsigmoid(chosen - rejected)
        torch.testing.assert_close(
            reward_model_loss(chosen, rejected, "none"), expected
        )
        torch.testing.assert_close(
            reward_model_loss(chosen, rejected, "mean"), expected.mean()
        )
        torch.testing.assert_close(
            reward_model_loss(chosen, rejected, "sum"), expected.sum()
        )

    def test_invalid_reduction_raises_during_initialization(self):
        with pytest.raises(ValueError, match="Invalid reduction"):
            RewardModelLoss(
                score_network=self._score_network(),
                reduction="invalid",
            )

    def test_forward_output_type_and_backward(self):
        loss_fn = RewardModelLoss(score_network=self._score_network())
        out = loss_fn(self._make_data())
        assert isinstance(out, RewardModelLossOutput)
        assert out.loss_reward_model.shape == ()
        assert torch.isfinite(out.loss_reward_model)
        assert out.loss_center is None
        # accuracy is a detached metric in [0, 1]
        assert 0.0 <= out.accuracy.item() <= 1.0
        assert not out.accuracy.requires_grad
        # gradients flow to the score network
        out.loss_reward_model.backward()
        grads = [
            p.grad for p in loss_fn.score_network.parameters() if p.grad is not None
        ]
        assert grads, "expected gradients to flow into the score network"

    @pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
    def test_reduction(self, reduction):
        loss_fn = RewardModelLoss(
            score_network=self._score_network(), reduction=reduction
        )
        out = loss_fn(self._make_data())
        if reduction == "none":
            assert out.loss_reward_model.shape == (self.batch_size,)
        else:
            assert out.loss_reward_model.shape == ()

    def test_precomputed_scores_no_network(self):
        """With score_network=None the scores are read directly from the inputs."""
        loss_fn = RewardModelLoss(score_network=None)
        chosen = torch.randn(self.batch_size)
        rejected = torch.randn(self.batch_size)
        td = TensorDict(
            {
                "chosen": TensorDict(score=chosen, batch_size=[self.batch_size]),
                "rejected": TensorDict(score=rejected, batch_size=[self.batch_size]),
            },
            batch_size=[self.batch_size],
        )
        out = loss_fn(td)
        expected = -torch.nn.functional.logsigmoid(chosen - rejected).mean()
        torch.testing.assert_close(out.loss_reward_model, expected)
        expected_acc = (chosen > rejected).float().mean()
        torch.testing.assert_close(out.accuracy, expected_acc)

    def test_center_coeff(self):
        loss_fn = RewardModelLoss(score_network=self._score_network(), center_coeff=0.1)
        out = loss_fn(self._make_data())
        assert out.loss_center is not None
        assert out.loss_center.requires_grad
        # total differentiable loss is the sum of the loss_ terms
        (out.loss_reward_model + out.loss_center).backward()

    def test_negative_center_coeff_raises(self):
        """A negative coefficient would reward score blow-up instead of penalizing it."""
        with pytest.raises(ValueError, match="center_coeff"):
            RewardModelLoss(score_network=self._score_network(), center_coeff=-1.0)

    def test_forward_does_not_modify_input(self):
        """The score network runs on a shallow clone, leaving the caller's data intact."""
        loss_fn = RewardModelLoss(score_network=self._score_network())
        data = self._make_data()
        keys_before = set(data.keys(True, True))
        loss_fn(data)
        assert set(data.keys(True, True)) == keys_before
        assert "score" not in data["chosen"].keys()
        assert "score" not in data["rejected"].keys()

    def test_nested_keys(self):
        """Exercise NestedKey inputs via set_keys (CLAUDE.md requirement)."""
        loss_fn = RewardModelLoss(score_network=self._score_network())
        loss_fn.set_keys(chosen=("data", "chosen"), rejected=("data", "rejected"))
        inner = self._make_data()
        td = TensorDict({"data": inner}, batch_size=[self.batch_size])
        out = loss_fn(td)
        assert torch.isfinite(out.loss_reward_model)
        assert ("data", "chosen") in loss_fn.in_keys

    def test_nested_score_key(self):
        """A custom precomputed-score key does not alter a network's output key."""
        score_network = self._score_network()
        loss_fn = RewardModelLoss(score_network=score_network)
        loss_fn.set_keys(score=("metrics", "score"))
        assert score_network.out_keys == ["score"]
        out = loss_fn(self._make_data())
        assert torch.isfinite(out.loss_reward_model)

    def test_nested_precomputed_score_key(self):
        """Exercise NestedKey score lookup via set_keys for precomputed scores."""
        loss_fn = RewardModelLoss(score_network=None)
        loss_fn.set_keys(score=("metrics", "score"))
        chosen = torch.randn(self.batch_size)
        rejected = torch.randn(self.batch_size)
        td = TensorDict(
            {
                "chosen": TensorDict(
                    {"metrics": TensorDict(score=chosen, batch_size=[self.batch_size])},
                    batch_size=[self.batch_size],
                ),
                "rejected": TensorDict(
                    {
                        "metrics": TensorDict(
                            score=rejected, batch_size=[self.batch_size]
                        )
                    },
                    batch_size=[self.batch_size],
                ),
            },
            batch_size=[self.batch_size],
        )
        out = loss_fn(td)
        expected = -torch.nn.functional.logsigmoid(chosen - rejected).mean()
        torch.testing.assert_close(out.loss_reward_model, expected)

    def test_missing_key_raises(self):
        loss_fn = RewardModelLoss(score_network=self._score_network())
        td = self._make_data()
        del td["rejected"]
        with pytest.raises(KeyError):
            loss_fn(td)


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
