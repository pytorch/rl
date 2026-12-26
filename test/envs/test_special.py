# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import contextlib
import multiprocessing
import os
import pickle
import sys
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from unittest.mock import patch

import numpy as np
import pytest
import torch

from _envs_common import _has_cairosvg, _has_chess, _has_transformers, _has_tv
from tensordict import assert_allclose_td, set_capture_non_tensor_stack, TensorDict
from tensordict.tensorclass import NonTensorStack

from test_model_based import TestModelBasedEnvBase

from torchrl import set_auto_unwrap_transformed_env
from torchrl.collectors import Collector
from torchrl.data.tensor_specs import Composite, NonTensor, Unbounded
from torchrl.envs import (
    AsyncEnvPool,
    ChessEnv,
    ConditionalSkip,
    EnvBase,
    ParallelEnv,
    ProcessorAsyncEnvPool,
    SerialEnv,
)
from torchrl.envs.batched_envs import (
    _has_float64_leaf,
    _td_to_device_mps_safe,
    _to_device_mps_safe,
)
from torchrl.envs.env_creator import get_env_metadata
from torchrl.envs.transforms import (
    Compose,
    RewardScaling,
    RewardSum,
    StepCounter,
    TransformedEnv,
)
from torchrl.envs.transforms.transforms import Tokenizer
from torchrl.envs.utils import check_env_specs
from torchrl.modules import RandomPolicy
from torchrl.testing import get_default_devices
from torchrl.testing.mocking_classes import (
    ContinuousActionConvMockEnv,
    ContinuousActionConvMockEnvNumpy,
    ContinuousActionVecMockEnv,
    CountingBatchedEnv,
    CountingEnv,
    CountingEnvCountPolicy,
    CountingEnvWithString,
    DiscreteActionConvMockEnv,
    DiscreteActionConvMockEnvNumpy,
    DiscreteActionVecMockEnv,
    DummyModelBasedEnvBase,
    EnvWithMetadata,
    HeterogeneousCountingEnv,
    HistoryTransform,
    MockBatchedLockedEnv,
    MockBatchedUnLockedEnv,
    MockSerialEnv,
    MultiKeyCountingEnv,
    NestedCountingEnv,
    Str2StrEnv,
)


class _DelayedCountingEnv(CountingEnv):
    def __init__(self, *args, delay: float, **kwargs):
        self.delay = delay
        super().__init__(*args, **kwargs)

    def _reset(self, tensordict, **kwargs):
        threading.Event().wait(self.delay)
        return super()._reset(tensordict, **kwargs)

    def _step(self, tensordict):
        threading.Event().wait(self.delay)
        return super()._step(tensordict)


def _rewarded_counting_env(index: int) -> TransformedEnv:
    """A CountingEnv whose reward is ``index + 1`` at every step and which is done after 3 steps."""
    return TransformedEnv(
        CountingEnv(max_steps=3, start_val=index),
        RewardScaling(loc=float(index + 1), scale=1.0),
    )


class _DifferentSpecCountingEnv(CountingEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observation_spec = Composite(
            observation=Unbounded(
                (*self.batch_size, 5),
                dtype=torch.int32,
                device=self.device,
            ),
            shape=self.batch_size,
            device=self.device,
        )


class _NestedSpecCountingEnv(CountingEnv):
    def __init__(self, *args, obs_dim: int = 5, **kwargs):
        super().__init__(*args, **kwargs)
        self.observation_spec = Composite(
            nested=Composite(
                observation=Unbounded(
                    (*self.batch_size, obs_dim),
                    dtype=torch.int32,
                    device=self.device,
                ),
                shape=self.batch_size,
                device=self.device,
            ),
            shape=self.batch_size,
            device=self.device,
        )


def _round_robin_affinity(env_index, *, cpus):
    return (cpus[env_index % len(cpus)],)


def _counting_env_with_affinity_report(env_index, reports):
    reports.put((env_index, os.sched_getaffinity(0)))
    return CountingEnv()


def _wait_and_rebuild_blocking_env_maker(release_file):
    # Poll a file rather than wait on a multiprocessing.Event: the parent may
    # terminate this worker while it waits, which would leave the lock of the
    # event held.
    for _ in range(600):
        if os.path.exists(release_file):
            break
        threading.Event().wait(0.1)
    return _BlockingEnvMaker(release_file)


class _BlockingEnvMaker:
    """Makes a CountingEnv. The worker process that receives it blocks until ``release_file`` exists."""

    def __init__(self, release_file):
        self.release_file = release_file

    def __reduce__(self):
        # Runs in the worker when it unpickles its arguments, before it sets its
        # CPU affinity.
        return _wait_and_rebuild_blocking_env_maker, (self.release_file,)

    def __call__(self):
        return CountingEnv()


def _release_after_other_workers_exit(env, num_workers, release_file):
    for _ in range(600):
        processes = getattr(env, "threads", [])
        if len(processes) == num_workers and all(
            process.exitcode is not None for process in processes[1:]
        ):
            # Leave the parent several liveness checks (one every 0.1 s) to see
            # the exits before worker 0 posts its status.
            threading.Event().wait(0.5)
            break
        threading.Event().wait(0.1)
    open(release_file, "w").close()


class _ManyKeysCountingEnv(CountingEnv):
    """A CountingEnv with many observation keys.

    A single pickled result of this env comfortably exceeds the OS pipe
    capacity (16KB on macOS, 64KB on Linux) even though every tensor is
    reduced to a small shared-memory handle: with 256 keys, one result pair
    of ``step_and_maybe_reset`` pickles to roughly 90KB.
    """

    _NUM_EXTRA_KEYS = 256

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for index in range(self._NUM_EXTRA_KEYS):
            self.observation_spec[f"obs{index}"] = Unbounded(
                (*self.batch_size, 1), dtype=torch.float32
            )

    def _fill_extra_keys(self, tensordict):
        for index in range(self._NUM_EXTRA_KEYS):
            tensordict.set(f"obs{index}", torch.zeros(*self.batch_size, 1))
        return tensordict

    def _reset(self, tensordict, **kwargs):
        return self._fill_extra_keys(super()._reset(tensordict, **kwargs))

    def _step(self, tensordict):
        return self._fill_extra_keys(super()._step(tensordict))


class _PixelCountingEnv(CountingEnv):
    """A counting env with the pixel payload from the mmap regression."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observation_spec["pixels"] = Unbounded(
            (*self.batch_size, 3, 64, 64), dtype=torch.uint8
        )

    def _fill_pixels(self, tensordict):
        tensordict.set(
            "pixels",
            torch.zeros(*self.batch_size, 3, 64, 64, dtype=torch.uint8),
        )
        return tensordict

    def _reset(self, tensordict, **kwargs):
        return self._fill_pixels(super()._reset(tensordict, **kwargs))

    def _step(self, tensordict):
        return self._fill_pixels(super()._step(tensordict))


def test_callable_metadata_env_closes_when_extraction_fails(monkeypatch):
    env = ContinuousActionVecMockEnv()
    closed = False

    def fake_tensordict():
        raise RuntimeError("metadata extraction failed")

    def close(*, raise_if_closed: bool = True):
        nonlocal closed
        closed = True

    monkeypatch.setattr(env, "fake_tensordict", fake_tensordict)
    monkeypatch.setattr(env, "close", close)

    with pytest.raises(RuntimeError, match="metadata extraction failed"):
        get_env_metadata(lambda: env)
    assert closed


@pytest.mark.parametrize(
    "envclass",
    [
        EnvWithMetadata,
        ContinuousActionConvMockEnv,
        ContinuousActionConvMockEnvNumpy,
        ContinuousActionVecMockEnv,
        CountingBatchedEnv,
        CountingEnv,
        DiscreteActionConvMockEnv,
        DiscreteActionConvMockEnvNumpy,
        DiscreteActionVecMockEnv,
        partial(
            DummyModelBasedEnvBase, world_model=TestModelBasedEnvBase.world_model()
        ),
        MockBatchedLockedEnv,
        MockBatchedUnLockedEnv,
        MockSerialEnv,
        NestedCountingEnv,
        HeterogeneousCountingEnv,
        MultiKeyCountingEnv,
        Str2StrEnv,
    ],
)
def test_mocking_envs(envclass):
    with set_capture_non_tensor_stack(False):
        env = envclass()
        with pytest.warns(UserWarning, match="model based") if isinstance(
            env, DummyModelBasedEnvBase
        ) else contextlib.nullcontext():
            env.set_seed(100)
        reset = env.reset()
        _ = env.rand_step(reset)
        r = env.rollout(3)
        with pytest.warns(UserWarning, match="model based") if isinstance(
            env, DummyModelBasedEnvBase
        ) else contextlib.nullcontext():
            check_env_specs(env, seed=100, return_contiguous=False)


# fen strings for board positions generated with:
# https://lichess.org/editor
@pytest.mark.skipif(not _has_chess, reason="chess not found")
class TestChessEnv:
    @pytest.mark.parametrize("include_pgn", [False, True])
    @pytest.mark.parametrize("include_fen", [False, True])
    @pytest.mark.parametrize("stateful", [False, True])
    @pytest.mark.parametrize("include_hash", [False, True])
    @pytest.mark.parametrize("include_san", [False, True])
    def test_env(self, stateful, include_pgn, include_fen, include_hash, include_san):
        with pytest.raises(
            RuntimeError, match="At least one state representation"
        ) if not stateful and not include_pgn and not include_fen else contextlib.nullcontext():
            env = ChessEnv(
                stateful=stateful,
                include_pgn=include_pgn,
                include_fen=include_fen,
                include_hash=include_hash,
                include_san=include_san,
            )
            # Because we always use mask_actions=True
            assert isinstance(env, TransformedEnv)
            check_env_specs(env)
            if include_hash:
                if include_fen:
                    assert "fen_hash" in env.observation_spec.keys()
                if include_pgn:
                    assert "pgn_hash" in env.observation_spec.keys()
                if include_san:
                    assert "san_hash" in env.observation_spec.keys()

    # Test that `include_hash_inv=True` allows us to specify the board state
    # with just the "fen_hash" or "pgn_hash", not "fen" or "pgn", when taking a
    # step in the env.
    @pytest.mark.parametrize(
        "include_fen,include_pgn",
        [[True, False], [False, True]],
    )
    @pytest.mark.parametrize("stateful", [True, False])
    def test_env_hash_inv(self, include_fen, include_pgn, stateful):
        env = ChessEnv(
            include_fen=include_fen,
            include_pgn=include_pgn,
            include_hash=True,
            include_hash_inv=True,
            stateful=stateful,
        )
        env.check_env_specs()

        def exclude_fen_and_pgn(td):
            td = td.exclude("fen")
            td = td.exclude("pgn")
            return td

        td0 = env.reset()

        if include_fen:
            env_check_fen = ChessEnv(
                include_fen=True,
                stateful=stateful,
            )

        if include_pgn:
            env_check_pgn = ChessEnv(
                include_pgn=True,
                stateful=stateful,
            )

        for _ in range(8):
            td1 = env.rand_step(exclude_fen_and_pgn(td0.clone()))

            # Confirm that fen/pgn was not used to determine the board state
            assert "fen" not in td1.keys()
            assert "pgn" not in td1.keys()

            if include_fen:
                assert (td1["fen_hash"] == td0["fen_hash"]).all()
                assert "fen" in td1["next"]

                # Check that if we start in the same board state and perform the
                # same action in an env that does not use hashes, we obtain the
                # same next board state. This confirms that we really can
                # successfully specify the board state with a hash.
                td0_check = td1.clone().exclude("next").update({"fen": td0["fen"]})
                assert (
                    env_check_fen.step(td0_check)["next", "fen"] == td1["next", "fen"]
                )

            if include_pgn:
                assert (td1["pgn_hash"] == td0["pgn_hash"]).all()
                assert "pgn" in td1["next"]

                td0_check = td1.clone().exclude("next").update({"pgn": td0["pgn"]})
                assert (
                    env_check_pgn.step(td0_check)["next", "pgn"] == td1["next", "pgn"]
                )

            td0 = td1["next"]

    @pytest.mark.skipif(not _has_tv, reason="torchvision not found.")
    @pytest.mark.skipif(not _has_cairosvg, reason="cairosvg not found.")
    @pytest.mark.parametrize("stateful", [False, True])
    def test_chess_rendering(self, stateful):
        env = ChessEnv(stateful=stateful, include_fen=True, pixels=True)
        env.check_env_specs()
        r = env.rollout(3)
        assert "pixels" in r

    def test_pgn_bijectivity(self):
        np.random.seed(0)
        pgn = ChessEnv._PGN_RESTART
        board = ChessEnv._pgn_to_board(pgn)
        pgn_prev = pgn
        for _ in range(10):
            moves = list(board.legal_moves)
            move = np.random.choice(moves)
            board.push(move)
            pgn_move = ChessEnv._board_to_pgn(board)
            assert pgn_move != pgn_prev
            assert pgn_move == ChessEnv._board_to_pgn(ChessEnv._pgn_to_board(pgn_move))
            assert pgn_move == ChessEnv._add_move_to_pgn(pgn_prev, move)
            pgn_prev = pgn_move

    def test_consistency(self):
        env0_stateful = ChessEnv(stateful=True, include_pgn=True, include_fen=True)
        env1_stateful = ChessEnv(stateful=True, include_pgn=False, include_fen=True)
        env2_stateful = ChessEnv(stateful=True, include_pgn=True, include_fen=False)
        env0_stateless = ChessEnv(stateful=False, include_pgn=True, include_fen=True)
        env1_stateless = ChessEnv(stateful=False, include_pgn=False, include_fen=True)
        env2_stateless = ChessEnv(stateful=False, include_pgn=True, include_fen=False)
        torch.manual_seed(0)
        r1_stateless = env1_stateless.rollout(50, break_when_any_done=False)
        torch.manual_seed(0)
        r1_stateful = env1_stateful.rollout(50, break_when_any_done=False)
        torch.manual_seed(0)
        r2_stateless = env2_stateless.rollout(50, break_when_any_done=False)
        torch.manual_seed(0)
        r2_stateful = env2_stateful.rollout(50, break_when_any_done=False)
        torch.manual_seed(0)
        r0_stateless = env0_stateless.rollout(50, break_when_any_done=False)
        torch.manual_seed(0)
        r0_stateful = env0_stateful.rollout(50, break_when_any_done=False)
        assert (r0_stateless["action"] == r1_stateless["action"]).all()
        assert (r0_stateless["action"] == r2_stateless["action"]).all()
        assert (r0_stateless["action"] == r0_stateful["action"]).all()
        assert (r1_stateless["action"] == r1_stateful["action"]).all()
        assert (r2_stateless["action"] == r2_stateful["action"]).all()

    @pytest.mark.parametrize(
        "include_fen,include_pgn", [[True, False], [False, True], [True, True]]
    )
    @pytest.mark.parametrize("stateful", [False, True])
    def test_san(self, stateful, include_fen, include_pgn):
        torch.manual_seed(0)
        env = ChessEnv(
            stateful=stateful,
            include_pgn=include_pgn,
            include_fen=include_fen,
            include_san=True,
        )
        r = env.rollout(100, break_when_any_done=False)
        sans = r["next", "san"]
        actions = [env.san_moves.index(san) for san in sans]
        i = 0

        def policy(td):
            nonlocal i
            td["action"] = actions[i]
            i += 1
            return td

        r2 = env.rollout(100, policy=policy, break_when_any_done=False)
        assert_allclose_td(r, r2)

    @pytest.mark.parametrize(
        "include_fen,include_pgn", [[True, False], [False, True], [True, True]]
    )
    @pytest.mark.parametrize("stateful", [False, True])
    def test_rollout(self, stateful, include_pgn, include_fen):
        torch.manual_seed(0)
        env = ChessEnv(
            stateful=stateful, include_pgn=include_pgn, include_fen=include_fen
        )
        r = env.rollout(500, break_when_any_done=False)
        assert r.shape == (500,)

    @pytest.mark.parametrize(
        "include_fen,include_pgn", [[True, False], [False, True], [True, True]]
    )
    @pytest.mark.parametrize("stateful", [False, True])
    def test_reset_white_to_move(self, stateful, include_pgn, include_fen):
        env = ChessEnv(
            stateful=stateful, include_pgn=include_pgn, include_fen=include_fen
        )
        fen = "5k2/4r3/8/8/8/1Q6/2K5/8 w - - 0 1"
        td = env.reset(TensorDict({"fen": fen}), set_state=True)
        if include_fen:
            assert td["fen"] == fen
            assert env.board.fen() == fen
        assert td["turn"] == env.lib.WHITE
        assert not td["done"]

    @pytest.mark.parametrize("include_fen,include_pgn", [[True, False], [True, True]])
    @pytest.mark.parametrize("stateful", [False, True])
    def test_reset_black_to_move(self, stateful, include_pgn, include_fen):
        env = ChessEnv(
            stateful=stateful, include_pgn=include_pgn, include_fen=include_fen
        )
        fen = "5k2/4r3/8/8/8/1Q6/2K5/8 b - - 0 1"
        td = env.reset(TensorDict({"fen": fen}), set_state=True)
        assert td["fen"] == fen
        assert env.board.fen() == fen
        assert td["turn"] == env.lib.BLACK
        assert not td["done"]

    @pytest.mark.parametrize("include_fen,include_pgn", [[True, False], [True, True]])
    @pytest.mark.parametrize("stateful", [False, True])
    def test_reset_done_error(self, stateful, include_pgn, include_fen):
        env = ChessEnv(
            stateful=stateful, include_pgn=include_pgn, include_fen=include_fen
        )
        fen = "1R3k2/2R5/8/8/8/8/2K5/8 b - - 0 1"
        with pytest.raises(ValueError) as e_info:
            env.reset(TensorDict({"fen": fen}), set_state=True)

        assert "Cannot reset to a fen that is a gameover state" in str(e_info)

    @pytest.mark.parametrize("reset_without_fen", [False, True])
    @pytest.mark.parametrize(
        "endstate", ["white win", "black win", "stalemate", "50 move", "insufficient"]
    )
    @pytest.mark.parametrize("include_pgn", [False, True])
    @pytest.mark.parametrize("include_fen", [True])
    @pytest.mark.parametrize("stateful", [False, True])
    def test_reward(
        self, stateful, reset_without_fen, endstate, include_pgn, include_fen
    ):
        if stateful and reset_without_fen:
            # reset_without_fen is only used for stateless env
            return

        env = ChessEnv(
            stateful=stateful, include_pgn=include_pgn, include_fen=include_fen
        )

        if endstate == "white win":
            fen = "5k2/2R5/8/8/8/1R6/2K5/8 w - - 0 1"
            expected_turn = env.lib.WHITE
            move = "Rb8#"
            expected_reward = 1
            expected_done = True

        elif endstate == "black win":
            fen = "5k2/6r1/8/8/8/8/7r/1K6 b - - 0 1"
            expected_turn = env.lib.BLACK
            move = "Rg1#"
            expected_reward = 1
            expected_done = True

        elif endstate == "stalemate":
            fen = "5k2/6r1/8/8/8/8/7r/K7 b - - 0 1"
            expected_turn = env.lib.BLACK
            move = "Rb7"
            expected_reward = 0.5
            expected_done = True

        elif endstate == "insufficient":
            fen = "5k2/8/8/8/3r4/2K5/8/8 w - - 0 1"
            expected_turn = env.lib.WHITE
            move = "Kxd4"
            expected_reward = 0.5
            expected_done = True

        elif endstate == "50 move":
            fen = "5k2/8/1R6/8/6r1/2K5/8/8 b - - 99 123"
            expected_turn = env.lib.BLACK
            move = "Kf7"
            expected_reward = 0.5
            expected_done = True

        elif endstate == "not_done":
            fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
            expected_turn = env.lib.WHITE
            move = "e4"
            expected_reward = 0
            expected_done = False

        else:
            raise RuntimeError(f"endstate not supported: {endstate}")

        if reset_without_fen:
            td = TensorDict({"fen": fen})
        else:
            td = env.reset(TensorDict({"fen": fen}), set_state=True)
            assert td["turn"] == expected_turn

        td["action"] = env._san_moves.index(move)
        td = env.step(td)["next"]
        assert td["done"] == expected_done
        assert td["reward"] == expected_reward
        assert td["turn"] == (not expected_turn)

    @pytest.mark.skipif(not _has_transformers, reason="transformers required")
    def test_chess_tokenized(self):
        env = ChessEnv(include_fen=True, stateful=True, include_san=True)
        assert isinstance(env.observation_spec["fen"], NonTensor)
        env = env.append_transform(
            Tokenizer(in_keys=["fen"], out_keys=["fen_tokenized"])
        )
        assert isinstance(env.observation_spec["fen"], NonTensor)
        env.transform.transform_output_spec(env.base_env.output_spec)
        env.transform.transform_input_spec(env.base_env.input_spec)
        r = env.rollout(10, return_contiguous=False)
        assert "fen_tokenized" in r
        assert "fen" in r
        assert "fen_tokenized" in r["next"]
        assert "fen" in r["next"]
        ftd = env.fake_tensordict()
        assert "fen_tokenized" in ftd
        assert "fen" in ftd
        assert "fen_tokenized" in ftd["next"]
        assert "fen" in ftd["next"]
        env.check_env_specs()

    @pytest.mark.parametrize("stateful", [False, True])
    @pytest.mark.parametrize("include_san", [False, True])
    def test_env_reset_with_hash(self, stateful, include_san):
        env = ChessEnv(
            include_fen=True,
            include_hash=True,
            include_hash_inv=True,
            stateful=stateful,
            include_san=include_san,
        )
        cases = [
            # (fen, num_legal_moves)
            ("5R1k/8/8/8/6R1/8/8/5K2 b - - 0 1", 1),
            ("8/8/2kq4/4K3/1R3Q2/8/8/8 w - - 0 1", 2),
            ("6R1/8/8/4rq2/3pPk2/5n2/8/2B1R2K b - e3 0 1", 2),
        ]
        for fen, num_legal_moves in cases:
            # Load the state by fen.
            td = env.reset(TensorDict({"fen": fen}), set_state=True)
            assert td["fen"] == fen
            assert td["action_mask"].sum() == num_legal_moves
            # Reset to initial state just to make sure that the next reset
            # actually changes the state.
            assert env.reset()["action_mask"].sum() == 20
            # Load the state by fen hash and make sure it gives the same output
            # as before.
            td_check = env.reset(td.select("fen_hash"), set_state=True)
            assert (td_check == td).all()

    @pytest.mark.parametrize("include_fen", [False, True])
    @pytest.mark.parametrize("include_pgn", [False, True])
    @pytest.mark.parametrize("stateful", [False, True])
    @pytest.mark.parametrize("mask_actions", [False, True])
    def test_all_actions(self, include_fen, include_pgn, stateful, mask_actions):
        if not stateful and not include_fen and not include_pgn:
            # pytest.skip("fen or pgn must be included if not stateful")
            return

        env = ChessEnv(
            include_fen=include_fen,
            include_pgn=include_pgn,
            stateful=stateful,
            mask_actions=mask_actions,
        )
        td = env.reset()

        if not mask_actions:
            with pytest.raises(RuntimeError, match="Cannot generate legal actions"):
                env.all_actions()
            return

        # Choose random actions from the output of `all_actions`
        for _ in range(100):
            if stateful:
                all_actions = env.all_actions()
            else:
                # Reset theinitial state first, just to make sure
                # `all_actions` knows how to get the board state from the input.
                env.reset()
                all_actions = env.all_actions(td.clone())

            # Choose some random actions and make sure they match exactly one of
            # the actions from `all_actions`. This part is not tested when
            # `mask_actions == False`, because `rand_action` can pick illegal
            # actions in that case.
            if mask_actions:
                td_act = td.clone()
                for _ in range(10):
                    rand_action = env.rand_action(td_act)
                    assert (rand_action["action"] == all_actions["action"]).sum() == 1

            action_idx = torch.randint(0, all_actions.shape[0], ()).item()
            chosen_action = all_actions[action_idx]
            td = env.step(td.update(chosen_action))["next"]

            if td["done"]:
                td = env.reset()

    @pytest.mark.parametrize(
        "state_key,state",
        [
            ("fen", "5R1k/8/8/8/6R1/8/8/5K2 b - - 0 1"),
            (
                "pgn",
                """[Event "?"]
[Site "?"]
[Date "????.??.??"]
[Round "?"]
[White "?"]
[Black "?"]
[Result "*"]

1. Na3 c6 2. Nc4 c5 3. Nd6+ *""",
            ),
        ],
    )
    def test_rand_action_honors_input_state(self, state_key, state):
        # Both positions have one legal move that is illegal at the start.
        # Pickle round-tripping also exercises the sampler installed on the
        # public TransformedEnv wrapper.
        env = ChessEnv(
            stateful=False,
            include_fen=state_key == "fen",
            include_pgn=state_key == "pgn",
            mask_actions=True,
        )
        env.reset()
        env = pickle.loads(pickle.dumps(env))
        td = TensorDict({state_key: state})
        rand_action = env.rand_action(td.clone())
        all_actions = env.all_actions(td.clone())
        assert (rand_action["action"] == all_actions["action"]).sum() == 1

        # A supplied mask must also override the stale start-position mask.
        mask = torch.zeros_like(env.reset()["action_mask"])
        mask[all_actions["action"]] = True
        rand_action = env.rand_action(TensorDict({"action_mask": mask}))
        assert (rand_action["action"] == all_actions["action"]).sum() == 1


@pytest.mark.parametrize("device", [None, *get_default_devices()])
@pytest.mark.parametrize("env_device", [None, *get_default_devices()])
class TestPartialSteps:
    @pytest.mark.parametrize("use_buffers", [False, True])
    def test_parallel_partial_steps(
        self, use_buffers, device, env_device, maybe_fork_ParallelEnv
    ):
        with torch.device(device) if device is not None else contextlib.nullcontext():
            penv = maybe_fork_ParallelEnv(
                4,
                lambda: CountingEnv(max_steps=10, start_val=2, device=env_device),
                use_buffers=use_buffers,
                device=device,
            )
            try:
                td = penv.reset()
                psteps = torch.zeros(4, dtype=torch.bool)
                psteps[[1, 3]] = True
                td.set("_step", psteps)

                td.set("action", penv.full_action_spec[penv.action_key].one())
                td = penv.step(td)
                assert_allclose_td(td[0].get("next"), td[0], intersection=True)
                assert (td[1].get("next") != 0).any()
                assert_allclose_td(td[2].get("next"), td[2], intersection=True)
                assert (td[3].get("next") != 0).any()
            finally:
                penv.close()
                del penv

    @pytest.mark.parametrize("use_buffers", [False, True])
    def test_parallel_partial_step_and_maybe_reset(
        self, use_buffers, device, env_device, maybe_fork_ParallelEnv
    ):
        with torch.device(device) if device is not None else contextlib.nullcontext():
            penv = maybe_fork_ParallelEnv(
                4,
                lambda: CountingEnv(max_steps=10, start_val=2, device=env_device),
                use_buffers=use_buffers,
                device=device,
            )
            try:
                td = penv.reset()
                psteps = torch.zeros(4, dtype=torch.bool, device=td.get("done").device)
                psteps[[1, 3]] = True
                td.set("_step", psteps)

                td.set("action", penv.full_action_spec[penv.action_key].one())
                td, tdreset = penv.step_and_maybe_reset(td)
                assert_allclose_td(td[0].get("next"), td[0], intersection=True)
                assert (td[1].get("next") != 0).any()
                assert_allclose_td(td[2].get("next"), td[2], intersection=True)
                assert (td[3].get("next") != 0).any()
            finally:
                penv.close()
                del penv

    @pytest.mark.parametrize("use_buffers", [False, True])
    def test_serial_partial_steps(self, use_buffers, device, env_device):
        with torch.device(device) if device is not None else contextlib.nullcontext():
            penv = SerialEnv(
                4,
                lambda: CountingEnv(max_steps=10, start_val=2, device=env_device),
                use_buffers=use_buffers,
                device=device,
            )
            try:
                td = penv.reset()
                psteps = torch.zeros(4, dtype=torch.bool)
                psteps[[1, 3]] = True
                td.set("_step", psteps)

                td.set("action", penv.full_action_spec[penv.action_key].one())
                td = penv.step(td)
                assert_allclose_td(td[0].get("next"), td[0], intersection=True)
                assert (td[1].get("next") != 0).any()
                assert_allclose_td(td[2].get("next"), td[2], intersection=True)
                assert (td[3].get("next") != 0).any()
            finally:
                penv.close()
                del penv

    @pytest.mark.parametrize("use_buffers", [False, True])
    def test_serial_partial_step_and_maybe_reset(self, use_buffers, device, env_device):
        with torch.device(device) if device is not None else contextlib.nullcontext():
            penv = SerialEnv(
                4,
                lambda: CountingEnv(max_steps=10, start_val=2, device=env_device),
                use_buffers=use_buffers,
                device=device,
            )
            td = penv.reset()
            psteps = torch.zeros(4, dtype=torch.bool)
            psteps[[1, 3]] = True
            td.set("_step", psteps)

            td.set("action", penv.full_action_spec[penv.action_key].one())
            td = penv.step(td)
            assert_allclose_td(td[0].get("next"), td[0], intersection=True)
            assert (td[1].get("next") != 0).any()
            assert_allclose_td(td[2].get("next"), td[2], intersection=True)
            assert (td[3].get("next") != 0).any()

    def test_batch_locked_partial_steps_all_false(self, device, env_device):
        # Regression test: EnvBase.step on a batch-locked env receiving an
        # all-False "_step" mask must skip _step entirely and return the skip
        # tensordict instead of raising.
        with torch.device(device) if device is not None else contextlib.nullcontext():
            env = CountingEnv(
                max_steps=10, start_val=2, batch_size=(4,), device=env_device
            )
            assert env.batch_locked
            td = env.reset()
            td.set("_step", torch.zeros(4, dtype=torch.bool, device=td.device))
            td.set("action", env.full_action_spec[env.action_key].one())
            td = env.step(td)
            # every step was skipped: observations carry over, reward is zeroed
            # and the counter never advanced
            assert_allclose_td(td.get("next"), td, intersection=True)
            assert (td["next", "observation"] == 2).all()
            assert (td["next", "reward"] == 0).all()
            assert (env.count == 2).all()


class TestEnvWithHistory:
    @pytest.fixture(autouse=True, scope="class")
    def set_capture(self):
        with set_capture_non_tensor_stack(False), set_auto_unwrap_transformed_env(
            False
        ):
            yield
        return

    def _make_env(self, device, max_steps=10):
        return CountingEnv(device=device, max_steps=max_steps).append_transform(
            HistoryTransform()
        )

    def _make_skipping_env(self, device, max_steps=10):
        env = self._make_env(device=device, max_steps=max_steps)
        # skip every 3 steps
        env = env.append_transform(
            ConditionalSkip(lambda td: ((td["step_count"] % 3) == 2))
        )
        env = TransformedEnv(env, StepCounter())
        return env

    @pytest.mark.parametrize("device", [None, "cpu"])
    def test_env_history_base(self, device):
        env = self._make_env(device)
        env.check_env_specs()

    @pytest.mark.parametrize("device", [None, "cpu"])
    def test_skipping_history_env(self, device):
        env = self._make_skipping_env(device)
        env.check_env_specs()
        r = env.rollout(100)

    @pytest.mark.parametrize("device_env", [None, "cpu"])
    @pytest.mark.parametrize("device", [None, "cpu"])
    @pytest.mark.parametrize("batch_cls", [SerialEnv, "parallel"])
    @pytest.mark.parametrize("consolidate", [False, True])
    def test_env_history_base_batched(
        self, device, device_env, batch_cls, maybe_fork_ParallelEnv, consolidate
    ):
        if batch_cls == "parallel":
            batch_cls = maybe_fork_ParallelEnv
        env = batch_cls(
            2,
            lambda: self._make_env(device_env),
            device=device,
            consolidate=consolidate,
        )
        try:
            assert not env._use_buffers
            env.check_env_specs(break_when_any_done="both")
        finally:
            env.close(raise_if_closed=False)

    @pytest.mark.parametrize("device_env", [None, "cpu"])
    @pytest.mark.parametrize("device", [None, "cpu"])
    @pytest.mark.parametrize("batch_cls", [SerialEnv, "parallel"])
    @pytest.mark.parametrize("consolidate", [False, True])
    def test_skipping_history_env_batched(
        self, device, device_env, batch_cls, maybe_fork_ParallelEnv, consolidate
    ):
        if batch_cls == "parallel":
            batch_cls = maybe_fork_ParallelEnv
        env = batch_cls(
            2,
            lambda: self._make_skipping_env(device_env),
            device=device,
            consolidate=consolidate,
        )
        try:
            env.check_env_specs()
        finally:
            env.close(raise_if_closed=False)

    @pytest.mark.parametrize("device_env", [None, "cpu"])
    @pytest.mark.parametrize("collector_cls", [Collector])
    def test_env_history_base_collector(self, device_env, collector_cls):
        env = self._make_env(device_env)
        collector = collector_cls(
            env, RandomPolicy(env.full_action_spec), total_frames=35, frames_per_batch=5
        )
        for d in collector:
            for i in range(d.shape[0] - 1):
                assert (
                    d[i + 1]["history"].content[0] == d[i]["next", "history"].content[0]
                )

    @pytest.mark.parametrize("device_env", [None, "cpu"])
    @pytest.mark.parametrize("collector_cls", [Collector])
    def test_skipping_history_env_collector(self, device_env, collector_cls):
        env = self._make_skipping_env(device_env, max_steps=10)
        collector = collector_cls(
            env,
            lambda td: td.update(env.full_action_spec.one()),
            total_frames=35,
            frames_per_batch=5,
        )
        length = None
        count = 1
        for d in collector:
            for k in range(1, 5):
                if len(d[k]["history"].content) == 2:
                    count = 1
                    continue
                if count % 3 == 2:
                    assert (
                        d[k]["next", "history"].content
                        == d[k - 1]["next", "history"].content
                    ), (d["next", "history"].content, k, count)
                else:
                    assert d[k]["next", "history"].content[-1] == str(
                        int(d[k - 1]["next", "history"].content[-1]) + 1
                    ), (d["next", "history"].content, k, count)
                count += 1
            count += 1


class TestAsyncEnvPool:
    def make_env(self, *, makers, backend):
        return AsyncEnvPool(makers, backend=backend)

    @pytest.fixture(scope="module")
    def make_envs(self):
        yield [
            partial(CountingEnv),
            partial(CountingEnv),
            partial(CountingEnv),
            partial(CountingEnv),
        ]

    @pytest.mark.parametrize(
        ("backend", "envs_per_worker"),
        [("multiprocessing", 1), ("multiprocessing", 3), ("threading", 1)],
    )
    def test_specs(self, backend, envs_per_worker, make_envs):
        env = AsyncEnvPool(make_envs, backend=backend, envs_per_worker=envs_per_worker)
        assert env.batch_size == (4,)
        try:
            if backend == "multiprocessing":
                with patch.object(
                    type(env.input_queue[0]), "put", side_effect=AssertionError
                ):
                    assert env.env_batch_sizes == [torch.Size([])] * 4
            else:
                assert env.env_batch_sizes == [torch.Size([])] * 4
            r = env.reset()
            assert r.shape == env.shape
            s = env.rand_step(r)
            assert s.shape == env.shape
            env.check_env_specs(break_when_any_done="both")
            sample_child = make_envs[0]()
            assert env.observation_spec_unbatched == sample_child.observation_spec
            assert env.action_spec_unbatched == sample_child.action_spec
        finally:
            env._maybe_shutdown()

    @pytest.mark.parametrize(
        ("backend", "exchange"),
        [
            ("threading", "queue"),
            ("multiprocessing", "queue"),
            ("multiprocessing", "shm"),
        ],
    )
    @set_capture_non_tensor_stack(False)
    def test_route_batched_children(self, backend, exchange):
        makers = [
            partial(CountingEnv, batch_size=(2, 3), start_val=i, max_steps=100)
            for i in range(3)
        ]
        with contextlib.closing(
            AsyncEnvPool(makers, backend=backend, exchange=exchange)
        ) as pool:
            rollout = pool.rollout(3, policy=CountingEnvCountPolicy(pool.action_spec))
            expected = torch.arange(3).view(3, 1, 1, 1) + torch.arange(1, 4)
            assert (rollout["next", "observation"].squeeze(-1) == expected).all()

            pool.async_reset_send(env_index=[0, 2])
            subset = pool.async_reset_recv(min_get=2)[[1, 0]]
            subset["action"] = subset["observation"] + 1
            pool.async_step_send(subset)
            steps = pool.async_step_recv(min_get=2)
            assert (steps["next", "observation"][0] == 1).all()
            assert (steps["next", "observation"][1] == 5).all()

            pool.async_reset_send(env_index=np.int64(1))
            child = pool.async_reset_recv(env_index=np.int64(1))
            child["action"] = torch.ones_like(child["observation"])
            pool.async_step_send(child)
            step = pool.async_step_recv()
            assert (step["next", "observation"] == 2).all()

    def test_invalid_child_routes_leave_workers_available(self):
        with contextlib.closing(
            AsyncEnvPool(
                [partial(CountingEnv, batch_size=(2,))] * 2, backend="threading"
            )
        ) as pool:
            batch = pool.reset()
            for ids in ([0], [0, 0], [0, 2], [-1, 0], [0.0, 1.0]):
                with pytest.raises(ValueError):
                    pool.async_reset_send(batch, env_index=ids)
            with pytest.raises(ValueError, match="child batch shape"):
                pool.async_reset_send(batch[:, :1], env_index=[0, 1])
            mixed = [[0, 1], [1, 1]]
            for routes in (torch.tensor(mixed), NonTensorStack.from_list(mixed)):
                with pytest.raises(ValueError, match="same"):
                    pool.async_reset_send(batch.set("env_index", routes))
            pool.async_reset_send(batch, env_index=[0, 1])
            assert (pool.async_reset_recv(min_get=2)["observation"] == 0).all()

    @pytest.mark.parametrize(
        ("backend", "stack"), [("threading", "dense"), ("multiprocessing", "lazy")]
    )
    @set_capture_non_tensor_stack(True)
    def test_dynamic_child_round_trip(self, backend, stack):
        with contextlib.closing(
            AsyncEnvPool(
                [MockBatchedLockedEnv, MockBatchedUnLockedEnv],
                backend=backend,
                exchange="queue",
                stack=stack,
            )
        ) as pool:
            child = (
                TensorDict.lazy_stack([TensorDict({}, [])])
                if stack == "lazy"
                else TensorDict({}, [1])
            )
            with pytest.raises(ValueError, match="child batch shape"):
                pool.async_reset_send(child, env_index=0)
            pool.async_reset_send(child, env_index=1)
            child = pool.async_reset_recv(env_index=1)
            child.refine_names("env_index")
            child["action"] = torch.ones_like(child["observation"])
            pool.async_step_send(child)
            batch = pool.async_step_recv()
            torch.testing.assert_close(
                batch["next", "observation"], torch.ones(1, 1, 1)
            )
            batch = batch.exclude("next").rename("pool", "lane")
            pool.async_step_send(batch)
            batch = pool.async_step_recv()
            torch.testing.assert_close(
                batch["next", "observation"], torch.full((1, 1, 1), 2.0)
            )
            pool.async_step_send(batch[0].exclude("next"))
            torch.testing.assert_close(
                pool.async_step_recv()["next", "observation"],
                torch.full((1, 1, 1), 3.0),
            )

    @set_capture_non_tensor_stack(False)
    def test_route_broadcast_over_empty_child_dimension(self):
        with contextlib.closing(
            AsyncEnvPool(
                [partial(CountingEnv, batch_size=(2, 0))] * 2, backend="threading"
            )
        ) as pool:
            batch = pool.reset()
            pool.async_reset_send(batch)
            result = pool.async_reset_recv(min_get=2)
            assert result.batch_size == (2, 2, 0)
            assert [row.data for row in result.get("env_index").unbind(0)] == [0, 1]

    @pytest.mark.parametrize("backend", ["threading", "multiprocessing"])
    def test_heterogeneous_child_specs_unbatched_raises(self, backend):
        env = AsyncEnvPool(
            [partial(CountingEnv), partial(_DifferentSpecCountingEnv)],
            backend=backend,
        )
        try:
            with pytest.raises(
                ValueError,
                match="Cannot compute a single unbatched spec because child environment 1",
            ):
                _ = env.observation_spec_unbatched

            with pytest.raises(
                ValueError,
                match="Cannot compute a single unbatched spec because child environment 1",
            ):
                _ = env.full_observation_spec_unbatched
        finally:
            env._maybe_shutdown()

        nested_env = AsyncEnvPool(
            [
                partial(_NestedSpecCountingEnv, obs_dim=5),
                partial(_NestedSpecCountingEnv, obs_dim=1),
            ],
            backend=backend,
        )
        try:
            assert ("nested", "observation") in nested_env.observation_spec
            assert ("nested", "missing") not in nested_env.observation_spec
            with pytest.raises(
                ValueError,
                match="Cannot compute a single unbatched spec because child environment 1",
            ):
                _ = nested_env.observation_spec_unbatched
        finally:
            nested_env._maybe_shutdown()

    @pytest.mark.skipif(
        not hasattr(os, "sched_setaffinity"),
        reason="CPU affinity requires Linux",
    )
    @pytest.mark.parametrize("envs_per_worker", [1, 3])
    def test_worker_affinity_callable(self, make_envs, envs_per_worker):
        cpus = tuple(np.int64(cpu) for cpu in sorted(os.sched_getaffinity(0)))
        affinity = partial(_round_robin_affinity, cpus=cpus)
        reports = multiprocessing.Queue()
        env = AsyncEnvPool(
            [
                partial(_counting_env_with_affinity_report, env_index, reports)
                for env_index in range(len(make_envs))
            ],
            backend="multiprocessing",
            exchange="queue",
            worker_affinity=affinity,
            envs_per_worker=envs_per_worker,
        )
        try:
            expected = [
                {cpus[worker_index % len(cpus)]}
                for worker_index in range(env.num_workers)
            ]
            assert [
                os.sched_getaffinity(process.pid) for process in env.threads
            ] == expected
            factory_masks = dict(reports.get(timeout=10) for _ in make_envs)
            assert factory_masks == {
                env_index: expected[env_index // envs_per_worker]
                for env_index in range(len(make_envs))
            }
        finally:
            env._maybe_shutdown()
            reports.close()
            reports.join_thread()

    @pytest.mark.skipif(
        not hasattr(os, "sched_setaffinity"),
        reason="CPU affinity requires Linux",
    )
    def test_worker_affinity_rejects_unavailable_cpu(self, make_envs):
        unavailable_cpu = max(os.sched_getaffinity(0)) + 1
        with pytest.raises(
            ValueError,
            match=rf"worker_affinity\[0\].*unavailable.*{unavailable_cpu}",
        ):
            AsyncEnvPool(
                make_envs,
                backend="multiprocessing",
                worker_affinity=[(unavailable_cpu,)] * len(make_envs),
            )

    @pytest.mark.skipif(
        not hasattr(os, "sched_setaffinity"),
        reason="CPU affinity requires Linux",
    )
    @pytest.mark.parametrize("envs_per_worker", [1, 3])
    def test_worker_affinity_error_shuts_down_workers(
        self, make_envs, monkeypatch, tmp_path, envs_per_worker
    ):
        available_cpu = next(iter(os.sched_getaffinity(0)))
        unavailable_cpu = max(os.sched_getaffinity(0)) + 1
        num_workers = (len(make_envs) + envs_per_worker - 1) // envs_per_worker
        processes = []
        watchers = []
        setup = ProcessorAsyncEnvPool._setup
        # Worker 0 posts its affinity error only after every other worker has
        # posted its own and exited: the error of worker 0 must still be raised.
        release_file = str(tmp_path / "release")
        make_envs = [_BlockingEnvMaker(release_file), *make_envs[1:]]

        def setup_with_invalid_affinity(env):
            env._worker_affinity = [(unavailable_cpu,)] * env.num_envs
            watcher = threading.Thread(
                target=_release_after_other_workers_exit,
                args=(env, num_workers, release_file),
                daemon=True,
            )
            watcher.start()
            watchers.append(watcher)
            try:
                setup(env)
            finally:
                processes.extend(env.threads)

        monkeypatch.setattr(
            ProcessorAsyncEnvPool, "_setup", setup_with_invalid_affinity
        )

        try:
            with pytest.raises(
                RuntimeError, match="worker 0 failed to set its CPU affinity"
            ):
                AsyncEnvPool(
                    make_envs,
                    backend="multiprocessing",
                    exchange="queue",
                    worker_affinity=[(available_cpu,)] * num_workers,
                    envs_per_worker=envs_per_worker,
                )
        finally:
            for watcher in watchers:
                watcher.join()

        assert processes
        assert all(process.exitcode is not None for process in processes)

    @pytest.mark.parametrize(
        ("backend", "worker_affinity", "match"),
        [
            ("threading", [(0,)] * 4, "only supported"),
            ("multiprocessing", [(0,)], "one CPU mask per worker process"),
        ],
    )
    @pytest.mark.parametrize("envs_per_worker", [1, 3])
    def test_worker_affinity_validation(
        self, make_envs, backend, worker_affinity, match, envs_per_worker
    ):
        with pytest.raises(ValueError, match=match):
            AsyncEnvPool(
                make_envs,
                backend=backend,
                worker_affinity=worker_affinity,
                envs_per_worker=envs_per_worker,
            )

    @pytest.mark.parametrize("backend", ["multiprocessing", "threading"])
    @pytest.mark.parametrize("min_get", [None, 1, 2])
    @set_capture_non_tensor_stack(False)
    def test_async_reset_and_step(self, backend, make_envs, min_get):
        env = self.make_env(makers=make_envs, backend=backend)
        try:
            env.async_reset_send(
                TensorDict(
                    {env._env_idx_key: NonTensorStack(*range(env.batch_size.numel()))},
                    batch_size=env.batch_size,
                )
            )
            r = env.async_reset_recv(min_get=min_get)
            if min_get is not None:
                assert r.numel() >= min_get
            assert env._env_idx_key in r
            # take an action
            r.set("action", torch.ones(r.shape + (1,)))
            env.async_step_send(r)
            s = env.async_step_recv(min_get=min_get)
            if min_get is not None:
                assert s.numel() >= min_get
            assert env._env_idx_key in s
        finally:
            env._maybe_shutdown()

    @pytest.mark.parametrize("backend", ["multiprocessing", "threading"])
    def test_async_transformed(self, backend, make_envs):
        base_env = self.make_env(makers=make_envs, backend=backend)
        try:
            env = TransformedEnv(base_env, StepCounter())
            env.check_env_specs(break_when_any_done="both")
        finally:
            base_env._maybe_shutdown()

    @pytest.mark.parametrize(
        "backend,exchange",
        [
            ("threading", None),
            ("multiprocessing", "queue"),
            ("multiprocessing", "shm"),
        ],
    )
    @set_capture_non_tensor_stack(False)
    def test_collector_matches_serial_env(self, backend, exchange):
        """A Collector over an AsyncEnvPool yields the batches of a SerialEnv.

        The pool wrote ``"env_index"`` as a tensor on step but as a
        ``NonTensorStack`` on reset, so the collector could not stack its
        rollout. With ``exchange="shm"`` the collector's ``("collector",
        "traj_ids")`` input was also rejected instead of being passed through.
        """
        makers = [partial(_rewarded_counting_env, index) for index in range(3)]
        kwargs = {} if exchange is None else {"exchange": exchange}
        pool = AsyncEnvPool(makers, backend=backend, **kwargs)
        serial = SerialEnv(3, makers)
        policy = CountingEnvCountPolicy(serial.action_spec)
        try:
            pool_batches = list(
                Collector(pool, policy, frames_per_batch=15, total_frames=30)
            )
            serial_batches = list(
                Collector(serial, policy, frames_per_batch=15, total_frames=30)
            )
            assert len(pool_batches) == len(serial_batches) == 2
            for pool_batch, serial_batch in zip(pool_batches, serial_batches):
                assert pool_batch["env_index"] == [[index] * 5 for index in range(3)]
                assert_allclose_td(pool_batch.exclude("env_index"), serial_batch)
        finally:
            pool.close(raise_if_closed=False)
            serial.close(raise_if_closed=False)

    @pytest.mark.parametrize("exchange", ["queue", "shm"])
    @set_capture_non_tensor_stack(False)
    def test_outer_transforms_match_serial_env(self, exchange):
        """Transforms wrapping the pool produce the rollout they produce around a SerialEnv.

        With ``exchange="shm"`` the pool rejected the keys written by the
        outer transforms (``"step_count"``, ``"episode_reward"``), lost the
        reward of its private ``_step`` and could not forward the partial
        ``"_reset"`` mask. Each child is done after a different number of
        steps, so the rollout goes through partial resets.
        """
        makers = [partial(_rewarded_counting_env, index) for index in range(3)]
        transform = Compose(StepCounter(), RewardSum())
        pool_env = TransformedEnv(
            AsyncEnvPool(makers, backend="multiprocessing", exchange=exchange),
            transform.clone(),
        )
        serial_env = TransformedEnv(SerialEnv(3, makers), transform.clone())
        policy = CountingEnvCountPolicy(serial_env.action_spec)
        try:
            rollout = pool_env.rollout(6, policy, break_when_any_done=False)
            expected = serial_env.rollout(6, policy, break_when_any_done=False)
            assert_allclose_td(rollout.exclude("env_index"), expected)
            torch.testing.assert_close(
                expected["next", "episode_reward"].squeeze(-1),
                torch.tensor(
                    [
                        [1.0, 2.0, 3.0, 4.0, 1.0, 2.0],
                        [2.0, 4.0, 6.0, 2.0, 4.0, 6.0],
                        [3.0, 6.0, 3.0, 6.0, 3.0, 6.0],
                    ]
                ),
            )
        finally:
            pool_env.close(raise_if_closed=False)
            serial_env.close(raise_if_closed=False)

    @pytest.mark.parametrize("exchange", ["queue", "shm"])
    @set_capture_non_tensor_stack(False)
    def test_step_and_maybe_reset_extra_inputs_match_serial_env(self, exchange):
        """Entries outside the env specs come back where a SerialEnv puts them.

        The root output keeps the extra root and ``"next"`` entries of the
        input, and the next root keeps only the extra root entries.
        """
        makers = [CountingEnv, CountingEnv]
        pool = AsyncEnvPool(makers, backend="multiprocessing", exchange=exchange)
        serial = SerialEnv(2, makers)
        try:
            outputs = []
            for env in (pool, serial):
                td = env.reset()
                td["action"] = env.full_action_spec["action"].one()
                td["tag"] = torch.tensor([3.0, 4.0])
                td["next", "tag"] = torch.tensor([7.0, 8.0])
                outputs.append(env.step_and_maybe_reset(td))
            (pool_root, pool_next), (serial_root, serial_next) = outputs
            assert_allclose_td(pool_root.exclude("env_index"), serial_root)
            assert_allclose_td(pool_next.exclude("env_index"), serial_next)
            assert "next" not in serial_next.keys()
            torch.testing.assert_close(serial_next["tag"], torch.tensor([3.0, 4.0]))
        finally:
            pool.close(raise_if_closed=False)
            serial.close(raise_if_closed=False)

    @set_capture_non_tensor_stack(False)
    def test_shared_memory_exchange(self, make_envs):
        env = AsyncEnvPool(make_envs, backend="multiprocessing", exchange="shm")
        try:
            reset = env.reset()
            assert env._slot_exchange.input_buffer.is_shared()
            reset.set("action", torch.ones(reset.shape + (1,)))
            step, next_step = env.step_and_maybe_reset(reset)
            assert step.shape == env.shape
            assert next_step.shape == env.shape
            assert env._env_idx_key in step
            assert env._env_idx_key in next_step
            next_step.set("action", torch.ones(next_step.shape + (1,)))
            env.async_step_send(next_step)
            env.async_step_recv(min_get=env.num_envs)
            stats = env.stats()
            assert stats["avg_batch_to_action_ms"] > 0
            assert stats["consumer_busy_fraction"] > 0

            extra = next_step.clone()
            extra.set("unknown_input", torch.arange(env.num_envs, dtype=torch.float32))
            env.async_step_send(extra)
            echoed = env.async_step_recv(min_get=env.num_envs)
            torch.testing.assert_close(echoed["unknown_input"], extra["unknown_input"])

            invalid = echoed.exclude("next")
            invalid.set("observation", NonTensorStack(*["a"] * env.num_envs))
            with pytest.raises(KeyError) as exc_info:
                env.async_step_send(invalid)
            message = str(exc_info.value)
            assert "observation" in message
            assert "fixed exchange schema" in message
            assert "action" in message
            assert (env.reset()["observation"] == 0).all()
        finally:
            env._maybe_shutdown()

    @pytest.mark.parametrize("exchange", ["queue", "shm"])
    @set_capture_non_tensor_stack(False)
    def test_multiprocessing_envs_per_worker(self, exchange):
        makers = [partial(CountingEnv, start_val=index) for index in range(5)]
        env = AsyncEnvPool(
            makers,
            backend="multiprocessing",
            exchange=exchange,
            envs_per_worker=2,
        )
        try:
            assert env.num_workers == 3
            assert len(env.threads) == 3

            reset = env.reset()
            torch.testing.assert_close(
                reset["observation"].squeeze(-1),
                torch.arange(5, dtype=torch.int32),
            )
            reset.set("action", torch.ones(reset.shape + (1,)))
            step, next_step = env.step_and_maybe_reset(reset)
            torch.testing.assert_close(
                step["next", "observation"].squeeze(-1),
                torch.arange(1, 6, dtype=torch.int32),
            )
            assert list(next_step[env._env_idx_key]) == list(range(5))

            env.async_reset_send(env_index=4)
            per_env_reset = env.async_reset_recv(env_index=4)
            assert per_env_reset[env._env_idx_key] == 4
        finally:
            env._maybe_shutdown()

    @pytest.mark.parametrize("envs_per_worker", [0, -1, 1.5, True])
    def test_invalid_envs_per_worker(self, make_envs, envs_per_worker):
        with pytest.raises(ValueError, match="positive integer"):
            AsyncEnvPool(
                make_envs,
                backend="multiprocessing",
                exchange="queue",
                envs_per_worker=envs_per_worker,
            )

    def test_envs_per_worker_rejects_threading(self, make_envs):
        with pytest.raises(ValueError, match="only supported"):
            AsyncEnvPool(
                make_envs,
                backend="threading",
                envs_per_worker=2,
            )

    @set_capture_non_tensor_stack(False)
    def test_shared_memory_full_batch_preserves_env_order(self):
        makers = [
            partial(
                _DelayedCountingEnv,
                delay=(3 - index) * 0.05,
                max_steps=100,
                start_val=index,
            )
            for index in range(4)
        ]
        env = AsyncEnvPool(makers, backend="multiprocessing", exchange="shm")
        try:
            reset = env.reset()
            expected = torch.arange(4, dtype=torch.int32)
            torch.testing.assert_close(reset["observation"].squeeze(-1), expected)

            reset.set("action", torch.ones(reset.shape + (1,)))
            step = env.step(reset)
            torch.testing.assert_close(
                step["next", "observation"].squeeze(-1), expected + 1
            )
        finally:
            env._maybe_shutdown()

    @set_capture_non_tensor_stack(False)
    def test_shared_slot_stays_reserved_until_result_is_read(self):
        with contextlib.closing(
            AsyncEnvPool(
                [partial(CountingEnv, max_steps=100)] * 2,
                backend="multiprocessing",
                exchange="shm",
            )
        ) as pool:
            with pytest.raises(ValueError, match="only once"):
                pool.async_reset_send(env_index=[1, 1])
            with pytest.raises(ValueError, match="Environment IDs"):
                pool.async_reset_send(env_index=-1)
            batch = pool.reset()[[1]]
            batch["action"] = torch.ones_like(batch["observation"])
            child = batch[0]
            pool.async_step_send(batch, env_index=[1])
            with pytest.raises(RuntimeError, match="busy"):
                pool.async_step_send(child, env_index=1)
            first = pool.async_step_recv(min_get=1)
            assert first["next", "observation"].item() == 1

            pool.async_step_and_maybe_reset_send(child, env_index=1)
            with pytest.raises(RuntimeError, match="busy"):
                pool.async_reset_send(env_index=[0, 1])
            pool.async_reset_send(env_index=0)
            assert pool.async_reset_recv(env_index=-2)["observation"].item() == 0
            _, second = pool.async_step_and_maybe_reset_recv(env_index=-1)
            assert second["observation"].item() == 2
            pool.async_step_send(child, env_index=1)
            assert pool.async_step_recv(env_index=-1)["next", "observation"].item() == 3
            pool.async_reset_send(env_index=[0, 1])
            assert pool.async_reset_recv(min_get=2)["observation"].tolist() == [
                [0],
                [0],
            ]

    def test_concurrent_receivers_share_one_pending_reset(self):
        with contextlib.closing(
            AsyncEnvPool(
                [partial(_DelayedCountingEnv, delay=0.5)],
                backend="multiprocessing",
                exchange="shm",
            )
        ) as pool, ThreadPoolExecutor(2) as readers:
            pool.async_reset_send(env_index=[0])
            calls = [
                readers.submit(pool.async_reset_recv, min_get=1, max_get=1, timeout=3)
                for _ in range(2)
            ]
            success, failure = sorted(
                calls, key=lambda call: call.exception() is not None
            )
            assert success.result()["observation"].item() == 0
            with pytest.raises(RuntimeError, match="only 0"):
                failure.result()

    def test_partial_dispatch_preserves_only_sent_requests(self):
        with contextlib.closing(
            AsyncEnvPool(
                [partial(CountingEnv, start_val=i) for i in (1, 2)],
                backend="multiprocessing",
                exchange="shm",
            )
        ) as pool:
            with patch.object(
                pool.input_queue[1], "put", side_effect=OSError("queue closed")
            ):
                with pytest.raises(OSError, match="queue closed"):
                    pool.async_reset_send(env_index=[0, 1])
            with pytest.raises(RuntimeError, match="busy"):
                pool.async_reset_send(env_index=0)
            with pytest.raises(RuntimeError, match="only 1"):
                pool.async_reset_recv(min_get=2, timeout=0)
            assert pool.async_reset_recv(min_get=1)["observation"].item() == 1
            pool.async_reset_send(env_index=[1])
            assert pool.async_reset_recv(min_get=1)["observation"].item() == 2

    @set_capture_non_tensor_stack(False)
    def test_shared_slots_released_after_stacking_error(self):
        with contextlib.closing(
            AsyncEnvPool(
                [CountingEnv] * 2,
                backend="multiprocessing",
                exchange="shm",
                stack="dense",
            )
        ) as pool:
            batch = pool.reset()
            batch["action"] = torch.ones_like(batch["observation"])
            first, second = batch.unbind(0)
            first["extra"] = torch.ones(1)
            pool.async_step_send(
                TensorDict.lazy_stack([first, second]), env_index=[0, 1]
            )
            with pytest.raises(RuntimeError, match="exclusive"):
                pool.async_step_recv(min_get=2)
            assert pool.reset()["observation"].tolist() == [[0], [0]]

    @set_capture_non_tensor_stack(False)
    def test_shared_memory_per_env_result_owns_storage(self, make_envs):
        env = AsyncEnvPool(make_envs, backend="multiprocessing", exchange="shm")
        try:
            env.async_reset_send(env_index=0)
            reset = env.async_reset_recv(env_index=0)
            reset.set("action", torch.ones(reset.shape + (1,)))
            env.async_step_and_maybe_reset_send(reset, env_index=0)
            result, next_result = env.async_step_and_maybe_reset_recv(env_index=0)
            result_snapshot = result.clone()

            next_result.set("action", torch.ones(next_result.shape + (1,)))
            next_snapshot = next_result.clone()
            env.async_step_and_maybe_reset_send(next_result, env_index=0)
            env.async_step_and_maybe_reset_recv(env_index=0)

            assert_allclose_td(result, result_snapshot)
            assert_allclose_td(next_result, next_snapshot)
        finally:
            env._maybe_shutdown()

    @set_capture_non_tensor_stack(False)
    def test_shared_memory_lazy_result_lifetime(self, make_envs):
        env = AsyncEnvPool(
            make_envs, backend="multiprocessing", exchange="shm", stack="lazy"
        )
        try:
            reset = env.reset()
            reset.set("action", torch.ones(reset.shape + (1,)))
            env.async_step_and_maybe_reset_send(reset)
            result, next_result = env.async_step_and_maybe_reset_recv(
                min_get=env.num_envs
            )
            result_snapshot = result.clone()

            next_result.set("action", torch.ones(next_result.shape + (1,)))
            env.async_step_and_maybe_reset_send(next_result)
            env.async_step_and_maybe_reset_recv(min_get=env.num_envs)

            assert not torch.equal(
                result["observation"], result_snapshot["observation"]
            )
        finally:
            env._maybe_shutdown()

    @set_capture_non_tensor_stack(False)
    def test_shared_memory_deadline_batching(self, make_envs):
        env = AsyncEnvPool(make_envs, backend="multiprocessing", exchange="shm")
        try:
            # Only env 0 is commanded, so the first recv returns a partial
            # batch (1 of max_get=4) when its deadline expires.
            env.async_reset_send(env_index=[0])
            first = env.async_reset_recv(min_get=1, max_get=4, timeout=1.0)
            env.async_reset_send(env_index=[1, 2, 3])
            remaining = env.async_reset_recv(min_get=3, max_get=3, timeout=10.0)
            assert first.shape[0] == 1
            assert remaining.shape[0] == 3
            stats = env.stats(reset=True)
            assert stats["batches"] == 2
            assert stats["items"] == 4
            assert stats["avg_batch_size"] == 2
            assert stats["batch_fill_ratio"] == pytest.approx(4 / 7)
            assert stats["partial_batch_fraction"] == 0.5
            assert stats["avg_observation_to_batch_ms"] >= 0
            assert stats["consumer_busy_fraction"] == 0
            assert env.stats()["batches"] == 0
        finally:
            env._maybe_shutdown()

    @pytest.mark.parametrize("backend", ["multiprocessing", "threading"])
    def test_deadline_batching(self, make_envs, backend):
        env = AsyncEnvPool(make_envs, backend=backend)
        try:
            env.async_reset_send(env_index=list(range(env.num_envs)))
            first = env.async_reset_recv(min_get=1, max_get=1, timeout=10.0)
            remaining = env.async_reset_recv(min_get=3, max_get=3, timeout=10.0)
            assert first.shape[0] == 1
            assert remaining.shape[0] == 3
        finally:
            env._maybe_shutdown()

    @pytest.mark.parametrize(
        "backend,exchange",
        [
            ("multiprocessing", "queue"),
            ("multiprocessing", "shm"),
            ("threading", "queue"),
        ],
    )
    @set_capture_non_tensor_stack(False)
    def test_recv_timeout_bounds_whole_call(self, backend, exchange):
        """The recv deadline covers the wait for min_get, without losing results.

        One env steps immediately, the other takes ~1s. A recv asking for both
        with a 0.2s deadline must raise TimeoutError instead of blocking until
        the slow env finishes, and the fast env's result must remain available
        to the next call.
        """
        makers = [
            partial(_DelayedCountingEnv, delay=0.0, max_steps=1000),
            partial(_DelayedCountingEnv, delay=1.0, max_steps=1000),
        ]
        kwargs = {"exchange": exchange} if backend == "multiprocessing" else {}
        env = AsyncEnvPool(makers, backend=backend, **kwargs)
        try:
            reset = env.reset()
            reset.set("action", torch.ones(reset.shape + (1,)))
            env.async_step_send(reset)
            with pytest.raises(TimeoutError, match="timed out"):
                env.async_step_recv(min_get=2, timeout=0.2)
            result = env.async_step_recv(min_get=2, timeout=60.0)
            assert result.shape[0] == 2
        finally:
            env._maybe_shutdown()

    def test_shutdown_returns_when_result_queue_pipe_closed(self):
        """Shutdown terminates when a result queue's pipe is already closed.

        When the garbage collector reclaims a pool caught in a reference
        cycle, it may finalize the result queues' connections before
        ``AsyncEnvPool.__del__`` shuts the pool down. Draining a closed queue
        fails on every ``get`` without consuming anything, which made the
        drain loop spin forever and hang whatever test ran next.
        """
        env = AsyncEnvPool(
            [CountingEnv, CountingEnv], backend="multiprocessing", exchange="queue"
        )
        env.reset()
        env.close()
        env.step_queue._reader.close()
        closer = threading.Thread(target=env.close, daemon=True)
        closer.start()
        closer.join(timeout=30)
        assert not closer.is_alive()

    @set_capture_non_tensor_stack(False)
    def test_queue_shutdown_with_unread_results(self):
        """Shutdown must not deadlock when unread results are still buffered.

        Each worker publishes one large result (~90KB pickled) that the
        consumer never reads. Process teardown joins the queue feeder
        threads, which block on the full pipe unless shutdown drains the
        result queues while joining; a blocked worker in turn used to hang
        ``AsyncEnvPool.shutdown()`` forever. Graceful exits (exitcode 0)
        prove the workers did not need the terminate fallback either.
        """
        env = AsyncEnvPool(
            [partial(_ManyKeysCountingEnv, max_steps=1000)] * 4,
            backend="multiprocessing",
            exchange="queue",
        )
        reset = env.reset()
        reset.set("action", torch.ones(reset.shape + (1,)))
        env.async_step_and_maybe_reset_send(reset)
        # Each worker processes its step command and then the shutdown
        # command in order, so the large results are buffered and unread
        # when the workers exit.
        shutdown_thread = threading.Thread(target=env.shutdown, daemon=True)
        shutdown_thread.start()
        shutdown_thread.join(timeout=120)
        try:
            assert not shutdown_thread.is_alive(), "shutdown deadlocked"
            assert all(proc.exitcode == 0 for proc in env.threads)
        finally:
            # Do not leave live workers behind on failure: pytest joins all
            # multiprocessing children at exit and would hang forever.
            for proc in env.threads:
                if proc.is_alive():
                    proc.terminate()

    @pytest.mark.parametrize("envs_per_worker", [1, 2])
    def test_shutdown_after_worker_death_with_full_command_queue(self, envs_per_worker):
        env = AsyncEnvPool(
            [partial(CountingEnv)] * 2,
            backend="multiprocessing",
            exchange="queue",
            envs_per_worker=envs_per_worker,
        )
        env.threads[0].terminate()
        env.threads[0].join(timeout=5)
        env.input_queue[0].put(("get_specs", [(0, None)]), timeout=1)
        shutdown_thread = threading.Thread(target=env.shutdown, daemon=True)
        try:
            shutdown_thread.start()
            shutdown_thread.join(timeout=5)
            assert not shutdown_thread.is_alive(), "shutdown blocked on a dead worker"
            assert all(not process.is_alive() for process in env.threads)
        finally:
            for process in env.threads:
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=5)

    @set_capture_non_tensor_stack(False)
    def test_queue_per_env_results_release_shared_mappings(self):
        """Retained pixel transitions must not retain queue transport mappings."""
        env = AsyncEnvPool(
            [partial(_PixelCountingEnv, max_steps=1000)],
            backend="multiprocessing",
            exchange="queue",
            stack="lazy",
        )
        retained = []
        try:
            env.async_reset_send(env_index=0)
            next_tensordict = env.async_reset_recv(env_index=0)
            for _ in range(128):
                next_tensordict.set("action", torch.ones(1))
                env.async_step_and_maybe_reset_send(next_tensordict, env_index=0)
                transition, next_tensordict = env.async_step_and_maybe_reset_recv(
                    env_index=0
                )
                retained.append(transition)

            batch = env.reset()
            assert len(retained) == 128
            assert not any(
                value.is_shared()
                for tensordict in (
                    *retained,
                    next_tensordict,
                    *batch.unbind(0),
                )
                for _, value in tensordict.items(True, True)
                if isinstance(value, torch.Tensor)
            )
        finally:
            env._maybe_shutdown()

    @set_capture_non_tensor_stack(False)
    def test_exchange_auto_resolves_to_shm(self, make_envs):
        env = AsyncEnvPool(make_envs, backend="multiprocessing", exchange="auto")
        try:
            assert env.resolved_exchange == "shm"
            assert env._slot_exchange is not None
            reset = env.reset()
            reset.set("action", torch.ones(reset.shape + (1,)))
            step, next_step = env.step_and_maybe_reset(reset)
            assert step.shape == env.shape
            assert next_step.shape == env.shape
        finally:
            env._maybe_shutdown()

    @set_capture_non_tensor_stack(False)
    def test_exchange_auto_falls_back_to_queue(self):
        # CountingEnvWithString has a non-tensor leaf, which the shared-memory
        # exchange rejects; "auto" must fall back to the queue exchange and
        # still produce a working pool.
        env = AsyncEnvPool(
            [partial(CountingEnvWithString) for _ in range(2)],
            backend="multiprocessing",
            exchange="auto",
        )
        try:
            assert env.resolved_exchange == "queue"
            assert env._slot_exchange is None
            reset = env.reset()
            reset.set("action", torch.ones(reset.shape + (1,)))
            step, next_step = env.step_and_maybe_reset(reset)
            assert step.shape == env.shape
        finally:
            env._maybe_shutdown()

    def test_exchange_auto_threading(self, make_envs):
        env = AsyncEnvPool(make_envs, backend="threading", exchange="auto")
        try:
            assert env.resolved_exchange == "queue"
        finally:
            env._maybe_shutdown()

    def test_exchange_default_future_warning(self, make_envs):
        with pytest.warns(FutureWarning, match="default exchange"):
            env = AsyncEnvPool(make_envs, backend="multiprocessing")
        env._maybe_shutdown()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            env = AsyncEnvPool(make_envs, backend="multiprocessing", exchange="queue")
        env._maybe_shutdown()
        assert not any("default exchange" in str(w.message) for w in caught)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            env = AsyncEnvPool(make_envs, backend="threading")
        env._maybe_shutdown()
        assert not any("default exchange" in str(w.message) for w in caught)

    @pytest.mark.parametrize("backend", ["multiprocessing", "threading"])
    def test_deadline_batch_validation(self, make_envs, backend):
        env = AsyncEnvPool(make_envs, backend=backend)
        try:
            env.async_reset_send(env_index=list(range(env.num_envs)))
            with pytest.raises(ValueError, match="max_get"):
                env.async_reset_recv(min_get=2, max_get=1)
        finally:
            env._maybe_shutdown()


def _has_mps():
    if hasattr(torch, "mps") and hasattr(torch.mps, "is_available"):
        return torch.mps.is_available()
    return (
        getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    )


@pytest.mark.skipif(not _has_mps(), reason="MPS device not available")
class TestMPSDeviceCasting:
    def test_mps_does_not_support_float64(self):
        """Assert that MPS still doesn't support float64.

        If this test fails, MPS has gained float64 support and the downcasts
        can be removed.
        """
        with pytest.raises(TypeError, match="MPS framework doesn't support float64"):
            torch.ones(2, dtype=torch.float64, device="mps")

    def test_to_device_mps_safe_float64_downcast(self):
        t = torch.randn(4, dtype=torch.float64, device="cpu")
        result = _to_device_mps_safe(t, torch.device("mps"))
        assert result.device.type == "mps"
        assert result.dtype == torch.float32

    def test_td_to_device_mps_safe_downcasts_float64(self):
        td = TensorDict(
            {
                "obs": torch.randn(3, dtype=torch.float64),
                "flag": torch.ones(1, dtype=torch.bool),
            },
            batch_size=[],
        )
        result = _td_to_device_mps_safe(td, torch.device("mps"))
        assert result["obs"].device.type == "mps"
        assert result["obs"].dtype == torch.float32
        assert result["flag"].device.type == "mps"
        assert result["flag"].dtype == torch.bool

    def test_has_float64_leaf(self):
        spec_f64 = Composite(
            obs=Unbounded(shape=(3,), dtype=torch.float64, device="cpu")
        )
        assert _has_float64_leaf(spec_f64) is True

        spec_mixed_dtype_with_f64 = Composite(
            obs32=Unbounded(shape=(3,), dtype=torch.float32, device="cpu"),
            obs64=Unbounded(shape=(3,), dtype=torch.float64, device="cpu"),
        )
        assert _has_float64_leaf(spec_mixed_dtype_with_f64) is True

        spec_f32 = Composite(
            obs=Unbounded(shape=(3,), dtype=torch.float32, device="cpu")
        )
        assert _has_float64_leaf(spec_f32) is False

        inner = Composite(obs=Unbounded(shape=(3,), dtype=torch.float64, device="cpu"))
        outer = Composite(next=inner)
        assert _has_float64_leaf(outer) is True

        assert _has_float64_leaf(Composite()) is False

    class _Float64ObsEnv(EnvBase):
        """Minimal env that produces float64 observations on CPU."""

        def __init__(self):
            super().__init__(device="cpu")
            self.observation_spec = Composite(
                observation=Unbounded(shape=(4,), dtype=torch.float64),
            )
            self.action_spec = Unbounded(shape=(2,))
            self.reward_spec = Unbounded(shape=(1,))

        def _reset(self, tensordict):
            return TensorDict(
                {
                    "observation": torch.randn(4, dtype=torch.float64),
                    "done": torch.zeros(1, dtype=torch.bool),
                    "terminated": torch.zeros(1, dtype=torch.bool),
                },
                batch_size=[],
            )

        def _step(self, tensordict):
            return TensorDict(
                {
                    "observation": torch.randn(4, dtype=torch.float64),
                    "reward": torch.zeros(1, dtype=torch.float64),
                    "done": torch.zeros(1, dtype=torch.bool),
                    "terminated": torch.zeros(1, dtype=torch.bool),
                },
                batch_size=[],
            )

        def _set_seed(self, seed):
            return seed

    _MPS_FLOAT64_WARNING = r"Sub-environments produce float64 data but the batched env device is 'mps.*' which does not support float64\. All float64 specs and tensors will be downcast to float32\."

    def test_serial_env_mps_parent_cpu_worker_reset(self):
        with pytest.warns(UserWarning, match=self._MPS_FLOAT64_WARNING):
            env = SerialEnv(2, self._Float64ObsEnv, device="mps")
        try:
            td = env.reset()
            assert td.device.type == "mps"
            assert td["observation"].dtype == torch.float32
        finally:
            env.close(raise_if_closed=False)

    def test_serial_env_mps_parent_cpu_worker_rollout(self):
        with pytest.warns(UserWarning, match=self._MPS_FLOAT64_WARNING):
            env = SerialEnv(2, self._Float64ObsEnv, device="mps")
        try:
            policy = RandomPolicy(env.action_spec)
            td = env.rollout(max_steps=3, policy=policy)
            assert td.device.type == "mps"
            assert td["observation"].dtype == torch.float32
        finally:
            env.close(raise_if_closed=False)

    def test_parallel_env_mps_parent_cpu_worker_reset(self):
        with pytest.warns(UserWarning, match=self._MPS_FLOAT64_WARNING):
            env = ParallelEnv(2, self._Float64ObsEnv, device="mps")
        try:
            td = env.reset()
            assert td.device.type == "mps"
            assert td["observation"].dtype == torch.float32
        finally:
            env.close(raise_if_closed=False)

    def test_parallel_env_mps_parent_cpu_worker_rollout(self):
        with pytest.warns(UserWarning, match=self._MPS_FLOAT64_WARNING):
            env = ParallelEnv(2, self._Float64ObsEnv, device="mps")
        try:
            policy = RandomPolicy(env.action_spec)
            td = env.rollout(max_steps=3, policy=policy)
            assert td.device.type == "mps"
            assert td["observation"].dtype == torch.float32
        finally:
            env.close(raise_if_closed=False)

    def test_serial_env_no_buffers_mps_reset(self):
        with pytest.warns(UserWarning, match=self._MPS_FLOAT64_WARNING):
            env = SerialEnv(2, self._Float64ObsEnv, device="mps", use_buffers=False)
        try:
            td = env.reset()
            assert td.device.type == "mps"
            assert td["observation"].dtype == torch.float32
        finally:
            env.close(raise_if_closed=False)

    def test_serial_env_no_buffers_mps_rollout(self):
        with pytest.warns(UserWarning, match=self._MPS_FLOAT64_WARNING):
            env = SerialEnv(2, self._Float64ObsEnv, device="mps", use_buffers=False)
        try:
            policy = RandomPolicy(env.action_spec)
            td = env.rollout(max_steps=3, policy=policy)
            assert td.device.type == "mps"
            assert td["observation"].dtype == torch.float32
        finally:
            env.close(raise_if_closed=False)

    def test_parallel_env_no_buffers_mps_reset(self):
        with pytest.warns(UserWarning, match=self._MPS_FLOAT64_WARNING):
            env = ParallelEnv(2, self._Float64ObsEnv, device="mps", use_buffers=False)
        try:
            td = env.reset()
            assert td.device.type == "mps"
            assert td["observation"].dtype == torch.float32
        finally:
            env.close(raise_if_closed=False)

    def test_parallel_env_no_buffers_mps_rollout(self):
        with pytest.warns(UserWarning, match=self._MPS_FLOAT64_WARNING):
            env = ParallelEnv(2, self._Float64ObsEnv, device="mps", use_buffers=False)
        try:
            policy = RandomPolicy(env.action_spec)
            td = env.rollout(max_steps=3, policy=policy)
            assert td.device.type == "mps"
            assert td["observation"].dtype == torch.float32
        finally:
            env.close(raise_if_closed=False)


_MPS_USE_BUFFERS_WARNING = (
    "The environment specs have leaves on an MPS device, which cannot be placed "
    "in shared memory"
)
_MPS_USE_BUFFERS_ERROR = (
    "use_buffers=True is incompatible with environments whose specs have leaves "
    "on an MPS device"
)


class TestParallelEnvMPSBuffers:
    """ParallelEnv use_buffers checks for MPS sub-envs (issue #3066).

    These tests fake the device map reported by the env metadata, so they run
    on CPU-only machines too.
    """

    @staticmethod
    def _patch_device_map_to_mps(monkeypatch):
        def get_env_metadata_mps(*args, **kwargs):
            meta_data = get_env_metadata(*args, **kwargs)
            meta_data.device_map = {
                key: torch.device("mps") for key in meta_data.device_map
            }
            return meta_data

        monkeypatch.setattr(
            "torchrl.envs.batched_envs.get_env_metadata", get_env_metadata_mps
        )

    def test_parallel_env_mps_leaves_default_use_buffers_false(self, monkeypatch):
        self._patch_device_map_to_mps(monkeypatch)
        with pytest.warns(UserWarning, match=_MPS_USE_BUFFERS_WARNING):
            env = ParallelEnv(2, ContinuousActionVecMockEnv)
        assert env._use_buffers is False

    def test_parallel_env_mps_leaves_use_buffers_true_raises(self, monkeypatch):
        self._patch_device_map_to_mps(monkeypatch)
        with pytest.raises(RuntimeError, match=_MPS_USE_BUFFERS_ERROR):
            ParallelEnv(2, ContinuousActionVecMockEnv, use_buffers=True)

    def test_parallel_env_mps_leaves_configure_parallel_raises(self, monkeypatch):
        self._patch_device_map_to_mps(monkeypatch)
        with pytest.warns(UserWarning, match=_MPS_USE_BUFFERS_WARNING):
            env = ParallelEnv(2, ContinuousActionVecMockEnv)
        with pytest.raises(RuntimeError, match=_MPS_USE_BUFFERS_ERROR):
            env.configure_parallel(use_buffers=True)

    def test_parallel_env_mps_leaves_explicit_use_buffers_false(self, monkeypatch):
        self._patch_device_map_to_mps(monkeypatch)
        env = ParallelEnv(2, ContinuousActionVecMockEnv, use_buffers=False)
        assert env._use_buffers is False

    def test_serial_env_mps_leaves_keeps_buffers(self, monkeypatch):
        # SerialEnv runs in-process, so MPS buffers are fine there
        self._patch_device_map_to_mps(monkeypatch)
        env = SerialEnv(2, ContinuousActionVecMockEnv)
        assert env._use_buffers is True


@pytest.mark.skipif(not _has_mps(), reason="MPS device not available")
class TestMPSSubEnvs:
    """ParallelEnv and collectors over sub-envs living on MPS (issue #3066)."""

    class _MPSObsEnv(EnvBase):
        """Minimal env with all spec leaves on MPS.

        The observation mirrors the last action so that the parent-worker
        round-trip can be checked end-to-end.
        """

        def __init__(self, device="mps"):
            super().__init__(device=device)
            self.observation_spec = Composite(
                observation=Unbounded(shape=(3,), device=device), device=device
            )
            self.action_spec = Unbounded(shape=(1,), device=device)
            self.reward_spec = Unbounded(shape=(1,), device=device)

        def _reset(self, tensordict):
            return TensorDict(
                {"observation": torch.zeros(3, device=self.device)},
                batch_size=[],
                device=self.device,
            )

        def _step(self, tensordict):
            return TensorDict(
                {
                    "observation": tensordict["action"].expand(3).clone(),
                    "reward": torch.zeros(1, device=self.device),
                    "done": torch.zeros(1, dtype=torch.bool, device=self.device),
                },
                batch_size=[],
                device=self.device,
            )

        def _set_seed(self, seed):
            return seed

    def test_parallel_env_mps_sub_envs_default_warns_and_runs(self):
        with pytest.warns(UserWarning, match=_MPS_USE_BUFFERS_WARNING):
            env = ParallelEnv(2, self._MPSObsEnv)
        try:
            assert env._use_buffers is False
            td = env.reset()
            assert td.device.type == "mps"
            assert td["observation"].device.type == "mps"
            policy = RandomPolicy(env.action_spec)
            rollout = env.rollout(max_steps=3, policy=policy)
            assert rollout.device.type == "mps"
            # the worker must have seen the actions sampled in the parent
            assert (rollout["next", "observation"] == rollout["action"]).all()
        finally:
            env.close(raise_if_closed=False)

    def test_parallel_env_mps_sub_envs_use_buffers_true_raises(self):
        with pytest.raises(RuntimeError, match=_MPS_USE_BUFFERS_ERROR):
            ParallelEnv(2, self._MPSObsEnv, use_buffers=True)

    @pytest.mark.parametrize("consolidate", [True, False])
    def test_parallel_env_mps_sub_envs_no_buffers_rollout(self, consolidate):
        env = ParallelEnv(
            2, self._MPSObsEnv, use_buffers=False, consolidate=consolidate
        )
        try:
            policy = RandomPolicy(env.action_spec)
            rollout = env.rollout(max_steps=3, policy=policy)
            assert rollout.device.type == "mps"
            assert (rollout["next", "observation"] == rollout["action"]).all()
        finally:
            env.close(raise_if_closed=False)

    def test_collector_parallel_env_mps_sub_envs(self):
        # the setup reported in issue #3066
        with pytest.warns(UserWarning, match=_MPS_USE_BUFFERS_WARNING):
            collector = Collector(
                lambda: ParallelEnv(2, self._MPSObsEnv),
                frames_per_batch=4,
                total_frames=8,
            )
        try:
            for data in collector:
                assert data.numel() == 4
        finally:
            collector.shutdown()

    def test_serial_env_mps_sub_envs_buffers(self):
        env = SerialEnv(2, self._MPSObsEnv)
        try:
            assert env._use_buffers is True
            rollout = env.rollout(max_steps=3)
            assert rollout.device.type == "mps"
        finally:
            env.close(raise_if_closed=False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
