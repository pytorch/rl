# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from functools import partial
from pathlib import Path

import pytest
import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torch import nn
from torchrl.checkpoint import Checkpoint
from torchrl.collectors import bootstrap_estimate, Evaluator, paired_comparison
from torchrl.collectors._evaluator import (
    _extract_metrics_from_trajectories,
    _freeze_vecnorm,
    _wrap_env_factory_frozen,
)
from torchrl.envs import (
    exploration_type,
    ExplorationType,
    SerialEnv,
    set_exploration_type,
    TransformedEnv,
)
from torchrl.envs.env_creator import EnvCreator
from torchrl.envs.transforms import (
    Compose,
    RewardScaling,
    RewardSum,
    StepCounter,
    Transform,
    VecNormV2,
)
from torchrl.modules import RandomPolicy
from torchrl.record import VideoRecorder
from torchrl.record.loggers.process import ProcessLogger
from torchrl.testing import AddPixelsTransform
from torchrl.testing.mocking_classes import (
    ContinuousActionVecMockEnv,
    CountingEnv,
    CountingEnvCountPolicy,
)
from torchrl.weight_update import WeightStrategy


def _make_env():
    return ContinuousActionVecMockEnv()


def _make_policy(env=None):
    if env is None:
        env = _make_env()
    obs_dim = env.observation_spec["observation"].shape[-1]
    act_dim = env.action_spec.shape[-1]
    return TensorDictModule(
        nn.Linear(obs_dim, act_dim),
        in_keys=["observation"],
        out_keys=["action"],
    )


class _DumpStep(Transform):
    def __init__(self, path: str) -> None:
        super().__init__()
        self.path = path

    def dump(self, suffix=None, step=None) -> None:
        del suffix
        Path(self.path).write_text(str(step))


def _make_dump_env(path: str):
    return TransformedEnv(_make_env(), Compose(_DumpStep(path)))


class _VideoEventsLogger:
    """Duck-typed logger that appends each ``log_video`` call to a file."""

    def __init__(self, log_dir):
        self.exp_name = "evaluator-video-test"
        self.log_dir = str(log_dir)

    def log_video(self, name, video, step=None, **kwargs):
        del kwargs
        with open(Path(self.log_dir) / "videos", "a") as file:
            file.write(f"{name}:{step}:{video.shape[1]}\n")


def _make_video_env(video_logger):
    return TransformedEnv(
        _make_env(),
        Compose(
            AddPixelsTransform(),
            VideoRecorder(
                video_logger,
                tag="eval_video",
                in_keys=["pixels"],
                skip=1,
                make_grid=False,
            ),
        ),
    )


def _read_video_events(log_dir):
    lines = (Path(log_dir) / "videos").read_text().splitlines()
    return [line.split(":") for line in lines]


class TestEvaluatorSync:
    def test_checkpoint_state(self, tmp_path):
        evaluator = Evaluator(_make_env(), _make_policy(), max_steps=50)
        restored = Evaluator(_make_env(), _make_policy(), max_steps=50)
        try:
            evaluator._step_counter = 12
            restored.load_state_dict(evaluator.state_dict())
            assert restored._step_counter == 12
            path = tmp_path / "evaluator"
            Checkpoint(evaluator=evaluator).save(path)
            restored._ready_results.append(object())
            result = Checkpoint(strict="ignore", evaluator=restored).load(path)
            assert "pending, queued, or unread" in result.incompatible["evaluator"]
            restored._ready_results.clear()
            evaluator._async_requests.append((None, 13))
            with pytest.raises(RuntimeError, match="pending, queued, or unread"):
                evaluator.state_dict()
        finally:
            evaluator.shutdown()
            restored.shutdown()

    def test_evaluate_basic(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=50)
        try:
            metrics = evaluator.evaluate(step=0)
            assert "eval/reward" in metrics
            assert "eval/episode_length" in metrics
            assert "eval/fps" in metrics
            assert isinstance(metrics["eval/reward"], float)
        finally:
            evaluator.shutdown()

    def test_evaluate_with_weights(self):
        env = _make_env()
        policy = _make_policy(env)
        train_policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=50)
        try:
            weights = Evaluator.extract_weights(train_policy)
            metrics = evaluator.evaluate(weights=weights, step=0)
            assert "eval/reward" in metrics
        finally:
            evaluator.shutdown()

    def test_evaluate_plain_tensordict_weights_preserves_state_dict(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=5)
        try:
            weights = TensorDict.from_module(policy).data.detach().clone().cpu()
            state_dict_keys = set(policy.state_dict())
            assert state_dict_keys

            evaluator.evaluate(weights=weights, step=0)
            evaluator.evaluate(weights=weights, step=1)

            assert set(policy.state_dict()) == state_dict_keys
        finally:
            evaluator.shutdown()

    def test_evaluate_with_module_weights(self):
        env = _make_env()
        policy = _make_policy(env)
        train_policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=50)
        try:
            metrics = evaluator.evaluate(weights=train_policy, step=0)
            assert "eval/reward" in metrics
        finally:
            evaluator.shutdown()

    @pytest.mark.parametrize(
        "episode_sampling,method",
        [
            ("first_done", "evaluate"),
            ("per_env", "evaluate"),
            ("first_done", "evaluate_episodes"),
        ],
    )
    def test_video_recorder_dump(self, tmp_path, episode_sampling, method):
        # Thread/same-process backend: the recorder is dumped locally by
        # walking the env transform, once per eval at the requested step.
        logger = _VideoEventsLogger(str(tmp_path))
        env = _make_video_env(logger)
        policy = _make_policy(env)
        evaluator = Evaluator(
            env,
            policy,
            num_trajectories=2,
            max_steps=10,
            dump_video=True,
            episode_sampling=episode_sampling,
        )
        try:
            getattr(evaluator, method)(step=11)
            getattr(evaluator, method)(step=22)
            records = _read_video_events(tmp_path)
            assert [record[:2] for record in records] == [
                ["eval_video", "11"],
                ["eval_video", "22"],
            ]
            assert all(int(record[2]) > 0 for record in records)
        finally:
            evaluator.shutdown()

    def test_custom_log_prefix(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=50, log_prefix="test_eval")
        try:
            metrics = evaluator.evaluate(step=0)
            assert "test_eval/reward" in metrics
            assert "test_eval/episode_length" in metrics
        finally:
            evaluator.shutdown()

    def test_custom_metrics_fn(self):
        env = _make_env()
        policy = _make_policy(env)

        def my_metrics(td):
            return {"num_steps": td.shape[-1]}

        evaluator = Evaluator(env, policy, max_steps=50, metrics_fn=my_metrics)
        try:
            metrics = evaluator.evaluate(step=0)
            assert "eval/num_steps" in metrics
        finally:
            evaluator.shutdown()

    def test_callback(self):
        env = _make_env()
        policy = _make_policy(env)
        results = []

        def cb(metrics):
            results.append(metrics)

        evaluator = Evaluator(env, policy, max_steps=50, on_result=cb)
        try:
            evaluator.evaluate(step=42)
            assert len(results) == 1
            assert results[0]["eval/step"].item() == 42
            assert "eval/reward" in results[0].keys()
        finally:
            evaluator.shutdown()

    def test_policy_factory(self):
        evaluator = Evaluator(
            _make_env,
            policy_factory=lambda env: _make_policy(env),
            max_steps=50,
        )
        try:
            metrics = evaluator.evaluate(step=0)
            assert "eval/reward" in metrics
        finally:
            evaluator.shutdown()

    def test_multiple_evals(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=50)
        try:
            for i in range(3):
                metrics = evaluator.evaluate(step=i)
                assert "eval/reward" in metrics
        finally:
            evaluator.shutdown()

    def test_extract_weights(self):
        policy = _make_policy()
        weights = Evaluator.extract_weights(policy)
        assert isinstance(weights, TensorDict)
        assert weights.device == torch.device("cpu")

    def test_step_provenance_in_result(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=50)
        try:
            metrics = evaluator.evaluate(step=123)
            assert metrics["eval/step"] == 123
        finally:
            evaluator.shutdown()


class TestEvaluatorAsync:
    def test_trigger_and_wait(self):
        started, release = threading.Event(), threading.Event()

        def act(observation):
            if exploration_type() == ExplorationType.DETERMINISTIC:
                started.set()
                release.wait(timeout=30)
            return torch.zeros_like(observation)

        policy = TensorDictModule(act, in_keys=["observation"], out_keys=["action"])
        evaluator = Evaluator(_make_env(), policy, max_steps=50)
        try:
            with set_exploration_type(ExplorationType.RANDOM):
                evaluator.trigger_eval(step=0)
                assert started.wait(timeout=30)
                assert exploration_type() == ExplorationType.RANDOM
                release.set()
                result = evaluator.wait(timeout=30)
            assert result is not None
            assert "eval/reward" in result
            assert "eval/fps" in result
        finally:
            release.set()
            evaluator.shutdown()

    def test_trigger_and_poll(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=50)
        try:
            evaluator.trigger_eval(step=0)
            # poll with generous timeout
            result = evaluator.poll(timeout=30)
            assert result is not None
            assert "eval/reward" in result
        finally:
            evaluator.shutdown()

    def test_poll_nonblocking_returns_none(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=500)
        try:
            evaluator.trigger_eval(step=0)
            # Immediately poll - might be None
            result = evaluator.poll(timeout=0)
            # Either None or valid
            if result is not None:
                assert "eval/reward" in result
        finally:
            evaluator.shutdown()

    def test_busy_policy_error(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=200, busy_policy="error")
        try:
            assert evaluator.trigger_eval(step=0)
            with pytest.raises(RuntimeError, match="busy_policy='queue'"):
                evaluator.trigger_eval(step=1)
        finally:
            evaluator.shutdown()

    def test_busy_policy_skip(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=200)
        try:
            assert evaluator.trigger_eval(step=0)
            assert not evaluator.trigger_eval(step=1)
            result = evaluator.wait(timeout=30)
            assert result is not None
            assert result["eval/step"] == 0
            assert evaluator.trigger_eval(step=2)
        finally:
            evaluator.shutdown()

    def test_busy_policy_queue(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=200, busy_policy="queue")
        try:
            assert evaluator.trigger_eval(step=0)
            assert evaluator.trigger_eval(step=1)
            result0 = evaluator.wait(timeout=30)
            result1 = evaluator.wait(timeout=30)
            assert result0 is not None
            assert result1 is not None
            assert result0["eval/step"] == 0
            assert result1["eval/step"] == 1
        finally:
            evaluator.shutdown()

    def test_async_with_weights(self):
        env = _make_env()
        policy = _make_policy(env)
        train_policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=50)
        try:
            evaluator.trigger_eval(weights=train_policy, step=0)
            result = evaluator.wait(timeout=30)
            assert result is not None
            assert "eval/reward" in result
        finally:
            evaluator.shutdown()

    def test_async_callback(self):
        env = _make_env()
        policy = _make_policy(env)
        results = []

        def cb(metrics):
            results.append(metrics)

        evaluator = Evaluator(env, policy, max_steps=50, on_result=cb)
        try:
            evaluator.trigger_eval(step=7)
            evaluator.wait(timeout=30)
            assert len(results) >= 1
            assert results[0]["eval/step"].item() == 7
        finally:
            evaluator.shutdown()

    def test_multiple_async_evals(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=50)
        try:
            for i in range(3):
                evaluator.trigger_eval(step=i)
                result = evaluator.wait(timeout=30)
                assert result is not None
                assert "eval/reward" in result
        finally:
            evaluator.shutdown()

    def test_shutdown_no_thread_leak(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=50)
        evaluator.trigger_eval(step=0)
        evaluator.wait(timeout=30)
        evaluator.shutdown()
        time.sleep(0.5)
        for t in threading.enumerate():
            assert (
                not t.is_alive() or "eval" not in t.name.lower()
            ), f"Thread {t.name} still alive after shutdown"

    def test_step_provenance_in_result(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=50)
        try:
            evaluator.trigger_eval(step=999)
            result = evaluator.wait(timeout=30)
            assert result is not None
            assert result["eval/step"] == 999
        finally:
            evaluator.shutdown()

    def test_shutdown_with_inflight_eval(self):
        started, release = threading.Event(), threading.Event()

        class BlockingEnv(ContinuousActionVecMockEnv):
            def _step(self, tensordict):
                self.worker = threading.current_thread()
                started.set()
                assert release.wait(timeout=10)
                return super()._step(tensordict)

        env = BlockingEnv()
        evaluator = Evaluator(env, _make_policy(env), max_steps=2)
        try:
            evaluator.trigger_eval(step=0)
            assert started.wait(timeout=10)
            evaluator.shutdown(timeout=0)
            assert not env.is_closed
            release.set()
            env.worker.join(timeout=10)
            assert not env.worker.is_alive()
            assert env.is_closed
        finally:
            release.set()
            evaluator.shutdown()


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires 2+ CUDA devices",
)
class TestEvaluatorMultiDevice:
    def test_eval_on_dedicated_device(self):
        """Training policy on cuda:0, eval on cuda:1."""
        train_device = torch.device("cuda:0")
        eval_device = torch.device("cuda:1")

        env = ContinuousActionVecMockEnv(device=eval_device)
        eval_policy = _make_policy(env).to(eval_device)
        train_policy = _make_policy(env).to(train_device)

        evaluator = Evaluator(env, eval_policy, max_steps=50, device=eval_device)
        try:
            # Pass training weights from cuda:0 -- should be moved to cuda:1
            metrics = evaluator.evaluate(weights=train_policy, step=0)
            assert "eval/reward" in metrics
            assert isinstance(metrics["eval/reward"], float)
        finally:
            evaluator.shutdown()

    def test_async_eval_on_dedicated_device(self):
        """Async eval on a different device from training."""
        train_device = torch.device("cuda:0")
        eval_device = torch.device("cuda:1")

        env = ContinuousActionVecMockEnv(device=eval_device)
        eval_policy = _make_policy(env).to(eval_device)
        train_policy = _make_policy(env).to(train_device)

        evaluator = Evaluator(env, eval_policy, max_steps=50, device=eval_device)
        try:
            evaluator.trigger_eval(weights=train_policy, step=0)
            result = evaluator.wait(timeout=30)
            assert result is not None
            assert "eval/reward" in result
        finally:
            evaluator.shutdown()


class TestEvaluatorPending:
    def test_pending_false_initially(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=50)
        try:
            assert not evaluator.pending
        finally:
            evaluator.shutdown()

    def test_pending_during_async_eval(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=500)
        try:
            evaluator.trigger_eval(step=0)
            assert evaluator.pending
            result = evaluator.wait(timeout=30)
            assert result is not None
            assert not evaluator.pending
        finally:
            evaluator.shutdown()

    def test_pending_cleared_by_poll(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=50)
        try:
            evaluator.trigger_eval(step=0)
            result = evaluator.poll(timeout=30)
            assert result is not None
            assert not evaluator.pending
        finally:
            evaluator.shutdown()

    def test_pending_cleared_by_shutdown(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=5000)
        evaluator.trigger_eval(step=0)
        assert evaluator.pending
        evaluator.shutdown(timeout=5.0)
        assert not evaluator.pending


class TestEvaluatorLazyInit:
    """Tests for lazy env/policy creation when using factories with thread backend."""

    def test_sync_eval_with_factories(self):
        evaluator = Evaluator(
            _make_env,
            policy_factory=lambda env: _make_policy(env),
            max_steps=50,
        )
        try:
            metrics = evaluator.evaluate(step=0)
            assert "eval/reward" in metrics
        finally:
            evaluator.shutdown()

    def test_async_eval_with_factories(self):
        evaluator = Evaluator(
            _make_env,
            policy_factory=lambda env: _make_policy(env),
            max_steps=50,
        )
        try:
            evaluator.trigger_eval(step=0)
            result = evaluator.wait(timeout=30)
            assert result is not None
            assert "eval/reward" in result
        finally:
            evaluator.shutdown()

    def test_lazy_init_deferred_to_worker_thread(self):
        """Verify env/policy are created in the worker thread, not the constructor."""
        creation_thread_names = []

        def tracked_env_factory():
            creation_thread_names.append(threading.current_thread().name)
            return _make_env()

        def tracked_policy_factory(env):
            creation_thread_names.append(threading.current_thread().name)
            return _make_policy(env)

        evaluator = Evaluator(
            tracked_env_factory,
            policy_factory=tracked_policy_factory,
            max_steps=50,
        )
        # Nothing created yet
        assert len(creation_thread_names) == 0

        try:
            evaluator.trigger_eval(step=0)
            result = evaluator.wait(timeout=30)
            assert result is not None
            # Both env and policy created on the worker thread, not MainThread
            assert len(creation_thread_names) == 2
            for name in creation_thread_names:
                assert (
                    name != "MainThread"
                ), f"Expected creation on worker thread, got {name}"
        finally:
            evaluator.shutdown()

    def test_lazy_init_with_weights(self):
        """Weights are applied after lazy creation."""
        train_policy = _make_policy()
        evaluator = Evaluator(
            _make_env,
            policy_factory=lambda env: _make_policy(env),
            max_steps=50,
        )
        try:
            evaluator.trigger_eval(weights=train_policy, step=0)
            result = evaluator.wait(timeout=30)
            assert result is not None
            assert "eval/reward" in result
        finally:
            evaluator.shutdown()


class TestEvaluatorProcess:
    """Tests for the process-based backend.

    Note: the ``spawn`` mp context requires picklable callables, so we
    use top-level functions (``_make_env``, ``_make_policy``) rather than
    lambdas.
    """

    def test_sync_eval(self):
        evaluator = Evaluator(
            _make_env,
            policy_factory=_make_policy,
            max_steps=50,
            backend="process",
        )
        try:
            metrics = evaluator.evaluate(step=0)
            assert "eval/reward" in metrics
            assert "eval/episode_length" in metrics
            assert isinstance(metrics["eval/reward"], float)
        finally:
            evaluator.shutdown()

    def test_async_trigger_and_wait(self):
        evaluator = Evaluator(
            _make_env,
            policy_factory=_make_policy,
            max_steps=50,
            backend="process",
        )
        try:
            evaluator.trigger_eval(step=0)
            assert evaluator.pending
            result = evaluator.wait(timeout=30)
            assert result is not None
            assert "eval/reward" in result
            assert not evaluator.pending
        finally:
            evaluator.shutdown()

    def test_async_trigger_and_poll(self):
        evaluator = Evaluator(
            _make_env,
            policy_factory=_make_policy,
            max_steps=50,
            backend="process",
        )
        try:
            evaluator.trigger_eval(step=0)
            result = evaluator.poll(timeout=30)
            assert result is not None
            assert "eval/reward" in result
        finally:
            evaluator.shutdown()

    def test_with_weights(self):
        train_policy = _make_policy()
        evaluator = Evaluator(
            _make_env,
            policy_factory=_make_policy,
            max_steps=50,
            backend="process",
        )
        try:
            metrics = evaluator.evaluate(weights=train_policy, step=0)
            assert "eval/reward" in metrics
        finally:
            evaluator.shutdown()

    def test_multiple_evals(self):
        evaluator = Evaluator(
            _make_env,
            policy_factory=_make_policy,
            max_steps=50,
            backend="process",
        )
        try:
            for i in range(3):
                evaluator.trigger_eval(step=i)
                result = evaluator.wait(timeout=30)
                assert result is not None
                assert "eval/reward" in result
        finally:
            evaluator.shutdown()

    def test_step_provenance(self):
        evaluator = Evaluator(
            _make_env,
            policy_factory=_make_policy,
            max_steps=50,
            backend="process",
        )
        try:
            metrics = evaluator.evaluate(step=456)
            assert metrics["eval/step"] == 456
        finally:
            evaluator.shutdown()

    def test_video_recorder_dumps_to_process_logger(self, tmp_path):
        # End-to-end: the eval env (with a VideoRecorder) lives in the
        # collector worker process; the recorder logs through a picklable
        # ProcessLogger client back to the parent-owned logger service.
        process_logger = ProcessLogger(_VideoEventsLogger, str(tmp_path))
        evaluator = Evaluator(
            partial(_make_video_env, process_logger.client()),
            policy_factory=_make_policy,
            num_trajectories=2,
            max_steps=10,
            dump_video=True,
            backend="process",
        )
        try:
            evaluator.evaluate(step=3)
            evaluator.evaluate(step=7)
            process_logger.flush(timeout=30)
            records = _read_video_events(tmp_path)
            # exactly one worker-side dump per eval, at the requested step
            assert [record[:2] for record in records] == [
                ["eval_video", "3"],
                ["eval_video", "7"],
            ]
            assert all(int(record[2]) > 0 for record in records)
        finally:
            evaluator.shutdown()
            process_logger.shutdown(timeout=30)

    def test_dump_video_dispatches_compose_dump_in_worker(self, tmp_path):
        dump_path = tmp_path / "dump-step"
        evaluator = Evaluator(
            partial(_make_dump_env, str(dump_path)),
            policy_factory=_make_policy,
            max_steps=50,
            dump_video=True,
            backend="process",
        )
        try:
            evaluator.evaluate(step=456)
            assert dump_path.read_text() == "456"
        finally:
            evaluator.shutdown()

    def test_callback(self):
        results = []

        def cb(metrics):
            results.append(metrics)

        evaluator = Evaluator(
            _make_env,
            policy_factory=_make_policy,
            max_steps=50,
            backend="process",
            on_result=cb,
        )
        try:
            evaluator.evaluate(step=42)
            assert len(results) == 1
            assert results[0]["eval/step"].item() == 42
        finally:
            evaluator.shutdown()

    def test_requires_callable_env(self):
        env = _make_env()
        with pytest.raises(ValueError, match="callable"):
            Evaluator(
                env,
                policy_factory=_make_policy,
                max_steps=50,
                backend="process",
            )

    def test_requires_policy_factory(self):
        with pytest.raises(ValueError, match="policy_factory"):
            Evaluator(
                _make_env,
                policy=_make_policy(),
                max_steps=50,
                backend="process",
            )


def _make_batched_env(num_envs=4, max_steps=5):
    """Create a batched env with StepCounter + RewardSum for testing."""
    return TransformedEnv(
        SerialEnv(
            num_envs,
            lambda: TransformedEnv(
                ContinuousActionVecMockEnv(),
                StepCounter(max_steps=max_steps),
            ),
        ),
        RewardSum(),
    )


def _make_batched_env_no_reward_sum(num_envs=4, max_steps=5):
    """Batched env without RewardSum (fallback path)."""
    return SerialEnv(
        num_envs,
        lambda: TransformedEnv(
            ContinuousActionVecMockEnv(),
            StepCounter(max_steps=max_steps),
        ),
    )


class TestEvaluatorBatchedMetrics:
    """Tests for batched env metric extraction with collector backend."""

    def test_batched_env_reports_num_episodes(self):
        """With RewardSum, evaluator should count completed episodes."""
        env = _make_batched_env(num_envs=4, max_steps=5)
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=20, num_trajectories=5)
        try:
            metrics = evaluator.evaluate(step=0)
            assert "eval/num_episodes" in metrics
            assert metrics["eval/num_episodes"] == 5
            assert "eval/reward" in metrics
            assert "eval/reward_std" in metrics
        finally:
            evaluator.shutdown()

    def test_num_trajectories_controls_episode_count(self):
        """num_trajectories determines how many complete episodes are collected."""
        env = _make_batched_env(num_envs=4, max_steps=5)
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=20, num_trajectories=3)
        try:
            metrics = evaluator.evaluate(step=0)
            assert metrics["eval/num_episodes"] == 3
        finally:
            evaluator.shutdown()

    def test_single_env_with_collector(self):
        """Single env works with the collector backend."""
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=100, num_trajectories=2)
        try:
            metrics = evaluator.evaluate(step=0)
            assert "eval/reward" in metrics
            assert metrics["eval/num_episodes"] == 2
        finally:
            evaluator.shutdown()

    def test_fallback_without_reward_sum(self):
        """Without RewardSum, falls back to summing raw rewards per trajectory."""
        env = _make_batched_env_no_reward_sum(num_envs=4, max_steps=5)
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=20, num_trajectories=3)
        try:
            metrics = evaluator.evaluate(step=0)
            assert "eval/reward" in metrics
            assert isinstance(metrics["eval/reward"], float)
        finally:
            evaluator.shutdown()

    def test_cat_traj_format_metrics(self):
        """Evaluator metrics support flat trajectory batches."""
        env = _make_batched_env(num_envs=4, max_steps=5)
        policy = _make_policy(env)
        evaluator = Evaluator(
            env,
            policy,
            max_steps=20,
            num_trajectories=3,
            collector_kwargs={"traj_format": "cat"},
        )
        try:
            metrics = evaluator.evaluate(step=0)
            assert metrics["eval/num_episodes"] == 3
            assert "eval/reward" in metrics
            assert "eval/episode_length" in metrics
        finally:
            evaluator.shutdown()

    def test_episode_length_from_step_count(self):
        """With StepCounter, episode_length should come from step_count at done."""
        env = _make_batched_env(num_envs=4, max_steps=5)
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=20, num_trajectories=4)
        try:
            metrics = evaluator.evaluate(step=0)
            # StepCounter caps at 5, so episode_length should be ~5
            assert 1 <= metrics["eval/episode_length"] <= 6
        finally:
            evaluator.shutdown()

    def test_missing_traj_info_fallback_invokes_callback(self):
        """Without mask/traj_ids the batch is one trajectory and the caller is told."""
        num_steps = 6
        batch = TensorDict(
            {
                ("next", "reward"): torch.ones(num_steps, 1),
                ("next", "done"): torch.zeros(num_steps, 1, dtype=torch.bool),
            },
            batch_size=[num_steps],
        )
        calls = []
        metrics = _extract_metrics_from_trajectories(
            batch,
            ("next", "reward"),
            ("next", "done"),
            None,
            on_missing_traj_info=lambda: calls.append(1),
        )
        assert len(calls) == 1
        assert metrics["num_episodes"] == 1
        assert metrics["reward"] == pytest.approx(float(num_steps))

    def test_batched_async_metrics(self):
        """Async eval with batched env produces correct metrics."""
        env = _make_batched_env(num_envs=4, max_steps=5)
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=20, num_trajectories=4)
        try:
            evaluator.trigger_eval(step=0)
            result = evaluator.wait(timeout=30)
            assert result is not None
            assert result["eval/num_episodes"] == 4
            assert "eval/reward_std" in result
        finally:
            evaluator.shutdown()


class TestEvaluatorErrors:
    def test_no_policy_raises(self):
        with pytest.raises(ValueError, match="policy.*must be provided"):
            Evaluator(_make_env, max_steps=50)

    def test_both_policy_and_factory_raises(self):
        with pytest.raises(ValueError, match="not both"):
            Evaluator(
                _make_env,
                policy=_make_policy(),
                policy_factory=lambda env: _make_policy(env),
                max_steps=50,
            )

    def test_invalid_backend_raises(self):
        with pytest.raises(ValueError, match="Unknown backend"):
            Evaluator(_make_env, policy=_make_policy(), max_steps=50, backend="invalid")

    def test_invalid_busy_policy_raises(self):
        with pytest.raises(ValueError, match="Unknown busy_policy"):
            Evaluator(
                _make_env,
                policy=_make_policy(),
                max_steps=50,
                busy_policy="replace",
            )


class TestEvaluatorWeightsDict:
    """Tests for the new weights_dict multi-model weight sync API."""

    def test_weights_dict_policy_only(self):
        """weights_dict={"policy": module} should work same as weights=module."""
        env = _make_env()
        policy = _make_policy(env)
        train_policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=50)
        try:
            metrics = evaluator.evaluate(weights_dict={"policy": train_policy}, step=0)
            assert "eval/reward" in metrics
        finally:
            evaluator.shutdown()

    def test_weights_backward_compat(self):
        """Old weights=module API still works alongside new weights_dict."""
        env = _make_env()
        policy = _make_policy(env)
        train_policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=50)
        try:
            metrics = evaluator.evaluate(weights=train_policy, step=0)
            assert "eval/reward" in metrics
        finally:
            evaluator.shutdown()

    def test_weights_and_weights_dict_merged(self):
        """weights goes to 'policy' key if not already in weights_dict."""
        env = _make_env()
        policy = _make_policy(env)
        train_policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=50)
        try:
            # weights_dict doesn't have "policy", so weights fills it
            metrics = evaluator.evaluate(weights=train_policy, weights_dict={}, step=0)
            assert "eval/reward" in metrics
        finally:
            evaluator.shutdown()

    def test_async_weights_dict(self):
        """trigger_eval accepts weights_dict."""
        env = _make_env()
        policy = _make_policy(env)
        train_policy = _make_policy(env)
        evaluator = Evaluator(env, policy, max_steps=50)
        try:
            evaluator.trigger_eval(weights_dict={"policy": train_policy}, step=0)
            result = evaluator.wait(timeout=30)
            assert result is not None
            assert "eval/reward" in result
        finally:
            evaluator.shutdown()


class _ModuleWithExtraState(nn.Module):
    """Test module that defines get_extra_state/set_extra_state."""

    def __init__(self, dim: int = 4):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        self.running_mean = torch.zeros(dim)
        self.running_var = torch.ones(dim)
        self.count = torch.tensor(0)

    def forward(self, x):
        return self.linear(x)

    def get_extra_state(self) -> OrderedDict:
        return OrderedDict(
            running_mean=self.running_mean.clone(),
            running_var=self.running_var.clone(),
            count=self.count.clone(),
        )

    def set_extra_state(self, state: OrderedDict) -> None:
        self.running_mean = state["running_mean"]
        self.running_var = state["running_var"]
        self.count = state["count"]


class TestWeightStrategyExtraState:
    """Tests for WeightStrategy tensordict mode capturing get_extra_state."""

    def test_extract_captures_extra_state(self):
        """extract_weights with tensordict mode captures get_extra_state."""
        module = _ModuleWithExtraState(dim=4)
        module.running_mean.fill_(42.0)
        module.count.fill_(100)

        strategy = WeightStrategy(extract_as="tensordict")
        weights = strategy.extract_weights(module)
        assert "__extra_state__" in weights.keys()
        extra = weights["__extra_state__"]
        assert torch.allclose(extra["running_mean"], torch.tensor(42.0).expand(4))
        assert extra["count"].item() == 100

    def test_extract_no_extra_state(self):
        """Modules without get_extra_state should not have __extra_state__."""
        module = nn.Linear(4, 4)
        strategy = WeightStrategy(extract_as="tensordict")
        weights = strategy.extract_weights(module)
        assert "__extra_state__" not in weights.keys()

    def test_apply_restores_extra_state(self):
        """apply_weights with __extra_state__ calls set_extra_state."""
        src = _ModuleWithExtraState(dim=4)
        src.running_mean.fill_(99.0)
        src.running_var.fill_(2.0)
        src.count.fill_(50)

        dst = _ModuleWithExtraState(dim=4)
        assert dst.running_mean.sum().item() == 0.0

        strategy = WeightStrategy(extract_as="tensordict")
        weights = strategy.extract_weights(src)
        strategy.apply_weights(dst, weights, inplace=True)

        assert torch.allclose(dst.running_mean, torch.tensor(99.0).expand(4))
        assert torch.allclose(dst.running_var, torch.tensor(2.0).expand(4))
        assert dst.count.item() == 50

    def test_apply_extra_state_is_idempotent(self):
        """apply_weights does not consume __extra_state__ from the input weights."""
        src = _ModuleWithExtraState(dim=4)
        src.running_mean.fill_(11.0)
        src.count.fill_(9)
        dst = _ModuleWithExtraState(dim=4)

        strategy = WeightStrategy(extract_as="tensordict")
        weights = strategy.extract_weights(src)

        strategy.apply_weights(dst, weights, inplace=True)
        dst.running_mean.zero_()
        dst.count.zero_()
        strategy.apply_weights(dst, weights, inplace=True)

        assert "__extra_state__" in weights.keys()
        assert torch.allclose(dst.running_mean, torch.tensor(11.0).expand(4))
        assert dst.count.item() == 9

    def test_apply_plain_tensor_weights_outofplace_preserves_state_dict(self):
        """Out-of-place application casts plain tensors back to parameters."""
        src = nn.Linear(4, 4)
        dst = nn.Linear(4, 4)
        strategy = WeightStrategy(extract_as="tensordict")
        weights = TensorDict.from_module(src).data.detach().clone()
        state_dict_keys = set(dst.state_dict())

        strategy.apply_weights(dst, weights, inplace=False)
        strategy.apply_weights(dst, weights, inplace=False)

        assert set(dst.state_dict()) == state_dict_keys
        assert torch.allclose(dst.weight, src.weight)
        assert torch.allclose(dst.bias, src.bias)

    def test_apply_extra_state_outofplace(self):
        """apply_weights out-of-place also restores extra_state."""
        src = _ModuleWithExtraState(dim=4)
        src.running_mean.fill_(7.0)
        src.count.fill_(3)

        dst = _ModuleWithExtraState(dim=4)

        strategy = WeightStrategy(extract_as="tensordict")
        weights = strategy.extract_weights(src)
        strategy.apply_weights(dst, weights, inplace=False)

        assert torch.allclose(dst.running_mean, torch.tensor(7.0).expand(4))
        assert dst.count.item() == 3

    def test_state_dict_mode_already_captures_extra(self):
        """state_dict mode should already capture extra_state via PyTorch."""
        module = _ModuleWithExtraState(dim=4)
        module.running_mean.fill_(5.0)

        strategy = WeightStrategy(extract_as="state_dict")
        weights = strategy.extract_weights(module)
        # state_dict() includes extra_state under a special key
        assert isinstance(weights, dict)

    def test_roundtrip_preserves_params_and_extra(self):
        """Full roundtrip: extract -> apply preserves both params and extra."""
        src = _ModuleWithExtraState(dim=4)
        nn.init.constant_(src.linear.weight, 3.0)
        nn.init.constant_(src.linear.bias, 1.0)
        src.running_mean.fill_(10.0)
        src.count.fill_(25)

        dst = _ModuleWithExtraState(dim=4)
        nn.init.constant_(dst.linear.weight, 0.0)
        nn.init.constant_(dst.linear.bias, 0.0)

        strategy = WeightStrategy(extract_as="tensordict")
        weights = strategy.extract_weights(src)
        strategy.apply_weights(dst, weights, inplace=True)

        # Check params were updated
        assert torch.allclose(
            dst.linear.weight, torch.tensor(3.0).expand_as(dst.linear.weight)
        )
        assert torch.allclose(
            dst.linear.bias, torch.tensor(1.0).expand_as(dst.linear.bias)
        )
        # Check extra_state was updated
        assert torch.allclose(dst.running_mean, torch.tensor(10.0).expand(4))
        assert dst.count.item() == 25


class TestEvaluatorProcessBackendAsMultiCollector:
    """Tests that backend='process' uses MultiSyncCollector internally."""

    def test_process_backend_sync_eval(self):
        """Process backend sync eval works via MultiSyncCollector."""
        evaluator = Evaluator(
            _make_env,
            policy_factory=_make_policy,
            max_steps=50,
            backend="process",
        )
        try:
            metrics = evaluator.evaluate(step=0)
            assert "eval/reward" in metrics
            assert "eval/episode_length" in metrics
        finally:
            evaluator.shutdown()

    def test_process_backend_async_eval(self):
        """Process backend async eval works via MultiSyncCollector."""
        evaluator = Evaluator(
            _make_env,
            policy_factory=_make_policy,
            max_steps=50,
            backend="process",
        )
        try:
            evaluator.trigger_eval(step=0)
            result = evaluator.wait(timeout=30)
            assert result is not None
            assert "eval/reward" in result
        finally:
            evaluator.shutdown()

    def test_process_backend_with_weights(self):
        """Process backend with weight transfer works."""
        train_policy = _make_policy()
        with torch.no_grad():
            for parameter in train_policy.parameters():
                parameter.fill_(1.25)
        evaluator = Evaluator(
            _make_env,
            policy_factory=_make_policy,
            max_steps=50,
            backend="process",
        )
        try:
            metrics = evaluator.evaluate(weights=train_policy, step=0)
            assert "eval/reward" in metrics
            worker_state = evaluator._backend._collector.state_dict()["worker0"][
                "policy_state_dict"
            ]
            for key, value in train_policy.state_dict().items():
                torch.testing.assert_close(worker_state[key], value)
        finally:
            evaluator.shutdown()

    def test_process_backend_stateless_policy_without_weights(self):
        """A stateless process policy does not initialize weight transport."""
        action_spec = _make_env().action_spec
        evaluator = Evaluator(
            _make_env,
            policy_factory=partial(RandomPolicy, action_spec),
            max_steps=50,
            backend="process",
        )
        try:
            metrics = evaluator.evaluate(step=0)
            assert "eval/reward" in metrics
            assert not evaluator._backend._collector._weight_sync_schemes
            with pytest.raises(TypeError, match="requires an nn.Module policy"):
                evaluator.evaluate(weights=TensorDict({"weight": torch.ones(())}))
        finally:
            evaluator.shutdown()

    def test_process_backend_enables_weights_after_unweighted_eval(self):
        """The first weight update rebuilds an unconfigured process collector."""
        train_policy = _make_policy()
        with torch.no_grad():
            for parameter in train_policy.parameters():
                parameter.fill_(1.25)
        evaluator = Evaluator(
            _make_env,
            policy_factory=_make_policy,
            max_steps=50,
            backend="process",
        )
        try:
            evaluator.evaluate(step=0)
            unconfigured_collector = evaluator._backend._collector
            assert not unconfigured_collector._weight_sync_schemes

            evaluator.evaluate(weights=train_policy, step=1)

            assert evaluator._backend._collector is not unconfigured_collector
            worker_state = evaluator._backend._collector.state_dict()["worker0"][
                "policy_state_dict"
            ]
            for key, value in train_policy.state_dict().items():
                torch.testing.assert_close(worker_state[key], value)
        finally:
            evaluator.shutdown()

    def test_process_backend_requires_callable(self):
        """Process backend requires env to be a callable."""
        env = _make_env()
        with pytest.raises(ValueError, match="callable"):
            Evaluator(
                env,
                policy_factory=_make_policy,
                max_steps=50,
                backend="process",
            )

    def test_process_backend_requires_policy_factory(self):
        """Process backend requires policy_factory."""
        with pytest.raises(ValueError, match="policy_factory"):
            Evaluator(
                _make_env,
                policy=_make_policy(),
                max_steps=50,
                backend="process",
            )


def _make_vecnorm_env():
    """Create an env with VecNormV2 transform."""
    base = ContinuousActionVecMockEnv()
    return TransformedEnv(
        base,
        VecNormV2(
            in_keys=["observation"],
            out_keys=["observation"],
        ),
    )


class TestEvaluatorVecNormFreeze:
    """Tests that VecNormV2 transforms are frozen in eval environments."""

    def test_freeze_vecnorm_utility(self):
        """_freeze_vecnorm freezes VecNormV2 transforms."""
        env = _make_vecnorm_env()
        assert not env.transform.frozen
        _freeze_vecnorm(env)
        assert env.transform.frozen

    def test_freeze_vecnorm_nested(self):
        """_freeze_vecnorm handles nested Compose transforms."""
        base = ContinuousActionVecMockEnv()
        vecnorm = VecNormV2(in_keys=["observation"], out_keys=["observation"])
        env = TransformedEnv(base, Compose(StepCounter(), vecnorm))
        assert not vecnorm.frozen
        _freeze_vecnorm(env)
        assert vecnorm.frozen

    def test_evaluator_freezes_eager_env(self):
        """Evaluator freezes VecNormV2 when env is passed directly."""
        env = _make_vecnorm_env()
        policy = _make_policy(env)
        assert not env.transform.frozen

        evaluator = Evaluator(env, policy, max_steps=50)
        try:
            # VecNormV2 should be frozen after construction
            assert env.transform.frozen
            metrics = evaluator.evaluate(step=0)
            assert "eval/reward" in metrics
        finally:
            evaluator.shutdown()

    def test_evaluator_freezes_factory_env(self):
        """Evaluator freezes VecNormV2 when env is a factory."""
        frozen_flags = []

        def tracked_env_factory():
            env = _make_vecnorm_env()
            # Not frozen at creation
            frozen_flags.append(env.transform.frozen)
            return env

        evaluator = Evaluator(
            tracked_env_factory,
            policy_factory=_make_policy,
            max_steps=50,
        )
        try:
            metrics = evaluator.evaluate(step=0)
            assert "eval/reward" in metrics
            # Factory created env unfrozen, but evaluator froze it
            assert frozen_flags[0] is False
            # The env inside the evaluator should now be frozen
            assert evaluator._backend._env.transform.frozen
        finally:
            evaluator.shutdown()

    def test_wrap_env_creator_frozen(self):
        """_wrap_env_factory_frozen preserves EnvCreator type + meta_data."""
        creator = EnvCreator(_make_vecnorm_env, share_memory=False)
        assert isinstance(creator, EnvCreator)

        frozen_creator = _wrap_env_factory_frozen(creator)
        # Should still be an EnvCreator (subclass)
        assert isinstance(frozen_creator, EnvCreator)
        # meta_data should be preserved from the original
        assert frozen_creator.meta_data is not None

        # Env created from the frozen creator should have VecNormV2 frozen
        env = frozen_creator()
        assert isinstance(env, TransformedEnv)
        assert env.transform.frozen
        env.close()

    def test_wrap_plain_callable_frozen(self):
        """_wrap_env_factory_frozen works with plain callables."""
        frozen_factory = _wrap_env_factory_frozen(_make_vecnorm_env)
        # Not an EnvCreator
        assert not isinstance(frozen_factory, EnvCreator)

        env = frozen_factory()
        assert isinstance(env, TransformedEnv)
        assert env.transform.frozen
        env.close()

    def test_frozen_vecnorm_stats_not_updated(self):
        """Frozen VecNormV2 should not update running stats during eval."""
        env = _make_vecnorm_env()
        policy = _make_policy(env)

        evaluator = Evaluator(env, policy, max_steps=50)
        try:
            # Initialize the VecNormV2 with one step so stats exist
            td = env.reset()
            env.transform.frozen = False  # temporarily unfreeze to init
            env.step(policy(td))
            env.transform.freeze()  # re-freeze

            # Record count before eval
            count_before = env.transform._count.clone()

            # Run eval — should NOT update the count
            evaluator.evaluate(step=0)

            count_after = env.transform._count.clone()
            assert (
                count_before == count_after
            ).all(), "VecNormV2 count was updated during eval"
        finally:
            evaluator.shutdown()


def _unit_reward(env):
    return TransformedEnv(env, RewardScaling(loc=1.0, scale=0.0))


class TestEvaluatorEpisodeSampling:
    @pytest.mark.parametrize(
        "episode_sampling,lengths",
        [("first_done", [2, 6, 21, 2, 2, 2]), ("per_env", [2, 6, 21, 2, 6, 21])],
    )
    def test_episode_sampling(self, episode_sampling, lengths):
        env = _unit_reward(
            SerialEnv(3, [partial(CountingEnv, max_steps=m) for m in (1, 5, 20)])
        )
        evaluator = Evaluator(
            env,
            CountingEnvCountPolicy(env.action_spec),
            num_trajectories=6,
            max_steps=100,
            episode_sampling=episode_sampling,
        )
        result = evaluator.evaluate()
        evaluator.shutdown()
        assert result["eval/reward"] == pytest.approx(sum(lengths) / len(lengths))
        assert result["eval/episode_length"] == pytest.approx(
            sum(lengths) / len(lengths)
        )

    def test_evaluate_episodes(self):
        env = _unit_reward(
            SerialEnv(3, [partial(CountingEnv, max_steps=m) for m in (1, 5, 20)])
        )
        evaluator = Evaluator(
            env,
            CountingEnvCountPolicy(env.action_spec),
            num_trajectories=5,
            max_steps=10,
        )
        episodes = evaluator.evaluate_episodes()
        result = evaluator.evaluate()
        evaluator.shutdown()
        lengths = torch.tensor([2, 6, 10, 2, 6])
        torch.testing.assert_close(episodes["episode_length"], lengths)
        torch.testing.assert_close(episodes["episode_reward"], lengths.float())
        torch.testing.assert_close(
            episodes["truncated"], torch.tensor([False, False, True, False, False])
        )
        torch.testing.assert_close(episodes["env_index"], torch.tensor([0, 1, 2, 0, 1]))
        assert result["eval/step"] == 0

    def test_evaluate_episodes_restores_policy_mode(self):
        env = _make_env()
        policy = _make_policy(env)
        evaluator = Evaluator(env, policy, num_trajectories=2, max_steps=5)
        policy.eval()
        evaluator.evaluate_episodes()
        assert not policy.training

        def fail(module, args, output):
            raise RuntimeError("policy failed")

        policy.train()
        handle = policy.module.register_forward_hook(fail)
        with pytest.raises(RuntimeError, match="policy failed"):
            evaluator.evaluate_episodes()
        assert policy.training
        handle.remove()
        assert evaluator.evaluate_episodes().batch_size == torch.Size([2])
        evaluator.shutdown()

    @pytest.mark.parametrize(
        "device",
        [
            pytest.param(
                "cuda",
                marks=[
                    pytest.mark.gpu,
                    pytest.mark.skipif(
                        not torch.cuda.is_available(), reason="needs CUDA"
                    ),
                ],
            ),
            pytest.param(
                "mps",
                marks=pytest.mark.skipif(
                    not torch.backends.mps.is_available(), reason="needs MPS"
                ),
            ),
        ],
    )
    def test_evaluate_episodes_policy_device(self, device):
        env = ContinuousActionVecMockEnv(device="cpu")
        policy = _make_policy(env)
        expected = Evaluator(
            env, policy, num_trajectories=4, max_steps=5
        ).evaluate_episodes(seed=0)
        evaluator = Evaluator(env, policy.to(device), num_trajectories=4, max_steps=5)
        episodes = evaluator.evaluate_episodes(seed=0)
        evaluator.shutdown()
        torch.testing.assert_close(episodes, expected)

    @pytest.mark.parametrize(
        "device",
        [
            "cpu",
            pytest.param(
                "cuda",
                marks=[
                    pytest.mark.gpu,
                    pytest.mark.skipif(
                        not torch.cuda.is_available(), reason="needs CUDA"
                    ),
                ],
            ),
            pytest.param(
                "mps",
                marks=pytest.mark.skipif(
                    not torch.backends.mps.is_available(), reason="needs MPS"
                ),
            ),
        ],
    )
    def test_seed(self, device):
        env = _unit_reward(CountingEnv(max_steps=5, device=device))
        evaluator = Evaluator(
            env, RandomPolicy(env.action_spec), num_trajectories=8, max_steps=100
        )
        get_rng_state = {
            "cpu": torch.get_rng_state,
            "cuda": torch.cuda.get_rng_state,
            "mps": torch.mps.get_rng_state,
        }[device]
        rng_state = get_rng_state()
        lengths = [
            evaluator.evaluate_episodes(seed=seed)["episode_length"]
            for seed in (0, 0, 1)
        ]
        evaluator.shutdown()
        assert torch.equal(get_rng_state(), rng_state)
        torch.testing.assert_close(lengths[0], lengths[1])
        assert not torch.equal(lengths[0], lengths[2])

    def test_invalid_combinations(self):
        with pytest.raises(ValueError, match="per_env"):
            Evaluator(
                _make_env,
                policy_factory=_make_policy,
                max_steps=10,
                episode_sampling="per_env",
                backend="process",
            )
        evaluator = Evaluator(_make_env, policy_factory=_make_policy, backend="process")
        with pytest.raises(ValueError, match="evaluate_episodes"):
            evaluator.evaluate_episodes()
        evaluator.shutdown()
        evaluator = Evaluator(_make_env(), _make_policy())
        with pytest.raises(ValueError, match="integer max_steps"):
            evaluator.evaluate_episodes()
        evaluator.shutdown()


class TestEvaluationStats:
    @pytest.mark.parametrize(
        "statistic,expected,upper",
        [("mean", 12.5, 37.5), ("median", 0.0, 0.0), ("iqm", 0.0, 25.0)],
    )
    def test_bootstrap_estimate(self, statistic, expected, upper):
        values = torch.tensor([[0.0] * 7 + [100.0], [7.0] * 8])
        summary = bootstrap_estimate(
            values, statistic=statistic, generator=torch.Generator().manual_seed(0)
        )
        torch.testing.assert_close(summary["estimate"], torch.tensor([expected, 7.0]))
        torch.testing.assert_close(summary["ci_low"], torch.tensor([0.0, 7.0]))
        torch.testing.assert_close(summary["ci_high"], torch.tensor([upper, 7.0]))
        transposed = bootstrap_estimate(
            values.T, 0, statistic=statistic, generator=torch.Generator().manual_seed(0)
        )
        assert (transposed == summary).all()

    def test_paired_comparison(self):
        first = torch.tensor([3.0, 5.0, 4.0, 6.0])
        second = first - torch.tensor([1.0, 1.0, 0.0, -1.0])
        result = paired_comparison(first, second)
        torch.testing.assert_close(result["estimate"], torch.tensor(0.25))
        torch.testing.assert_close(
            result["probability_of_improvement"], torch.tensor(0.625)
        )
        assert result["ci_low"] <= 0.25 <= result["ci_high"]


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-x"])
