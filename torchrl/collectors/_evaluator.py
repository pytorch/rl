# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Unified evaluator with pluggable thread / process / Ray backends.

This module provides :class:`Evaluator`, a single entry-point for running
evaluation rollouts either synchronously (blocking) or asynchronously
(in the background) during RL training.

Internally, the evaluator uses a :class:`~torchrl.collectors.Collector` with
``trajs_per_batch`` to collect complete trajectories.  The collector
pre-allocates buffers and writes in-place — O(1) GPU allocations vs O(n)
per step with ``env.rollout()`` — yielding significant speedups for batched
eval environments.

Typical usage -- **thread backend** (default)::

    from torchrl.collectors import Evaluator

    evaluator = Evaluator(
        make_eval_env,
        eval_policy,
        max_steps=1000,
        on_result=lambda result: logger.log_metrics(
            {k: v.item() for k, v in result.items() if k != "eval/step"},
            step=result["eval/step"].item(),
        ),
    )

    # Non-blocking: trigger and poll later
    evaluator.trigger_eval(train_policy, step=collected_frames)
    result = evaluator.poll()  # None while still running

    # Or blocking:
    metrics = evaluator.evaluate(train_policy, step=collected_frames)

    evaluator.shutdown()

Typical usage -- **process backend** (dedicated eval device)::

    evaluator = Evaluator(
        lambda: make_eval_env(device="cuda:7"),
        policy_factory=lambda env: make_eval_policy(env).to("cuda:7"),
        max_steps=1000,
        backend="process",
    )

    evaluator.trigger_eval(train_policy, step=collected_frames)
    # ... training continues ...
    if not evaluator.pending:
        result = evaluator.poll()

    evaluator.shutdown()

Typical usage -- **Ray backend**::

    evaluator = Evaluator(
        make_eval_env,
        policy_factory=make_eval_policy,
        max_steps=1000,
        backend="ray",
        init_fn=my_init_fn,
        num_gpus=1,
    )

    evaluator.trigger_eval(weights, step=step)
    result = evaluator.poll()
    evaluator.shutdown()
"""

from __future__ import annotations

import abc
import contextlib
import importlib
import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from types import SimpleNamespace
from typing import Any, Literal

import torch
import torch.nn as nn
from tensordict import pad, TensorDict, TensorDictBase
from tensordict.nn import TensorDictModuleBase
from torchrl._utils import implement_for, logger as torchrl_logger
from torchrl.envs import EnvBase
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.weight_update import MultiProcessWeightSyncScheme, WeightStrategy

_has_ray = importlib.util.find_spec("ray") is not None

logger = logging.getLogger(__name__)

NestedKey = str | tuple[str, ...]


class Evaluator:
    """Unified sync / async evaluator with pluggable backend.

    The evaluator wraps an environment and a policy and provides two modes of
    operation:

    * **Synchronous** -- call :meth:`evaluate` to run a blocking evaluation
      and get metrics back immediately.
    * **Asynchronous** -- call :meth:`trigger_eval` to kick off an evaluation
      in the background, then :meth:`poll` (non-blocking) or :meth:`wait`
      (blocking) to retrieve the result.  Use the :attr:`pending` property
      to check whether an evaluation is currently in progress. Results can
      also be consumed via an ``on_result`` callback.

    Internally, a :class:`~torchrl.collectors.Collector` is used with
    ``trajs_per_batch=num_trajectories`` to collect complete episodes.  The
    collector pre-allocates buffers and writes in-place — O(1) GPU
    allocations vs O(n) per step — yielding significant speedups for
    batched eval environments.

    Three backends are available:

    * ``"thread"`` (default) -- runs in a daemon thread.  Low overhead,
      well suited for GPU-bound evaluation where the GIL is released by
      CUDA ops.  When *env* is a callable **and** *policy_factory* is
      provided, both are created lazily inside the worker thread, which is
      useful for dedicated eval devices.
    * ``"process"`` -- runs in a child process (``spawn`` context).  The
      env and policy are always created inside the child process, giving
      full CUDA context isolation and avoiding the GIL entirely.  Requires
      *env* to be a callable and *policy_factory* to be provided.
    * ``"ray"`` -- runs in a Ray actor, suitable for distributed setups.
      Requires *env* to be a callable and *policy_factory* to be provided.

    **Backpressure / overlap policy**: calling :meth:`trigger_eval` while a
    previous evaluation is still running skips the new request by default
    (``busy_policy="skip"``), raises immediately
    (``busy_policy="error"``), or queues the new request
    (``busy_policy="queue"``). :meth:`trigger_eval` returns ``True`` when a
    request was accepted and ``False`` when it was skipped.

    **Callback thread-safety**: when ``on_result`` is provided, it is
    invoked from the evaluator's async coordination thread after the
    rollout completes. If the callback writes to a logger, the callback is
    responsible for any locking it needs.

    **Dedicated eval device** (multi-GPU example)::

        evaluator = Evaluator(
            lambda: make_env(device="cuda:7"),
            policy_factory=lambda env: make_policy(env).to("cuda:7"),
            max_steps=1000,
            backend="process",  # or "thread"
        )

    **Batched eval environments**: for best results, add a
    :class:`~torchrl.envs.transforms.RewardSum` transform to the eval
    env so that per-episode returns are tracked.  Without it, the
    evaluator falls back to summing raw rewards over each trajectory.

    **Eval video logging**: when the eval env contains a
    :class:`~torchrl.record.VideoRecorder`, each evaluation ends with a
    ``dump(step=...)`` on the env transforms of the collector that ran
    the rollout (disable with ``dump_video=False``).  The recorder must
    be attached to the *outermost* env: recorders nested inside the
    worker envs of a :class:`~torchrl.envs.SerialEnv` /
    :class:`~torchrl.envs.ParallelEnv` are not reached by the dump and
    would accumulate frames indefinitely.  With ``backend="process"``
    the recorder lives inside the collector worker, so build it in the
    env factory around a picklable logger client such as
    :meth:`ProcessLogger.client()
    <torchrl.record.loggers.process.ProcessLogger.client>`::

        from torchrl.record import VideoRecorder
        from torchrl.record.loggers import CSVLogger, ProcessLogger

        logger = ProcessLogger(CSVLogger, exp_name="run", log_dir="logs")
        video_client = logger.client()

        def make_eval_env():
            env = make_env()
            env.append_transform(VideoRecorder(video_client, tag="eval/video"))
            return env

        evaluator = Evaluator(
            make_eval_env,
            policy_factory=make_eval_policy,
            max_steps=1000,
            backend="process",
        )

    Args:
        env: An :class:`~torchrl.envs.EnvBase` instance **or** a callable
            that returns one.  For the ``"process"`` and ``"ray"`` backends
            the callable form is required.  For the ``"thread"`` backend,
            when combined with *policy_factory*, passing a callable defers
            construction to the worker thread.
        policy: The evaluation policy.  Mutually exclusive with
            *policy_factory*.

    Keyword Args:
        policy_factory: A callable ``(env) -> policy`` used to build the
            policy.  Required for the ``"process"`` and ``"ray"`` backends.
            For ``"thread"``, if both *env* (callable) and *policy_factory*
            are provided, construction is deferred to the worker thread.
        num_trajectories (int): Number of complete episodes to collect per
            evaluation round.  A :class:`~torchrl.collectors.Collector` is
            used internally with ``trajs_per_batch=num_trajectories``.
            Default: ``10``.
        max_steps (int or None): Maximum environment steps per episode,
            passed as ``max_frames_per_traj`` to the internal collector.
            When ``None``, episodes run until done with no step limit.
            Default: ``None``.
        frames_per_batch (int or None): Internal collection batch size
            (env steps per collector iteration).  If ``None``, defaults to
            ``max_steps``.  This is purely internal — output granularity
            is controlled by *num_trajectories*.
        collector_cls: Which collector class to use.  Accepts a class or a
            string name resolved from :mod:`torchrl.collectors` (e.g.
            ``"Collector"``).
            Default: ``None`` (uses :class:`~torchrl.collectors.Collector`).
        collector_kwargs (dict or None): Extra keyword arguments forwarded
            to the collector constructor.
        log_prefix (str): Prefix prepended to all logged metric names.
            Default: ``"eval"``.
        reward_keys: Nested key(s) for reading the reward from the
            tensordict.  Default: ``("next", "reward")``.
        done_keys: Nested key(s) for reading the done flag.
            Default: ``("next", "done")``.
        device: Device for the evaluation policy.  If ``None``, inferred
            from the policy parameters.
        exploration_type: Exploration mode during evaluation.
            Default: :attr:`ExplorationType.DETERMINISTIC`.
        metrics_fn: Optional ``(TensorDictBase) -> dict[str, float]``
            called on every trajectory batch to extract custom metrics.
        dump_video (bool): Call ``dump()`` on :class:`VideoRecorder`
            transforms after each evaluation. Process-backed collectors invoke
            the transform in their worker and can use a service-backed logger.
            Default: ``True``.
        on_result: Optional ``(TensorDictBase) -> None`` invoked after each
            completed evaluation. The callback receives a flat tensordict
            with the same prefixed metric names returned by
            :meth:`evaluate`, :meth:`poll`, and :meth:`wait`.
        episode_sampling (str): How episodes are gathered from a batched
            environment. ``"first_done"`` (default) keeps the first
            ``num_trajectories`` episodes to finish, which biases the sample
            towards short episodes, even with identical sub-environments.
            ``"per_env"`` rolls the environment out with
            ``break_when_all_done=True`` so that each rollout yields exactly
            one episode per sub-environment; it requires the ``"thread"``
            backend without ``weight_sync_schemes`` and an integer
            ``max_steps``. :meth:`evaluate_episodes` always samples
            ``"per_env"``. Default: ``"first_done"``.
        busy_policy (str): Behaviour when :meth:`trigger_eval` is called
            while another async evaluation is still pending. ``"skip"``
            returns ``False`` without scheduling a new request (default).
            ``"error"`` raises immediately. ``"queue"`` enqueues the new
            request and runs it when the current evaluation finishes.

            .. warning::
                With ``busy_policy="queue"``, each queued request stores a
                copy of the weights dict. For large models this can consume
                significant memory. Prefer checking :attr:`pending` and
                skipping triggers instead.
        weight_sync_schemes (dict or None): A dict mapping model IDs to
            :class:`~torchrl.weight_update.WeightSyncScheme` instances.
            When provided, a :class:`~torchrl.collectors.MultiSyncCollector`
            with a single worker is used for process-level CUDA isolation
            and scheme-based weight transfer.  Model IDs follow the
            collector convention: ``"policy"`` for the main policy,
            ``"env.transform[0]"`` for env transforms, etc.
            Example::

                from torchrl.weight_update import MultiProcessedWeightSyncScheme
                evaluator = Evaluator(
                    env=make_eval_env,
                    policy_factory=make_eval_policy,
                    weight_sync_schemes={
                        "policy": MultiProcessedWeightSyncScheme(),
                        "env.transform[0]": MultiProcessedWeightSyncScheme(),
                    },
                    max_steps=1000,
                )
        backend (str): ``"thread"`` (default), ``"process"``, or ``"ray"``.
            The ``"process"`` backend is implemented as a thread backend
            with a :class:`~torchrl.collectors.MultiSyncCollector` (1
            worker) running in a child process.  This provides full CUDA
            context isolation without custom queue management.
        init_fn: Callable invoked at the start of the worker / actor
            process, before any evaluation work (and, ideally, before any
            ``torch`` import inside that process).  Used by both the
            ``"process"`` and ``"ray"`` backends.  Typical use case: start
            Isaac Lab's ``AppLauncher`` in headless mode.  Ignored by the
            ``"thread"`` backend because no new process is spawned.
        num_gpus (int): (*Ray only*) GPUs requested for the actor.
            Default: ``1``.
        ray_kwargs (dict): (*Ray only*) Extra keyword arguments forwarded
            to ``ray.remote()``.
    """

    def __init__(
        self,
        env: EnvBase | Callable[[], EnvBase],
        policy: TensorDictModuleBase | Callable | None = None,
        *,
        policy_factory: Callable[..., Callable] | None = None,
        num_trajectories: int = 10,
        max_steps: int | None = None,
        frames_per_batch: int | None = None,
        collector_cls: type | str | None = None,
        collector_kwargs: dict | None = None,
        weight_sync_schemes: dict[str, Any] | None = None,
        log_prefix: str = "eval",
        reward_keys: NestedKey = ("next", "reward"),
        done_keys: NestedKey = ("next", "done"),
        device: torch.device | str | None = None,
        exploration_type: ExplorationType = ExplorationType.DETERMINISTIC,
        metrics_fn: Callable[[TensorDictBase], dict[str, float]] | None = None,
        dump_video: bool = True,
        on_result: Callable[[TensorDictBase], None] | None = None,
        episode_sampling: Literal["first_done", "per_env"] = "first_done",
        busy_policy: str = "skip",
        # Backend selection
        backend: str = "thread",
        # Ray-specific
        init_fn: Callable[[], None] | None = None,
        num_gpus: int = 1,
        ray_kwargs: dict | None = None,
    ) -> None:
        self._log_prefix = log_prefix
        self._reward_keys = reward_keys
        self._done_keys = done_keys
        self._exploration_type = exploration_type
        self._metrics_fn = metrics_fn
        self._on_result = on_result
        self._step_counter = 0
        self._dump_video = dump_video
        if busy_policy not in {"skip", "error", "queue"}:
            raise ValueError(
                f"Unknown busy_policy {busy_policy!r}. Choose 'skip', 'error' "
                "or 'queue'."
            )
        self._busy_policy = busy_policy
        if episode_sampling not in {"first_done", "per_env"}:
            raise ValueError(
                f"Unknown episode_sampling {episode_sampling!r}. Choose "
                "'first_done' or 'per_env'."
            )
        if episode_sampling == "per_env" and (
            backend != "thread" or weight_sync_schemes is not None or max_steps is None
        ):
            raise ValueError(
                "episode_sampling='per_env' requires backend='thread', no "
                "weight_sync_schemes and an integer max_steps."
            )
        self._async_lock = threading.Lock()
        self._async_trigger = threading.Event()
        self._ready_result = threading.Event()
        self._async_requests: deque[
            tuple[dict[str, TensorDictBase] | None, int]
        ] = deque()
        self._ready_results: deque[dict[str, Any]] = deque()
        self._async_shutdown = False
        self._async_thread: threading.Thread | None = None

        if backend in ("thread", "process"):
            # The process backend is implemented as a thread backend
            # with a MultiSyncCollector (1 worker) running in a child
            # process.  This eliminates custom process management and
            # uses the weight_sync_schemes infrastructure for weight
            # transfer.
            auto_process_weight_sync = (
                backend == "process" and weight_sync_schemes is None
            )
            use_multi_collector = (
                backend == "process" or weight_sync_schemes is not None
            )
            if use_multi_collector:
                env_is_callable = callable(env) and not isinstance(env, EnvBase)
                if not env_is_callable:
                    raise ValueError(
                        f"The {backend!r} backend with weight_sync_schemes "
                        "(or backend='process') requires `env` to be a callable "
                        "(factory function) because the env is created inside "
                        "a child process."
                    )
                if policy_factory is None:
                    raise ValueError(
                        f"The {backend!r} backend with weight_sync_schemes "
                        "(or backend='process') requires `policy_factory` "
                        "(a callable `(env) -> policy`) because the policy is "
                        "created inside a child process."
                    )
            self._backend: _EvalBackend = _ThreadEvalBackend(
                env=env,
                policy=policy,
                policy_factory=policy_factory,
                num_trajectories=num_trajectories,
                max_steps=max_steps,
                frames_per_batch=frames_per_batch,
                collector_cls=collector_cls,
                collector_kwargs=collector_kwargs,
                device=device,
                exploration_type=exploration_type,
                reward_keys=reward_keys,
                done_keys=done_keys,
                metrics_fn=metrics_fn,
                weight_sync_schemes=weight_sync_schemes,
                use_multi_collector=use_multi_collector,
                auto_process_weight_sync=auto_process_weight_sync,
                init_fn=init_fn,
                per_env=episode_sampling == "per_env",
            )
        elif backend == "ray":
            self._backend = _RayEvalBackend(
                env_maker=env,
                policy_factory=policy_factory,
                max_steps=max_steps,
                reward_keys=reward_keys,
                init_fn=init_fn,
                num_gpus=num_gpus,
                ray_kwargs=ray_kwargs or {},
            )
        else:
            raise ValueError(
                f"Unknown backend {backend!r}. " "Choose 'thread', 'process', or 'ray'."
            )

    # ------------------------------------------------------------------
    # Synchronous API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        weights: TensorDictBase | nn.Module | None = None,
        step: int | None = None,
        *,
        weights_dict: dict[str, TensorDictBase | nn.Module] | None = None,
    ) -> dict[str, Any]:
        """Run a blocking evaluation rollout.

        Args:
            weights: Policy weights to load before the rollout.  Accepts a
                :class:`TensorDictBase` (e.g. from
                ``TensorDict.from_module(policy).data``) or an
                :class:`nn.Module` (weights are extracted automatically).
                If ``None`` the current policy weights are used.
            step: Logging step.  If ``None`` an internal counter is used.

        Keyword Args:
            weights_dict: A dict mapping ``model_id`` strings to weight
                sources (``nn.Module`` or ``TensorDictBase``).  Use this
                to sync multiple models (e.g. policy + env transforms).
                When provided, *weights* is treated as
                ``weights_dict["policy"]`` if ``"policy"`` is not already
                in the dict.

        Returns:
            dict with at least ``"<prefix>/reward"`` and
            ``"<prefix>/episode_length"`` keys.
        """
        prepared = self._prepare_weights_dict(weights, weights_dict)
        step = self._next_step(step)
        raw = self._backend.run_sync(prepared, step)
        result = self._finalize(raw)
        self._invoke_on_result(result)
        return result

    def evaluate_episodes(
        self,
        weights: TensorDictBase | nn.Module | None = None,
        step: int | None = None,
        *,
        weights_dict: dict[str, TensorDictBase | nn.Module] | None = None,
        seed: int | None = None,
    ) -> TensorDictBase:
        """Run a blocking evaluation and return one entry per episode.

        Episodes are always sampled ``"per_env"`` (see ``episode_sampling``):
        each rollout of the environment contributes exactly one episode per
        sub-environment until ``num_trajectories`` episodes are gathered.
        Unlike :meth:`evaluate`, this does not advance the internal step
        counter and does not call ``on_result`` or ``metrics_fn``. When the
        env has a device, the policy may live on another one: data is moved
        between them at each step. The policy's train/eval mode is restored
        afterwards, also when a rollout raises. Requires the ``"thread"``
        backend without ``weight_sync_schemes`` and an integer ``max_steps``.

        Args:
            weights (TensorDictBase or nn.Module, optional): Policy weights to
                load before the rollouts. See :meth:`evaluate`. Defaults to
                ``None`` (current weights).
            step (int, optional): Step at which the video of a
                :class:`~torchrl.record.VideoRecorder` on the env is logged.
                Defaults to ``None`` (the recorder's own counter).

        Keyword Args:
            weights_dict (dict, optional): Multi-model weights dict. See
                :meth:`evaluate`. Defaults to ``None``.
            seed (int, optional): Before each rollout, the torch RNG (CPU and
                the current accelerator, e.g. CUDA or MPS) is seeded and
                :meth:`~torchrl.envs.EnvBase.set_seed` is called with a seed
                derived from ``seed`` and the rollout index only, so two
                evaluations with the same ``seed`` start each episode from the
                same state whatever the policy, and their results are paired
                episode by episode. The caller's
                torch RNG state is restored afterwards, while the environment
                keeps the seeds it was given. Defaults to ``None`` (RNGs are
                left untouched).

        Returns:
            a :class:`~tensordict.TensorDict` of batch size
            ``[num_trajectories]`` on the env device, with entries
            ``"episode_reward"`` (the final ``("next", "episode_reward")`` of
            a :class:`~torchrl.envs.transforms.RewardSum` when present,
            otherwise the sum of rewards), ``"episode_length"`` (int64),
            ``"truncated"`` (bool, ``True`` when the episode reached
            ``max_steps`` without a done or the env flagged it as truncated)
            and ``"env_index"`` (int64, the flat index of the sub-environment
            that ran the episode).

        Examples:
            >>> from torchrl.collectors import Evaluator, paired_comparison
            >>> from torchrl.envs import GymEnv, SerialEnv
            >>> from torchrl.modules import RandomPolicy
            >>> env = SerialEnv(4, lambda: GymEnv("Pendulum-v1"))
            >>> evaluator = Evaluator(
            ...     env, RandomPolicy(env.action_spec), num_trajectories=6, max_steps=50
            ... )
            >>> episodes = evaluator.evaluate_episodes(seed=0)
            >>> episodes["env_index"], episodes["truncated"].all()
            (tensor([0, 1, 2, 3, 0, 1]), tensor(True))
            >>> again = evaluator.evaluate_episodes(seed=0)
            >>> paired_comparison(again["episode_reward"], episodes["episode_reward"])[
            ...     "estimate"
            ... ]
            tensor(0.)
            >>> evaluator.shutdown()
        """
        if self.pending:
            raise RuntimeError(
                "evaluate_episodes() cannot run while an async evaluation is pending."
            )
        prepared = self._prepare_weights_dict(weights, weights_dict)
        episodes = self._backend.run_episodes(prepared, seed)
        if self._dump_video:
            self._backend.dump_env_video(step=step)
        return episodes

    # ------------------------------------------------------------------
    # Asynchronous API
    # ------------------------------------------------------------------

    def trigger_eval(
        self,
        weights: TensorDictBase | nn.Module | None = None,
        step: int | None = None,
        *,
        weights_dict: dict[str, TensorDictBase | nn.Module] | None = None,
    ) -> bool:
        """Start an async evaluation.

        Args:
            weights: Policy weights to load.  See :meth:`evaluate`.
            step: Logging step.  See :meth:`evaluate`.
            weights_dict: Multi-model weights dict.  See :meth:`evaluate`.

        Returns:
            ``True`` if an evaluation request was scheduled, ``False`` if it
            was skipped because another request was pending and
            ``busy_policy="skip"``.
        """
        prepared = self._prepare_weights_dict(weights, weights_dict)
        step = self._next_step(step)
        with self._async_lock:
            busy = self._backend.pending or self._async_requests
            if self._busy_policy == "error" and busy:
                raise RuntimeError(
                    "Evaluation already pending. Wait for completion or set "
                    "busy_policy='skip' or busy_policy='queue'."
                )
            if self._busy_policy == "skip" and busy:
                return False
            self._async_requests.append((prepared, step))
            self._async_trigger.set()
        self._ensure_async_thread()
        return True

    def poll(self, timeout: float = 0) -> dict[str, Any] | None:
        """Return the latest evaluation result if ready, else ``None``.

        Args:
            timeout: Seconds to wait.  ``0`` means non-blocking.
        """
        if timeout > 0:
            self._ready_result.wait(timeout=timeout)
        return self._pop_ready_result()

    def wait(self, timeout: float | None = None) -> dict[str, Any] | None:
        """Block until the current evaluation finishes.

        Args:
            timeout: Max seconds to wait.  ``None`` waits forever.
        """
        self._ready_result.wait(timeout=timeout)
        return self._pop_ready_result()

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    @property
    def pending(self) -> bool:
        """Return ``True`` if an async evaluation is currently in progress.

        This can be used to avoid triggering overlapping evaluations::

            if not evaluator.pending:
                evaluator.trigger_eval(weights, step=step)
        """
        with self._async_lock:
            return self._backend.pending or bool(self._async_requests)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def shutdown(self, timeout: float = 5.0) -> None:
        """Request shutdown and release evaluation resources.

        If a rollout is still running when the wait times out, the worker
        thread closes its collector when it exits.

        Args:
            timeout (float, optional): Maximum time in seconds to wait for
                each thread to stop. Defaults to ``5.0``.
        """
        self._async_shutdown = True
        self._async_trigger.set()
        if self._async_thread is not None and self._async_thread.is_alive():
            self._async_thread.join(timeout=timeout)
        self._backend.shutdown(timeout)

    def state_dict(self) -> dict[str, Any]:
        """Return evaluator progress when no asynchronous work is pending."""
        with self._async_lock:
            if self._backend.pending or self._async_requests or self._ready_results:
                raise RuntimeError(
                    "Evaluator checkpointing requires no pending, queued, or unread "
                    "evaluation results."
                )
            state: dict[str, Any] = {"step_counter": self._step_counter}
            backend_state_dict = getattr(self._backend, "state_dict", None)
            if callable(backend_state_dict):
                state["backend"] = backend_state_dict()
            return state

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Restore evaluator progress when no asynchronous work is pending."""
        with self._async_lock:
            if self._backend.pending or self._async_requests or self._ready_results:
                raise RuntimeError(
                    "Evaluator state cannot be restored while evaluation work is "
                    "pending, queued, or unread."
                )
            self._step_counter = state_dict.get("step_counter", 0)
            if "backend" in state_dict:
                backend_load_state_dict = getattr(
                    self._backend, "load_state_dict", None
                )
                if not callable(backend_load_state_dict):
                    raise RuntimeError(
                        "Checkpoint contains evaluator backend state, but this backend "
                        "cannot restore it."
                    )
                backend_load_state_dict(state_dict["backend"])

    def __del__(self):
        try:
            self.shutdown(timeout=2.0)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def extract_weights(policy: nn.Module) -> TensorDictBase:
        """Extract detached, cloned, CPU weights from a policy.

        This is a convenience helper; the returned TensorDict is safe to
        pass across threads.
        """
        return TensorDict.from_module(policy).data.detach().clone().cpu()

    @staticmethod
    def _prepare_single(weights: TensorDictBase | nn.Module) -> TensorDictBase:
        """Prepare a single weight source for cross-thread transfer."""
        if isinstance(weights, nn.Module):
            return Evaluator.extract_weights(weights)
        return weights.detach().clone().cpu()

    def _prepare_weights_dict(
        self,
        weights: TensorDictBase | nn.Module | None,
        weights_dict: dict[str, TensorDictBase | nn.Module] | None,
    ) -> dict[str, TensorDictBase] | None:
        """Build a ``{model_id: TensorDictBase}`` dict from user inputs.

        When *weights_dict* is ``None`` and *weights* is provided, the
        result is ``{"policy": prepared_weights}`` for backward
        compatibility.  When both are ``None``, returns ``None``.
        """
        result: dict[str, TensorDictBase] = {}
        if weights_dict:
            for k, v in weights_dict.items():
                result[k] = self._prepare_single(v)
        if weights is not None and "policy" not in result:
            result["policy"] = self._prepare_single(weights)
        return result or None

    def _next_step(self, step: int | None) -> int:
        if step is not None:
            return step
        s = self._step_counter
        self._step_counter += 1
        return s

    def _ensure_async_thread(self) -> None:
        if self._async_thread is not None and self._async_thread.is_alive():
            return
        self._async_shutdown = False
        self._async_thread = threading.Thread(
            target=self._async_loop,
            name="evaluator-async",
            daemon=True,
        )
        self._async_thread.start()

    def _async_loop(self) -> None:
        while not self._async_shutdown:
            request = None
            with self._async_lock:
                if not self._backend.pending and self._async_requests:
                    request = self._async_requests.popleft()
                else:
                    self._async_trigger.clear()
            if request is not None:
                self._backend.submit(*request)
                continue

            raw = self._backend.poll(timeout=0.1)
            if raw is not None:
                result = self._finalize(raw)
                self._invoke_on_result(result)
                with self._async_lock:
                    self._ready_results.append(result)
                    self._ready_result.set()
                    has_more_requests = bool(self._async_requests)
                if has_more_requests:
                    self._async_trigger.set()
                continue

            self._async_trigger.wait(timeout=0.1)

    def _pop_ready_result(self) -> dict[str, Any] | None:
        with self._async_lock:
            if not self._ready_results:
                self._ready_result.clear()
                return None
            result = self._ready_results.popleft()
            if not self._ready_results:
                self._ready_result.clear()
            return result

    def _invoke_on_result(self, result: dict[str, Any]) -> None:
        if self._on_result is None:
            return
        try:
            self._on_result(self._to_callback_tensordict(result))
        except Exception:
            logger.warning("Evaluator on_result callback failed", exc_info=True)

    def _finalize(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Format metrics and dump video on the caller or coordinator thread."""
        step = raw.get("_step")
        metrics = self._format_metrics(raw)
        if self._dump_video:
            self._backend.dump_video(step=step)
        return metrics

    def _format_metrics(self, raw: dict[str, Any]) -> dict[str, Any]:
        prefix = self._log_prefix
        out: dict[str, Any] = {}
        for key in ("reward", "reward_std", "num_episodes", "episode_length", "fps"):
            if key in raw:
                out[f"{prefix}/{key}"] = raw[key]
        if "frames" in raw and raw["frames"] is not None:
            out[f"{prefix}/video"] = raw["frames"]
        if "_step" in raw:
            out[f"{prefix}/step"] = raw["_step"]
        # Custom metrics (already prefixed by backend or metrics_fn)
        for k, v in raw.items():
            if k.startswith("custom/"):
                out[f"{prefix}/{k[7:]}"] = v
        return out

    @staticmethod
    def _to_result_tensor(value: Any) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu()
        return torch.as_tensor(value)

    def _to_callback_tensordict(self, metrics: dict[str, Any]) -> TensorDictBase:
        data = {
            key: self._to_result_tensor(value)
            for key, value in metrics.items()
            if value is not None
        }
        return TensorDict(data, batch_size=[])


# ======================================================================
# Backend interface
# ======================================================================


class _EvalBackend(abc.ABC):
    """Internal contract that each backend implements.

    All weight arguments are now ``dict[str, TensorDictBase] | None``
    mapping model IDs to prepared weight tensordicts.  For backward
    compatibility, the ``"policy"`` key holds the main policy weights.
    """

    @abc.abstractmethod
    def run_sync(
        self, weights_dict: dict[str, TensorDictBase] | None, step: int
    ) -> dict[str, Any]:
        """Run a blocking evaluation and return raw results."""
        ...

    def run_episodes(
        self, weights_dict: dict[str, TensorDictBase] | None, seed: int | None
    ) -> TensorDictBase:
        """Run a blocking per-env evaluation and return one entry per episode."""
        raise NotImplementedError(
            "evaluate_episodes() is only supported by the 'thread' backend."
        )

    @abc.abstractmethod
    def submit(self, weights_dict: dict[str, TensorDictBase] | None, step: int) -> None:
        """Start an async evaluation."""
        ...

    @abc.abstractmethod
    def poll(self, timeout: float) -> dict[str, Any] | None:
        """Non-blocking check for results."""
        ...

    @abc.abstractmethod
    def wait(self, timeout: float | None) -> dict[str, Any] | None:
        """Blocking wait for results."""
        ...

    @property
    @abc.abstractmethod
    def pending(self) -> bool:
        """Return ``True`` if an async evaluation is currently in progress."""
        ...

    @abc.abstractmethod
    def shutdown(self, timeout: float) -> None:
        """Clean up resources."""
        ...

    def dump_video(self, step: int | None = None) -> None:
        """Dump accumulated video frames (called on caller thread).

        Default is a no-op; overridden by backends that support video.
        """
        return None


# ======================================================================
# Shared metric helpers
# ======================================================================

_EPISODE_REWARD_KEY = ("next", "episode_reward")


def _extract_metrics_from_trajectories(
    traj_batch: TensorDictBase,
    reward_keys: NestedKey,
    done_keys: NestedKey,
    metrics_fn: Callable[[TensorDictBase], dict[str, float]] | None,
    eval_time: float | None = None,
    on_missing_traj_info: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Extract evaluation metrics from a trajectory batch produced by a collector.

    *traj_batch* can be padded with a ``("collector", "mask")`` boolean field
    or flat (``traj_format="cat"``) with ``("collector", "traj_ids")``.
    When neither field is present the whole batch is treated as a single
    trajectory and *on_missing_traj_info* (if provided) is invoked so the
    caller can warn about potentially wrong episode metrics.
    """
    episode_rewards = []
    episode_lengths = []
    total_frames = 0

    mask = traj_batch.get(("collector", "mask"), None)
    if mask is not None:
        trajectories = []
        for i in range(traj_batch.shape[0]):
            traj_mask = mask[i]
            if traj_mask.ndim > 1:
                traj_mask = traj_mask.squeeze(-1)
            valid_len = int(traj_mask.sum().item())
            if valid_len:
                trajectories.append(traj_batch[i, :valid_len])
    else:
        traj_ids = traj_batch.get(("collector", "traj_ids"), None)
        if traj_ids is None:
            if on_missing_traj_info is not None:
                on_missing_traj_info()
            trajectories = [traj_batch]
        else:
            traj_ids = traj_ids.reshape(-1)
            trajectories = [
                traj_batch[traj_ids == traj_id]
                for traj_id in traj_ids.unique(sorted=True)
            ]

    for trajectory in trajectories:
        valid_len = trajectory.shape[0]
        if valid_len == 0:
            continue
        total_frames += int(valid_len)

        # Last valid index
        last_idx = int(valid_len) - 1

        ep_reward_td = trajectory.get(_EPISODE_REWARD_KEY, None)
        step_count_td = trajectory.get(("next", "step_count"), None)
        reward_td = trajectory.get(reward_keys, None)

        if ep_reward_td is not None:
            # Prefer episode_reward from RewardSum (cumulative return)
            r = ep_reward_td[last_idx]
            if r.ndim > 0:
                r = r.squeeze(-1)
            episode_rewards.append(r.item())
        elif reward_td is not None:
            # Fallback: sum raw rewards over valid trajectory steps
            valid_rewards = reward_td
            if valid_rewards.ndim > 1:
                valid_rewards = valid_rewards.squeeze(-1)
            episode_rewards.append(valid_rewards.sum().item())

        if step_count_td is not None:
            ep_len = step_count_td[last_idx]
            if ep_len.ndim > 0:
                ep_len = ep_len.squeeze(-1)
            episode_lengths.append(ep_len.item())
        else:
            episode_lengths.append(float(valid_len))

    num_episodes = len(episode_rewards)

    if num_episodes > 0:
        rewards_t = torch.tensor(episode_rewards)
        mean_reward = rewards_t.mean().item()
        std_reward = rewards_t.std().item() if num_episodes > 1 else 0.0
        mean_length = sum(episode_lengths) / len(episode_lengths)
    else:
        mean_reward = float("nan")
        std_reward = float("nan")
        mean_length = float("nan")

    metrics: dict[str, Any] = {
        "reward": mean_reward,
        "reward_std": std_reward,
        "num_episodes": num_episodes,
        "episode_length": mean_length,
    }
    if eval_time is not None and eval_time > 0:
        metrics["fps"] = total_frames / eval_time
    metrics["frame_count"] = total_frames

    if metrics_fn is not None:
        custom = metrics_fn(traj_batch)
        for k, v in custom.items():
            metrics[f"custom/{k}"] = v

    return metrics


def _env_has_step_count(env: EnvBase) -> bool:
    """Check if the environment already has a StepCounter transform."""
    for key in env.output_spec.keys(True, True):
        if isinstance(key, str):
            key = (key,)
        if "step_count" in key:
            return True
    return False


@implement_for("torch", None, "2.6")
def _fork_rng() -> contextlib.AbstractContextManager:
    """Fork the CPU and CUDA RNGs."""
    return torch.random.fork_rng(devices=range(torch.cuda.device_count()))


@implement_for("torch", "2.6")
def _fork_rng() -> contextlib.AbstractContextManager:  # noqa: F811
    """Fork the CPU RNG and the RNGs of every device of the current accelerator."""
    accelerator = torch.accelerator.current_accelerator()
    return torch.random.fork_rng(
        devices=range(torch.accelerator.device_count()),
        device_type=accelerator.type if accelerator is not None else "cuda",
    )


def _episodes_from_masked_rollout(
    traj_batch: TensorDictBase, reward_keys: NestedKey, done_keys: NestedKey
) -> TensorDictBase:
    """Reduce a masked ``[num_episodes, num_steps]`` batch to one entry per episode."""
    mask = traj_batch.get(("collector", "mask"))
    episode_length = mask.sum(-1)
    final = traj_batch[
        torch.arange(traj_batch.shape[0], device=mask.device), episode_length - 1
    ]
    episode_reward = final.get(_EPISODE_REWARD_KEY, None)
    if episode_reward is None:
        reward = traj_batch.get(reward_keys)
        valid = mask.reshape(*mask.shape, *(1,) * (reward.ndim - mask.ndim))
        episode_reward = torch.where(valid, reward, 0).sum(1)
    truncated = ~final.get(done_keys)
    if isinstance(done_keys, tuple) and done_keys[-1] == "done":
        env_truncated = final.get((*done_keys[:-1], "truncated"), None)
        if env_truncated is not None:
            truncated = truncated | env_truncated
    return TensorDict(
        episode_reward=episode_reward.squeeze(-1),
        episode_length=episode_length,
        truncated=truncated.squeeze(-1),
        env_index=final.get(("collector", "env_index")),
        batch_size=traj_batch.shape[:1],
    )


def _resolve_collector_cls(cls_or_name: type | str | None):
    """Resolve a collector class from a string name or return as-is."""
    if cls_or_name is None:
        from torchrl.collectors import Collector

        return Collector
    if isinstance(cls_or_name, str):
        import torchrl.collectors as mod

        return getattr(mod, cls_or_name)
    return cls_or_name


def _freeze_vecnorm(env: EnvBase) -> EnvBase:
    """Freeze all VecNorm / VecNormV2 transforms in the env.

    Evaluation environments should not update running statistics —
    they receive stats from the training process via weight sync and
    use them as-is.
    """
    from torchrl.envs.transforms import Compose, TransformedEnv
    from torchrl.envs.transforms.vecnorm import VecNormV2

    # Also handle the legacy VecNorm
    try:
        from torchrl.envs.transforms.transforms import VecNorm
    except ImportError:
        VecNorm = None  # noqa: N806

    def _freeze_transforms(transform):
        if isinstance(transform, VecNormV2):
            transform.freeze()
        elif VecNorm is not None and isinstance(transform, VecNorm):
            transform.freeze()
        elif isinstance(transform, Compose):
            for t in transform:
                _freeze_transforms(t)

    if isinstance(env, TransformedEnv):
        _freeze_transforms(env.transform)
    return env


def _wrap_env_factory_frozen(
    env_factory: Callable[[], EnvBase],
) -> Callable[[], EnvBase]:
    """Wrap an env factory to freeze VecNorm transforms after creation.

    If *env_factory* is an :class:`~torchrl.envs.EnvCreator`, the returned
    object is also an ``EnvCreator`` (preserving pre-computed ``meta_data``
    and shared-memory state dicts) whose ``__call__`` freezes VecNorm
    transforms on the newly-created environment.
    """
    from torchrl.envs.env_creator import EnvCreator

    if isinstance(env_factory, EnvCreator):

        class _FrozenEnvCreator(EnvCreator):
            """Thin ``EnvCreator`` wrapper that freezes VecNorm after creation."""

            def __init__(self, original: EnvCreator):
                # Skip parent __init__ (avoids recreating shadow env).
                # Copy all state from the original instead.
                self.__dict__.update(original.__dict__)
                self._original = original

            def __call__(self, **kwargs) -> EnvBase:
                env = self._original(**kwargs)
                return _freeze_vecnorm(env)

        return _FrozenEnvCreator(env_factory)

    def wrapper():
        env = env_factory()
        return _freeze_vecnorm(env)

    return wrapper


# ======================================================================
# Thread backend
# ======================================================================


class _ThreadEvalBackend(_EvalBackend):
    """Runs evaluation in a daemon thread using an internal collector.

    When *policy_factory* is provided and *env* is a callable, the
    environment and policy are created **lazily** on the first evaluation
    call.  For async evaluation this means construction happens inside the
    worker thread, which is critical for multi-device setups where the
    eval environment lives on a dedicated GPU.

    When *weight_sync_schemes* is provided (or *use_multi_collector* is
    ``True``), a :class:`~torchrl.collectors.MultiSyncCollector` with a
    single worker is used instead of a plain
    :class:`~torchrl.collectors.Collector`.  This provides process-level
    CUDA isolation and uses the weight-sync-scheme infrastructure for
    cross-process weight transfer — replacing the old
    ``_ProcessEvalBackend``.
    """

    def __init__(
        self,
        env: EnvBase | Callable[[], EnvBase],
        policy: TensorDictModuleBase | Callable | None,
        policy_factory: Callable[..., Callable] | None,
        num_trajectories: int,
        max_steps: int | None,
        frames_per_batch: int | None,
        collector_cls: type | str | None,
        collector_kwargs: dict | None,
        device: torch.device | str | None,
        exploration_type: ExplorationType,
        reward_keys: NestedKey,
        done_keys: NestedKey,
        metrics_fn: Callable[[TensorDictBase], dict[str, float]] | None,
        weight_sync_schemes: dict[str, Any] | None = None,
        use_multi_collector: bool = False,
        auto_process_weight_sync: bool = False,
        init_fn: Callable[[], None] | None = None,
        per_env: bool = False,
    ) -> None:
        if policy is not None and policy_factory is not None:
            raise ValueError("Provide either `policy` or `policy_factory`, not both.")

        self._env_factory: Callable[[], EnvBase] | None = None
        self._policy_factory: Callable[..., Callable] | None = None
        self._use_multi_collector = use_multi_collector or (
            weight_sync_schemes is not None
        )
        self._weight_sync_schemes = weight_sync_schemes
        self._auto_process_weight_sync = auto_process_weight_sync
        self._init_fn = init_fn

        env_is_callable = callable(env) and not isinstance(env, EnvBase)

        if self._use_multi_collector:
            # MultiSyncCollector path: always defer construction.
            # Wrap the factory to freeze VecNorm transforms in the worker.
            self._env_factory = _wrap_env_factory_frozen(env)
            self._policy_factory = policy_factory
            self._env: EnvBase | None = None
            self._policy = None
        elif policy_factory is not None and env_is_callable:
            # Lazy path: defer both env and policy creation to the worker thread
            self._env_factory = env
            self._policy_factory = policy_factory
            self._env = None
            self._policy = None
        else:
            # Eager path (existing behaviour)
            if env_is_callable:
                env = env()
            # Freeze VecNorm transforms so eval doesn't update running stats
            _freeze_vecnorm(env)
            self._env = env

            if policy_factory is not None:
                policy = policy_factory(self._env)
            if policy is None:
                raise ValueError(
                    "Either `policy` or `policy_factory` must be provided."
                )
            self._policy = policy

        # Device -- may be set lazily after env/policy creation
        if device is not None:
            self._device = torch.device(device)
        elif self._policy is not None:
            try:
                self._device = next(self._policy.parameters()).device
            except (StopIteration, AttributeError):
                self._device = torch.device("cpu")
        else:
            self._device: torch.device | None = None

        self._num_trajectories = num_trajectories
        self._max_steps = max_steps
        self._frames_per_batch = frames_per_batch
        self._collector_cls = collector_cls
        self._collector_kwargs = collector_kwargs
        self._exploration_type = exploration_type
        self._reward_keys = reward_keys
        self._done_keys = done_keys
        self._metrics_fn = metrics_fn
        self._per_env = per_env

        # Collector (created lazily)
        self._collector = None
        self._collector_iter = None  # persistent iterator for multi-collector
        self._warned_missing_traj_info = False

        # Threading state
        self._lock = threading.Lock()
        self._eval_ready = threading.Event()
        self._result_ready = threading.Event()
        self._pending = threading.Event()
        self._pending_request: tuple[
            dict[str, TensorDictBase] | None, int
        ] | None = None
        self._result: dict[str, Any] | None = None
        self._shutdown_flag = False
        self._thread: threading.Thread | None = None

    # ---- sync ----

    def run_sync(
        self, weights_dict: dict[str, TensorDictBase] | None, step: int
    ) -> dict[str, Any]:
        metrics = self._run_eval(weights_dict)
        metrics["_step"] = step
        return metrics

    def run_episodes(
        self, weights_dict: dict[str, TensorDictBase] | None, seed: int | None
    ) -> TensorDictBase:
        if self._use_multi_collector or self._max_steps is None:
            raise ValueError(
                "evaluate_episodes() requires backend='thread', no "
                "weight_sync_schemes and an integer max_steps."
            )
        self._ensure_env_and_policy()
        self._load_weights(weights_dict, direct=True)
        with contextlib.ExitStack() as restore:
            if isinstance(self._policy, nn.Module):
                restore.callback(self._policy.train, self._policy.training)
                self._policy.eval()
            if seed is not None:
                restore.enter_context(_fork_rng())
            with set_exploration_type(
                self._exploration_type, thread_local=True
            ), torch.no_grad():
                episodes = torch.cat(
                    [
                        _episodes_from_masked_rollout(
                            rollout, self._reward_keys, self._done_keys
                        )
                        for rollout in self._rollouts_per_env(seed)
                    ]
                )
        return episodes

    # ---- async ----

    def submit(self, weights_dict: dict[str, TensorDictBase] | None, step: int) -> None:
        with self._lock:
            if self._pending.is_set():
                raise RuntimeError("Evaluation already pending.")
            self._pending_request = (weights_dict, step)
            self._pending.set()
        self._eval_ready.set()
        self._ensure_thread()

    def poll(self, timeout: float) -> dict[str, Any] | None:
        if timeout > 0:
            self._result_ready.wait(timeout=timeout)
        with self._lock:
            result = self._result
            if result is not None:
                self._result = None
                self._pending.clear()
            return result

    def wait(self, timeout: float | None) -> dict[str, Any] | None:
        self._result_ready.wait(timeout=timeout)
        with self._lock:
            result = self._result
            if result is not None:
                self._result = None
                self._pending.clear()
            return result

    @property
    def pending(self) -> bool:
        return self._pending.is_set()

    def shutdown(self, timeout: float) -> None:
        self._shutdown_flag = True
        self._eval_ready.set()  # wake thread so it can exit
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        else:
            self._shutdown_collector()
        self._pending.clear()

    def _shutdown_collector(self) -> None:
        if self._collector is not None:
            self._collector.shutdown()
            self._collector = None
            self._collector_iter = None

    # ---- internals ----

    def _ensure_env_and_policy(self) -> None:
        """Create env and policy from factories (lazy initialisation)."""
        if self._env is not None:
            return
        if self._env_factory is None:
            raise RuntimeError(
                "Evaluator backend has no env and no env factory -- "
                "this should not happen."
            )
        self._env = self._env_factory()
        # Freeze VecNorm transforms so eval doesn't update running stats
        _freeze_vecnorm(self._env)
        self._policy = self._policy_factory(self._env)
        # Free the factories
        self._env_factory = None
        self._policy_factory = None
        # Infer device if not set explicitly
        if self._device is None:
            try:
                self._device = next(self._policy.parameters()).device
            except (StopIteration, AttributeError):
                self._device = torch.device("cpu")

    def _ensure_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._shutdown_flag = False
        self._thread = threading.Thread(target=self._eval_loop, daemon=True)
        self._thread.start()

    def _eval_loop(self) -> None:
        try:
            self._process_requests()
        finally:
            self._shutdown_collector()

    def _process_requests(self) -> None:
        while not self._shutdown_flag:
            self._eval_ready.wait(timeout=1.0)
            if self._shutdown_flag:
                break
            self._eval_ready.clear()

            with self._lock:
                request = self._pending_request
                self._pending_request = None

            if request is None:
                continue

            weights_dict, step = request
            try:
                metrics = self._run_eval(weights_dict)
            except ValueError as err:
                if self._shutdown_flag and "Queue" in str(err) and "closed" in str(err):
                    logger.debug(
                        "Suppressing expected evaluator shutdown queue error",
                        exc_info=True,
                    )
                    break
                raise
            metrics["_step"] = step
            with self._lock:
                self._result = metrics
                self._pending.clear()
            self._result_ready.set()

    def _ensure_collector(self) -> None:
        """Create the collector lazily (inside the worker thread)."""
        if self._collector is not None:
            return

        fpb = self._frames_per_batch or self._max_steps or 1000
        kwargs = dict(self._collector_kwargs or {})

        if self._use_multi_collector:
            # Process isolation via MultiSyncCollector (1 worker).
            # The env and policy are created inside the child process
            # by the collector, so we pass factories — not instances.
            from torchrl.collectors import MultiSyncCollector

            self._collector = MultiSyncCollector(
                create_env_fn=[self._env_factory],
                policy_factory=self._policy_factory,
                frames_per_batch=fpb,
                total_frames=-1,
                max_frames_per_traj=self._max_steps,
                trajs_per_batch=self._num_trajectories,
                exploration_type=self._exploration_type,
                weight_sync_schemes=self._weight_sync_schemes,
                init_fn=self._init_fn,
                **kwargs,
            )
        else:
            self._ensure_env_and_policy()
            cls = _resolve_collector_cls(self._collector_cls)
            # If the env already has a StepCounter (step_count in output),
            # set max_frames_per_traj=0 to avoid conflict with the collector
            # trying to add a second StepCounter.
            max_frames = self._max_steps
            if _env_has_step_count(self._env):
                max_frames = 0
            self._collector = cls(
                create_env_fn=self._env,
                policy=self._policy,
                frames_per_batch=fpb,
                total_frames=-1,
                max_frames_per_traj=max_frames,
                trajs_per_batch=self._num_trajectories,
                exploration_type=self._exploration_type,
                **kwargs,
            )

    def _enable_process_weight_sync(self) -> None:
        """Install the default process scheme before the first weight update."""
        if not self._auto_process_weight_sync or self._weight_sync_schemes is not None:
            return
        self._shutdown_collector()
        self._weight_sync_schemes = {"policy": MultiProcessWeightSyncScheme()}

    def _load_weights(
        self, weights_dict: dict[str, TensorDictBase] | None, direct: bool = False
    ) -> None:
        """Load weights into the collector, or into the env and policy rolled out directly."""
        if not weights_dict:
            return
        if self._use_multi_collector:
            # Multi-process: use scheme-based sync via the collector
            self._collector.update_policy_weights_(weights_dict=weights_dict)
            return
        # Same process: copy weights into the registered parameters and
        # buffers. Calling TensorDict.to_module() with plain tensors would
        # replace nn.Parameters with tensors and make state_dict() empty.
        strategy = WeightStrategy(extract_as="tensordict")
        for model_id, w in weights_dict.items():
            if model_id == "policy":
                strategy.apply_weights(self._policy, w.to(self._device))
            else:
                from torchrl.weight_update.utils import _resolve_model

                owner = (
                    SimpleNamespace(env=self._env, policy=self._policy)
                    if direct
                    else self._collector
                )
                target = _resolve_model(owner, model_id)
                strategy.apply_weights(target, w.to(self._device))

    def _run_eval(
        self, weights_dict: dict[str, TensorDictBase] | None
    ) -> dict[str, Any]:
        """Run evaluation using the internal collector."""
        if weights_dict:
            self._enable_process_weight_sync()
        if self._per_env:
            self._ensure_env_and_policy()
        else:
            self._ensure_collector()
        self._load_weights(weights_dict, direct=self._per_env)

        if not self._use_multi_collector and isinstance(self._policy, nn.Module):
            self._policy.eval()

        eval_start = time.perf_counter()
        with set_exploration_type(
            self._exploration_type, thread_local=True
        ), torch.no_grad():
            if self._per_env:
                traj_batch = self._rollout_per_env()
            elif self._use_multi_collector:
                # MultiSyncCollector: use a persistent iterator because
                # re-creating the iterator (next(iter(...))) after the first
                # batch causes data loss from the queue/pipe based workers.
                if self._collector_iter is None:
                    self._collector_iter = iter(self._collector)
                traj_batch = next(self._collector_iter)
            else:
                # Single-process Collector: reset and use fresh iterator
                self._collector.reset()
                traj_batch = next(iter(self._collector))

        if not self._use_multi_collector and isinstance(self._policy, nn.Module):
            self._policy.train()

        return _extract_metrics_from_trajectories(
            traj_batch,
            self._reward_keys,
            self._done_keys,
            self._metrics_fn,
            eval_time=time.perf_counter() - eval_start,
            on_missing_traj_info=self._warn_missing_traj_info,
        )

    def _rollouts_per_env(self, seed: int | None = None) -> Iterator[TensorDictBase]:
        """Yield masked ``[num_episodes, num_steps]`` rollouts until ``num_trajectories`` episodes are gathered."""
        remaining = self._num_trajectories
        while remaining > 0:
            if seed is not None:
                torch.manual_seed(seed)
                seed = self._env.set_seed(seed)
            rollout = self._env.rollout(
                self._max_steps,
                self._policy,
                break_when_all_done=True,
                auto_cast_to_device=self._env.device is not None
                and self._device is not None
                and self._device != self._env.device,
            )
            rollout = rollout.reshape(-1, rollout.shape[-1])[:remaining]
            done = rollout.get(self._done_keys).to(torch.int64)
            in_episode = (done.cumsum(1) == done).reshape(*rollout.shape, -1).any(-1)
            rollout.set(("collector", "mask"), in_episode)
            env_index = torch.arange(rollout.shape[0], device=rollout.device)
            rollout.set(
                ("collector", "env_index"),
                env_index.unsqueeze(-1).expand(rollout.shape),
            )
            remaining -= rollout.shape[0]
            yield rollout

    def _rollout_per_env(self) -> TensorDictBase:
        """Stack the per-env rollouts, padded to the longest one."""
        rollouts = list(self._rollouts_per_env())
        num_steps = max(rollout.shape[1] for rollout in rollouts)
        return torch.cat(
            [
                pad(rollout, [0, 0, 0, num_steps - rollout.shape[1]])
                for rollout in rollouts
            ]
        )

    def _warn_missing_traj_info(self) -> None:
        """Warn (once per instance) that trajectory boundaries are unknown."""
        if self._warned_missing_traj_info:
            return
        self._warned_missing_traj_info = True
        torchrl_logger.warning(
            "Evaluator: the collected batch carries neither ('collector', 'mask') "
            "nor ('collector', 'traj_ids'); treating the whole batch as a single "
            "trajectory. Episode metrics (reward, episode_length, num_episodes) "
            "may be wrong if the batch actually contains several trajectories."
        )

    def dump_video(self, step: int | None = None) -> None:
        """Dump accumulated video frames from VideoRecorder transforms.

        Process-backed evaluator collectors dispatch ``Compose.dump`` to the
        worker that owns the environment. Same-process evaluators dump the
        collector's own env: the collector may wrap the user env (e.g. to add
        a ``StepCounter``), cloning its transforms, so the recorder that
        accumulated frames is the collector-side one, not the transform of
        the env handed to the evaluator. Per-env rollouts run on the env
        handed to the evaluator, so its recorders are dumped instead.
        """
        if self._per_env:
            self.dump_env_video(step=step)
            return
        if self._collector is None:
            return
        if self._use_multi_collector:
            self._collector.map_fn(
                "_dump_env_transform",
                list_of_kwargs=[{"step": step}] * self._collector.num_workers,
            )
            return
        self._collector._dump_env_transform(step=step)

    def dump_env_video(self, step: int | None = None) -> None:
        """Dump the recorders of the env rolled out without a collector."""
        dump = getattr(getattr(self._env, "transform", None), "dump", None)
        if callable(dump):
            dump(step=step)


# ======================================================================
# Ray backend
# ======================================================================


class _RayEvalBackend(_EvalBackend):
    """Wraps :class:`RayEvalWorker` to match the backend contract."""

    def __init__(
        self,
        env_maker: Callable[[], Any],
        policy_factory: Callable[..., Any] | None,
        max_steps: int | None,
        reward_keys: NestedKey,
        init_fn: Callable[[], None] | None,
        num_gpus: int,
        ray_kwargs: dict,
    ) -> None:
        if not _has_ray:
            raise RuntimeError(
                "Ray is required for backend='ray' but could not be found. "
                "Install it with: pip install ray"
            )
        if policy_factory is None:
            raise ValueError(
                "The 'ray' backend requires `policy_factory` (a callable "
                "`(env) -> policy`) because the policy is created inside "
                "the Ray actor process."
            )
        from torchrl.collectors.distributed import RayEvalWorker

        self._worker = RayEvalWorker(
            init_fn=init_fn,
            env_maker=env_maker,
            policy_maker=policy_factory,
            num_gpus=num_gpus,
            reward_keys=(
                reward_keys if isinstance(reward_keys, tuple) else (reward_keys,)
            ),
            **ray_kwargs,
        )
        self._max_steps = max_steps
        self._last_step: int | None = None
        self._pending_flag = False

    def run_sync(
        self, weights_dict: dict[str, TensorDictBase] | None, step: int
    ) -> dict[str, Any]:
        weights = weights_dict.get("policy") if weights_dict else None
        self._worker.submit(
            weights,
            self._max_steps,
        )
        # Block until done
        result = self._worker.poll(timeout=None)
        result["_step"] = step
        result.setdefault("episode_length", self._max_steps)
        return result

    def submit(self, weights_dict: dict[str, TensorDictBase] | None, step: int) -> None:
        weights = weights_dict.get("policy") if weights_dict else None
        self._last_step = step
        self._pending_flag = True
        self._worker.submit(
            weights,
            self._max_steps,
        )

    @property
    def pending(self) -> bool:
        return self._pending_flag

    def poll(self, timeout: float) -> dict[str, Any] | None:
        result = self._worker.poll(timeout=timeout)
        if result is None:
            return None
        self._pending_flag = False
        result["_step"] = self._last_step
        result.setdefault("episode_length", self._max_steps)
        return result

    def wait(self, timeout: float | None) -> dict[str, Any] | None:
        # RayEvalWorker.poll supports timeout=None for blocking wait
        return self.poll(timeout=timeout if timeout is not None else 1e9)

    def shutdown(self, timeout: float) -> None:
        self._pending_flag = False
        try:
            self._worker.shutdown()
        except Exception:
            logger.warning("RayEvalBackend: error during shutdown", exc_info=True)
