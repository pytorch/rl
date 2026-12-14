from __future__ import annotations

import abc
import contextlib
import inspect
import threading
import warnings
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from textwrap import indent
from typing import Any, Literal

import torch

from tensordict import LazyStackedTensorDict, TensorDict, TensorDictBase
from tensordict.nn import CudaGraphModule, TensorDictModule, TensorDictModuleBase
from torch import nn
from torchrl import compile_with_warmup
from torchrl._comm.backends import (
    _contextual_backend_error,
    _get_service_backend,
    normalize_service_backend,
)
from torchrl._utils import (
    _ends_with,
    _maybe_record_function,
    _maybe_record_function_decorator,
    _replace_last,
    accept_remote_rref_udf_invocation,
    mark_weight_update,
    prod,
    RL_WARNINGS,
)
from torchrl.collectors._base import BaseCollector
from torchrl.collectors._constants import (
    cudagraph_mark_step_begin,
    DEFAULT_EXPLORATION_TYPE,
    ExplorationType,
)
from torchrl.collectors.utils import (
    _maybe_normalize_replay_buffer_tensordict_device,
    _TrajectoryPool,
    _validate_replay_write_mode,
    _validate_traj_format,
    split_trajectories,
)
from torchrl.collectors.weight_update import WeightUpdaterBase
from torchrl.data import ReplayBuffer
from torchrl.data.utils import DEVICE_TYPING
from torchrl.envs import EnvBase, EnvCreator, StepCounter, TransformedEnv
from torchrl.envs.common import _do_nothing
from torchrl.envs.transforms import PolicyVersion
from torchrl.envs.utils import (
    _aggregate_end_of_traj,
    _make_compatible_policy,
    set_exploration_type,
)
from torchrl.modules import RandomPolicy, set_exploration_modules_spec_from_env
from torchrl.modules.inference_server._config import _resolve_device_config
from torchrl.modules.utils.utils import _maybe_append_env_transforms_from_module
from torchrl.weight_update.utils import _resolve_model
from torchrl.weight_update.weight_sync_schemes import WeightStrategy, WeightSyncScheme


def _cuda_sync_if_initialized():
    """Synchronize CUDA only if it has been initialized.

    This is a safe alternative to calling `torch.cuda.synchronize()` directly.
    In forked subprocesses on machines with CUDA, calling `synchronize()` will
    fail with "Cannot re-initialize CUDA in forked subprocess" if CUDA was
    initialized in the parent process before fork.  By checking
    `is_initialized()` first, we skip the sync in such cases since no CUDA
    operations have occurred in this process.
    """
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()


class _CollectorMeta(abc.ABCMeta):
    """Dispatch the public Collector constructor to an execution backend."""

    _BACKENDS = frozenset(
        {"direct", "process", "ray", "rpc", "distributed", "submitit"}
    )
    _RESERVED_OPTIONS = frozenset(
        {"backend_options", "num_collectors", "num_workers", "sync"}
    )

    @property
    def __signature__(cls):
        signature = inspect.signature(cls.__init__)
        return signature.replace(parameters=tuple(signature.parameters.values())[1:])

    @staticmethod
    def _normalize_direct_env_fn(args, kwargs):
        if args:
            create_env_fn = args[0]
            set_env_fn = "args"
        elif "create_env_fn" in kwargs:
            create_env_fn = kwargs["create_env_fn"]
            set_env_fn = "kwargs"
        else:
            return args, kwargs

        is_sequence = isinstance(create_env_fn, Sequence) and not isinstance(
            create_env_fn, (str, bytes)
        )
        if not is_sequence:
            return args, kwargs
        if len(create_env_fn) != 1:
            raise ValueError(
                "backend='direct' requires exactly one environment constructor."
            )
        create_env_fn = create_env_fn[0]
        if set_env_fn == "args":
            args = (create_env_fn, *args[1:])
        else:
            kwargs["create_env_fn"] = create_env_fn
        return args, kwargs

    @staticmethod
    def _normalize_env_fns(args, kwargs, num_collectors):
        if args:
            create_env_fn = args[0]
            set_env_fn = "args"
        elif "create_env_fn" in kwargs:
            create_env_fn = kwargs["create_env_fn"]
            set_env_fn = "kwargs"
        else:
            return args, kwargs, num_collectors

        is_sequence = isinstance(create_env_fn, Sequence) and not isinstance(
            create_env_fn, (str, bytes)
        )
        if is_sequence:
            create_env_fn = list(create_env_fn)
            inferred_num_collectors = len(create_env_fn)
            if not inferred_num_collectors:
                raise ValueError("create_env_fn must contain at least one environment.")
            if num_collectors is not None and num_collectors != inferred_num_collectors:
                raise ValueError(
                    "num_collectors does not match the number of environment "
                    f"constructors: {num_collectors} != {inferred_num_collectors}."
                )
            num_collectors = inferred_num_collectors
        else:
            if num_collectors is None:
                num_collectors = 1
            create_env_fn = [create_env_fn] * num_collectors

        if set_env_fn == "args":
            args = (create_env_fn, *args[1:])
        else:
            kwargs["create_env_fn"] = create_env_fn
        return args, kwargs, num_collectors

    @staticmethod
    def _drop_inapplicable_defaults(target, kwargs):
        """Let a selected backend apply its defaults to generic config values.

        Generic structured configs materialize every ``Collector`` default,
        whereas concrete backends have a few different but semantically
        equivalent defaults. Because an explicitly passed value equal to the
        generic default is indistinguishable from a materialized config value,
        tests pin the allowed concrete-default divergences.
        """
        target_parameters = inspect.signature(target.__init__).parameters
        collector_parameters = inspect.signature(Collector.__init__).parameters
        for name, parameter in collector_parameters.items():
            if name not in kwargs or parameter.default is inspect.Parameter.empty:
                continue
            value = kwargs[name]
            default = parameter.default
            if value is not default and value != default:
                continue
            target_parameter = target_parameters.get(name)
            if target_parameter is None or target_parameter.default != default:
                kwargs.pop(name)

    def __call__(
        cls,
        *args,
        backend=None,
        backend_options=None,
        num_collectors=None,
        sync=None,
        **kwargs,
    ):
        if cls is not Collector:
            if any(
                value is not None
                for value in (backend, backend_options, num_collectors, sync)
            ):
                raise TypeError(
                    "backend, backend_options, num_collectors, and sync are "
                    "only supported when constructing Collector directly."
                )
            return super().__call__(*args, **kwargs)

        if len(args) > 2:
            raise TypeError(
                "Collector accepts at most create_env_fn and policy positionally."
            )

        if num_collectors is not None:
            if isinstance(num_collectors, bool) or not isinstance(num_collectors, int):
                raise TypeError("num_collectors must be a positive integer.")
            if num_collectors < 1:
                raise ValueError("num_collectors must be a positive integer.")

        backend_from_context = False
        if backend is not None:
            backend = normalize_service_backend(backend)
        else:
            backend = _get_service_backend()
            backend_from_context = backend is not None
            if backend is None:
                backend = "process" if num_collectors is not None else "direct"
        if backend not in cls._BACKENDS:
            raise ValueError(
                _contextual_backend_error(
                    f"Collector does not support backend={backend!r}. Expected one "
                    f"of {sorted(cls._BACKENDS)}.",
                    service=backend_from_context,
                )
            )

        options = dict(backend_options or {})
        reserved = cls._RESERVED_OPTIONS.intersection(options)
        if reserved:
            raise ValueError(
                "backend_options contains reserved selector keys: "
                f"{sorted(reserved)}."
            )
        duplicates = options.keys() & kwargs.keys()
        positional_names = ("create_env_fn", "policy")
        duplicates.update(options.keys() & set(positional_names[: len(args)]))
        if duplicates:
            raise ValueError(
                "Backend options duplicate top-level collector arguments: "
                f"{sorted(duplicates)}."
            )

        if backend == "direct":
            if num_collectors not in (None, 1):
                raise ValueError("backend='direct' supports at most one collector.")
            if sync is not None:
                raise ValueError("sync is only valid for non-direct collectors.")
            if options:
                raise ValueError(
                    "backend_options are only valid for non-direct collectors."
                )
            args, kwargs = cls._normalize_direct_env_fn(args, kwargs)
            return super().__call__(*args, **kwargs)

        if sync is None:
            sync = False
        elif not isinstance(sync, bool):
            raise TypeError("sync must be a boolean or None.")

        kwargs.update(options)
        if kwargs.pop("compile_rollout", False) is not False:
            raise ValueError("compile_rollout requires backend='direct'.")
        args, kwargs, num_collectors = cls._normalize_env_fns(
            args, kwargs, num_collectors
        )

        if backend == "process":
            from torchrl.collectors._multi_base import MultiCollector

            cls._drop_inapplicable_defaults(MultiCollector, kwargs)
            return MultiCollector(*args, sync=sync, **kwargs)
        if backend == "ray":
            from torchrl.collectors.distributed.ray import RayCollector

            cls._drop_inapplicable_defaults(RayCollector, kwargs)
            return RayCollector(
                *args,
                num_collectors=num_collectors,
                sync=sync,
                **kwargs,
            )
        if backend == "rpc":
            from torchrl.collectors.distributed.rpc import RPCCollector

            cls._drop_inapplicable_defaults(RPCCollector, kwargs)
            return RPCCollector(*args, sync=sync, **kwargs)

        from torchrl.collectors.distributed.generic import DistributedCollector

        cls._drop_inapplicable_defaults(DistributedCollector, kwargs)
        if backend == "submitit":
            launcher = kwargs.setdefault("launcher", "submitit")
            if launcher != "submitit":
                raise ValueError("backend='submitit' requires launcher='submitit'.")
        return DistributedCollector(*args, sync=sync, **kwargs)


@accept_remote_rref_udf_invocation
class Collector(BaseCollector, metaclass=_CollectorMeta):
    """Main construction entry point for TorchRL data collectors.

    ``Collector(...)`` performs direct collection by default. ``num_collectors``
    selects local process collection, while ``backend`` selects direct, process,
    Ray, RPC, or distributed execution. Dispatch occurs only when constructing
    this exact class; the returned object retains its concrete implementation
    type. Existing concrete collector classes remain available for subclassing
    and implementation-specific APIs. Use :class:`BaseCollector` rather than
    ``Collector`` as the target of an ``isinstance`` check that must accept
    every dispatched collector.

    A collector requires an environment constructor and a policy. For Hydra
    configuration see :class:`~torchrl.trainers.algorithms.configs.CollectorConfig`.

    Args:
        create_env_fn (Callable or EnvBase): a callable that returns an instance of
            :class:`~torchrl.envs.EnvBase` class, or the env itself.
        policy (Callable): Policy to be executed in the environment.
            Must accept :class:`tensordict.tensordict.TensorDictBase` object as input.
            If ``None`` is provided, the policy used will be a
            :class:`~torchrl.collectors.RandomPolicy` instance with the environment
            ``action_spec``.
            Accepted policies are usually subclasses of :class:`~tensordict.nn.TensorDictModuleBase`.
            This is the recommended usage of the collector.
            Other callables are accepted too:
            If the policy is not a ``TensorDictModuleBase`` (e.g., a regular :class:`~torch.nn.Module`
            instances) it will be wrapped in a `nn.Module` first.
            Then, the collector will try to assess if these
            modules require wrapping in a :class:`~tensordict.nn.TensorDictModule` or not.

            - If the policy forward signature matches any of ``forward(self, tensordict)``,
              ``forward(self, td)`` or ``forward(self, <anything>: TensorDictBase)`` (or
              any typing with a single argument typed as a subclass of ``TensorDictBase``)
              then the policy won't be wrapped in a :class:`~tensordict.nn.TensorDictModule`.

            - In all other cases an attempt to wrap it will be undergone as such: ``TensorDictModule(policy, in_keys=env_obs_key, out_keys=env.action_keys)``.

            .. note:: If the policy needs to be passed as a policy factory (e.g., in case it mustn't be serialized /
                pickled directly), the ``policy_factory`` should be used instead.

    Keyword Args:
        backend (str, optional): execution backend selected by this generic
            constructor. One of ``"direct"``, ``"process"``, ``"ray"``,
            ``"rpc"``, ``"distributed"``, or ``"submitit"``. When omitted,
            an enclosing :func:`torchrl.service_backend` provides the default;
            otherwise passing ``num_collectors`` selects ``"process"`` and the
            direct collection remains the final default.
        backend_options (dict, optional): backend-specific constructor options.
            Keys are merged into the selected concrete collector arguments;
            duplicates with top-level arguments are rejected.
        num_collectors (int, optional): number of collector workers. A single
            environment constructor is repeated this many times. A sequence of
            constructors is validated against this value. Passing this argument
            without a backend selects the process backend.
        sync (bool, optional): whether a non-direct collector waits for every
            worker before yielding. Defaults to ``False`` for non-direct
            backends. Invalid for the direct backend.
        policy_factory (Callable[[], Callable], optional): a callable that returns
            a policy instance. This is exclusive with the `policy` argument.

            .. note:: `policy_factory` comes in handy whenever the policy cannot be serialized.

        frames_per_batch (int): A keyword-only argument representing the total
            number of elements in a batch.
        total_frames (int): A keyword-only argument representing the total
            number of frames returned by the collector
            during its lifespan. If the ``total_frames`` is not divisible by
            ``frames_per_batch``, an exception is raised.
            Endless collectors can be created by passing ``total_frames=-1``.
            Defaults to ``-1`` (endless collector).
        device (int, str or torch.device, optional): The generic device of the
            collector. The ``device`` args fills any non-specified device: if
            ``device`` is not ``None`` and any of ``storing_device``, ``policy_device`` or
            ``env_device`` is not specified, its value will be set to ``device``.
            Defaults to ``None`` (No default device).
        storing_device (int, str or torch.device, optional): The device on which
            the output :class:`~tensordict.TensorDict` will be stored.
            If ``device`` is passed and ``storing_device`` is ``None``, it will
            default to the value indicated by ``device``.
            For long trajectories, it may be necessary to store the data on a different
            device than the one where the policy and env are executed.
            Defaults to ``None`` (the output tensordict isn't on a specific device,
            leaf tensors sit on the device where they were created).
        env_device (int, str or torch.device, optional): The device on which
            the environment should be cast (or executed if that functionality is
            supported). If not specified and the env has a non-``None`` device,
            ``env_device`` will default to that value. If ``device`` is passed
            and ``env_device=None``, it will default to ``device``. If the value
            as such specified of ``env_device`` differs from ``policy_device``
            and one of them is not ``None``, the data will be cast to ``env_device``
            before being passed to the env (i.e., passing different devices to
            policy and env is supported). Defaults to ``None``.
        policy_device (int, str or torch.device, optional): The device on which
            the policy should be cast.
            If ``device`` is passed and ``policy_device=None``, it will default
            to ``device``. If the value as such specified of ``policy_device``
            differs from ``env_device`` and one of them is not ``None``,
            the data will be cast to ``policy_device`` before being passed to
            the policy (i.e., passing different devices to policy and env is
            supported). Defaults to ``None``.
        create_env_kwargs (dict, optional): Dictionary of kwargs for
            ``create_env_fn``.
        max_frames_per_traj (int, optional): Maximum steps per trajectory.
            Note that a trajectory can span across multiple batches (unless
            ``reset_at_each_iter`` is set to ``True``, see below).
            Once a trajectory reaches ``n_steps``, the environment is reset.
            If the environment wraps multiple environments together, the number
            of steps is tracked for each environment independently. Negative
            values are allowed, in which case this argument is ignored.
            Defaults to ``None`` (i.e., no maximum number of steps).
        init_random_frames (int, optional): Number of frames for which the
            policy is ignored before it is called. This feature is mainly
            intended to be used in offline/model-based settings, where a
            batch of random trajectories can be used to initialize training.
            If provided, it will be rounded up to the closest multiple of frames_per_batch.
            Defaults to ``None`` (i.e. no random frames).
        reset_at_each_iter (bool, optional): Whether environments should be reset
            at the beginning of a batch collection. Each reset starts new
            trajectories with fresh ``("collector", "traj_ids")``. With
            ``trajs_per_batch``, episodes interrupted by the reset are
            discarded, unless ``set_truncated=True`` marks them as truncated,
            in which case they are yielded. Defaults to ``False``.
        postproc (Callable, optional): A post-processing transform, such as
            a :class:`~torchrl.envs.Transform` or a :class:`~torchrl.data.postprocs.MultiStep`
            instance.

            .. warning:: Postproc is not applied when a replay buffer is used and items are added to the buffer
                as they are produced (`extend_buffer=False`). The recommended usage is to use `extend_buffer=True`.

            Defaults to ``None``.
        split_trajs (bool, optional): Boolean indicating whether the resulting
            TensorDict should be split according to the trajectories.
            See :func:`~torchrl.collectors.utils.split_trajectories` for more
            information. Note that this splits and pads each fixed-frame
            batch independently: trajectories spanning two batches remain
            split across them. To receive only complete trajectories, see
            ``trajs_per_batch``.
            Defaults to ``False``.
        trajs_per_batch (int, optional): if set, the collector yields batches
            of exactly this many *complete* trajectories instead of
            fixed-frame batches: each yield has shape
            ``(trajs_per_batch, max_traj_len)``, zero-padded along time, with
            a ``("collector", "mask")`` entry marking the valid steps (see
            ``traj_format`` for an unpadded alternative).
            Episodes spanning internal collection steps are reassembled and
            in-flight episodes are held back, so every row is a whole,
            done-terminated trajectory (``frames_per_batch`` then only sets
            the internal polling granularity).
            See :ref:`collectors_replay_trajs`. The equivalent on
            :class:`~torchrl.collectors.AsyncBatchedCollector` is the
            ``yield_completed_trajectories`` flag.
            Defaults to ``None`` (fixed-frame batches).
        replay_write_mode (``"rollout"``, ``"trajectory"``, optional): Selects
            fixed-frame rollout writes or flat complete-trajectory writes to
            ``replay_buffer``. Defaults to ``None``; for compatibility,
            combining ``replay_buffer`` with ``trajs_per_batch`` still selects
            trajectory writes.
        trajs_per_write (int, optional): with
            ``replay_write_mode="trajectory"``, the number of complete trajectories
            written to the buffer per extend call. Defaults to ``None``
            (write all currently queued completed trajectories together).
        traj_format (str, optional): layout of the batches yielded under
            ``trajs_per_batch``. ``"padded"`` stacks trajectories
            into ``(trajs_per_batch, max_traj_len)`` with zero padding and a
            ``("collector", "mask")`` entry; ``"cat"`` concatenates them
            along time into a flat, unpadded ``[sum_i T_i]`` batch in which
            trajectories are contiguous and delimited by ``("next", "done")``
            and ``("collector", "traj_ids")`` -- the same layout the
            replay-buffer write path produces. Prefer ``"cat"`` when
            trajectory lengths vary a lot or frames are large (e.g. images):
            it avoids materializing the padding. Raises if set without
            ``trajs_per_batch``; has no effect on replay-buffer writes
            (always flat). Defaults to ``None``, which currently resolves to
            ``"padded"`` and emits a :class:`FutureWarning` when
            ``trajs_per_batch`` batches are yielded without an explicit
            choice: the default will change to ``"cat"`` in torchrl v0.16.
        track_traj_ids (bool, optional): if ``False``, the collector will not
            write ``("collector", "traj_ids")`` in the rollout nor update
            trajectory identifiers at every environment step. This is useful
            when trajectory splitting or trajectory-aware replay sampling is not
            needed. Defaults to ``True``.
            The ids are the most robust trajectory-boundary marker for
            replay-buffer consumers; see :ref:`the trajectory-boundary
            documentation <ref_traj_boundaries>` before disabling them.
        exploration_type (ExplorationType, optional): interaction mode to be used when
            collecting data. Must be one of ``torchrl.envs.utils.ExplorationType.DETERMINISTIC``,
            ``torchrl.envs.utils.ExplorationType.RANDOM``, ``torchrl.envs.utils.ExplorationType.MODE``
            or ``torchrl.envs.utils.ExplorationType.MEAN``.
        return_same_td (bool, optional): if ``True``, the same TensorDict
            will be returned at each iteration, with its values
            updated. This feature should be used cautiously: if the same
            tensordict is added to a replay buffer for instance,
            the whole content of the buffer will be identical.
            Default is ``False``.
        interruptor (_Interruptor, optional):
            An _Interruptor object that can be used from outside the class to control rollout collection.
            The _Interruptor class has methods ´start_collection´ and ´stop_collection´, which allow to implement
            strategies such as preeptively stopping rollout collection.
            Default is ``False``.
        set_truncated (bool, optional): if ``True``, the truncated signals (and corresponding
            ``"done"`` but not ``"terminated"``) will be set to ``True`` when the last frame of
            a rollout is reached. If no ``"truncated"`` key is found, an exception is raised.
            Truncated keys can be set through ``env.add_truncated_keys``.
            Defaults to ``False``.
            See :ref:`the trajectory-boundary documentation <ref_traj_boundaries>`
            for when these markers are needed to sample trajectories from a
            replay buffer.
        use_buffers (bool, optional): if ``True``, a buffer will be used to stack the data.
            This isn't compatible with environments with dynamic specs. Defaults to ``True``
            for envs without dynamic specs, ``False`` for others.
        replay_buffer (ReplayBuffer, optional): if provided, the collector will not yield tensordicts
            but populate the buffer instead.
            Defaults to ``None``.

            .. seealso:: By default (``extend_buffer=True``), the buffer is extended with entire rollouts.
                If the buffer needs to be populated with individual frames as they are collected,
                set ``extend_buffer=False`` (deprecated).

            .. warning:: Using a replay buffer with a `postproc` or `split_trajs=True` requires
                `extend_buffer=True`, as the whole batch needs to be observed to apply these transforms.

        extend_buffer (bool, optional): if `True`, the replay buffer is extended with entire rollouts and not
            with single steps. Defaults to `True`.

            .. note:: Setting this to `False` is deprecated and will be removed in a future version.
                Extending the buffer with entire rollouts is the recommended approach for better
                compatibility with postprocessing and trajectory splitting.
        trust_policy (bool, optional): if ``True``, a non-TensorDictModule policy will be trusted to be
            assumed to be compatible with the collector. This defaults to ``True`` for CudaGraphModules
            and ``False`` otherwise.
        compile_rollout (bool or dict[str, Any], optional): Compile the direct collector's
            policy, env step, resets and trajectory assembly. Defaults to ``False``.
            A dict sets ``chunk_size`` (steps per env, default 4), ``warmup`` (eager chunks,
            default 1), and keyword arguments to :func:`torch.compile`.
        compile_policy (bool or Dict[str, Any], optional): if ``True``, the policy will be compiled
            using :func:`~torch.compile` default behaviour. If a dictionary of kwargs is passed, it
            will be used to compile the policy.
        cudagraph_policy (bool or Dict[str, Any], optional): if ``True``, the policy will be wrapped
            in :class:`~tensordict.nn.CudaGraphModule` with default kwargs.
            If a dictionary of kwargs is passed, it will be used to wrap the policy.
        no_cuda_sync (bool): if ``True``, explicit CUDA synchronizations calls will be bypassed.
            For environments running directly on CUDA (`IsaacLab <https://github.com/isaac-sim/IsaacLab/>`_
            or `ManiSkills <https://github.com/haosulab/ManiSkill/>`_) cuda synchronization may cause unexpected
            crashes.
            Defaults to ``False``.
        auto_register_policy_transforms (bool, optional): if ``True``, the
            collector inspects the policy for recurrent submodules
            (:class:`~torchrl.modules.LSTMModule`,
            :class:`~torchrl.modules.GRUModule`, anything implementing
            ``make_tensordict_primer()``) and appends the matching
            :class:`~torchrl.envs.transforms.InitTracker` and
            :class:`~torchrl.envs.transforms.TensorDictPrimer` transforms to
            the env if the env's specs don't already provide them. The check
            is spec-based and idempotent, so passing an env that was already
            wrapped via :class:`~torchrl.envs.EnvBase`'s ``policy=``
            constructor argument is safe. If ``False``, the collector never
            modifies the env. Defaults to ``None`` through v0.15, which
            preserves the pre-v0.16 behavior (no auto-registration) but emits
            a :class:`FutureWarning` if the env was missing transforms the
            policy needed. The default flips to ``True`` in v0.16.

            .. seealso:: :ref:`Auto-wrapping recurrent transforms via the
                policy= argument <Environment-policy-arg>`.
        weight_updater (WeightUpdaterBase or constructor, optional): An instance of :class:`~torchrl.collectors.WeightUpdaterBase`
            or its subclass, responsible for updating the policy weights on remote inference workers.
            This is typically not used in :class:`~torchrl.collectors.Collector` as it operates in a single-process environment.
            Consider using a constructor if the updater needs to be serialized.
        weight_sync_schemes (dict[str, WeightSyncScheme], optional): **Not supported for Collector**.
            Collector is a leaf collector and cannot send weights to sub-collectors.
            Providing this parameter will raise a ValueError.
            Use ``weight_recv_schemes`` if you need to receive weights from a parent collector.
        weight_recv_schemes (dict[str, WeightSyncScheme], optional): Dictionary of weight sync schemes for
            RECEIVING weights from parent collectors. Keys are model identifiers (e.g., "policy")
            and values are WeightSyncScheme instances configured to receive weights.
            This enables cascading weight updates in hierarchies like:
            RPCCollector -> MultiSyncCollector -> Collector.
            Defaults to ``None``.
        track_policy_version (bool or PolicyVersion, optional): if ``True``, the collector will track the version of the policy.
            A :class:`~torchrl.envs.transforms.PolicyVersion` transform is
            installed on the environment, tagging every collected frame with the current version
            under the ``"policy_version"`` key. The transform's version is bumped exactly once
            per :meth:`update_policy_weights_` call — for multi-process collectors this happens
            in each worker after the new weights have actually been applied, so per-frame
            tagging tracks real weight updates rather than rollout iterations.

            The recommended path is ``track_policy_version=True``: let the collector own the
            transform. Passing a :class:`~torchrl.envs.transforms.PolicyVersion`
            instance directly is reserved for advanced use cases that wire up a ``PolicyVersion``
            **without** going through a collector (e.g. a hand-rolled rollout loop). Pre-creating
            a transform and passing it to a collector is supported but discouraged because it
            invites a divergence between the transform on the env and the one the collector
            increments.

            Defaults to ``False``.
        compact_obs (bool, optional): if ``True``, the collector drops the
            observation and state keys from the ``("next", ...)`` sub-tensordict
            before stacking per-step data. Those keys are bit-for-bit identical
            to the root keys of the next step (modulo the last frame of each
            trajectory), so storing both copies roughly doubles the observation
            footprint for nothing. ``("next", "reward")``, ``("next", "done")``
            and ``("next", "truncated")`` are preserved because they cannot be
            reconstructed from the root keys. The dropped keys can be
            re-hydrated at sampling time with
            :class:`~torchrl.envs.transforms.NextStateReconstructor`; trajectory
            ends will carry ``NaN`` for the missing ``("next", obs)`` and the
            value-estimator forward pass substitutes a finite placeholder so
            GAE / TD targets stay numerically defined (see
            :meth:`~torchrl.objectives.value.ValueEstimatorBase._sanitize_next_obs_nan`).

            ``compact_obs=True`` composes cleanly with
            :class:`~torchrl.objectives.value.advantages.GAE` configured with
            ``shifted=True``: the budgeted shifted path can run the on-policy
            advantage pass without rehydrating every per-step
            ``("next", "observation")`` mirror. For vectorized environments
            with large observations this is typically a sizeable GPU-memory
            win at near-zero CPU cost.

            Default is ``False`` because the canonical ``("next", obs)`` is
            still required by some downstream losses — most notably
            :class:`~torchrl.envs.transforms.MultiStepTransform`, which uses
            the n-step ``("next", obs)`` (and its in-trajectory fallback at
            the last ``n - 1`` frames) and cannot reconstruct that from root
            obs alone. For a lossy-precision alternative that *does* preserve
            boundary transitions (at the cost of a smaller memory saving), see
            :class:`~torchrl.envs.transforms.NextObservationDelta`. See also
            the *Memory-efficient RL training* tutorial for an end-to-end
            pipeline. Defaults to ``False``.


    Examples:
        >>> from torchrl.envs.libs.gym import GymEnv
        >>> from tensordict.nn import TensorDictModule
        >>> from torch import nn
        >>> env_maker = lambda: GymEnv("Pendulum-v1", device="cpu")
        >>> policy = TensorDictModule(nn.Linear(3, 1), in_keys=["observation"], out_keys=["action"])
        >>> collector = Collector(
        ...     create_env_fn=env_maker,
        ...     policy=policy,
        ...     total_frames=2000,
        ...     max_frames_per_traj=50,
        ...     frames_per_batch=200,
        ...     init_random_frames=-1,
        ...     reset_at_each_iter=False,
        ...     device="cpu",
        ...     storing_device="cpu",
        ... )
        >>> for i, data in enumerate(collector):
        ...     if i == 2:
        ...         print(data)
        ...         break
        TensorDict(
            fields={
                action: Tensor(shape=torch.Size([200, 1]), device=cpu, dtype=torch.float32, is_shared=False),
                collector: TensorDict(
                    fields={
                        traj_ids: Tensor(shape=torch.Size([200]), device=cpu, dtype=torch.int64, is_shared=False)},
                    batch_size=torch.Size([200]),
                    device=cpu,
                    is_shared=False),
                done: Tensor(shape=torch.Size([200, 1]), device=cpu, dtype=torch.bool, is_shared=False),
                next: TensorDict(
                    fields={
                        done: Tensor(shape=torch.Size([200, 1]), device=cpu, dtype=torch.bool, is_shared=False),
                        observation: Tensor(shape=torch.Size([200, 3]), device=cpu, dtype=torch.float32, is_shared=False),
                        reward: Tensor(shape=torch.Size([200, 1]), device=cpu, dtype=torch.float32, is_shared=False),
                        step_count: Tensor(shape=torch.Size([200, 1]), device=cpu, dtype=torch.int64, is_shared=False),
                        truncated: Tensor(shape=torch.Size([200, 1]), device=cpu, dtype=torch.bool, is_shared=False)},
                    batch_size=torch.Size([200]),
                    device=cpu,
                    is_shared=False),
                observation: Tensor(shape=torch.Size([200, 3]), device=cpu, dtype=torch.float32, is_shared=False),
                step_count: Tensor(shape=torch.Size([200, 1]), device=cpu, dtype=torch.int64, is_shared=False),
                truncated: Tensor(shape=torch.Size([200, 1]), device=cpu, dtype=torch.bool, is_shared=False)},
            batch_size=torch.Size([200]),
            device=cpu,
            is_shared=False)
        >>> del collector

    The collector delivers batches of data that are marked with a ``"time"``
    dimension.

    Examples:
        >>> assert data.names[-1] == "time"

    """

    _ignore_rb: bool = False

    def __init__(
        self,
        create_env_fn: (
            EnvBase | EnvCreator | Sequence[Callable[[], EnvBase]]  # noqa: F821
        ),  # noqa: F821
        policy: None
        | (TensorDictModule | Callable[[TensorDictBase], TensorDictBase]) = None,
        *,
        policy_factory: Callable[[], Callable] | None = None,
        backend: Literal["direct", "process", "ray", "rpc", "distributed", "submitit"]
        | None = None,
        backend_options: dict[str, Any] | None = None,
        num_collectors: int | None = None,
        sync: bool | None = None,
        frames_per_batch: int,
        total_frames: int = -1,
        device: DEVICE_TYPING | None = None,
        storing_device: DEVICE_TYPING | None = None,
        policy_device: DEVICE_TYPING | None = None,
        env_device: DEVICE_TYPING | None = None,
        create_env_kwargs: dict[str, Any] | None = None,
        max_frames_per_traj: int | None = None,
        init_random_frames: int | None = None,
        reset_at_each_iter: bool = False,
        postproc: Callable[[TensorDictBase], TensorDictBase] | None = None,
        split_trajs: bool | None = None,
        track_traj_ids: bool = True,
        exploration_type: ExplorationType = DEFAULT_EXPLORATION_TYPE,
        return_same_td: bool = False,
        reset_when_done: bool = True,
        interruptor=None,
        set_truncated: bool = False,
        use_buffers: bool | None = None,
        replay_buffer: ReplayBuffer | None = None,
        extend_buffer: bool = True,
        trust_policy: bool | None = None,
        compile_rollout: bool | dict[str, Any] = False,
        compile_policy: bool | dict[str, Any] | None = None,
        cudagraph_policy: bool | dict[str, Any] | None = None,
        no_cuda_sync: bool = False,
        weight_updater: (
            WeightUpdaterBase | Callable[[], WeightUpdaterBase] | None
        ) = None,
        weight_sync_schemes: dict[str, WeightSyncScheme] | None = None,
        weight_recv_schemes: dict[str, WeightSyncScheme] | None = None,
        track_policy_version: bool = False,
        worker_idx: int | None = None,
        trajs_per_batch: int | None = None,
        trajs_per_write: int | None = None,
        replay_write_mode: Literal["rollout", "trajectory"] | None = None,
        traj_format: Literal["padded", "cat"] | None = None,
        auto_register_policy_transforms: bool | None = None,
        pre_collect_hook: Callable[[], None] | None = None,
        post_collect_hook: Callable[[TensorDictBase], None] | None = None,
        compact_obs: bool = False,
        **kwargs,
    ):
        # These arguments are consumed by _CollectorMeta for the public class.
        # They remain in the signature so introspection and Hydra expose the
        # complete constructor API. Subclasses reach this implementation with
        # the defaults only.
        del backend, backend_options, num_collectors, sync
        collector_progress = kwargs.pop("_collector_progress", None)
        self.closed = True
        self.worker_idx = worker_idx
        self.trajs_per_batch = trajs_per_batch
        self.trajs_per_write = trajs_per_write
        self.replay_write_mode = _validate_replay_write_mode(
            replay_write_mode,
            has_replay_buffer=replay_buffer is not None,
            trajs_per_batch=trajs_per_batch,
            trajs_per_write=trajs_per_write,
        )
        self.traj_format = _validate_traj_format(
            traj_format, trajs_per_batch, has_replay_buffer=replay_buffer is not None
        )
        self._auto_register_policy_transforms = auto_register_policy_transforms
        super().__init__(
            pre_collect_hook=pre_collect_hook,
            post_collect_hook=post_collect_hook,
        )
        if collector_progress is not None:
            self._collector_progress = collector_progress
            self._collector_progress_worker_idx = (
                worker_idx if worker_idx is not None else 0
            )

        # Note: weight_sync_schemes can be used to send weights to components
        # within the environment (e.g., RayModuleTransform), not just sub-collectors

        # Initialize environment
        env = self._init_env(create_env_fn, create_env_kwargs)

        # Initialize policy
        policy = self._init_policy(policy, policy_factory, env, trust_policy)
        self._read_compile_kwargs(compile_policy, cudagraph_policy)

        # Handle trajectory pool and validate kwargs
        self._traj_pool_val = kwargs.pop("traj_pool", None)
        if kwargs:
            raise TypeError(
                f"Keys {list(kwargs.keys())} are unknown to {type(self).__name__}."
            )

        # Set up devices and synchronization
        self._setup_devices(
            device=device,
            storing_device=storing_device,
            policy_device=policy_device,
            env_device=env_device,
            no_cuda_sync=no_cuda_sync,
        )

        self.env: EnvBase = env
        del env

        # Set up policy version tracking
        self._setup_policy_version_tracking(track_policy_version)

        # Set up recurrent policy environment transforms
        self.env = self._maybe_setup_policy_env_transforms(self.env, policy)

        # Set up replay buffer
        self._setup_replay_buffer(
            replay_buffer=replay_buffer,
            extend_buffer=extend_buffer,
            postproc=postproc,
            split_trajs=split_trajs,
            return_same_td=return_same_td,
            use_buffers=use_buffers,
        )

        self.closed = False

        # Validate reset_when_done
        if not reset_when_done:
            raise ValueError("reset_when_done is deprecated.")
        self.reset_when_done = reset_when_done
        self.n_env = self.env.batch_size.numel()

        # Register collector with policy and env
        if hasattr(policy, "register_collector"):
            policy.register_collector(self)
        if hasattr(self.env, "register_collector"):
            self.env.register_collector(self)

        # Set up policy and weights
        self._setup_policy_and_weights(policy)

        # Apply environment device
        self._apply_env_device()

        # Set up max frames per trajectory
        self._setup_max_frames_per_traj(max_frames_per_traj)

        # Validate and set total frames
        self.reset_at_each_iter = reset_at_each_iter
        self._setup_total_frames(total_frames, frames_per_batch)

        # Set up init random frames
        self._setup_init_random_frames(init_random_frames, frames_per_batch)

        # Set up postproc
        self._setup_postproc(postproc)

        # Set up compact_obs: keys to drop from ("next", ...) to avoid
        # storing two copies of each observation. See `_setup_compact_obs`.
        self._setup_compact_obs(compact_obs)

        # Calculate frames per batch
        self._setup_frames_per_batch(frames_per_batch)

        # Set exploration and other options
        self.exploration_type = (
            exploration_type if exploration_type else DEFAULT_EXPLORATION_TYPE
        )
        self.return_same_td = return_same_td
        self.set_truncated = set_truncated

        # Set split trajectories option
        if split_trajs is None:
            split_trajs = False
        elif split_trajs:
            if not track_traj_ids:
                raise ValueError("split_trajs=True requires track_traj_ids=True.")
            warnings.warn(
                "split_trajs=True produces a (N_traj, T_max) zero-padded "
                "tensordict with a 'mask' key. For sequence training, prefer "
                "the contiguous-trajectory layout: pass a replay_buffer to "
                "the collector and sample with "
                ":class:`~torchrl.data.SliceSampler` (variable-length slices, "
                "no padding, no mask). See "
                ":ref:`Data layout: contiguous trajectories <data-layout>` "
                "in the docs. This advisory will become a "
                "DeprecationWarning in a future release.",
                stacklevel=2,
            )
        self.split_trajs = split_trajs
        self.track_traj_ids = track_traj_ids
        self._exclude_private_keys = True

        self._compiled_rollout = None
        if compile_rollout is not False:
            if compile_rollout is not True and not isinstance(compile_rollout, Mapping):
                raise TypeError("compile_rollout must be a bool or a mapping.")
            if self.compiled_policy or self.cudagraphed_policy:
                raise ValueError(
                    "compile_rollout includes the policy. Disable compile_policy and cudagraph_policy."
                )
            if self.env._has_dynamic_specs or interruptor is not None:
                raise ValueError(
                    "compile_rollout requires fixed environment specs and no interruptor."
                )
            if self.replay_buffer is not None and not self.extend_buffer:
                raise ValueError(
                    "compile_rollout requires batch replay-buffer writes (extend_buffer=True)."
                )
            self._check_rollout_devices((self.env_device,))
            if track_traj_ids and self._traj_pool_val is not None:
                raise ValueError(
                    "compile_rollout requires a collector-local trajectory ID pool."
                )
            compile_kwargs = {} if compile_rollout is True else dict(compile_rollout)
            chunk_size = compile_kwargs.pop("chunk_size", 4)
            if (
                isinstance(chunk_size, bool)
                or not isinstance(chunk_size, int)
                or chunk_size < 1
            ):
                raise ValueError(
                    "compile_rollout chunk_size must be a positive integer."
                )
            self._rollout_chunk_size = chunk_size
            warmup = compile_kwargs.get("warmup", 1)
            if not isinstance(warmup, int) or warmup < 0:
                raise ValueError(
                    "compile_rollout warmup must be a nonnegative integer."
                )
            self._compiled_rollout = compile_with_warmup(
                self._rollout_chunk, **compile_kwargs
            )

        # Create carrier and rollout buffers
        self._make_carrier()
        self._maybe_make_final_rollout(make_rollout=self._use_buffers)
        self._set_truncated_keys()

        # Set up interruptor and frame tracking
        self.interruptor = interruptor
        self._frames = 0
        self._iter = -1

        # Set up weight synchronization
        self._setup_weight_sync(weight_updater, weight_sync_schemes)

        # Set up weight receivers if provided
        if weight_recv_schemes is not None:
            self.register_scheme_receiver(weight_recv_schemes)

    def _init_env(
        self,
        create_env_fn: EnvBase | EnvCreator | Callable[[], EnvBase],
        create_env_kwargs: dict[str, Any] | None,
    ) -> EnvBase:
        """Initialize and configure the environment."""
        from torchrl.envs.batched_envs import BatchedEnvBase

        if create_env_kwargs is None:
            create_env_kwargs = {}

        if not isinstance(create_env_fn, EnvBase):
            env = create_env_fn(**create_env_kwargs)
        else:
            env = create_env_fn
            if create_env_kwargs:
                if not isinstance(env, BatchedEnvBase):
                    raise RuntimeError(
                        "kwargs were passed to Collector but they can't be set "
                        f"on environment of type {type(create_env_fn)}."
                    )
                env.update_kwargs(create_env_kwargs)
        return env

    def _maybe_setup_policy_env_transforms(
        self,
        env: EnvBase,
        policy: TensorDictModule | Callable,
    ) -> EnvBase:
        """Attach env transforms required by the policy if absent.

        Gated by the ``auto_register_policy_transforms`` constructor flag:

        * ``True``  → spec-based detection + idempotent append.
        * ``False`` → no-op (silent).
        * ``None``  (default through v0.15) → no-op, but emit a
          :class:`FutureWarning` if the env was missing transforms the policy
          needs. Default flips to ``True`` in v0.16.
        """
        flag = self._auto_register_policy_transforms
        if flag is True:
            return _maybe_append_env_transforms_from_module(env, policy)
        if flag is False:
            return env
        # flag is None — preserve the pre-v0.16 behavior but warn that this
        # will change in v0.16.
        from torchrl.modules.utils.utils import _compute_missing_env_transforms

        missing = _compute_missing_env_transforms(env, policy)
        if missing:
            missing_names = ", ".join(type(t).__name__ for t in missing)
            warnings.warn(
                f"The env passed to {type(self).__name__} is missing "
                f"transforms required by the policy ({missing_names}). "
                "From torchrl v0.16 the collector will append them "
                "automatically. To enable that behavior now (and silence "
                "this warning), pass `auto_register_policy_transforms=True`. "
                "To opt out permanently, pass "
                "`auto_register_policy_transforms=False`.",
                FutureWarning,
                stacklevel=3,
            )
        return env

    def _init_policy(
        self,
        policy: TensorDictModule | Callable | None,
        policy_factory: Callable[[], Callable] | None,
        env: EnvBase,
        trust_policy: bool | None,
    ) -> TensorDictModule | Callable:
        """Initialize and configure the policy before device placement / wrapping."""
        if policy is None:
            if policy_factory is not None:
                policy = policy_factory()
            else:
                policy = RandomPolicy(env.full_action_spec)
        elif policy_factory is not None:
            raise TypeError("policy_factory cannot be used with policy argument.")

        # Lazily initialize a RandomPolicy that was constructed without an
        # action_spec (supports both `policy=RandomPolicy()` and a
        # `policy_factory` that returns one).
        if isinstance(policy, RandomPolicy):
            policy.set_action_spec_from_env(env)

        if trust_policy is None:
            trust_policy = isinstance(policy, (RandomPolicy, CudaGraphModule))
        self.trust_policy = trust_policy

        return policy

    def _setup_devices(
        self,
        device: DEVICE_TYPING | None,
        storing_device: DEVICE_TYPING | None,
        policy_device: DEVICE_TYPING | None,
        env_device: DEVICE_TYPING | None,
        no_cuda_sync: bool,
    ) -> None:
        """Set up devices and synchronization functions."""
        storing_device, policy_device, env_device = self._get_devices(
            storing_device=storing_device,
            policy_device=policy_device,
            env_device=env_device,
            device=device,
        )

        self.storing_device = storing_device
        self._sync_storage = self._get_sync_fn(storing_device)

        self.env_device = env_device
        self._sync_env = self._get_sync_fn(env_device)

        self.policy_device = policy_device
        self._sync_policy = self._get_sync_fn(policy_device)

        self.device = device
        self.no_cuda_sync = no_cuda_sync
        self._cast_to_policy_device = self.policy_device != self.env_device

    def _get_sync_fn(self, device: torch.device | None) -> Callable:
        """Get the appropriate synchronization function for a device."""
        if device is not None and device.type != "cuda":
            # When destination is not CUDA, we may need to sync to wait for
            # async GPU→CPU transfers to complete before proceeding.
            if torch.cuda.is_available():
                # Return a safe wrapper that only syncs if CUDA was actually
                # initialized.  This avoids "Cannot re-initialize CUDA in forked
                # subprocess" errors when using fork start method on GPU machines
                # with CPU-only collectors.
                return _cuda_sync_if_initialized
            elif torch.backends.mps.is_available() and hasattr(torch, "mps"):
                return torch.mps.synchronize
            elif hasattr(torch, "npu") and torch.npu.is_available():
                return torch.npu.synchronize
            elif device.type == "cpu":
                return _do_nothing
            else:
                raise RuntimeError("Non supported device")
        else:
            return _do_nothing

    def _setup_policy_version_tracking(
        self, track_policy_version: bool | PolicyVersion
    ) -> None:
        """Set up policy version tracking if requested."""
        self.policy_version_tracker = track_policy_version
        if isinstance(track_policy_version, bool) and track_policy_version:
            from torchrl.envs.batched_envs import BatchedEnvBase

            if isinstance(self.env, BatchedEnvBase):
                raise RuntimeError(
                    "BatchedEnvBase is not supported for policy version tracking. Please add the PolicyVersion transform to the environment manually, "
                    "and pass that transform to the collector."
                )
            self.policy_version_tracker = PolicyVersion()
            self.env = self.env.append_transform(self.policy_version_tracker)  # type: ignore
        elif hasattr(track_policy_version, "increment_version"):
            self.policy_version_tracker = track_policy_version
            self.env = self.env.append_transform(self.policy_version_tracker)  # type: ignore
        else:
            self.policy_version_tracker = None

    def _setup_replay_buffer(
        self,
        replay_buffer: ReplayBuffer | None,
        extend_buffer: bool,
        postproc: Callable | None,
        split_trajs: bool | None,
        return_same_td: bool,
        use_buffers: bool | None,
    ) -> None:
        """Set up replay buffer configuration and validate compatibility."""
        self.replay_buffer = replay_buffer
        self.extend_buffer = extend_buffer
        self.local_init_rb = True

        # Validate replay buffer compatibility
        if self.replay_buffer is not None and not self._ignore_rb:
            if postproc is not None and not self.extend_buffer:
                raise TypeError(
                    "postproc must be None when a replay buffer is passed, or extend_buffer must be set to True."
                )
            if split_trajs not in (None, False) and not self.extend_buffer:
                raise TypeError(
                    "split_trajs must be None/False when a replay buffer is passed, or extend_buffer must be set to True."
                )
            if return_same_td:
                raise TypeError(
                    "return_same_td must be False when a replay buffer is passed, or extend_buffer must be set to True."
                )
            if use_buffers:
                raise TypeError("replay_buffer is exclusive with use_buffers.")

        if use_buffers is None:
            use_buffers = not self.env._has_dynamic_specs and self.replay_buffer is None
        self._use_buffers = use_buffers

    def _setup_policy_and_weights(self, policy: TensorDictModule | Callable) -> None:
        """Set up policy, wrapped policy, and extract weights."""
        # Store weak reference to original policy before any transformations
        # This allows update_policy_weights_ to sync from the original when no scheme is configured
        if isinstance(policy, nn.Module):
            self._orig_policy_ref = weakref.ref(policy)
        else:
            self._orig_policy_ref = None

        # Check if policy has meta-device parameters (sent from weight sync schemes)
        # In that case, skip device placement - weights will come from the receiver
        has_meta_params = False
        if isinstance(policy, nn.Module):
            for p in policy.parameters():
                if p.device.type == "meta":
                    has_meta_params = True
                    break

        if has_meta_params:
            # Policy has meta params - sent from weight sync schemes
            # Skip device placement, weights will come from receiver
            # Keep policy on meta device until weights are loaded
            if not self.trust_policy:
                self.policy = policy
                env = getattr(self, "env", None)
                try:
                    wrapped_policy = _make_compatible_policy(
                        policy=policy,
                        observation_spec=getattr(env, "observation_spec", None),
                        env=self.env,
                    )
                except (TypeError, AttributeError, ValueError) as err:
                    raise TypeError(
                        "Failed to wrap the policy. If the policy needs to be trusted, set trust_policy=True. Scroll up for more details."
                    ) from err
                self._wrapped_policy = wrapped_policy
            else:
                self.policy = self._wrapped_policy = policy

            # Auto-configure exploration modules if needed (e.g. spec=None)
            if isinstance(self.policy, nn.Module):
                set_exploration_modules_spec_from_env(self.policy, self.env)

            # For meta-parameter policies, keep the internal (worker-side) policy
            # as the reference for collector state_dict / load_state_dict.
            if isinstance(self.policy, nn.Module):
                self._policy_w_state_dict = self.policy

            # Don't extract weights yet - they're on meta device (empty)
            self.policy_weights = TensorDict()
            self.get_weights_fn = None
        else:
            # Normal path: move policy to correct device
            policy, self.get_weights_fn = self._get_policy_and_device(policy=policy)

            if not self.trust_policy:
                self.policy = policy
                env = getattr(self, "env", None)
                try:
                    wrapped_policy = _make_compatible_policy(
                        policy=policy,
                        observation_spec=getattr(env, "observation_spec", None),
                        env=self.env,
                    )
                except (TypeError, AttributeError, ValueError) as err:
                    raise TypeError(
                        "Failed to wrap the policy. If the policy needs to be trusted, set trust_policy=True. Scroll up for more details."
                    ) from err
                self._wrapped_policy = wrapped_policy
            else:
                self.policy = self._wrapped_policy = policy

            # Auto-configure exploration modules if needed (e.g. spec=None)
            if isinstance(self.policy, nn.Module):
                set_exploration_modules_spec_from_env(self.policy, self.env)

            # Use the internal, unwrapped policy (cast to the correct device) as the
            # reference for state_dict / load_state_dict and legacy weight extractors.
            if isinstance(self.policy, nn.Module):
                self._policy_w_state_dict = self.policy

            # Extract policy weights from the uncompiled wrapped policy
            # Access _wrapped_policy_uncompiled directly to avoid triggering compilation.
            if isinstance(self._wrapped_policy_uncompiled, nn.Module):
                self.policy_weights = TensorDict.from_module(
                    self._wrapped_policy_uncompiled, as_module=True
                ).data
            else:
                self.policy_weights = TensorDict()

        # If policy doesn't have meta params, compile immediately
        # Otherwise, defer until first use (after weights are loaded)
        if not has_meta_params and (self.compiled_policy or self.cudagraphed_policy):
            self._wrapped_policy_maybe_compiled = self._compile_wrapped_policy(
                self._wrapped_policy_uncompiled
            )

    def _compile_wrapped_policy(self, policy):
        """Apply compilation and/or cudagraph to a policy."""
        if self.compiled_policy:
            policy = compile_with_warmup(policy, **self.compiled_policy_kwargs)
        if self.cudagraphed_policy:
            policy = CudaGraphModule(
                policy,
                in_keys=[],
                out_keys=[],
                device=self.policy_device,
                **self.cudagraphed_policy_kwargs,
            )
        return policy

    @property
    def _wrapped_policy(self):
        """Returns the compiled policy, compiling it lazily if needed."""
        if (policy := self._wrapped_policy_maybe_compiled) is None:
            if self.compiled_policy or self.cudagraphed_policy:
                policy = (
                    self._wrapped_policy_maybe_compiled
                ) = self._compile_wrapped_policy(self._wrapped_policy_uncompiled)
            else:
                policy = (
                    self._wrapped_policy_maybe_compiled
                ) = self._wrapped_policy_uncompiled
        return policy

    @property
    def _orig_policy(self):
        """Returns the original policy passed to the collector, if still alive."""
        if self._orig_policy_ref is not None:
            return self._orig_policy_ref()
        return None

    @_wrapped_policy.setter
    def _wrapped_policy(self, value):
        """Allow setting the wrapped policy during initialization."""
        self._wrapped_policy_uncompiled = value
        self._wrapped_policy_maybe_compiled = None

    def _apply_env_device(self) -> None:
        """Apply device to environment if specified."""
        if self.env_device:
            self.env: EnvBase = self.env.to(self.env_device)
        elif self.env.device is not None:
            # Use the device of the env if none was provided
            self.env_device = self.env.device

        # Check if we need to cast to env device
        self._cast_to_env_device = self._cast_to_policy_device or (
            self.env.device != self.storing_device
        )

    def _setup_max_frames_per_traj(self, max_frames_per_traj: int | None) -> None:
        """Set up maximum frames per trajectory and add StepCounter if needed."""
        self.max_frames_per_traj = (
            int(max_frames_per_traj) if max_frames_per_traj is not None else 0
        )
        if self.max_frames_per_traj is not None and self.max_frames_per_traj > 0:
            # Check that there is no StepCounter yet
            for key in self.env.output_spec.keys(True, True):
                if isinstance(key, str):
                    key = (key,)
                if "step_count" in key:
                    raise ValueError(
                        "A 'step_count' key is already present in the environment "
                        "and the 'max_frames_per_traj' argument may conflict with "
                        "a 'StepCounter' that has already been set. "
                        "Possible solutions: Set max_frames_per_traj to 0 or "
                        "remove the StepCounter limit from the environment transforms."
                    )
            self.env = TransformedEnv(
                self.env, StepCounter(max_steps=self.max_frames_per_traj)
            )

    def _setup_total_frames(self, total_frames: int, frames_per_batch: int) -> None:
        """Validate and set total frames."""
        if total_frames is None or total_frames < 0:
            total_frames = float("inf")
        else:
            remainder = total_frames % frames_per_batch
            if remainder != 0 and RL_WARNINGS:
                warnings.warn(
                    f"total_frames ({total_frames}) is not exactly divisible by frames_per_batch ({frames_per_batch}). "
                    f"This means {frames_per_batch - remainder} additional frames will be collected."
                    "To silence this message, set the environment variable RL_WARNINGS to False."
                )
        self.total_frames = (
            int(total_frames) if total_frames != float("inf") else total_frames
        )

    def _setup_init_random_frames(
        self, init_random_frames: int | None, frames_per_batch: int
    ) -> None:
        """Set up initial random frames."""
        self.init_random_frames = (
            int(init_random_frames) if init_random_frames not in (None, -1) else 0
        )
        if (
            init_random_frames not in (-1, None, 0)
            and init_random_frames % frames_per_batch != 0
            and RL_WARNINGS
        ):
            warnings.warn(
                f"init_random_frames ({init_random_frames}) is not exactly a multiple of frames_per_batch ({frames_per_batch}), "
                f" this results in more init_random_frames than requested"
                f" ({-(-init_random_frames // frames_per_batch) * frames_per_batch})."
                "To silence this message, set the environment variable RL_WARNINGS to False."
            )

    def _setup_postproc(self, postproc: Callable | None) -> None:
        """Set up post-processing transform."""
        self.postproc = postproc
        if (
            self.postproc is not None
            and hasattr(self.postproc, "to")
            and self.storing_device
        ):
            postproc = self.postproc.to(self.storing_device)
            if postproc is not self.postproc and postproc is not None:
                self.postproc = postproc

    def _setup_compact_obs(self, compact_obs: bool) -> None:
        """Resolve the ``("next", ...)`` keys to drop when ``compact_obs=True``.

        When enabled, the collector drops the observation and state keys from
        the ``("next", ...)`` sub-tensordict before stacking. These keys are
        bit-for-bit identical to the root keys of the next step (modulo the
        last frame of the rollout), so storing both copies wastes memory.

        ``("next", "reward")``, ``("next", "done")`` and ``("next", "truncated")``
        are left in place since they cannot be reconstructed from the root keys.

        The user can re-hydrate the dropped keys at sampling time with
        :class:`~torchrl.envs.transforms.rb_transforms.NextStateReconstructor`
        when consuming a ``SliceSampler``-backed replay buffer.
        """
        self.compact_obs = bool(compact_obs)
        if not self.compact_obs:
            self._compact_next_keys: tuple = ()
            return
        leaf_keys = list(self.env._observation_keys_step_mdp) + list(
            self.env._state_keys_step_mdp
        )
        compact: list[tuple] = []
        for k in leaf_keys:
            if isinstance(k, tuple):
                compact.append(("next", *k))
            else:
                compact.append(("next", k))
        self._compact_next_keys = tuple(compact)

    def _setup_frames_per_batch(self, frames_per_batch: int) -> None:
        """Calculate and validate frames per batch."""
        if frames_per_batch % self.n_env != 0 and RL_WARNINGS:
            warnings.warn(
                f"frames_per_batch ({frames_per_batch}) is not exactly divisible by the number of batched environments ({self.n_env}), "
                f" this results in more frames_per_batch per iteration that requested"
                f" ({-(-frames_per_batch // self.n_env) * self.n_env}). "
                "To silence this message, set the environment variable RL_WARNINGS to False."
            )
        self.frames_per_batch = -(-frames_per_batch // self.n_env)
        self.requested_frames_per_batch = self.frames_per_batch * self.n_env

    def _setup_weight_sync(
        self,
        weight_updater: WeightUpdaterBase | Callable | None,
        weight_sync_schemes: dict[str, WeightSyncScheme] | None,
    ) -> None:
        """Set up weight synchronization system."""
        if weight_sync_schemes is not None:
            # Use new simplified weight synchronization system
            self._weight_sync_schemes = weight_sync_schemes
            # Initialize and synchronize schemes that need sender-side setup
            # (e.g., RayModuleTransformScheme for updating transforms in the env)
            for model_id, scheme in weight_sync_schemes.items():
                if not scheme.initialized_on_sender:
                    scheme.init_on_sender(model_id=model_id, context=self)
                if not scheme.synchronized_on_sender:
                    scheme.connect()
            self.weight_updater = None  # Don't use legacy system
        elif weight_updater is not None:
            # Use legacy weight updater system if explicitly provided
            if not isinstance(weight_updater, WeightUpdaterBase):
                if callable(weight_updater):
                    weight_updater = weight_updater()
                else:
                    raise TypeError(
                        f"weight_updater must be a subclass of WeightUpdaterBase. Got {type(weight_updater)} instead."
                    )
            warnings.warn(
                "Using WeightUpdaterBase is deprecated. Please use weight_sync_schemes instead. "
                "This will be removed in a future version.",
                DeprecationWarning,
                stacklevel=2,
            )
            self.weight_updater = weight_updater
            self._weight_sync_schemes = None
        else:
            # No weight sync needed for single-process collectors
            self.weight_updater = None
            self._weight_sync_schemes = None

    @property
    def _traj_pool(self):
        pool = getattr(self, "_traj_pool_val", None)
        if pool is None:
            pool = self._traj_pool_val = _TrajectoryPool()
        return pool

    def _check_rollout_devices(self, env_devices):
        # A CPU index does not select a different physical device.
        devices = {
            torch.device("cpu") if device.type == "cpu" else device
            for device in (self.policy_device, self.storing_device, *env_devices)
            if device is not None
        }
        if len(devices) > 1:
            raise ValueError(
                "compile_rollout requires colocated policy, environment and storage. "
                f"Found devices {devices}."
            )

    def _make_carrier(self):
        # The carrier holds rollout state across iterations and calls.
        with torch.no_grad():
            self._carrier = self.env.reset()
        if self._compiled_rollout is not None and self.env_device is None:
            self._check_rollout_devices(
                value.device
                for value in self._carrier.values(True, True)
                if isinstance(value, torch.Tensor)
            )
        self._carrier_has_no_device = (
            self.env_device is None or self.policy_device != self.env_device
        )
        if self._carrier_has_no_device:
            self._carrier.clear_device_()

        if self.track_traj_ids:
            if self._compiled_rollout is not None:
                done = self._carrier.get(self.env.done_keys[0])
                self._traj_pool_val = _TrajectoryPool(device=done.device)
            traj_ids = self._traj_pool.get_traj_and_increment(
                self.n_env, device=self.storing_device
            ).view(self.env.batch_size)
            self._carrier.set(
                ("collector", "traj_ids"),
                traj_ids,
            )

    def _maybe_make_final_rollout(self, make_rollout: bool):
        if make_rollout:
            with torch.no_grad():
                self._final_rollout = self.env.fake_tensordict()
            if self._compact_next_keys:
                self._final_rollout = self._final_rollout.exclude(
                    *self._compact_next_keys
                )

            # If storing device is not None, we use this to cast the storage.
            # If it is None and the env and policy are on the same device,
            # the storing device is already the same as those, so we don't need
            # to consider this use case.
            # In all other cases, we can't really put a device on the storage,
            # since at least one data source has a device that is not clear.
            if self.storing_device:
                self._final_rollout = self._final_rollout.to(
                    self.storing_device, non_blocking=True
                )
            else:
                # erase all devices
                self._final_rollout.clear_device_()

        # Check if policy has meta-device parameters (not yet initialized)
        has_meta_params = False
        if hasattr(self, "_wrapped_policy_uncompiled") and isinstance(
            self._wrapped_policy_uncompiled, nn.Module
        ):
            for p in self._wrapped_policy_uncompiled.parameters():
                if p.device.type == "meta":
                    has_meta_params = True
                    break

        # If the policy has a valid spec, we use it
        self._policy_output_keys = set()
        _policy_to_check = (
            self._wrapped_policy_uncompiled if has_meta_params else self._wrapped_policy
        )
        _has_spec = hasattr(_policy_to_check, "spec")
        _spec_not_none = False
        _all_values_not_none = False
        if _has_spec:
            _spec = _policy_to_check.spec
            _spec_not_none = _spec is not None
            if _spec_not_none:
                _all_values_not_none = all(
                    v is not None for v in _spec.values(True, True)
                )
        _condition = (
            make_rollout and _has_spec and _spec_not_none and _all_values_not_none
        )
        if _condition:
            if any(
                key not in self._final_rollout.keys(isinstance(key, tuple))
                for key in (
                    self._wrapped_policy_uncompiled
                    if has_meta_params
                    else self._wrapped_policy
                ).spec.keys(True, True)
            ):
                # if policy spec is non-empty, all the values are not None and the keys
                # match the out_keys we assume the user has given all relevant information
                # the policy could have more keys than the env:
                policy_spec = (
                    self._wrapped_policy_uncompiled
                    if has_meta_params
                    else self._wrapped_policy
                ).spec
                if policy_spec.ndim < self._final_rollout.ndim:
                    policy_spec = policy_spec.expand(self._final_rollout.shape)
                for key, spec in policy_spec.items(True, True):
                    self._policy_output_keys.add(key)
                    if key in self._final_rollout.keys(True):
                        continue
                    self._final_rollout.set(key, spec.zero())
            out_keys = getattr(_policy_to_check, "out_keys", ())
            missing_out_keys = [
                key for key in out_keys if key not in self._policy_output_keys
            ]
            if missing_out_keys:
                with torch.no_grad():
                    policy_input = self._carrier.copy()
                    if self.policy_device:
                        policy_input = policy_input.to(self.policy_device)
                    if self.compiled_policy:
                        cudagraph_mark_step_begin()
                    elif self.cudagraphed_policy:
                        try:
                            cudagraph_mark_step_begin()
                        except NotImplementedError:
                            pass
                    with self._weight_update_lock:
                        policy_output = self._wrapped_policy(policy_input)
                policy_output_keys = set(policy_output.keys(True, True))
                missing_out_keys = [
                    key for key in missing_out_keys if key in policy_output_keys
                ]
                if missing_out_keys:
                    self._policy_output_keys.update(missing_out_keys)
                    if make_rollout:
                        self._final_rollout.update(
                            policy_output.select(*missing_out_keys)
                        )
        elif (
            not make_rollout
            and hasattr(
                (
                    self._wrapped_policy_uncompiled
                    if has_meta_params
                    else self._wrapped_policy
                ),
                "out_keys",
            )
            and (
                self._wrapped_policy_uncompiled
                if has_meta_params
                else self._wrapped_policy
            ).out_keys
        ):
            self._policy_output_keys = list(
                (
                    self._wrapped_policy_uncompiled
                    if has_meta_params
                    else self._wrapped_policy
                ).out_keys
            )
        elif has_meta_params:
            # Policy has meta params and no spec/out_keys - defer initialization
            # Mark that we need to initialize later when weights are loaded
            self._policy_output_keys = set()
            if make_rollout:
                # We'll populate keys on first actual rollout after weights are loaded
                self._final_rollout_needs_init = True
        else:
            if make_rollout:
                # otherwise, we perform a small number of steps with the policy to
                # determine the relevant keys with which to pre-populate _final_rollout.
                # This is the safest thing to do if the spec has None fields or if there is
                # no spec at all.
                # See #505 for additional context.
                self._final_rollout.update(self._carrier.copy())
            with torch.no_grad():
                policy_input = self._carrier.copy()
                if self.policy_device:
                    policy_input = policy_input.to(self.policy_device)
                # we cast to policy device, we'll deal with the device later
                policy_input_copy = policy_input.copy()
                policy_input_clone = (
                    policy_input.clone()
                )  # to test if values have changed in-place
                if self.compiled_policy:
                    cudagraph_mark_step_begin()
                elif self.cudagraphed_policy:
                    try:
                        cudagraph_mark_step_begin()
                    except NotImplementedError:
                        pass
                with self._weight_update_lock:
                    policy_output = self._wrapped_policy(policy_input)

                # check that we don't have exclusive keys, because they don't appear in keys
                def check_exclusive(val):
                    if (
                        isinstance(val, LazyStackedTensorDict)
                        and val._has_exclusive_keys
                    ):
                        raise RuntimeError(
                            "LazyStackedTensorDict with exclusive keys are not permitted in collectors. "
                            "Consider using a placeholder for missing keys."
                        )

                policy_output._fast_apply(
                    check_exclusive, call_on_nested=True, filter_empty=True
                )

                # Use apply, because it works well with lazy stacks
                # Edge-case of this approach: the policy may change the values in-place and only by a tiny bit
                # or occasionally. In these cases, the keys will be missed (we can't detect if the policy has
                # changed them here).
                # This will cause a failure to update entries when policy and env device mismatch and
                # casting is necessary.
                def filter_policy(name, value_output, value_input, value_input_clone):
                    if (value_input is None) or (
                        (value_output is not value_input)
                        and (
                            value_output.device != value_input_clone.device
                            or ~torch.isclose(value_output, value_input_clone).any()
                        )
                    ):
                        return value_output

                filtered_policy_output = policy_output.apply(
                    filter_policy,
                    policy_input_copy,
                    policy_input_clone,
                    default=None,
                    filter_empty=True,
                    named=True,
                )
                self._policy_output_keys = list(
                    self._policy_output_keys.union(
                        set(filtered_policy_output.keys(True, True))
                    )
                )
                if make_rollout:
                    self._final_rollout.update(
                        policy_output.select(*self._policy_output_keys)
                    )
                del filtered_policy_output, policy_output, policy_input

        _env_output_keys = []
        for spec in ["full_observation_spec", "full_done_spec", "full_reward_spec"]:
            _env_output_keys += list(self.env.output_spec[spec].keys(True, True))
        self._env_output_keys = _env_output_keys
        if make_rollout:
            self._final_rollout = (
                self._final_rollout.unsqueeze(-1)
                .expand(*self.env.batch_size, self.frames_per_batch)
                .clone()
                .zero_()
            )

            if self.track_traj_ids:
                # in addition to outputs of the policy, we add traj_ids to
                # _final_rollout which will be collected during rollout
                self._final_rollout.set(
                    ("collector", "traj_ids"),
                    self._carrier["collector", "traj_ids"].new_zeros(
                        self._final_rollout.batch_size
                    ),
                )
            self._final_rollout.refine_names(..., "time")

    def _set_truncated_keys(self):
        self._truncated_keys = []
        if self.set_truncated:
            if not any(_ends_with(key, "truncated") for key in self.env.done_keys):
                raise RuntimeError(
                    "set_truncated was set to True but no truncated key could be found "
                    "in the environment. Make sure the truncated keys are properly set using "
                    "`env.add_truncated_keys()` before passing the env to the collector."
                )
            self._truncated_keys = [
                key for key in self.env.done_keys if _ends_with(key, "truncated")
            ]

    @classmethod
    def _get_devices(
        cls,
        *,
        storing_device: torch.device,
        policy_device: torch.device,
        env_device: torch.device,
        device: torch.device,
    ):
        resolved = _resolve_device_config(
            device=device,
            policy_device=policy_device,
            env_device=env_device,
            storing_device=storing_device,
            collector_defaults=True,
        )
        return resolved.storing_device, resolved.policy_device, resolved.env_device

    # for RPC
    def next(self):
        return super().next()

    # for RPC
    @_maybe_record_function_decorator("Collector.update_policy_weights_")
    def update_policy_weights_(
        self,
        policy_or_weights: TensorDictBase | TensorDictModuleBase | dict | None = None,
        *,
        worker_ids: int | list[int] | torch.device | list[torch.device] | None = None,
        **kwargs,
    ) -> None:
        if "policy_weights" in kwargs:
            warnings.warn(
                "`policy_weights` is deprecated. Use `policy_or_weights` instead.",
                DeprecationWarning,
            )
            policy_or_weights = kwargs.pop("policy_weights")

        super().update_policy_weights_(
            policy_or_weights=policy_or_weights, worker_ids=worker_ids, **kwargs
        )
        if kwargs.get("model_id") not in (None, "policy"):
            return
        mark_weight_update(getattr(self, "_policy_w_state_dict", None))

        # Bump the local PolicyVersion transform (if track_policy_version is on).
        # This is the canonical bump point for the leaf collector — it covers:
        #   - User calls collector.update_policy_weights_() on a single-process
        #     Collector.
        #   - The receiver-side WeightSyncScheme cascade in a multi-process
        #     worker (which calls inner_collector.update_policy_weights_()
        #     after applying weights). MultiCollector does not inherit from
        #     Collector, so its update_policy_weights_ does NOT bump here.
        self.increment_version()

    def _maybe_fallback_update(
        self,
        policy_or_weights: TensorDictBase | TensorDictModuleBase | dict | None = None,
        *,
        model_id: str | None = None,
    ) -> None:
        """Copy weights from original policy to internal policy when no scheme configured.

        A ``model_id`` other than ``"policy"`` names another module of the
        collector by its attribute path (for instance
        ``"postproc.adv_module"``), whose parameters are overwritten in place
        with ``policy_or_weights``.
        """
        if model_id is not None and model_id != "policy":
            self._update_local_model(model_id, policy_or_weights)
            return

        # Get source weights - either from argument or from original policy
        if policy_or_weights is not None:
            weights = self._extract_weights_if_needed(policy_or_weights, "policy")
        elif self._orig_policy is not None:
            weights = TensorDict.from_module(self._orig_policy)
        else:
            raise RuntimeError(
                "Collector cannot update policy weights without explicit weights "
                "or an original policy module."
            )

        # Apply to internal policy
        if (
            hasattr(self, "_policy_w_state_dict")
            and self._policy_w_state_dict is not None
        ):
            TensorDict.from_module(self._policy_w_state_dict).data.update_(weights.data)
            return
        raise RuntimeError("Collector has no mutable local policy weight target.")

    def _update_local_model(
        self,
        model_id: str,
        policy_or_weights: TensorDictBase | nn.Module | dict | None,
    ) -> None:
        """Copy ``policy_or_weights`` into the module found at ``model_id``.

        A multiprocess worker reaches this when a weight sync scheme registered
        for a module other than the policy cascades its update to the worker's
        collector.
        """
        try:
            target = _resolve_model(self, model_id)
        except (AttributeError, KeyError, IndexError):
            target = None
        if not isinstance(target, nn.Module):
            raise KeyError(
                f"Collector has no local weight target for model_id={model_id!r}."
            )
        if policy_or_weights is None:
            raise RuntimeError(
                f"Collector cannot update model_id={model_id!r} without explicit "
                "weights."
            )
        strategy = WeightStrategy(extract_as="tensordict")
        if isinstance(policy_or_weights, nn.Module):
            policy_or_weights = strategy.extract_weights(policy_or_weights)
        strategy.apply_weights(target, policy_or_weights, inplace=True)
        mark_weight_update(target)

    def set_seed(self, seed: int, static_seed: bool = False) -> int:
        """Sets the seeds of the environments stored in the DataCollector.

        Args:
            seed (int): integer representing the seed to be used for the environment.
            static_seed(bool, optional): if ``True``, the seed is not incremented.
                Defaults to False

        Returns:
            Output seed. This is useful when more than one environment is contained in the DataCollector, as the
            seed will be incremented for each of these. The resulting seed is the seed of the last environment.

        Examples:
            >>> from torchrl.envs import ParallelEnv
            >>> from torchrl.envs.libs.gym import GymEnv
            >>> from tensordict.nn import TensorDictModule
            >>> from torch import nn
            >>> env_fn = lambda: GymEnv("Pendulum-v1")
            >>> env_fn_parallel = ParallelEnv(6, env_fn)
            >>> policy = TensorDictModule(nn.Linear(3, 1), in_keys=["observation"], out_keys=["action"])
            >>> collector = Collector(env_fn_parallel, policy, total_frames=300, frames_per_batch=100)
            >>> out_seed = collector.set_seed(1)  # out_seed = 6

        """
        out = self.env.set_seed(seed, static_seed=static_seed)
        return out

    def _increment_frames(self, numel):
        self._frames += numel
        completed = self._frames >= self.total_frames
        if completed:
            self.env.close()
        return completed

    def iterator(self) -> Iterator[TensorDictBase]:
        """Iterates through the DataCollector.

        Yields: TensorDictBase objects containing (chunks of) trajectories

        """
        use_cuda_streams = self.return_same_td and not self.no_cuda_sync
        if (
            use_cuda_streams
            and self.storing_device
            and self.storing_device.type == "cuda"
        ):
            stream = torch.cuda.Stream(self.storing_device, priority=-1)
            event = stream.record_event()
            streams = [stream]
            events = [event]
        elif use_cuda_streams and self.storing_device is None:
            streams = []
            events = []
            # this way of checking cuda is robust to lazy stacks with mismatching shapes
            cuda_devices = set()

            def cuda_check(tensor: torch.Tensor):
                if tensor.is_cuda:
                    cuda_devices.add(tensor.device)

            if not self._use_buffers:
                # This may be a bit dangerous as `torch.device("cuda")` may not have a precise
                # device associated, whereas `tensor.device` always has
                for spec in self.env.specs.values(True, True):
                    if spec.device is not None and spec.device.type == "cuda":
                        if ":" not in str(spec.device):
                            raise RuntimeError(
                                "A cuda spec did not have a device associated. Make sure to "
                                "pass `'cuda:device_num'` to each spec device."
                            )
                        cuda_devices.add(spec.device)
            else:
                self._final_rollout.apply(cuda_check, filter_empty=True)
            for device in cuda_devices:
                streams.append(torch.cuda.Stream(device, priority=-1))
                events.append(streams[-1].record_event())
        else:
            streams = []
            events = []

        with contextlib.ExitStack() as stack:
            for stream in streams:
                stack.enter_context(torch.cuda.stream(stream))

            while self._frames < self.total_frames:
                self._iter += 1

                tensordict_out = self.rollout()

                if tensordict_out is None:
                    # if a replay buffer is passed and self.extend_buffer=False, there is no tensordict_out
                    #  frames are updated within the rollout function
                    yield
                    continue
                self._increment_frames(tensordict_out.numel())
                with self._weight_update_lock:
                    tensordict_out = self._postproc(tensordict_out)
                if self.return_same_td:
                    # This is used with multiprocessed collectors to use the buffers
                    # stored in the tensordict.
                    if events:
                        for event in events:
                            event.record()
                            event.synchronize()
                    if self.post_collect_hook is not None:
                        self.post_collect_hook(tensordict_out)
                    yield tensordict_out
                elif self.replay_buffer is not None and not self._ignore_rb:
                    if self.post_collect_hook is not None:
                        self.post_collect_hook(tensordict_out)
                    tensordict_out = _maybe_normalize_replay_buffer_tensordict_device(
                        tensordict_out, self.replay_buffer
                    )
                    self.replay_buffer.extend(tensordict_out)
                    self._record_replay_write(tensordict_out.numel())
                    yield
                else:
                    # we must clone the values, as the tensordict is updated in-place.
                    # otherwise the following code may break:
                    # >>> for i, data in enumerate(collector):
                    # >>>      if i == 0:
                    # >>>          data0 = data
                    # >>>      elif i == 1:
                    # >>>          data1 = data
                    # >>>      else:
                    # >>>          break
                    # >>> assert data0["done"] is not data1["done"]
                    tensordict_out = tensordict_out.clone()
                    if self.post_collect_hook is not None:
                        self.post_collect_hook(tensordict_out)
                    yield tensordict_out

    def start(self):
        """Starts the collector in a separate thread for asynchronous data collection.

        The collected data is stored in the provided replay buffer. This method is useful when you want to decouple data
        collection from training, allowing your training loop to run independently of the data collection process.

        Raises:
            RuntimeError: If no replay buffer is defined during the collector's initialization.

        Example:
            >>> from torchrl.modules import RandomPolicy            >>>             >>> import time
            >>> from functools import partial
            >>>
            >>> import tqdm
            >>>
            >>> from torchrl.collectors import Collector
            >>> from torchrl.data import LazyTensorStorage, ReplayBuffer
            >>> from torchrl.envs import GymEnv, set_gym_backend
            >>> import ale_py
            >>>
            >>> # Set the gym backend to gymnasium
            >>> set_gym_backend("gymnasium").set()
            >>>
            >>> if __name__ == "__main__":
            ...     # Create a random policy for the Pong environment
            ...     env = GymEnv("ALE/Pong-v5")
            ...     policy = RandomPolicy(env.action_spec)
            ...
            ...     # Initialize a shared replay buffer
            ...     rb = ReplayBuffer(storage=LazyTensorStorage(1000), shared=True)
            ...
            ...     # Create a synchronous data collector
            ...     collector = Collector(
            ...         env,
            ...         policy=policy,
            ...         replay_buffer=rb,
            ...         frames_per_batch=256,
            ...         total_frames=-1,
            ...     )
            ...
            ...     # Progress bar to track the number of collected frames
            ...     pbar = tqdm.tqdm(total=100_000)
            ...
            ...     # Start the collector asynchronously
            ...     collector.start()
            ...
            ...     # Track the write count of the replay buffer
            ...     prec_wc = 0
            ...     while True:
            ...         wc = rb.write_count
            ...         c = wc - prec_wc
            ...         prec_wc = wc
            ...
            ...         # Update the progress bar
            ...         pbar.update(c)
            ...         pbar.set_description(f"Write Count: {rb.write_count}")
            ...
            ...         # Check the write count every 0.5 seconds
            ...         time.sleep(0.5)
            ...
            ...         # Stop when the desired number of frames is reached
            ...         if rb.write_count . 100_000:
            ...             break
            ...
            ...     # Shut down the collector
            ...     collector.async_shutdown()
        """
        if self.replay_buffer is None:
            raise RuntimeError("Replay buffer must be defined for execution.")
        if not self.is_running():
            self._stop = False
            self._thread = threading.Thread(target=self._run_iterator)
            self._thread.daemon = (
                True  # So that the thread dies when the main program exits
            )
            self._thread.start()

    def _run_iterator(self):
        for _ in self:
            if self._stop:
                return

    def is_running(self):
        return hasattr(self, "_thread") and self._thread.is_alive()

    def _should_use_random_frames(self) -> bool:
        """Determine if random frames should be used instead of the policy.

        When a replay buffer is provided, uses `replay_buffer.write_count` as the
        global step counter to support `.start()` mode where `_frames` isn't updated
        until after collection. Otherwise, uses the internal `_frames` counter.

        Returns:
            bool: True if random frames should be used, False otherwise.
        """
        if self.init_random_frames is None or self.init_random_frames <= 0:
            return False
        # Use replay_buffer.write_count when available for accurate counting in .start() mode
        if self.replay_buffer is not None:
            return self.replay_buffer.write_count < self.init_random_frames
        return self._frames < self.init_random_frames

    def async_shutdown(
        self, timeout: float | None = None, close_env: bool = True
    ) -> None:
        """Finishes processes started by ray.init() during async execution."""
        self._stop = True
        if hasattr(self, "_thread") and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self.shutdown(close_env=close_env)

    def _postproc(self, tensordict_out):
        if self.split_trajs:
            tensordict_out = split_trajectories(tensordict_out, prefix="collector")
        if self.postproc is not None:
            tensordict_out = self.postproc(tensordict_out)
        if self._exclude_private_keys:

            def is_private(key):
                if isinstance(key, str) and key.startswith("_"):
                    return True
                if isinstance(key, tuple) and any(_key.startswith("_") for _key in key):
                    return True
                return False

            excluded_keys = [
                key for key in tensordict_out.keys(True) if is_private(key)
            ]
            tensordict_out = tensordict_out.exclude(*excluded_keys, inplace=True)
        return tensordict_out

    def _update_traj_ids(self, env_output) -> None:
        # we can't use the reset keys because they're gone
        traj_sop = _aggregate_end_of_traj(
            env_output.get("next"), done_keys=self.env.done_keys
        )
        if traj_sop.any():
            device = self.storing_device

            traj_ids = self._carrier.get(("collector", "traj_ids"))
            if device is not None:
                traj_ids = traj_ids.to(device)
                traj_sop = traj_sop.to(device)
            elif traj_sop.device != traj_ids.device:
                traj_sop = traj_sop.to(traj_ids.device)

            pool = self._traj_pool
            new_traj = pool.get_traj_and_increment(
                traj_sop.sum(), device=traj_sop.device
            )
            # masked_scatter on MPS may incorrectly change the shape from [] to [1],
            # so we preserve the original shape and reshape after the operation.
            original_shape = traj_ids.shape
            traj_ids = traj_ids.masked_scatter(traj_sop, new_traj).reshape(
                original_shape
            )
            self._carrier.set(("collector", "traj_ids"), traj_ids)

    def _step_and_advance(self, carrier, env_input):
        """Separate the stored transition from the next policy input after reset."""
        transition, successor = self.env.step_and_maybe_reset(env_input)
        if transition is not carrier:
            next_data = transition.get("next")
            if self._carrier_has_no_device:
                next_data.clear_device_()
            carrier.set("next", next_data)
        if self._carrier_has_no_device:
            successor.clear_device_()
        if self.track_traj_ids:
            successor.set("collector", carrier["collector"].copy())
        return successor

    def _rollout_chunk(self, carrier, steps, random_actions, next_id):
        """Collect a fixed number of transitions and the state for the next chunk."""
        transitions = []
        for t in range(steps):
            if random_actions:
                self.env.rand_action(carrier)
            else:
                policy_input = carrier
                if self._cast_to_policy_device and self.policy_device is not None:
                    policy_input = carrier.to(self.policy_device)
                policy_output = self._wrapped_policy(policy_input)
                if policy_output is not carrier:
                    carrier.update(
                        policy_output, keys_to_update=self._policy_output_keys
                    )
            env_input = carrier
            if self._cast_to_env_device and self.env_device is not None:
                env_input = carrier.to(self.env_device)
            successor = self._step_and_advance(carrier, env_input)
            if self.track_traj_ids:
                done = _aggregate_end_of_traj(
                    carrier["next"], done_keys=self.env.done_keys
                )
                metadata = successor["collector"]
                ranks = done.reshape(-1).cumsum(0)
                ids = metadata["traj_ids"]
                metadata["traj_ids"] = torch.where(
                    done, next_id + ranks.view_as(ids) - 1, ids.to(done.device)
                ).to(ids.device)
                next_id = next_id + ranks[-1]
            if self._compact_next_keys:
                carrier = carrier.exclude(*self._compact_next_keys)
            # Policies and simulators can reuse output storage on the next step.
            # Clone each leaf so Inductor can fuse the copies into the stack.
            transitions.append(carrier.apply(torch.clone) if t + 1 < steps else carrier)
            carrier = successor
        if self._use_buffers:
            # Stack time first so MPS Inductor preserves stacked observation
            # features, then restore the collector's trailing time dimension.
            chunk = torch.stack(transitions, dim=0).movedim(0, carrier.ndim)
        else:
            # An unbuffered policy can emit different keys or shapes at each step.
            # Let TensorDict choose the batch representation after graph replay.
            chunk = transitions
        return chunk, carrier, next_id

    def _collect_compiled(self):
        transitions = []
        cursor = self._traj_pool.next_id if self.track_traj_ids else None
        with set_exploration_type(self.exploration_type):
            chunk_size = self._rollout_chunk_size
            start = 0
            while start < self.frames_per_batch:
                random_actions = self._should_use_random_frames()
                # Other producers can finish replay warm-up during an environment step.
                if random_actions and self.replay_buffer is not None:
                    steps = 1
                else:
                    steps = min(chunk_size, self.frames_per_batch - start)
                with self._weight_update_lock:
                    cudagraph_mark_step_begin()
                    chunk, carrier, next_id = self._compiled_rollout(
                        self._carrier, steps, random_actions, cursor
                    )
                # A subsequent CUDA graph replay may reuse every output address.
                self._carrier = carrier.clone()
                if cursor is not None:
                    cursor.copy_(next_id)
                if self._use_buffers:
                    # Indexed assignment also updates non-tensor leaves on the parent.
                    self._final_rollout[..., start : start + steps] = chunk
                else:
                    transitions.extend(step.clone() for step in chunk)
                self._record_stepped_frames(steps * self.n_env)
                start += steps
        if self._use_buffers:
            result = self._final_rollout
        else:
            if self.replay_buffer is not None and not self._ignore_rb:
                # Batch replay writes can stack directly into the destination storage.
                result = LazyStackedTensorDict.lazy_stack(transitions, dim=-1)
            else:
                result = TensorDict.maybe_dense_stack(transitions, dim=-1)
            if self.storing_device is not None and result.device != self.storing_device:
                result = result.to(self.storing_device)
        return self._maybe_set_truncated(result.refine_names(..., "time"))

    @torch.no_grad()
    @_maybe_record_function_decorator("Collector.rollout")
    def rollout(self) -> TensorDictBase:
        """Computes a rollout in the environment using the provided policy.

        Each call runs ``frames_per_batch`` env steps and returns (or writes
        to the replay buffer) the resulting batch.  The per-timestep flow is:

        1. **Carrier prep** — read ``self._carrier``, the persistent
           tensordict that survives across timesteps (allocated once in
           :meth:`_make_carrier`).  If ``reset_at_each_iter=True``, reset
           the env first.
        2. **Policy step** — cast the carrier to ``policy_device`` if it
           differs from ``env_device`` (then ``_sync_policy()``), invoke
           the policy, and merge its outputs back into the carrier.
        3. **Env step** — cast the carrier to ``env_device`` if needed
           (then ``_sync_env()``), call ``env.step_and_maybe_reset``, and
           write the returned ``"next"`` sub-tensordict back into the
           carrier.
        4. **Persist** — append the per-step snapshot to a list after
           casting to ``storing_device`` and ``_sync_storage()`` if needed,
           or write it directly with ``replay_buffer.add(...)`` when direct
           replay-buffer writes are enabled.
        5. **Advance** — swap the carrier for the post-reset
           ``env_next_output`` and update ``("collector", "traj_ids")`` for
           any envs that finished.

        See :ref:`ref_collectors_internals` for the full flow diagram and
        an explanation of the carrier / sync / device-cast machinery.

        Returns:
            TensorDictBase containing the computed rollout.

        """
        if self.pre_collect_hook is not None:
            self.pre_collect_hook()

        if self.reset_at_each_iter:
            self._carrier.update(self.env.reset())
            self._start_new_trajectories()

        if self._compiled_rollout is not None:
            return self._collect_compiled()

        # self._carrier.fill_(("collector", "step_count"), 0)
        if self._use_buffers and self.track_traj_ids:
            self._final_rollout.fill_(("collector", "traj_ids"), -1)
        else:
            pass
        tensordicts = []
        with set_exploration_type(self.exploration_type):
            for t in range(self.frames_per_batch):
                if self._should_use_random_frames():
                    self.env.rand_action(self._carrier)
                    if (
                        self.policy_device is not None
                        and self.policy_device != self.env_device
                    ):
                        # TODO: This may break with exclusive / ragged lazy stacks
                        self._carrier.apply(
                            lambda name, val: (
                                val.to(device=self.policy_device, non_blocking=True)
                                if name in self._policy_output_keys
                                else val
                            ),
                            out=self._carrier,
                            named=True,
                            nested_keys=True,
                        )
                else:
                    if self._cast_to_policy_device:
                        if self.policy_device is not None:
                            # This is unsafe if the carrier is in pin_memory;
                            # otherwise CUDA will be happy with non_blocking.
                            non_blocking = (
                                not self.no_cuda_sync
                                or self.policy_device.type == "cuda"
                            )
                            policy_input = self._carrier.to(
                                self.policy_device,
                                non_blocking=non_blocking,
                            )
                            if not self.no_cuda_sync:
                                self._sync_policy()
                        elif self.policy_device is None:
                            # we know the tensordict has a device otherwise we would not be here
                            # we can pass this, clear_device_ must have been called earlier
                            # policy_input = self._carrier.clear_device_()
                            policy_input = self._carrier
                    else:
                        policy_input = self._carrier
                    # we still do the assignment for security
                    if self.compiled_policy:
                        cudagraph_mark_step_begin()
                    elif self.cudagraphed_policy:
                        try:
                            cudagraph_mark_step_begin()
                        except NotImplementedError:
                            pass
                    with self._weight_update_lock, _maybe_record_function(
                        "Collector.policy"
                    ):
                        policy_output = self._wrapped_policy(policy_input)
                    if self.compiled_policy or self.cudagraphed_policy:
                        policy_output = policy_output.select(
                            *self._policy_output_keys, strict=False
                        ).clone()
                    if self._carrier is not policy_output:
                        # ad-hoc update carrier
                        self._carrier.update(
                            policy_output, keys_to_update=self._policy_output_keys
                        )

                if self._cast_to_env_device:
                    if self.env_device is not None:
                        non_blocking = (
                            not self.no_cuda_sync or self.env_device.type == "cuda"
                        )
                        env_input = self._carrier.to(
                            self.env_device, non_blocking=non_blocking
                        )
                        if not self.no_cuda_sync:
                            self._sync_env()
                    elif self.env_device is None:
                        # we know the tensordict has a device otherwise we would not be here
                        # we can pass this, clear_device_ must have been called earlier
                        # env_input = self._carrier.clear_device_()
                        env_input = self._carrier
                else:
                    env_input = self._carrier
                env_next_output = self._step_and_advance(self._carrier, env_input)

                # When compact_obs is enabled, drop the obs/state keys from
                # ("next", ...) before persisting the per-step td. The dropped
                # keys are recoverable from the root keys of the next step.
                if self._compact_next_keys:
                    carrier_for_out = self._carrier.exclude(*self._compact_next_keys)
                else:
                    carrier_for_out = self._carrier
                self._record_stepped_frames(carrier_for_out.numel())

                if (
                    self.replay_buffer is not None
                    and not self._ignore_rb
                    and not self.extend_buffer
                ):
                    self.replay_buffer.add(carrier_for_out)
                    self._record_replay_write(carrier_for_out.numel())
                    if self._increment_frames(carrier_for_out.numel()):
                        return
                else:
                    if self.storing_device is not None:
                        non_blocking = (
                            not self.no_cuda_sync or self.storing_device.type == "cuda"
                        )
                        tensordicts.append(
                            carrier_for_out.to(
                                self.storing_device, non_blocking=non_blocking
                            )
                        )
                        if not self.no_cuda_sync:
                            self._sync_storage()
                    else:
                        tensordicts.append(carrier_for_out)

                transition = self._carrier
                self._carrier = env_next_output
                if self.track_traj_ids:
                    self._update_traj_ids(transition)

                if (
                    self.interruptor is not None
                    and self.interruptor.collection_stopped()
                ):
                    if (
                        self.replay_buffer is not None
                        and not self._ignore_rb
                        and not self.extend_buffer
                    ):
                        return
                    result = self._final_rollout
                    if self._use_buffers:
                        try:
                            torch.stack(
                                tensordicts,
                                self._final_rollout.ndim - 1,
                                out=self._final_rollout[..., : t + 1],
                            )
                        except RuntimeError:
                            with self._final_rollout.unlock_():
                                torch.stack(
                                    tensordicts,
                                    self._final_rollout.ndim - 1,
                                    out=self._final_rollout[..., : t + 1],
                                )
                    elif (
                        self.replay_buffer is not None
                        and not self._ignore_rb
                        and self.extend_buffer
                    ):
                        # Use lazy stack for direct storage write optimization
                        result = LazyStackedTensorDict.lazy_stack(tensordicts, dim=-1)
                    else:
                        result = TensorDict.maybe_dense_stack(tensordicts, dim=-1)
                    break
            else:
                if self._use_buffers:
                    result = self._final_rollout
                    try:
                        result = torch.stack(
                            tensordicts,
                            self._final_rollout.ndim - 1,
                            out=self._final_rollout,
                        )

                    except RuntimeError:
                        with self._final_rollout.unlock_():
                            result = torch.stack(
                                tensordicts,
                                self._final_rollout.ndim - 1,
                                out=self._final_rollout,
                            )
                elif (
                    self.replay_buffer is not None
                    and not self._ignore_rb
                    and not self.extend_buffer
                ):
                    return
                elif (
                    self.replay_buffer is not None
                    and not self._ignore_rb
                    and self.extend_buffer
                ):
                    # Use lazy stack for direct storage write optimization.
                    # This avoids creating an intermediate contiguous copy -
                    # the storage will stack directly into its buffer.
                    result = LazyStackedTensorDict.lazy_stack(tensordicts, dim=-1)
                else:
                    result = TensorDict.maybe_dense_stack(tensordicts, dim=-1)
                    result.refine_names(..., "time")

        return self._maybe_set_truncated(result)

    def _maybe_set_truncated(self, final_rollout):
        last_step = (slice(None),) * (final_rollout.ndim - 1) + (-1,)
        for truncated_key in self._truncated_keys:
            truncated = final_rollout["next", truncated_key]
            truncated[last_step] = True
            final_rollout["next", truncated_key] = truncated
            done = final_rollout["next", _replace_last(truncated_key, "done")]
            final_rollout["next", _replace_last(truncated_key, "done")] = (
                done | truncated
            )
        return final_rollout

    @torch.no_grad()
    def fake_tensordict(self) -> TensorDictBase:
        """Return a zero-filled tensordict shaped like one batch from this collector.

        The result mirrors what ``next(iter(collector))`` would yield:

        - batch shape ``(*env.batch_size, frames_per_batch)`` with the last
          dim named ``"time"``;
        - env keys (observation / reward / done / terminated / truncated /
          ``is_init`` when an :class:`~torchrl.envs.InitTracker` is on the
          env), policy out-keys, and ``("collector", "traj_ids")`` when
          trajectory tracking is enabled;
        - ``compact_obs=True`` exclusions applied;
        - ``set_truncated=True`` last-step ``truncated``/``done`` masking
          applied;
        - ``postproc`` / ``split_trajs`` / private-key exclusion applied,
          mirroring :meth:`_postproc`.

        Intended for storage initialization and ``torch.compile`` /
        cudagraph warmup without having to step the environment first.
        """
        if getattr(self, "_final_rollout", None) is None:
            self._maybe_make_final_rollout(make_rollout=True)
        result = self._final_rollout.clone().zero_()
        result = self._maybe_set_truncated(result)
        return self._postproc(result)

    def _discards_in_flight_trajectories(self) -> bool:
        return self.reset_at_each_iter

    @torch.no_grad()
    def reset(self, index=None, **kwargs) -> None:
        """Resets the environments to a new initial state.

        The environments that are reset start new trajectories with fresh
        ``("collector", "traj_ids")``. When ``trajs_per_batch`` is in use, a
        full reset also drops in-flight episodes and
        completed-but-not-yet-yielded trajectories, so post-reset batches
        contain only post-reset data. A partial reset (``index`` given) only
        drops the in-flight episodes of the selected environments.
        """
        if index is None:
            self._flush_trajectory_assembly()
        if self.track_traj_ids:
            collector_metadata = self._carrier.get("collector").clone()
        if index is not None:
            # check that the env supports partial reset
            if prod(self.env.batch_size) == 0:
                raise RuntimeError("resetting unique env with index is not permitted.")
            for reset_key, done_keys in zip(
                self.env.reset_keys, self.env.done_keys_groups
            ):
                _reset = torch.zeros(
                    self.env.full_done_spec[done_keys[0]].shape,
                    dtype=torch.bool,
                    device=self.env.device,
                )
                _reset[index] = 1
                self._carrier.set(reset_key, _reset)
        else:
            _reset = None
            self._carrier.zero_()

        if index is None:
            env_reset = self.env.reset(**kwargs)
        else:
            env_reset = self.env.reset(self._carrier, select_reset_only=True, **kwargs)
        self._carrier.update(env_reset, inplace=True)
        if self.track_traj_ids:
            self._carrier["collector"] = collector_metadata
        replaced_ids = self._start_new_trajectories(_reset)
        if index is not None and replaced_ids is not None:
            self._drop_partial_trajectories(replaced_ids.tolist())

    def _start_new_trajectories(
        self, reset_mask: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """Assign fresh trajectory ids to the environments that were just reset.

        ``reset_mask`` is a boolean tensor whose leading dimensions match the
        environment batch size. All environments receive a new id when it is
        ``None``. Returns the ids that were replaced, or ``None`` when
        trajectory ids are not tracked.
        """
        if not self.track_traj_ids:
            return None
        traj_ids = self._carrier.get(("collector", "traj_ids"))
        if reset_mask is None:
            new_ids = self._traj_pool.get_traj_and_increment(
                traj_ids.numel(), device=traj_ids.device
            )
            self._carrier.set(("collector", "traj_ids"), new_ids.view(traj_ids.shape))
            return traj_ids.reshape(-1)
        reset_mask = reset_mask.reshape(*traj_ids.shape, -1).any(-1).to(traj_ids.device)
        num_reset = int(reset_mask.sum())
        if not num_reset:
            return traj_ids.new_empty(0)
        new_ids = self._traj_pool.get_traj_and_increment(
            num_reset, device=traj_ids.device
        )
        self._carrier.set(
            ("collector", "traj_ids"),
            traj_ids.masked_scatter(reset_mask, new_ids).reshape(traj_ids.shape),
        )
        return traj_ids[reset_mask]

    def shutdown(
        self,
        timeout: float | None = None,
        close_env: bool = True,
        raise_on_error: bool = True,
    ) -> None:
        """Shuts down all workers and/or closes the local environment.

        Args:
            timeout (float, optional): The timeout for closing pipes between workers.
                No effect for this class.
            close_env (bool, optional): Whether to close the environment. Defaults to `True`.
            raise_on_error (bool, optional): Whether to raise an error if the shutdown fails. Defaults to `True`.
        """
        try:
            if not self.closed:
                # Stop the background thread if one is running (from .start())
                # before tearing down the env it may still be using.
                self._stop = True
                if (
                    hasattr(self, "_thread")
                    and self._thread.is_alive()
                    and threading.current_thread() is not self._thread
                ):
                    self._thread.join(timeout=timeout)
                self.closed = True
                self._clear_pending_trajectory_progress()
                del self._carrier
                if self._use_buffers:
                    del self._final_rollout
                if close_env and not self.env.is_closed:
                    self.env.close(raise_if_closed=raise_on_error)
                del self.env
            return
        except Exception as e:
            if raise_on_error:
                raise e
            else:
                pass

    def __del__(self):
        try:
            self.shutdown()
        except Exception:
            # an AttributeError will typically be raised if the collector is deleted when the program ends.
            # In the future, insignificant changes to the close method may change the error type.
            # We excplicitely assume that any error raised during closure in
            # __del__ will not affect the program.
            pass

    def state_dict(self) -> OrderedDict:
        """Returns the local state_dict of the data collector (environment and policy).

        Returns:
            an ordered dictionary with fields :obj:`"policy_state_dict"` and
            `"env_state_dict"`.

        """
        from torchrl.envs.batched_envs import BatchedEnvBase

        if isinstance(self.env, TransformedEnv):
            env_state_dict = self.env.transform.state_dict()
        elif isinstance(self.env, BatchedEnvBase):
            env_state_dict = self.env.state_dict()
        else:
            env_state_dict = OrderedDict()

        if hasattr(self, "_policy_w_state_dict"):
            policy_state_dict = self._policy_w_state_dict.state_dict()
            state_dict = OrderedDict(
                policy_state_dict=policy_state_dict,
                env_state_dict=env_state_dict,
            )
        else:
            state_dict = OrderedDict(env_state_dict=env_state_dict)

        state_dict.update(
            {
                "frames": self._frames,
                "iter": self._iter,
                "collector_progress": self._progress_state_dict(),
            }
        )
        if self.track_traj_ids:
            state_dict["traj_pool"] = self._traj_pool.state_dict()
        if self.policy_version_tracker is not None:
            state_dict["policy_version"] = self.policy_version

        return state_dict

    def load_state_dict(self, state_dict: OrderedDict, **kwargs) -> None:
        """Loads a state_dict on the environment and policy.

        Args:
            state_dict (OrderedDict): ordered dictionary containing the fields
                `"policy_state_dict"` and :obj:`"env_state_dict"`.

        """
        strict = kwargs.get("strict", True)
        if strict or "env_state_dict" in state_dict:
            self.env.load_state_dict(state_dict["env_state_dict"], **kwargs)
        if strict or "policy_state_dict" in state_dict:
            if not hasattr(self, "_policy_w_state_dict"):
                raise ValueError(
                    "Underlying policy does not have state_dict to load policy_state_dict into."
                )
            self._policy_w_state_dict.load_state_dict(
                state_dict["policy_state_dict"], **kwargs
            )
            mark_weight_update(self._policy_w_state_dict)
        self._frames = state_dict["frames"]
        self._iter = state_dict["iter"]
        self._flush_trajectory_assembly()
        self._load_progress_state_dict(state_dict.get("collector_progress"))
        if self.track_traj_ids:
            traj_pool_state = state_dict.get("traj_pool")
            if traj_pool_state is not None:
                self._traj_pool.load_state_dict(traj_pool_state)
            # Runtime environment state is not generally serializable. The new
            # carrier therefore starts a fresh trajectory whose identifier must
            # be allocated after restoring the global trajectory counter.
            traj_ids = self._traj_pool.get_traj_and_increment(
                self.n_env, device=self.storing_device
            ).view(self.env.batch_size)
            self._carrier.set(("collector", "traj_ids"), traj_ids)
        policy_version = state_dict.get("policy_version")
        if policy_version is not None and self.policy_version_tracker is not None:
            self.policy_version_tracker.version = policy_version

    def __repr__(self) -> str:
        try:
            env_str = indent(f"env={self.env}", 4 * " ")
            policy_str = indent(f"policy={self._wrapped_policy}", 4 * " ")
            td_out_str = repr(getattr(self, "_final_rollout", None))
            if len(td_out_str) > 50:
                td_out_str = td_out_str[:50] + "..."
            td_out_str = indent(f"td_out={td_out_str}", 4 * " ")
            string = (
                f"{self.__class__.__name__}("
                f"\n{env_str},"
                f"\n{policy_str},"
                f"\n{td_out_str},"
                f"\nexploration={self.exploration_type})"
            )
            return string
        except Exception:
            return f"{type(self).__name__}(not_init)"

    def increment_version(self):
        """Increment the policy version."""
        if self.policy_version_tracker is not None:
            if not hasattr(self.policy_version_tracker, "increment_version"):
                raise RuntimeError(
                    "Policy version tracker is not a PolicyVersion instance. Please pass a PolicyVersion instance to the collector."
                )
            self.policy_version_tracker.increment_version()

    @property
    def policy_version(self) -> str | int | None:
        """The current policy version."""
        if not hasattr(self.policy_version_tracker, "version"):
            return None
        return self.policy_version_tracker.version

    def get_policy_version(self) -> str | int | None:
        """Get the current policy version.

        This method exists to support remote calls in Ray actors, since properties
        cannot be accessed directly through Ray's RPC mechanism.

        Returns:
            The current version number (int) or UUID (str), or None if version tracking is disabled.
        """
        return self.policy_version

    def getattr_policy(self, attr):
        """Get an attribute from the policy."""
        # send command to policy to return the attr
        return getattr(self._wrapped_policy, attr)

    def getattr_env(self, attr):
        """Get an attribute from the environment."""
        # send command to env to return the attr
        return getattr(self.env, attr)

    def getattr_rb(self, attr):
        """Get an attribute from the replay buffer."""
        # send command to rb to return the attr
        return getattr(self.replay_buffer, attr)

    def get_model(self, model_id: str):
        """Get model instance by ID (for weight sync schemes).

        Args:
            model_id: Model identifier (e.g., "policy", "value_net")

        Returns:
            The model instance

        Raises:
            ValueError: If model_id is not recognized
        """
        if model_id == "policy":
            # Return the unwrapped policy instance for weight synchronization
            # The unwrapped policy has the same parameter structure as what's
            # extracted in the main process, avoiding key mismatches when
            # the policy is auto-wrapped (e.g., WrappablePolicy -> TensorDictModule)
            if hasattr(self, "policy") and self.policy is not None:
                return self.policy
            else:
                raise ValueError(f"No policy found for model_id '{model_id}'")
        else:
            return _resolve_model(self, model_id)

    def _receive_weights_scheme(self, model_version: int | None = None):
        return super()._receive_weights_scheme(model_version=model_version)
