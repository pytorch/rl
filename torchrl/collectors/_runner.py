from __future__ import annotations

import queue
from collections.abc import Callable
from functools import partial
from multiprocessing import connection, queues
from typing import Any, Literal

import numpy as np
import torch
from tensordict import TensorDict, TensorDictBase
from torch.utils._pytree import tree_map
from torchrl import logger as torchrl_logger
from torchrl._utils import timeit, VERBOSE
from torchrl.collectors._base import BaseCollector
from torchrl.collectors._constants import (
    _MAX_IDLE_COUNT,
    _MIN_TIMEOUT,
    _TIMEOUT,
    DEFAULT_EXPLORATION_TYPE,
)
from torchrl.collectors._single import Collector
from torchrl.collectors.utils import (
    _cast,
    _make_policy_factory,
    _map_to_cpu_if_needed,
    _maybe_normalize_replay_buffer_tensordict_device,
    _TrajectoryPool,
)
from torchrl.data import ReplayBuffer
from torchrl.envs import EnvBase, EnvCreator
from torchrl.envs.utils import ExplorationType
from torchrl.weight_update import WeightSyncScheme
from torchrl.weight_update.utils import _resolve_model


def _main_async_collector(*args, **kwargs) -> None:
    """Run a collector worker and clean up expected parent-side disconnects."""
    inner_collector_ref = []
    try:
        _main_async_collector_impl(
            *args, _inner_collector_ref=inner_collector_ref, **kwargs
        )
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        # The parent owns the worker lifecycle. Its pipe disappearing, or a
        # process-group interrupt reaching the child, is a normal shutdown path.
        pass
    finally:
        if inner_collector_ref:
            try:
                inner_collector_ref[0].shutdown()
            except Exception:
                # Cleanup must not mask an exception raised by collection or
                # turn a parent-initiated shutdown into a child traceback.
                pass


# Commands that only read the worker's state. A rollout collected while one of
# them was waiting in the pipe is still valid and must not be discarded.
_READ_ONLY_COMMANDS = frozenset(
    ("state_dict", "getattr_policy", "getattr_env", "get_distant_attr")
)


def _answer_read_only_command(
    msg: str,
    data_in: Any,
    inner_collector: Collector,
    pipe_child: connection.Connection,
) -> None:
    """Reply to a command from ``_READ_ONLY_COMMANDS`` through ``pipe_child``."""
    if msg == "state_dict":
        state_dict = inner_collector.state_dict()
        # Map exotic devices (MPS, NPU, etc.) to CPU for multiprocessing compatibility
        # CPU and CUDA tensors are already shareable and don't need conversion BUT we need to clone the CUDA tensors in case they were sent from main (cannot send cuda tensors back and forth)
        state_dict = tree_map(_map_to_cpu_if_needed, state_dict)
        state_dict = TensorDict(state_dict)
        state_dict = state_dict.clone().apply(_cast, state_dict).to_dict()
        pipe_child.send((state_dict, "state_dict"))
    elif msg in ("getattr_policy", "getattr_env"):
        target = (
            inner_collector.policy if msg == "getattr_policy" else inner_collector.env
        )
        try:
            result = getattr(target, data_in)
        except AttributeError as err:
            result = err
        pipe_child.send((result, msg))
    elif msg == "get_distant_attr":
        try:
            result = inner_collector.get_distant_attr(data_in)
        except Exception as err:
            result = err
        pipe_child.send((result, msg))
    else:
        raise ValueError(f"{msg!r} is not a read-only command.")


def _answer_read_only_commands(
    pipe_child: connection.Connection, inner_collector: Collector
) -> tuple[Any, str] | None:
    """Answer the read-only commands sent by main while a rollout was collected.

    Returns the first other command received, as ``(data_in, msg)``, or ``None``
    if the pipe holds no other command and the rollout can be sent.
    """
    while pipe_child.poll(_MIN_TIMEOUT):
        data_in, msg = pipe_child.recv()
        if msg not in _READ_ONLY_COMMANDS:
            return data_in, msg
        _answer_read_only_command(msg, data_in, inner_collector, pipe_child)
    return None


def _main_async_collector_impl(
    pipe_child: connection.Connection,
    queue_out: queues.Queue,
    create_env_fn: EnvBase | EnvCreator | Callable[[], EnvBase],  # noqa: F821
    create_env_kwargs: dict[str, Any],
    policy: Callable[[TensorDictBase], TensorDictBase],
    max_frames_per_traj: int,
    frames_per_batch: int,
    reset_at_each_iter: bool,
    storing_device: torch.device | str | int | None,
    env_device: torch.device | str | int | None,
    policy_device: torch.device | str | int | None,
    idx: int = 0,
    exploration_type: ExplorationType = DEFAULT_EXPLORATION_TYPE,
    reset_when_done: bool = True,
    verbose: bool = VERBOSE,
    interruptor=None,
    set_truncated: bool = False,
    use_buffers: bool | None = None,
    replay_buffer: ReplayBuffer | None = None,
    extend_buffer: bool = True,
    traj_pool: _TrajectoryPool = None,
    trust_policy: bool = False,
    compile_policy: bool = False,
    cudagraph_policy: bool = False,
    no_cuda_sync: bool = False,
    policy_factory: Callable | None = None,
    collector_class: type | Callable[[], BaseCollector] | None = None,
    postproc: Callable[[TensorDictBase], TensorDictBase] | None = None,
    weight_sync_schemes: dict[str, WeightSyncScheme] | None = None,
    worker_idx: int | None = None,
    init_random_frames: int | None = None,
    trajs_per_batch: int | None = None,
    trajs_per_write: int | None = None,
    replay_write_mode: Literal["rollout", "trajectory"] | None = None,
    init_fn: Callable[[], None] | None = None,
    auto_register_policy_transforms: bool | None = None,
    track_policy_version: bool = False,
    pre_collect_hook: Callable[[], None] | None = None,
    post_collect_hook: Callable[[TensorDictBase], None] | None = None,
    compact_obs: bool = False,
    _inner_collector_ref: list[BaseCollector] | None = None,
    collector_progress=None,
) -> None:
    # Process-level initialisation hook (e.g. Isaac Lab ``AppLauncher``).
    # Runs before any CUDA/torchrl work in the child process.
    if init_fn is not None:
        init_fn()

    if collector_class is None:
        collector_class = Collector
    # init variables that will be cleared when closing
    collected_tensordict = data = next_data = data_in = inner_collector = dc_iter = None

    # Make a policy-factory out of the policy
    policy_factory = partial(
        _make_policy_factory,
        policy=policy,
        policy_factory=policy_factory,
        weight_sync_scheme=(
            weight_sync_schemes.get("policy") if weight_sync_schemes else None
        ),
        worker_idx=worker_idx,
        pipe=pipe_child,
    )
    policy = None
    # Store the original init_random_frames for run_free mode logic
    original_init_random_frames = (
        init_random_frames if init_random_frames is not None else 0
    )
    try:
        # In trajectory mode, _iter_by_trajectories() handles replay writes.
        # Set _ignore_rb=False so the inner collector detects the buffer.
        trajectory_writes = replay_write_mode == "trajectory" or (
            replay_write_mode is None and trajs_per_batch is not None
        )
        collector_class._ignore_rb = extend_buffer if not trajectory_writes else False
        runner_handles_replay_buffer = replay_buffer is not None and bool(
            collector_class._ignore_rb
        )
        replay_write_kwargs = (
            {"replay_write_mode": replay_write_mode}
            if replay_write_mode is not None
            else {}
        )
        inner_collector = collector_class(
            create_env_fn,
            create_env_kwargs=create_env_kwargs,
            policy=policy,
            policy_factory=policy_factory,
            total_frames=-1,
            max_frames_per_traj=max_frames_per_traj,
            frames_per_batch=frames_per_batch,
            reset_at_each_iter=reset_at_each_iter,
            postproc=postproc,
            split_trajs=False,
            storing_device=storing_device,
            policy_device=policy_device,
            env_device=env_device,
            exploration_type=exploration_type,
            reset_when_done=reset_when_done,
            # The runner consumes this rollout immediately and writes it to the
            # replay buffer before asking the collector for another one. There
            # is no need to clone a rollout solely to protect it from reuse.
            return_same_td=replay_buffer is None or runner_handles_replay_buffer,
            interruptor=interruptor,
            set_truncated=set_truncated,
            use_buffers=use_buffers,
            replay_buffer=replay_buffer,
            extend_buffer=extend_buffer,
            traj_pool=traj_pool,
            trust_policy=trust_policy,
            compile_policy=compile_policy,
            cudagraph_policy=cudagraph_policy,
            no_cuda_sync=no_cuda_sync,
            # We don't pass the weight sync scheme as only the sender has the weight sync scheme within.
            # weight_sync_schemes=weight_sync_schemes,
            worker_idx=worker_idx,
            # init_random_frames is passed; inner collector will use _should_use_random_frames()
            # which checks replay_buffer.write_count when replay_buffer is provided
            init_random_frames=init_random_frames,
            trajs_per_batch=trajs_per_batch,
            trajs_per_write=trajs_per_write,
            auto_register_policy_transforms=auto_register_policy_transforms,
            track_policy_version=track_policy_version,
            pre_collect_hook=pre_collect_hook,
            post_collect_hook=post_collect_hook,
            compact_obs=compact_obs,
            _collector_progress=collector_progress,
            **replay_write_kwargs,
        )
        if _inner_collector_ref is not None:
            _inner_collector_ref.append(inner_collector)
        # Set up weight receivers for worker process using the standard register_scheme_receiver API.
        # This properly initializes the schemes on the receiver side and stores them in _receiver_schemes.
        if weight_sync_schemes:
            inner_collector.register_scheme_receiver(weight_sync_schemes)
            # Fix stale model reference: init_on_receiver was called in _make_policy_factory
            # with the original policy object, but _get_policy_and_device may have deepcopied
            # the policy to a new device. Update the scheme's model ref to the actual policy
            # used by the collector, otherwise weight updates go to the wrong (unused) object.
            for model_id, scheme in weight_sync_schemes.items():
                actual_model = _resolve_model(inner_collector, model_id)
                _scheme_model = scheme.model
                if actual_model is not None and _scheme_model is not actual_model:
                    scheme.model = actual_model

        use_buffers = inner_collector._use_buffers
        if verbose:
            torchrl_logger.debug("Sync data collector created")

        dc_iter = iter(inner_collector)
        j = 0
        pipe_child.send("instantiated")
    except Exception as e:
        # Send error information to main process
        # We send a dict with the exception info so we can recreate it in the main process
        import traceback

        error_info = {
            "error": True,
            "exception_type": type(e).__name__,
            "exception_module": type(e).__module__,
            "exception_msg": str(e),
            "traceback": traceback.format_exc(),
        }
        try:
            pipe_child.send(error_info)
        except Exception:
            # If pipe is broken, nothing we can do
            pass
        return

    has_timed_out = False
    counter = 0
    run_free = False
    # A command received while a rollout was being collected, processed first.
    pending_command = None
    while True:
        _timeout = _TIMEOUT if not has_timed_out else 1e-3
        if pending_command is not None:
            counter = 0
            data_in, msg = pending_command
            pending_command = None
        elif not run_free and pipe_child.poll(_timeout):
            counter = 0
            try:
                data_in, msg = pipe_child.recv()
                if verbose:
                    torchrl_logger.debug(f"mp worker {idx} received {msg}")
            except EOFError:
                raise
        elif not run_free:
            if verbose:
                torchrl_logger.debug(f"poll failed, j={j}, worker={idx}")
            # default is "continue" (after first iteration)
            # this is expected to happen if queue_out reached the timeout, but no new msg was waiting in the pipe
            # in that case, the main process probably expects the worker to continue collect data
            if has_timed_out:
                counter = 0
                # has_timed_out is True if the process failed to send data, which will
                # typically occur if main has taken another batch (i.e. the queue is Full).
                # In this case, msg is the previous msg sent by main, which will typically be "continue"
                # If it's not the case, it is not expected that has_timed_out is True.
                if msg not in ("continue", "continue_random"):
                    raise RuntimeError(f"Unexpected message after time out: msg={msg}")
            else:
                # if has_timed_out is False, then the time out does not come from the fact that the queue is Full.
                # this means that our process has been waiting for a command from main in vain, while main was not
                # receiving data.
                # This will occur if main is busy doing something else (e.g. computing loss etc).

                counter += _timeout
                if verbose:
                    torchrl_logger.debug(f"mp worker {idx} has counter {counter}")
                if counter >= (_MAX_IDLE_COUNT * _TIMEOUT):
                    raise RuntimeError(
                        f"This process waited for {counter} seconds "
                        f"without receiving a command from main. Consider increasing the maximum idle count "
                        f"if this is expected via the environment variable MAX_IDLE_COUNT "
                        f"(current value is {_MAX_IDLE_COUNT})."
                        f"\nIf this occurs at the end of a function or program, it means that your collector has not been "
                        f"collected, consider calling `collector.shutdown()` before ending the program."
                    )
                continue
        else:
            # placeholder, will be checked after
            msg = "continue"
        if msg == "run_free":
            run_free = True
            msg = "continue"
        if run_free:
            # Capture shutdown / update / seed signal, but continue should not be expected
            if pipe_child.poll(1e-4):
                data_in, msg = pipe_child.recv()
                if msg == "continue":
                    # Switch back to run_free = False
                    run_free = False
                if msg == "pause":
                    queue_out.put((idx, "paused"), timeout=_TIMEOUT)
                    while True:
                        while not pipe_child.poll(1e-2):
                            continue
                        data_in, msg = pipe_child.recv()
                        if msg == "restart":
                            break
                        if msg == "cascade_execute":
                            attr_path, args, kwargs = data_in
                            try:
                                result = inner_collector.cascade_execute(
                                    attr_path, *args, **kwargs
                                )
                                pipe_child.send((result, "cascade_execute"))
                            except Exception as err:
                                pipe_child.send((err, "cascade_execute"))
                            continue
                        if msg == "get_distant_attr":
                            try:
                                result = inner_collector.get_distant_attr(data_in)
                                pipe_child.send((result, "get_distant_attr"))
                            except Exception as err:
                                pipe_child.send((err, "get_distant_attr"))
                            continue
                        raise RuntimeError(
                            "Expected a paused-worker control message or "
                            f"msg='restart', got {msg=}."
                        )
                    msg = "continue"
            else:
                data_in = None
                # In run_free mode, determine msg based on replay_buffer.write_count for random frames
                if (
                    replay_buffer is not None
                    and original_init_random_frames > 0
                    and replay_buffer.write_count < original_init_random_frames
                ):
                    msg = "continue_random"
                else:
                    msg = "continue"
        # Note: Weight updates are handled by background threads in weight sync schemes.
        # The scheme's background receiver thread listens for "receive" instructions.

        if msg == "update":
            # Legacy - weight updater
            with timeit(f"worker/{idx}/update") as update_timer:
                torchrl_logger.debug(
                    f"mp worker {idx}: Received weight update request..."
                )
                inner_collector.update_policy_weights_(policy_weights=data_in)
                torchrl_logger.debug(
                    f"mp worker {idx}: Weight update completed in {update_timer.elapsed():.3f}s"
                )
            pipe_child.send((j, "updated"))
            has_timed_out = False
            continue

        # Note: Weight updates are now handled by background threads in the weight sync schemes.
        # The scheme's background receiver thread listens for "receive" instructions and
        # applies weights automatically. No explicit message handling needed here.

        if msg in ("continue", "continue_random"):
            # When in run_free mode with a replay_buffer, the inner collector uses
            # _should_use_random_frames() which checks replay_buffer.write_count.
            # So we don't override init_random_frames. Otherwise, we use the message
            # to control whether random frames are used.
            if not run_free or replay_buffer is None:
                if msg == "continue_random":
                    inner_collector.init_random_frames = float("inf")
                else:
                    inner_collector.init_random_frames = -1

            # Debug logging for rollout timing
            with timeit(f"worker/{idx}/rollout") as rollout_timer:
                torchrl_logger.debug(f"mp worker {idx}: Starting rollout (j={j})...")
                next_data = next(dc_iter)
                torchrl_logger.debug(
                    f"mp worker {idx}: Rollout completed in {rollout_timer.elapsed():.3f}s, "
                    f"frames={next_data.numel() if hasattr(next_data, 'numel') else 'N/A'}"
                )

            if run_free:
                if pipe_child.poll(_MIN_TIMEOUT):
                    # main sent a message while the rollout was collected: skip the
                    # rollout and read the message at the top of the loop.
                    continue
            else:
                # Main may have sent commands while the rollout was collected.
                # Read-only ones (e.g. a state_dict for a checkpoint) are answered
                # and the rollout is kept: main still waits for it, and discarding
                # it would leave both processes waiting for each other.
                pending_command = _answer_read_only_commands(
                    pipe_child, inner_collector
                )
                if pending_command is not None:
                    # Any other command is processed first and the rollout is
                    # skipped. This is faster than sending a rollout to the queue
                    # until timeout when it's never going to be received.
                    continue

            if replay_buffer is not None:
                if extend_buffer and next_data is not None:
                    next_data.names = None
                    next_data = _maybe_normalize_replay_buffer_tensordict_device(
                        next_data, replay_buffer
                    )
                    replay_buffer.extend(next_data)
                    inner_collector._record_replay_write(next_data.numel())

                if run_free:
                    continue

                try:
                    queue_out.put((idx, j), timeout=_TIMEOUT)
                    if verbose:
                        torchrl_logger.debug(f"mp worker {idx} successfully sent data")
                    j += 1
                    has_timed_out = False
                    continue
                except queue.Full:
                    has_timed_out = True
                    continue

            if j == 0 or not use_buffers:
                collected_tensordict = next_data
                if (
                    storing_device is not None
                    and collected_tensordict.device != storing_device
                ):
                    raise RuntimeError(
                        f"expected device to be {storing_device} but got {collected_tensordict.device}"
                    )
                if use_buffers:
                    # If policy and env are on cpu, we put in shared mem,
                    # if policy is on cuda and env on cuda, we are fine with this
                    # If policy is on cuda and env on cpu (or opposite) we put tensors that
                    # are on cpu in shared mem.
                    MPS_ERROR = (
                        "tensors on mps device cannot be put in shared memory. Make sure "
                        "the shared device (aka storing_device) is set to CPU."
                    )
                    if collected_tensordict.device is not None:
                        # placeholder in case we need different behaviors
                        if collected_tensordict.device.type in ("cpu",):
                            collected_tensordict.share_memory_()
                        elif collected_tensordict.device.type in ("mps",):
                            raise RuntimeError(MPS_ERROR)
                        elif collected_tensordict.device.type == "cuda":
                            collected_tensordict.share_memory_()
                        else:
                            raise NotImplementedError(
                                f"Device {collected_tensordict.device} is not supported in multi-collectors yet."
                            )
                    else:
                        # make sure each cpu tensor is shared - assuming non-cpu devices are shared
                        def cast_tensor(x, MPS_ERROR=MPS_ERROR):
                            if x.device.type in ("cpu",):
                                x.share_memory_()
                            if x.device.type in ("mps",):
                                raise RuntimeError(MPS_ERROR)

                        collected_tensordict.apply(cast_tensor, filter_empty=True)
                data = (collected_tensordict, idx)
            else:
                if next_data is not collected_tensordict:
                    raise RuntimeError(
                        "Collector should return the same tensordict modified in-place."
                    )
                data = idx  # flag the worker that has sent its data
            try:
                queue_out.put((data, j), timeout=_TIMEOUT)
                if verbose:
                    torchrl_logger.debug(f"mp worker {idx} successfully sent data")
                j += 1
                has_timed_out = False
                continue
            except queue.Full:
                if verbose:
                    torchrl_logger.debug(f"mp worker {idx} has timed out")
                has_timed_out = True
                continue

        if msg == "seed":
            data_in, static_seed = data_in
            new_seed = inner_collector.set_seed(data_in, static_seed=static_seed)
            torch.manual_seed(data_in)
            np.random.seed(data_in)
            pipe_child.send((new_seed, "seeded"))
            has_timed_out = False
            continue

        elif msg == "reset":
            inner_collector.reset()
            pipe_child.send((j, "reset"))
            continue

        elif msg in _READ_ONLY_COMMANDS:
            _answer_read_only_command(msg, data_in, inner_collector, pipe_child)
            has_timed_out = False
            continue

        elif msg == "load_state_dict":
            state_dict = data_in
            inner_collector.load_state_dict(state_dict)
            del state_dict
            pipe_child.send((j, "loaded"))
            has_timed_out = False
            continue

        elif msg == "cascade_execute":
            attr_path, args, kwargs = data_in
            try:
                result = inner_collector.cascade_execute(attr_path, *args, **kwargs)
                pipe_child.send((result, "cascade_execute"))
            except Exception as e:
                pipe_child.send((e, "cascade_execute"))
            has_timed_out = False
            continue

        elif msg == "setattr":
            attr_name, value = data_in
            try:
                setattr(inner_collector, attr_name, value)
                pipe_child.send((None, "setattr"))
            except Exception as e:
                pipe_child.send((e, "setattr"))
            has_timed_out = False
            continue

        elif msg == "close":
            # Stop any active profiler hook installed via collector.enable_profile()
            hook = getattr(inner_collector, "_post_collect_hook", None)
            if hook is not None:
                stop = getattr(hook, "stop", None)
                if callable(stop):
                    stop()
            del collected_tensordict, data, next_data, data_in
            inner_collector.shutdown()
            if _inner_collector_ref is not None:
                _inner_collector_ref.clear()
            del inner_collector, dc_iter
            pipe_child.send("closed")
            if verbose:
                torchrl_logger.debug(f"collector {idx} closed")
            break

        else:
            raise Exception(f"Unrecognized message {msg}")
