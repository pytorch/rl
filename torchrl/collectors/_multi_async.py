from __future__ import annotations

import time
import warnings
from collections import defaultdict, OrderedDict
from collections.abc import Iterator, Sequence
from copy import deepcopy
from queue import Empty

import torch
from tensordict import (
    LazyStackedTensorDict,
    NonTensorData,
    NonTensorStack,
    TensorDict,
    TensorDictBase,
)
from tensordict.nn import TensorDictModuleBase
from torchrl._utils import (
    _check_for_faulty_process,
    _maybe_record_function_decorator,
    accept_remote_rref_udf_invocation,
    logger as torchrl_logger,
)
from torchrl.collectors._constants import _MAX_IDLE_COUNT, _TIMEOUT
from torchrl.collectors._multi_base import MultiCollector
from torchrl.collectors.utils import split_trajectories


def _pack_batch(batch):
    """Represent a queued rollout using only checkpointable tensors and metadata."""
    if isinstance(batch, LazyStackedTensorDict):
        return {
            "parts": [_pack_batch(part) for part in batch.tensordicts],
            "dim": batch.stack_dim,
            "name": batch.names[batch.stack_dim],
            "non_tensor_stack": isinstance(batch, NonTensorStack),
        }
    if isinstance(batch, NonTensorData):
        return {
            "data": deepcopy(batch.data),
            "size": batch.batch_size,
            "device": batch.device,
        }
    if isinstance(batch, TensorDictBase):
        return {
            "items": {key: _pack_batch(value) for key, value in batch.items()},
            "size": batch.batch_size,
            "device": batch.device,
            "names": batch.names,
        }
    return batch.detach().clone() if isinstance(batch, torch.Tensor) else batch


def _unpack_batch(state, storing_device):
    if not isinstance(state, dict):
        return state.clone() if isinstance(state, torch.Tensor) else state
    if "parts" in state:
        cls = NonTensorStack if state["non_tensor_stack"] else LazyStackedTensorDict
        return cls(
            *(_unpack_batch(part, storing_device) for part in state["parts"]),
            stack_dim=state["dim"],
            stack_dim_name=state["name"],
        )
    device = storing_device if storing_device is not None else state["device"]
    if "data" in state:
        return NonTensorData(
            deepcopy(state["data"]), batch_size=state["size"], device=device
        )
    return TensorDict(
        {
            key: _unpack_batch(value, storing_device)
            for key, value in state["items"].items()
        },
        batch_size=state["size"],
        device=device,
        names=state["names"],
    )


@accept_remote_rref_udf_invocation
class MultiAsyncCollector(MultiCollector):
    """Runs a given number of DataCollectors on separate processes asynchronously.

    .. note::
        Prefer ``Collector(num_collectors=N, sync=False)`` for construction in
        new code. This class is the concrete asynchronous result.

    .. aafig::


            +----------------------------------------------------------------------+
            |           "MultiConcurrentCollector"                |                |
            |~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~|                |
            |  "Collector 1"  |  "Collector 2"  |  "Collector 3"  |     "Main"     |
            |~~~~~~~~~~~~~~~~~|~~~~~~~~~~~~~~~~~|~~~~~~~~~~~~~~~~~|~~~~~~~~~~~~~~~~|
            | "env1" | "env2" | "env3" | "env4" | "env5" | "env6" |                |
            |~~~~~~~~|~~~~~~~~|~~~~~~~~|~~~~~~~~|~~~~~~~~|~~~~~~~~|~~~~~~~~~~~~~~~~|
            |"reset" |"reset" |"reset" |"reset" |"reset" |"reset" |                |
            |        |        |        |        |        |        |                |
            |       "actor"   |        |        |       "actor"   |                |
            |                 |        |        |                 |                |
            | "step" | "step" |       "actor"   |                 |                |
            |        |        |                 |                 |                |
            |        |        |                 | "step" | "step" |                |
            |        |        |                 |        |        |                |
            |       "actor    | "step" | "step" |       "actor"   |                |
            |                 |        |        |                 |                |
            | "yield batch 1" |       "actor"   |                 |"collect, train"|
            |                 |                 |                 |                |
            | "step" | "step" |                 | "yield batch 2" |"collect, train"|
            |        |        |                 |                 |                |
            |        |        | "yield batch 3" |                 |"collect, train"|
            |        |        |                 |                 |                |
            +----------------------------------------------------------------------+

    Environment types can be identical or different.

    The collection keeps on occurring on all processes even between the time
    the batch of rollouts is collected and the next call to the iterator.
    This class can be safely used with offline RL sota-implementations.

    .. note:: Python requires multiprocessed code to be instantiated within a main guard:

            >>> from torchrl.collectors import MultiAsyncCollector
            >>> if __name__ == "__main__":
            ...     # Create your collector here

        See https://docs.python.org/3/library/multiprocessing.html for more info.

    Examples:
        >>> from torchrl.envs.libs.gym import GymEnv
        >>> from tensordict.nn import TensorDictModule
        >>> from torch import nn
        >>> from torchrl.collectors import MultiAsyncCollector
        >>> if __name__ == "__main__":
        ...     env_maker = lambda: GymEnv("Pendulum-v1", device="cpu")
        ...     policy = TensorDictModule(nn.Linear(3, 1), in_keys=["observation"], out_keys=["action"])
        ...     collector = MultiAsyncCollector(
        ...         create_env_fn=[env_maker, env_maker],
        ...         policy=policy,
        ...         total_frames=2000,
        ...         max_frames_per_traj=50,
        ...         frames_per_batch=200,
        ...         init_random_frames=-1,
        ...         reset_at_each_iter=False,
        ...         device="cpu",
        ...         storing_device="cpu",
        ...         cat_results="stack",
        ...     )
        ...     for i, data in enumerate(collector):
        ...         if i == 2:
        ...             print(data)
        ...             break
        ...     collector.shutdown()
        ...     del collector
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

    """

    __doc__ += MultiCollector.__doc__

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.out_tensordicts = defaultdict(lambda: None)
        self._requested_workers: set[int] = set()
        self._pending_batches: OrderedDict[int, TensorDictBase | None] = OrderedDict()
        self.running = False

        self._postproc_per_device = {}
        if self.postproc is not None and self.replay_buffer is None:
            postproc = self.postproc
            for _device in self.storing_device:
                if _device not in self._postproc_per_device:
                    if hasattr(postproc, "to"):
                        postproc = deepcopy(postproc).to(_device)
                    self._postproc_per_device[_device] = postproc

    # for RPC
    def next(self):
        return super().next()

    # for RPC
    def shutdown(
        self,
        timeout: float | None = None,
        close_env: bool = True,
        raise_on_error: bool = True,
    ) -> None:
        if hasattr(self, "out_tensordicts"):
            del self.out_tensordicts
        if not close_env:
            raise RuntimeError(
                f"Cannot shutdown {type(self).__name__} collector without environment being closed."
            )
        return super().shutdown(timeout=timeout, raise_on_error=raise_on_error)

    # for RPC
    def set_seed(self, seed: int, static_seed: bool = False) -> int:
        self._drain_requests()
        return super().set_seed(seed, static_seed)

    # for RPC
    def state_dict(self) -> OrderedDict:
        """Wait for requested rollouts and save them with their workers' state."""
        self._drain_requests()
        state = super().state_dict()
        state["pending_batches"] = [
            (idx, _pack_batch(batch)) for idx, batch in self._pending_batches.items()
        ]
        return state

    # for RPC
    def load_state_dict(self, state_dict: OrderedDict) -> None:
        """Restore worker state and deliver saved rollouts on subsequent iterations."""
        batches = OrderedDict(
            (idx, _unpack_batch(batch, self.storing_device[idx]))
            for idx, batch in state_dict.get("pending_batches", ())
        )
        self._drain_requests()
        super().load_state_dict(state_dict)
        self._pending_batches = batches

    # for RPC
    @_maybe_record_function_decorator("MultiAsyncCollector.update_policy_weights_")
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

    def frames_per_batch_worker(self, *, worker_idx: int | None = None) -> int:
        return self.requested_frames_per_batch

    def _get_from_queue(self, timeout=None) -> tuple[int, int, TensorDictBase | None]:
        new_data, j = self.queue_out.get(timeout=timeout)
        use_buffers = self._use_buffers
        if self.replay_buffer is not None:
            idx = new_data
        elif j == 0 or not use_buffers:
            try:
                data, idx = new_data
                self.out_tensordicts[idx] = data
                if use_buffers is None and j > 0:
                    use_buffers = self._use_buffers = False
            except TypeError:
                if use_buffers is None:
                    use_buffers = self._use_buffers = True
                    idx = new_data
                else:
                    raise
        else:
            idx = new_data
        out = self.out_tensordicts[idx]
        if self.replay_buffer is None and (j == 0 or use_buffers):
            # we clone the data to make sure that we'll be working with a fixed copy
            out = out.clone()
        return idx, j, out

    @property
    def _queue_len(self) -> int:
        # A full queue makes a worker discard its rollout and collect another.
        # Reserve one slot for every outstanding request.
        return self.num_workers

    def _request_batch(self, idx: int) -> None:
        # Workers may already have written these batches to a shared replay buffer.
        pending = len(self._requested_workers) + len(self._pending_batches)
        if self._frames + pending * self.frames_per_batch_worker() >= self.total_frames:
            return
        msg = "continue_random" if self._should_use_random_frames() else "continue"
        self.pipes[idx].send((idx, msg))
        self._requested_workers.add(idx)

    def _request_idle_workers(self) -> None:
        for idx in range(self.num_workers):
            if idx not in self._pending_batches and idx not in self._requested_workers:
                self._request_batch(idx)

    def _receive_batch(self) -> tuple[int, TensorDictBase | None]:
        _iter_start_time = time.monotonic()
        counter = 0
        while True:
            try:
                idx, _, out = self._get_from_queue(timeout=_TIMEOUT)
                self._requested_workers.remove(idx)
                return idx, out
            except (TimeoutError, Empty):
                counter += _TIMEOUT
                _check_for_faulty_process(self.procs)
                # Debug logging for queue timeout
                if counter % (10 * _TIMEOUT) == 0:  # Log every 10 timeouts
                    _elapsed = time.monotonic() - _iter_start_time
                    torchrl_logger.debug(
                        f"MultiAsyncCollector.iterator: Queue timeout, counter={counter:.1f}s, "
                        f"iter={self._iter}, frames={self._frames}, elapsed={_elapsed:.1f}s"
                    )
            if counter > (_TIMEOUT * _MAX_IDLE_COUNT):
                _elapsed = time.monotonic() - _iter_start_time
                torchrl_logger.debug(
                    f"MultiAsyncCollector.iterator: CRITICAL - Max idle exceeded, "
                    f"counter={counter:.1f}s, iter={self._iter}, frames={self._frames}, elapsed={_elapsed:.1f}s"
                )
                raise RuntimeError(
                    f"Failed to gather all collector output within {_TIMEOUT * _MAX_IDLE_COUNT} seconds. "
                    f"Increase the MAX_IDLE_COUNT environment variable to bypass this error."
                )

    def _drain_requests(self) -> None:
        # A control message can interrupt an in-flight rollout. Wait for each
        # requested batch before snapshotting the worker that produced it.
        while self._requested_workers:
            idx, out = self._receive_batch()
            self._pending_batches[idx] = out

    def iterator(self) -> Iterator[TensorDictBase]:
        if self.update_at_each_batch:
            self.update_policy_weights_()

        self.running = True
        while self._frames < self.total_frames:
            # Resume requests on iteration, after all checkpoint components
            # (including a shared replay buffer) have finished loading.
            if not self._requested_workers:
                self._request_idle_workers()
            self._iter += 1
            if self._pending_batches:
                idx, out = self._pending_batches.popitem(last=False)
            else:
                idx, out = self._receive_batch()
            _check_for_faulty_process(self.procs)
            if self.replay_buffer is None:
                worker_frames = out.numel()
                if self.split_trajs:
                    out = split_trajectories(out, prefix="collector")
            else:
                worker_frames = self.frames_per_batch_worker()
            self._frames += worker_frames
            if out is not None and self._postproc_per_device:
                out = self._postproc_per_device[out.device](out)

            # the function blocks here until the next item is asked, hence we send the message to the
            # worker to keep on working in the meantime before the yield statement
            if self.update_at_each_batch:
                self.update_policy_weights_()
            self._request_batch(idx)
            if out is not None and self._exclude_private_keys:
                excluded_keys = [key for key in out.keys() if key.startswith("_")]
                out = out.exclude(*excluded_keys)
            yield out

        # We don't want to shutdown yet, the user may want to call state_dict before
        # self._shutdown_main()
        self.running = False

    def _shutdown_main(self, *args, **kwargs) -> None:
        if hasattr(self, "out_tensordicts"):
            del self.out_tensordicts
        if hasattr(self, "_pending_batches"):
            self._pending_batches.clear()
        return super()._shutdown_main(*args, **kwargs)

    def reset(self, reset_idx: Sequence[bool] | None = None) -> None:
        self._drain_requests()
        super().reset(reset_idx)
        for idx in list(self._pending_batches):
            if reset_idx is None or reset_idx[idx]:
                del self._pending_batches[idx]
        if self.running:
            self._request_idle_workers()

    # for RPC
    def _receive_weights_scheme(self, model_version: int | None = None):
        return super()._receive_weights_scheme(model_version=model_version)

    # for RPC
    def receive_weights(self, policy_or_weights: TensorDictBase | None = None):
        return super().receive_weights(policy_or_weights)
