# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Async vLLM engine implementation for efficient batching and inference.

This module provides an async vLLM engine that leverages native vLLM batching
for better performance and memory efficiency compared to the explicit batching
approach used in the legacy vLLM backend.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import random
import time
import uuid
from collections.abc import Iterator, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from typing import Any, Literal, TYPE_CHECKING

import torch

from torchrl._utils import _STR_DTYPE_TO_DTYPE, implement_for, logger as torchrl_logger

# Import RLvLLMEngine and shared utilities
from .base import RLvLLMEngine
from .vllm_plugin import FP32_OVERRIDES_ENV_VAR
from .vllm_utils import get_open_port


_has_vllm = True

if TYPE_CHECKING:
    from vllm.engine.async_llm_engine import AsyncEngineArgs
    from vllm.engine.request import RequestOutput
    from vllm.engine.sampling_params import SamplingParams

TIMEOUT_SECONDS = os.getenv("TORCHRL_VLLM_TIMEOUT_SECONDS", 300)

try:
    import vllm

    _has_vllm = True
except ImportError:
    vllm = None
    _has_vllm = False


if _has_vllm:

    @implement_for("vllm", None, "0.18.0")
    def _compilation_config(level: int) -> dict:
        return {"level": level}

    @implement_for("vllm", "0.18.0")
    def _compilation_config(level: int) -> dict:  # noqa: F811
        return {"mode": level}

    @implement_for("vllm", None, "0.28.0")
    def _uses_weight_trainer() -> bool:
        return False

    @implement_for("vllm", "0.28.0")
    def _uses_weight_trainer() -> bool:  # noqa: F811
        return True

else:

    def _uses_weight_trainer() -> bool:
        return False

    def _compilation_config(level: int) -> dict:
        return {"mode": level}


def _get_ray():
    """Import Ray on demand to avoid global import side-effects.

    Returns:
        ModuleType: The imported Ray module.

    Raises:
        ImportError: If Ray is not installed.
    """
    try:
        import ray  # type: ignore

        return ray
    except Exception as e:  # pragma: no cover - surfaced to callers
        raise ImportError(
            "ray is not installed. Please install it with `pip install ray`."
        ) from e


class _AsyncvLLMWorker:
    """Async vLLM worker extension for Ray with weight update capabilities."""

    def update_weights_ipc(self, update_info: dict) -> None:
        """Restore fixed CUDA tensor types after the msgpack RPC boundary."""
        for handles in update_info["ipc_handles"]:
            for device_uuid, args in handles.items():
                size, stride, offset, dtype_name, *storage = args
                handles[device_uuid] = (
                    torch.Tensor,
                    torch.Size(size),
                    tuple(stride),
                    offset,
                    torch.storage.TypedStorage,
                    _STR_DTYPE_TO_DTYPE[dtype_name],
                    *storage,
                )
        self.update_weights(update_info=update_info)

    def load_weights_from_storage(self, storage_path: str, num_threads: int = 1):
        """Load weights from shared storage (double-buffer approach).

        This method reads weights from a memory-mapped TensorDict directory
        and loads them into the model. Used for file-based weight synchronization
        as an alternative to NCCL collectives.

        Args:
            storage_path: Path to the directory containing memory-mapped weights
            num_threads: Number of threads for reading (default: 1)
        """
        from tensordict import TensorDict

        torchrl_logger.info(f"Worker loading weights from {storage_path}")

        # Read weights from shared storage
        weights = TensorDict.load_memmap(storage_path)
        weights = weights.flatten_keys(".")

        # Convert to list of (name, tensor) tuples
        weights_list = list(weights.items())

        torchrl_logger.info(f"Worker loading {len(weights_list)} weights into model")

        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = [
                executor.submit(self.model_runner.model.load_weights, weights)
                for weights in weights_list
            ]
            wait(futures)

        torchrl_logger.info(
            f"Worker successfully loaded {len(weights_list)} weights from storage"
        )


class _AsyncLLMEngine:
    """Extended AsyncLLMEngine with TorchRL-specific features.

    This class wraps vLLM's AsyncLLMEngine and adds functionality needed
    for TorchRL integration, including weight updates and batch management.

    This is a private class and should not be used directly. Use the ray remote actor class :class:`AsyncLLMEngineActor` instead.

    Keyword Args:
        engine_args (AsyncEngineArgs): Arguments for creating the AsyncLLMEngine instances.
        bundle_indices (list[int], optional): Bundle indices for the engine.
        enable_prefix_caching (bool, optional): Whether to enable prefix caching.
            ``None`` (default) leaves ``engine_args.enable_prefix_caching``
            untouched.

            .. note::
                Prefix caching used to be discouraged with online weight
                updates because cached KV prefixes are keyed by prompt content,
                not by the weights that produced them. Caches are now reset
                automatically after each weight update (see
                :meth:`reset_prefix_cache`), and truncated prompt log-probs
                from cached prefixes are zero-padded by the vLLM wrapper, so
                enabling it for online RL is supported.
    """

    def __init__(
        self,
        *,
        engine_args: AsyncEngineArgs,
        bundle_indices: list[int] | None = None,
        enable_prefix_caching: bool | None = None,
    ):
        if not _has_vllm:
            raise ImportError(
                "vllm is not installed. Please install it with `pip install vllm`."
            )

        from vllm import AsyncLLMEngine
        from vllm.config import WeightTransferConfig

        if bundle_indices is not None:
            os.environ["VLLM_RAY_BUNDLE_INDICES"] = ",".join(map(str, bundle_indices))

        if enable_prefix_caching is not None:
            engine_args.enable_prefix_caching = enable_prefix_caching

        # Enable native weight transfer support (vLLM 0.17+)
        if getattr(engine_args, "weight_transfer_config", None) is None:
            engine_args.weight_transfer_config = WeightTransferConfig(backend="nccl")

        # Store parallelism info for get_world_size()
        self._tensor_parallel_size = engine_args.tensor_parallel_size
        self._data_parallel_size = getattr(engine_args, "data_parallel_size", 1)

        # Fix for vLLM issue #19123: Set RAY_ADDRESS so vLLM subprocesses connect
        # to the same Ray cluster instead of starting a new one (causes KeyError: 'bundles')
        try:
            import ray

            if ray.is_initialized():
                # Get the current Ray address and set it in the environment
                # so vLLM's subprocess connects to the same cluster
                ray_address = ray.get_runtime_context().gcs_address
                if ray_address and "RAY_ADDRESS" not in os.environ:
                    os.environ["RAY_ADDRESS"] = ray_address
                    torchrl_logger.debug(
                        f"Set RAY_ADDRESS={ray_address} for vLLM subprocess"
                    )
        except Exception:
            pass  # Ray not available or not initialized, let vLLM handle it

        # Create the engine directly - this is the source of the blocking ray.get issue
        # but we need to handle it differently for multiple replicas
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)
        self.bundle_indices = bundle_indices

    def ready(self) -> bool:
        """Check if engine is ready for inference."""
        return True

    async def generate(
        self,
        prompts: Any = None,
        sampling_params: SamplingParams | None = None,
        *,
        prompt_token_ids: list[int] | list[list[int]] | None = None,
        use_tqdm: bool = True,
        lora_request: Any = None,
        prompt_adapter_request: Any = None,
        guided_options_request: Any = None,
        timeout_seconds: float | None = None,
    ) -> RequestOutput | list[RequestOutput]:
        """Generate text with the same interface as vLLM.LLM.generate.

        This method mirrors the interface of vLLM.LLM.generate to provide seamless
        compatibility between sync and async engines.

        Args:
            prompts: String, TokensPrompt, or list of these. Input prompts for generation.
            sampling_params: SamplingParams object for controlling generation behavior.
            prompt_token_ids: Alternative to prompts - token IDs for generation.
            use_tqdm: Whether to show progress bar (not used in async engine).
            lora_request: LoRA request for adapter-based generation.
            prompt_adapter_request: prompt adapter request forwarded to vLLM.
            guided_options_request: Guided decoding options.
            timeout_seconds: Timeout for generation in seconds.

        Returns:
            RequestOutput or list of RequestOutput: Generated outputs from vLLM.
        """
        if not _has_vllm:
            raise ImportError(
                "vllm is not installed. Please install it with `pip install vllm`."
            )

        from vllm import SamplingParams, TokensPrompt

        # Track whether input was originally a single prompt
        single_prompt_input = False

        # Handle prompt_token_ids if provided
        if prompt_token_ids is not None:
            if prompts is not None:
                raise ValueError("Cannot specify both prompts and prompt_token_ids")

            # Convert token IDs to TokensPrompt objects
            if not prompt_token_ids:
                raise ValueError("prompt_token_ids cannot be empty")

            # Check if it's a list of lists or a single list
            if prompt_token_ids and isinstance(prompt_token_ids[0], list):
                # List of token ID lists
                prompts = [
                    TokensPrompt(prompt_token_ids=tokens) for tokens in prompt_token_ids
                ]
            else:
                # Single token ID list - cast to ensure type compatibility
                token_list = list(prompt_token_ids) if prompt_token_ids else []
                prompts = TokensPrompt(prompt_token_ids=token_list)
                single_prompt_input = True

        elif prompts is None:
            raise ValueError("Must specify either prompts or prompt_token_ids")
        else:
            # prompts was provided directly
            if not isinstance(prompts, (list, tuple)):
                single_prompt_input = True

        # Default sampling params if not provided
        if sampling_params is None:
            sampling_params = SamplingParams()

        async def _gen_one(prompt) -> RequestOutput:
            request_id = str(uuid.uuid4())
            final = None

            # Build kwargs for engine.generate
            gen_kwargs = {
                "prompt": prompt,
                "sampling_params": sampling_params,
                "request_id": request_id,
            }

            # Add optional parameters if provided
            if lora_request is not None:
                gen_kwargs["lora_request"] = lora_request
            if prompt_adapter_request is not None:
                gen_kwargs["prompt_adapter_request"] = prompt_adapter_request
            if guided_options_request is not None:
                gen_kwargs["guided_options_request"] = guided_options_request

            async for output in self.engine.generate(**gen_kwargs):
                if output.finished:
                    final = output
            assert final is not None
            return final

        async def _run_generation():
            if single_prompt_input:
                return await _gen_one(prompts)

            # List of prompts: run concurrently
            tasks = [asyncio.create_task(_gen_one(p)) for p in prompts]
            results = await asyncio.gather(*tasks)
            return results

        try:
            if timeout_seconds is not None and timeout_seconds > 0:
                return await asyncio.wait_for(
                    _run_generation(), timeout=timeout_seconds
                )
            else:
                return await _run_generation()
        except TimeoutError:
            # Best-effort cleanup
            try:
                abort_fn = getattr(self.engine, "abort", None)
                if callable(abort_fn):
                    # We can't easily track all request IDs, so this is best-effort
                    pass
            except Exception:
                pass
            raise TimeoutError(
                f"vLLM generation timed out after {timeout_seconds} seconds"
            )

    async def get_tokenizer(self):
        """Get the tokenizer from the engine."""
        result = self.engine.get_tokenizer()
        if inspect.isawaitable(result):
            return await result
        return result

    async def collective_rpc_v1(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
    ):
        """Perform a collective RPC call to the given method (vLLM V1).

        Args:
            method (str): Method name to call.
            timeout (float | None): Timeout for the RPC call.
            args (tuple): Arguments to pass to the method.
            kwargs (dict | None): Keyword arguments to pass to the method.
        """
        from vllm import envs

        if getattr(envs, "VLLM_USE_V1", True):
            return await self.engine.collective_rpc(method, timeout, args, kwargs)
        else:
            return self.engine.engine.collective_rpc(method, timeout, args, kwargs)

    def collective_rpc_v0(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
    ):
        """Perform a collective RPC call to the given method (vLLM V0).

        Args:
            method (str): Method name to call.
            timeout (float | None): Timeout for the RPC call.
            args (tuple): Arguments to pass to the method.
            kwargs (dict | None): Keyword arguments to pass to the method.
        """
        return self.engine.engine.collective_rpc(method, timeout, args, kwargs)

    def get_num_unfinished_requests(self) -> int:
        """Get the number of unfinished requests in the engine.

        Returns:
            int: Number of unfinished requests.
        """
        try:
            # Try to access the method directly if available
            if hasattr(self.engine, "get_num_unfinished_requests"):
                return self.engine.get_num_unfinished_requests()
            # Fallback to accessing through engine.engine for v0
            elif hasattr(self.engine, "engine") and hasattr(
                self.engine.engine, "get_num_unfinished_requests"
            ):
                return self.engine.engine.get_num_unfinished_requests()
            else:
                # If method not available, return 0 as fallback
                torchrl_logger.warning(
                    "get_num_unfinished_requests not available, returning 0"
                )
                return 0
        except Exception as e:
            torchrl_logger.warning(f"Error getting unfinished requests count: {e}")
            return 0

    def get_cache_usage(self) -> float:
        """Get the KV cache usage as a fraction between 0 and 1.

        Returns:
            float: Cache usage fraction (0.0 = empty, 1.0 = full).
        """
        try:
            # Try to get cache usage from the engine
            if hasattr(self.engine, "engine") and hasattr(
                self.engine.engine, "cache_config"
            ):
                # Access the LLM engine's cache information
                cache_config = self.engine.engine.cache_config
                if hasattr(cache_config, "cache_usage"):
                    return cache_config.cache_usage
                elif hasattr(self.engine.engine, "scheduler"):
                    # Try to get usage from the scheduler
                    scheduler = self.engine.engine.scheduler
                    if hasattr(scheduler, "get_num_free_gpu_blocks") and hasattr(
                        scheduler, "get_num_total_gpu_blocks"
                    ):
                        free_blocks = scheduler.get_num_free_gpu_blocks()
                        total_blocks = scheduler.get_num_total_gpu_blocks()
                        if total_blocks > 0:
                            return 1.0 - (free_blocks / total_blocks)
            # Fallback: return a random value for now (this should be replaced with actual metrics)
            torchrl_logger.warning(
                "Cache usage metrics not available, returning random value"
            )
            return (
                random.random() * 0.5
            )  # Return a value between 0 and 0.5 to simulate partial usage
        except Exception as e:
            torchrl_logger.warning(f"Error getting cache usage: {e}")
            return 0.0

    async def init_weight_transfer_engine(self, init_request):
        """Initialize the native weight transfer engine on this vLLM instance.

        Args:
            init_request: WeightTransferInitRequest (or dict) for the engine.
        """
        return await self.engine.init_weight_transfer_engine(init_request)

    async def update_weights_native(self, update_request):
        """Update weights using the native weight transfer engine.

        Args:
            update_request: WeightTransferUpdateRequest (or dict) for the engine.
        """
        start_weight_update = getattr(self.engine, "start_weight_update", None)
        finish_weight_update = getattr(self.engine, "finish_weight_update", None)
        if start_weight_update is None:
            return await self.engine.update_weights(update_request)
        await start_weight_update(is_checkpoint_format=True)
        try:
            return await self.engine.update_weights(update_request)
        finally:
            if finish_weight_update is not None:
                await finish_weight_update()

    def get_world_size(self):
        """Get the world size (TP * DP) for this engine instance."""
        return self._tensor_parallel_size * self._data_parallel_size

    async def sleep(self, level: int = 0):
        """Put the vLLM engine to sleep to prepare for weight updates.

        Args:
            level: Sleep level (0 = minimal, preserves KV cache structure).
        """
        return await self.engine.sleep(level=level)

    async def wake_up(self, tags: list[str] | None = None):
        """Wake up the vLLM engine after weight updates.

        Args:
            tags: Tags controlling what to reinitialize (e.g., ["scheduling"]).
        """
        if tags is None:
            tags = ["scheduling"]
        return await self.engine.wake_up(tags=tags)

    async def reset_prefix_cache(self) -> bool | None:
        """Invalidate cached KV prefixes (stale after an online weight update).

        Returns:
            Whether the cache was fully reset, when reported by vLLM. ``False``
            means some cached blocks are still held by in-flight requests.
        """
        try:
            # Also reset KV-connector-backed entries: vLLM defaults
            # reset_connector=False, which only clears the local cache.
            return await self.engine.reset_prefix_cache(reset_connector=True)
        except TypeError:
            # Older vLLM without the reset_connector kwarg.
            return await self.engine.reset_prefix_cache()


def _gpus_per_replica(engine_args: AsyncEngineArgs) -> int:
    """Get the number of GPUs per replica for the given engine args."""
    return (
        engine_args.tensor_parallel_size
        * getattr(engine_args, "data_parallel_size", 1)  # Default to 1 if not present
        * getattr(
            engine_args, "pipeline_parallel_size", 1
        )  # Default to 1 if not present
    )


# Ray actor wrapper is created lazily in __init__ to avoid global Ray import.


class _RayWeightSyncClient:
    """Route vLLM trainer requests to each AsyncVLLM replica."""

    def __init__(self, service):
        self.service = service

    def init_weight_transfer_engine(self, init_info: dict) -> None:
        from vllm.distributed.weight_transfer.base import WeightTransferInitRequest

        # NCCL ranks are local to a replica. IPC uses device UUIDs instead.
        refs = []
        for i, actor in enumerate(self.service.actors):
            info = init_info.copy()
            if "rank_offset" in info:
                info["rank_offset"] += i * _gpus_per_replica(self.service.engine_args)
            request = WeightTransferInitRequest(init_info=info)
            refs.append(actor.init_weight_transfer_engine.remote(request))
        _get_ray().get(refs)

    def start_weight_update(self) -> None:
        _get_ray().get(self.service.collective_rpc("start_weight_update"))

    def update_weights(self, update_info: dict) -> None:
        method = "update_weights"
        if update_info.get("ipc_handles") is not None:
            # vLLM forwards this RPC to its workers over msgpack. The PyTorch
            # type objects in CUDA IPC handles cannot cross that boundary.
            method = "update_weights_ipc"
            update_info = dict(update_info)
            update_info["ipc_handles"] = [
                handles.copy() for handles in update_info["ipc_handles"]
            ]
            for handles in update_info["ipc_handles"]:
                for device_uuid, args in handles.items():
                    (
                        tensor_cls,
                        size,
                        stride,
                        offset,
                        storage_cls,
                        dtype,
                        *storage,
                    ) = args
                    if (
                        tensor_cls is not torch.Tensor
                        or storage_cls is not torch.storage.TypedStorage
                    ):
                        raise TypeError("Unexpected tensor or storage class")
                    handles[device_uuid] = (
                        list(size),
                        list(stride),
                        offset,
                        str(dtype),
                        *storage,
                    )
        _get_ray().get(
            self.service.collective_rpc(method, kwargs={"update_info": update_info})
        )

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        _get_ray().get(self.service.collective_rpc("finish_weight_update"))


class _TrainerWeights:
    """Expose the current update iterator as vLLM metadata and named tensors."""

    def __init__(self):
        self.weights: list[tuple[str, torch.Tensor]] = []

    def metadata(self) -> list:
        from vllm.distributed.weight_transfer.base import ParamMeta

        return [
            ParamMeta(name=name, dtype=tensor.dtype, shape=tuple(tensor.shape))
            for name, tensor in self.weights
        ]

    def __iter__(self) -> Iterator[tuple[str, torch.Tensor]]:
        for name, tensor in self.weights:
            # The caller may supply a CPU state dict for a CUDA transfer.
            yield name, tensor if tensor.is_cuda else tensor.cuda(non_blocking=True)


class AsyncVLLM(RLvLLMEngine):
    """A service that manages multiple async vLLM engine actors for distributed inference.

    This is the main entry point for async vLLM inference in TorchRL. It manages multiple
    vLLM engine replicas running as Ray actors, providing load balancing, weight updates,
    and a unified interface for text generation.

    The service automatically handles Ray actor lifecycle management, GPU allocation through
    placement groups, and provides both synchronous and asynchronous generation interfaces
    that are compatible with the standard vLLM API.

    Args:
        engine_args (AsyncEngineArgs): Configuration for the vLLM engines.
        num_replicas (int, optional): Number of engine replicas to create. Defaults to 1.
        actor_class (optional): Custom Ray actor class. Defaults to the internal actor implementation.
        enable_prefix_caching (bool, optional): Whether to enable prefix caching.
            ``None`` (default) respects ``engine_args.enable_prefix_caching`` when it
            is set, and falls back to ``False`` otherwise.

            .. note::
                Prefix caching used to be discouraged with online weight updates
                because cached KV prefixes are keyed by prompt content, not by the
                weights that produced them. Caches are now reset automatically after
                each weight update (see :meth:`reset_prefix_cache`), and truncated
                prompt log-probs from cached prefixes are zero-padded by the vLLM
                wrapper, so enabling it for online RL is supported.

    Example:
        >>> from torchrl.modules.llm import AsyncVLLM
        >>> from vllm import SamplingParams
        >>>
        >>> # Simple usage - single GPU, single replica
        >>> service = AsyncVLLM.from_pretrained("Qwen/Qwen2.5-3B")
        >>>
        >>> # Advanced usage - multi-GPU tensor parallel with multiple replicas
        >>> service = AsyncVLLM.from_pretrained(
        ...     "Qwen/Qwen2.5-7B",
        ...     num_devices=2,  # Use 2 GPUs for tensor parallelism
        ...     num_replicas=2,  # Create 2 replicas for higher throughput
        ...     max_model_len=4096
        ... )
        >>>
        >>> # Generate text
        >>> sampling_params = SamplingParams(temperature=0.7, max_tokens=100)
        >>> result = service.generate("Hello, world!", sampling_params)
        >>> print(result.outputs[0].text)
        >>>
        >>> # Alternative: using AsyncEngineArgs directly for advanced configuration
        >>> from vllm import AsyncEngineArgs
        >>> engine_args = AsyncEngineArgs(
        ...     model="Qwen/Qwen2.5-3B",
        ...     tensor_parallel_size=2
        ... )
        >>> service = AsyncVLLM.launch(engine_args, num_replicas=2)

    .. note::
        **Architecture and Design**

        The AsyncVLLM service implements a distributed inference architecture with the following key components:

        1. **Ray Actor Management**: Each replica runs as a separate Ray actor with dedicated GPU resources.
           The service creates a placement group to ensure optimal GPU allocation and co-location of
           tensor-parallel workers on the same node when possible.

        2. **Load Balancing**: Generation requests are distributed across replicas using random selection
           by default, or can target specific replicas using the `actor_index` parameter.

        3. **Weight Synchronization**: The service supports weight updates across all replicas through
           NCCL communication groups, enabling integration with distributed training workflows.

        4. **Resource Management**: Automatic GPU allocation and cleanup through Ray placement groups,
           with proper shutdown procedures to prevent resource leaks.

        5. **API Compatibility**: Provides the same interface as vLLM's synchronous `LLM.generate()`
           method, making it a drop-in replacement for async workloads.

        **Ray Integration**

        The service leverages Ray's actor model for distributed execution. Each replica is an independent
        Ray actor that can be scheduled on different nodes. The service handles actor lifecycle,
        monitors readiness, and provides centralized access to all replicas.

        **Performance Considerations**

        - Prefix caching is disabled by default (conservative); when enabled, caches are
          reset automatically after each weight update
        - Tensor parallelism is supported for large models that don't fit on single GPUs
        - Multiple replicas allow concurrent processing of different requests
        - Native vLLM batching is used within each replica for optimal throughput

        **Error Handling**

        The service includes timeout support, graceful shutdown procedures, and best-effort
        request cleanup on failures. Ray's fault tolerance mechanisms provide additional
        resilience for long-running inference workloads.
    """

    def __init__(
        self,
        engine_args: AsyncEngineArgs,
        num_replicas: int = 1,
        actor_class=None,
        enable_prefix_caching: bool | None = None,
    ):
        if not _has_vllm:
            raise ImportError(
                "vllm is not installed. Please install it with `pip install vllm`."
            )
        # Lazily import ray only when constructing the actor class to avoid global import

        if enable_prefix_caching is not None:
            # Explicit request wins over whatever engine_args carries.
            engine_args.enable_prefix_caching = enable_prefix_caching
        elif getattr(engine_args, "enable_prefix_caching", None) is None:
            # vLLM defaults None -> True; keep TorchRL's conservative default
            # (prefix caches go stale across online weight updates).
            engine_args.enable_prefix_caching = False

        self.engine_args = engine_args
        self.num_replicas = num_replicas
        if actor_class is None:
            ray = _get_ray()
            self.actor_class = ray.remote(num_cpus=0, num_gpus=0)(_AsyncLLMEngine)
        else:
            self.actor_class = actor_class
        self.actors: list = []
        self._launched = False
        self._weight_trainer = None
        self._service_id = uuid.uuid4().hex[
            :8
        ]  # Unique suffix to avoid name collisions
        self._load_balancer = None

    def _launch(self):
        """Launch all actor replicas.

        Each replica is a Ray actor that claims its GPUs directly via
        ``num_gpus``.  Ray assigns distinct physical GPUs and sets
        ``CUDA_VISIBLE_DEVICES`` so vLLM's subprocess-based engine core
        inherits the correct device visibility automatically.
        """
        if self._launched:
            torchrl_logger.warning("AsyncVLLMEngineService already launched")
            return

        ray = _get_ray()

        num_gpus = _gpus_per_replica(self.engine_args)
        torchrl_logger.info(
            f"Launching {self.num_replicas} async vLLM engine actors "
            f"({num_gpus} GPU(s) each)..."
        )

        for i in range(self.num_replicas):
            torchrl_logger.info(
                f"Creating async actor replica {i + 1}/{self.num_replicas} ..."
            )

            bundle_indices = list(range(num_gpus)) if num_gpus > 1 else None

            actor = self.actor_class.options(
                name=f"async-vllm-replica-{self._service_id}-{i}",
                namespace="torchrl_vllm",
                num_gpus=num_gpus,
                num_cpus=1,
            ).remote(
                engine_args=self.engine_args,
                bundle_indices=bundle_indices,
                enable_prefix_caching=self.engine_args.enable_prefix_caching,
            )
            self.actors.append(actor)

        torchrl_logger.info("Waiting for actors to be ready")
        ready_futures = [actor.ready.remote() for actor in self.actors]
        try:
            ray.get(ready_futures, timeout=TIMEOUT_SECONDS)
            torchrl_logger.info("All actors are ready")
        except Exception as e:
            torchrl_logger.error(
                f"Failed to initialize actors within {TIMEOUT_SECONDS} seconds: {e}. "
                "You can increase the timeout by setting the "
                "TORCHRL_VLLM_TIMEOUT_SECONDS environment variable."
            )
            raise

        self._launched = True
        torchrl_logger.info(
            f"✅ Successfully launched {len(self.actors)} async vLLM engine actors"
        )

    @classmethod
    def launch(
        cls,
        engine_args: AsyncEngineArgs,
        num_replicas: int = 1,
    ) -> AsyncVLLM:
        """Launch a new AsyncVLLMEngineService.

        Args:
            engine_args (AsyncEngineArgs): Arguments for creating the AsyncLLMEngine instances.
            num_replicas (int): Number of actor replicas to create.

        Returns:
            AsyncVLLMEngineService: The launched service.
        """
        service = cls(engine_args, num_replicas)
        service._launch()
        # create a default load balancer with smart routing
        service.create_load_balancer()
        return service

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        num_devices: int | None = None,
        num_replicas: int = 1,
        verbose: bool = True,
        compile: bool = True,
        enable_fp32_output: bool = False,
        **kwargs,
    ) -> AsyncVLLM:
        """Create an AsyncVLLM instance from a pretrained model.

        This is a convenience method that combines model loading and service launching
        in a single call, similar to how other ML libraries work.

        Args:
            model_name (str): The model name to pass to vLLM.
            num_devices (int, optional): Number of devices to use, per replica.
            num_replicas (int): Number of engine replicas to create.
            verbose (bool, optional): Whether to enable verbose logging with throughput statistics. Defaults to True.
            compile (bool, optional): Whether to enable model compilation for better performance. Defaults to True.
            enable_fp32_output (bool, optional): Whether to enable FP32 output for the final layer. Defaults to False.
            **kwargs: Additional arguments passed to AsyncEngineArgs.

        Returns:
            AsyncVLLM: The launched async vLLM service.

        Example:
            >>> # Simple usage with defaults
            >>> service = AsyncVLLM.from_pretrained("Qwen/Qwen2.5-3B")
            >>>
            >>> # Multi-GPU tensor parallel with multiple replicas
            >>> service = AsyncVLLM.from_pretrained(
            ...     "Qwen/Qwen2.5-7B",
            ...     num_devices=2,
            ...     num_replicas=2,
            ...     max_model_len=4096
            ... )
            >>>
            >>> # Generate text
            >>> from vllm import SamplingParams
            >>> result = service.generate("Hello, world!", SamplingParams(max_tokens=50))
            >>>
            >>> # Enable FP32 output for better numerical stability
            >>> service = AsyncVLLM.from_pretrained(
            ...     "Qwen/Qwen2.5-3B",
            ...     enable_fp32_output=True
            ... )
        """
        return make_async_vllm_engine(
            model_name=model_name,
            num_devices=num_devices,
            num_replicas=num_replicas,
            verbose=verbose,
            compile=compile,
            enable_fp32_output=enable_fp32_output,
            **kwargs,
        )

    def _is_batch(
        self, prompts: Any, prompt_token_ids: list[int] | list[list[int]] | None = None
    ) -> bool:
        """Check if the input represents a batch of prompts.

        Args:
            prompts: Input prompts that can be string, TokensPrompt, or list of these
            prompt_token_ids: Alternative token IDs input

        Returns:
            bool: True if this represents multiple prompts, False for single prompt
        """
        # If prompts is a list, we need to determine if it's a batch or a single prompt
        if isinstance(prompts, list):
            # Empty list is not a batch
            if len(prompts) == 0:
                return False

            # If all elements are integers, it's a single prompt represented as token IDs
            # We trust that if one is an int, then all are ints.
            if any(isinstance(item, int) for item in prompts):
                return False

            # If it contains strings, TokensPrompt objects, or other non-integer types,
            # it's a batch of prompts
            return True

        # If prompt_token_ids is provided and is a list of lists, it's a batch
        if prompt_token_ids is not None and isinstance(prompt_token_ids, list):
            if len(prompt_token_ids) > 0 and isinstance(prompt_token_ids[0], list):
                return True

        return False

    def _iterate(
        self, prompts: Any, prompt_token_ids: list[int] | list[list[int]] | None = None
    ):
        """Iterate over individual prompts in a batch.

        Args:
            prompts: Input prompts that can be string, TokensPrompt, or list of these
            prompt_token_ids: Alternative token IDs input

        Yields:
            tuple: (individual_prompt, individual_prompt_token_ids) for each item
        """
        if isinstance(prompts, list):
            # Check if this is actually a single prompt represented as token IDs
            if all(isinstance(item, int) for item in prompts):
                # This is a single prompt as token IDs, not a batch
                yield prompts, prompt_token_ids
                return

            # Handle list of prompts (actual batch)
            if prompt_token_ids is None:
                for prompt in prompts:
                    yield prompt, None
            elif (
                isinstance(prompt_token_ids, list)
                and len(prompt_token_ids) > 0
                and isinstance(prompt_token_ids[0], list)
            ):
                # Both prompts and prompt_token_ids are lists
                for prompt, token_ids in zip(prompts, prompt_token_ids):
                    yield prompt, token_ids
            else:
                # prompts is list, but prompt_token_ids is single list - replicate it
                for prompt in prompts:
                    yield prompt, prompt_token_ids
        else:
            # Single prompt case
            if (
                prompt_token_ids is not None
                and isinstance(prompt_token_ids, list)
                and len(prompt_token_ids) > 0
                and isinstance(prompt_token_ids[0], list)
            ):
                # Single prompt but multiple token_ids - replicate prompt
                for token_ids in prompt_token_ids:
                    yield prompts, token_ids
            else:
                # Single prompt, single (or no) token_ids
                yield prompts, prompt_token_ids

    def _generate_impl(
        self,
        prompt: Any,
        sampling_params: SamplingParams | None = None,
        *,
        prompt_token_ids: list[int] | None = None,
        use_tqdm: bool = True,
        lora_request: Any = None,
        prompt_adapter_request: Any = None,
        guided_options_request: Any = None,
        timeout_seconds: float | None = None,
        actor_index: int | None = None,
    ):
        """Generate text for a single prompt and return a Ray future.

        This is the internal implementation that returns a future instead of the result.
        Used for batched generation to enable parallel execution.

        Args:
            prompt: Single prompt (string, TokensPrompt, etc.)
            sampling_params: SamplingParams object for controlling generation behavior
            prompt_token_ids: Token IDs for a single prompt
            use_tqdm: Whether to show progress bar (not used in async engine)
            lora_request: LoRA request for adapter-based generation
            prompt_adapter_request: Prompt adapter request
            guided_options_request: Guided decoding options
            timeout_seconds: Timeout for generation in seconds
            actor_index: Specific actor to use (random if None)

        Returns:
            Ray ObjectRef: Future that will resolve to RequestOutput
        """
        if actor_index is None:
            if len(self.actors) == 1:
                actor = self.actors[0]
            else:
                if self._load_balancer is None:
                    raise RuntimeError(
                        "LoadBalancer is not created. Create a LoadBalancer using AsyncVLLM.create_load_balancer before calling generate."
                    )
                # Extract single prompt for prefix-aware routing
                single_prompt = self._extract_single_prompt_for_routing(
                    prompt, prompt_token_ids
                )
                actor_index = self._load_balancer.select_actor(prompt=single_prompt)
                actor = self.actors[actor_index]
        else:
            actor = self.actors[actor_index]

        return actor.generate.remote(
            prompt,
            sampling_params,
            prompt_token_ids=prompt_token_ids,
            use_tqdm=use_tqdm,
            lora_request=lora_request,
            prompt_adapter_request=prompt_adapter_request,
            guided_options_request=guided_options_request,
            timeout_seconds=timeout_seconds,
        )

    def generate(
        self,
        prompts: Any = None,
        sampling_params: SamplingParams | None = None,
        *,
        prompt_token_ids: list[int] | list[list[int]] | None = None,
        use_tqdm: bool = True,
        lora_request: Any = None,
        prompt_adapter_request: Any = None,
        guided_options_request: Any = None,
        timeout_seconds: float | None = None,
        actor_index: int | None = None,
    ) -> RequestOutput | list[RequestOutput]:
        """Generate text using one of the actors with vLLM.LLM.generate interface.

        This method provides the same interface as vLLM.LLM.generate for seamless
        compatibility between sync and async engines. It can be used to generate text
        within multiple threads / actors. If `actor_index` is not provided, the load balancer
        will be used to select the actor.

        `generate` is a blocking method, so it will wait for the generation to complete.

        Args:
            prompts (String, TokensPrompt, or list of these): Input prompts for generation.
            sampling_params (SamplingParams): SamplingParams object for controlling generation behavior.
            prompt_token_ids (list[int] | list[list[int]]): Alternative to prompts - token IDs for generation.
            use_tqdm (bool): Whether to show progress bar (not used in async engine).
            lora_request (Any): LoRA request for adapter-based generation.
            prompt_adapter_request (Any): Prompt adapter request.
            guided_options_request (Any): Guided decoding options.
            timeout_seconds (float | None): Timeout for generation in seconds.
            actor_index (int | None): Specific actor to use (random if None).

        Returns:
            RequestOutput | list[RequestOutput]: Generated outputs from vLLM.
        """
        ray = _get_ray()
        # Check if this is a batch request
        if self._is_batch(prompts, prompt_token_ids):
            # Handle batched input by unbinding and sending individual requests
            futures = []
            for prompt, prompt_token_ids_i in self._iterate(prompts, prompt_token_ids):
                future = self._generate_impl(
                    prompt,
                    sampling_params,
                    prompt_token_ids=prompt_token_ids_i,
                    use_tqdm=use_tqdm,
                    lora_request=lora_request,
                    prompt_adapter_request=prompt_adapter_request,
                    guided_options_request=guided_options_request,
                    timeout_seconds=timeout_seconds,
                    actor_index=actor_index,
                )
                futures.append(future)

            # Collect all results
            results = ray.get(futures)
            return results
        else:
            # Single prompt case - call _generate_impt and get result directly
            future = self._generate_impl(
                prompts,
                sampling_params,
                prompt_token_ids=prompt_token_ids,
                use_tqdm=use_tqdm,
                lora_request=lora_request,
                prompt_adapter_request=prompt_adapter_request,
                guided_options_request=guided_options_request,
                timeout_seconds=timeout_seconds,
                actor_index=actor_index,
            )
            result = ray.get(future)
            return result

    def get_random_actor_index(self) -> int:
        """Get a random actor index."""
        return random.randint(0, len(self.actors) - 1)

    def _init_weight_update_group_internal(self, master_address: str, master_port: str):
        """Initialize NCCL weight update group across all actors.

        Args:
            master_address (str): Master address for distributed training.
            master_port (str): Master port for distributed training.

        Returns:
            list: Ray futures for initialization calls.
        """
        gpus_per_replica = _gpus_per_replica(self.engine_args)
        weight_sync_world_size = self.num_replicas * gpus_per_replica + 1
        torchrl_logger.info(
            f"AsyncVLLMEngineService requests weight update group for {self.num_replicas} actors "
            f"with {gpus_per_replica} GPUs per replica and {weight_sync_world_size} world size"
        )

        from vllm import envs

        refs = []
        for i, actor in enumerate(self.actors):
            rank_offset = 1 + i * gpus_per_replica
            if getattr(envs, "VLLM_USE_V1", True):
                actor_collective_rpc = actor.collective_rpc_v1
            else:
                actor_collective_rpc = actor.collective_rpc_v0

            refs.append(
                actor_collective_rpc.remote(
                    "init_weight_update_group",
                    args=(
                        master_address,
                        master_port,
                        rank_offset,
                        weight_sync_world_size,
                    ),
                )
            )
            torchrl_logger.info(
                f"AsyncVLLMEngineService args: {master_address=}, {master_port=}, "
                f"{rank_offset=}, {weight_sync_world_size=}"
            )
            torchrl_logger.info(
                f"AsyncVLLMEngineService requests weight update group for actor {i} "
                f"with rank_offset {rank_offset}"
            )
        return refs

    def collective_rpc(
        self,
        method: str,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
    ) -> list[Any]:
        """Forward an RPC to all actors.

        Args:
            method (str): Method name to call.
            timeout (float | None): Timeout for the RPC call.
            args (tuple): Arguments to pass to the method.
            kwargs (dict | None): Keyword arguments to pass to the method.

        Returns:
            list[Any]: Ray futures for all RPC calls.
        """
        from vllm import envs

        futures = []
        for actor in self.actors:
            if getattr(envs, "VLLM_USE_V1", True):
                actor_collective_rpc = actor.collective_rpc_v1
            else:
                actor_collective_rpc = actor.collective_rpc_v0
            futures.append(actor_collective_rpc.remote(method, timeout, args, kwargs))
        return futures

    def reset_prefix_cache(self) -> None:
        """Reset the KV prefix cache on all replicas.

        Called automatically after each weight update: cached prefixes are
        keyed by prompt content, not by the weights that produced them, so
        they are stale once new weights are loaded. This is a no-op when
        prefix caching is disabled.
        """
        if not getattr(self.engine_args, "enable_prefix_caching", False):
            return
        ray = _get_ray()
        torchrl_logger.info("Resetting prefix caches...")
        results = ray.get([actor.reset_prefix_cache.remote() for actor in self.actors])
        if any(result is False for result in results):
            torchrl_logger.warning(
                "reset_prefix_cache could not fully clear the prefix cache on "
                "some replicas (in-flight requests may still hold KV blocks); "
                "stale prefixes may persist until those requests complete."
            )

    def shutdown(self):
        """Shutdown all actors and clean up resources."""
        torchrl_logger.info(
            f"Shutting down {len(self.actors)} async vLLM engine actors..."
        )

        ray = _get_ray()

        for i, actor in enumerate(self.actors):
            try:
                ray.kill(actor)
                torchrl_logger.info(f"Shutdown async actor {i + 1}/{len(self.actors)}")
            except Exception as e:
                torchrl_logger.warning(f"Error shutting down async actor {i + 1}: {e}")

        if self._weight_trainer is not None:
            self._weight_trainer.shutdown()
            self._weight_trainer = None
        self.actors.clear()
        self._launched = False
        torchrl_logger.info("AsyncVLLMEngineService shutdown complete")

    # RLvLLMEngine interface implementation
    def get_tp_size(self) -> int:
        """Get the tensor parallel size."""
        return self.engine_args.tensor_parallel_size

    def get_model_metadata(self) -> dict[str, tuple[torch.dtype, torch.Size]]:
        """Get model parameter metadata.

        Note: This requires the model to be loaded. For now, we return an empty dict
        and expect the metadata to be provided externally during weight updates.
        """
        # TODO: Implement metadata extraction from loaded model
        # This would require accessing the model from one of the actors
        torchrl_logger.warning(
            "AsyncVLLM.get_model_metadata() not yet implemented - returning empty dict"
        )
        return {}

    def get_master_address(self) -> str:
        """Get the master address for weight synchronization."""
        return "localhost"  # Default for now

    def get_master_port(self) -> int:
        """Get the master port for weight synchronization."""
        # Cache the port like V1 does to ensure consistency
        if not hasattr(self, "_cached_master_port"):
            self._cached_master_port = get_open_port()
        return self._cached_master_port

    def init_weight_update_group(self) -> None:
        """Initialize the weight update communication group using vLLM's native WeightTransferConfig API.

        NCCL assigns rank 0 to the trainer and distinct ranks to each replica.
        With vLLM's trainer API, set ``weight_transfer_config`` to
        ``WeightTransferConfig(backend="ipc")`` for a colocated single-GPU worker.
        """
        if not self._launched:
            raise RuntimeError(
                "AsyncVLLM service must be launched before initializing weight update group"
            )

        # vLLM 0.28 moved NCCL rendezvous and sends into a separate trainer.
        if _uses_weight_trainer():
            from vllm.distributed.weight_transfer.factory import (
                WeightTransferTrainerFactory,
            )

            config = getattr(self.engine_args, "weight_transfer_config", None)
            backend = (
                config.get("backend", "nccl")
                if isinstance(config, dict)
                else getattr(config, "backend", "nccl")
            )
            if backend == "ipc":
                from vllm.distributed.weight_transfer.ipc_engine import (
                    IPCTrainerInitInfo,
                )

                info = IPCTrainerInitInfo(rank=0, packed=False)
            elif backend == "nccl":
                from vllm.distributed.weight_transfer.nccl_engine import (
                    NCCLTrainerInitInfo,
                )

                info = NCCLTrainerInitInfo(
                    rank=0,
                    master_address=self.get_master_address(),
                    master_port=self.get_master_port(),
                    world_size=1
                    + self.num_replicas * _gpus_per_replica(self.engine_args),
                )
            else:
                raise ValueError(
                    f"Unsupported AsyncVLLM weight transfer backend: {backend}"
                )
            self._weight_trainer = WeightTransferTrainerFactory.trainer_init(
                info, client=_RayWeightSyncClient(self), source=_TrainerWeights()
            )
            return

        from dataclasses import asdict

        from vllm.distributed.weight_transfer.base import WeightTransferInitRequest
        from vllm.distributed.weight_transfer.nccl_engine import (
            NCCLWeightTransferInitInfo,
        )

        gpus_per_replica = _gpus_per_replica(self.engine_args)
        weight_sync_world_size = self.num_replicas * gpus_per_replica + 1
        master_address = self.get_master_address()
        master_port = self.get_master_port()

        torchrl_logger.info(
            f"Initializing weight update group for {self.num_replicas} replicas "
            f"with {gpus_per_replica} GPUs each (world_size={weight_sync_world_size})"
        )

        # Ray dispatch is asynchronous, so workers can rendezvous with the trainer.
        workers = []
        for i, actor in enumerate(self.actors):
            rank_offset = 1 + i * gpus_per_replica
            init_info = NCCLWeightTransferInitInfo(
                master_address=master_address,
                master_port=int(master_port),
                rank_offset=rank_offset,
                world_size=weight_sync_world_size,
            )
            init_request = WeightTransferInitRequest(init_info=asdict(init_info))
            workers.append(
                actor.init_weight_transfer_engine.remote(init_request).future()
            )
            torchrl_logger.info(
                f"Requested init for actor {i} with rank_offset {rank_offset}"
            )

        # Either side can fail while the other is still waiting for TCPStore.
        executor = ThreadPoolExecutor(max_workers=1)
        try:
            trainer = executor.submit(self._setup_nccl_master_group)
            done, _ = wait([trainer, *workers], return_when=FIRST_EXCEPTION)
            for future in done:
                future.result()
        finally:
            # Joining a blocked trainer here would hide a worker failure.
            executor.shutdown(wait=False)
        torchrl_logger.info("Weight update group initialized successfully")

    def update_weights(self, weights: Iterator[tuple[str, torch.Tensor]]) -> None:
        """Update model weights across all replicas using vLLM's native weight transfer API.

        Args:
            weights: Iterator yielding (parameter_name, tensor) tuples
        """
        if not self._launched:
            raise RuntimeError(
                "AsyncVLLM service must be launched before updating weights"
            )

        weights_list = list(weights)
        if not weights_list:
            torchrl_logger.warning("No weights provided for update")
            return

        if self._weight_trainer is not None:
            trainer = self._weight_trainer
            ray = _get_ray()
            ray.get([actor.sleep.remote(level=0) for actor in self.actors])
            trainer.source.weights = weights_list
            try:
                trainer.send_weights()
                self.reset_prefix_cache()
            finally:
                trainer.source.weights = []
            # A partial update leaves the replicas inconsistent. Keep them paused.
            ray.get(
                [actor.wake_up.remote(tags=["scheduling"]) for actor in self.actors]
            )
            return

        from dataclasses import asdict

        from vllm.distributed.weight_transfer.base import WeightTransferUpdateRequest
        from vllm.distributed.weight_transfer.nccl_engine import (
            NCCLTrainerSendWeightsArgs,
            NCCLWeightTransferEngine,
            NCCLWeightTransferUpdateInfo,
        )

        torchrl_logger.info(
            f"Updating {len(weights_list)} parameters across {len(self.actors)} replicas"
        )

        if not hasattr(self, "_trainer_nccl_group") or self._trainer_nccl_group is None:
            raise RuntimeError(
                "Trainer NCCL group not initialized. Call init_weight_update_group first."
            )

        t0 = time.time()

        # Put vLLM engines to sleep before weight update (required by vLLM's
        # native weight transfer API to prepare model state for reloading)
        ray = _get_ray()
        torchrl_logger.info("Putting vLLM engines to sleep for weight update...")
        sleep_refs = [actor.sleep.remote(level=0) for actor in self.actors]
        ray.get(sleep_refs)

        # Build weight metadata from the weights
        weight_names = []
        dtype_names = []
        shapes = []
        for name, tensor in weights_list:
            weight_names.append(name)
            dtype_names.append(
                str(tensor.dtype).split(".")[-1]
            )  # "torch.bfloat16" -> "bfloat16"
            shapes.append(list(tensor.shape))

        # Build update request with metadata
        update_info = NCCLWeightTransferUpdateInfo(
            names=weight_names,
            dtype_names=dtype_names,
            shapes=shapes,
            packed=True,
        )
        update_request = WeightTransferUpdateRequest(update_info=asdict(update_info))

        # Step 1: Tell all actors to start receiving weights
        refs = []
        for actor in self.actors:
            refs.append(actor.update_weights_native.remote(update_request))

        # Step 2: Send weights from trainer side
        # Move weights to GPU and create iterator
        gpu_weights_iter = (
            (
                name,
                tensor.to("cuda:0", non_blocking=True)
                if not tensor.is_cuda
                else tensor,
            )
            for name, tensor in weights_list
        )

        NCCLWeightTransferEngine.trainer_send_weights(
            iterator=gpu_weights_iter,
            trainer_args=NCCLTrainerSendWeightsArgs(
                group=self._trainer_nccl_group, packed=True
            ),
        )

        # Step 3: Wait for all actors to finish receiving
        ray.get(refs)

        # Invalidate prefix caches before resuming scheduling: cached prefixes
        # are keyed by prompt content and are stale now that weights changed.
        self.reset_prefix_cache()

        # Wake up vLLM engines after weight update
        torchrl_logger.info("Waking up vLLM engines after weight update...")
        wake_refs = [actor.wake_up.remote(tags=["scheduling"]) for actor in self.actors]
        ray.get(wake_refs)

        torch.cuda.synchronize()
        t1 = time.time()
        torchrl_logger.info(
            f"Successfully updated {len(weights_list)} weights in {t1 - t0:.3f}s"
        )

    def _setup_nccl_master_group(self) -> None:
        """Set up NCCL communication group for the trainer (rank 0) using native API."""
        from vllm.distributed.weight_transfer.nccl_engine import (
            NCCLWeightTransferEngine,
        )

        gpus_per_replica = _gpus_per_replica(self.engine_args)
        weight_sync_world_size = self.num_replicas * gpus_per_replica + 1
        master_address = self.get_master_address()
        master_port = self.get_master_port()

        torchrl_logger.info(
            f"Setting up trainer NCCL group: rank=0, world_size={weight_sync_world_size}, "
            f"address={master_address}:{master_port}"
        )

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available for NCCL communication")

        torch.cuda.set_device(0)

        self._trainer_nccl_group = NCCLWeightTransferEngine.trainer_init(
            {
                "master_address": master_address,
                "master_port": int(master_port),
                "world_size": weight_sync_world_size,
            }
        )

        torchrl_logger.info("Trainer NCCL group initialized successfully")

    def get_num_unfinished_requests(
        self, actor_index: int | None = None
    ) -> int | list[int]:
        """Get the number of unfinished requests for one or all actors.

        Args:
            actor_index (int | None): Index of specific actor, or None for all actors.

        Returns:
            int | list[int]: Number of unfinished requests for the specified actor,
                           or list of counts for all actors if actor_index is None.
        """
        if not self._launched:
            raise RuntimeError(
                "AsyncVLLM service must be launched before getting request counts"
            )

        ray = _get_ray()
        if actor_index is not None:
            if not (0 <= actor_index < len(self.actors)):
                raise IndexError(
                    f"Actor index {actor_index} out of range [0, {len(self.actors)})"
                )

            actor = self.actors[actor_index]
            return ray.get(actor.get_num_unfinished_requests.remote())
        else:
            # Get counts from all actors
            futures = [
                actor.get_num_unfinished_requests.remote() for actor in self.actors
            ]
            return ray.get(futures)

    def get_cache_usage(self, actor_index: int | None = None) -> float | list[float]:
        """Get the KV cache usage for one or all actors.

        Args:
            actor_index (int | None): Index of specific actor, or None for all actors.

        Returns:
            float | list[float]: Cache usage fraction for the specified actor,
                               or list of usage fractions for all actors if actor_index is None.
        """
        if not self._launched:
            raise RuntimeError(
                "AsyncVLLM service must be launched before getting cache usage"
            )

        ray = _get_ray()
        if actor_index is not None:
            if not (0 <= actor_index < len(self.actors)):
                raise IndexError(
                    f"Actor index {actor_index} out of range [0, {len(self.actors)})"
                )

            actor = self.actors[actor_index]
            return ray.get(actor.get_cache_usage.remote())
        else:
            # Get usage from all actors
            futures = [actor.get_cache_usage.remote() for actor in self.actors]
            return ray.get(futures)

    def create_load_balancer(
        self,
        strategy: Literal["requests", "kv-cache"]
        | Sequence[Literal["prefix-aware", "requests", "kv-cache", "round-robin"]]
        | None = None,
        **kwargs,
    ) -> LoadBalancer:
        """Create a load balancer for this AsyncVLLM service.

        Args:
            strategy: Load balancing strategy or sequence of strategies in fallback order.
                Default: ["prefix-aware", "requests"] - tries cache-aware routing first,
                then load balancing. Single strategies: "requests", "kv-cache"
                Strategy sequences: ["prefix-aware", "requests", "round-robin"]
            **kwargs: Additional arguments passed to LoadBalancer constructor.

        Returns:
            LoadBalancer: Configured load balancer instance. This is stored in the AsyncVLLM instance.

        Examples:
            >>> service = AsyncVLLM.from_pretrained("Qwen/Qwen2.5-3B", num_replicas=3)

            >>> # Use smart defaults (prefix-aware -> requests)
            >>> lb = service.create_load_balancer()
            >>> selected_actor_index = lb.select_actor(prompt="Hello world")

            >>> # Simple single strategy
            >>> lb = service.create_load_balancer("requests")
            >>> selected_actor_index = lb.select_actor()

            >>> # Custom strategy hierarchy
            >>> lb = service.create_load_balancer(
            ...     ["prefix-aware", "kv-cache", "round-robin"],
            ...     prefix_length=16,
            ...     overload_threshold=2.0
            ... )
            >>> selected_actor_index = lb.select_actor(prompt="Hello world")
        """
        if not self._launched:
            raise RuntimeError(
                "AsyncVLLM service must be launched before creating load balancer"
            )

        load_balancer = LoadBalancer(self, strategy, **kwargs)
        self._load_balancer = load_balancer
        return load_balancer

    def _extract_single_prompt_for_routing(
        self,
        prompts: Any = None,
        prompt_token_ids: list[int] | list[list[int]] | None = None,
    ) -> str | list[int] | None:
        """Extract a single prompt for load balancer routing, if possible.

        Args:
            prompts: The prompts argument passed to generate().
            prompt_token_ids: The prompt_token_ids argument passed to generate().

        Returns:
            str | list[int] | None: Single prompt for routing, or None if multiple prompts.
        """
        try:
            # Handle prompt_token_ids first (takes precedence over prompts)
            if prompt_token_ids is not None:
                if isinstance(prompt_token_ids, list):
                    if len(prompt_token_ids) == 0:
                        return None  # Empty list
                    elif len(prompt_token_ids) == 1:
                        # Single prompt case - could be tokens directly or nested list
                        if isinstance(prompt_token_ids[0], int):
                            # Single token sequence: [token1, token2, ...]
                            return prompt_token_ids
                        elif isinstance(prompt_token_ids[0], list):
                            # Nested list with single prompt: [[token1, token2, ...]]
                            return prompt_token_ids[0]
                        else:
                            return None
                    else:
                        # Multiple prompts: [[tokens1...], [tokens2...], ...]
                        return None
                else:
                    # Not a list, invalid format
                    return None

            # Handle prompts argument
            if prompts is None:
                return None

            # Import vLLM types for proper checking
            try:
                pass
            except ImportError:
                # Fallback if imports fail
                type(None)
                type(None)

            # Single string prompt
            if isinstance(prompts, str):
                return prompts

            # TokensPrompt object
            elif hasattr(prompts, "prompt_token_ids"):  # TokensPrompt-like object
                return prompts.prompt_token_ids

            # TextPrompt object
            elif hasattr(prompts, "prompt"):  # TextPrompt-like object
                return prompts.prompt

            # List of prompts
            elif isinstance(prompts, (list, tuple)):
                if len(prompts) == 0:
                    return None  # Empty list
                elif len(prompts) == 1:
                    # Single prompt in list - recursively extract
                    return self._extract_single_prompt_for_routing(prompts[0], None)
                else:
                    # Multiple prompts - cannot do prefix routing
                    return None

            # Other types (shouldn't happen in normal usage)
            else:
                torchrl_logger.debug(
                    f"Unknown prompt type for routing: {type(prompts)}"
                )
                return None

        except Exception as e:
            torchrl_logger.debug(f"Error extracting single prompt for routing: {e}")
            return None


class LoadBalancer:
    """Load balancer for distributing requests across AsyncVLLM actors with strategy hierarchy.

    This class implements sophisticated load balancing with multiple strategies and intelligent
    fallback mechanisms. Strategies are tried in order until one succeeds, providing robust
    request routing even when some strategies fail.

    Args:
        actors: Either a single AsyncVLLM instance or a list of Ray actors.
        strategy: Single strategy or sequence of strategies in fallback order.
            Available strategies:

            - "prefix-aware": Route based on prompt prefix for cache locality
            - "requests": Select actor with fewest pending requests
            - "kv-cache": Select actor with lowest KV cache utilization
            - "round-robin": Simple round-robin distribution

            Default: ["prefix-aware", "requests"]

        prefix_length: Number of tokens/words to use for prefix routing (default: 8).
        overload_threshold: Multiplier for average load to consider actor overloaded (default: 1.5).

    Examples:
        >>> service = AsyncVLLM.from_pretrained("Qwen/Qwen2.5-3B", num_replicas=3)

        >>> # Simple strategy
        >>> lb = LoadBalancer(service, "requests")
        >>> actor_idx = lb.select_actor()

        >>> # Strategy hierarchy: try prefix-aware first, fall back to requests, then round-robin
        >>> lb = LoadBalancer(service, ["prefix-aware", "requests", "round-robin"])
        >>> actor_idx = lb.select_actor(prompt="Hello world")  # Uses prefix routing
        >>> actor_idx = lb.select_actor()  # Falls back to requests (no prompt)

        >>> # Custom configuration
        >>> lb = LoadBalancer(
        ...     service,
        ...     ["prefix-aware", "kv-cache"],
        ...     prefix_length=16,
        ...     overload_threshold=2.0
        ... )
    """

    def __init__(
        self,
        actors: list[Any] | AsyncVLLM,
        strategy: Literal["requests", "kv-cache"]
        | Sequence[Literal["prefix-aware", "requests", "kv-cache", "round-robin"]]
        | None = None,
        prefix_length: int = 8,
        overload_threshold: float = 1.5,
    ):
        if strategy is None:
            strategy = ["prefix-aware", "requests"]
        # Handle both AsyncVLLM instances and direct actor lists
        if hasattr(actors, "actors"):  # AsyncVLLM instance
            self.actors = actors.actors
            self.async_vllm = actors
        elif isinstance(actors, list):  # Direct list of actors
            self.actors = actors
            self.async_vllm = None
        else:
            raise ValueError(
                "actors must be either an AsyncVLLM instance or a list of actors"
            )

        if not self.actors:
            raise ValueError("No actors provided")

        # Handle both single strategy and strategy hierarchy
        if isinstance(strategy, str):
            self.strategies = [strategy]
        else:
            self.strategies = list(strategy)

        # Validate strategies
        valid_strategies = {"prefix-aware", "requests", "kv-cache", "round-robin"}
        for s in self.strategies:
            if s not in valid_strategies:
                raise ValueError(
                    f"Invalid strategy '{s}'. Must be one of {valid_strategies}"
                )

        if not self.strategies:
            raise ValueError("At least one strategy must be provided")

        self.strategy = self.strategies[
            0
        ]  # Primary strategy for backward compatibility
        self.prefix_length = prefix_length
        self.overload_threshold = overload_threshold
        self._round_robin_index = 0  # For round-robin fallback

    def select_actor(
        self,
        prompt: str | list[int] | None = None,
        request_context: dict[str, Any] | None = None,
    ) -> int:
        """Select the optimal actor index based on the configured strategy hierarchy.

        Args:
            prompt: The input prompt (string or token list) for prefix-aware routing.
            request_context: Additional context for routing decisions.

        Returns:
            int: Index of the selected actor in the actors list.

        Raises:
            RuntimeError: If unable to gather metrics from actors.
            ValueError: If no actors are available.
        """
        if not self.actors:
            raise ValueError("No actors available for selection")

        # Try each strategy in order until one succeeds
        for i, strategy in enumerate(self.strategies):
            try:
                torchrl_logger.debug(
                    f"Trying strategy {i + 1}/{len(self.strategies)}: {strategy}"
                )

                if strategy == "prefix-aware":
                    if prompt is not None:
                        return self._select_by_prefix_aware(prompt)
                    else:
                        torchrl_logger.debug(
                            "No prompt provided for prefix-aware routing, trying next strategy"
                        )
                        continue

                elif strategy == "requests":
                    return self._select_by_requests()

                elif strategy == "kv-cache":
                    return self._select_by_cache_usage()

                elif strategy == "round-robin":
                    return self._select_round_robin()

                else:
                    torchrl_logger.warning(
                        f"Unknown strategy: {strategy}, trying next strategy"
                    )
                    continue

            except Exception as e:
                torchrl_logger.warning(
                    f"Strategy '{strategy}' failed with error: {e}. "
                    f"Trying next strategy..."
                )
                continue

        # All strategies failed, final fallback to random
        torchrl_logger.warning(
            f"All strategies {self.strategies} failed. Falling back to random selection."
        )
        return random.randint(0, len(self.actors) - 1)

    def _select_by_requests(self) -> int:
        """Select actor with fewest pending requests."""
        if self.async_vllm is not None:
            # Use AsyncVLLM's built-in method to get request counts
            request_counts = self.async_vllm.get_num_unfinished_requests()
        else:
            # Query actors directly
            futures = [
                actor.get_num_unfinished_requests.remote() for actor in self.actors
            ]
            ray = _get_ray()
            request_counts = ray.get(futures)

        # Find the actor with minimum pending requests
        min_requests = min(request_counts)
        min_indices = [
            i for i, count in enumerate(request_counts) if count == min_requests
        ]

        # If multiple actors have the same minimum count, choose randomly among them
        selected_index = random.choice(min_indices)

        torchrl_logger.debug(
            f"LoadBalancer (requests): Selected actor {selected_index} "
            f"with {min_requests} pending requests. "
            f"Request counts: {request_counts}"
        )

        return selected_index

    def _select_by_cache_usage(self) -> int:
        """Select actor with lowest KV cache utilization."""
        if self.async_vllm is not None:
            # Use AsyncVLLM's built-in method to get cache usage
            cache_usages = self.async_vllm.get_cache_usage()
        else:
            # Query actors directly
            futures = [actor.get_cache_usage.remote() for actor in self.actors]
            ray = _get_ray()
            cache_usages = ray.get(futures)

        # Find the actor with minimum cache usage
        min_usage = min(cache_usages)
        min_indices = [
            i for i, usage in enumerate(cache_usages) if abs(usage - min_usage) < 1e-6
        ]

        # If multiple actors have similar cache usage, choose randomly among them
        selected_index = random.choice(min_indices)

        torchrl_logger.debug(
            f"LoadBalancer (kv-cache): Selected actor {selected_index} "
            f"with {min_usage:.3f} cache usage. "
            f"Cache usages: {[f'{u:.3f}' for u in cache_usages]}"
        )

        return selected_index

    def _select_by_prefix_aware(self, prompt: str | list[int]) -> int:
        """Select actor based on prompt prefix for cache locality.

        Args:
            prompt: Input prompt as string or token list.

        Returns:
            int: Selected actor index.

        Raises:
            ValueError: If prefix cannot be extracted.
        """
        try:
            # Extract prefix tokens
            prefix_tokens = self._extract_prefix_tokens(prompt)
            if not prefix_tokens:
                raise ValueError("Could not extract meaningful prefix tokens")

            # Create consistent hash from prefix
            prefix_hash = hash(tuple(prefix_tokens))
            preferred_actor = prefix_hash % len(self.actors)

            # Check if preferred actor is overloaded
            if self._is_actor_overloaded(preferred_actor):
                torchrl_logger.debug(
                    f"Preferred actor {preferred_actor} is overloaded "
                    f"(threshold: {self.overload_threshold}), falling back to load-based selection"
                )
                # Fall back to requests-based selection
                return self._select_by_requests()

            torchrl_logger.debug(
                f"LoadBalancer (prefix-aware): Selected actor {preferred_actor} "
                f"for prefix hash {prefix_hash} (tokens: {prefix_tokens[:4]}...)"
            )

            return preferred_actor

        except Exception as e:
            torchrl_logger.warning(f"Prefix-aware routing failed: {e}")
            raise

    def _select_round_robin(self) -> int:
        """Select actor using round-robin strategy."""
        selected = self._round_robin_index % len(self.actors)
        self._round_robin_index = (self._round_robin_index + 1) % len(self.actors)

        torchrl_logger.debug(f"LoadBalancer (round-robin): Selected actor {selected}")
        return selected

    def _extract_prefix_tokens(self, prompt: str | list[int]) -> list[int]:
        """Extract prefix tokens from prompt (string or token list).

        Args:
            prompt: Input prompt.

        Returns:
            list[int]: Prefix tokens (up to self.prefix_length).

        Raises:
            ValueError: If tokenization fails or prompt is invalid.
        """
        if isinstance(prompt, list):
            # Already tokenized
            if not prompt:
                raise ValueError("Empty token list provided")
            return prompt[: self.prefix_length]

        elif isinstance(prompt, str):
            # Need to tokenize - this requires access to tokenizer
            if not prompt.strip():
                raise ValueError("Empty or whitespace-only string provided")

            # Try to get tokenizer from AsyncVLLM instance
            if self.async_vllm is not None:
                try:
                    # This is a simplistic approach - in practice you'd want to cache the tokenizer
                    # For now, use a simple heuristic based on string content
                    return self._simple_string_hash(prompt)
                except Exception as e:
                    torchrl_logger.warning(f"Could not tokenize string: {e}")
                    return self._simple_string_hash(prompt)
            else:
                # Fall back to simple string hashing
                return self._simple_string_hash(prompt)
        else:
            raise ValueError(f"Unsupported prompt type: {type(prompt)}")

    def _simple_string_hash(self, text: str) -> list[int]:
        """Create pseudo-tokens from string for prefix routing.

        This is a fallback when proper tokenization isn't available.
        """
        # Use words as pseudo-tokens, limited to prefix_length
        words = text.strip().split()[: self.prefix_length]
        if not words:
            raise ValueError("No words found in text")

        # Convert words to integers using hash
        pseudo_tokens = [
            abs(hash(word)) % 50000 for word in words
        ]  # Simulate vocab size
        return pseudo_tokens

    def _is_actor_overloaded(self, actor_index: int) -> bool:
        """Check if an actor is overloaded compared to average load.

        Args:
            actor_index: Index of actor to check.

        Returns:
            bool: True if actor is overloaded.
        """
        try:
            if self.async_vllm is not None:
                request_counts = self.async_vllm.get_num_unfinished_requests()
            else:
                futures = [
                    actor.get_num_unfinished_requests.remote() for actor in self.actors
                ]
            ray = _get_ray()
            request_counts = ray.get(futures)

            if not request_counts:
                return False

            avg_requests = sum(request_counts) / len(request_counts)
            actor_requests = request_counts[actor_index]

            is_overloaded = actor_requests > avg_requests * self.overload_threshold

            torchrl_logger.debug(
                f"Actor {actor_index}: {actor_requests} requests, "
                f"avg: {avg_requests:.1f}, threshold: {avg_requests * self.overload_threshold:.1f}, "
                f"overloaded: {is_overloaded}"
            )

            return is_overloaded

        except Exception as e:
            torchrl_logger.warning(f"Could not check actor load: {e}")
            return False  # Assume not overloaded if we can't check

    def get_stats(self) -> dict[str, Any]:
        """Get current load balancing statistics for all actors.

        Returns:
            dict: Statistics including request counts and cache usage for all actors.
        """
        stats = {
            "strategies": self.strategies,
            "primary_strategy": self.strategy,  # For backward compatibility
            "num_actors": len(self.actors),
            "prefix_length": self.prefix_length,
            "overload_threshold": self.overload_threshold,
            "round_robin_index": self._round_robin_index,
            "actor_stats": [],
        }

        try:
            if self.async_vllm is not None:
                request_counts = self.async_vllm.get_num_unfinished_requests()
                cache_usages = self.async_vllm.get_cache_usage()
            else:
                request_futures = [
                    actor.get_num_unfinished_requests.remote() for actor in self.actors
                ]
                cache_futures = [
                    actor.get_cache_usage.remote() for actor in self.actors
                ]
            ray = _get_ray()
            request_counts = ray.get(request_futures)
            cache_usages = ray.get(cache_futures)

            for i, (requests, cache_usage) in enumerate(
                zip(request_counts, cache_usages)
            ):
                stats["actor_stats"].append(
                    {
                        "actor_index": i,
                        "pending_requests": requests,
                        "cache_usage": cache_usage,
                    }
                )

        except Exception as e:
            torchrl_logger.warning(f"Error gathering load balancer stats: {e}")
            stats["error"] = str(e)

        return stats


def make_async_vllm_engine(
    *,
    model_name: str,
    num_devices: int | None = None,
    num_replicas: int = 1,
    verbose: bool = True,
    compile: bool = True,
    enable_fp32_output: bool = False,
    tensor_parallel_size: int | None = None,
    data_parallel_size: int | None = None,
    pipeline_parallel_size: int | None = None,
    **kwargs,
) -> AsyncVLLM:
    """Create an async vLLM engine service.

    Keyword Args:
        model_name (str): The model name to pass to vLLM.
        num_devices (int, optional): Number of devices to use, per replica.
        num_replicas (int): Number of engine replicas to create.
        verbose (bool, optional): Whether to enable verbose logging with throughput statistics. Defaults to True.
        compile (bool, optional): Whether to enable model compilation for better performance. Defaults to True.
        enable_fp32_output (bool, optional): Whether to enable FP32 output for the final layer. Defaults to False.
            This can help with numerical stability for certain models. Requires model-specific support in
            torchrl.modules.llm.backends.vllm._models.
        tensor_parallel_size (int, optional): Number of devices to use, per replica. Defaults to None.
        data_parallel_size (int, optional): Number of data parallel groups to use. Defaults to None.
        pipeline_parallel_size (int, optional): Number of pipeline parallel groups to use. Defaults to None.
        enable_prefix_caching (bool, optional): Whether to enable vLLM prefix
            caching. Defaults to ``False`` to avoid reusing prompt KV caches
            across online weight updates.
        **kwargs: Additional arguments passed to AsyncEngineArgs.

    Returns:
        AsyncVLLM: The launched engine service.

    Raises:
        RuntimeError: If no CUDA devices are available.
        ValueError: If invalid device configuration is provided.

    Example:
        >>> # Create a single-GPU async engine
        >>> service = make_async_vllm_engine("Qwen/Qwen2.5-3B")
        >>>
        >>> # Create a 2-GPU tensor parallel async engine with 2 replicas
        >>> service = make_async_vllm_engine("Qwen/Qwen2.5-3B", num_devices=2, num_replicas=2)
        >>> # Generate text
        >>> result = service.generate("Hello, world!", sampling_params)
        >>>
        >>> # Create with FP32 output enabled
        >>> service = make_async_vllm_engine("Qwen/Qwen2.5-3B", enable_fp32_output=True)
    """
    if not _has_vllm:
        raise ImportError(
            "vllm is not installed. Please install it with `pip install vllm`."
        )

    from vllm import AsyncEngineArgs

    # Set FP32 output environment variable if requested
    if enable_fp32_output:
        os.environ["VLLM_ENABLE_FP32_OUTPUT"] = "1"
        # Opt the engine + its child vLLM processes into torchrl's FP32 model
        # overrides (the general-plugin no-ops without this).
        os.environ[FP32_OVERRIDES_ENV_VAR] = "1"
        torchrl_logger.info(
            "Enabled FP32 output for vLLM (VLLM_ENABLE_FP32_OUTPUT=1). "
            "This will use FP32 for the final output layer if the model supports it."
        )

    # Configure verbose logging if requested
    if verbose:
        import logging

        # Enable vLLM's throughput logging by setting the appropriate log level
        logging.getLogger("vllm.engine.metrics").setLevel(logging.INFO)
        logging.getLogger("vllm").setLevel(logging.INFO)

        # vLLM logs throughput stats at INFO level every few seconds
        # The stats include: prompt throughput, generation throughput, running/pending requests, GPU KV cache usage
        torchrl_logger.info(
            "Enabled verbose vLLM logging - throughput statistics will be displayed"
        )

    # Set tensor_parallel_size to num_devices if not set
    if tensor_parallel_size is None:
        if num_devices is None:
            tensor_parallel_size = 1
        else:
            tensor_parallel_size = num_devices
    elif num_devices is not None and tensor_parallel_size != num_devices:
        raise ValueError(f"tensor_parallel_size must be set to {num_devices}")

    if data_parallel_size is None:
        data_parallel_size = 1

    if pipeline_parallel_size is None:
        pipeline_parallel_size = 1

    # Prefix caches are keyed by prompt content, not by the model weights that
    # produced their KV entries. TorchRL resets the cache after each weight
    # update (AsyncVLLM.reset_prefix_cache), so opting in is safe for online
    # RL, but stay conservative unless the caller explicitly opts in.
    kwargs.setdefault("enable_prefix_caching", False)

    # Set compilation flag - this controls whether vLLM will compile the model for better performance
    # Disabled by default in GRPO since it can cause issues during training
    if "compilation_config" not in kwargs:
        if compile:
            kwargs["compilation_config"] = _compilation_config(3)
        else:
            kwargs["compilation_config"] = _compilation_config(0)

    engine_args = AsyncEngineArgs(
        model=model_name,
        tensor_parallel_size=tensor_parallel_size,
        data_parallel_size=data_parallel_size,
        pipeline_parallel_size=pipeline_parallel_size,
        worker_extension_cls="torchrl.modules.llm.backends.vllm.vllm_async._AsyncvLLMWorker",
        **kwargs,
    )

    return AsyncVLLM.launch(engine_args, num_replicas)
