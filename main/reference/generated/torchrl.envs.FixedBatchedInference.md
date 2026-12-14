# FixedBatchedInference

*class*torchrl.envs.FixedBatchedInference(*policy: Callable*, *device: [device](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.device) | str*, ***, *bucket_sizes: Sequence[int] = (8, 16, 32, 64, 128)*, *select_keys: Sequence[[NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey)] | None = None*, *double_buffer: bool = True*, *add_valid_mask: bool = True*, *stream: [Stream](https://docs.pytorch.org/docs/stable/generated/torch.cuda.streams.Stream.html#torch.cuda.streams.Stream) | None = None*)[[source]](../../_modules/torchrl/envs/batched_inference.html#FixedBatchedInference)

Fixed-shape batched inference helper for [`AsyncEnvPool`](torchrl.envs.AsyncEnvPool.html#torchrl.envs.AsyncEnvPool).

Accepts variable-size observation batches from
[`async_step_and_maybe_reset_recv()`](torchrl.envs.AsyncEnvPool.html#torchrl.envs.AsyncEnvPool.async_step_and_maybe_reset_recv), pads
them to a fixed *bucket* size, and runs the policy on a dedicated CUDA
stream. Staged inputs travel through double-buffered pinned staging and a
single asynchronous H2D copy into a *persistent* per-bucket device buffer,
so the policy always sees the same shapes and, with
`double_buffer=False`, the same device pointers - making it compatible
with [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile) (stable shapes avoid recompilation) and with
manual CUDA-graph capture (stable input storage).

Only the keys the policy reads are staged and transferred: the keys are
taken from `select_keys` when provided, from `policy.in_keys` when the
policy exposes it (e.g. [`TensorDictModule`](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.nn.TensorDictModule.html#tensordict.nn.TensorDictModule)), and
fall back to every tensor key of the first batch otherwise. Tensor padding
is zero. For explicitly selected metadata, broadcast values apply to the
whole bucket and row-specific values are padded with `None`.

The helper retains reusable staging buffers but no episode-specific state,
so it is safe to reuse across collection loops.

Parameters:

- **policy** (*Callable*) - a callable that maps a batched
[`TensorDictBase`](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase) to a batched
[`TensorDictBase`](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase) (e.g. a
[`TensorDictModule`](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.nn.TensorDictModule.html#tensordict.nn.TensorDictModule)). The caller is
responsible for placing module policies on their intended device
or devices.
- **device** ([*torch.device*](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.device)*or**str*) - the device used for staged policy inputs
and CUDA streams. For policies spanning multiple devices, this is
the device on which the policy expects its input.

Keyword Arguments:

- **bucket_sizes** (*sequence**of**int*) - ascending list of batch sizes that the
helper may pad to. The smallest bucket `>= len(batch)` is chosen
on every call. Must be non-empty and strictly positive. The
largest bucket must cover the pool's `max_get`. Defaults to
`[8, 16, 32, 64, 128]`.
- **select_keys** (*sequence**of**NestedKey**,**optional*) - the keys to stage and
transfer to the device. Defaults to `policy.in_keys` when
available, otherwise all tensor keys of the first batch.
- **double_buffer** (*bool*) - when `True` (default), two pinned staging
buffers and two persistent device buffers are maintained per
bucket so that the CPU can write batch N+1 while the GPU reads
batch N. Set to `False` to keep a single buffer per bucket:
CPU and GPU serialize, but every call then reuses the same device
storage, which is what manual CUDA-graph capture of the policy
requires.
- **add_valid_mask** (*bool*) - when `True` (default), a boolean tensor
`"valid_mask"` is added to the device batch before calling the
policy. Rows corresponding to real observations are `True`;
padding rows are `False`. The key is stripped from the output
returned to the caller.
- **stream** ([*torch.cuda.Stream*](https://docs.pytorch.org/docs/stable/generated/torch.cuda.Stream_class.html#torch.cuda.Stream)*or**None*) - CUDA stream to use for the policy
forward pass (the *compute* stream). `None` (default) creates a
fresh dedicated stream on *device*. A separate internal copy stream
is always created for the async H2D transfer. Ignored when
*device* is CPU.

Note

The returned tensordict carries the policy outputs and the input batch's
non-tensor metadata, including nested entries and routing keys such as
`"env_index"`. Policy outputs take precedence over conflicting metadata
except for the input routing ID. Nested metadata is restored where its
batch dimensions match the output group's leading dimensions and cover
all of its batch axes. Staged inputs are only returned when declared in
`policy.out_keys`. Outputs that alias a reusable CUDA input buffer are
copied so they remain valid across calls.

Note

In the synchronous `recv -> helper -> send` loop the caller
typically synchronizes to bring actions back to the CPU before
sending, so double buffering mainly overlaps the CPU staging write
with the previous forward pass; full H2D/compute/D2H overlap requires
a pipelined consumer.

Note

Initialisation is *lazy*: staging and device buffers and CUDA events
are allocated from the first incoming batch, so no spec information
needs to be provided up front.

Examples

```
>>> import torch
>>> from tensordict import TensorDict
>>> from tensordict.nn import TensorDictModule
>>> from torchrl.envs import FixedBatchedInference
>>> policy = TensorDictModule(
... torch.nn.Linear(4, 2),
... in_keys=["observation"],
... out_keys=["action"],
... )
>>> helper = FixedBatchedInference(
... policy, device="cpu", bucket_sizes=[8]
... )
>>> batch = TensorDict(
... {"observation": torch.randn(3, 4)}, batch_size=[3]
... )
>>> result = helper(batch)
>>> assert result.batch_size == torch.Size([3])
>>> assert result["action"].shape == torch.Size([3, 2])
```

close() → None[[source]](../../_modules/torchrl/envs/batched_inference.html#FixedBatchedInference.close)

Release staging and device buffers and CUDA events.

Call this (or use the helper as a context manager) when the collection
loop finishes to free pinned and device memory promptly.