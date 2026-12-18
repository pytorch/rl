# ReplayBufferEnsemble

*class*torchrl.data.ReplayBufferEnsemble(**args*, *use_ray_service=False*, *service_backend=None*, *service_backend_options=None*, ***kwargs*)

Sample multiple replay buffers through one interface.

Use this to mix data sources, such as demonstrations and online experience,
while keeping separate storage and samplers. Pass replay buffers or explicit
storage, sampler and writer ensembles. Enable writes with `routing_key`
or `routing_dim`; otherwise, write to each member directly.

Parameters:

**rbs** (*sequence**of*[*ReplayBuffer*](torchrl.data.ReplayBuffer.html#torchrl.data.ReplayBuffer)*,**optional*) - member buffers, in sampling
and routing order. Omit when supplying component ensembles.

Keyword Arguments:

- **storages** ([*StorageEnsemble*](torchrl.data.replay_buffers.StorageEnsemble.html#torchrl.data.replay_buffers.StorageEnsemble)*,**optional*) - the ensemble of storages, if the replay
buffers are not passed.
- **samplers** ([*SamplerEnsemble*](torchrl.data.replay_buffers.SamplerEnsemble.html#torchrl.data.replay_buffers.SamplerEnsemble)*,**optional*) - the ensemble of samplers, if the replay
buffers are not passed.
- **writers** ([*WriterEnsemble*](torchrl.data.replay_buffers.WriterEnsemble.html#torchrl.data.replay_buffers.WriterEnsemble)*,**optional*) - the ensemble of writers, if the replay
buffers are not passed.
- **transform** ([*Transform*](torchrl.envs.transforms.Transform.html#torchrl.envs.transforms.Transform)*,**optional*) - applied after member transforms and
collation. Defaults to `None`. Member transforms come from the
supplied buffers or `StorageEnsemble`.
- **batch_size** (*int**,**optional*) - the batch-size to use during sampling.
- **collate_fn** (*callable**,**optional*) - the function to use to collate the
data after each individual collate_fn has been called and the data
is placed in a list (along with the buffer id).
- **collate_fns** ([*list*](torchrl.services.RayService.html#torchrl.services.RayService.list)*of**callables**,**optional*) - collate_fn of each nested
replay buffer. Retrieved from the [`ReplayBuffer`](torchrl.data.ReplayBuffer.html#torchrl.data.ReplayBuffer) instances
if not provided.
- **p** (list of float, Tensor, or `"sampleable"`, optional) - relative
weights of each replay buffer. `"sampleable"` dynamically
weights members by their available records or slice windows and
excludes members that are not ready.
- **sample_from_all** (*bool**,**optional*) - sample every member; exclusive with
`p`. Defaults to `False`.
- **num_buffer_sampled** (*int**,**optional*) - members drawn according to `p`.
Defaults to `None` (the number of members). Ignored when
`sample_from_all=True`.
- **routing_key** (*NestedKey**,**optional*) - key containing a member id for each
record. Records are written to each member in input order.
Defaults to `None`.
- **routing_dim** (*int**,**optional*) - batch dimension whose entries correspond
to ensemble members. The dimension size must equal the number of
members. Exclusive with `routing_key`. Defaults to `None`.
- **routing_mode** (*str**,**optional*) - `"id"` routes each record to one member;
`"mask"` copies it to every member marked `True` in a boolean
mask of shape `[*batch_size, num_members]`. The mask is not stored.
For slice sampling of partial trajectories, use
`SliceSampler(fragmented=True)` to avoid crossing gaps.
Defaults to `"id"`.
- **fractions** (*sequence**of*[*float*](torchrl.data.llm.TopKRewardSelector.html#torchrl.data.llm.TopKRewardSelector.float)*or*[*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*,**optional*) - fixed batch shares,
one nonnegative value per member, summing to 1. Returns a flat batch
ordered by member, with member ids and local indices. Counts are
rounded as described in `SamplerEnsemble`.
Members with a positive quota must be nonempty; undersized members
repeat records. Outputs must have matching keys after member
transforms, and are concatenated without `collate_fn`.
Assign a new value to change future batches; prefetched batches
retain their original shares. Checkpoints preserve this setting.
Exclusive with `p`, `sample_from_all` and `num_buffer_sampled`.
Defaults to `None` (sample using the other strategies).
- **generator** ([*torch.Generator*](https://docs.pytorch.org/docs/stable/generated/torch.Generator.html#torch.Generator)*,**optional*) - sampling generator, independent
of transform randomness. Defaults to `None` (global generator).
- **shared** (*bool**,**optional*) - whether the buffer will be shared using multiprocessing or not.
Defaults to `False`.
- **delayed_init** (*bool**,**optional*) - whether to initialize storage, writer, sampler and transform
the first time the buffer is used rather than during construction.
This is useful when the replay buffer needs to be pickled and sent to remote workers,
particularly when using transforms with modules that require gradients.
If not specified, defaults to `True` when `transform_factory` is provided,
and `False` otherwise.

Examples

Sample one quarter demonstrations and three quarters online experience:

```
>>> import torch
>>> from tensordict import TensorDict
>>> from torchrl.data import LazyTensorStorage, ReplayBufferEnsemble, TensorDictReplayBuffer
>>> demo, online = [
... TensorDictReplayBuffer(storage=LazyTensorStorage(8)) for _ in range(2)
... ]
>>> _ = demo.extend(TensorDict(observation=torch.zeros(4, 3), batch_size=[4]))
>>> _ = online.extend(TensorDict(observation=torch.ones(4, 3), batch_size=[4]))
>>> replay = ReplayBufferEnsemble(demo, online, fractions=[0.25, 0.75])
>>> batch = replay.sample(8)
>>> batch["index", "buffer_ids"].tolist()
[0, 0, 1, 1, 1, 1, 1, 1]
>>> batch["observation"][:, 0].tolist()
[0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
```

add(*data: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)*) → [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)[[source]](../../_modules/torchrl/data/replay_buffers/replay_buffers/ensemble.html#ReplayBufferEnsemble.add)

Routes one record through `routing_key` and returns its metadata.

append_transform(*transform: [Transform](torchrl.envs.transforms.Transform.html#torchrl.envs.transforms.Transform)*, ***, *invert: bool = False*) → [ReplayBuffer](torchrl.data.ReplayBuffer.html#torchrl.data.ReplayBuffer)

Appends transform at the end.

Transforms are applied in order when sample is called.

Parameters:

**transform** ([*Transform*](torchrl.envs.transforms.Transform.html#torchrl.envs.transforms.Transform)) - The transform to be appended

Keyword Arguments:

**invert** (*bool**,**optional*) - if `True`, the transform will be inverted (forward calls will be called
during writing and inverse calls during reading). Defaults to `False`.

Example

```
>>> rb = ReplayBuffer(storage=LazyMemmapStorage(10), batch_size=4)
>>> data = TensorDict({"a": torch.zeros(10)}, [10])
>>> def t(data):
... data += 1
... return data
>>> rb.append_transform(t, invert=True)
>>> rb.extend(data)
>>> assert (data == 1).all()
```

as_dataset(***, *num_batches: int | None = None*) → [ReplayBufferDataset](torchrl.data.ReplayBufferDataset.html#torchrl.data.ReplayBufferDataset)

Returns a [`torch.utils.data.IterableDataset`](https://docs.pytorch.org/docs/stable/utils/data.html#torch.utils.data.IterableDataset) streaming batches from this buffer.

See [`ReplayBufferDataset`](torchrl.data.ReplayBufferDataset.html#torchrl.data.ReplayBufferDataset) for the DataLoader
worker semantics.

Keyword Arguments:

**num_batches** (*int**or**None**,**optional*) - number of batches yielded by
one iterator, shared between DataLoader workers. `None`
streams batches until the sampler runs out. Defaults to
`None`.

Examples

```
>>> import torch
>>> from torch.utils.data import DataLoader
>>> from torchrl.data import LazyTensorStorage, ReplayBuffer, tensordict_collate
>>> rb = ReplayBuffer(storage=LazyTensorStorage(100), batch_size=8)
>>> _ = rb.extend(torch.arange(100))
>>> loader = DataLoader(
... rb.as_dataset(num_batches=4),
... batch_size=None,
... num_workers=2,
... collate_fn=tensordict_collate,
... )
>>> [batch.shape for batch in loader]
[torch.Size([8]), torch.Size([8]), torch.Size([8]), torch.Size([8])]
```

*classmethod*as_remote(*remote_config=None*)

Creates an instance of a remote ray class.

Parameters:

- **cls** (*Python Class*) - class to be remotely instantiated.
- **remote_config** (*dict*) - the quantity of CPU cores to reserve for this class.
Defaults to torchrl.collectors.distributed.ray.DEFAULT_REMOTE_CLASS_CONFIG.

Returns:

A function that creates ray remote class instances.

*property*batch_size

The batch size of the replay buffer.

The batch size can be overridden by setting the batch_size parameter in the `sample()` method.

It defines both the number of samples returned by `sample()` and the number of samples that are
yielded by the [`ReplayBuffer`](torchrl.data.ReplayBuffer.html#torchrl.data.ReplayBuffer) iterator.

can_sample(*batch_size: int | None = None*) → bool

Returns whether the replay buffer can serve a sample batch.

Parameters:

**batch_size** (*int**,**optional*) - requested batch size. Defaults to the
batch size configured on the replay buffer.

client() → T

Return `self` for the zero-overhead direct backend.

dump(**args*, ***kwargs*)

Alias for `dumps()`.

dumps(*path*)

Saves the replay buffer on disk at the specified path.

Parameters:

**path** (*Path**or**str*) - path where to save the replay buffer.

Examples

```
>>> import tempfile
>>> import tqdm
>>> from torchrl.data import LazyMemmapStorage, TensorDictReplayBuffer
>>> from torchrl.data.replay_buffers.samplers import PrioritizedSampler, RandomSampler
>>> import torch
>>> from tensordict import TensorDict
>>> # Build and populate the replay buffer
>>> S = 1_000_000
>>> sampler = PrioritizedSampler(S, 1.1, 1.0)
>>> # sampler = RandomSampler()
>>> storage = LazyMemmapStorage(S)
>>> rb = TensorDictReplayBuffer(storage=storage, sampler=sampler)
>>>
>>> for _ in tqdm.tqdm(range(100)):
... td = TensorDict({"obs": torch.randn(100, 3, 4), "next": {"obs": torch.randn(100, 3, 4)}, "td_error": torch.rand(100)}, [100])
... rb.extend(td)
... sample = rb.sample(32)
... rb.update_tensordict_priority(sample)
>>> # save and load the buffer
>>> with tempfile.TemporaryDirectory() as tmpdir:
... rb.dumps(tmpdir)
...
... sampler = PrioritizedSampler(S, 1.1, 1.0)
... # sampler = RandomSampler()
... storage = LazyMemmapStorage(S)
... rb_load = TensorDictReplayBuffer(storage=storage, sampler=sampler)
... rb_load.loads(tmpdir)
... assert len(rb) == len(rb_load)
```

empty(*empty_write_count: bool = True*)

Empties the replay buffer and reset cursor to 0.

Parameters:

**empty_write_count** (*bool**,**optional*) - Whether to empty the write_count attribute. Defaults to True.

end_streams(***, *end_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) = ('next', 'done')*, *terminated_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) | None = ('next', 'terminated')*, *truncated_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) | None = ('next', 'truncated')*) → None[[source]](../../_modules/torchrl/data/replay_buffers/replay_buffers/ensemble.html#ReplayBufferEnsemble.end_streams)

Close each member's current stream before restarted producers append.

Each member must hold one chronological stream in a one-dimensional
tensor storage, with a generation-tracking round-robin writer and a
`SliceSampler` (including `StreamingSliceSampler`) configured
to read `end_key`. A sampler with a `traj_key` is accepted only when
every record of the member carries the same trajectory id (a per-stream
key such as the environment index); with distinct ids, restarted
producers may reuse old ones and the call raises.

Pending samples and conditional updates finish before tail selection.
Tail patches keep write counts and slot generations unchanged. Existing
terminal/truncated flags are preserved; unfinished tails become done and,
when the field exists, truncated. Uniform boundary caches and unfinished
fresh windows are reset. Completed fresh windows and previously prefetched
results retain their order; those results precede this operation.

Quiesce collection before calling this method and until it returns.
Empty members are skipped. Unsupported members are rejected before any
tail is changed.

Keyword Arguments:

- **end_key** (*NestedKey**,**optional*) - Stored boolean boundary field and
sampler end key. Defaults to `("next", "done")`.
- **terminated_key** (*NestedKey**or**None**,**optional*) - Stored terminal field,
never modified. Missing fields are treated as false. Defaults
to `("next", "terminated")`.
- **truncated_key** (*NestedKey**or**None**,**optional*) - Existing boolean field
to set for unfinished nonterminal tails. `None` disables this
patch. Defaults to `("next", "truncated")`.

Examples

```
>>> import torch
>>> from tensordict import TensorDict
>>> from torchrl.data import (
... LazyTensorStorage, ReplayBufferEnsemble, SliceSampler,
... TensorDictReplayBuffer, TensorDictRoundRobinWriter,
... )
>>> member = TensorDictReplayBuffer(
... storage=LazyTensorStorage(8), sampler=SliceSampler(slice_len=2, end_key=("next", "done")),
... writer=TensorDictRoundRobinWriter(track_generations=True),
... )
>>> _ = member.extend(TensorDict({("next", "done"): torch.zeros(3, 1, dtype=torch.bool)}, [3]))
>>> replay = ReplayBufferEnsemble(member)
>>> replay.end_streams()
>>> member[:]["next", "done"].flatten().tolist()
[False, False, True]
```

export(*exporter: [ReplayDatasetExporter](torchrl.data.datasets.ReplayDatasetExporter.html#torchrl.data.datasets.ReplayDatasetExporter)[T]*, */*, ***, *trajectory_key: NestedKey | None = None*, *step_key: NestedKey | None = None*) → T

Convert stored replay data to an external dataset.

The exporter receives a finite, map-style dataset with one item per
storage entry. Entries are read in physical storage order by default.
Storage dimensions are flattened, while each item's remaining batch
and feature dimensions are preserved. The values are the stored values,
before sampling transforms are applied.

Pass both `trajectory_key` and `step_key` to group entries by
trajectory identifier and order each group by step number. Groups are
ordered by increasing trajectory identifier. All stored entries are
retained, including partially stored trajectories. Each key must hold
one integer per entry, step numbers must be non-negative, and each
trajectory/step pair must be unique. Use identifiers that distinguish
episodes across all producers contributing to the buffer.

Export waits for pending buffer work and runs synchronously. Storage
reads and writes through the buffer that begin during conversion wait
for the exporter to finish.

Buffers configured with `shared=True` require CPU-backed data for
export. Accelerator-backed data can be exported from unshared buffers.

Parameters:

**exporter** ([*ReplayDatasetExporter*](torchrl.data.datasets.ReplayDatasetExporter.html#torchrl.data.datasets.ReplayDatasetExporter)) - object implementing
`to_external(dataset)`. It converts the dataset to the
external library's native representation and must support
the storage's item types and shapes. It completes all reads
of the input dataset before returning. The returned data must
be independent of subsequent replay-buffer writes.

Keyword Arguments:

- **trajectory_key** (*NestedKey**or**None**,**optional*) - stored trajectory
identifier used to group entries. Supply together with
`step_key` for episodic ordering. Defaults to `None`.
- **step_key** (*NestedKey**or**None**,**optional*) - stored step number used to
order entries within each trajectory. Supply together with
`trajectory_key`. Defaults to `None`.

Returns:

The native external dataset returned by the exporter. Use the
external library's methods to save or publish it.

Examples

```
>>> import torch
>>> from tensordict import TensorDict
>>> from torchrl.data import LazyTensorStorage, ReplayBuffer
>>> class ColumnExporter:
... def to_external(self, dataset):
... return torch.stack([dataset[i]["observation"] for i in range(len(dataset))])
>>> rb = ReplayBuffer(storage=LazyTensorStorage(4))
>>> _ = rb.extend(TensorDict({
... "observation": torch.tensor([11, 1, 10, 0]),
... ("collector", "traj_ids"): torch.tensor([1, 0, 1, 0]),
... "step_count": torch.tensor([1, 1, 0, 0]),
... }, batch_size=[4]))
>>> rb.export(ColumnExporter()).tolist()
[11, 1, 10, 0]
>>> rb.export(
... ColumnExporter(),
... trajectory_key=("collector", "traj_ids"),
... step_key="step_count",
... ).tolist()
[0, 1, 10, 11]
```

extend(*data: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)*, ***, *update_priority: bool | None = None*) → [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)[[source]](../../_modules/torchrl/data/replay_buffers/replay_buffers/ensemble.html#ReplayBufferEnsemble.extend)

Write records to members and return their addresses.

Returns `buffer_ids`, local `index` values, and `index_generation`
when all writers track generations. The shape is `[records]` for id
routing or `[records, members]` for mask routing.

In mask mode, `present` marks stored copies; absent copies have index
`-1`. Routed updates skip absent copies and apply each patch to all
present copies. Filter by `present` before indexing storage directly.

Examples

```
>>> import torch
>>> from tensordict import TensorDict
>>> from torchrl.data import (
... LazyTensorStorage, ReplayBufferEnsemble, TensorDictReplayBuffer,
... TensorDictRoundRobinWriter,
... )
>>> demo, online = (
... TensorDictReplayBuffer(
... storage=LazyTensorStorage(8),
... writer=TensorDictRoundRobinWriter(track_generations=True),
... )
... for _ in range(2)
... )
>>> rb = ReplayBufferEnsemble(demo, online, routing_key="route", routing_mode="mask")
>>> intervention = torch.tensor([True, False, True])
>>> data = TensorDict(
... {"reward": torch.zeros(3), "route": torch.stack([intervention, torch.ones(3, dtype=torch.bool)], -1)},
... [3],
... )
>>> addresses = rb.extend(data)
>>> addresses["index"].tolist()
[[0, 0], [-1, 1], [1, 2]]
>>> result = rb.update_if_present(
... index=addresses.select("buffer_ids", "index", "present"),
... generation=addresses["index_generation"],
... patch={"reward": torch.tensor([1.0, 0.0, 1.0])},
... )
>>> demo[:]["reward"].tolist(), online[:]["reward"].tolist()
([1.0, 1.0], [1.0, 0.0, 1.0])
```

*property*fractions*: [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) | None*

The share of each batch taken from each member, or None.

Assign a new value between batches to change the mix.

*property*initialized*: bool*

Whether the replay buffer has been initialized.

insert_transform(*index: int*, *transform: [Transform](torchrl.envs.transforms.Transform.html#torchrl.envs.transforms.Transform)*, ***, *invert: bool = False*) → [ReplayBuffer](torchrl.data.ReplayBuffer.html#torchrl.data.ReplayBuffer)

Inserts transform.

Transforms are executed in order when sample is called.

Parameters:

- **index** (*int*) - Position to insert the transform.
- **transform** ([*Transform*](torchrl.envs.transforms.Transform.html#torchrl.envs.transforms.Transform)) - The transform to be appended

Keyword Arguments:

**invert** (*bool**,**optional*) - if `True`, the transform will be inverted (forward calls will be called
during writing and inverse calls during reading). Defaults to `False`.

*property*is_alive*: bool*

Whether this direct replay buffer remains available.

load(**args*, ***kwargs*)

Alias for `loads()`.

loads(*path*)

Loads a replay buffer state at the given path.

The buffer should have matching components and be saved using `dumps()`.

Parameters:

**path** (*Path**or**str*) - path where the replay buffer was saved.

See `dumps()` for more info.

next()

Returns the next item in the replay buffer.

This method is used to iterate over the replay buffer in contexts where __iter__ is not available,
such as `RayReplayBuffer`.

query(*predicate: Callable[[[Trajectory](torchrl.data.Trajectory.html#torchrl.data.Trajectory)], bool] | None = None*, ***, *trajectory_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) | None = None*) → list[[Trajectory](torchrl.data.Trajectory.html#torchrl.data.Trajectory)]

Filters the stored trajectories with a query predicate.

Splits the buffer content into trajectories (see
`iter_trajectories()`) and
returns those matching the predicate as
[`Trajectory`](torchrl.data.Trajectory.html#torchrl.data.Trajectory) views.

Parameters:

**predicate** (*Callable**[**[*[*Trajectory*](torchrl.data.Trajectory.html#torchrl.data.Trajectory)*]**,**bool**]**,**optional*) - a
[`TrajectoryPredicate`](torchrl.data.TrajectoryPredicate.html#torchrl.data.TrajectoryPredicate)
built from `traj`, or
any callable mapping a trajectory to a boolean. Defaults to
None (return all trajectories).

Keyword Arguments:

**trajectory_key** (*NestedKey**,**optional*) - entry holding
per-transition trajectory ids. Defaults to None
(auto-detection from `("collector", "traj_ids")`,
`"traj_ids"`, `"episode"` or the done/terminated/truncated
flags).

Returns:

A list of matching trajectory views, ordered chronologically
(oldest trajectory first; for multi-dimensional storages, grouped
by batch coordinate).

The trajectory boundaries are computed from the stored (untransformed)
data with the same machinery
[`SliceSampler`](torchrl.data.replay_buffers.SliceSampler.html#torchrl.data.replay_buffers.SliceSampler) uses, so
samplers and queries always agree on where trajectories start and
stop. This includes storages with `ndim > 1` (e.g.
`LazyTensorStorage(..., ndim=2)` holding `[B, T]` batches), whose
trajectories are recovered per batch coordinate.

Predicates built from `traj`
report the keys they read via
`required_keys()`;
evaluation then only fetches those entries from the storage and only
runs the transforms that can affect them. Matching trajectories are
extracted in full with the complete transform chain applied, so
predicates and results see the same values a sampler would produce.
Opaque callables are evaluated against the fully transformed content.

Note

Once the buffer has wrapped around (it is at capacity and older
entries have been overwritten), the oldest trajectory may have
lost its first transitions to overwriting and will appear
truncated at the front. A trajectory written across the wrap
point is followed through it and returned whole, in time order.

Examples

```
>>> from torchrl.data import traj
>>> good_trajs = rb.query((traj.reward.sum() > 100) & (traj.length >= 50))
>>> observations = good_trajs[0].observation
```

read_all_in_order(*end: int | None = None*) → Any

Read storage contents in physical order.

This is equivalent to `rb[:]` when `end` is `None`.

Parameters:

**end** (*int**,**optional*) - Number of leading storage entries to read.
Defaults to the entire storage slice.

Returns:

A storage slice containing entries `[:end]`.

register_load_hook(*hook: Callable[[Any], Any]*)

Registers a load hook for the storage.

Note

Hooks are currently not serialized when saving a replay buffer: they must
be manually re-initialized every time the buffer is created.

register_save_hook(*hook: Callable[[Any], Any]*)

Registers a save hook for the storage.

Note

Hooks are currently not serialized when saving a replay buffer: they must
be manually re-initialized every time the buffer is created.

sample(*batch_size: int | None = None*, *return_info: bool = False*, ***, *wait: bool = False*, *timeout: float | None = None*, *cancel_event: Any | None = None*) → Any

Samples a batch of data from the replay buffer.

Uses Sampler to sample indices, and retrieves them from Storage.

Parameters:

- **batch_size** (*int**,**optional*) - size of data to be collected. If none
is provided, this method will sample a batch-size as indicated
by the sampler.
- **return_info** (*bool*) - whether to return info. If True, the result
is a tuple (data, info). If False, the result is the data.
- **wait** (*bool**,**optional*) - if `True`, wait for enough replay items
instead of failing immediately. Defaults to `False`. This is
an advisory readiness check, not a reservation: another
consuming sampler can claim the records before this call
samples them.
- **timeout** (*float**,**optional*) - maximum number of seconds to wait when
`wait=True`. `None` waits indefinitely.
- **cancel_event** (*optional*) - event-like object exposing `is_set()`.
Setting it cancels a blocking sample.

Returns:

A batch of data selected in the replay buffer.
A tuple containing this batch and info if return_info flag is set to True.

*property*sampler*: [Sampler](torchrl.data.replay_buffers.Sampler.html#torchrl.data.replay_buffers.Sampler)*

The sampler of the replay buffer.

The sampler must be an instance of [`Sampler`](torchrl.data.replay_buffers.Sampler.html#torchrl.data.replay_buffers.Sampler).

save(**args*, ***kwargs*)

Alias for `dumps()`.

*property*service_backend*: str*

The canonical deployment backend for this replay buffer.

set_(*key*, *value*)

Sets the value of a key across the entire replay buffer in-place.

Parameters:

- **key** (*NestedKey*) - the key to set.
- **value** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) - the value to write.

Returns:

self

set_at_(*key*, *value*, *index*)

Sets the value of a key at specified indices in the replay buffer.

Parameters:

- **key** (*NestedKey*) - the key to set.
- **value** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) - the value to write.
- **index** - the indices where to write the value.

Returns:

self

set_sampler(*sampler: [Sampler](torchrl.data.replay_buffers.Sampler.html#torchrl.data.replay_buffers.Sampler)*)

Sets a new sampler in the replay buffer and returns the previous sampler.

set_storage(*storage: [Storage](torchrl.data.replay_buffers.Storage.html#torchrl.data.replay_buffers.Storage)*, *collate_fn: Callable | None = None*)

Sets a new storage in the replay buffer and returns the previous storage.

Parameters:

- **storage** ([*Storage*](torchrl.data.replay_buffers.Storage.html#torchrl.data.replay_buffers.Storage)) - the new storage for the buffer.
- **collate_fn** (*callable**,**optional*) - if provided, the collate_fn is set to this
value. Otherwise it is reset to a default value.

set_writer(*writer: [Writer](torchrl.data.replay_buffers.Writer.html#torchrl.data.replay_buffers.Writer)*)

Sets a new writer in the replay buffer and returns the previous writer.

shutdown(*timeout: float | None = None*) → None

Wait for pending replay work and close this direct replay buffer.

Pending prefetched samples and asynchronous conditional updates are
allowed to finish before their executors are closed. Any background
exception is re-raised after both executors have been shut down.
Repeated calls are safe.

start() → T

Return this already-started direct replay buffer.

stats() → dict[str, int | float | bool][[source]](../../_modules/torchrl/data/replay_buffers/replay_buffers/ensemble.html#ReplayBufferEnsemble.stats)

Returns aggregate scalar statistics across ensemble members.

*property*storage*: [Storage](torchrl.data.replay_buffers.Storage.html#torchrl.data.replay_buffers.Storage)*

The storage of the replay buffer.

The storage must be an instance of [`Storage`](torchrl.data.replay_buffers.Storage.html#torchrl.data.replay_buffers.Storage).

submit_update_if_present(***, *index: [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*, *generation: [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*, *patch: Mapping[[NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey), [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)] | [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)*, *version_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) | None = None*, *version: int | [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) | None = None*, *require_newer: bool = False*) → Future[[ConditionalUpdateResult](torchrl.data.ConditionalUpdateResult.html#torchrl.data.ConditionalUpdateResult)]

Submits an ordered conditional update on a background thread.

The update runs after all samples that were already prefetched when
this method was called. Samples prefetched after this call wait for
the update, while unrelated prefetch work remains parallel. Multiple
submitted updates execute in submission order.

Inputs are retained by reference until the returned future completes.
Callers must not mutate `index`, `generation`, `patch` or
`version` in that interval. In particular, values backed by static
CUDA-graph output buffers must be cloned before submission.

CUDA inputs destined for a CPU storage are copied to pinned host memory
on their current stream when this method is called, and the background
update waits for those copies. Work enqueued on the stream afterwards
therefore does not delay the update or the samples that depend on it.

Keyword arguments have the same meaning as in
`update_if_present()`.

Returns:

A `concurrent.futures.Future` whose result is the
[`ConditionalUpdateResult`](torchrl.data.ConditionalUpdateResult.html#torchrl.data.ConditionalUpdateResult) returned by
`update_if_present()`.

Examples

```
>>> import torch
>>> from tensordict import TensorDict
>>> from torchrl.data import (
... LazyTensorStorage,
... TensorDictReplayBuffer,
... TensorDictRoundRobinWriter,
... )
>>> rb = TensorDictReplayBuffer(
... storage=LazyTensorStorage(4),
... writer=TensorDictRoundRobinWriter(track_generations=True),
... )
>>> index = rb.extend(
... TensorDict({"value": torch.zeros(4)}, batch_size=[4])
... )
>>> generation = rb.writer.generations_of(index)
>>> future = rb.submit_update_if_present(
... index=index,
... generation=generation,
... patch={"value": torch.ones(4)},
... )
>>> future.result().updated_count
4
>>> rb.shutdown()
```

synchronize() → None

Wait for pending samples and asynchronous updates.

Prefetched results remain queued and are returned by subsequent calls
to `sample()` in the same order. Background exceptions are
propagated to the caller.

*property*transform*: [Transform](torchrl.envs.transforms.Transform.html#torchrl.envs.transforms.Transform)*

The transform of the replay buffer.

The transform must be an instance of [`Transform`](torchrl.envs.transforms.Transform.html#torchrl.envs.transforms.Transform).

update_(*input_dict_or_td*, *clone=False*, ***, *keys_to_update=None*)

Updates the replay buffer in-place with the given dict or TensorDict.

Parameters:

- **input_dict_or_td** (*dict**or**TensorDictBase*) - the data to update with.
- **clone** (*bool**,**optional*) - whether to clone the values before writing.
Defaults to `False`.
- **keys_to_update** (*sequence**of**NestedKey**,**optional*) - if provided, only
these keys will be updated.

Returns:

self

update_if_present(***, *index: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)*, *generation: [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*, *patch: Mapping[[NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey), [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)] | [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)*, *version_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) | None = None*, *version: int | [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) | None = None*, *require_newer: bool = False*) → [ConditionalUpdateResult](torchrl.data.ConditionalUpdateResult.html#torchrl.data.ConditionalUpdateResult)[[source]](../../_modules/torchrl/data/replay_buffers/replay_buffers/ensemble.html#ReplayBufferEnsemble.update_if_present)

Routes a conditional update to the member named by each handle.

The patch moves to the members' common storage device once, before the
records are grouped by member, so the per-member updates never copy
across devices.

update_priority(*index: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase) | [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*, *priority: float | [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*) → None[[source]](../../_modules/torchrl/data/replay_buffers/replay_buffers/ensemble.html#ReplayBufferEnsemble.update_priority)

Sends new priorities to the members that hold the records.

Members without a prioritized sampler are skipped. With fractions set,
each member's share of a batch is fixed, so priorities only change
sampling inside a member.

Parameters:

- **index** (*TensorDictBase**or*[*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) - record addresses, such
as the "index" entry of a sampled batch or the result of
extend. Rows marked False in an optional "present" entry are
skipped. A plain tensor index, without member addresses, is
passed to the ensemble's sampler as before.
- **priority** (*float**or*[*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) - the new priorities, one value
for all records or one per record.

Examples

```
>>> import torch
>>> from tensordict import TensorDict
>>> from torchrl.data import (
... LazyTensorStorage, PrioritizedSampler, ReplayBufferEnsemble,
... TensorDictReplayBuffer,
... )
>>> demo = TensorDictReplayBuffer(
... storage=LazyTensorStorage(8), sampler=PrioritizedSampler(8, alpha=1.0, beta=0.5)
... )
>>> online = TensorDictReplayBuffer(storage=LazyTensorStorage(8))
>>> rb = ReplayBufferEnsemble(demo, online, routing_key="route")
>>> _ = rb.extend(TensorDict({"obs": torch.arange(4), "route": torch.tensor([0, 0, 1, 1])}, [4]))
>>> index = TensorDict({"buffer_ids": torch.tensor([0]), "index": torch.tensor([1])}, [1])
>>> rb.update_priority(index, torch.tensor([1e4]))
>>> (demo.sample(100)["obs"] == 1).float().mean() > 0.9
tensor(True)
```

update_tensordict_priority(*data: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)*) → None[[source]](../../_modules/torchrl/data/replay_buffers/replay_buffers/ensemble.html#ReplayBufferEnsemble.update_tensordict_priority)

Updates each member's priorities from a sampled batch.

Each row goes to the member it was sampled from, which reads its own
priority key. Plain ReplayBuffer members read "td_error". Members
without a prioritized sampler are skipped. Works with flat batches and
with the default stacked layout.

Parameters:

**data** (*TensorDictBase*) - a batch from sample, with the priorities
the loss wrote into it (for instance "td_error").

Examples

```
>>> import torch
>>> from tensordict import TensorDict
>>> from torchrl.data import (
... LazyTensorStorage, PrioritizedSampler, ReplayBufferEnsemble,
... TensorDictReplayBuffer,
... )
>>> demo = TensorDictReplayBuffer(
... storage=LazyTensorStorage(8), sampler=PrioritizedSampler(8, alpha=0.6, beta=0.4)
... )
>>> online = TensorDictReplayBuffer(storage=LazyTensorStorage(8))
>>> rb = ReplayBufferEnsemble(demo, online, routing_key="route", sample_from_all=True)
>>> _ = rb.extend(TensorDict({"obs": torch.arange(8), "route": torch.arange(8) // 4}, [8]))
>>> batch = rb.sample(4)
>>> _ = batch.set("td_error", torch.rand(batch.shape))
>>> rb.update_tensordict_priority(batch)
```

wait_until_sampleable(*min_items: int | None = None*, *timeout: float | None = None*, *cancel_event: Any | None = None*) → bool

Waits until the replay buffer can serve a sample batch.

Parameters:

- **min_items** (*int**,**optional*) - requested sample batch size. Defaults to
the batch size configured on the replay buffer.
- **timeout** (*float**,**optional*) - maximum number of seconds to wait.
`None` waits indefinitely.
- **cancel_event** (*optional*) - event-like object exposing `is_set()`.
The wait returns `False` when the event is set.

Returns:

`True` when the requested batch can be sampled and `False`
after a timeout or cancellation.

Raises:

**RuntimeError** - if no batch size is available or the replay buffer
 is shut down while waiting.

Examples

```
>>> import threading
>>> import torch
>>> from torchrl.data import ListStorage, ReplayBuffer
>>> rb = ReplayBuffer(storage=ListStorage(4), batch_size=2)
>>> writer = threading.Thread(target=rb.extend, args=(torch.arange(2),))
>>> writer.start()
>>> rb.wait_until_sampleable(timeout=1.0)
True
>>> writer.join()
```

write_all(*data: Any*, *end: int | None = None*) → None

Write data back to storage in physical order.

This is equivalent to `rb[:end] = data`. If `end` is `None`,
`end` defaults to `data.shape[0]` for tensor collections and
`len(data)` otherwise. If `data` spans the full storage, this is
equivalent to `rb[:] = data`.

Parameters:

- **data** - Data to write to storage.
- **end** (*int**,**optional*) - Number of leading storage entries to update.
Defaults to `data.shape[0]` for tensor collections and
`len(data)` otherwise.

*property*write_count*: int*

The total number of items written so far in the buffer through add and extend.

*property*writer*: [Writer](torchrl.data.replay_buffers.Writer.html#torchrl.data.replay_buffers.Writer)*

The writer of the replay buffer.

The writer must be an instance of [`Writer`](torchrl.data.replay_buffers.Writer.html#torchrl.data.replay_buffers.Writer).