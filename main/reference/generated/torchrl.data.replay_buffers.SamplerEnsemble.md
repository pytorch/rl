# SamplerEnsemble

*class*torchrl.data.replay_buffers.SamplerEnsemble(**args*, ***kwargs*)

An ensemble of samplers.

This class is designed to work with [`ReplayBufferEnsemble`](torchrl.data.ReplayBufferEnsemble.html#torchrl.data.ReplayBufferEnsemble).
It contains the samplers as well as the sampling strategy hyperparameters.

Parameters:

**samplers** (*sequence**of*[*Sampler*](torchrl.data.replay_buffers.Sampler.html#torchrl.data.replay_buffers.Sampler)) - the samplers to make the composite sampler.

Keyword Arguments:

- **p** (list, tensor of probabilities, or `"sampleable"`, optional) - if
provided, indicates the weights of each dataset during sampling.
`"sampleable"` recomputes weights from the number of records or
valid slice windows currently available in each member and excludes
members that cannot provide a batch.
- **sample_from_all** (*bool**,**optional*) - if `True`, each dataset will be sampled
from. This is not compatible with the `p` argument. Defaults to `False`.
- **num_buffer_sampled** (*int**,**optional*) - the number of buffers to sample.
if `sample_from_all=True`, this has no effect, as it defaults to the
number of buffers. If `sample_from_all=False`, buffers will be
sampled according to the probabilities `p`.
- **fractions** (*sequence**of*[*float*](torchrl.data.llm.TopKRewardSelector.html#torchrl.data.llm.TopKRewardSelector.float)*or*[*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*,**optional*) - fixed batch shares,
one nonnegative value per member, summing to 1. Counts use largest
remainder rounding: floor each share, then assign remaining records
by descending fractional remainder, breaking ties by member order.
Indices are flat and ordered by member. Slice samplers allocate whole
slices and require a batch size divisible by their common slice length.
Positive quotas require nonempty members. Undersized members repeat
records, including with without-replacement sampling. Assign a new
value to change the shares. Exclusive with `p`, `sample_from_all`
and `num_buffer_sampled`. Defaults to `None`.

Warning

The indices provided in the info dictionary are placed in a [`TensorDict`](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDict.html#tensordict.TensorDict) with
keys `index` and `buffer_ids` that allow the upper [`ReplayBufferEnsemble`](torchrl.data.ReplayBufferEnsemble.html#torchrl.data.ReplayBufferEnsemble)
and `StorageEnsemble` objects to retrieve the data.
This format is different from with other samplers which usually return indices
as regular tensors.

See also

`SamplerEnsembleConfig`

can_sample(*storage: [StorageEnsemble](torchrl.data.replay_buffers.StorageEnsemble.html#torchrl.data.replay_buffers.StorageEnsemble)*, *batch_size: int*) → bool[[source]](../../_modules/torchrl/data/replay_buffers/samplers/ensemble.html#SamplerEnsemble.can_sample)

Returns whether the selected ensemble strategy can serve a batch.

With fractions set, a batch size the fractions cannot split (see
`quota_counts()`) raises a ValueError instead of returning False,
since adding data would not make it sampleable.

*property*fractions*: [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) | None*

The share of each batch taken from each member, or None.

Returns a copy. Assign a new value to change the shares.

quota_counts(*batch_size: int*) → list[int][[source]](../../_modules/torchrl/data/replay_buffers/samplers/ensemble.html#SamplerEnsemble.quota_counts)

Returns how many records each member gives to a batch.

Parameters:

**batch_size** (*int*) - the batch size, in records.

Returns:

one count per member. The counts add up to the batch size.

Examples

```
>>> from torchrl.data.replay_buffers.samplers import RandomSampler, SamplerEnsemble
>>> sampler = SamplerEnsemble(RandomSampler(), RandomSampler(), fractions=[0.3, 0.7])
>>> sampler.quota_counts(256)
[77, 179]
```

*property*requires_shared_state*: bool*

bool(x) -> bool

Returns True when the argument x is true, False otherwise.
The builtins True and False are the only two instances of the class bool.
The class bool is a subclass of the class int, and cannot be subclassed.