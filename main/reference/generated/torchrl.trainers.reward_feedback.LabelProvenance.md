# LabelProvenance

*class*torchrl.trainers.reward_feedback.LabelProvenance(**args*, ***kwargs*)[[source]](../../_modules/torchrl/trainers/reward_feedback.html#LabelProvenance)

Record which episode ends must survive later reward corrections.

Adds `label/boundary` (original episode end), `label/failure` (termination
without positive reward), `label/checked` (false), and `label/version`
(current model version). [`RewardModelHook`](torchrl.trainers.reward_feedback.RewardModelHook.html#torchrl.trainers.reward_feedback.RewardModelHook) advances the version after refits.

Apply once to offline and collected transitions before storing them. Episode-end
keys share the reward's parent; missing `terminated` uses `done & ~truncated`,
and missing `truncated` defaults to false.

Keyword Arguments:

- **version** (*int**,**optional*) - starting reward model version. Defaults to `0`.
- **reward_key** (*NestedKey**,**optional*) - reward key; positive values indicate
predicted success. Defaults to `("next", "reward")`.

Examples

```
>>> import torch
>>> from tensordict import TensorDict
>>> from torchrl.trainers.reward_feedback import LabelProvenance
>>> td = TensorDict(
... {("next", "reward"): torch.tensor([[1.0], [0.0]]),
... ("next", "done"): torch.tensor([[True], [True]]),
... ("next", "terminated"): torch.tensor([[True], [True]])},
... [2],
... )
>>> td = LabelProvenance()(td)
>>> td["label", "boundary"].squeeze(-1)
tensor([True, True])
>>> td["label", "failure"].squeeze(-1)
tensor([False, True])
```

forward(*tensordict: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)*) → [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)[[source]](../../_modules/torchrl/trainers/reward_feedback.html#LabelProvenance.forward)

Define the computation performed at every call.

Should be overridden by all subclasses.

Note

Although the recipe for forward pass needs to be defined within
this function, one should call the `Module` instance afterwards
instead of this since the former takes care of running the
registered hooks while the latter silently ignores them.