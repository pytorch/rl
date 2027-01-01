# ClaimedPositives

*class*torchrl.trainers.reward_feedback.ClaimedPositives(**args*, ***kwargs*)[[source]](../../_modules/torchrl/trainers/reward_feedback.html#ClaimedPositives)

Query rule asking about every claimed success, oldest or newest first.

Writes a positive `"score"` for transitions rewarded as a success and zero
for the others.

Keyword Arguments:

- **order** (*str**,**optional*) - `"oldest"` or `"newest"` first. Defaults to
`"oldest"`.
- **reward_key** (*NestedKey**,**optional*) - stored reward. Defaults to
`("next", "reward")`.

forward(*tensordict: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)*) → [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)[[source]](../../_modules/torchrl/trainers/reward_feedback.html#ClaimedPositives.forward)

Define the computation performed at every call.

Should be overridden by all subclasses.

Note

Although the recipe for forward pass needs to be defined within
this function, one should call the `Module` instance afterwards
instead of this since the former takes care of running the
registered hooks while the latter silently ignores them.