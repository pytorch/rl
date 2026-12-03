# OracleAnswerer

*class*torchrl.trainers.reward_feedback.OracleAnswerer(**args*, ***kwargs*)[[source]](../../_modules/torchrl/trainers/reward_feedback.html#OracleAnswerer)

Answer success questions using a stored ground-truth flag.

Copies `answer_key` to the boolean `("label", "answer")` output. Use
this in simulation in place of a human answerer.

Keyword Arguments:

**answer_key** (*NestedKey**,**optional*) - ground-truth entry. Defaults to
`("next", "success")`.

forward(*tensordict: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)*) → [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)[[source]](../../_modules/torchrl/trainers/reward_feedback.html#OracleAnswerer.forward)

Define the computation performed at every call.

Should be overridden by all subclasses.

Note

Although the recipe for forward pass needs to be defined within
this function, one should call the `Module` instance afterwards
instead of this since the former takes care of running the
registered hooks while the latter silently ignores them.