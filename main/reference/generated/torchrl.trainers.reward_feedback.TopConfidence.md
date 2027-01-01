# TopConfidence

*class*torchrl.trainers.reward_feedback.TopConfidence(**args*, ***kwargs*)[[source]](../../_modules/torchrl/trainers/reward_feedback.html#TopConfidence)

Query rule asking about the states the reward model is most sure are successes.

The query rule of VICE-RAQ (Singh et al., "End-to-End Robotic Reinforcement
Learning without Reward Engineering", [https://arxiv.org/abs/1904.07854](https://arxiv.org/abs/1904.07854)).

Keyword Arguments:

**prob_key** (*NestedKey**,**optional*) - stored success probability. Defaults to
`("next", "success_prob")`.

forward(*tensordict: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)*) → [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)[[source]](../../_modules/torchrl/trainers/reward_feedback.html#TopConfidence.forward)

Define the computation performed at every call.

Should be overridden by all subclasses.

Note

Although the recipe for forward pass needs to be defined within
this function, one should call the `Module` instance afterwards
instead of this since the former takes care of running the
registered hooks while the latter silently ignores them.