# RewardFeedbackHook

*class*torchrl.trainers.reward_feedback.RewardFeedbackHook(*replay_buffer: [ReplayBufferEnsemble](torchrl.data.ReplayBufferEnsemble.html#torchrl.data.ReplayBufferEnsemble)*, *query_rule: [TensorDictModuleBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.nn.TensorDictModuleBase.html#tensordict.nn.TensorDictModuleBase)*, *answerer: [TensorDictModuleBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.nn.TensorDictModuleBase.html#tensordict.nn.TensorDictModuleBase)*, ***, *rate: float*, *window: int = 20*, *address_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) = 'replay_address'*, *observation_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) = ('next', 'observation')*, *reward_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) = ('next', 'reward')*, *write_back: bool = True*)[[source]](../../_modules/torchrl/trainers/reward_feedback.html#RewardFeedbackHook)

Request success labels for recent transitions and optionally correct replay.

Register after the replay hook on `pre_epoch`. Selects the highest positive
scores from the last `window` batches, skipping checked or overwritten
transitions. Stored rewards are refreshed before scoring; offline demos are
never queried. Answers are available to [`RewardModelHook`](torchrl.trainers.reward_feedback.RewardModelHook.html#torchrl.trainers.reward_feedback.RewardModelHook).

With `write_back=True`, [`reward_patch()`](torchrl.trainers.reward_feedback.reward_patch.html#torchrl.trainers.reward_feedback.reward_patch) corrects each surviving copy
and marks it checked, protecting it from model relabelling. Apply
[`LabelProvenance`](torchrl.trainers.reward_feedback.LabelProvenance.html#torchrl.trainers.reward_feedback.LabelProvenance) before storing offline and collected data.
`write_back=False` only records answers; `feedback/corrected` counts
label disagreements in either mode.

Parameters:

- **replay_buffer** ([*ReplayBufferEnsemble*](torchrl.data.ReplayBufferEnsemble.html#torchrl.data.ReplayBufferEnsemble)) - buffer the transitions were
written to. Requires `routing_mode="mask"` and member writers
with `track_generations=True`.
- **query_rule** (*TensorDictModuleBase*) - writes a `"score"` per candidate;
only positive scores are eligible. May read `"age"` in batches.
- **answerer** (*TensorDictModuleBase*) - writes a boolean `("label", "answer")`
per question.

Keyword Arguments:

- **rate** ([*float*](torchrl.data.llm.TopKRewardSelector.html#torchrl.data.llm.TopKRewardSelector.float)) - questions per 1000 collected frames.
- **window** (*int**,**optional*) - number of recent batches to choose from.
Defaults to `20`.
- **address_key** (*NestedKey**,**optional*) - entry holding the write addresses.
Defaults to `"replay_address"`.
- **observation_key** (*NestedKey**,**optional*) - entry stored with each answer for
refitting. Defaults to `("next", "observation")`.
- **reward_key** (*NestedKey**,**optional*) - reward read and corrected by answers.
Sibling episode-end keys follow [`reward_patch()`](torchrl.trainers.reward_feedback.reward_patch.html#torchrl.trainers.reward_feedback.reward_patch). Defaults to
`("next", "reward")`.
- **write_back** (*bool**,**optional*) - whether answers patch the stored
transitions. Defaults to `True`.

*property*answers*: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase) | None*

`"observation"` and boolean `"label"`.

Type:

Answered transitions

register(*trainer: [Trainer](torchrl.trainers.Trainer.html#torchrl.trainers.Trainer)*, *name: str = 'reward_feedback'*) → None[[source]](../../_modules/torchrl/trainers/reward_feedback.html#RewardFeedbackHook.register)

Registers the hook in the trainer at a default location.

Parameters:

- **trainer** ([*Trainer*](torchrl.trainers.Trainer.html#torchrl.trainers.Trainer)) - the trainer where the hook must be registered.
- **name** (*str*) - the name of the hook.

Note

To register the hook at another location than the default, use
`register_op()`.