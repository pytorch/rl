# RewardModelHook

*class*torchrl.trainers.reward_feedback.RewardModelHook(*classifier: [Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)*, *replay_buffer: [ReplayBufferEnsemble](torchrl.data.ReplayBufferEnsemble.html#torchrl.data.ReplayBufferEnsemble)*, *provenance: [LabelProvenance](torchrl.trainers.reward_feedback.LabelProvenance.html#torchrl.trainers.reward_feedback.LabelProvenance)*, ***, *feedback: [RewardFeedbackHook](torchrl.trainers.reward_feedback.RewardFeedbackHook.html#torchrl.trainers.reward_feedback.RewardFeedbackHook) | None = None*, *labelled: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase) | None = None*, *refit_every: int = 10*, *steps: int = 200*, *lr: float = 0.0003*, *batch_size: int = 256*, *assumed_negatives: int = 0*, *observation_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) = ('next', 'observation')*, *prob_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) = ('next', 'success_prob')*, *seed: int = 0*, *relabel_offline: bool = False*, *reward_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) = ('next', 'reward')*)[[source]](../../_modules/torchrl/trainers/reward_feedback.html#RewardModelHook)

Refit a binary success classifier and relabel unchecked replay transitions.

Trains on labelled data, feedback answers and optional assumed negatives.
Each refit updates the classifier and provenance version, then applies
[`reward_patch()`](torchrl.trainers.reward_feedback.reward_patch.html#torchrl.trainers.reward_feedback.reward_patch) to unchecked online transitions. Overwritten or newly
checked transitions are skipped during write-back.

Offline rewards are preserved unless `relabel_offline=True`; checked demos
are always preserved. Training inputs arrive on CPU, relabelling inputs on
the storage device. The classifier must handle any required device transfer.

Parameters:

- **classifier** (*nn.Module*) - maps an observation to `(probability,
prediction)` and exposes `logits(observation)` for training.
- **replay_buffer** ([*ReplayBufferEnsemble*](torchrl.data.ReplayBufferEnsemble.html#torchrl.data.ReplayBufferEnsemble)) - buffer whose online member, the
last one, is relabelled, with generation-tracking writers.
- **provenance** ([*LabelProvenance*](torchrl.trainers.reward_feedback.LabelProvenance.html#torchrl.trainers.reward_feedback.LabelProvenance)) - module whose version advances after each refit.

Keyword Arguments:

- **feedback** ([*RewardFeedbackHook*](torchrl.trainers.reward_feedback.RewardFeedbackHook.html#torchrl.trainers.reward_feedback.RewardFeedbackHook)*,**optional*) - source of answers. Defaults to
`None`.
- **labelled** (*TensorDictBase**,**optional*) - extra training data with
`"observation"` and boolean `"label"` entries. Defaults to `None`.
- **refit_every** (*int**,**optional*) - collected batches between refits.
Defaults to `10`.
- **steps** (*int**,**optional*) - gradient steps per refit. Defaults to `200`.
- **lr** ([*float*](torchrl.data.llm.TopKRewardSelector.html#torchrl.data.llm.TopKRewardSelector.float)*,**optional*) - refit learning rate. Defaults to `3e-4`.
- **batch_size** (*int**,**optional*) - refit batch size. Defaults to `256`.
- **assumed_negatives** (*int**,**optional*) - unchecked online transitions added as
failures to each refit. Defaults to `0`.
- **observation_key** (*NestedKey**,**optional*) - stored observation the classifier
reads. Defaults to `("next", "observation")`.
- **prob_key** (*NestedKey**,**optional*) - stored success probability, rewritten on
relabelling. Defaults to `("next", "success_prob")`.
- **seed** (*int**,**optional*) - refit sampling seed. Defaults to `0`.
- **relabel_offline** (*bool**,**optional*) - whether the unchecked rows of the
offline members are relabelled as well. Defaults to `False`.
- **reward_key** (*NestedKey**,**optional*) - relabelled reward. Sibling episode-end
keys follow [`reward_patch()`](torchrl.trainers.reward_feedback.reward_patch.html#torchrl.trainers.reward_feedback.reward_patch). Defaults to `("next", "reward")`.

register(*trainer: [Trainer](torchrl.trainers.Trainer.html#torchrl.trainers.Trainer)*, *name: str = 'reward_model'*) → None[[source]](../../_modules/torchrl/trainers/reward_feedback.html#RewardModelHook.register)

Registers the hook in the trainer at a default location.

Parameters:

- **trainer** ([*Trainer*](torchrl.trainers.Trainer.html#torchrl.trainers.Trainer)) - the trainer where the hook must be registered.
- **name** (*str*) - the name of the hook.

Note

To register the hook at another location than the default, use
`register_op()`.