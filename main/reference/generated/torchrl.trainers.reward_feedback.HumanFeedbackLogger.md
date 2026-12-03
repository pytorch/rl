# HumanFeedbackLogger

*class*torchrl.trainers.reward_feedback.HumanFeedbackLogger(***, *control_freq: float*, *intervention_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) = 'intervention'*, *oracle_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) | None = None*, *replay_buffer: [ReplayBufferEnsemble](torchrl.data.ReplayBufferEnsemble.html#torchrl.data.ReplayBufferEnsemble) | None = None*, *member_names: Sequence[str] = ('offline', 'online')*, *feedback: [RewardFeedbackHook](torchrl.trainers.reward_feedback.RewardFeedbackHook.html#torchrl.trainers.reward_feedback.RewardFeedbackHook) | None = None*, *reward_model: [RewardModelHook](torchrl.trainers.reward_feedback.RewardModelHook.html#torchrl.trainers.reward_feedback.RewardModelHook) | None = None*, *query_seconds: float = 3.0*, *window: int = 20*, *audit_every: int = 10*, *episode_success_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) = ('next', 'episode_success')*, *episode_reward_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) = ('next', 'episode_reward')*, *reward_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) = ('next', 'reward')*)[[source]](../../_modules/torchrl/trainers/reward_feedback.html#HumanFeedbackLogger)

Log human effort, predicted successes and reward errors on `pre_steps_log`.

Reports intervention rate over recent frames and cumulative human time
(intervention frames / control frequency + questions * query seconds).
With `oracle_key`, also counts false claims and missed successes;
`reward/false_claim_rate` is false claims divided by true failures.

Replay audits report each member's label-error rate and false-positive count.
Episode-end entries, when present, supply `train/episode_success` and
`train/predicted_success` (fraction with positive episode reward).
Attached feedback and reward-model hooks contribute their metrics.

Keyword Arguments:

- **control_freq** ([*float*](torchrl.data.llm.TopKRewardSelector.html#torchrl.data.llm.TopKRewardSelector.float)) - control steps per second.
- **intervention_key** (*NestedKey**,**optional*) - boolean intervention flag. A
batch without it counts as not intervened. Defaults to
`"intervention"`.
- **oracle_key** (*NestedKey**,**optional*) - ground-truth success. Defaults to
`None` (no ground-truth diagnostics).
- **replay_buffer** ([*ReplayBufferEnsemble*](torchrl.data.ReplayBufferEnsemble.html#torchrl.data.ReplayBufferEnsemble)*,**optional*) - buffer to audit. Defaults
to `None` (no replay audit).
- **member_names** (*sequence**of**str**,**optional*) - log-key suffixes paired with
members in order. Supply one unique name per member. Defaults to
`("offline", "online")`.
- **feedback** ([*RewardFeedbackHook*](torchrl.trainers.reward_feedback.RewardFeedbackHook.html#torchrl.trainers.reward_feedback.RewardFeedbackHook)*,**optional*) - source of question counts and metrics.
Defaults to `None`.
- **reward_model** ([*RewardModelHook*](torchrl.trainers.reward_feedback.RewardModelHook.html#torchrl.trainers.reward_feedback.RewardModelHook)*,**optional*) - source of refit metrics.
Defaults to `None`.
- **query_seconds** ([*float*](torchrl.data.llm.TopKRewardSelector.html#torchrl.data.llm.TopKRewardSelector.float)*,**optional*) - human seconds per answer. Defaults to `3.0`.
- **window** (*int**,**optional*) - batches averaged for the intervention rate.
Defaults to `20`.
- **audit_every** (*int**,**optional*) - batches between replay audits, the first
batch included. Defaults to `10`.
- **episode_success_key** (*NestedKey**,**optional*) - ground-truth episode success
at episode ends. Defaults to `("next", "episode_success")`.
- **episode_reward_key** (*NestedKey**,**optional*) - episode reward at episode ends.
Defaults to `("next", "episode_reward")`.
- **reward_key** (*NestedKey**,**optional*) - reward, a positive value meaning a
claimed success. Episode ends are read from the `"done"` entry
next to it. Defaults to `("next", "reward")`.

register(*trainer: [Trainer](torchrl.trainers.Trainer.html#torchrl.trainers.Trainer)*, *name: str = 'human_feedback_logger'*) → None[[source]](../../_modules/torchrl/trainers/reward_feedback.html#HumanFeedbackLogger.register)

Registers the hook in the trainer at a default location.

Parameters:

- **trainer** ([*Trainer*](torchrl.trainers.Trainer.html#torchrl.trainers.Trainer)) - the trainer where the hook must be registered.
- **name** (*str*) - the name of the hook.

Note

To register the hook at another location than the default, use
`register_op()`.