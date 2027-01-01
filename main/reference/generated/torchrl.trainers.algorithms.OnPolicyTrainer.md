# OnPolicyTrainer

*class*torchrl.trainers.algorithms.OnPolicyTrainer(**args*, ***kwargs*)[[source]](../../_modules/torchrl/trainers/algorithms/on_policy.html#OnPolicyTrainer)

Shared implementation for on-policy trainers (PPO, A2C, REINFORCE).

Warning

This is an experimental/prototype feature. The API may change in future versions.
Please report any issues or feedback to help improve this implementation.

This class hosts the training-loop wiring common to on-policy algorithms:
advantage estimation (GAE by default, registered through
[`ValueEstimatorHook`](torchrl.trainers.ValueEstimatorHook.html#torchrl.trainers.ValueEstimatorHook)), replay-buffer handling,
collector weight synchronization, optional learning-rate scheduling
(through [`LRSchedulerHook`](torchrl.trainers.LRSchedulerHook.html#torchrl.trainers.LRSchedulerHook)) and standard logging
hooks. Concrete algorithms ([`PPOTrainer`](torchrl.trainers.algorithms.PPOTrainer.html#torchrl.trainers.algorithms.PPOTrainer),
[`A2CTrainer`](torchrl.trainers.algorithms.A2CTrainer.html#torchrl.trainers.algorithms.A2CTrainer),
[`ReinforceTrainer`](torchrl.trainers.algorithms.ReinforceTrainer.html#torchrl.trainers.algorithms.ReinforceTrainer)) subclass it and only
override class-level defaults such as the number of epochs per batch.

Parameters:

- **collector** ([*BaseCollector*](torchrl.collectors.BaseCollector.html#torchrl.collectors.BaseCollector)) - The data collector for gathering training data.
- **total_frames** (*int*) - Total number of frames to train for.
- **frame_skip** (*int*) - Frame skip value for the environment.
- **optim_steps_per_batch** (*int*) - Number of optimization steps per batch.
- **loss_module** ([*LossModule*](torchrl.objectives.LossModule.html#torchrl.objectives.LossModule)) - The loss module for computing policy and value losses.
- **optimizer** (*optim.Optimizer**,**optional*) - The optimizer for training.
- **optimization_stepper** (*OptimizationStepper**,**optional*) - Custom update for
each minibatch. Defaults to the trainer's optimizer hook.
- **lr_scheduler** (*optim.lr_scheduler.LRScheduler**,**optional*) - Learning-rate scheduler,
stepped once per collected batch via [`LRSchedulerHook`](torchrl.trainers.LRSchedulerHook.html#torchrl.trainers.LRSchedulerHook).
- **target_net_updater** (*TargetNetUpdater**,**optional*) - Target-parameter updater, stepped
after every optimizer step via [`TargetNetUpdaterHook`](torchrl.trainers.TargetNetUpdaterHook.html#torchrl.trainers.TargetNetUpdaterHook).
Pair it with a loss built with `delay_actor=True` (see
[`ClipPPOLoss`](torchrl.objectives.ClipPPOLoss.html#torchrl.objectives.ClipPPOLoss)) to maintain the proximal policy of
PPO-EWMA: a `SoftUpdate` turns it into an
exponentially-weighted moving average of the policy. Default: `None`.
- **logger** (*Logger**,**optional*) - Logger for tracking training metrics.
- **clip_grad_norm** (*bool**,**optional*) - Whether to clip gradient norms. Default: True.
- **clip_norm** (*float**,**optional*) - Maximum gradient norm value.
- **progress_bar** (*bool**,**optional*) - Whether to show a progress bar. Default: True.
- **seed** (*int**,**optional*) - Random seed for reproducibility.
- **save_trainer_interval** (*int**,**optional*) - Interval for saving trainer state. Default: 10000.
- **log_interval** (*int**,**optional*) - Interval for logging metrics. Default: 10000.
- **save_trainer_file** (*str**|**pathlib.Path**,**optional*) - File path for saving trainer state.
- **num_epochs** (*int**,**optional*) - Number of epochs per batch. Defaults to the
algorithm-specific class default (e.g. 4 for PPO, 1 for A2C and REINFORCE).
- **replay_buffer** ([*ReplayBuffer*](torchrl.data.ReplayBuffer.html#torchrl.data.ReplayBuffer)*,**optional*) - Replay buffer for storing data.
- **batch_size** (*int**,**optional*) - Unused; on-policy sub-batch sizes are driven by
the replay buffer's own `batch_size`. Passing a value emits a warning.
- **gamma** (*float**,**optional*) - Discount factor for GAE. Default: 0.99.
- **lmbda** (*float**,**optional*) - Lambda parameter for GAE. Default: 0.95.
- **enable_logging** (*bool**,**optional*) - Whether to enable logging. Default: True.
- **log_rewards** (*bool**,**optional*) - Whether to log rewards. Default: True.
- **log_actions** (*bool**,**optional*) - Whether to log actions. Default: True.
- **log_observations** (*bool**,**optional*) - Whether to log observations. Default: False.
- **async_collection** (*bool**,**optional*) - Whether to use async collection. Default: False.
- **add_gae** (*bool**,**optional*) - Whether to add GAE computation. Default: True.
- **gae** (*Callable**,**optional*) - Custom GAE module. If None and add_gae is True, a default GAE will be created.
- **weight_update_map** (*dict**[**str**,**str**]**,**optional*) - Mapping from collector destination paths (keys in
collector's weight_sync_schemes) to trainer source paths. Required if collector has
weight_sync_schemes configured. Example: {"policy": "loss_module.actor_network",
"replay_buffer.transforms[0]": "loss_module.critic_network"}
- **log_timings** (*bool**,**optional*) - If True, automatically register a LogTiming hook to log
timing information for all hooks to the logger (e.g., wandb, tensorboard).
Timing metrics will be logged with prefix "time/" (e.g., "time/hook/UpdateWeights").
Default is False.
- **auto_log_optim_steps** (*bool**,**optional*) - If True, log the number of optimization
steps after each optimization loop. Default: True.
- **done_key** (*NestedKey**,**optional*) - Done key used by GAE, losses, and logging. Default: "done".
- **terminated_key** (*NestedKey**,**optional*) - Terminated key used by GAE, losses, and logging.
Default: "terminated".
- **reward_key** (*NestedKey**,**optional*) - Reward key used by GAE, losses, and logging. Default: "reward".
- **episode_reward_key** (*NestedKey**,**optional*) - Episode reward key used for cumulative reward logging.
Default: "reward".
- **action_key** (*NestedKey**,**optional*) - Action key used by losses and logging. Default: "action".
- **observation_key** (*NestedKey**,**optional*) - Observation key used for logging. Default: "observation".
- **telemetry** (*"minimal"**or**"standard"**,**optional*) - Diagnostic telemetry level.
`"minimal"` preserves the legacy logging set and performs no
additional metric collection. `"standard"` records frame,
episode, terminal, reward, optimizer, throughput, collector and replay
diagnostics under the `training/` logger namespace. Missing optional
fields are omitted. Legacy reward and terminal metric aliases are
emitted only in minimal mode. In async mode, reward summaries use
replay samples; episode and terminal metrics require a collected
batch and are omitted. Default: `"standard"`.

*property*checkpoint_step*: int*

Progress used for checkpoint intervals and rotation filenames.

compute_loss(*sub_batch: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)*, *method: str | None = None*) → [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase) | tuple[Any, ...]

Evaluate the configured loss through the active execution boundary.

load_from_file(*file: str | Path*, ***kwargs*) → [Trainer](torchrl.trainers.Trainer.html#torchrl.trainers.Trainer)

Loads a file and its state-dict in the trainer.

Keyword arguments are passed to the [`load()`](https://docs.pytorch.org/docs/stable/generated/torch.load.html#torch.load) function for
legacy torch checkpoints and unified components explicitly saved with
the torch state-dict payload format. Unified checkpoints additionally
accept `strict` to control missing or incompatible components.
Arguments are ignored when `CKPT_BACKEND=memmap`.

Note

Unified state-dict components use TensorDict storage by default and
do not invoke the pickle loader. For explicit torch payloads and
`CKPT_BACKEND=torch` checkpoints, `weights_only=True` is the
default for safer deserialization. Pass `weights_only=False`
explicitly only if the state dict contains custom objects. On
torch < 2.4 the default is `weights_only=False` because the
weights-only unpickler of those versions cannot deserialize the
`torch.device` instances contained in TensorDict state-dicts.

Note

Explicit torch payloads and `CKPT_BACKEND=torch` checkpoints use
`mmap=True` by default. Pass `mmap=False` for legacy pre-zipfile
`torch.save` files or file-like objects. On Windows the default
is `mmap=False` because a mapped checkpoint keeps the file locked,
preventing deletion or re-save.

Note

Unified checkpoint tensors are mapped to CPU by default. Pass an
explicit `map_location` to select another device mapping.

Note

After restoring an independently registered policy component, the
trainer synchronizes the collector once so local policy copies and
remote workers observe the restored learner weights.

Note

`file` may also be a [`CheckpointRotation`](torchrl.checkpoint.CheckpointRotation.html#torchrl.checkpoint.CheckpointRotation)
directory, in which case its newest checkpoint is restored.

optim_steps(*batch: ~tensordict.base.TensorDictBase*, ***, *optim_steps_per_batch: int | None | object = <object object>*, *num_epochs: int | object = <object object>*) → None

Run the configured optimization loop for one collected batch.

Keyword overrides are applied only to this call and do not change the
trainer configuration. They are useful for algorithms that need a
one-time optimization schedule while retaining the standard Trainer
hooks and logging behavior.

request_stop(*reason: str | None = None*) → None

Signal that training should stop at the next loop boundary.

stop_on_signal(*signals: Collection[int] = (Signals.SIGINT, Signals.SIGTERM)*)

Stop training cleanly when the process receives a termination signal.

Wrap `train()` in this context. The first signal calls
`request_stop()`, so the loop finishes the current batch, writes a
final checkpoint when a save destination is configured, shuts the
collector down and returns. A second signal raises
`KeyboardInterrupt`. Previous handlers are restored on exit.

Parameters:

**signals** (*Collection**[**int**]**,**optional*) - signal numbers to handle.
Defaults to `SIGINT` and `SIGTERM`.

Examples

```
>>> with trainer.stop_on_signal(): 
... trainer.train()
```