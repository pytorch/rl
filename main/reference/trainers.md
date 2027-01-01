# torchrl.trainers package

The trainer package provides utilities to write reusable training scripts. The core idea is to use a
trainer that implements a nested loop, where the outer loop runs the data collection steps and the inner
loop the optimization steps.

## Key Features

- **Modular hook system**: Customize training at 18 different points in the loop
- **Checkpointing support**: Pass a [`torchrl.checkpoint.Checkpoint`](generated/torchrl.checkpoint.Checkpoint.html#torchrl.checkpoint.Checkpoint) for
the unified manifest format. Legacy `torch`, `torchsnapshot`, and
`memmap` backends remain readable during the migration window.
- **Algorithm trainers**: High-level trainers for PPO, A2C, REINFORCE, SAC,
offline-to-online SAC, DQN, DDPG, IQL, CQL, and TD3 with Hydra configuration
- **Builder helpers**: Utilities for constructing collectors, losses, and replay buffers

## Quick Example

```
from torchrl.trainers import Trainer
from torchrl.trainers import UpdateWeights, LogScalar

# Create trainer
trainer = Trainer(
 collector=collector,
 total_frames=1000000,
 loss_module=loss,
 optimizer=optimizer,
)

# Register hooks
UpdateWeights(collector, 10).register(trainer)
LogScalar("reward").register(trainer)

# Train
trainer.train()
```

## Documentation Sections

- [Trainer Basics](trainers_basics.html)

- [Trainer and hooks](trainers_basics.html#trainer-and-hooks)
- [Algorithm-specific trainers](trainers_basics.html#algorithm-specific-trainers)
- [Offline and online FQL](trainers_basics.html#offline-and-online-fql)
- [PPO from an environment](trainers_basics.html#ppo-from-an-environment)
- [Builders](trainers_basics.html#builders)
- [Utils](trainers_basics.html#utils)
- [Loggers](trainers_loggers.html)

- [Logger](generated/torchrl.record.loggers.Logger.html)
- [PrefixLogger](generated/torchrl.record.loggers.PrefixLogger.html)
- [ProcessLogger](generated/torchrl.record.loggers.ProcessLogger.html)
- [RayLogger](generated/torchrl.record.loggers.RayLogger.html)
- [CSVLogger](generated/torchrl.record.loggers.csv.CSVLogger.html)
- [MLFlowLogger](generated/torchrl.record.loggers.mlflow.MLFlowLogger.html)
- [TensorboardLogger](generated/torchrl.record.loggers.tensorboard.TensorboardLogger.html)
- [TrackioLogger](generated/torchrl.record.loggers.trackio.TrackioLogger.html)
- [WandbLogger](generated/torchrl.record.loggers.wandb.WandbLogger.html)
- [get_logger](generated/torchrl.record.loggers.get_logger.html)
- [generate_exp_name](generated/torchrl.record.loggers.generate_exp_name.html)
- [Monitoring collectors and replay buffers](trainers_loggers.html#monitoring-collectors-and-replay-buffers)
- [Recording utils](trainers_loggers.html#recording-utils)
- [Training Hooks](trainers_hooks.html)

- [BatchSubSampler](generated/torchrl.trainers.BatchSubSampler.html)
- [ClearCudaCache](generated/torchrl.trainers.ClearCudaCache.html)
- [CountFramesLog](generated/torchrl.trainers.CountFramesLog.html)
- [EarlyStopping](generated/torchrl.trainers.EarlyStopping.html)
- [EvaluatorHook](generated/torchrl.trainers.EvaluatorHook.html)
- [LogScalar](generated/torchrl.trainers.LogScalar.html)
- [LRSchedulerHook](generated/torchrl.trainers.LRSchedulerHook.html)
- [OptimizerHook](generated/torchrl.trainers.OptimizerHook.html)
- [LogValidationReward](generated/torchrl.trainers.LogValidationReward.html)
- [ReplayBufferTrainer](generated/torchrl.trainers.ReplayBufferTrainer.html)
- [RewardNormalizer](generated/torchrl.trainers.RewardNormalizer.html)
- [SelectKeys](generated/torchrl.trainers.SelectKeys.html)
- [UpdateWeights](generated/torchrl.trainers.UpdateWeights.html)
- [TargetNetUpdaterHook](generated/torchrl.trainers.TargetNetUpdaterHook.html)
- [UTDRHook](generated/torchrl.trainers.UTDRHook.html)
- [ValueEstimatorHook](generated/torchrl.trainers.ValueEstimatorHook.html)

## Single-optimizer updates

Pass a [`DefaultOptimizationStepper`](generated/torchrl.trainers.DefaultOptimizationStepper.html#torchrl.trainers.DefaultOptimizationStepper) to a trainer to
compile its loss and gradient computation or replay a fixed CUDA graph. For
example, with a PPO loss and an optimizer built over its parameters:

```
from torchrl.trainers import DefaultOptimizationStepper
from torchrl.trainers.algorithms import PPOTrainer

trainer = PPOTrainer(
 collector=collector,
 total_frames=1_000_000,
 frame_skip=1,
 optim_steps_per_batch=1,
 loss_module=loss,
 optimizer=optimizer,
 optimization_stepper=DefaultOptimizationStepper(cudagraph=True),
 clip_norm=1.0,
)
```

Use `compile=True` to compile the forward and backward passes.
CUDA graph capture requires fixed-shape minibatches and a loss
module that leaves its inputs unchanged.

See [`DefaultOptimizationStepper`](generated/torchrl.trainers.DefaultOptimizationStepper.html#torchrl.trainers.DefaultOptimizationStepper) for
configuration options and custom training loops.

| [`DefaultOptimizationStepper`](generated/torchrl.trainers.DefaultOptimizationStepper.html#torchrl.trainers.DefaultOptimizationStepper)([...]) | Run one optimizer step per minibatch. |
| --- | --- |
| [`DefaultOptimizationStepperConfig`](generated/torchrl.trainers.algorithms.configs.DefaultOptimizationStepperConfig.html#torchrl.trainers.algorithms.configs.DefaultOptimizationStepperConfig)([...]) | Hydra configuration for [`DefaultOptimizationStepper`](generated/torchrl.trainers.DefaultOptimizationStepper.html#torchrl.trainers.DefaultOptimizationStepper). |

## DreamerV3 optimization

The algorithm-specific optimizer is available independently of a trainer or
example script. See [DreamerV3 in a nutshell](dreamer_v3.html) for the loss and target-update composition.

| [`DreamerV3Optimizer`](generated/torchrl.trainers.algorithms.DreamerV3Optimizer.html#torchrl.trainers.algorithms.DreamerV3Optimizer)(parameters, *[, lr, agc, ...]) | DreamerV3 adaptive gradient clipping, RMS scaling and momentum. |
| --- | --- |
| [`DreamerV3OptimizerConfig`](generated/torchrl.trainers.algorithms.configs.DreamerV3OptimizerConfig.html#torchrl.trainers.algorithms.configs.DreamerV3OptimizerConfig)([lr, agc, ...]) | Hydra configuration for [`DreamerV3Optimizer`](generated/torchrl.trainers.algorithms.DreamerV3Optimizer.html#torchrl.trainers.algorithms.DreamerV3Optimizer). |
| [`DreamerV3UpdateRatio`](generated/torchrl.trainers.algorithms.DreamerV3UpdateRatio.html#torchrl.trainers.algorithms.DreamerV3UpdateRatio)(ratio) | Schedule learner updates from a ratio of updates to driver records. |
| [`DreamerV3UpdateRatioConfig`](generated/torchrl.trainers.algorithms.configs.DreamerV3UpdateRatioConfig.html#torchrl.trainers.algorithms.configs.DreamerV3UpdateRatioConfig)([ratio, _target_]) | Hydra configuration for [`DreamerV3UpdateRatio`](generated/torchrl.trainers.algorithms.DreamerV3UpdateRatio.html#torchrl.trainers.algorithms.DreamerV3UpdateRatio). |
| [`DreamerV3OptimizationStepper`](generated/torchrl.trainers.algorithms.DreamerV3OptimizationStepper.html#torchrl.trainers.algorithms.DreamerV3OptimizationStepper)(loss_module, ...) | Execute a complete DreamerV3 forward/backward and optimizer update. |
| [`DreamerV3OptimizationStepperConfig`](generated/torchrl.trainers.algorithms.configs.DreamerV3OptimizationStepperConfig.html#torchrl.trainers.algorithms.configs.DreamerV3OptimizationStepperConfig)([...]) | Hydra configuration for [`DreamerV3OptimizationStepper`](generated/torchrl.trainers.algorithms.DreamerV3OptimizationStepper.html#torchrl.trainers.algorithms.DreamerV3OptimizationStepper). |

## Revisable rewards

Rewards produced by a learned model are stored with their provenance, so they
can be revised during training: an answerer (a person, or the simulator
standing in for one) labels transitions chosen by a query rule, the answers are
written back to every stored copy, and a reward model refit on the answers
relabels the transitions nobody checked. With
`OfflineToOnlineReplayBufferHook`
and `offline_copy_key`, these hooks run HIL-SERL, VICE-RAQ and related
methods on one [`OfflineToOnlineTrainer`](generated/torchrl.trainers.algorithms.OfflineToOnlineTrainer.html#torchrl.trainers.algorithms.OfflineToOnlineTrainer).

| [`LabelProvenance`](generated/torchrl.trainers.reward_feedback.LabelProvenance.html#torchrl.trainers.reward_feedback.LabelProvenance)(*args, **kwargs) | Record which episode ends must survive later reward corrections. |
| --- | --- |
| [`RewardFeedbackHook`](generated/torchrl.trainers.reward_feedback.RewardFeedbackHook.html#torchrl.trainers.reward_feedback.RewardFeedbackHook)(replay_buffer, ...[, ...]) | Request success labels for recent transitions and optionally correct replay. |
| [`RewardModelHook`](generated/torchrl.trainers.reward_feedback.RewardModelHook.html#torchrl.trainers.reward_feedback.RewardModelHook)(classifier, replay_buffer, ...) | Refit a binary success classifier and relabel unchecked replay transitions. |
| [`HumanFeedbackLogger`](generated/torchrl.trainers.reward_feedback.HumanFeedbackLogger.html#torchrl.trainers.reward_feedback.HumanFeedbackLogger)(*, control_freq[, ...]) | Log human effort, predicted successes and reward errors on `pre_steps_log`. |
| [`ClaimedPositives`](generated/torchrl.trainers.reward_feedback.ClaimedPositives.html#torchrl.trainers.reward_feedback.ClaimedPositives)(*args, **kwargs) | Query rule asking about every claimed success, oldest or newest first. |
| [`TopConfidence`](generated/torchrl.trainers.reward_feedback.TopConfidence.html#torchrl.trainers.reward_feedback.TopConfidence)(*args, **kwargs) | Query rule asking about the states the reward model is most sure are successes. |
| [`OracleAnswerer`](generated/torchrl.trainers.reward_feedback.OracleAnswerer.html#torchrl.trainers.reward_feedback.OracleAnswerer)(*args, **kwargs) | Answer success questions using a stored ground-truth flag. |
| [`QueryBudget`](generated/torchrl.trainers.reward_feedback.QueryBudget.html#torchrl.trainers.reward_feedback.QueryBudget)(rate) | Hands out questions at a fixed rate per 1000 collected frames. |
| [`reward_patch`](generated/torchrl.trainers.reward_feedback.reward_patch.html#torchrl.trainers.reward_feedback.reward_patch)(label, boundary, *[, failure, ...]) | Convert success labels into rewards and episode-end flags. |

## SAC optimization

Updates the critic on every step and the actor and temperature every few
steps, as HIL-SERL does.

| [`SACOptimizationStepper`](generated/torchrl.trainers.algorithms.SACOptimizationStepper.html#torchrl.trainers.algorithms.SACOptimizationStepper)(critic_optimizer, ...) | Update SAC critics every step and the actor and temperature at a fixed interval. |
| --- | --- |