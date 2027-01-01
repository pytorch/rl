# torchrl.trainers.algorithms.configs.trainers.SACTrainerConfig

*class*torchrl.trainers.algorithms.configs.trainers.SACTrainerConfig(*collector: Any*, *total_frames: int*, *optim_steps_per_batch: int | None*, *loss_module: Any*, *optimizer: Any*, *logger: Any*, *save_trainer_file: Any*, *replay_buffer: Any*, *frame_skip: int = 1*, *clip_grad_norm: bool = True*, *clip_norm: float | None = None*, *progress_bar: bool = True*, *seed: int | None = None*, *save_trainer_interval: int = 10000*, *log_interval: int = 10000*, *create_env_fn: Any = None*, *actor_network: Any = None*, *critic_network: Any = None*, *target_net_updater: Any = None*, *async_collection: bool = False*, *log_timings: bool = False*, *auto_log_optim_steps: bool = True*, *batch_size: int | None = None*, *learner_backend: str = 'local'*, *learner_backend_options: dict[str, Any] | None = None*, *learner_poll_interval: float = 0.05*, *enable_logging: bool = True*, *log_rewards: bool = True*, *log_actions: bool = True*, *log_observations: bool = False*, *done_key: Any = 'done'*, *terminated_key: Any = 'terminated'*, *reward_key: Any = 'reward'*, *episode_reward_key: Any = 'reward_sum'*, *action_key: Any = 'action'*, *observation_key: Any = 'observation'*, *hooks: list[Any] | None = None*, *checkpoint: Any = None*, *checkpoint_rotation: Any = None*, *checkpoint_metadata: Any = None*, *optimization_stepper: Any = None*, *collector_policy: Any = None*, *optimizer_critic: Any = None*, *optimizer_actor: Any = None*, *optimizer_alpha: Any = None*, *actor_update_interval: int | None = None*, *_target_: str = 'torchrl.trainers.algorithms.configs.trainers._make_sac_trainer'*)[[source]](../../_modules/torchrl/trainers/algorithms/configs/trainers.html#SACTrainerConfig)

Hydra configuration for [`SACTrainer`](torchrl.trainers.algorithms.SACTrainer.html#torchrl.trainers.algorithms.SACTrainer).

Exposes the trainer's constructor arguments. Setting `actor_update_interval`
or `optimizer_critic`, `optimizer_actor` or `optimizer_alpha` builds a
[`SACOptimizationStepper`](torchrl.trainers.algorithms.SACOptimizationStepper.html#torchrl.trainers.algorithms.SACOptimizationStepper). Each optimizer
factory receives parameters from the instantiated loss; `optimizer` is the
fallback factory. Critics include SAC v1's value network, and a temperature
optimizer is built only for trainable `log_alpha`. Alternatively, supply
`optimization_stepper` without any optimizer fields or interval.

`collector_policy` accepts a module sharing the loss's actor parameters or
a factory called with that actor, such as a Hydra `_partial_` that wraps it
in an exploration policy.