# SACOptimizationStepper

*class*torchrl.trainers.algorithms.SACOptimizationStepper(*critic_optimizer: [Optimizer](https://docs.pytorch.org/docs/stable/optim.html#torch.optim.Optimizer)*, *actor_optimizer: [Optimizer](https://docs.pytorch.org/docs/stable/optim.html#torch.optim.Optimizer)*, *alpha_optimizer: [Optimizer](https://docs.pytorch.org/docs/stable/optim.html#torch.optim.Optimizer) | None = None*, ***, *actor_update_interval: int = 1*, *loss_keys: Sequence[str] | None = None*, *log_keys: Sequence[str] = ('alpha', 'entropy')*, *compile: bool | Mapping[str, Any] = False*)[[source]](../../_modules/torchrl/trainers/algorithms/sac.html#SACOptimizationStepper)

Update SAC critics every step and the actor and temperature at a fixed interval.

Use this to tune the critic-to-actor update ratio independently of collection.
Actor and temperature updates start on the first step. All losses and
gradients are computed each step; only optimizer steps are delayed.
Gradients are cleared even for skipped updates. The first step rejects
parameters that receive gradients but belong to no optimizer.

HIL-SERL uses two critic updates per actor update
(Luo et al., [https://arxiv.org/abs/2410.21845](https://arxiv.org/abs/2410.21845)).

Parameters:

- **critic_optimizer** (*optim.Optimizer*) - optimizer of the Q-value networks,
and of the state-value network of a version 1 `SACLoss`.
- **actor_optimizer** (*optim.Optimizer*) - optimizer of the actor network.
- **alpha_optimizer** (*optim.Optimizer**,**optional*) - optimizer of the entropy
temperature. Defaults to `None`, which omits `"loss_alpha"`
from the default objective and keeps the temperature fixed.

Keyword Arguments:

- **actor_update_interval** (*int**,**optional*) - critic updates per actor and
temperature update. Defaults to `1`.
- **loss_keys** (*sequence**of**str**,**optional*) - entries summed for backpropagation
on every step. Defaults to `None`: use `"loss_qvalue"` and
`"loss_actor"`, add `"loss_alpha"` when its optimizer is supplied,
and add `"loss_value"` for SAC v1. An explicit sequence replaces
these defaults; list each key once.
- **log_keys** (*sequence**of**str**,**optional*) - entries of the loss output that are
returned for logging, besides `loss_keys`. Missing entries are
skipped. Defaults to `("alpha", "entropy")`.
- **compile** (*bool**or**dict**,**optional*) - compile the loss and backward pass
after one eager warm-up. A dict supplies [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile)
keyword arguments; optimizer steps remain eager. Defaults to `False`.

`SACTrainerConfig` builds this
stepper from the trainer's loss module when `actor_update_interval` or a
per-network optimizer is set.

Examples

Build a stepper for SAC v2, then pass it as `optimization_stepper` to
[`SACTrainer`](torchrl.trainers.algorithms.SACTrainer.html#torchrl.trainers.algorithms.SACTrainer) or [`OfflineToOnlineTrainer`](torchrl.trainers.algorithms.OfflineToOnlineTrainer.html#torchrl.trainers.algorithms.OfflineToOnlineTrainer).

```
>>> from torch import nn, optim
>>> from tensordict.nn import NormalParamExtractor, TensorDictModule
>>> from torchrl.modules import ProbabilisticActor, TanhNormal, ValueOperator
>>> from torchrl.objectives import SACLoss
>>> from torchrl.trainers.algorithms import SACOptimizationStepper
>>> actor = ProbabilisticActor(
... TensorDictModule(
... nn.Sequential(nn.Linear(3, 4), NormalParamExtractor()),
... in_keys=["observation"], out_keys=["loc", "scale"],
... ),
... in_keys=["loc", "scale"], distribution_class=TanhNormal,
... )
>>> critic = ValueOperator(nn.Linear(5, 1), in_keys=["observation", "action"])
>>> loss = SACLoss(actor, critic, target_entropy=-2.0)
>>> stepper = SACOptimizationStepper(
... optim.Adam(loss.qvalue_network_params.flatten_keys().values()),
... optim.Adam(loss.actor_network_params.flatten_keys().values()),
... optim.Adam([loss.log_alpha]),
... actor_update_interval=2,
... )
```

step(*trainer: [Trainer](torchrl.trainers.Trainer.html#torchrl.trainers.Trainer)*, *sub_batch: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)*) → [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)[[source]](../../_modules/torchrl/trainers/algorithms/sac.html#SACOptimizationStepper.step)

Perform one optimization step on a `sub_batch`.

Parameters:

- **trainer** ([*Trainer*](torchrl.trainers.Trainer.html#torchrl.trainers.Trainer)) - The trainer executing the optimization loop.
- **sub_batch** (*TensorDictBase*) - Batch used for this optimization step.

Returns:

A TensorDict containing detached scalar metrics for logging.