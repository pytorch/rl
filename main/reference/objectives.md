# torchrl.objectives package

TorchRL provides a comprehensive collection of loss modules for reinforcement learning algorithms.
These losses are designed to be stateful, reusable, and follow the tensordict convention.

## Key Features

- **Stateful objects**: Contain trainable parameters accessible via `loss_module.parameters()`
- **TensorDict convention**: Input and output use TensorDict format
- **Structured output**: Loss values returned with `"loss_<name>"` keys
- **Value estimators**: Support for TD(0), TD(λ), GAE, and more
- **Vmap support**: Efficient batched operations with customizable randomness modes

## Quick Example

```
from torchrl.objectives import DDPGLoss
from torchrl.modules import Actor, ValueOperator

# Create loss module
loss = DDPGLoss(
 actor_network=actor,
 value_network=value,
 gamma=0.99,
)

# Compute loss
td = collector.rollout()
loss_vals = loss(td)

# Get total loss
total_loss = sum(v for k, v in loss_vals.items() if k.startswith("loss_"))
```

## Documentation Sections

- [Common Components](objectives_common.html)

- [LossModule](generated/torchrl.objectives.LossModule.html)
- [add_random_module](generated/torchrl.objectives.add_random_module.html)
- [Masked reduction](objectives_common.html#masked-reduction)
- [Value Estimators](objectives_common.html#value-estimators)
- [Optimization utilities](objectives_common.html#optimization-utilities)
- [Value-Based Methods](objectives_value.html)

- [DQNLoss](generated/torchrl.objectives.DQNLoss.html)
- [DistributionalDQNLoss](generated/torchrl.objectives.DistributionalDQNLoss.html)
- [IQLLoss](generated/torchrl.objectives.IQLLoss.html)
- [DiscreteIQLLoss](generated/torchrl.objectives.DiscreteIQLLoss.html)
- [CQLLoss](generated/torchrl.objectives.CQLLoss.html)
- [DiscreteCQLLoss](generated/torchrl.objectives.DiscreteCQLLoss.html)
- [Parallel Q-Network lambda returns](objectives_value.html#parallel-q-network-lambda-returns)
- [Policy Gradient Methods](objectives_policy.html)

- [PPOLoss](generated/torchrl.objectives.PPOLoss.html)
- [ClipPPOLoss](generated/torchrl.objectives.ClipPPOLoss.html)
- [KLPENPPOLoss](generated/torchrl.objectives.KLPENPPOLoss.html)
- [A2CLoss](generated/torchrl.objectives.A2CLoss.html)
- [ReinforceLoss](generated/torchrl.objectives.ReinforceLoss.html)
- [Decoupled proximal policy (PPO-EWMA)](objectives_policy.html#decoupled-proximal-policy-ppo-ewma)
- [Actor-Critic Methods](objectives_actorcritic.html)

- [DDPGLoss](generated/torchrl.objectives.DDPGLoss.html)
- [SACLoss](generated/torchrl.objectives.SACLoss.html)
- [TQCLoss](generated/torchrl.objectives.TQCLoss.html)
- [DiscreteSACLoss](generated/torchrl.objectives.DiscreteSACLoss.html)
- [TD3Loss](generated/torchrl.objectives.TD3Loss.html)
- [REDQLoss](generated/torchrl.objectives.REDQLoss.html)
- [CrossQLoss](generated/torchrl.objectives.CrossQLoss.html)
- [Offline RL Methods](objectives_offline.html)

- [CQLLoss](generated/torchrl.objectives.CQLLoss.html)
- [DiscreteCQLLoss](generated/torchrl.objectives.DiscreteCQLLoss.html)
- [IQLLoss](generated/torchrl.objectives.IQLLoss.html)
- [DiscreteIQLLoss](generated/torchrl.objectives.DiscreteIQLLoss.html)
- [TD3BCLoss](generated/torchrl.objectives.TD3BCLoss.html)
- [FQLLoss](generated/torchrl.objectives.FQLLoss.html)
- [TransitiveQLoss](generated/torchrl.objectives.TransitiveQLoss.html)
- [Flow Q-learning](objectives_offline.html#flow-q-learning)
- [Transitive RL](objectives_offline.html#transitive-rl)
- [Multi-Agent Objectives](objectives_multiagent.html)

- [MAPPO and IPPO](objectives_multiagent.html#mappo-and-ippo)
- [QMixer](objectives_multiagent.html#qmixer)
- [Other Loss Modules](objectives_other.html)

- [ACTLoss](generated/torchrl.objectives.ACTLoss.html)
- [AMPLoss](generated/torchrl.objectives.AMPLoss.html)
- [BCLoss](generated/torchrl.objectives.BCLoss.html)
- [DiffusionBCLoss](generated/torchrl.objectives.DiffusionBCLoss.html)
- [GAILLoss](generated/torchrl.objectives.GAILLoss.html)
- [DTLoss](generated/torchrl.objectives.DTLoss.html)
- [OnlineDTLoss](generated/torchrl.objectives.OnlineDTLoss.html)
- [DreamerActorLoss](generated/torchrl.objectives.DreamerActorLoss.html)
- [DreamerModelLoss](generated/torchrl.objectives.DreamerModelLoss.html)
- [DreamerValueLoss](generated/torchrl.objectives.DreamerValueLoss.html)
- [WorldModelLoss](generated/torchrl.objectives.WorldModelLoss.html)
- [TdMpc2Loss](generated/torchrl.objectives.TdMpc2Loss.html)
- [ExponentialQuadraticCost](generated/torchrl.objectives.ExponentialQuadraticCost.html)
- [RNDLoss](generated/torchrl.objectives.RNDLoss.html)
- [DreamerV3](objectives_other.html#dreamerv3)
- [DreamerV3 in a nutshell](dreamer_v3.html)

- [Paper and maintained implementation](dreamer_v3.html#paper-and-maintained-implementation)
- [Nomenclature](dreamer_v3.html#nomenclature)
- [How the RSSM works](dreamer_v3.html#how-the-rssm-works)
- [Selecting the sequence backend](dreamer_v3.html#selecting-the-sequence-backend)
- [The three objectives](dreamer_v3.html#the-three-objectives)
- [Reconstruction heads](dreamer_v3.html#reconstruction-heads)
- [Optimization and training loop](dreamer_v3.html#optimization-and-training-loop)
- [API map](dreamer_v3.html#api-map)
- [Checkpoint ownership](dreamer_v3.html#checkpoint-ownership)