Note

Go to the end
to download the full example code.

# TorchRL trainer: A DQN example

**Author**: [Vincent Moens](https://github.com/vmoens)

TorchRL provides a generic [`Trainer`](../reference/generated/torchrl.trainers.Trainer.html#torchrl.trainers.Trainer) class to handle
your training loop. The trainer executes a nested loop where the outer loop
is the data collection and the inner loop consumes this data or some data
retrieved from the replay buffer to train the model.
At various points in this training loop, hooks can be attached and executed at
given intervals.

In this tutorial, we will be using the trainer class to train a DQN algorithm
to solve the CartPole task from scratch.

Main takeaways:

- Building a trainer with its essential components: data collector, loss
module, replay buffer and optimizer.
- Adding hooks to a trainer, such as loggers, target network updaters and such.

The trainer is fully customisable and offers a large set of functionalities.
The tutorial is organised around its construction.
We will be detailing how to build each of the components of the library first,
and then put the pieces together using the [`Trainer`](../reference/generated/torchrl.trainers.Trainer.html#torchrl.trainers.Trainer)
class.

Along the road, we will also focus on some other aspects of the library:

- how to build an environment in TorchRL, including transforms (e.g. data
normalization, frame concatenation, resizing and turning to grayscale)
and parallel execution. Unlike what we did in the
[DDPG tutorial](coding_ddpg.html#coding-ddpg), we
will normalize the pixels and not the state vector.
- how to design a [`QValueActor`](../reference/generated/torchrl.modules.QValueActor.html#torchrl.modules.QValueActor) object, i.e. an actor
that estimates the action values and picks up the action with the highest
estimated return;
- how to collect data from your environment efficiently and store them
in a replay buffer;
- how to use multi-step, a simple preprocessing step for off-policy algorithms;
- and finally how to evaluate your model.

**Prerequisites**: We encourage you to get familiar with torchrl through the
[PPO tutorial](coding_ppo.html#coding-ppo) first.

## DQN

DQN ([Deep Q-Learning](https://www.cs.toronto.edu/~vmnih/docs/dqn.pdf)) was
the founding work in deep reinforcement learning.

On a high level, the algorithm is quite simple: Q-learning consists in
learning a table of state-action values in such a way that, when
encountering any particular state, we know which action to pick just by
searching for the one with the highest value. This simple setting
requires the actions and states to be
discrete, otherwise a lookup table cannot be built.

DQN uses a neural network that encodes a map from the state-action space to
a value (scalar) space, which amortizes the cost of storing and exploring all
the possible state-action combinations: if a state has not been seen in the
past, we can still pass it in conjunction with the various actions available
through our neural network and get an interpolated value for each of the
actions available.

We will solve the classic control problem of the cart pole. From the
Gymnasium doc from where this environment is retrieved:

A pole is attached by an un-actuated joint to a cart, which moves along a
frictionless track. The pendulum is placed upright on the cart and the goal
is to balance the pole by applying forces in the left and right direction
on the cart.

![Cart Pole](../_images/cartpole_demo.gif)

We do not aim at giving a SOTA implementation of the algorithm, but rather
to provide a high-level illustration of TorchRL features in the context
of this algorithm.

```
import os
import uuid

import torch
from torch import nn
from torchrl.collectors import Collector
from torchrl.data import LazyMemmapStorage, MultiStep, TensorDictReplayBuffer
from torchrl.envs import (
 EnvCreator,
 ExplorationType,
 ParallelEnv,
 RewardScaling,
 StepCounter,
)
from torchrl.envs.libs.gym import GymEnv
from torchrl.envs.transforms import (
 CatFrames,
 Compose,
 GrayScale,
 ObservationNorm,
 Resize,
 ToTensorImage,
 TransformedEnv,
)
from torchrl.modules import DuelingCnnDQNet, EGreedyModule, QValueActor

from torchrl.objectives import DQNLoss, SoftUpdate
from torchrl.record.loggers.csv import CSVLogger
from torchrl.trainers import (
 LogScalar,
 LogValidationReward,
 ReplayBufferTrainer,
 Trainer,
 UpdateWeights,
)

def is_notebook() -> bool:
 try:
 shell = get_ipython().__class__.__name__
 if shell == "ZMQInteractiveShell":
 return True # Jupyter notebook or qtconsole
 elif shell == "TerminalInteractiveShell":
 return False # Terminal running IPython
 else:
 return False # Other type (?)
 except NameError:
 return False # Probably standard Python interpreter
```

Let's get started with the various pieces we need for our algorithm:

- An environment;
- A policy (and related modules that we group under the "model" umbrella);
- A data collector, which makes the policy play in the environment and
delivers training data;
- A replay buffer to store the training data;
- A loss module, which computes the objective function to train our policy
to maximise the return;
- An optimizer, which performs parameter updates based on our loss.

Additional modules include a logger, a recorder (executes the policy in
"eval" mode) and a target network updater. With all these components into
place, it is easy to see how one could misplace or misuse one component in
the training script. The trainer is there to orchestrate everything for you!

## Building the environment

First let's write a helper function that will output an environment. As usual,
the "raw" environment may be too simple to be used in practice and we'll need
some data transformation to expose its output to the policy.

We will be using five transforms:

- [`StepCounter`](../reference/generated/torchrl.envs.transforms.StepCounter.html#torchrl.envs.transforms.StepCounter) to count the number of steps in each trajectory;
- [`ToTensorImage`](../reference/generated/torchrl.envs.transforms.ToTensorImage.html#torchrl.envs.transforms.ToTensorImage) will convert a `[W, H, C]` uint8
tensor in a floating point tensor in the `[0, 1]` space with shape
`[C, W, H]`;
- [`RewardScaling`](../reference/generated/torchrl.envs.transforms.RewardScaling.html#torchrl.envs.transforms.RewardScaling) to reduce the scale of the return;
- [`GrayScale`](../reference/generated/torchrl.envs.transforms.GrayScale.html#torchrl.envs.transforms.GrayScale) will turn our image into grayscale;
- [`Resize`](../reference/generated/torchrl.envs.transforms.Resize.html#torchrl.envs.transforms.Resize) will resize the image in a 64x64 format;
- [`CatFrames`](../reference/generated/torchrl.envs.transforms.CatFrames.html#torchrl.envs.transforms.CatFrames) will concatenate an arbitrary number of
successive frames (`N=4`) in a single tensor along the channel dimension.
This is useful as a single image does not carry information about the
motion of the cartpole. Some memory about past observations and actions
is needed, either via a recurrent neural network or using a stack of
frames.
- [`ObservationNorm`](../reference/generated/torchrl.envs.transforms.ObservationNorm.html#torchrl.envs.transforms.ObservationNorm) which will normalize our observations
given some custom summary statistics.

In practice, our environment builder has two arguments:

- `parallel`: determines whether multiple environments have to be run in
parallel. We stack the transforms after the
[`ParallelEnv`](../reference/generated/torchrl.envs.ParallelEnv.html#torchrl.envs.ParallelEnv) to take advantage
of vectorization of the operations on device, although this would
technically work with every single environment attached to its own set of
transforms.
- `obs_norm_sd` will contain the normalizing constants for
the [`ObservationNorm`](../reference/generated/torchrl.envs.transforms.ObservationNorm.html#torchrl.envs.transforms.ObservationNorm) transform.

```
def make_env(
 parallel=False,
 obs_norm_sd=None,
 num_workers=1,
):
 if obs_norm_sd is None:
 obs_norm_sd = {"standard_normal": True}
 if parallel:

 def maker():
 return GymEnv(
 "CartPole-v1",
 from_pixels=True,
 pixels_only=True,
 device=device,
 )

 base_env = ParallelEnv(
 num_workers,
 EnvCreator(maker),
 # Don't create a sub-process if we have only one worker
 serial_for_single=True,
 mp_start_method=mp_context,
 )
 else:
 base_env = GymEnv(
 "CartPole-v1",
 from_pixels=True,
 pixels_only=True,
 device=device,
 )

 env = TransformedEnv(
 base_env,
 Compose(
 StepCounter(), # to count the steps of each trajectory
 ToTensorImage(),
 RewardScaling(loc=0.0, scale=0.1),
 GrayScale(),
 Resize(64, 64),
 CatFrames(4, in_keys=["pixels"], dim=-3),
 ObservationNorm(in_keys=["pixels"], **obs_norm_sd),
 ),
 )
 return env
```

### Compute normalizing constants

To normalize images, we don't want to normalize each pixel independently
with a full `[C, W, H]` normalizing mask, but with simpler `[C, 1, 1]`
shaped set of normalizing constants (loc and scale parameters).
We will be using the `reduce_dim` argument
of [`init_stats()`](../reference/generated/torchrl.envs.transforms.ObservationNorm.html#torchrl.envs.transforms.ObservationNorm.init_stats) to instruct which
dimensions must be reduced, and the `keep_dims` parameter to ensure that
not all dimensions disappear in the process:

```
def get_norm_stats():
 test_env = make_env()
 test_env.transform[-1].init_stats(
 num_iter=1000, cat_dim=0, reduce_dim=[-1, -2, -4], keep_dims=(-1, -2)
 )
 obs_norm_sd = test_env.transform[-1].state_dict()
 # let's check that normalizing constants have a size of ``[C, 1, 1]`` where
 # ``C=4`` (because of :class:`~torchrl.envs.transforms.CatFrames`).
 print("state dict of the observation norm:", obs_norm_sd)
 test_env.close()
 del test_env
 return obs_norm_sd
```

## Building the model (Deep Q-network)

The following function builds a [`DuelingCnnDQNet`](../reference/generated/torchrl.modules.DuelingCnnDQNet.html#torchrl.modules.DuelingCnnDQNet)
object which is a simple CNN followed by a two-layer MLP. The only trick used
here is that the action values (i.e. left and right action value) are
computed using

\[\mathbb{v} = b(obs) + v(obs) - \mathbb{E}[v(obs)]\]

where \(\mathbb{v}\) is our vector of action values,
\(b\) is a \(\mathbb{R}^n \rightarrow 1\) function and \(v\) is a
\(\mathbb{R}^n \rightarrow \mathbb{R}^m\) function, for
\(n = \# obs\) and \(m = \# actions\).

Our network is wrapped in a [`QValueActor`](../reference/generated/torchrl.modules.QValueActor.html#torchrl.modules.QValueActor),
which will read the state-action
values, pick up the one with the maximum value and write all those results
in the input [`tensordict.TensorDict`](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDict.html#tensordict.TensorDict).

The network's final dimension contains one value per discrete choice, while
the action spec describes the action written to the TensorDict. A categorical
spec therefore represents a scalar action, whereas a one-hot spec includes
the choice dimension in its shape. [`QValueActor`](../reference/generated/torchrl.modules.QValueActor.html#torchrl.modules.QValueActor)
validates that contract through `strict_shape=True`. Use
`strict_shape="auto"` when a compatible output should be reshaped, or
`strict_shape=False` only when another component owns the shape contract.

```
def make_model(dummy_env):
 cnn_kwargs = {
 "num_cells": [32, 64, 64],
 "kernel_sizes": [6, 4, 3],
 "strides": [2, 2, 1],
 "activation_class": nn.ELU,
 # This can be used to reduce the size of the last layer of the CNN
 # "squeeze_output": True,
 # "aggregator_class": nn.AdaptiveAvgPool2d,
 # "aggregator_kwargs": {"output_size": (1, 1)},
 }
 mlp_kwargs = {
 "depth": 2,
 "num_cells": [
 64,
 64,
 ],
 "activation_class": nn.ELU,
 }
 net = DuelingCnnDQNet(
 dummy_env.action_spec.shape[-1], 1, cnn_kwargs, mlp_kwargs
 ).to(device)
 net.value[-1].bias.data.fill_(init_bias)

 actor = QValueActor(net, in_keys=["pixels"], spec=dummy_env.action_spec).to(device)
 # init actor: because the model is composed of lazy conv/linear layers,
 # we must pass a fake batch of data through it to instantiate them.
 tensordict = dummy_env.fake_tensordict()
 actor(tensordict)

 # we join our actor with an EGreedyModule for data collection
 exploration_module = EGreedyModule(
 spec=dummy_env.action_spec,
 annealing_num_steps=total_frames,
 eps_init=eps_greedy_val,
 eps_end=eps_greedy_val_env,
 )
 actor_explore = TensorDictSequential(actor, exploration_module)

 return actor, actor_explore
```

## Collecting and storing data

### Replay buffers

Replay buffers play a central role in off-policy RL algorithms such as DQN.
They constitute the dataset we will be sampling from during training.

Here, we will use a regular sampling strategy, although a prioritized RB
could improve the performance significantly.

We place the storage on disk using
[`LazyMemmapStorage`](../reference/generated/torchrl.data.replay_buffers.LazyMemmapStorage.html#torchrl.data.replay_buffers.LazyMemmapStorage) class. This
storage is created in a lazy manner: it will only be instantiated once the
first batch of data is passed to it.

The only requirement of this storage is that the data passed to it at write
time must always have the same shape.

```
buffer_scratch_dir = tempfile.TemporaryDirectory().name

def get_replay_buffer(buffer_size, n_optim, batch_size, device):
 replay_buffer = TensorDictReplayBuffer(
 batch_size=batch_size,
 storage=LazyMemmapStorage(buffer_size, scratch_dir=buffer_scratch_dir),
 prefetch=n_optim,
 transform=lambda td: td.to(device),
 )
 return replay_buffer
```

### Data collector

As in [PPO](coding_ppo.html#coding-ppo) and
[DDPG](coding_ddpg.html#coding-ddpg), we will be using
a data collector as a dataloader in the outer loop.

We choose the following configuration: we will be running a series of
parallel environments synchronously in parallel in different collectors,
themselves running in parallel but asynchronously.

Note

This feature is only available when running the code within the "spawn"
start method of python multiprocessing library. If this tutorial is run
directly as a script (thereby using the "fork" method) we select the
direct backend of [`Collector`](../reference/generated/torchrl.collectors.Collector.html#torchrl.collectors.Collector).

The advantage of this configuration is that we can balance the amount of
compute that is executed in batch with what we want to be executed
asynchronously. We encourage the reader to experiment how the collection
speed is impacted by modifying the number of collectors (ie the number of
environment constructors passed to the collector) and the number of
environment executed in parallel in each collector (controlled by the
`num_workers` hyperparameter).

Collector's devices are fully parametrizable through the `device` (general),
`policy_device`, `env_device` and `storing_device` arguments.
The `storing_device` argument will modify the
location of the data being collected: if the batches that we are gathering
have a considerable size, we may want to store them on a different location
than the device where the computation is happening. For asynchronous data
collectors such as ours, different storing devices mean that the data that
we collect won't sit on the same device each time, which is something that
out training loop must account for. For simplicity, we set the devices to
the same value for all sub-collectors.

```
def get_collector(
 stats,
 num_collectors,
 actor_explore,
 frames_per_batch,
 total_frames,
 device,
):
 # We can't use nested child processes with mp_start_method="fork"
 if is_fork:
 env_arg = make_env(parallel=True, obs_norm_sd=stats, num_workers=num_workers)
 backend_kwargs = {"backend": "direct"}
 else:
 env_arg = partial(
 make_env,
 parallel=True,
 obs_norm_sd=stats,
 num_workers=num_workers,
 )
 backend_kwargs = {"num_collectors": num_collectors, "sync": False}
 data_collector = Collector(
 env_arg,
 policy=actor_explore,
 frames_per_batch=frames_per_batch,
 total_frames=total_frames,
 # this is the default behavior: the collector runs in ``"random"`` (or explorative) mode
 exploration_type=ExplorationType.RANDOM,
 # We set the all the devices to be identical. Below is an example of
 # heterogeneous devices
 device=device,
 storing_device=device,
 split_trajs=False,
 auto_register_policy_transforms=True,
 postproc=MultiStep(gamma=gamma, n_steps=5),
 **backend_kwargs,
 )
 return data_collector
```

## Loss function

Building our loss function is straightforward: we only need to provide
the model and a bunch of hyperparameters to the DQNLoss class.

### Target parameters

Many off-policy RL algorithms use the concept of "target parameters" when it
comes to estimate the value of the next state or state-action pair.
The target parameters are lagged copies of the model parameters. Because
their predictions mismatch those of the current model configuration, they
help learning by putting a pessimistic bound on the value being estimated.
This is a powerful trick (known as "Double Q-Learning") that is ubiquitous
in similar algorithms.

```
def get_loss_module(actor, gamma):
 loss_module = DQNLoss(actor, delay_value=True)
 loss_module.make_value_estimator(gamma=gamma)
 target_updater = SoftUpdate(loss_module, eps=0.995)
 return loss_module, target_updater
```

## Hyperparameters

Let's start with our hyperparameters. The following setting should work well
in practice, and the performance of the algorithm should hopefully not be
too sensitive to slight variations of these.

```
is_fork = multiprocessing.get_start_method() == "fork"
device = (
 torch.device(0)
 if torch.cuda.is_available() and not is_fork
 else torch.device("cpu")
)
```

### Optimizer

```
# the learning rate of the optimizer
lr = 2e-3
# weight decay
wd = 1e-5
# the beta parameters of Adam
betas = (0.9, 0.999)
# Optimization steps per batch collected (aka UPD or updates per data)
n_optim = 8
```

### DQN parameters

gamma decay factor

```
gamma = 0.99
```

Smooth target network update decay parameter.
This loosely corresponds to a 1/tau interval with hard target network
update

```
tau = 0.02
```

### Data collection and replay buffer

Note

Values to be used for proper training have been commented.

Total frames collected in the environment. In other implementations, the
user defines a maximum number of episodes.
This is harder to do with our data collectors since they return batches
of N collected frames, where N is a constant.
However, one can easily get the same restriction on number of episodes by
breaking the training loop when a certain number
episodes has been collected.

```
total_frames = 5_000 # 500000
```

Random frames used to initialize the replay buffer.

```
init_random_frames = 100 # 1000
```

Frames in each batch collected.

```
frames_per_batch = 32 # 128
```

Frames sampled from the replay buffer at each optimization step

```
batch_size = 32 # 256
```

Size of the replay buffer in terms of frames

```
buffer_size = min(total_frames, 100000)
```

Number of environments run in parallel in each data collector

```
num_workers = 2 # 8
num_collectors = 2 # 4
```

### Environment and exploration

We set the initial and final value of the epsilon factor in Epsilon-greedy
exploration.
Since our policy is deterministic, exploration is crucial: without it, the
only source of randomness would be the environment reset.

```
eps_greedy_val = 0.1
eps_greedy_val_env = 0.005
```

To speed up learning, we set the bias of the last layer of our value network
to a predefined value (this is not mandatory)

```
init_bias = 2.0
```

Note

For fast rendering of the tutorial `total_frames` hyperparameter
was set to a very low number. To get a reasonable performance, use a greater
value e.g. 500000

## Building a Trainer

TorchRL's [`Trainer`](../reference/generated/torchrl.trainers.Trainer.html#torchrl.trainers.Trainer) class constructor takes the
following keyword-only arguments:

- `collector`
- `loss_module`
- `optimizer`
- `logger`: A logger can be
- `total_frames`: this parameter defines the lifespan of the trainer.
- `frame_skip`: when a frame-skip is used, the collector must be made
aware of it in order to accurately count the number of frames
collected etc. Making the trainer aware of this parameter is not
mandatory but helps to have a fairer comparison between settings where
the total number of frames (budget) is fixed but the frame-skip is
variable.

```
stats = get_norm_stats()
test_env = make_env(parallel=False, obs_norm_sd=stats)
# Get model
actor, actor_explore = make_model(test_env)
loss_module, target_net_updater = get_loss_module(actor, gamma)

collector = get_collector(
 stats=stats,
 num_collectors=num_collectors,
 actor_explore=actor_explore,
 frames_per_batch=frames_per_batch,
 total_frames=total_frames,
 device=device,
)
optimizer = torch.optim.Adam(
 loss_module.parameters(), lr=lr, weight_decay=wd, betas=betas
)
exp_name = f"dqn_exp_{uuid.uuid1()}"
tmpdir = tempfile.TemporaryDirectory()
logger = CSVLogger(exp_name=exp_name, log_dir=tmpdir.name)
warnings.warn(f"log dir: {logger.experiment.log_dir}")
```

```
state dict of the observation norm: OrderedDict([('standard_normal', tensor(True)), ('loc', tensor([[[0.9895]],

 [[0.9895]],

 [[0.9895]],

 [[0.9895]]])), ('scale', tensor([[[0.0737]],

 [[0.0737]],

 [[0.0737]],

 [[0.0737]]]))])
```

We can control how often the scalars should be logged. Here we set this
to a low value as our training loop is short:

```
log_interval = 500

trainer = Trainer(
 collector=collector,
 total_frames=total_frames,
 frame_skip=1,
 loss_module=loss_module,
 optimizer=optimizer,
 logger=logger,
 optim_steps_per_batch=n_optim,
 log_interval=log_interval,
)
```

### Registering hooks

Registering hooks can be achieved in two separate ways:

- If the hook has it, the [`register()`](../reference/generated/torchrl.trainers.TrainerHookBase.html#torchrl.trainers.TrainerHookBase.register)
method is the first choice. One just needs to provide the trainer as input
and the hook will be registered with a default name at a default location.
For some hooks, the registration can be quite complex: [`ReplayBufferTrainer`](../reference/generated/torchrl.trainers.ReplayBufferTrainer.html#torchrl.trainers.ReplayBufferTrainer)
requires 3 hooks (`extend`, `sample` and `update_priority`) which
can be cumbersome to implement.

```
buffer_hook = ReplayBufferTrainer(
 get_replay_buffer(buffer_size, n_optim, batch_size=batch_size, device=device),
 flatten_tensordicts=True,
)
buffer_hook.register(trainer)
weight_updater = UpdateWeights(collector, update_weights_interval=1)
weight_updater.register(trainer)
recorder = LogValidationReward(
 record_interval=100, # log every 100 optimization steps
 record_frames=1000, # maximum number of frames in the record
 frame_skip=1,
 policy_exploration=actor_explore,
 environment=test_env,
 exploration_type=ExplorationType.DETERMINISTIC,
 log_keys=[("next", "reward")],
 out_keys={("next", "reward"): "rewards"},
 log_pbar=True,
)
recorder.register(trainer)
```

The exploration module epsilon factor is also annealed:

```
trainer.register_op("post_steps", actor_explore[1].step, frames=frames_per_batch)
```

- Any callable (including [`TrainerHookBase`](../reference/generated/torchrl.trainers.TrainerHookBase.html#torchrl.trainers.TrainerHookBase)
subclasses) can be registered using `register_op()`.
In this case, a location must be explicitly passed (). This method gives
more control over the location of the hook but it also requires more
understanding of the Trainer mechanism.
Check the [trainer documentation](../reference/trainers.html#ref-trainers)
for a detailed description of the trainer hooks.

```
trainer.register_op("post_optim", target_net_updater.step)
```

We can log the training rewards too. Note that this is of limited interest
with CartPole, as rewards are always 1. The discounted sum of rewards is
maximised not by getting higher rewards but by keeping the cart-pole alive
for longer.
This will be reflected by the total_rewards value displayed in the
progress bar.

```
log_reward = LogScalar(log_pbar=True)
log_reward.register(trainer)
```

Note

It is possible to link multiple optimizers to the trainer if needed.
In this case, each optimizer will be tied to a field in the loss
dictionary.
Check the [`OptimizerHook`](../reference/generated/torchrl.trainers.OptimizerHook.html#torchrl.trainers.OptimizerHook) to learn more.

Here we are, ready to train our algorithm! A simple call to
`trainer.train()` and we'll be getting our results logged in.

```
trainer.train()
```

```
0%| | 0/5000 [00:00<?, ?it/s]
 1%| | 32/5000 [00:07<19:27, 4.25it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 1%| | 32/5000 [00:07<19:27, 4.25it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 1%|▏ | 64/5000 [00:07<08:26, 9.75it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 1%|▏ | 64/5000 [00:07<08:26, 9.75it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 2%|▏ | 96/5000 [00:08<04:54, 16.67it/s]
('next', 'reward'): 0.3566, ('next', 'reward')_std: 0.1519, rewards: 0.1000, total_rewards: 0.9346: 2%|▏ | 96/5000 [00:08<04:54, 16.67it/s]
('next', 'reward'): 0.3566, ('next', 'reward')_std: 0.1519, rewards: 0.1000, total_rewards: 0.9346: 3%|▎ | 128/5000 [00:08<03:14, 25.02it/s]
('next', 'reward'): 0.3688, ('next', 'reward')_std: 0.1462, rewards: 0.1000, total_rewards: 0.9346: 3%|▎ | 128/5000 [00:08<03:14, 25.02it/s]
('next', 'reward'): 0.3688, ('next', 'reward')_std: 0.1462, rewards: 0.1000, total_rewards: 0.9346: 3%|▎ | 160/5000 [00:08<02:21, 34.18it/s]
('next', 'reward'): 0.3596, ('next', 'reward')_std: 0.1536, rewards: 0.1000, total_rewards: 0.9346: 3%|▎ | 160/5000 [00:08<02:21, 34.18it/s]
('next', 'reward'): 0.3596, ('next', 'reward')_std: 0.1536, rewards: 0.1000, total_rewards: 0.9346: 4%|▍ | 192/5000 [00:09<01:48, 44.27it/s]
('next', 'reward'): 0.3688, ('next', 'reward')_std: 0.1462, rewards: 0.1000, total_rewards: 0.9346: 4%|▍ | 192/5000 [00:09<01:48, 44.27it/s]
('next', 'reward'): 0.3688, ('next', 'reward')_std: 0.1462, rewards: 0.1000, total_rewards: 0.9346: 4%|▍ | 224/5000 [00:09<01:27, 54.53it/s]
('next', 'reward'): 0.3688, ('next', 'reward')_std: 0.1462, rewards: 0.1000, total_rewards: 0.9346: 4%|▍ | 224/5000 [00:09<01:27, 54.53it/s]
('next', 'reward'): 0.3688, ('next', 'reward')_std: 0.1462, rewards: 0.1000, total_rewards: 0.9346: 5%|▌ | 256/5000 [00:09<01:14, 64.05it/s]
('next', 'reward'): 0.3718, ('next', 'reward')_std: 0.1477, rewards: 0.1000, total_rewards: 0.9346: 5%|▌ | 256/5000 [00:09<01:14, 64.05it/s]
('next', 'reward'): 0.3718, ('next', 'reward')_std: 0.1477, rewards: 0.1000, total_rewards: 0.9346: 6%|▌ | 288/5000 [00:09<01:04, 73.31it/s]
('next', 'reward'): 0.3688, ('next', 'reward')_std: 0.1462, rewards: 0.1000, total_rewards: 0.9346: 6%|▌ | 288/5000 [00:09<01:04, 73.31it/s]
('next', 'reward'): 0.3688, ('next', 'reward')_std: 0.1462, rewards: 0.1000, total_rewards: 0.9346: 6%|▋ | 320/5000 [00:10<00:57, 81.05it/s]
('next', 'reward'): 0.3415, ('next', 'reward')_std: 0.1504, rewards: 0.1000, total_rewards: 0.9346: 6%|▋ | 320/5000 [00:10<00:57, 81.05it/s]
('next', 'reward'): 0.3415, ('next', 'reward')_std: 0.1504, rewards: 0.1000, total_rewards: 0.9346: 7%|▋ | 352/5000 [00:10<00:53, 87.20it/s]
('next', 'reward'): 0.3566, ('next', 'reward')_std: 0.1519, rewards: 0.1000, total_rewards: 0.9346: 7%|▋ | 352/5000 [00:10<00:53, 87.20it/s]
('next', 'reward'): 0.3566, ('next', 'reward')_std: 0.1519, rewards: 0.1000, total_rewards: 0.9346: 8%|▊ | 384/5000 [00:10<00:50, 92.32it/s]
('next', 'reward'): 0.3353, ('next', 'reward')_std: 0.1562, rewards: 0.1000, total_rewards: 0.9346: 8%|▊ | 384/5000 [00:10<00:50, 92.32it/s]
('next', 'reward'): 0.3353, ('next', 'reward')_std: 0.1562, rewards: 0.1000, total_rewards: 0.9346: 8%|▊ | 416/5000 [00:11<00:47, 96.51it/s]
('next', 'reward'): 0.3778, ('next', 'reward')_std: 0.1485, rewards: 0.1000, total_rewards: 0.9346: 8%|▊ | 416/5000 [00:11<00:47, 96.51it/s]
('next', 'reward'): 0.3778, ('next', 'reward')_std: 0.1485, rewards: 0.1000, total_rewards: 0.9346: 9%|▉ | 448/5000 [00:11<00:45, 100.59it/s]
('next', 'reward'): 0.3688, ('next', 'reward')_std: 0.1462, rewards: 0.1000, total_rewards: 0.9346: 9%|▉ | 448/5000 [00:11<00:45, 100.59it/s]
('next', 'reward'): 0.3688, ('next', 'reward')_std: 0.1462, rewards: 0.1000, total_rewards: 0.9346: 10%|▉ | 480/5000 [00:11<00:43, 103.52it/s]
('next', 'reward'): 0.4082, ('next', 'reward')_std: 0.1378, rewards: 0.1000, total_rewards: 0.9346: 10%|▉ | 480/5000 [00:11<00:43, 103.52it/s]
('next', 'reward'): 0.4082, ('next', 'reward')_std: 0.1378, rewards: 0.1000, total_rewards: 0.9346: 10%|█ | 512/5000 [00:12<00:44, 101.67it/s]
('next', 'reward'): 0.3869, ('next', 'reward')_std: 0.1461, rewards: 0.1000, total_rewards: 0.9346: 10%|█ | 512/5000 [00:12<00:44, 101.67it/s]
('next', 'reward'): 0.3869, ('next', 'reward')_std: 0.1461, rewards: 0.1000, total_rewards: 0.9346: 11%|█ | 544/5000 [00:12<00:42, 103.93it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 11%|█ | 544/5000 [00:12<00:42, 103.93it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 12%|█▏ | 576/5000 [00:12<00:43, 102.88it/s]
('next', 'reward'): 0.4021, ('next', 'reward')_std: 0.1384, rewards: 0.1000, total_rewards: 0.9346: 12%|█▏ | 576/5000 [00:12<00:43, 102.88it/s]
('next', 'reward'): 0.4021, ('next', 'reward')_std: 0.1384, rewards: 0.1000, total_rewards: 0.9346: 12%|█▏ | 608/5000 [00:13<00:42, 103.76it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 12%|█▏ | 608/5000 [00:13<00:42, 103.76it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 13%|█▎ | 640/5000 [00:13<00:41, 105.35it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 13%|█▎ | 640/5000 [00:13<00:41, 105.35it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 13%|█▎ | 672/5000 [00:13<00:40, 105.83it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 13%|█▎ | 672/5000 [00:13<00:40, 105.83it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 14%|█▍ | 704/5000 [00:13<00:40, 106.79it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 14%|█▍ | 704/5000 [00:13<00:40, 106.79it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 15%|█▍ | 736/5000 [00:14<00:39, 106.99it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 15%|█▍ | 736/5000 [00:14<00:39, 106.99it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 15%|█▌ | 768/5000 [00:14<00:39, 107.86it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 15%|█▌ | 768/5000 [00:14<00:39, 107.86it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 16%|█▌ | 800/5000 [00:14<00:39, 107.11it/s]
('next', 'reward'): 0.3869, ('next', 'reward')_std: 0.1461, rewards: 0.1000, total_rewards: 0.9346: 16%|█▌ | 800/5000 [00:14<00:39, 107.11it/s]
('next', 'reward'): 0.3869, ('next', 'reward')_std: 0.1461, rewards: 0.1000, total_rewards: 0.9346: 17%|█▋ | 832/5000 [00:15<00:38, 107.99it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 17%|█▋ | 832/5000 [00:15<00:38, 107.99it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 17%|█▋ | 864/5000 [00:15<00:38, 108.57it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 17%|█▋ | 864/5000 [00:15<00:38, 108.57it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 18%|█▊ | 896/5000 [00:15<00:37, 109.77it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 18%|█▊ | 896/5000 [00:15<00:37, 109.77it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 19%|█▊ | 928/5000 [00:15<00:37, 108.49it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 19%|█▊ | 928/5000 [00:15<00:37, 108.49it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 19%|█▉ | 960/5000 [00:16<00:37, 106.72it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 19%|█▉ | 960/5000 [00:16<00:37, 106.72it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 20%|█▉ | 992/5000 [00:16<00:37, 106.49it/s]
('next', 'reward'): 0.4082, ('next', 'reward')_std: 0.1378, rewards: 0.1000, total_rewards: 0.9346: 20%|█▉ | 992/5000 [00:16<00:37, 106.49it/s]
('next', 'reward'): 0.4082, ('next', 'reward')_std: 0.1378, rewards: 0.1000, total_rewards: 0.9346: 20%|██ | 1024/5000 [00:16<00:36, 108.35it/s]
('next', 'reward'): 0.4173, ('next', 'reward')_std: 0.1331, rewards: 0.1000, total_rewards: 0.9346: 20%|██ | 1024/5000 [00:16<00:36, 108.35it/s]
('next', 'reward'): 0.4173, ('next', 'reward')_std: 0.1331, rewards: 0.1000, total_rewards: 0.9346: 21%|██ | 1056/5000 [00:17<00:36, 108.31it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 21%|██ | 1056/5000 [00:17<00:36, 108.31it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 22%|██▏ | 1088/5000 [00:17<00:37, 103.40it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 22%|██▏ | 1088/5000 [00:17<00:37, 103.40it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 22%|██▏ | 1120/5000 [00:17<00:37, 103.72it/s]
('next', 'reward'): 0.4021, ('next', 'reward')_std: 0.1384, rewards: 0.1000, total_rewards: 0.9346: 22%|██▏ | 1120/5000 [00:17<00:37, 103.72it/s]
('next', 'reward'): 0.4021, ('next', 'reward')_std: 0.1384, rewards: 0.1000, total_rewards: 0.9346: 23%|██▎ | 1152/5000 [00:18<00:37, 103.31it/s]
('next', 'reward'): 0.3718, ('next', 'reward')_std: 0.1477, rewards: 0.1000, total_rewards: 0.9346: 23%|██▎ | 1152/5000 [00:18<00:37, 103.31it/s]
('next', 'reward'): 0.3718, ('next', 'reward')_std: 0.1477, rewards: 0.1000, total_rewards: 0.9346: 24%|██▎ | 1184/5000 [00:18<00:36, 104.53it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 24%|██▎ | 1184/5000 [00:18<00:36, 104.53it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 24%|██▍ | 1216/5000 [00:18<00:36, 105.01it/s]
('next', 'reward'): 0.4173, ('next', 'reward')_std: 0.1331, rewards: 0.1000, total_rewards: 0.9346: 24%|██▍ | 1216/5000 [00:18<00:36, 105.01it/s]
('next', 'reward'): 0.4173, ('next', 'reward')_std: 0.1331, rewards: 0.1000, total_rewards: 0.9346: 25%|██▍ | 1248/5000 [00:19<00:35, 105.70it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 25%|██▍ | 1248/5000 [00:19<00:35, 105.70it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 26%|██▌ | 1280/5000 [00:19<00:35, 105.71it/s]
('next', 'reward'): 0.4082, ('next', 'reward')_std: 0.1378, rewards: 0.1000, total_rewards: 0.9346: 26%|██▌ | 1280/5000 [00:19<00:35, 105.71it/s]
('next', 'reward'): 0.4082, ('next', 'reward')_std: 0.1378, rewards: 0.1000, total_rewards: 0.9346: 26%|██▌ | 1312/5000 [00:19<00:34, 105.63it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 26%|██▌ | 1312/5000 [00:19<00:34, 105.63it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 27%|██▋ | 1344/5000 [00:19<00:34, 106.18it/s]
('next', 'reward'): 0.4173, ('next', 'reward')_std: 0.1331, rewards: 0.1000, total_rewards: 0.9346: 27%|██▋ | 1344/5000 [00:19<00:34, 106.18it/s]
('next', 'reward'): 0.4173, ('next', 'reward')_std: 0.1331, rewards: 0.1000, total_rewards: 0.9346: 28%|██▊ | 1376/5000 [00:20<00:33, 107.99it/s]
('next', 'reward'): 0.4082, ('next', 'reward')_std: 0.1378, rewards: 0.1000, total_rewards: 0.9346: 28%|██▊ | 1376/5000 [00:20<00:33, 107.99it/s]
('next', 'reward'): 0.4082, ('next', 'reward')_std: 0.1378, rewards: 0.1000, total_rewards: 0.9346: 28%|██▊ | 1408/5000 [00:20<00:33, 108.75it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 28%|██▊ | 1408/5000 [00:20<00:33, 108.75it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 29%|██▉ | 1440/5000 [00:20<00:32, 109.83it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 29%|██▉ | 1440/5000 [00:20<00:32, 109.83it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 29%|██▉ | 1472/5000 [00:21<00:32, 108.95it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 29%|██▉ | 1472/5000 [00:21<00:32, 108.95it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 30%|███ | 1504/5000 [00:21<00:31, 110.28it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 30%|███ | 1504/5000 [00:21<00:31, 110.28it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 31%|███ | 1536/5000 [00:21<00:31, 108.90it/s]
('next', 'reward'): 0.3778, ('next', 'reward')_std: 0.1485, rewards: 0.1000, total_rewards: 0.9346: 31%|███ | 1536/5000 [00:21<00:31, 108.90it/s]
('next', 'reward'): 0.3778, ('next', 'reward')_std: 0.1485, rewards: 0.1000, total_rewards: 0.9346: 31%|███▏ | 1568/5000 [00:21<00:31, 110.12it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 31%|███▏ | 1568/5000 [00:21<00:31, 110.12it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 32%|███▏ | 1600/5000 [00:22<00:30, 109.97it/s]
('next', 'reward'): 0.4173, ('next', 'reward')_std: 0.1331, rewards: 0.1000, total_rewards: 0.9346: 32%|███▏ | 1600/5000 [00:22<00:30, 109.97it/s]
('next', 'reward'): 0.4173, ('next', 'reward')_std: 0.1331, rewards: 0.1000, total_rewards: 0.9346: 33%|███▎ | 1632/5000 [00:22<00:30, 110.87it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 33%|███▎ | 1632/5000 [00:22<00:30, 110.87it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 33%|███▎ | 1664/5000 [00:22<00:30, 111.16it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 33%|███▎ | 1664/5000 [00:22<00:30, 111.16it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 34%|███▍ | 1696/5000 [00:23<00:29, 110.19it/s]
('next', 'reward'): 0.3718, ('next', 'reward')_std: 0.1477, rewards: 0.1000, total_rewards: 0.9346: 34%|███▍ | 1696/5000 [00:23<00:29, 110.19it/s]
('next', 'reward'): 0.3718, ('next', 'reward')_std: 0.1477, rewards: 0.1000, total_rewards: 0.9346: 35%|███▍ | 1728/5000 [00:23<00:30, 108.38it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 35%|███▍ | 1728/5000 [00:23<00:30, 108.38it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 35%|███▌ | 1760/5000 [00:23<00:29, 108.88it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 35%|███▌ | 1760/5000 [00:23<00:29, 108.88it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 36%|███▌ | 1792/5000 [00:24<00:30, 106.05it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 36%|███▌ | 1792/5000 [00:24<00:30, 106.05it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 36%|███▋ | 1824/5000 [00:24<00:29, 107.14it/s]
('next', 'reward'): 0.3718, ('next', 'reward')_std: 0.1477, rewards: 0.1000, total_rewards: 0.9346: 36%|███▋ | 1824/5000 [00:24<00:29, 107.14it/s]
('next', 'reward'): 0.3718, ('next', 'reward')_std: 0.1477, rewards: 0.1000, total_rewards: 0.9346: 37%|███▋ | 1856/5000 [00:24<00:29, 107.67it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 37%|███▋ | 1856/5000 [00:24<00:29, 107.67it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 38%|███▊ | 1888/5000 [00:24<00:28, 109.04it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 38%|███▊ | 1888/5000 [00:24<00:28, 109.04it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 38%|███▊ | 1920/5000 [00:25<00:28, 107.65it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 38%|███▊ | 1920/5000 [00:25<00:28, 107.65it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 39%|███▉ | 1952/5000 [00:25<00:28, 105.99it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 39%|███▉ | 1952/5000 [00:25<00:28, 105.99it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 40%|███▉ | 1984/5000 [00:25<00:28, 105.45it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 40%|███▉ | 1984/5000 [00:25<00:28, 105.45it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 40%|████ | 2016/5000 [00:26<00:28, 106.27it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 40%|████ | 2016/5000 [00:26<00:28, 106.27it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 41%|████ | 2048/5000 [00:26<00:27, 106.52it/s]
('next', 'reward'): 0.4173, ('next', 'reward')_std: 0.1331, rewards: 0.1000, total_rewards: 0.9346: 41%|████ | 2048/5000 [00:26<00:27, 106.52it/s]
('next', 'reward'): 0.4173, ('next', 'reward')_std: 0.1331, rewards: 0.1000, total_rewards: 0.9346: 42%|████▏ | 2080/5000 [00:26<00:27, 106.88it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 42%|████▏ | 2080/5000 [00:26<00:27, 106.88it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 42%|████▏ | 2112/5000 [00:26<00:26, 107.56it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 42%|████▏ | 2112/5000 [00:26<00:26, 107.56it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 43%|████▎ | 2144/5000 [00:27<00:26, 107.67it/s]
('next', 'reward'): 0.3718, ('next', 'reward')_std: 0.1477, rewards: 0.1000, total_rewards: 0.9346: 43%|████▎ | 2144/5000 [00:27<00:26, 107.67it/s]
('next', 'reward'): 0.3718, ('next', 'reward')_std: 0.1477, rewards: 0.1000, total_rewards: 0.9346: 44%|████▎ | 2176/5000 [00:27<00:25, 108.63it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 44%|████▎ | 2176/5000 [00:27<00:25, 108.63it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 44%|████▍ | 2208/5000 [00:27<00:25, 108.16it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 44%|████▍ | 2208/5000 [00:27<00:25, 108.16it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 45%|████▍ | 2240/5000 [00:28<00:25, 106.20it/s]
('next', 'reward'): 0.3688, ('next', 'reward')_std: 0.1462, rewards: 0.1000, total_rewards: 0.9346: 45%|████▍ | 2240/5000 [00:28<00:25, 106.20it/s]
('next', 'reward'): 0.3688, ('next', 'reward')_std: 0.1462, rewards: 0.1000, total_rewards: 0.9346: 45%|████▌ | 2272/5000 [00:28<00:25, 105.83it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 45%|████▌ | 2272/5000 [00:28<00:25, 105.83it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 46%|████▌ | 2304/5000 [00:28<00:25, 105.82it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 46%|████▌ | 2304/5000 [00:28<00:25, 105.82it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 47%|████▋ | 2336/5000 [00:29<00:25, 105.13it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 47%|████▋ | 2336/5000 [00:29<00:25, 105.13it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 47%|████▋ | 2368/5000 [00:29<00:25, 104.46it/s]
('next', 'reward'): 0.4021, ('next', 'reward')_std: 0.1384, rewards: 0.1000, total_rewards: 0.9346: 47%|████▋ | 2368/5000 [00:29<00:25, 104.46it/s]
('next', 'reward'): 0.4021, ('next', 'reward')_std: 0.1384, rewards: 0.1000, total_rewards: 0.9346: 48%|████▊ | 2400/5000 [00:29<00:24, 104.71it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 48%|████▊ | 2400/5000 [00:29<00:24, 104.71it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 49%|████▊ | 2432/5000 [00:30<00:24, 105.10it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 49%|████▊ | 2432/5000 [00:30<00:24, 105.10it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 49%|████▉ | 2464/5000 [00:30<00:23, 105.74it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 49%|████▉ | 2464/5000 [00:30<00:23, 105.74it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 50%|████▉ | 2496/5000 [00:30<00:23, 106.20it/s]
('next', 'reward'): 0.4082, ('next', 'reward')_std: 0.1378, rewards: 0.1000, total_rewards: 0.9346: 50%|████▉ | 2496/5000 [00:30<00:23, 106.20it/s]
('next', 'reward'): 0.4082, ('next', 'reward')_std: 0.1378, rewards: 0.1000, total_rewards: 0.9346: 51%|█████ | 2528/5000 [00:30<00:22, 107.54it/s]
('next', 'reward'): 0.4021, ('next', 'reward')_std: 0.1384, rewards: 0.1000, total_rewards: 0.9346: 51%|█████ | 2528/5000 [00:30<00:22, 107.54it/s]
('next', 'reward'): 0.4021, ('next', 'reward')_std: 0.1384, rewards: 0.1000, total_rewards: 0.9346: 51%|█████ | 2560/5000 [00:31<00:22, 107.51it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 51%|█████ | 2560/5000 [00:31<00:22, 107.51it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 52%|█████▏ | 2592/5000 [00:31<00:22, 107.52it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 52%|█████▏ | 2592/5000 [00:31<00:22, 107.52it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 52%|█████▏ | 2624/5000 [00:31<00:22, 106.67it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 52%|█████▏ | 2624/5000 [00:31<00:22, 106.67it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 53%|█████▎ | 2656/5000 [00:32<00:22, 104.87it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 53%|█████▎ | 2656/5000 [00:32<00:22, 104.87it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 54%|█████▍ | 2688/5000 [00:32<00:21, 107.23it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 54%|█████▍ | 2688/5000 [00:32<00:21, 107.23it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 54%|█████▍ | 2720/5000 [00:32<00:21, 107.15it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 54%|█████▍ | 2720/5000 [00:32<00:21, 107.15it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 55%|█████▌ | 2752/5000 [00:32<00:20, 109.45it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 55%|█████▌ | 2752/5000 [00:32<00:20, 109.45it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 56%|█████▌ | 2784/5000 [00:33<00:20, 107.67it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 56%|█████▌ | 2784/5000 [00:33<00:20, 107.67it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 56%|█████▋ | 2816/5000 [00:33<00:19, 109.75it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 56%|█████▋ | 2816/5000 [00:33<00:19, 109.75it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 57%|█████▋ | 2848/5000 [00:33<00:19, 109.59it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 57%|█████▋ | 2848/5000 [00:33<00:19, 109.59it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 58%|█████▊ | 2880/5000 [00:34<00:19, 110.74it/s]
('next', 'reward'): 0.4082, ('next', 'reward')_std: 0.1378, rewards: 0.1000, total_rewards: 0.9346: 58%|█████▊ | 2880/5000 [00:34<00:19, 110.74it/s]
('next', 'reward'): 0.4082, ('next', 'reward')_std: 0.1378, rewards: 0.1000, total_rewards: 0.9346: 58%|█████▊ | 2912/5000 [00:34<00:19, 109.58it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 58%|█████▊ | 2912/5000 [00:34<00:19, 109.58it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 59%|█████▉ | 2944/5000 [00:34<00:18, 110.65it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 59%|█████▉ | 2944/5000 [00:34<00:18, 110.65it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 60%|█████▉ | 2976/5000 [00:35<00:18, 106.75it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 60%|█████▉ | 2976/5000 [00:35<00:18, 106.75it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 60%|██████ | 3008/5000 [00:35<00:18, 107.73it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 60%|██████ | 3008/5000 [00:35<00:18, 107.73it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 61%|██████ | 3040/5000 [00:35<00:18, 107.62it/s]
('next', 'reward'): 0.3778, ('next', 'reward')_std: 0.1485, rewards: 0.1000, total_rewards: 0.9346: 61%|██████ | 3040/5000 [00:35<00:18, 107.62it/s]
('next', 'reward'): 0.3778, ('next', 'reward')_std: 0.1485, rewards: 0.1000, total_rewards: 0.9346: 61%|██████▏ | 3072/5000 [00:35<00:18, 106.88it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 61%|██████▏ | 3072/5000 [00:35<00:18, 106.88it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 0.9346: 62%|██████▏ | 3104/5000 [00:36<00:17, 107.10it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 62%|██████▏ | 3104/5000 [00:36<00:17, 107.10it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 63%|██████▎ | 3136/5000 [00:36<00:17, 108.13it/s]
('next', 'reward'): 0.4173, ('next', 'reward')_std: 0.1331, rewards: 0.1000, total_rewards: 0.9346: 63%|██████▎ | 3136/5000 [00:36<00:17, 108.13it/s]
('next', 'reward'): 0.4173, ('next', 'reward')_std: 0.1331, rewards: 0.1000, total_rewards: 0.9346: 63%|██████▎ | 3168/5000 [00:36<00:16, 108.40it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 63%|██████▎ | 3168/5000 [00:36<00:16, 108.40it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 64%|██████▍ | 3200/5000 [00:37<00:16, 107.92it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 64%|██████▍ | 3200/5000 [00:37<00:16, 107.92it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 0.9346: 65%|██████▍ | 3232/5000 [00:44<02:09, 13.67it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 65%|██████▍ | 3232/5000 [00:44<02:09, 13.67it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 65%|██████▌ | 3264/5000 [00:44<01:34, 18.42it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 65%|██████▌ | 3264/5000 [00:44<01:34, 18.42it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 66%|██████▌ | 3296/5000 [00:44<01:09, 24.42it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 66%|██████▌ | 3296/5000 [00:44<01:09, 24.42it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 67%|██████▋ | 3328/5000 [00:45<00:52, 31.72it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 67%|██████▋ | 3328/5000 [00:45<00:52, 31.72it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 67%|██████▋ | 3360/5000 [00:45<00:40, 40.45it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 67%|██████▋ | 3360/5000 [00:45<00:40, 40.45it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 68%|██████▊ | 3392/5000 [00:45<00:32, 50.15it/s]
('next', 'reward'): 0.4173, ('next', 'reward')_std: 0.1331, rewards: 0.1000, total_rewards: 11.1111: 68%|██████▊ | 3392/5000 [00:45<00:32, 50.15it/s]
('next', 'reward'): 0.4173, ('next', 'reward')_std: 0.1331, rewards: 0.1000, total_rewards: 11.1111: 68%|██████▊ | 3424/5000 [00:46<00:26, 59.63it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 68%|██████▊ | 3424/5000 [00:46<00:26, 59.63it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 69%|██████▉ | 3456/5000 [00:46<00:22, 69.48it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 69%|██████▉ | 3456/5000 [00:46<00:22, 69.48it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 70%|██████▉ | 3488/5000 [00:46<00:19, 77.76it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 70%|██████▉ | 3488/5000 [00:46<00:19, 77.76it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 70%|███████ | 3520/5000 [00:46<00:17, 85.49it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 70%|███████ | 3520/5000 [00:46<00:17, 85.49it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 71%|███████ | 3552/5000 [00:47<00:15, 91.32it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 71%|███████ | 3552/5000 [00:47<00:15, 91.32it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 72%|███████▏ | 3584/5000 [00:47<00:14, 96.47it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 72%|███████▏ | 3584/5000 [00:47<00:14, 96.47it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 72%|███████▏ | 3616/5000 [00:47<00:13, 99.36it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 72%|███████▏ | 3616/5000 [00:47<00:13, 99.36it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 73%|███████▎ | 3648/5000 [00:48<00:13, 101.86it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 73%|███████▎ | 3648/5000 [00:48<00:13, 101.86it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 74%|███████▎ | 3680/5000 [00:48<00:12, 101.79it/s]
('next', 'reward'): 0.4173, ('next', 'reward')_std: 0.1331, rewards: 0.1000, total_rewards: 11.1111: 74%|███████▎ | 3680/5000 [00:48<00:12, 101.79it/s]
('next', 'reward'): 0.4173, ('next', 'reward')_std: 0.1331, rewards: 0.1000, total_rewards: 11.1111: 74%|███████▍ | 3712/5000 [00:48<00:12, 104.74it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 74%|███████▍ | 3712/5000 [00:48<00:12, 104.74it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 75%|███████▍ | 3744/5000 [00:48<00:11, 106.39it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 75%|███████▍ | 3744/5000 [00:48<00:11, 106.39it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 76%|███████▌ | 3776/5000 [00:49<00:11, 107.99it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 76%|███████▌ | 3776/5000 [00:49<00:11, 107.99it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 76%|███████▌ | 3808/5000 [00:49<00:11, 107.17it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 76%|███████▌ | 3808/5000 [00:49<00:11, 107.17it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 77%|███████▋ | 3840/5000 [00:49<00:10, 108.76it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 77%|███████▋ | 3840/5000 [00:49<00:10, 108.76it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 77%|███████▋ | 3872/5000 [00:50<00:10, 108.64it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 77%|███████▋ | 3872/5000 [00:50<00:10, 108.64it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 78%|███████▊ | 3904/5000 [00:50<00:10, 108.98it/s]
('next', 'reward'): 0.4082, ('next', 'reward')_std: 0.1378, rewards: 0.1000, total_rewards: 11.1111: 78%|███████▊ | 3904/5000 [00:50<00:10, 108.98it/s]
('next', 'reward'): 0.4082, ('next', 'reward')_std: 0.1378, rewards: 0.1000, total_rewards: 11.1111: 79%|███████▊ | 3936/5000 [00:50<00:09, 108.90it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 79%|███████▊ | 3936/5000 [00:50<00:09, 108.90it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 79%|███████▉ | 3968/5000 [00:51<00:09, 108.02it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 79%|███████▉ | 3968/5000 [00:51<00:09, 108.02it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 80%|████████ | 4000/5000 [00:51<00:09, 106.98it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 80%|████████ | 4000/5000 [00:51<00:09, 106.98it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 81%|████████ | 4032/5000 [00:51<00:08, 108.62it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 81%|████████ | 4032/5000 [00:51<00:08, 108.62it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 81%|████████▏ | 4064/5000 [00:51<00:08, 109.43it/s]
('next', 'reward'): 0.4082, ('next', 'reward')_std: 0.1378, rewards: 0.1000, total_rewards: 11.1111: 81%|████████▏ | 4064/5000 [00:51<00:08, 109.43it/s]
('next', 'reward'): 0.4082, ('next', 'reward')_std: 0.1378, rewards: 0.1000, total_rewards: 11.1111: 82%|████████▏ | 4096/5000 [00:52<00:08, 108.81it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 82%|████████▏ | 4096/5000 [00:52<00:08, 108.81it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 83%|████████▎ | 4128/5000 [00:52<00:07, 110.49it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 83%|████████▎ | 4128/5000 [00:52<00:07, 110.49it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 83%|████████▎ | 4160/5000 [00:52<00:07, 110.97it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 83%|████████▎ | 4160/5000 [00:52<00:07, 110.97it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 84%|████████▍ | 4192/5000 [00:53<00:07, 110.97it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 84%|████████▍ | 4192/5000 [00:53<00:07, 110.97it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 84%|████████▍ | 4224/5000 [00:53<00:07, 110.65it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 84%|████████▍ | 4224/5000 [00:53<00:07, 110.65it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 85%|████████▌ | 4256/5000 [00:53<00:06, 112.26it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 85%|████████▌ | 4256/5000 [00:53<00:06, 112.26it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 86%|████████▌ | 4288/5000 [00:53<00:06, 109.01it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 86%|████████▌ | 4288/5000 [00:53<00:06, 109.01it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 86%|████████▋ | 4320/5000 [00:54<00:06, 109.12it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 86%|████████▋ | 4320/5000 [00:54<00:06, 109.12it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 87%|████████▋ | 4352/5000 [00:54<00:05, 109.13it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 87%|████████▋ | 4352/5000 [00:54<00:05, 109.13it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 88%|████████▊ | 4384/5000 [00:54<00:05, 110.31it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 88%|████████▊ | 4384/5000 [00:54<00:05, 110.31it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 88%|████████▊ | 4416/5000 [00:55<00:05, 109.43it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 88%|████████▊ | 4416/5000 [00:55<00:05, 109.43it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 89%|████████▉ | 4448/5000 [00:55<00:05, 109.29it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 89%|████████▉ | 4448/5000 [00:55<00:05, 109.29it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 90%|████████▉ | 4480/5000 [00:55<00:04, 108.81it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 90%|████████▉ | 4480/5000 [00:55<00:04, 108.81it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 90%|█████████ | 4512/5000 [00:55<00:04, 109.62it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 90%|█████████ | 4512/5000 [00:55<00:04, 109.62it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 91%|█████████ | 4544/5000 [00:56<00:04, 110.48it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 91%|█████████ | 4544/5000 [00:56<00:04, 110.48it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 92%|█████████▏| 4576/5000 [00:56<00:03, 111.96it/s]
('next', 'reward'): 0.4021, ('next', 'reward')_std: 0.1384, rewards: 0.1000, total_rewards: 11.1111: 92%|█████████▏| 4576/5000 [00:56<00:03, 111.96it/s]
('next', 'reward'): 0.4021, ('next', 'reward')_std: 0.1384, rewards: 0.1000, total_rewards: 11.1111: 92%|█████████▏| 4608/5000 [00:56<00:03, 110.98it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 92%|█████████▏| 4608/5000 [00:56<00:03, 110.98it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 93%|█████████▎| 4640/5000 [00:57<00:03, 110.43it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 93%|█████████▎| 4640/5000 [00:57<00:03, 110.43it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 93%|█████████▎| 4672/5000 [00:57<00:02, 110.70it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 93%|█████████▎| 4672/5000 [00:57<00:02, 110.70it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 94%|█████████▍| 4704/5000 [00:57<00:02, 111.15it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 94%|█████████▍| 4704/5000 [00:57<00:02, 111.15it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 95%|█████████▍| 4736/5000 [00:57<00:02, 111.22it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 95%|█████████▍| 4736/5000 [00:57<00:02, 111.22it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 95%|█████████▌| 4768/5000 [00:58<00:02, 110.70it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 95%|█████████▌| 4768/5000 [00:58<00:02, 110.70it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 96%|█████████▌| 4800/5000 [00:58<00:01, 110.48it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 96%|█████████▌| 4800/5000 [00:58<00:01, 110.48it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 97%|█████████▋| 4832/5000 [00:58<00:01, 109.96it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 97%|█████████▋| 4832/5000 [00:58<00:01, 109.96it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 97%|█████████▋| 4864/5000 [00:59<00:01, 108.10it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 97%|█████████▋| 4864/5000 [00:59<00:01, 108.10it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 98%|█████████▊| 4896/5000 [00:59<00:00, 105.92it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 98%|█████████▊| 4896/5000 [00:59<00:00, 105.92it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 99%|█████████▊| 4928/5000 [00:59<00:00, 105.62it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 99%|█████████▊| 4928/5000 [00:59<00:00, 105.62it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 99%|█████████▉| 4960/5000 [01:00<00:00, 107.57it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 99%|█████████▉| 4960/5000 [01:00<00:00, 107.57it/s]
('next', 'reward'): 0.4295, ('next', 'reward')_std: 0.1204, rewards: 0.1000, total_rewards: 11.1111: 100%|█████████▉| 4992/5000 [01:00<00:00, 109.00it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: 100%|█████████▉| 4992/5000 [01:00<00:00, 109.00it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: : 5024it [01:00, 109.37it/s]
('next', 'reward'): 0.3991, ('next', 'reward')_std: 0.1374, rewards: 0.1000, total_rewards: 11.1111: : 5024it [01:00, 109.37it/s]
```

We can now quickly check the CSVs with the results.

```
def print_csv_files_in_folder(folder_path):
 """
 Find all CSV files in a folder and prints the first 10 lines of each file.

 Args:
 folder_path (str): The relative path to the folder.

 """
 csv_files = []
 output_str = ""
 for dirpath, _, filenames in os.walk(folder_path):
 for file in filenames:
 if file.endswith(".csv"):
 csv_files.append(os.path.join(dirpath, file))
 for csv_file in csv_files:
 output_str += f"File: {csv_file}\n"
 with open(csv_file) as f:
 for i, line in enumerate(f):
 if i == 10:
 break
 output_str += line.strip() + "\n"
 output_str += "\n"
 print(output_str)

print_csv_files_in_folder(logger.experiment.log_dir)

trainer.shutdown()
del trainer
```

```
File: /tmp/tmp99sk1chv/dqn_exp_2a260eb4-05ad-11f2-aa48-be1a9d05b0a6/scalars/('next', 'reward').csv
512,0.3869387209415436
1024,0.41726210713386536
1536,0.37784186005592346
2048,0.41726210713386536
2560,0.39912936091423035
3072,0.39912936091423035
3584,0.42945271730422974
4096,0.42945271730422974
4608,0.42945271730422974

File: /tmp/tmp99sk1chv/dqn_exp_2a260eb4-05ad-11f2-aa48-be1a9d05b0a6/scalars/('next', 'reward')_std.csv
512,0.14612320065498352
1024,0.1331096589565277
1536,0.14853504300117493
2048,0.1331096589565277
2560,0.13742616772651672
3072,0.13742616772651672
3584,0.12037014216184616
4096,0.12037014216184616
4608,0.12037014216184616

File: /tmp/tmp99sk1chv/dqn_exp_2a260eb4-05ad-11f2-aa48-be1a9d05b0a6/scalars/optim_steps.csv
512,128.0
1024,256.0
1536,384.0
2048,512.0
2560,640.0
3072,768.0
3584,896.0
4096,1024.0
4608,1152.0

File: /tmp/tmp99sk1chv/dqn_exp_2a260eb4-05ad-11f2-aa48-be1a9d05b0a6/scalars/loss.csv
512,0.5886186957359314
1024,0.311057984828949
1536,0.25639525055885315
2048,0.22290298342704773
2560,0.2980727255344391
3072,0.24663807451725006
3584,0.29153817892074585
4096,0.37998366355895996
4608,0.4141448736190796

File: /tmp/tmp99sk1chv/dqn_exp_2a260eb4-05ad-11f2-aa48-be1a9d05b0a6/scalars/grad_norm_0.csv
512,4.528020858764648
1024,3.2384538650512695
1536,2.799708843231201
2048,3.0894265174865723
2560,3.7846741676330566
3072,2.670987367630005
3584,3.1141655445098877
4096,4.131006717681885
4608,4.096436977386475

File: /tmp/tmp99sk1chv/dqn_exp_2a260eb4-05ad-11f2-aa48-be1a9d05b0a6/scalars/rewards.csv
3232,0.10000000894069672

File: /tmp/tmp99sk1chv/dqn_exp_2a260eb4-05ad-11f2-aa48-be1a9d05b0a6/scalars/total_rewards.csv
3232,11.111111640930176
```

## Conclusion and possible improvements

In this tutorial we have learned:

- How to write a Trainer, including building its components and registering
them in the trainer;
- How to code a DQN algorithm, including how to create a policy that picks
up the action with the highest value with
`QValueNetwork`;
- How to build a multiprocessed data collector;

Possible improvements to this tutorial could include:

- A prioritized replay buffer could also be used. This will give a
higher priority to samples that have the worst value accuracy.
Learn more on the
[replay buffer section](../reference/data_replaybuffers.html#ref-buffers)
of the documentation.
- A distributional loss (see [`DistributionalDQNLoss`](../reference/generated/torchrl.objectives.DistributionalDQNLoss.html#torchrl.objectives.DistributionalDQNLoss)
for more information).
- More fancy exploration techniques, such as [`NoisyLinear`](../reference/generated/torchrl.modules.NoisyLinear.html#torchrl.modules.NoisyLinear) layers and such.

**Total running time of the script:** (1 minutes 14.997 seconds)

[`Download Jupyter notebook: coding_dqn.ipynb`](../_downloads/25730743bad2ad4374b1a37c2e8d077a/coding_dqn.ipynb)

[`Download Python source code: coding_dqn.py`](../_downloads/be66e8850a06844c91f6264538ad69e8/coding_dqn.py)

[`Download zipped: coding_dqn.zip`](../_downloads/29e38ada65547ef361ed2ee56525e971/coding_dqn.zip)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)