# Vectorized and Parallel Environments

Vectorized (or better: parallel) environments is a common feature in Reinforcement Learning
where executing the environment step can be cpu-intensive.
Some libraries such as [gym3](https://github.com/openai/gym3) or [EnvPool](https://github.com/sail-sg/envpool)
offer interfaces to execute batches of environments simultaneously.
While they often offer a very competitive computational advantage, they do not
necessarily scale to the wide variety of environment libraries supported by TorchRL.
Therefore, TorchRL offers its own, generic [`ParallelEnv`](generated/torchrl.envs.ParallelEnv.html#torchrl.envs.ParallelEnv) class to run multiple
environments in parallel.
As this class inherits from [`SerialEnv`](generated/torchrl.envs.SerialEnv.html#torchrl.envs.SerialEnv), it enjoys the exact same API as other environment.
Of course, a [`ParallelEnv`](generated/torchrl.envs.ParallelEnv.html#torchrl.envs.ParallelEnv) will have a batch size that corresponds to its environment count:

Note

Given the library's many optional dependencies (eg, Gym, Gymnasium, and many others)
warnings can quickly become quite annoying in multiprocessed / distributed settings.
By default, TorchRL filters out these warnings in sub-processes. If one still wishes to
see these warnings, they can be displayed by setting `torchrl.filter_warnings_subprocess=False`.

It is important that your environment specs match the input and output that it sends and receives, as
[`ParallelEnv`](generated/torchrl.envs.ParallelEnv.html#torchrl.envs.ParallelEnv) will create buffers from these specs to communicate with the spawn processes.
Check the [`check_env_specs()`](generated/torchrl.envs.check_env_specs.html#torchrl.envs.check_env_specs) method for a sanity check.

Parallel environment

```
>>> def make_env():
 ... return GymEnv("Pendulum-v1", from_pixels=True, g=9.81, device="cuda:0")
 >>> check_env_specs(env) # this must pass for ParallelEnv to work
 >>> env = ParallelEnv(4, make_env)
 >>> print(env.batch_size)
 torch.Size([4])
```

[`ParallelEnv`](generated/torchrl.envs.ParallelEnv.html#torchrl.envs.ParallelEnv) allows to retrieve the attributes from its contained environments:
one can simply call:

Parallel environment attributes

```
>>> a, b, c, d = env.g # gets the g-force of the various envs, which we set to 9.81 before
 >>> print(a)
 9.81
```

Batched environments can be indexed with integers, slices, integer numpy arrays
or integer torch tensors. Indexing returns a live batched-env view over the
selected workers. For example, `env23 = env[2:]` keeps talking to the same
workers as `env`; stepping or resetting `env23` updates those workers rather
than a detached copy. Integer indexing preserves a singleton batch. The parent
batched environment owns the workers: closing an indexed view only closes that
view object, while closing the parent shuts down the shared workers and makes
existing indexed views unusable. The view keeps its parent alive, so rebinding
`env = env[:1]` remains usable; close the final view when it is no longer
needed.

Note

*A note on performance*: launching a [`ParallelEnv`](generated/torchrl.envs.ParallelEnv.html#torchrl.envs.ParallelEnv) can take quite some time
as it requires to launch as many python instances as there are processes. Due to
the time that it takes to run `import torch` (and other imports), starting the
parallel env can be a bottleneck. This is why, for instance, TorchRL tests are so slow.
Once the environment is launched, a great speedup should be observed.

Environments with especially expensive constructors can avoid a second,
parent-side construction pass by setting `metadata_from_workers=True`.
In this opt-in mode, the real worker environments report their metadata before
normal initialization. The workers start eagerly, their tensor schemas are
validated for compatibility, and no temporary environment is created in the
parent. The shared buffers are allocated once the workers have reported
their specs and handed to them, so `use_buffers` keeps its usual meaning
and default. All workers must expose the same tensor schema: specs
and example tensors may only differ in non-tensor payload values (such as
language instructions). Environments with genuinely heterogeneous specs
should keep the default metadata path. At shutdown, workers started in this
mode are closed one at a time to bound teardown resource spikes; the
per-worker grace period is controlled by the `shutdown_timeout` argument.
Convenience constructors that create a [`ParallelEnv`](generated/torchrl.envs.ParallelEnv.html#torchrl.envs.ParallelEnv) from
`num_workers` (for example `GymEnv("Pendulum-v1", num_workers=4)`)
enable worker-originated metadata automatically when the worker schemas are
compatible. Native vectorization arguments such as `GymEnv(...,
num_envs=4)` do not create a [`ParallelEnv`](generated/torchrl.envs.ParallelEnv.html#torchrl.envs.ParallelEnv) and are unaffected.
Use one common factory with `create_env_kwargs` for
worker-specific arguments:

```
from functools import partial

make_env = partial(GymEnv, "Pendulum-v1")
env = ParallelEnv(
 4,
 make_env,
 create_env_kwargs=[{"g": 9.0 + worker_idx} for worker_idx in range(4)],
 metadata_from_workers=True,
)
```

Note

*TorchRL requires precise specs*: Another thing to take in consideration is
that [`ParallelEnv`](generated/torchrl.envs.ParallelEnv.html#torchrl.envs.ParallelEnv) (as well as data collectors)
will create data buffers based on the environment specs to pass data from one process
to another. This means that a misspecified spec (input, observation or reward) will
cause a breakage at runtime as the data can't be written on the preallocated buffer.
In general, an environment should be tested using the [`check_env_specs()`](generated/torchrl.envs.check_env_specs.html#torchrl.envs.check_env_specs)
test function before being used in a [`ParallelEnv`](generated/torchrl.envs.ParallelEnv.html#torchrl.envs.ParallelEnv). This function will raise
an assertion error whenever the preallocated buffer and the collected data mismatch.

We also offer the [`SerialEnv`](generated/torchrl.envs.SerialEnv.html#torchrl.envs.SerialEnv) class that enjoys the exact same API but is executed
serially. This is mostly useful for testing purposes, when one wants to assess the
behavior of a [`ParallelEnv`](generated/torchrl.envs.ParallelEnv.html#torchrl.envs.ParallelEnv) without launching the subprocesses.

In addition to [`ParallelEnv`](generated/torchrl.envs.ParallelEnv.html#torchrl.envs.ParallelEnv), which offers process-based parallelism, we also provide a way to create
multithreaded environments with `MultiThreadedEnv`. This class uses [EnvPool](https://github.com/sail-sg/envpool)
library underneath, which allows for higher performance, but at the same time restricts flexibility - one can only
create environments implemented in `EnvPool`. This covers many popular RL environments types (Atari, Classic Control,
etc.), but one can not use an arbitrary TorchRL environment, as it is possible with [`ParallelEnv`](generated/torchrl.envs.ParallelEnv.html#torchrl.envs.ParallelEnv). Run
benchmarks/benchmark_batched_envs.py to compare performance of different ways to parallelize batched environments.

## Vectorized environment classes

| [`SerialEnv`](generated/torchrl.envs.SerialEnv.html#torchrl.envs.SerialEnv)(*args, **kwargs) | Creates a series of environments in the same process.Batched environments allow the user to query an arbitrary method / attribute of the environment running remotely. |
| --- | --- |
| [`ParallelEnv`](generated/torchrl.envs.ParallelEnv.html#torchrl.envs.ParallelEnv)(*args, **kwargs) | Creates one environment per process. |
| [`EnvCreator`](generated/torchrl.envs.EnvCreator.html#torchrl.envs.EnvCreator)(create_env_fn[, ...]) | Environment creator class. |

## Partial steps and partial resets

TorchRL allows environments to reset some but not all the environments, or run a step in one but not all environments.
If there is only one environment in the batch, then a partial reset / step is also allowed with the behavior detailed
below.

### Batching environments and locking the batch

Before detailing what partial resets and partial steps do, we must distinguish cases where an environment has
a batch size of its own (mostly stateful environments) or when the environment is just a mere module that, given an
input of arbitrary size, batches the operations over all elements (mostly stateless environments).

This is controlled via the `batch_locked` attribute: a batch-locked environment requires all input
tensordicts to have the same batch-size as the env's. Typical examples of these environments are
[`GymEnv`](generated/torchrl.envs.GymEnv.html#torchrl.envs.GymEnv) and related. Batch-unlocked envs are by contrast allowed to work with any input size.
Notable examples are [`BraxEnv`](generated/torchrl.envs.BraxEnv.html#torchrl.envs.BraxEnv) or [`JumanjiEnv`](generated/torchrl.envs.JumanjiEnv.html#torchrl.envs.JumanjiEnv).

Executing partial steps in a batch-unlocked environment is straightforward: one just needs to mask the part of the
tensordict that does not need to be executed, pass the other part to step and merge the results with the previous
input.

Batched environments ([`ParallelEnv`](generated/torchrl.envs.ParallelEnv.html#torchrl.envs.ParallelEnv) and [`SerialEnv`](generated/torchrl.envs.SerialEnv.html#torchrl.envs.SerialEnv)) can also deal with
partial steps easily, they just pass the actions to the sub-environments that are required to be executed.

In all other cases, TorchRL assumes that the environment handles the partial steps correctly.

Warning

This means that custom environments may silently run the non-required steps as there is no way for torchrl
to control what happens within the _step method!

### Partial Steps

Partial steps are controlled via the temporary key "_step" which points to a boolean mask of the
size of the tensordict that holds it. The classes armed to deal with this are:

- Batched environments: [`ParallelEnv`](generated/torchrl.envs.ParallelEnv.html#torchrl.envs.ParallelEnv) and [`SerialEnv`](generated/torchrl.envs.SerialEnv.html#torchrl.envs.SerialEnv) will dispatch the
action to and only to the environments where "_step" is True;
- Batch-unlocked environments;
- Unbatched environments (i.e., environments without batch size). In these environments, the [`step()`](generated/torchrl.envs.EnvBase.html#id4)
method will first look for a "_step" entry and, if present, act accordingly.
If a [`Transform`](generated/torchrl.envs.transforms.Transform.html#torchrl.envs.transforms.Transform) instance passes a "_step" entry to the tensordict, it is also captured by
[`TransformedEnv`](generated/torchrl.envs.transforms.TransformedEnv.html#torchrl.envs.transforms.TransformedEnv)'s own _step method which will skip the base_env.step as well as any further
transformation.

When dealing with partial steps, the strategy is always to use the step output and mask missing values with the previous
content of the input tensordict, if present, or a 0-valued tensor if the tensor cannot be found. This means that
if the input tensordict does not contain all the previous observations, then the output tensordict will be 0-valued for
all the non-stepped elements. Within batched environments, data collectors and rollouts utils, this is an issue that
is not observed because these classes handle the passing of data properly.

Partial steps are an essential feature of [`rollout()`](generated/torchrl.envs.EnvBase.html#id2) when break_when_all_done is True,
as the environments with a True done state will need to be skipped during calls to _step.

The [`ConditionalSkip`](generated/torchrl.envs.transforms.ConditionalSkip.html#torchrl.envs.transforms.ConditionalSkip) transform allows you to programmatically ask for (partial) step skips.

### Partial Resets

Partial resets work pretty much like partial steps, but with the "_reset" entry.

The same restrictions of partial steps apply to partial resets.

Likewise, partial resets are an essential feature of [`rollout()`](generated/torchrl.envs.EnvBase.html#id2) when break_when_any_done is True,
as the environments with a True done state will need to be reset, but not others.

See the following paragraph for a deep dive in partial resets within batched and vectorized environments.

### Partial resets in detail

TorchRL uses a private `"_reset"` key to indicate to the environment which
component (sub-environments or agents) should be reset.
This allows to reset some but not all of the components.

The `"_reset"` key has two distinct functionalities:

1. During a call to `_reset()`, the `"_reset"` key may or may
not be present in the input tensordict. TorchRL's convention is that the
absence of the `"_reset"` key at a given `"done"` level indicates
a total reset of that level (unless a `"_reset"` key was found at a level
above, see details below).
If it is present, it is expected that those entries and only those components
where the `"_reset"` entry is `True` (along key and shape dimension) will be reset.

The way an environment deals with the `"_reset"` keys in its `_reset()`
method is proper to its class.
Designing an environment that behaves according to `"_reset"` inputs is the
developer's responsibility, as TorchRL has no control over the inner logic
of `_reset()`. Nevertheless, the following point should be
kept in mind when designing that method.
2. After a call to `_reset()`, the output will be masked with the
`"_reset"` entries and the output of the previous [`step()`](generated/torchrl.envs.EnvBase.html#id4)
will be written wherever the `"_reset"` was `False`. In practice, this
means that if a `"_reset"` modifies data that isn't exposed by it, this
modification will be lost. After this masking operation, the `"_reset"`
entries will be erased from the [`reset()`](generated/torchrl.envs.EnvBase.html#id1) outputs.

It must be pointed out that `"_reset"` is a private key, and it should only be
used when coding specific environment features that are internal facing.
In other words, this should NOT be used outside of the library, and developers
will keep the right to modify the logic of partial resets through `"_reset"`
setting without preliminary warranty, as long as they don't affect TorchRL
internal tests.

Finally, the following assumptions are made and should be kept in mind when
designing reset functionalities:

- Each `"_reset"` is paired with a `"done"` entry (+ `"terminated"` and,
possibly, `"truncated"`). This means that the following structure is not
allowed: `TensorDict({"done": done, "nested": {"_reset": reset}}, [])`, as
the `"_reset"` lives at a different nesting level than the `"done"`.
- A reset at one level does not preclude the presence of a `"_reset"` at lower
levels, but it annihilates its effects. The reason is simply that
whether the `"_reset"` at the root level corresponds to an `all()`, `any()`
or custom call to the nested `"done"` entries cannot be known in advance,
and it is explicitly assumed that the `"_reset"` at the root was placed
there to supersede the nested values (for an example, have a look at
`PettingZooWrapper` implementation where each group has one or more
`"done"` entries associated which is aggregated at the root level with a
`any` or `all` logic depending on the task).
- When calling `env.reset(tensordict)()` with a partial `"_reset"` entry
that will reset some but not all the done sub-environments, the input data
should contain the data of the sub-environments that are __not__ being reset.
The reason for this constrain lies in the fact that the output of the
`env._reset(data)` can only be predicted for the entries that are reset.
For the others, TorchRL cannot know in advance if they will be meaningful or
not. For instance, one could perfectly just pad the values of the non-reset
components, in which case the non-reset data will be meaningless and should
be discarded.

Below, we give some examples of the expected effect that `"_reset"` keys will
have on an environment returning zeros after reset:

```
>>> # single reset at the root
>>> data = TensorDict({"val": [1, 1], "_reset": [False, True]}, [])
>>> env.reset(data)
>>> print(data.get("val")) # only the second value is 0
tensor([1, 0])
>>> # nested resets
>>> data = TensorDict({
... ("agent0", "val"): [1, 1], ("agent0", "_reset"): [False, True],
... ("agent1", "val"): [2, 2], ("agent1", "_reset"): [True, False],
... }, [])
>>> env.reset(data)
>>> print(data.get(("agent0", "val"))) # only the second value is 0
tensor([1, 0])
>>> print(data.get(("agent1", "val"))) # only the first value is 0
tensor([0, 2])
>>> # nested resets are overridden by a "_reset" at the root
>>> data = TensorDict({
... "_reset": [True, True],
... ("agent0", "val"): [1, 1], ("agent0", "_reset"): [False, True],
... ("agent1", "val"): [2, 2], ("agent1", "_reset"): [True, False],
... }, [])
>>> env.reset(data)
>>> print(data.get(("agent0", "val"))) # reset at the root overrides nested
tensor([0, 0])
>>> print(data.get(("agent1", "val"))) # reset at the root overrides nested
tensor([0, 0])
```

Parallel environment reset

```
>>> tensordict = TensorDict({"_reset": [[True], [False], [True], [True]]}, [4])
 >>> env.reset(tensordict) # eliminates the "_reset" entry
 TensorDict(
 fields={
 terminated: Tensor(torch.Size([4, 1]), dtype=torch.bool),
 done: Tensor(torch.Size([4, 1]), dtype=torch.bool),
 pixels: Tensor(torch.Size([4, 500, 500, 3]), dtype=torch.uint8),
 truncated: Tensor(torch.Size([4, 1]), dtype=torch.bool),
 batch_size=torch.Size([4]),
 device=None,
 is_shared=True)
```

## Async environments

Asynchronous environments allow for parallel execution of multiple environments, which can significantly speed up the
data collection process in reinforcement learning.

The AsyncEnvPool class and its subclasses provide a flexible interface for managing these environments using different
backends, such as threading and multiprocessing.

The AsyncEnvPool class serves as a base class for asynchronous environment pools, providing a common interface for
managing multiple environments concurrently. It supports different backends for parallel execution, such as threading
and multiprocessing, and provides methods for asynchronous stepping and resetting of environments.

Contrary to [`ParallelEnv`](generated/torchrl.envs.ParallelEnv.html#torchrl.envs.ParallelEnv), [`AsyncEnvPool`](generated/torchrl.envs.AsyncEnvPool.html#torchrl.envs.AsyncEnvPool) and its subclasses permit the
execution of a given set of sub-environments while another task performed, allowing for complex asynchronous jobs to be
run at the same time. For instance, it is possible to execute some environments while the policy is running based on
the output of others.

This family of classes is particularly interesting when dealing with environments that have a high (and/or variable)
latency.

The multiprocessing backend can use fixed shared-memory slots instead of sending
TensorDict payloads through queues:

```
env = AsyncEnvPool(
 [make_env] * 32,
 backend="multiprocessing",
 exchange="shm",
)
```

This mode requires identical child batch sizes, TensorDict keys, tensor shapes,
and CPU devices. Input entries outside the child schema, such as keys written by
transforms wrapping the pool or by a collector, stay in the parent process and
are merged back into the results, as with the queue exchange. Queue exchange
remains the default for dynamic or non-tensor data. Receive methods also accept `max_get` and `timeout`. `min_get` is a
hard lower bound. The timeout starts when the first result arrives and does not
limit the wait for `min_get` results. After `min_get` is reached, the call
returns when that deadline expires or `max_get` results have arrived. Exchange
statistics are available through `env.stats()`. Dense batches and
per-environment receives own their tensor storage. Aggregate batches returned
with `stack="lazy"` are views over the shared slots and remain valid only until
actions are sent back to the corresponding environments.

Multiprocessing pools can reduce process and command-pipe overhead by hosting
several environments in each worker:

```
env = AsyncEnvPool(
 [make_env] * 64,
 backend="multiprocessing",
 exchange="shm",
 envs_per_worker=4,
)
```

Each worker runs its environments concurrently in threads, so grouping is most
useful for I/O-bound environments. CPU-bound Python environments can contend
for the GIL and should generally keep `envs_per_worker=1`. The process count
is `ceil(num_envs / envs_per_worker)`. Grouping also changes CPU-affinity
granularity: a worker affinity mask applied before its environment threads are
created is inherited by all of them, while tools that pin an already-running
PID may need to target every thread explicitly. Container CPU sets and quotas
apply to the grouped process and all of its threads; use one environment per
worker when environments require independent CPU placement.

### CPU affinity (Linux)

The multiprocessing backend accepts `worker_affinity` to restrict each
worker process to selected CPUs. Pass one CPU mask per worker process or a
callable that returns a mask for a worker index. With `envs_per_worker=4` and
64 environments, provide 16 masks. The mask is applied before environment
threads and factories start, so all environments in a worker and subprocesses
created by their factories inherit the worker's affinity.

This option is intended for deployments where Python workers, CPU-heavy
simulators, and driver services share a constrained CPU set. Without explicit
placement, the scheduler may run them on the same CPUs, increasing contention
and environment step-time jitter. Most applications should leave the option
unset and use the operating system's scheduler.

TorchRL can discover the CPUs available to the current process, but that set
does not reveal which CPUs the application reserves for its driver or other
services, nor how many threads each environment and its subprocesses require.
An automatic partition would therefore impose an arbitrary workload policy and
can reduce throughput. Affinity is explicit for that reason.

```
import os

available_cpus = sorted(os.sched_getaffinity(0))
worker_cpus = available_cpus[:8]
worker_masks = [
 tuple(worker_cpus[start : start + 2])
 for start in range(0, len(worker_cpus), 2)
]
env = AsyncEnvPool(
 [make_env] * len(worker_masks),
 backend="multiprocessing",
 exchange="queue",
 worker_affinity=worker_masks,
)
```

Every subprocess created by an environment factory inherits that worker's
mask. A one-CPU mask therefore confines both the Python worker and all of its
environment subprocesses to that single CPU; use a wider window when the
environment launches CPU-parallel work.

Affinity masks do not replace container resource configuration:

- A process can only run on CPUs granted by its container or cgroup cpuset.
TorchRL validates each mask against `os.sched_getaffinity(0)` before
workers start; build masks from those currently available indices.
- A CFS CPU quota limits CPU time, not CPU placement. Affinity neither bypasses
that quota nor reserves the selected CPUs, and pinning to fewer CPUs than the
quota can reduce usable parallelism.
- In Kubernetes, exclusive container CPUs require the kubelet CPU Manager's
`static` policy, a `Guaranteed` pod, and integer CPU requests (with the
matching limits required for `Guaranteed` QoS). The resulting cpuset bounds
the masks accepted here; the application must still divide those assigned
CPUs between its workers and driver threads.

Note

This class and its subclasses should work when nested in with [`TransformedEnv`](generated/torchrl.envs.transforms.TransformedEnv.html#torchrl.envs.transforms.TransformedEnv) and
batched environments, but users won't currently be able to use the async features of the base environment when
it's nested in these classes. One should prefer nested transformed envs within an AsyncEnvPool instead.
If this is not possible, please raise an issue.

### Classes

- [`AsyncEnvPool`](generated/torchrl.envs.AsyncEnvPool.html#torchrl.envs.AsyncEnvPool): A base class for asynchronous environment pools. It determines the backend
implementation to use based on the provided arguments and manages the lifecycle of the environments.
- [`ProcessorAsyncEnvPool`](generated/torchrl.envs.ProcessorAsyncEnvPool.html#torchrl.envs.ProcessorAsyncEnvPool): An implementation of [`AsyncEnvPool`](generated/torchrl.envs.AsyncEnvPool.html#torchrl.envs.AsyncEnvPool) using
multiprocessing for parallel execution of environments. This class manages a pool of environments across worker
processes and provides methods for asynchronous stepping and resetting using inter-process communication. It is
automatically instantiated when "multiprocessing" is passed as a backend during the
[`AsyncEnvPool`](generated/torchrl.envs.AsyncEnvPool.html#torchrl.envs.AsyncEnvPool) instantiation.
- [`ThreadingAsyncEnvPool`](generated/torchrl.envs.ThreadingAsyncEnvPool.html#torchrl.envs.ThreadingAsyncEnvPool): An implementation of [`AsyncEnvPool`](generated/torchrl.envs.AsyncEnvPool.html#torchrl.envs.AsyncEnvPool) using
threading for parallel execution of environments. This class manages a pool of environments, each running in its own
thread, and provides methods for asynchronous stepping and resetting of environments using a thread pool executor.
It is automatically instantiated when "threading" is passed as a backend during the
[`AsyncEnvPool`](generated/torchrl.envs.AsyncEnvPool.html#torchrl.envs.AsyncEnvPool) instantiation.
- [`FixedBatchedInference`](generated/torchrl.envs.FixedBatchedInference.html#torchrl.envs.FixedBatchedInference): Pads variable-size batches from an
[`AsyncEnvPool`](generated/torchrl.envs.AsyncEnvPool.html#torchrl.envs.AsyncEnvPool) to configured fixed batch sizes for policy inference.

### Example

```
>>> from functools import partial
>>> from torchrl.envs import AsyncEnvPool, GymEnv
>>> import torch
>>> # Choose backend
>>> backend = "threading"
>>> env = AsyncEnvPool(
>>> [partial(GymEnv, "Pendulum-v1"), partial(GymEnv, "CartPole-v1")],
>>> stack="lazy",
>>> backend=backend
>>> )
>>> # Execute a synchronous reset
>>> reset = env.reset()
>>> print(reset)
>>> # Execute a synchronous step
>>> s = env.rand_step(reset)
>>> print(s)
>>> # Execute an asynchronous step in env 0
>>> s0 = s[0]
>>> s0["action"] = torch.randn(1).clamp(-1, 1)
>>> s0["env_index"] = 0
>>> env.async_step_send(s0)
>>> # Receive data
>>> s0_result = env.async_step_recv()
>>> print('result', s0_result)
>>> # Close env
>>> env.close()
```

| [`AsyncEnvPool`](generated/torchrl.envs.AsyncEnvPool.html#torchrl.envs.AsyncEnvPool)(*args, **kwargs) | A base class for asynchronous environment pools, providing a common interface for managing multiple environments concurrently. |
| --- | --- |
| [`FixedBatchedInference`](generated/torchrl.envs.FixedBatchedInference.html#torchrl.envs.FixedBatchedInference)(policy, device, *[, ...]) | Fixed-shape batched inference helper for [`AsyncEnvPool`](generated/torchrl.envs.AsyncEnvPool.html#torchrl.envs.AsyncEnvPool). |
| [`ProcessorAsyncEnvPool`](generated/torchrl.envs.ProcessorAsyncEnvPool.html#torchrl.envs.ProcessorAsyncEnvPool)(*args, **kwargs) | An implementation of AsyncEnvPool using multiprocessing for parallel execution of environments. |
| [`ThreadingAsyncEnvPool`](generated/torchrl.envs.ThreadingAsyncEnvPool.html#torchrl.envs.ThreadingAsyncEnvPool)(*args, **kwargs) | An implementation of AsyncEnvPool using threading for parallel execution of environments. |