# DefaultOptimizationStepper

*class*torchrl.trainers.DefaultOptimizationStepper(*loss_components: Sequence[str] | None = None*, ***, *compile: bool | dict[str, Any] = False*, *cudagraph: bool = False*, *warmup_steps: int = 5*)[[source]](../../_modules/torchrl/trainers/trainers.html#DefaultOptimizationStepper)

Run one optimizer step per minibatch.

Use `make_forward_backward()` to call `optimizer.step()` yourself.

Parameters:

**loss_components** (*sequence**of**str**,**optional*) - Keys to sum for backward.
Defaults to all keys starting with `loss`.

Keyword Arguments:

- **compile** (*bool**or**dict**,**optional*) - Set to `True` or pass options to
[`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile) for forward and backward. Defaults to `False`.
- **cudagraph** (*bool**,**optional*) - Capture forward, backward and clipping
on the first minibatch. Defaults to `False`.
- **warmup_steps** (*int**,**optional*) - Warmup passes before CUDA graph capture.
Defaults to `5`.

CUDA graphs require detached, fixed-shape batches on one GPU and a
graph-safe loss that leaves its inputs unchanged. Avoid concurrent CUDA
work during capture. During replay, keep training modes and clipping
settings fixed and update parameters, buffers and gradients in place.

`grad_norm` is the total gradient norm before clipping. The stepper
converts the norm for logging only after clipping. This prevents
overflow during conversion from changing the gradients.

See also [`DefaultOptimizationStepperConfig`](torchrl.trainers.algorithms.configs.DefaultOptimizationStepperConfig.html#torchrl.trainers.algorithms.configs.DefaultOptimizationStepperConfig).

Examples

```
>>> import torch
>>> from tensordict import TensorDict
>>> from tensordict.nn import TensorDictModule
>>> from torchrl.trainers import DefaultOptimizationStepper
>>> layer = torch.nn.Linear(1, 1, bias=False)
>>> loss = TensorDictModule(layer, ["x"], ["loss"], inplace=False)
>>> optimizer = torch.optim.SGD(loss.parameters(), lr=0.1)
>>> update = DefaultOptimizationStepper().make_forward_backward(loss, optimizer)
>>> metrics = update(TensorDict({"x": torch.ones(1, 1)}, [1]))
>>> optimizer.step()
>>> metrics["grad_norm"]
tensor(1.)
```

make_forward_backward(*loss_module: [Module](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)*, *optimizer: [Optimizer](https://docs.pytorch.org/docs/stable/optim.html#torch.optim.Optimizer)*, ***, *clip_grad_norm: bool = True*, *clip_norm: float | None = None*) → Callable[[[TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)], [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)][[source]](../../_modules/torchrl/trainers/trainers.html#DefaultOptimizationStepper.make_forward_backward)

Build a callable that clears and computes gradients for one minibatch.

Use one stepper per learner. Call `optimizer.step()` to apply the gradients.

Parameters:

- **loss_module** ([*torch.nn.Module*](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)) - Returns a TensorDict of losses and metrics.
- **optimizer** ([*torch.optim.Optimizer*](https://docs.pytorch.org/docs/stable/optim.html#torch.optim.Optimizer)) - Owns the parameters to update.

Keyword Arguments:

- **clip_grad_norm** (*bool**,**optional*) - Clip by norm (`True`, default)
or by value (`False`).
- **clip_norm** ([*float*](torchrl.data.llm.TopKRewardSelector.html#torchrl.data.llm.TopKRewardSelector.float)*,**optional*) - Clipping threshold. Defaults to
`None` (no clipping).

Returns:

A callable taking a TensorDict minibatch and returning detached metrics.

step(*trainer: [Trainer](torchrl.trainers.Trainer.html#torchrl.trainers.Trainer)*, *sub_batch: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)*) → [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)[[source]](../../_modules/torchrl/trainers/trainers.html#DefaultOptimizationStepper.step)

Perform one optimization step on a `sub_batch`.

Parameters:

- **trainer** ([*Trainer*](torchrl.trainers.Trainer.html#torchrl.trainers.Trainer)) - The trainer executing the optimization loop.
- **sub_batch** (*TensorDictBase*) - Batch used for this optimization step.

Returns:

A TensorDict containing detached scalar metrics for logging.