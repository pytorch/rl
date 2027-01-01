# DefaultOptimizationStepperConfig

*class*torchrl.trainers.algorithms.configs.DefaultOptimizationStepperConfig(*loss_components: list[str] | None = None*, *compile: Any = False*, *cudagraph: bool = False*, *warmup_steps: int = 5*, *_target_: str = 'torchrl.trainers.DefaultOptimizationStepper'*)[[source]](../../_modules/torchrl/trainers/algorithms/configs/hooks.html#DefaultOptimizationStepperConfig)

Hydra configuration for [`DefaultOptimizationStepper`](torchrl.trainers.DefaultOptimizationStepper.html#torchrl.trainers.DefaultOptimizationStepper).

Examples

```
>>> from hydra.utils import instantiate
>>> from torchrl.trainers.algorithms.configs import DefaultOptimizationStepperConfig
>>> stepper = instantiate(DefaultOptimizationStepperConfig(compile={"backend": "eager"}))
```