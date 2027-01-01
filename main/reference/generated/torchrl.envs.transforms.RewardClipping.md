# RewardClipping

*class*torchrl.envs.transforms.RewardClipping(*clamp_min: float | [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) | None = None*, *clamp_max: float | [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) | None = None*, *in_keys: Sequence[[NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey)] | None = None*, *out_keys: Sequence[[NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey)] | None = None*)[[source]](../../_modules/torchrl/envs/transforms/_reward.html#RewardClipping)

Clips the reward between clamp_min and clamp_max.

Parameters:

- **clamp_min** (*float**or*[*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*,**optional*) - minimum value of the
resulting reward. If `None`, the reward is not bounded from below.
Defaults to `None`.
- **clamp_max** (*float**or*[*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*,**optional*) - maximum value of the
resulting reward. If `None`, the reward is not bounded from above.
Defaults to `None`.
- **in_keys** (*sequence**of**NestedKey**,**optional*) - the reward entries to clip.
Defaults to `["reward"]`.
- **out_keys** (*sequence**of**NestedKey**,**optional*) - the entries where the
clipped rewards are written. Defaults to `in_keys`.

At least one of `clamp_min` and `clamp_max` must be provided. When only
one bound is given, the transformed reward spec is bounded by that value on
one side and by the most extreme value of the clipped reward's dtype on
the other. For example, a floating-point bound promotes integer rewards
to floating point.

Examples

```
>>> import torch
>>> from tensordict import TensorDict
>>> from torchrl.envs import GymEnv, RewardClipping, TransformedEnv
>>> t = RewardClipping(clamp_max=1.0)
>>> td = TensorDict(reward=torch.tensor([[-3.0], [0.5], [2.0]]), batch_size=[3])
>>> t(td)["reward"].squeeze(-1)
tensor([-3.0000, 0.5000, 1.0000])
>>> env = TransformedEnv(GymEnv("Pendulum-v1"), RewardClipping(clamp_min=-1.0))
>>> env.reward_spec.space.low
tensor([-1.])
>>> rollout = env.rollout(10)
>>> assert (rollout["next", "reward"] >= -1.0).all()
```

transform_reward_spec(*reward_spec: [TensorSpec](torchrl.data.TensorSpec.html#torchrl.data.TensorSpec)*) → [TensorSpec](torchrl.data.TensorSpec.html#torchrl.data.TensorSpec)[[source]](../../_modules/torchrl/envs/transforms/_reward.html#RewardClipping.transform_reward_spec)

Transforms the reward spec such that the resulting spec matches transform mapping.

Parameters:

**reward_spec** ([*TensorSpec*](torchrl.data.TensorSpec.html#torchrl.data.TensorSpec)) - spec before the transform

Returns:

expected spec after the transform