# AMPLoss

*class*torchrl.objectives.AMPLoss(**args*, ***kwargs*)[[source]](../../_modules/torchrl/objectives/amp.html#AMPLoss)

Adversarial Motion Priors discriminator loss.

The discriminator scores state transitions and the squared input-gradient
norm on reference transitions is penalized. `variant` picks the
discriminator objective and the style reward returned by
`style_reward()`, which the policy is trained on, usually blended
with a task reward:

- `"least_squares"` (the paper's): reference transitions are pushed to
`1` and policy transitions to `-1`, and the reward is
\(\max(0, 1 - \frac{1}{4} (D - 1)^2)\).
- `"logistic"`: a logistic loss with reference transitions labelled
`1` and policy transitions `0`, and the reward is
\(-\log(1 - \sigma(D))\), capped at \(-\log(10^{-4})\), as in
the Isaac Gym and skrl AMP implementations.

See [Peng et al. (2021), AMP: Adversarial Motion Priors for Stylized
Physics-Based Character Control](https://arxiv.org/abs/2104.02180).

Parameters:

**discriminator_network** (*TensorDictModule*) - reads the transition features
from its `in_keys` (for instance `"observation"` and
`("next", "observation")`) and writes one score per transition.

Keyword Arguments:

- **gradient_penalty** ([*float*](torchrl.data.llm.TopKRewardSelector.html#torchrl.data.llm.TopKRewardSelector.float)*,**optional*) - weight \(w_{gp}\) of the
penalty \(\frac{w_{gp}}{2} \|\nabla D\|^2\) on reference
transitions. Defaults to `10.0`.
- **variant** (*str**,**optional*) - `"least_squares"` or `"logistic"`.
Defaults to `"least_squares"`.
- **reduction** (*str**,**optional*) - `"none"`, `"mean"` or `"sum"`.
Defaults to `"mean"`.

The input tensordict holds policy transitions at the discriminator's
`in_keys` and as many reference transitions under the `"expert"`
entry, with the same keys and batch size.

Examples

```
>>> import torch
>>> from tensordict import TensorDict
>>> from tensordict.nn import TensorDictModule
>>> from torchrl.modules import MLP
>>> from torchrl.objectives import AMPLoss
>>> discriminator = TensorDictModule(
... MLP(in_features=6, out_features=1, num_cells=[32, 32]),
... in_keys=["observation", ("next", "observation")],
... out_keys=["discriminator_score"],
... )
>>> loss = AMPLoss(discriminator)
>>> transitions = lambda: TensorDict(
... observation=torch.randn(8, 3),
... next=TensorDict(observation=torch.randn(8, 3), batch_size=[8]),
... batch_size=[8],
... )
>>> data = transitions()
>>> data["expert"] = transitions()
>>> losses = loss(data)
>>> sorted(losses.keys())
['loss_discriminator', 'loss_gradient_penalty']
>>> loss.style_reward(transitions())["style_reward"].shape
torch.Size([8, 1])
```

default_keys

alias of `_AcceptedKeys`

forward(*tensordict: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase) = None*) → [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)[[source]](../../_modules/torchrl/objectives/amp.html#AMPLoss.forward)

It is designed to read an input TensorDict and return another tensordict with loss keys named "loss*".

Splitting the loss in its component can then be used by the trainer to log the various loss values throughout
training. Other scalars present in the output tensordict will be logged too.

Parameters:

**tensordict** - an input tensordict with the values required to compute the loss.

Returns:

A new tensordict with no batch dimension containing various loss scalars which will be named "loss*". It
is essential that the losses are returned with this name as they will be read by the trainer before
backpropagation.

*property*in_keys*: list[[NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey)]*

The keys that the module reads from the input tensordict.

style_reward(*tensordict: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)*) → [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)[[source]](../../_modules/torchrl/objectives/amp.html#AMPLoss.style_reward)

Writes the style reward of each transition in `tensordict`.

Parameters:

**tensordict** (*TensorDictBase*) - transitions at the discriminator's
`in_keys`, for instance a collected batch.

Returns:

the same tensordict, with the `[*batch, 1]` reward at
`tensor_keys.style_reward`.