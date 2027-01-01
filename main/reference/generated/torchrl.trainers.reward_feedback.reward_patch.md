# reward_patch

*class*torchrl.trainers.reward_feedback.reward_patch(*label: [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*, *boundary: [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*, ***, *failure: [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) | None = None*, *reward_key: [NestedKey](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.NestedKey.html#tensordict.NestedKey) = ('next', 'reward')*)[[source]](../../_modules/torchrl/trainers/reward_feedback.html#reward_patch)

Convert success labels into rewards and episode-end flags.

Rewards are 1 for success and 0 otherwise. Successes and recorded failures
terminate; other recorded episode ends truncate, allowing bootstrapping.

Parameters:

- **label** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) - boolean success label, one per transition.
- **boundary** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) - boolean original episode-end flags, one per transition.

Keyword Arguments:

- **failure** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*,**optional*) - boolean failure terminations recorded by
[`LabelProvenance`](torchrl.trainers.reward_feedback.LabelProvenance.html#torchrl.trainers.reward_feedback.LabelProvenance). Defaults to `None` (all false).
- **reward_key** (*NestedKey**,**optional*) - output reward key. Defaults to
`("next", "reward")`; `done`, `terminated` and `truncated`
share its parent key.

Returns:

reward and episode-end updates, each of
shape `[N, 1]`.

Return type:

dict[NestedKey, [torch.Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)]

Examples

```
>>> import torch
>>> from torchrl.trainers.reward_feedback import reward_patch
>>> patch = reward_patch(
... label=torch.tensor([False, False]),
... boundary=torch.tensor([True, True]),
... failure=torch.tensor([False, True]),
... )
>>> patch["next", "terminated"].squeeze(-1)
tensor([False, True])
>>> patch["next", "truncated"].squeeze(-1)
tensor([ True, False])
```