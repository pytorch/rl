# InterventionModule

*class*torchrl.modules.InterventionModule(**args*, ***kwargs*)[[source]](../../_modules/torchrl/modules/tensordict_module/exploration.html#InterventionModule)

Lets a person or a script take over from the policy, as in HIL-SERL.

Put it after the policy in a [`TensorDictSequential`](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.nn.TensorDictSequential.html#tensordict.nn.TensorDictSequential).
At each step the intervener proposes an action and a take-over flag; where
the flag is set, its action replaces the policy's. The policy's action and
the flag are saved too, so intervened steps can be routed to a demo buffer.
Like [`EGreedyModule`](torchrl.modules.EGreedyModule.html#torchrl.modules.EGreedyModule), it only acts when the
exploration type is `RANDOM` or unset; otherwise the intervener is not
called.

Reference: Luo et al., "Precise and Dexterous Robotic Manipulation via
Human-in-the-Loop Reinforcement Learning", [https://arxiv.org/abs/2410.21845](https://arxiv.org/abs/2410.21845).

Note

The saved action is the executed one, so this module suits off-policy
losses.

Parameters:

**intervener** (*TensorDictModuleBase*) - reads the policy's input and writes
the proposed action and the take-over flag.

Keyword Arguments:

- **action_key** (*NestedKey**,**optional*) - the policy's action, replaced by the
executed one. Defaults to `"action"`.
- **policy_action_key** (*NestedKey**,**optional*) - where the policy's action is
saved. Defaults to `"policy_action"`.
- **intervention_key** (*NestedKey**,**optional*) - where the take-over flag is
saved, with a trailing dimension of 1. Defaults to
`"intervention"`.
- **intervener_action_key** (*NestedKey**,**optional*) - the intervener's action.
Defaults to `("intervener", "action")`.
- **intervener_active_key** (*NestedKey**,**optional*) - the intervener's take-over
flag, one value per element of the batch of the tensordict holding
the action (for example one per agent). Defaults to
`("intervener", "active")`.
- **spec** ([*TensorSpec*](torchrl.data.TensorSpec.html#torchrl.data.TensorSpec)*,**optional*) - if given, the intervener's action is
projected onto it; a [`Composite`](torchrl.data.Composite.html#torchrl.data.Composite) is indexed
with `action_key`. Defaults to `None`.

Examples

```
>>> import torch
>>> from tensordict import TensorDict
>>> from tensordict.nn import TensorDictModule, TensorDictSequential
>>> from torchrl.envs.utils import ExplorationType, set_exploration_type
>>> from torchrl.modules import InterventionModule
>>> actor = TensorDictModule(torch.nn.Linear(3, 2), in_keys=["observation"], out_keys=["action"])
>>> takeover = TensorDictModule(
... lambda obs: (torch.zeros(*obs.shape[:-1], 2), obs[..., 0] > 0),
... in_keys=["observation"],
... out_keys=[("intervener", "action"), ("intervener", "active")],
... )
>>> policy = TensorDictSequential(actor, InterventionModule(takeover))
>>> td = TensorDict(observation=torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]), batch_size=[2])
>>> with set_exploration_type(ExplorationType.RANDOM):
... out = policy(td)
>>> out["intervention"].squeeze(-1).tolist()
[True, False]
>>> out["action"][0].tolist()
[0.0, 0.0]
```

forward(*tensordict: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)*) → [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)[[source]](../../_modules/torchrl/modules/tensordict_module/exploration.html#InterventionModule.forward)

Define the computation performed at every call.

Should be overridden by all subclasses.

Note

Although the recipe for forward pass needs to be defined within
this function, one should call the `Module` instance afterwards
instead of this since the former takes care of running the
registered hooks while the latter silently ignores them.