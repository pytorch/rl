# InterventionModule

*class*torchrl.modules.InterventionModule(**args*, ***kwargs*)[[source]](../../_modules/torchrl/modules/tensordict_module/exploration.html#InterventionModule)

Lets a person or a script take over from the policy, as in HIL-SERL.

Put it after the policy in a TensorDictSequential. On every step it runs
the intervener, which proposes an action and says whether it takes over.
When it does, the intervener's action is executed; otherwise the policy's
action is used unchanged. The policy's own action and an intervention
flag are saved too, so a replay buffer can send intervened steps where it
needs to, for example to both a demo and an online buffer.

Like EGreedyModule, it acts when the exploration type is `RANDOM` or
unset. Under `DETERMINISTIC`, `MODE` or `MEAN` the intervener is not
called and the policy acts alone, so evaluation run under one of those
types never includes help.

Reference: Luo et al., "Precise and Dexterous Robotic Manipulation via
Human-in-the-Loop Reinforcement Learning" (HIL-SERL),
[https://arxiv.org/abs/2410.21845](https://arxiv.org/abs/2410.21845).

Note

The saved action is the executed one, so use this module with
off-policy losses only. Log-probabilities from the policy describe
the policy's action, not the executed one.

Parameters:

**intervener** (*TensorDictModuleBase*) - a module that reads the policy's
input and writes a proposed action and a take-over flag. It runs
on every exploration step, so devices can be polled from it.

Keyword Arguments:

- **action_key** (*NestedKey**,**optional*) - the action key. It holds the
policy's action on input and the executed action on output.
Defaults to "action".
- **policy_action_key** (*NestedKey**,**optional*) - where the policy's action is
saved. Defaults to "policy_action".
- **intervention_key** (*NestedKey**,**optional*) - where the take-over flag is
saved, one value per action with a trailing dimension of 1. The
batch of actions is the batch size of the tensordict that holds
the action key, and every other dimension of the action belongs
to one action: a scalar discrete action of shape `[B]` gets a
flag of shape `[B, 1]`, an action of shape `[B, 3, 4]` in a
tensordict of batch size `[B]` also gets `[B, 1]`, and an
action under an `"agents"` sub-tensordict of batch size
`[B, A]` gets `[B, A, 1]`. Defaults to "intervention".
- **intervener_action_key** (*NestedKey**,**optional*) - where the intervener
writes its action, shaped like the policy's action. Defaults to
("intervener", "action").
- **intervener_active_key** (*NestedKey**,**optional*) - where the intervener
writes its take-over flag, one value per action (for example one
per agent), so it holds as many values as the batch size of the
tensordict that holds the action. Defaults to
("intervener", "active"). The
intervener's outputs stay in the tensordict during exploration
but are not among this module's `out_keys`, since they are not
written in deterministic mode.
- **spec** ([*TensorSpec*](torchrl.data.TensorSpec.html#torchrl.data.TensorSpec)*,**optional*) - if given, the intervener's action is
clipped to this spec. Defaults to None.

Examples

```
>>> import torch
>>> from tensordict import TensorDict
>>> from tensordict.nn import TensorDictModule, TensorDictSequential
>>> from torchrl.data import Bounded
>>> from torchrl.envs.utils import ExplorationType, set_exploration_type
>>> from torchrl.modules import InterventionModule
>>> actor = TensorDictModule(torch.nn.Linear(3, 2), in_keys=["observation"], out_keys=["action"])
>>> class Takeover(torch.nn.Module):
... def forward(self, observation):
... return torch.full((*observation.shape[:-1], 2), 5.0), observation[..., :1] > 0
>>> intervener = TensorDictModule(
... Takeover(), in_keys=["observation"], out_keys=[("intervener", "action"), ("intervener", "active")]
... )
>>> policy = TensorDictSequential(actor, InterventionModule(intervener, spec=Bounded(-1.0, 1.0, shape=(2,))))
>>> td = TensorDict({"observation": torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])}, batch_size=[2])
>>> with set_exploration_type(ExplorationType.RANDOM):
... out = policy(td)
>>> out["intervention"].squeeze(-1).tolist()
[True, False]
>>> out["action"][0].tolist()
[1.0, 1.0]
>>> bool((out["action"][1] == out["policy_action"][1]).all())
True
>>> with set_exploration_type(ExplorationType.DETERMINISTIC):
... evaluated = policy(td.exclude("action", "intervention", "policy_action"))
>>> evaluated["intervention"].any().item()
False
```

forward(*tensordict: [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)*) → [TensorDictBase](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.TensorDictBase.html#tensordict.TensorDictBase)[[source]](../../_modules/torchrl/modules/tensordict_module/exploration.html#InterventionModule.forward)

Define the computation performed at every call.

Should be overridden by all subclasses.

Note

Although the recipe for forward pass needs to be defined within
this function, one should call the `Module` instance afterwards
instead of this since the former takes care of running the
registered hooks while the latter silently ignores them.