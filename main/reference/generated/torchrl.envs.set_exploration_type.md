# set_exploration_type

torchrl.envs.set_exploration_type(*type: InteractionType | str | None = InteractionType.DETERMINISTIC*, ***, *thread_local: bool | None = None*) → None

Sets the interaction type of all probabilistic modules inside a block of code, or inside a decorated function.

Inside the block, [`interaction_type()`](https://docs.pytorch.org/tensordict/stable/reference/generated/tensordict.nn.interaction_type.html#tensordict.nn.interaction_type)
returns `type`, and every `ProbabilisticTensorDictModule` uses it
instead of its `default_interaction_type`. When the block ends, the
previous value comes back. By default the interaction type applies to
the whole process (see `thread_local`); starting with TensorDict 0.18,
it will apply to the calling thread only.

Parameters:

**type** (*InteractionType**or**str**,**optional*) - the interaction type, for
example `InteractionType.RANDOM` or `"random"` (in any case).
`None` makes each module use its `default_interaction_type`.
Defaults to `InteractionType.DETERMINISTIC`.

Keyword Arguments:

**thread_local** (*bool**,**optional*) - if `True`, the interaction type applies
to the calling thread only, and blocks that other threads enter do
not change it. Inside the block, blocks without this flag that the
same thread enters stay in that thread too. Threads started inside
the block see the process-wide interaction type. If `False`, the
interaction type applies to the whole process. If unspecified
(`None`), it applies to the whole process, as with `False`, and
a thread that reads it while the block is open in another thread,
and that will read another mode in TensorDict 0.18, gets a
`FutureWarning`, once per thread. Starting with TensorDict
0.18, the default will change to `True`. See
[Mode blocks](https://docs.pytorch.org/tensordict/stable/thread_safety.html#thread-safety-modes). Defaults to `None`.

Examples

```
>>> import torch
>>> from torch import distributions as d
>>> from tensordict import TensorDict
>>> from tensordict.nn import (
... InteractionType,
... ProbabilisticTensorDictModule,
... set_interaction_type,
... )
>>> module = ProbabilisticTensorDictModule(
... in_keys=["loc", "scale"], out_keys=["action"], distribution_class=d.Normal
... )
>>> td = TensorDict(loc=torch.zeros(3), scale=torch.ones(3))
>>> module(td)["action"] # default_interaction_type is DETERMINISTIC: the mean
tensor([0., 0., 0.])
>>> _ = torch.manual_seed(0)
>>> with set_interaction_type("random"):
... module(td)["action"]
tensor([ 1.5410, -0.2934, -2.1788])
```

It also works as a decorator:

```
>>> @set_interaction_type(InteractionType.MODE)
... def act(td):
... return module(td)
>>> act(td)["action"]
tensor([0., 0., 0.])
```