# Offline Decoupled Decision Transformer

This experimental continuous-action recipe follows Wang et al.,
[Decoupling Return-to-Go for Efficient Decision Transformer](https://arxiv.org/html/2601.15953v1)
(Fig. 3 and Section 6.0.3). With adaLN-Zero the final return projection
starts with zero weights and bias. The multiplier starts at one and the
shift at zero, so return conditioning must be learned. Loading a checkpoint
restores its learned projection.
Install TorchRL with Hydra and Transformers (CPU checks with 4.48.3, 4.57.3, 5.13.1 and 5.26.0).
From the repository root, run the two-update CPU check on synthetic windows.

```sh
bash sota-check/run_ddt.sh
```

To use local data, save a TensorDict of batch size `[windows, time]` with
`data.memmap_(directory)`, then run the same script with
`windows="$directory" optim.pretrain_gradient_steps=10`.
Use float32 features, finite padding values and the following keys.

| Key | Shape | Meaning |
| --- | --- | --- |
| observation_cat | N,T,S | Normalized observations |
| action_cat | N,T,A | Recorded actions in [-1,1], also used as targets |
| return_to_go_cat | N,T,1 | Scaled undiscounted returns computed before cropping |
| ("collector", "mask") | N,T,1 | Boolean validity for attention and DTLoss |
| is_init | N,T,1 | Boolean flag on the first valid step after each reset |

Only `("collector", "mask")` defines valid steps for sampling, attention
and loss. An optional `shifted_valid` must be a boolean copy with shape
`[N,T]` or `[N,T,1]`. Resolve disagreements upstream, keeping
`is_init` aligned. Other metadata does not define validity.

The recipe rejects datasets without valid steps and removes empty rows
before sampling. A sampled batch with no valid step skips both optimizer
and scheduler. Training attempts are bounded by `optim.pretrain_gradient_steps`.
The replay buffer samples complete rows. Set `transformer.n_positions` to at
least twice the window length. Windows with resets are split into separate
rows before GPT2 applies causal attention with a two-dimensional key mask.
Position indices count valid tokens from each boundary. Predictions at padding are
zero. Use a finite dummy action for the current step when evaluating a
prefix. Each observation token predicts its action before that action enters
the context. Only the final adaptive layer normalization sees the aligned
return. The recipe uses DT's optimizer and loss and logs each update
with the selected objective.

## Evaluate a saved policy

Pass `checkpoint=policy.pt` to save weights, model configuration, update
counts and preprocessing metadata. For local windows, set `normalization.loc`
and `normalization.scale` to the scalar or per-feature values used to compute
`(observation - loc) / scale`, and `normalization.return_scale` to the factor
already applied to returns. Defaults are 0, 1 and 1. These settings describe
preprocessed training data and are applied to raw inputs only at inference.
Normalize the recorded float32 actions to [-1, 1] using the same
per-coordinate limits as the environment. Compute the midpoint and half
width in float64 from those limits, subtract the midpoint from each
executed action and divide by the half width before casting to float32.
The CPU adapter uses this same inverse for history. Predictions of -1 and
+1 select the exact lower and upper limits. Interior predictions round
to float32 before execution. Adjacent limits have no representable
interior action, so different predictions may produce the same history.

From this directory, supply your own matching CPU `base_env` with
float32 vector observations and bounded float32 vector actions. Use the
same finite, strictly ordered action limits as in training. The float32
sum and difference of the limits must stay finite when computing the
center and radius, and the radius must be positive.

```python
from pathlib import Path
from ddt_utils import _restore

env, policy = _restore(Path("policy.pt"), base_env, target=9.0, context=3)
trajectory = env.rollout(20, policy, break_when_any_done=False)
env.close()
```

The context must fit the training window. Supply the initial target in raw
reward units. Both the initial target and its product with
`normalization.return_scale` must be finite in float32. Recovery rejects
invalid targets before reset. The policy raises `FloatingPointError`
before returning a non-finite action, including on later steps.
Finite actions are clamped to the original per-dimension bounds to correct
float32 rounding at saturation. TargetReturn subtracts only observed rewards. The action
primer supplies previous actions, and the last action slot is zero.
Step counts and history restart at each reset. The checkpoint supports
evaluation only and contains no optimizer state.

## Local Hopper trajectories

For example, use a local D4RL Hopper medium-replay v2 HDF5 file (Fu et al.,
[dataset and license](https://github.com/Farama-Foundation/D4RL)).
Split complete episodes before fitting any statistics and hold out validation
and test episodes. The following CPU example takes the first 32 complete
episodes of at least eight transitions for a standalone smoke test. Hopper actions already use
[-1, 1]. For other bounds normalize actions first. Install h5py and, for
evaluation, Gymnasium with MuJoCo. Run from this directory.

```python
import subprocess
import sys
from pathlib import Path

import h5py
import torch
from ddt_utils import _episode_windows, _restore
from tensordict import TensorDict
from torchrl.envs import DoubleToFloat, GymEnv, TransformedEnv
from torchrl.envs.libs.gym import set_gym_backend

with h5py.File("hopper_medium_replay-v2.hdf5") as f:
    done = torch.from_numpy(f["terminals"][:] | f["timeouts"][:]).bool()
    data = TensorDict({
        "observation": torch.from_numpy(f["observations"][:]).float(),
        "action": torch.from_numpy(f["actions"][:]).float(),
        ("next", "reward"): torch.from_numpy(f["rewards"][:]).float()[:, None],
        ("next", "done"): done[:, None],
    }, [len(done)])
ends = done.nonzero().flatten() + 1
episodes = [data[i:j] for i, j in zip([0, *ends[:-1]], ends) if j - i >= 8][:32]
obs = torch.cat(episodes)["observation"]
loc, scale = obs.mean(0), obs.std(0)
target = torch.stack([ep["next", "reward"].sum() for ep in episodes]).quantile(0.9)
for ep in episodes:
    ep["observation"] = (ep["observation"] - loc) / scale
windows = torch.cat([_episode_windows(ep, 8, 0.001) for ep in episodes])
windows.memmap_("train_windows")
subprocess.run([
    sys.executable, "ddt.py", "windows=train_windows", "checkpoint=hopper.pt",
    f"normalization.loc={loc.tolist()}", f"normalization.scale={scale.tolist()}",
    "normalization.return_scale=0.001", "optim.pretrain_gradient_steps=10",
], check=True)
with set_gym_backend("gymnasium"):
    base = TransformedEnv(GymEnv("Hopper-v5", device="cpu"), DoubleToFloat())
env, policy = _restore(Path("hopper.pt"), base, target.item(), context=8)
try:
    env.set_seed(108)
    with torch.no_grad():
        trajectory = env.rollout(200, policy)
finally:
    env.close()
```

Each full window retains the reward contribution of its episode's omitted
tail. Timeouts end the recorded return without bootstrapping. This is a
pipeline check. Hopper-v5 can differ from the simulator used for collection.
