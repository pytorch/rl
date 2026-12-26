# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
Preparing returns for a decoupled decision transformer
======================================================

What you will learn
-------------------

Compute offline returns before cropping a trajectory, then build the target
available to a policy at evaluation time. A decoupled decision transformer
(DDT) uses only the current target to modulate each action prediction.
"""

from __future__ import annotations

import torch
from tensordict import TensorDict
from torchrl.objectives.value.functional import reward2go

# The recorded action and reward belong to the same transition. End the
# return at the recorded boundary, including a data collection timeout.
episode = TensorDict(
    {
        "observation": torch.arange(5, dtype=torch.float32)[:, None],
        "action": torch.linspace(-1, 1, 5)[:, None],
        ("next", "reward"): torch.arange(1, 6, dtype=torch.float32)[:, None],
        ("next", "done"): torch.arange(5)[:, None] == 4,
    },
    batch_size=[5],
)
episode["rtg"] = reward2go(
    episode["next", "reward"], episode["next", "done"], gamma=1.0
)
windows = episode[:4].reshape(2, 2)
assert windows["rtg"].flatten().tolist() == [15, 14, 12, 9]

# The last reward contributes even though the fifth step was cropped.
# During evaluation, choose a target from training data and subtract only
# observed rewards. At the second decision, the first action is known.
prefix = windows[0].clone()
prefix["action"][-1] = 0
prefix["target"] = torch.full_like(prefix["rtg"], 12)
prefix["target"][1] -= prefix["next", "reward"][0]
inputs = prefix.select("observation", "action", "target")
assert inputs["target"].flatten().tolist() == [12, 11]

# %%
# Conclusion
# ----------
#
# The second observation precedes the placeholder action in the token
# sequence. Its prediction uses the remaining target of 11. The offline
# label of 14 would reveal rewards that have yet to occur.
#
# Further reading
# ---------------
#
# See `Wang et al. <https://arxiv.org/abs/2601.15953>`_ and the
# ``sota-implementations/decision_transformer/ddt.md`` recipe for training
# and reset-aware evaluation with TorchRL's TargetReturn transform.
