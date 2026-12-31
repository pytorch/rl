"""
Checking success claims in HIL-SERL
===================================

What you will learn
-------------------

* Distinguish an early classifier claim from a successful lift and a later drop.
* Prepare held-out groups for :class:`~torchrl.trainers.reward_feedback.RewardModelHook`.
* Configure confirmation and evaluation in the Panda Lift recipe.

The first positive reward can end an episode. Use complete evaluation
trajectories to see what would have happened after that claim.
"""

from __future__ import annotations

from tempfile import TemporaryDirectory

import torch
from tensordict import TensorDict

# The first trajectory contains a premature claim. The second lifts the
# cube and drops it. Only the third trajectory ends with the cube up.
episodes = TensorDict(
    {
        ("next", "success"): torch.tensor(
            [[0, 0, 1, 1, 0], [0, 1, 1, 1, 0], [0, 0, 1, 1, 1]], dtype=torch.bool
        ),
        ("next", "success_pred"): torch.tensor(
            [[1, 0, 0, 0, 0], [0, 1, 1, 1, 0], [0, 0, 1, 1, 1]], dtype=torch.bool
        ),
    },
    batch_size=[3, 5],
)
truth = episodes["next", "success"]
claim = episodes["next", "success_pred"]
first = claim & (claim.cumsum(-1) == 1)
correct = (first & truth).any(-1)
lost = correct & ~truth[:, -1]
assert correct.tolist() == [False, True, True]
assert lost.tolist() == [False, True, False]

# Requiring three consecutive claims rejects the isolated false positive.
# Checking the final window also filters the drop. A short recording may
# never contain enough frames to qualify.
windows = claim.unfold(-1, 3, 1).all(-1)
assert windows.any(-1).tolist() == [False, True, True]
assert windows[:, -1].tolist() == [False, False, True]

# Preparing validation data
# -------------------------
#
# Use full episodes from an independent simulator run. Stack groups along
# the first dimension to keep failures on an exploit policy visible even
# when the classifier improves on successful policies. Here the example
# features stand in for the actual recorded classifier inputs.
validation = TensorDict(
    observation=torch.zeros(3, 5, 19),
    label=truth,
    batch_size=episodes.batch_size,
)
with TemporaryDirectory() as directory:
    validation.memmap(directory)
    restored = TensorDict.load_memmap(directory)
    torch.testing.assert_close(restored["label"], truth)

# For a real validation set, keep the directory and supply it through
# ``reward_model.validation_path`` with ``method=vice_raq``. Reserve a separate
# test set. To evaluate a frozen classifier in the Lift recipe, run the
# following from ``sota-implementations/hil_serl`` with a trained classifier.
#
# .. code-block:: bash
#
#     python hil_serl.py method=hil_serl reward.classifier_path=classifier.pt \
#         reward.confirmation_steps=10 reward.verify_lift=true \
#         reward.terminal_only=true demos.cut=simulator demos.trust_success=true
#
# This example assumes verified demo labels. Those labels preserve the first
# lift even if the recording ends too soon to establish retention.
#
# Conclusion
# ----------
#
# Report the number of claims, their correctness at the first claim,
# and how often the cube remains up on the last frame. Inspect the
# episodes with no claims as well. A silent classifier can miss every lift.
#
# Further reading
# ---------------
#
# See the `HIL-SERL paper <https://arxiv.org/abs/2410.21845>`_ and the
# :class:`~torchrl.trainers.reward_feedback.HumanFeedbackLogger` reference.
