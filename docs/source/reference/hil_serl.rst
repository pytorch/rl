Train a Lift policy with demonstrations and interventions
=========================================================

This HIL-SERL example trains SAC to lift a cube with a simulated Panda arm.
A scripted controller supplies demonstrations and takes over when the policy
stalls. Start with simulator rewards to check the policy independently of
the learned success detector. From a TorchRL checkout with Hydra installed,
run the following commands.

.. code-block:: bash

    cd sota-implementations/hil_serl
    pip install "robosuite>=1.5.2" gymnasium h5py "mujoco<3.3.6"
    export MUJOCO_GL=disabled OMP_NUM_THREADS=1
    python hil_serl.py method=oracle network.device=cpu compile.compile=false

To compare against the default learned reward, train the state classifier
and run the policy with its saved weights.

.. code-block:: bash

    python train_reward_classifier.py network.device=cpu
    python hil_serl.py network.device=cpu compile.compile=false

A positive classifier prediction both rewards the policy and ends its
training episode. High accuracy on held-out states can hide premature stops
when the policy visits different states. Evaluate the actor without takeovers
for the full horizon. Compare ``final/success`` (any lift) with
``final/sustained_success`` (ten consecutive frames), ``final/terminal_success``
(last frame) and ``final/premature_termination`` (a claim before any lift).
These are simulation diagnostics. The example has no hardware control interface.

.. figure:: /_static/img/hil-serl-loop.svg
   :alt: The actor proposes an action. A takeover replaces it. SAC samples
         equally from the demo and online buffers.

:class:`~torchrl.modules.InterventionModule` keeps the proposal in
``policy_action`` and writes the executed command to ``action``.
:class:`~torchrl.trainers.algorithms.OfflineToOnlineTrainer` sends every
transition to online replay and copies interventions to demo replay.
:class:`~torchrl.data.ReplayBufferEnsemble` samples half of each update from
each buffer. On CUDA, omit the device and compile overrides to use compiled updates.
To start with recorded robomimic Lift demonstrations, pass
``demos.path=/path/to/low_dim_v15.hdf5``. The offline and online actions both
contain three translation commands, three rotation commands and one gripper command.

The policy and default classifier observe simulator state. The original
vision-based system used camera observations, human teleoperation and a
discrete gripper critic. See the `HIL-SERL paper <https://arxiv.org/abs/2410.21845>`_
and the `reward-review experiments <https://github.com/pytorch/rl/blob/main/sota-implementations/hil_serl/experiments.md>`_.

Using another task
------------------

Pass a zero-argument factory to ``make_env(cfg, env_factory=...)`` or set
``env.factory`` to a Hydra object configuration for both training and evaluation.
Each call must return a fresh, unbatched TorchRL environment with a float32
observation vector, a bounded float32 action vector and a boolean success flag
of shape ``[1]``. Set ``env.observation_key``, ``env.action_key`` and
``env.success_key`` to strings or lists of nested key components.
The environment owns device placement and any underlying episode ends.

Custom tasks require demonstrations and either ``intervention.enabled=false``
or an ``intervention.factory`` returning a TensorDict module with the
:class:`~torchrl.modules.InterventionModule` output keys. The built-in renderer,
scripted demos and scripted takeovers are specific to Lift.

Save a single unpadded episode or an equal-length batch of episodes with
``TensorDict.memmap``. Use the canonical keys ``observation``, ``action``,
``("next", "observation")`` and ``("next", "success")``. Split at episode ends
before saving. For example, given demonstrations from the tracking task,
run the following command from the recipe directory.

.. code-block:: bash

    python hil_serl.py method=oracle network.device=cpu compile.compile=false \
        '+env.factory={_target_:torchrl.envs.ToyVLAEnv,success_steps:2,action_dim:2,state_dim:4}' \
        'env.observation_key=[observation,state]' intervention.enabled=false \
        demos.format=tensordict demos.path=/path/to/episodes

For verified demonstrations, set ``demos.trust_success=true demos.cut=simulator``
to use supplied labels as rewards and preserve them through refits. The default
is false. This option only marks the initial demonstrations as checked.
Training with these labels uses additional supervision.

Exporting an actor
------------------

Enable ``export.enabled=true export.path=policy.pt2`` to save a deterministic
single-step actor after successful evaluation. To use ONNX, install the
TorchRL ONNX extra and set ``export.format=onnx export.path=policy.onnx``.
The adjacent JSON file gives tensor shapes, dtypes and action bounds.
The graph consumes one unbatched ``observation`` and returns an ``action``.
Preprocessing, reward prediction, interventions and robot control remain
outside the graph. A simulation action requires a separately validated
controller and observation mapping for physical use.

Confirming a reward
-------------------

By default one positive classifier decision both rewards and terminates a
training episode. Increase ``reward.confirmation_steps`` to require consecutive
positive decisions. Each negative decision clears the count. The simulator's
own episode ends still apply. Evaluation continues through the configured
horizon and uses the same confirmation rule for its reported claims.

.. code-block:: bash

    python hil_serl.py method=hil_serl reward.classifier_path=classifier.pt \
        reward.confirmation_steps=10 reward.verify_lift=true \
        demos.cut=simulator demos.trust_success=true

At 20 Hz, ten steps cover half a second. The optional ``reward.verify_lift``
check uses robosuite Lift state in metres. It requires a cube rise of at
least 22 mm from the first observed post-action position, gripper distance
at most 50 mm and an end-effector rise of at least 15 mm from its lowest
nearby position. These exploratory thresholds depend on the scene.
Both verification and ``reward.terminal_only`` default to false. The latter
requires a qualifying window ending exactly at ``env.max_steps``. This can
make the reward very sparse. It does not require continuous retention
from the first lift.

With ``demos.cut=classifier``, confirmation runs on the recorded sequence.
Short demonstrations may never qualify. Terminal-only scoring requires the
full horizon. Verified initial demos may instead use their supplied rewards
with the two demo settings above. A demo cut at the first lift supplies no
evidence of later retention. Track ``final/lost_after_claim``, the fraction of
all evaluation episodes with a correct first claim and a negative last frame,
alongside ``final/terminal_success``. A zero claim count leaves precision undefined.

Validating refits
-----------------

For a separate refit experiment, use ``method=vice_raq`` with
``reward_model.validation_path=/path/to/validation``. This optional directory
holds a memory-mapped TensorDict of unpadded episodes with batch dimensions
``[episode, time]`` or ``[group, episode, time]``. Store classifier inputs under
``observation`` and binary ground truth under ``label``. Keep this data separate
from training and reserve independent episodes for final reporting.

The hook trains a copy of the model. In every group it must preserve or
increase the number of correct first claims and may not increase the number
of incorrect first claims. At least one correct first claim is required
overall. Rejection leaves the live weights, replay labels and version intact
and increments ``reward_model/rejected``. These relative checks can accept a
poor classifier when the starting classifier is poor.

Confirmation requires a frozen classifier. Replay corrections and online
refits operate on individual transitions and cannot reconstruct a sequence
from a partial or overwritten episode. Disable write-back for read-only review.
