HIL-SERL in a nutshell
======================

`HIL-SERL <https://arxiv.org/abs/2410.21845>`_ (Luo et al., 2024) trains a
robot policy with reinforcement learning in an hour or two of real time. It
gets there with three sources of help from a person: a few demonstrations,
corrections while the policy is acting, and a success classifier that stands
in for a hand-written reward.

TorchRL has no ``HILSERL`` class. The method is ordinary SAC plus four
components, each usable on its own:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Part of the method
     - TorchRL component
   * - A person takes over from the policy
     - :class:`~torchrl.modules.InterventionModule`
   * - Batches mix demos and online data
     - :class:`~torchrl.data.ReplayBufferEnsemble`
   * - Critic updated more often than the actor
     - :class:`~torchrl.trainers.algorithms.SACOptimizationStepper`
   * - Rewards from a classifier that people check
     - :class:`~torchrl.trainers.reward_feedback.RewardFeedbackHook` and
       :class:`~torchrl.trainers.reward_feedback.RewardModelHook`

:class:`~torchrl.trainers.algorithms.OfflineToOnlineTrainer` runs them
together.

The training loop
-----------------

.. code-block:: text

    demos ------------------------------> demo buffer ---+
                                                         |  half of each batch
    policy --> person may take over --> env              v
                                         |            SAC update
                                         v               ^
                                   success classifier    |  half of each batch
                                         |               |
                                         +--> online buffer
                                              (corrections also go to the demo buffer)

At every step the policy proposes an action and the person may replace it. The
classifier decides the reward and ends the episode on a success. Each update
draws half of its batch from the demo buffer and half from the online buffer.

Human corrections
-----------------

:class:`~torchrl.modules.InterventionModule` is placed after the actor. It
runs an intervener, any ``TensorDictModule`` that writes an action and a flag
saying whether it is taking over, and executes the intervener's action on the
steps where the flag is set. The flag is stored under ``"intervention"``.

.. code-block:: python

    from tensordict.nn import TensorDictSequential
    from torchrl.modules import InterventionModule

    policy = TensorDictSequential(actor, InterventionModule(intervener))

On a robot the intervener reads a teleoperation device. In the recipe it is a
scripted controller that takes over when the policy stalls.

Demo and online buffers
-----------------------

The two buffers are members of one
:class:`~torchrl.data.ReplayBufferEnsemble`. ``fractions`` fixes how much of
each batch comes from each member, and ``routing_mode="mask"`` lets one
transition be written to several members.

.. code-block:: python

    from torchrl.data import ReplayBufferEnsemble

    replay = ReplayBufferEnsemble(
        demo_buffer,
        online_buffer,
        routing_key="route",
        routing_mode="mask",
        fractions=[0.5, 0.5],
        batch_size=256,
    )

Passing ``offline_copy_key="intervention"`` to the trainer stores the steps a
person corrected in both buffers, so corrections keep being replayed as often
as demos.

SAC settings
------------

The recipe follows the authors' code: 10 critics, discount 0.97, and no
entropy term in the critic's target (``SACLoss(backup_entropy=False)``).
:class:`~torchrl.trainers.algorithms.SACOptimizationStepper` updates the
critic on every step and the actor and temperature every second step.

A reward that can be checked
----------------------------

A policy trained on a success classifier learns to reach states the
classifier wrongly calls successes. The hooks in
``torchrl.trainers.reward_feedback`` let a person catch this during training:

- :class:`~torchrl.trainers.reward_feedback.LabelProvenance` marks each
  stored transition as unchecked and remembers how its episode really ended,
  so a later correction to the reward does not lose that.
- :class:`~torchrl.trainers.reward_feedback.RewardFeedbackHook` picks stored
  transitions with a query rule, asks an answerer about them, and writes the
  answers back to every stored copy.
- :class:`~torchrl.trainers.reward_feedback.RewardModelHook` refits the
  classifier on the answers and relabels the transitions nobody checked.

.. code-block:: python

    from torchrl.trainers.reward_feedback import (
        ClaimedPositives,
        OracleAnswerer,
        RewardFeedbackHook,
    )

    feedback = RewardFeedbackHook(
        replay,
        ClaimedPositives(),
        OracleAnswerer(),
        rate=20.0,
    )
    feedback.register(trainer)

The query rule and the answerer are the parts to swap. The recipe uses
:class:`~torchrl.trainers.reward_feedback.ClaimedPositives` (ask about claimed
successes) or :class:`~torchrl.trainers.reward_feedback.TopConfidence` (ask
about the most confident states, as VICE-RAQ does), and an
:class:`~torchrl.trainers.reward_feedback.OracleAnswerer` that reads the
simulator's success flag in place of a person.

Fixing the classifier
---------------------

The HIL-SERL authors fix a classifier between runs instead of during one:

1. Train the policy and review every success the classifier claims.
2. Add the false ones to the classifier's failures and train it again.
3. Start a new run from scratch with the new classifier.
4. Stop when a whole run finds no false success.

The recipe's ``method=hil_serl_review`` does steps 1 and 4, and
``train_reward_classifier.py`` does step 2.

Running it
----------

The recipe in `sota-implementations/hil_serl
<https://github.com/pytorch/rl/tree/main/sota-implementations/hil_serl>`_
runs this on robosuite Lift, with a scripted controller as the person. Its
README has the commands, the available methods and the expected results.
