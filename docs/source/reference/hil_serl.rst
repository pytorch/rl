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

.. figure:: /_static/img/hil-serl-loop.svg
   :alt: The policy acts, a person may take over, the classifier rewards each
         step, and SAC trains on batches drawn half from demos and half from
         online data.
   :width: 100%
   :align: center

   One round of HIL-SERL. Orange marks what a person provides.

Each environment step goes through the same four stages:

1. **Act.** The policy proposes an action.
2. **Correct.** If the person is taking over, their action is executed
   instead, and the step is marked as a correction.
3. **Reward.** The success classifier looks at the result. A success gives a
   reward of 1 and ends the episode; anything else gives 0.
4. **Store.** The step goes to the online buffer. A corrected step is also
   copied to the demo buffer, next to the demonstrations recorded beforehand.

After each step, SAC runs a few updates. Every batch is half demo buffer and
half online buffer, so demonstrations and corrections are never drowned out by
the policy's own data.

Alongside this loop, a person checks the successes the classifier claims. The
false ones are used to correct the stored rewards or to retrain the
classifier (see `A reward that can be checked`_ and `Fixing the classifier`_).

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
``train_reward_classifier.py`` does step 2:

.. code-block:: bash

    python hil_serl.py method=hil_serl_review reward.classifier_path=classifier.pt feedback.answers_out=fp_0
    python train_reward_classifier.py classifier.out=classifier_1.pt "classifier.extra_negatives=[fp_0]"
    python hil_serl.py method=hil_serl_review reward.classifier_path=classifier_1.pt feedback.answers_out=fp_1 protocol.round=1

A round stops after 100 false positives;
``protocol.stop_after_false_positives=0`` runs it in full. Each run writes
``protocol.json``, whose totals go back in through ``protocol.prior_*`` so the
rounds add up. ``sota-check/run_hil_serl_review.sh`` runs the whole loop.

How much human input
--------------------

The three kinds of human input are independent, and each can be switched off
in the recipe:

.. list-table::
   :header-rows: 1
   :widths: 30 34 36

   * - Setting
     - What the person does
     - Recipe option
   * - Full HIL-SERL
     - demos, corrections, and checks on the classifier
     - ``method=hil_serl_review``, ``claimed`` or ``vice_raq``
   * - Classifier only
     - demos and corrections; nobody checks the reward
     - ``method=hil_serl``
   * - No corrections
     - demos only while the policy acts
     - ``intervention.enabled=false``
   * - No classifier
     - demos and corrections; the reward is known
     - ``method=oracle``

Running the classifier without checks is the cheapest setting and the least
safe: in the recipe it reaches 7% success, because the policy learns to fool
the classifier.

Simulation and real robots
--------------------------

The library components do not depend on a simulator. The recipe replaces
every human and every robot part with a simulated one so that it can run
unattended and be scored exactly:

.. list-table::
   :header-rows: 1
   :widths: 26 37 37

   * - Role
     - In the recipe (simulation)
     - On a robot
   * - Environment
     - robosuite Lift
     - an :class:`~torchrl.envs.EnvBase` wrapping the robot
   * - Policy input
     - the simulator state
     - camera images and proprioception
   * - Demonstrations
     - robomimic files or a scripted controller
     - teleoperated episodes
   * - Person who corrects
     - a scripted controller that takes over when the policy stalls
     - a module that reads the teleoperation device
   * - Person who answers
     - :class:`~torchrl.trainers.reward_feedback.OracleAnswerer` reading the
       simulator's success flag
     - a module that shows the state to a person and returns their label
   * - Evaluation
     - the simulator's success flag
     - a person, or a trusted classifier

Moving to a robot means replacing four things: the environment, the intervener passed to
:class:`~torchrl.modules.InterventionModule`, the answerer passed to
:class:`~torchrl.trainers.reward_feedback.RewardFeedbackHook`, and the
networks, which need an image encoder. The replay buffers, the SAC stepper,
the trainer and the reward hooks stay as they are. This path has not been run
on a real robot yet.

Running the recipe
------------------

The recipe in `sota-implementations/hil_serl
<https://github.com/pytorch/rl/tree/main/sota-implementations/hil_serl>`_
runs all of this on robosuite Lift. A scripted controller plays the person
who corrects the policy, and the simulator's success flag plays the person
who answers reward questions.

.. code-block:: bash

    pip install robosuite gymnasium h5py "mujoco<3.3.6"
    export MUJOCO_GL=disabled OMP_NUM_THREADS=1

    python hil_serl.py demos.path=/path/to/lift/ph/low_dim_v15.hdf5
    python train_reward_classifier.py classifier.out=classifier.pt
    python hil_serl.py method=vice_raq demos.path=... reward.classifier_path=classifier.pt

The robomimic Lift demos (``low_dim_v15.hdf5``) are checked against the
simulator before training. Without ``demos.path``, demos are recorded with the
scripted controller. On a Mac, pass ``network.device=cpu``; training on MPS
learns much worse.

``method=`` picks the reward and how it is checked:

.. list-table::
   :header-rows: 1
   :widths: 22 38 40

   * - Method
     - Reward
     - Questions asked
   * - ``oracle`` (default)
     - the simulator
     - none
   * - ``hil_serl``
     - fixed classifier
     - none
   * - ``claimed``
     - fixed classifier
     - recent claimed successes, at most 20 per 1000 frames
   * - ``vice_raq``
     - classifier refit every 10 batches on the answers
     - the most confident states, 5 per 1000 frames
   * - ``hil_serl_review``
     - fixed classifier
     - every claimed success, until 100 are false

Useful options:

- ``logger.backend=csv`` logs to files instead of Weights and Biases, the
  default.
- ``compile.compile=false`` turns off the compiled update, which otherwise
  about halves the run time.
- ``checkpoint.path=... checkpoint.resume=true`` saves and restores the run,
  including pending questions and a refit classifier.
- ``logger.oracle_diagnostics=false`` and ``replay.store_oracle=false`` keep
  the simulator's success flag out of the diagnostics and out of the stored
  data.
- ``logger.onnx_latency=true`` also times the exported ONNX policy.
- ``collector.async_collection=true`` collects in a separate process. It
  cannot be combined with ``reward_model.refit_every``.

For a pixel classifier (a frozen ResNet-18 with a small head), set
``MUJOCO_GL=egl``, add ``env.camera=agentview`` to both scripts and
``classifier.input=pixels`` to the classifier script. The policy keeps reading
the state. The replay buffers then store images, so lower
``replay.online_capacity`` and ``replay.demo_capacity`` (40000 and 20000 fit
in 50 GB).

Expected results
----------------

These numbers were measured with this recipe in simulation. They are not
taken from the paper, which reports real-robot experiments with image
observations.

Lift, 40k frames, final success over 30 evaluation episodes, mean of 10 seeds
with 95% bootstrap intervals. Human time counts 3 s per question plus the
takeovers.

.. list-table::
   :header-rows: 1
   :widths: 34 14 18 16 18

   * - Method
     - Classifier
     - Success
     - Questions
     - Human time
   * - ``oracle``
     - none
     - 76% (66-85)
     -
     - 2 min
   * - ``hil_serl``
     - state
     - 7%
     -
     -
   * - ``claimed`` (5 seeds)
     - state
     - 49%
     - 360
     -
   * - ``vice_raq``
     - state
     - 70%
     - 197
     -
   * - ``vice_raq``, ``demos.cut=classifier``
     - state
     - 67% (55-77)
     - 200
     - 12 min
   * - ``vice_raq``, ``demos.cut=classifier``
     - pixels
     - 54% (40-66)
     - 200
     - 13 min
   * - ``hil_serl_review``, up to 6 rounds
     - state
     - 63% (58-69)
     - 1208
     - 74 min
   * - ``hil_serl_review``, up to 6 rounds
     - pixels
     - 66% (53-79)
     - 1176
     - 72 min

- An unchecked classifier is fooled even at about 1% held-out error: the
  policy learns to close the gripper near the cube without lifting it.
- Pixel classifiers are fooled less often: 6 of 10 seeds hit 100 false
  positives in the first round, against all 10 state seeds.
- With ``hil_serl_review``, 6 of 10 seeds reach a round with no false
  positive, after 2 to 5 retrainings.
- A clean round certifies the classifier, not the policy. Two clean state
  classifiers, each trained on with 6 seeds (100 evaluation episodes), gave
  52% (11-71) and 72% (50-93) with 2 false positives in 12 runs, so judge a
  classifier over several seeds.

Scope
-----

The recipe is validated on robosuite Lift only, with the scripted human and
synchronous collection. Compared with the paper, the policy reads the state
rather than camera images, the gripper is one continuous action rather than a
separate discrete critic, and the simulator answers the reward questions.
With the entropy term in the critic's target or fewer critics, training often
collapses on this task.

Every environment is seeded with ``env.seed``, and robosuite draws its initial
states from the global NumPy generator, so training and evaluation share one
random stream.
