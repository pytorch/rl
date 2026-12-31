.. currentmodule:: torchrl.trainers

torchrl.trainers package
========================

.. _ref_trainers:

The trainer package provides utilities to write reusable training scripts. The core idea is to use a
trainer that implements a nested loop, where the outer loop runs the data collection steps and the inner
loop the optimization steps.

Key Features
------------

- **Modular hook system**: Customize training at 18 different points in the loop
- **Checkpointing support**: Pass a :class:`torchrl.checkpoint.Checkpoint` for
  the unified manifest format. Legacy ``torch``, ``torchsnapshot``, and
  ``memmap`` backends remain readable during the migration window.
- **Algorithm trainers**: High-level trainers for PPO, A2C, REINFORCE, SAC,
  offline-to-online SAC, DQN, DDPG, IQL, CQL, and TD3 with Hydra configuration
- **Builder helpers**: Utilities for constructing collectors, losses, and replay buffers

Quick Example
-------------

.. code-block:: python

    from torchrl.trainers import Trainer
    from torchrl.trainers import UpdateWeights, LogScalar
    
    # Create trainer
    trainer = Trainer(
        collector=collector,
        total_frames=1000000,
        loss_module=loss,
        optimizer=optimizer,
    )
    
    # Register hooks
    UpdateWeights(collector, 10).register(trainer)
    LogScalar("reward").register(trainer)
    
    # Train
    trainer.train()

Documentation Sections
----------------------

.. toctree::
   :maxdepth: 2

   trainers_basics
   trainers_loggers
   trainers_hooks

Single-optimizer updates
------------------------

Pass a :class:`~torchrl.trainers.DefaultOptimizationStepper` to a trainer to
compile its loss and gradient computation or replay a fixed CUDA graph. For
example, with a PPO loss and an optimizer built over its parameters:

.. code-block:: python

    from torchrl.trainers import DefaultOptimizationStepper
    from torchrl.trainers.algorithms import PPOTrainer

    trainer = PPOTrainer(
        collector=collector,
        total_frames=1_000_000,
        frame_skip=1,
        optim_steps_per_batch=1,
        loss_module=loss,
        optimizer=optimizer,
        optimization_stepper=DefaultOptimizationStepper(cudagraph=True),
        clip_norm=1.0,
    )

Use ``compile=True`` to compile the forward and backward passes.
CUDA graph capture requires fixed-shape minibatches and a loss
module that leaves its inputs unchanged.

See :class:`~torchrl.trainers.DefaultOptimizationStepper` for
configuration options and custom training loops.

.. autosummary::
   :toctree: generated/
   :template: rl_template_noinherit.rst

   ~torchrl.trainers.DefaultOptimizationStepper
   ~torchrl.trainers.algorithms.configs.DefaultOptimizationStepperConfig

DreamerV3 optimization
----------------------

The algorithm-specific optimizer is available independently of a trainer or
example script. See :doc:`dreamer_v3` for the loss and target-update composition.

.. autosummary::
   :toctree: generated/
   :template: rl_template_noinherit.rst

   ~torchrl.trainers.algorithms.DreamerV3Optimizer
   ~torchrl.trainers.algorithms.configs.DreamerV3OptimizerConfig

   ~torchrl.trainers.algorithms.DreamerV3UpdateRatio
   ~torchrl.trainers.algorithms.configs.DreamerV3UpdateRatioConfig
   ~torchrl.trainers.algorithms.DreamerV3OptimizationStepper
   ~torchrl.trainers.algorithms.configs.DreamerV3OptimizationStepperConfig

Revisable rewards
-----------------

Rewards produced by a learned model are stored with their provenance, so they
can be revised during training: an answerer (a person, or the simulator
standing in for one) labels transitions chosen by a query rule, the answers are
written back to every stored copy, and a reward model refit on the answers
relabels the transitions nobody checked. With
:class:`~torchrl.trainers.algorithms.offline_to_online.OfflineToOnlineReplayBufferHook`
and ``offline_copy_key``, these hooks run HIL-SERL, VICE-RAQ and related
methods on one :class:`~torchrl.trainers.algorithms.OfflineToOnlineTrainer`.

.. autosummary::
   :toctree: generated/
   :template: rl_template_noinherit.rst

   ~torchrl.trainers.reward_feedback.LabelProvenance
   ~torchrl.trainers.reward_feedback.RewardFeedbackHook
   ~torchrl.trainers.reward_feedback.RewardModelHook
   ~torchrl.trainers.reward_feedback.HumanFeedbackLogger
   ~torchrl.trainers.reward_feedback.ClaimedPositives
   ~torchrl.trainers.reward_feedback.TopConfidence
   ~torchrl.trainers.reward_feedback.OracleAnswerer
   ~torchrl.trainers.reward_feedback.QueryBudget
   ~torchrl.trainers.reward_feedback.reward_patch

SAC optimization
----------------

Updates the critic on every step and the actor and temperature every few
steps, as HIL-SERL does.

.. autosummary::
   :toctree: generated/
   :template: rl_template_noinherit.rst

   ~torchrl.trainers.algorithms.SACOptimizationStepper
