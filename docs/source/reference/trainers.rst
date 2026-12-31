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

For compilation alone, use ``DefaultOptimizationStepper(compile=True)``.
A dictionary such as ``compile={"backend": "inductor"}`` supplies compiler
options. Avoid compiler modes that also capture CUDA graphs when using
``cudagraph=True``.

Capture warms up on the first minibatch, restores registered buffers and global
random number generators, then performs one real update. Keep minibatch keys,
shapes, dtypes and device fixed. Use detached CUDA tensors, drop incomplete
minibatches and avoid losses that write priorities back into their input.
The stepper handles backward and clipping, bypassing the trainer's
``process_loss`` and optimizer hooks. The trainer runs ``post_loss`` after the
stepper returns and then runs ``post_optim``. The optimizer and scheduler run
outside the graph. Losses that write priorities into their input, such as
SAC, require a stepper that handles those writes explicitly.

Keep module training modes and other Python settings fixed during replay.
Python side effects inside the loss do not run again. Update scheduled
coefficient buffers in place and keep parameter and gradient storage stable.
Loading the trainer checkpoint invalidates capture. For a standalone loop,
rebuild the stepper if a restore replaces captured tensors.

``metrics["grad_norm"]`` gives the total gradient norm before clipping.
The trainer uses PyTorch's default device and floating-point dtype for this
metric unless you enable ``compile`` or ``cudagraph``. With either option or
with ``make_forward_backward``, the metric stays on the same device as the
gradients. Use ``metrics["grad_norm"].cpu()`` if your logger needs a CPU tensor.

For a custom loop, build the forward and backward operation once. Each call
clears gradients and returns detached metrics. The caller controls the
optimizer and can adjust its learning rate before applying the update.

.. code-block:: python

    stepper = DefaultOptimizationStepper(cudagraph=True)
    compute = stepper.make_forward_backward(loss, optimizer, clip_norm=1.0)
    for minibatch in minibatches:
        metrics = compute(minibatch)
        optimizer.step()

Only enable capture with a graph-safe loss. A Python branch on a CUDA
tensor, for example, cannot run during CUDA graph capture.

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
