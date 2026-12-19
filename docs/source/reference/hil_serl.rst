Train a Lift policy with demonstrations and interventions
=========================================================

This HIL-SERL example trains SAC to lift a cube with a simulated Panda arm.
A scripted controller supplies demonstrations and takes over when the policy
stalls. A binary classifier rewards success. From a TorchRL checkout with Hydra
installed, train the classifier first, then the policy:

.. code-block:: bash

    cd sota-implementations/hil_serl
    pip install "robosuite>=1.5.2" gymnasium h5py "mujoco<3.3.6"
    export MUJOCO_GL=disabled OMP_NUM_THREADS=1
    python train_reward_classifier.py network.device=cpu
    python hil_serl.py network.device=cpu compile.compile=false

With robosuite 1.5.2 and the default classifier seed (0), the classifier training run
classified 4,917 of 5,000 held-out states correctly. Training the policy reads
``classifier.pt`` and logs the learned policy's simulator success rate under
``final/success``. To run the same learner with simulator rewards, use
``python hil_serl.py method=oracle``.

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
