.. currentmodule:: torchrl

IsaacLab Integration
====================

.. _ref_isaaclab:

This guide covers how to use TorchRL components with
`IsaacLab <https://isaac-sim.github.io/IsaacLab/v3.0.0/>`_
(NVIDIA's GPU-accelerated robotics simulation platform).

TorchRL is tested against Isaac Lab 3.0. Isaac Lab 2.x ships torch 2.7,
which is below the torch version TorchRL requires.

For general IsaacLab installation and cluster setup (not specific to TorchRL), see the
`knowledge_base/ISAACLAB.md <https://github.com/pytorch/rl/blob/main/knowledge_base/ISAACLAB.md>`_ file.

IsaacLabWrapper
---------------

Use :class:`~torchrl.envs.IsaacLabWrapper` to wrap a gymnasium
IsaacLab environment into a TorchRL-compatible :class:`~torchrl.envs.EnvBase`.
Isaac Lab 3.0 resolves the task config first, then starts only the simulation
runtime that config needs with ``launch_simulation``; the environment must be
built and used inside that context:

.. code-block:: python

    import argparse

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab_tasks.utils import resolve_task_config
    from torchrl.envs.libs.isaac_lab import IsaacLabWrapper

    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    args_cli, _ = parser.parse_known_args([])

    env_cfg, _ = resolve_task_config("Isaac-Ant", None, overrides=[])
    env_cfg.scene.num_envs = 64
    with launch_simulation(env_cfg, args_cli):
        env = IsaacLabWrapper(gym.make("Isaac-Ant", cfg=env_cfg))
        rollout = env.rollout(10)  # shape: (64, 10)

Isaac Lab 3.0 registers its tasks without the ``-v0`` suffix (``Isaac-Ant``,
``Isaac-Cartpole-Direct``) and the core tasks run on Newton physics by default,
so no Isaac Sim installation is needed. Another backend is selected with a
Hydra override of the task config, e.g. ``overrides=["physics=ovphysx"]``.

Key defaults:

- ``device=cuda:0``
- ``allow_done_after_reset=True``  (IsaacLab can report done immediately after reset)
- ``convert_actions_to_numpy=False``  (actions stay as tensors, detached from
  the autograd graph before they reach the simulator)

.. note::

    IsaacLab modifies ``terminated`` and ``truncated`` tensors in-place.
    ``IsaacLabWrapper`` clones these tensors to prevent data corruption.

.. note::

    Batched specs: IsaacLab env specs include the batch dimension (e.g., shape
    ``(4096, obs_dim)``).  Use ``*_spec_unbatched`` properties when you need
    per-env shapes.

.. note::

    Reward shape: IsaacLab rewards are ``(num_envs,)``.  The wrapper
    unsqueezes to ``(num_envs, 1)`` for TorchRL compatibility.

Headless camera rendering
~~~~~~~~~~~~~~~~~~~~~~~~~

For headless RGB capture, prefer IsaacLab tiled cameras over viewport
rendering. Add a tiled camera to the IsaacLab config before launching the
simulation, then ask ``IsaacLabWrapper`` to read the camera sensor into the
TensorDict. The Newton Warp renderer runs without Isaac Sim:

.. code-block:: python

    import argparse

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab_tasks.utils import resolve_task_config
    from torchrl.envs.libs.isaac_lab import IsaacLabWrapper

    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    args_cli, _ = parser.parse_known_args([])

    env_cfg, _ = resolve_task_config("Isaac-Ant", None, overrides=[])
    env_cfg.scene.num_envs = 4
    env_cfg = IsaacLabWrapper.add_tiled_camera_config(
        env_cfg,
        renderer_backend="newton_warp",
        width=320,
        height=240,
        pos=(-7.0, 0.0, 3.0),
        rot=(0.9945, 0.0, 0.1045, 0.0),
        quaternion_order="wxyz",
    )
    with launch_simulation(env_cfg, args_cli):
        env = IsaacLabWrapper(gym.make("Isaac-Ant", cfg=env_cfg), from_tiled_camera=True)
        td = env.reset()
        pixels = td["pixels"]  # shape: (4, 240, 320, 3), dtype: torch.uint8

Without ``renderer_backend``, the camera uses Isaac Lab's default RTX
renderer, for which ``launch_simulation`` starts Isaac Sim and enables cameras
itself; this requires an Isaac Sim installation.

Camera compatibility with Isaac Lab 3
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When ``rot`` is omitted, ``add_tiled_camera_config`` selects the same physical
camera orientation on Isaac Lab 2.x and 3.x, converting the default offset to
the simulator's quaternion convention. Explicit ``rot`` values retain their
existing pass-through behavior: by default they must use the installed Isaac
Lab's native order (WXYZ on 2.x, XYZW on 3.x). To make a supplied rotation
portable across versions, specify its order explicitly:

.. code-block:: python

    cfg = IsaacLabWrapper.add_tiled_camera_config(
        env_cfg,
        rot=(0.0, 0.1045, 0.0, 0.9945),
        quaternion_order="xyzw",
    )

The ``quaternion_order`` argument is independent of the camera coordinate-frame
``convention`` (``"world"``, ``"ros"``, or ``"opengl"``). Only the sensor offset
is converted; custom task observations and scene states retain their own
quaternion conventions. Existing explicit native rotations need no changes.
When migrating a hard-coded 2.x rotation to 3.x, specify
``quaternion_order="wxyz"`` to retain its physical orientation.

On Isaac Lab 3, the helper uses ``CameraCfg``, which incorporates tiled rendering,
instead of the deprecated ``TiledCameraCfg``. Camera ``ProxyArray`` outputs are
read through their cached ``.torch`` views before inferring specs or converting
pixels. Isaac Lab 2.x tensor outputs remain supported. ``pixels_dtype=None``
preserves the sensor's Torch dtype, and ``pixels_channels=None`` preserves all
output channels, including alpha when present. Explicit dtype conversion or
device transfer may still allocate a new tensor.

For Isaac Lab 3, use camera observations for pixel-based policies. The legacy
``from_pixels=True`` path relies on ``render_mode="rgb_array"`` returning an
image, which Isaac Lab 3 no longer supplies. Video recording is configured
separately in Isaac Lab and does not replace policy observations.

Cluster rendering dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Headless camera rendering still needs a working NVIDIA graphics stack inside
the container. Minimal CUDA images often omit the EGL/GLVND and Vulkan runtime
packages that Isaac Sim uses for headless cameras. On Debian/Ubuntu images,
install the generic loader/runtime packages before launching Isaac Lab:

.. code-block:: bash

    sudo apt-get update
    sudo apt-get install -y libegl-dev libglvnd0 libglx0 libvulkan1 vulkan-tools

If IsaacLab reports ``ERROR_INCOMPATIBLE_DRIVER``, cannot create a Vulkan
instance, or ``GPU Foundation is not initialized``, verify the NVIDIA Vulkan
ICD and GL/EGL userspace before debugging TorchRL:

.. code-block:: bash

    nvidia-smi --query-gpu=driver_version,name --format=csv,noheader | head
    ldconfig -p | grep -E 'libEGL_nvidia|libnvidia-eglcore|libGLX_nvidia'
    ls /usr/share/glvnd/egl_vendor.d/
    ls /usr/share/vulkan/icd.d/
    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json vulkaninfo --summary

The NVIDIA userspace libraries must match the host driver. If using distro
NVIDIA packages, install a ``libnvidia-gl-<driver-version>`` package matching
the host driver when available. Some package repositories provide a newer patch
release than the host driver; in that case, use a matching driver userspace
bundle and point the process at it:

.. code-block:: bash

    export LD_LIBRARY_PATH=/path/to/nvidia/lib:${LD_LIBRARY_PATH}
    export VK_ICD_FILENAMES=/path/to/nvidia_icd.json
    export __GLX_VENDOR_LIBRARY_NAME=nvidia
    export XDG_RUNTIME_DIR=/tmp/xdg-runtime-${USER}
    mkdir -p "${XDG_RUNTIME_DIR}" && chmod 700 "${XDG_RUNTIME_DIR}"

For evaluator workers that should render on a dedicated physical GPU, expose
only that GPU to the worker and use ``cuda:0`` inside the worker:

.. code-block:: bash

    python examples/collectors/isaaclab_rnn_ppo_memory.py \
        --eval \
        --eval-cuda-visible-devices 2 \
        --eval-worker-device cuda:0 \
        --eval-nvidia-lib-dir /path/to/nvidia/lib \
        --eval-vulkan-icd /path/to/nvidia_icd.json \
        --eval-xdg-runtime-dir /tmp/xdg-runtime-eval

Collector
---------

Because IsaacLab environments are **pre-vectorized** (a single ``gym.make``
creates ~4096 parallel environments on the GPU), use a single
:class:`~torchrl.collectors.Collector` — there is no need for
``ParallelEnv`` or a process-backed ``Collector``:

.. code-block:: python

    from torchrl.collectors import Collector

    collector = Collector(
        create_env_fn=env,
        policy=policy,
        frames_per_batch=40960,   # 10 env steps * 4096 envs
        storing_device="cpu",
        no_cuda_sync=True,        # IMPORTANT for CUDA envs
    )

- ``no_cuda_sync=True``: avoids unnecessary CUDA synchronisation that can
  cause hangs with GPU-native environments.
- ``storing_device="cpu"``: moves collected data to CPU for the replay buffer.

2-GPU Async Pipeline
~~~~~~~~~~~~~~~~~~~~

For maximum throughput, use two GPUs with a background collection thread:

- **GPU 0 (``sim_device``)**: IsaacLab simulation + collection policy
  inference
- **GPU 1 (``train_device``)**: Model training (world model, actor, value
  gradients)

.. code-block:: python

    import copy, threading
    from tensordict import TensorDict

    # Deep copy policy to sim_device for collection
    collector_policy = copy.deepcopy(policy).to(sim_device)

    # Background thread for continuous collection
    def collect_loop(collector, replay_buffer, stop_event):
        for data in collector:
            replay_buffer.extend(data)
            if stop_event.is_set():
                break

    # Main thread: train on train_device
    for optim_step in range(total_steps):
        batch = replay_buffer.sample()
        train(batch)  # all on cuda:1
        # Periodic weight sync: training policy -> collector policy
        if optim_step % sync_every == 0:
            weights = TensorDict.from_module(policy)
            collector.update_policy_weights_(weights)

Key points:

- Both CUDA operations release the GIL, so they truly overlap.
- Must pass ``TensorDict.from_module(policy)`` to
  ``update_policy_weights_()``, not the module itself.
- Set ``CUDA_VISIBLE_DEVICES=0,1`` to expose 2 GPUs (IsaacLab defaults to
  only GPU 0).
- Falls back gracefully to single-GPU if only 1 GPU is available.

Ray backend (alternative)
~~~~~~~~~~~~~~~~~~~~~~~~~

If you need distributed collection across multiple GPUs/nodes, use
the main :class:`~torchrl.collectors.Collector` entry point with
``backend="ray"``:

.. code-block:: python

    from torchrl.collectors import Collector

    collector = Collector(
        make_env,
        policy,
        backend="ray",
        num_collectors=num_collectors,
        frames_per_batch=8192,
        backend_options={
            "collector_kwargs": {
                "trust_policy": True,
                "no_cuda_sync": True,
            },
        },
    )

Replay Buffer
-------------

The :class:`~torchrl.data.replay_buffers.SliceSampler` needs enough sequential data.  With
``batch_length=50``, you need at least 50 time steps per trajectory before
sampling::

    init_random_frames >= batch_length * num_envs
                        = 50 * 4096
                        = 204,800

For GPU-resident replay buffers, use
:class:`~torchrl.data.replay_buffers.LazyTensorStorage` with the target CUDA device.
This avoids CPU→GPU transfer at sample time (but adds it at extend time).

TorchRL-Specific Gotchas
------------------------

1. **``no_cuda_sync=True``**: Always set this for collectors with CUDA
   environments.  Without it, you get mysterious hangs.

2. **Installing torchrl in Isaac container**: Use
   ``--no-build-isolation --no-deps`` to avoid conflicts with Isaac's
   pre-installed torch/numpy.

3. **``TensorDictPrimer`` ``expand_specs``**: When adding primers (e.g.,
   ``state``, ``belief``) to a pre-vectorized env, you MUST pass
   ``expand_specs=True`` to :class:`~torchrl.envs.transforms.TensorDictPrimer`.
   Otherwise the primer shapes ``()`` conflict with the env's ``batch_size``
   ``(4096,)``.

4. **Model-based env spec double-batching**:
   ``model_based_env.set_specs_from_env(batched_env)`` copies specs with batch
   dims baked in.  The model-based env then double-batches actions during
   sampling (e.g., ``(4096, 4096, 8)`` instead of ``(4096, 8)``).

   **Fix**: unbatch the model-based env's specs after copying:

   .. code-block:: python

       model_based_env.set_specs_from_env(test_env)
       if test_env.batch_size:
           idx = (0,) * len(test_env.batch_size)
           model_based_env.__dict__["_output_spec"] = (
               model_based_env.__dict__["_output_spec"][idx]
           )
           model_based_env.__dict__["_input_spec"] = (
               model_based_env.__dict__["_input_spec"][idx]
           )
           model_based_env.empty_cache()

5. **``torch.compile`` with TensorDict**: Compiling full loss modules crashes
   because dynamo traces through TensorDict internals.  **Fix**: compile
   individual MLP sub-modules (encoder, decoder, reward_model, value_model)
   with ``torch._dynamo.config.suppress_errors = True``.  Do NOT compile RSSM
   (sequential, shared with collector) or loss modules (heavy TensorDict use).

6. **``SliceSampler`` with ``strict_length=False``**: The sampler may return
   fewer elements than ``batch_size``.  This causes
   ``reshape(-1, batch_length)`` to fail.

   **Fix**: truncate the sample:

   .. code-block:: python

       sample = replay_buffer.sample()
       numel = sample.numel()
       usable = (numel // batch_length) * batch_length
       if usable < numel:
           sample = sample[:usable]
       sample = sample.reshape(-1, batch_length)

7. **``frames_per_batch`` vs ``batch_length``**: Each collection adds
   ``frames_per_batch / num_envs`` time steps per env.  The
   ``SliceSampler`` needs contiguous sequences of at least ``batch_length``
   steps within a single trajectory.  Ensure
   ``frames_per_batch >= batch_length * num_envs`` for the initial collection,
   or that ``init_random_frames >= batch_length * num_envs``.

8. **``TD_GET_DEFAULTS_TO_NONE``**: Set this environment variable to ``1``
   when running inside the Isaac container to ensure correct TensorDict
   default behavior.
