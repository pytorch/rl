# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import importlib.util
import io
import itertools
import math
import os
import queue as queue_lib
import sys
import time
import traceback
import types
from functools import partial

import pytest
import torch
import torch.distributed as dist
import torchrl.testing.env_helper
from tensordict import assert_allclose_td, TensorDict
from tensordict.nn import TensorDictModule as Mod, TensorDictSequential as Seq
from torch import multiprocessing as mp
from torchrl._utils import logger as torchrl_logger
from torchrl.collectors import Collector, Evaluator
from torchrl.collectors.distributed import RayCollector
from torchrl.data import LazyMemmapStorage, RayReplayBuffer, ReplayBuffer, Unbounded
from torchrl.data.replay_buffers.samplers import SliceSampler
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.envs import InitTracker, RewardSum, StepCounter, TransformedEnv
from torchrl.envs.libs import gym as gym_lib, isaac_lab as isaac_lab_lib
from torchrl.envs.libs.gym import default_info_dict_reader
from torchrl.envs.libs.isaac_lab import IsaacLabWrapper
from torchrl.envs.utils import check_env_specs
from torchrl.modules import LSTMModule, MLP
from torchrl.testing import CountingVecNormV2, get_default_devices
from torchrl.testing.env_helper import (
    _isaac_app_launcher_init,
    make_isaac_env,
    make_isaac_policy,
)

_has_isaac = importlib.util.find_spec("isaacgym") is not None

if _has_isaac:
    import isaacgym  # noqa
    import isaacgymenvs  # noqa
    from torchrl.envs.libs.isaacgym import IsaacGymEnv

_has_isaaclab = importlib.util.find_spec("isaaclab") is not None
_has_ray = importlib.util.find_spec("ray") is not None
_has_gymnasium = importlib.util.find_spec("gymnasium") is not None

if _has_ray:
    import ray

# Ray / process backends pickle the factory callables and import them by
# qualified name in the child / actor process.  Locally-defined helpers in
# this test module live at ``test_isaac.*`` which is not importable inside a
# fresh Ray actor.  We therefore bind arguments onto library-level functions
# (reachable from anywhere via ``torchrl.testing.env_helper``) using
# ``functools.partial``.
_isaac_env_maker = partial(make_isaac_env, init_app=False)
_isaac_env_maker_cuda1 = partial(
    make_isaac_env, init_app=False, device=torch.device("cuda:1")
)
# ``make_isaac_policy`` already accepts ``env=None`` for the probe path, so
# it can be used directly as a ``policy_factory``.
_isaac_policy_maker = make_isaac_policy
_isaac_policy_maker_cuda1 = partial(make_isaac_policy, device=torch.device("cuda:1"))


def _isaaclab_raw_env(env):
    while isinstance(env, TransformedEnv):
        env = env.base_env
    return env._env.unwrapped


def _force_isaaclab_next_step_done(env):
    raw_env = _isaaclab_raw_env(env)
    if not hasattr(raw_env, "episode_length_buf") or not hasattr(
        raw_env, "max_episode_length"
    ):
        pytest.skip("Isaac Lab env does not expose episode length buffers.")
    raw_env.episode_length_buf.zero_()
    raw_env.episode_length_buf.reshape(-1)[0] = raw_env.max_episode_length - 1


def _isaaclab_rollout_keys(rollout):
    keys = [
        "action",
        "policy",
        "done",
        "terminated",
        "truncated",
        ("next", "policy"),
        ("next", "reward"),
        ("next", "done"),
        ("next", "terminated"),
        ("next", "truncated"),
    ]
    return [key for key in keys if key in rollout.keys(True, True)]


def _isaaclab_rollout_in_process(
    seed: int, *, native_autoreset: bool, max_steps: int = 4
):
    counter = itertools.count()

    def seeded_random_policy(tensordict):
        torch.manual_seed(seed + next(counter))
        return env.full_action_spec.rand_update(tensordict)

    os.environ["ACCEPT_EULA"] = "Y"
    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
    os.environ["PRIVACY_CONSENT"] = "Y"
    env = make_isaac_env(native_autoreset=native_autoreset)
    try:
        env.set_seed(seed, static_seed=True)
        torch.manual_seed(seed)
        tensordict = env.reset()
        _force_isaaclab_next_step_done(env)
        rollout = env.rollout(
            max_steps,
            policy=seeded_random_policy,
            auto_reset=False,
            tensordict=tensordict,
            break_when_any_done=False,
            return_contiguous=True,
        )
        return rollout.select(*_isaaclab_rollout_keys(rollout)).cpu()
    finally:
        env.close()


def _isaaclab_rollout_worker(queue, seed: int, native_autoreset: bool, max_steps: int):
    try:
        buffer = io.BytesIO()
        torch.save(
            _isaaclab_rollout_in_process(
                seed, native_autoreset=native_autoreset, max_steps=max_steps
            ),
            buffer,
        )
        queue.put(
            (
                "succeeded",
                buffer.getvalue(),
            )
        )
    except BaseException:
        queue.put(("failed", traceback.format_exc()))
        raise


def _isaaclab_rollout(seed: int, *, native_autoreset: bool, max_steps: int = 4):
    queue = mp.Queue(1)
    proc = mp.Process(
        target=_isaaclab_rollout_worker,
        args=(queue, seed, native_autoreset, max_steps),
    )
    try:
        proc.start()
        deadline = time.monotonic() + 300
        while True:
            try:
                status, result = queue.get(timeout=1)
                break
            except queue_lib.Empty:
                if not proc.is_alive():
                    proc.join()
                    pytest.fail(
                        f"Isaac Lab rollout worker exited with code {proc.exitcode} "
                        "without returning a rollout."
                    )
                if time.monotonic() > deadline:
                    proc.terminate()
                    proc.join(timeout=30)
                    pytest.fail("Isaac Lab rollout worker timed out.")
        proc.join(timeout=30)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=30)
            pytest.fail("Isaac Lab rollout worker did not exit after returning.")
        if status != "succeeded":
            pytest.fail(f"Isaac Lab rollout worker failed:\n{result}")
        if proc.exitcode:
            pytest.fail(f"Isaac Lab rollout worker exited with code {proc.exitcode}.")
        return torch.load(io.BytesIO(result), weights_only=False)
    finally:
        queue.close()
        proc.join()


def _isaaclab_native_rollout(seed: int, max_steps: int = 4):
    return _isaaclab_rollout(seed, native_autoreset=True, max_steps=max_steps)


def _assert_rollouts_match(rollout, other):
    """Assert that two Isaac Lab rollouts agree up to GPU physics noise.

    Newton physics (Isaac Lab 3.x) is not bitwise reproducible across
    processes: observations of identically seeded rollouts differ by up to
    about 1.5e-4, and rewards, computed from the same physics state, by up to
    about 6.5e-5. Both are compared with a 1e-3 tolerance, far below the error
    of a wrong reset. Actions and done flags, as well as the positions of the
    NaN terminal observations, must match exactly.
    """
    physics_keys = ["policy", ("next", "policy"), ("next", "reward")]
    assert_allclose_td(
        rollout.select(*physics_keys, strict=False),
        other.select(*physics_keys, strict=False),
        rtol=1e-3,
        atol=1e-3,
    )
    assert_allclose_td(
        rollout.exclude(*physics_keys),
        other.exclude(*physics_keys),
        rtol=0,
        atol=0,
    )


def _isaaclab_transition_keys(rollout):
    return _isaaclab_rollout_keys(rollout)


def _isaaclab_direct_native_autoreset_in_process(env_name: str, num_envs: int):
    """Drive a Direct-workflow Isaac env one step into a forced ``done`` row.

    Returns a small dict of bool/Tensor results that the parent process
    asserts on. Kept in-process for the ``mp.Process`` worker; never call
    directly because Isaac Lab can only be initialised once per process.
    """
    os.environ["ACCEPT_EULA"] = "Y"
    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"
    os.environ["PRIVACY_CONSENT"] = "Y"
    env = make_isaac_env(env_name=env_name, native_autoreset=True, num_envs=num_envs)
    try:
        obs_keys = list(env.full_observation_spec.keys(True, True))
        obs_key = "policy" if "policy" in obs_keys else obs_keys[0]
        td = env.reset()
        raw_env = env
        while hasattr(raw_env, "base_env"):
            raw_env = raw_env.base_env
        raw_inner = raw_env._env.unwrapped
        # Force the next step to flip ``done`` for at least one row.
        raw_inner.episode_length_buf.zero_()
        raw_inner.episode_length_buf.reshape(-1)[0] = raw_inner.max_episode_length - 1

        td = env.rand_action(td)
        td, td_ = env.step_and_maybe_reset(td)

        done = td["next", "done"].squeeze(-1).cpu()
        terminal_obs = td["next", obs_key].cpu()
        next_obs = td_[obs_key].cpu()
        return {
            "any_done": bool(done.any().item()),
            "terminal_nan_at_done": bool(torch.isnan(terminal_obs[done]).all().item())
            if done.any()
            else True,
            "next_finite_at_done": bool(next_obs[done].isfinite().all().item())
            if done.any()
            else True,
            "next_done_zero": bool((~td_["done"]).all().item()),
        }
    finally:
        env.close()


def _isaaclab_direct_native_autoreset_worker(queue, env_name: str, num_envs: int):
    try:
        result = _isaaclab_direct_native_autoreset_in_process(env_name, num_envs)
        buffer = io.BytesIO()
        torch.save(result, buffer)
        queue.put(("succeeded", buffer.getvalue()))
    except BaseException:
        queue.put(("failed", traceback.format_exc()))
        raise


def _isaaclab_direct_native_autoreset(env_name: str, num_envs: int = 16):
    """Run :func:`_isaaclab_direct_native_autoreset_in_process` in a worker."""
    queue = mp.Queue(1)
    proc = mp.Process(
        target=_isaaclab_direct_native_autoreset_worker,
        args=(queue, env_name, num_envs),
    )
    try:
        proc.start()
        deadline = time.monotonic() + 300
        while True:
            try:
                status, payload = queue.get(timeout=1)
                break
            except queue_lib.Empty:
                if not proc.is_alive():
                    proc.join()
                    pytest.fail(
                        f"Isaac Lab Direct-env worker exited with code "
                        f"{proc.exitcode} without returning."
                    )
                if time.monotonic() > deadline:
                    proc.terminate()
                    proc.join(timeout=30)
                    pytest.fail("Isaac Lab Direct-env worker timed out.")
        proc.join(timeout=30)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=30)
            pytest.fail("Isaac Lab Direct-env worker did not exit after returning.")
        if status != "succeeded":
            pytest.fail(f"Isaac Lab Direct-env worker failed:\n{payload}")
        if proc.exitcode:
            pytest.fail(
                f"Isaac Lab Direct-env worker exited with code {proc.exitcode}."
            )
        return torch.load(io.BytesIO(payload), weights_only=False)
    finally:
        queue.close()
        proc.join()


def _install_fake_isaaclab(monkeypatch):
    class ManagerBasedEnv:
        pass

    class DirectRLEnv:
        pass

    class DirectMARLEnv:
        pass

    fake_envs = types.ModuleType("isaaclab.envs")
    fake_envs.ManagerBasedEnv = ManagerBasedEnv
    fake_envs.DirectRLEnv = DirectRLEnv
    fake_envs.DirectMARLEnv = DirectMARLEnv
    fake_isaaclab = types.ModuleType("isaaclab")
    fake_isaaclab.envs = fake_envs
    monkeypatch.setitem(sys.modules, "isaaclab", fake_isaaclab)
    monkeypatch.setitem(sys.modules, "isaaclab.envs", fake_envs)
    return ManagerBasedEnv, DirectRLEnv, DirectMARLEnv


def _check_isaaclab_camera_config(version, camera_class, order):
    """Exercise camera configuration in a fresh process for version dispatch."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        _install_fake_isaaclab(monkeypatch)
        sys.modules["isaaclab"].__version__ = version
        monkeypatch.setattr(isaac_lab_lib, "_has_isaaclab", True)
        sim = types.ModuleType("isaaclab.sim")
        sim.PinholeCameraCfg = types.SimpleNamespace
        sensors = types.ModuleType("isaaclab.sensors")

        class CameraCfg(types.SimpleNamespace):
            class OffsetCfg(types.SimpleNamespace):
                rot = (1, 0, 0, 0) if order == "wxyz" else (0, 0, 0, 1)

        class TiledCameraCfg(CameraCfg):
            pass

        sensors.CameraCfg = CameraCfg
        sensors.TiledCameraCfg = TiledCameraCfg
        monkeypatch.setitem(sys.modules, "isaaclab.sim", sim)
        monkeypatch.setitem(sys.modules, "isaaclab.sensors", sensors)
        cfg = types.SimpleNamespace(scene=types.SimpleNamespace())

        IsaacLabWrapper.add_tiled_camera_config(cfg)
        assert type(cfg.scene.tiled_camera) is getattr(sensors, camera_class)
        expected = (
            (0.9945, 0.0, 0.1045, 0.0)
            if order == "wxyz"
            else (0.0, 0.1045, 0.0, 0.9945)
        )
        assert cfg.scene.tiled_camera.offset.rot == expected

        # An asymmetric rotation detects incorrect component permutations.
        wxyz = (0.0, 0.6, 0.0, 0.8)
        xyzw = (0.6, 0.0, 0.8, 0.0)
        native_rot = wxyz if order == "wxyz" else xyzw
        IsaacLabWrapper.add_tiled_camera_config(cfg, rot=native_rot)
        assert cfg.scene.tiled_camera.offset.rot == native_rot


@pytest.mark.parametrize(
    "version,camera_class,order",
    [
        pytest.param("0.47.2", "TiledCameraCfg", "wxyz", id="lab-2.3-core"),
        pytest.param("2.3.0", "TiledCameraCfg", "wxyz", id="lab-2.3-release"),
        pytest.param("3.0.0", "CameraCfg", "xyzw", id="lab-3.0-wheel"),
        pytest.param("28.0.0", "CameraCfg", "xyzw", id="lab-3.0-source-core"),
        pytest.param("0.0.0", "CameraCfg", "xyzw", id="no-metadata-xyzw"),
        pytest.param("0.0.0", "TiledCameraCfg", "wxyz", id="no-metadata-wxyz"),
    ],
)
def test_isaaclab_camera_config(version, camera_class, order):
    # Isolate implement_for's cached version dispatch in a fresh process.
    process = mp.get_context("spawn").Process(
        target=_check_isaaclab_camera_config, args=(version, camera_class, order)
    )
    process.start()
    try:
        process.join(timeout=60)
        assert process.exitcode == 0, f"Camera config check failed for {version}"
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        process.close()


@pytest.fixture
def isaaclab_camera_env_cls(monkeypatch):
    ManagerBasedEnv, _, _ = _install_fake_isaaclab(monkeypatch)
    monkeypatch.setattr(gym_lib, "_has_isaaclab", True)
    monkeypatch.setattr(isaac_lab_lib, "_has_isaaclab", True)
    gym = gym_lib.gym_backend()

    class CameraEnv(ManagerBasedEnv, gym.Env):
        num_envs = 1
        observation_space = gym.spaces.Dict(
            {
                "policy": gym.spaces.Box(-1, 1, shape=(1, 1)),
                "camera": gym.spaces.Dict(
                    {"exposure": gym.spaces.Box(-1, 1, shape=(1, 1))}
                ),
            }
        )
        action_space = gym.spaces.Box(-1, 1, shape=(1, 1))

        def __init__(self, output):
            self.scene = types.SimpleNamespace(
                sensors={
                    "tiled_camera": types.SimpleNamespace(
                        cfg=types.SimpleNamespace(height=1, width=1),
                        data=types.SimpleNamespace(output=output),
                    )
                }
            )

        def reset(self, *, seed=None, options=None):
            return {
                "policy": torch.zeros(1, 1),
                "camera": {"exposure": torch.full((1, 1), 0.25)},
            }, {}

        def step(self, action):
            return (
                self.reset()[0],
                torch.zeros(1),
                torch.zeros(1, dtype=torch.bool),
                torch.zeros(1, dtype=torch.bool),
                {},
            )

    return CameraEnv


@pytest.mark.skipif(not _has_gymnasium, reason="requires gymnasium")
@pytest.mark.parametrize(
    "data_type,proxy_output,pixels_dtype,pixels_channels",
    [
        pytest.param("rgba", False, None, None, id="rgba-tensor-infer-both"),
        pytest.param("rgb", True, None, 3, id="rgb-proxy-infer-dtype"),
        pytest.param("rgba", True, torch.uint8, None, id="rgba-proxy-keep-alpha"),
        pytest.param("rgba", True, torch.uint8, 3, id="rgba-proxy-drop-alpha"),
        pytest.param("rgb", True, torch.uint8, None, id="rgb-spec-before-first-frame"),
    ],
)
def test_isaaclab_camera_pixels(
    isaaclab_camera_env_cls, data_type, proxy_output, pixels_dtype, pixels_channels
):
    values = [0.0, 0.5, 1.0] if data_type == "rgb" else [0.0, 0.5, 1.0, 0.25]
    pixels = torch.tensor(values).reshape(1, 1, 1, -1)
    pixels_key = ("camera", "pixels") if pixels_channels is None else "pixels"

    class ProxyArray:
        # Deliberately not a Torch dtype; metadata must come from the Torch view.
        dtype = object()
        torch = pixels

    frame = ProxyArray() if proxy_output else pixels
    # Known RGB shape and dtype let the wrapper build its spec before any frame is available.
    output = (
        {} if data_type == "rgb" and pixels_dtype is not None else {data_type: frame}
    )

    env = IsaacLabWrapper(
        isaaclab_camera_env_cls(output),
        device=torch.device("cpu"),
        from_tiled_camera=True,
        tiled_camera_data_type=data_type,
        pixels_key=pixels_key,
        pixels_dtype=pixels_dtype,
        pixels_channels=pixels_channels,
    )
    try:
        output[data_type] = frame
        expected = pixels
        if pixels_dtype == torch.uint8:
            byte_values = [0, 127, 255] if data_type == "rgb" else [0, 127, 255, 63]
            expected = torch.tensor(byte_values, dtype=torch.uint8).reshape(1, 1, 1, -1)
        expected = expected[..., :pixels_channels]
        assert env.observation_spec[pixels_key].is_in(expected)
        rollout = env.rollout(2)
        for td in (rollout, rollout["next"]):
            torch.testing.assert_close(
                td.get(pixels_key),
                expected.unsqueeze(1).expand(1, 2, 1, 1, expected.shape[-1]),
            )
            torch.testing.assert_close(
                td["camera", "exposure"], torch.full((1, 2, 1), 0.25)
            )
    finally:
        env.close()


@pytest.mark.skipif(not _has_gymnasium, reason="requires gymnasium")
def test_isaaclab_rollout_preserves_camera_frames(isaaclab_camera_env_cls):
    pixels = torch.ones(1, 1, 1, 3, dtype=torch.uint8)

    class ReusingCameraEnv(isaaclab_camera_env_cls):
        def step(self, action):
            # Isaac Lab writes each frame into the same sensor buffer.
            pixels.add_(1)
            return super().step(action)

    env = IsaacLabWrapper(
        ReusingCameraEnv({"rgb": types.SimpleNamespace(torch=pixels)}),
        device=torch.device("cpu"),
        from_tiled_camera=True,
    )
    try:
        rollout = env.rollout(2)
        frames = torch.tensor([1, 2, 3], dtype=torch.uint8)
        frames = frames.reshape(1, 3, 1, 1, 1).expand(1, 3, 1, 1, 3)
        torch.testing.assert_close(rollout["pixels"], frames[:, :-1])
        torch.testing.assert_close(rollout["next", "pixels"], frames[:, 1:])
    finally:
        env.close()


@pytest.mark.skipif(not _has_gymnasium, reason="requires gymnasium")
def test_isaaclab_info_is_not_aliased(monkeypatch):
    ManagerBasedEnv, _, _ = _install_fake_isaaclab(monkeypatch)
    monkeypatch.setattr(gym_lib, "_has_isaaclab", True)
    monkeypatch.setattr(isaac_lab_lib, "_has_isaaclab", True)
    gym = gym_lib.gym_backend()

    class BufferEnv(ManagerBasedEnv, gym.Env):
        num_envs = 1
        observation_space = gym.spaces.Dict(
            {"policy": gym.spaces.Box(-1, 1, shape=(1, 1))}
        )
        action_space = gym.spaces.Box(-1, 1, shape=(1, 1))

        def __init__(self):
            self.buffer = torch.zeros(1, 1)

        def reset(self, *, seed=None, options=None):
            self.buffer.zero_()
            return {"policy": torch.zeros(1, 1)}, {"amp_obs": self.buffer}

        def step(self, action):
            self.buffer += 1
            return (
                {"policy": torch.zeros(1, 1)},
                torch.zeros(1),
                torch.zeros(1, dtype=torch.bool),
                torch.zeros(1, dtype=torch.bool),
                {"amp_obs": self.buffer},
            )

    env = IsaacLabWrapper(BufferEnv(), device=torch.device("cpu"))
    env.set_info_dict_reader(
        default_info_dict_reader(["amp_obs"], spec=[Unbounded((1, 1))])
    )
    rollout = env.rollout(3)
    assert rollout["amp_obs"].flatten().tolist() == [0.0, 1.0, 2.0]
    assert rollout["next", "amp_obs"].flatten().tolist() == [1.0, 2.0, 3.0]


def test_isaaclab_direct_env_detection_is_native_autoreset_opt_in(monkeypatch):
    ManagerBasedEnv, DirectRLEnv, DirectMARLEnv = _install_fake_isaaclab(monkeypatch)
    monkeypatch.setattr(gym_lib, "_has_isaaclab", True)
    monkeypatch.setattr(isaac_lab_lib, "_has_isaaclab", True)

    manager_env = ManagerBasedEnv()
    direct_env = DirectRLEnv()
    direct_marl_env = DirectMARLEnv()

    assert IsaacLabWrapper._supports_native_autoreset(manager_env)
    assert not IsaacLabWrapper._supports_native_autoreset(direct_env)
    assert not IsaacLabWrapper._supports_native_autoreset(direct_marl_env)
    assert IsaacLabWrapper._supports_native_autoreset(direct_env, native_autoreset=True)
    assert IsaacLabWrapper._supports_native_autoreset(
        direct_marl_env, native_autoreset=True
    )

    fake_vector = types.SimpleNamespace(VectorEnv=type("VectorEnv", (), {}))
    monkeypatch.setattr(
        gym_lib,
        "gym_backend",
        lambda name=None: fake_vector if name == "vector" else fake_vector,
    )
    wrapper = gym_lib.GymWrapper.__new__(gym_lib.GymWrapper)
    wrapper._torchrl_native_autoreset_requested = False
    wrapper._env = types.SimpleNamespace(unwrapped=manager_env)
    assert wrapper._is_batched
    wrapper._env = types.SimpleNamespace(unwrapped=direct_env)
    assert not wrapper._is_batched
    wrapper._torchrl_native_autoreset_requested = True
    assert wrapper._is_batched

    isaac_wrapper = IsaacLabWrapper.__new__(IsaacLabWrapper)
    isaac_wrapper._env = types.SimpleNamespace(unwrapped=direct_env)
    assert not isaac_wrapper._supports_set_state

    def reset_to(*args, **kwargs):
        return None

    manager_env.reset_to = reset_to
    isaac_wrapper._env = types.SimpleNamespace(unwrapped=manager_env)
    assert isaac_wrapper._supports_set_state


def test_isaaclab_observation_key_normalization_is_cached_and_non_clobbering():
    env = IsaacLabWrapper.__new__(IsaacLabWrapper)
    env._rename_policy_to_observation = False
    policy = torch.ones(2, 3)
    observations = {"policy": policy}
    assert env._normalize_observation_keys(observations) is observations

    env._rename_policy_to_observation = True
    normalized = env._normalize_observation_keys(observations)
    assert normalized is not observations
    assert "policy" not in normalized
    assert normalized["observation"] is policy

    existing_observation = torch.zeros(2, 3)
    observations = {"policy": policy, "observation": existing_observation}
    assert env._normalize_observation_keys(observations) is observations
    assert observations["observation"] is existing_observation


def test_isaaclab_all_false_reset_to_state_is_no_op():
    env = IsaacLabWrapper.__new__(IsaacLabWrapper)
    td = TensorDict(
        {
            "_reset": torch.zeros(3, 1, dtype=torch.bool),
            "policy": torch.ones(3, 2),
        },
        batch_size=(3,),
    )
    out = env._reset(td, set_state=True, scene_state=object())
    assert "_reset" not in out.keys()
    assert out is not td
    assert (out["policy"] == td["policy"]).all()


def test_isaaclab_data_to_torch():
    tensor = torch.ones(3, 4)
    assert isaac_lab_lib._isaac_data_to_torch(tensor) is tensor
    assert (
        isaac_lab_lib._isaac_data_to_torch(types.SimpleNamespace(torch=tensor))
        is tensor
    )
    dlpack_out = isaac_lab_lib._isaac_data_to_torch(tensor.numpy())
    assert dlpack_out.data_ptr() == tensor.data_ptr()
    torch.testing.assert_close(
        isaac_lab_lib._isaac_data_to_torch([[1.0, 2.0]]), torch.tensor([[1.0, 2.0]])
    )


@pytest.mark.skipif(not _has_isaaclab, reason="Isaaclab not found")
def test_isaaclab_tiled_camera_default_view_pitches_down():
    """The default camera looks forward and 12 degrees down on any Isaac Lab version.

    Isaac Lab 3.x writes quaternions as ``(x, y, z, w)`` and 2.x as
    ``(w, x, y, z)``; Isaac Lab's own ``quat_apply`` reads the installed one.
    """
    from isaaclab.utils.math import quat_apply

    env_cfg = IsaacLabWrapper.add_tiled_camera_config(
        types.SimpleNamespace(scene=types.SimpleNamespace())
    )
    rot = torch.tensor(env_cfg.scene.tiled_camera.offset.rot)
    forward = quat_apply(rot, torch.tensor([1.0, 0.0, 0.0]))
    pitch = math.radians(12.0)
    torch.testing.assert_close(
        forward,
        torch.tensor([math.cos(pitch), 0.0, -math.sin(pitch)]),
        rtol=0,
        atol=1e-3,
    )


@pytest.mark.parametrize("warp_env", [False, True], ids=["direct", "direct_warp"])
def test_isaaclab_direct_partial_reset(monkeypatch, warp_env):
    _, DirectRLEnv, _ = _install_fake_isaaclab(monkeypatch)

    class DirectRLEnvWarp(DirectRLEnv):
        pass

    warp_env_mod = types.ModuleType("isaaclab_experimental.envs.direct_rl_env_warp")
    warp_env_mod.DirectRLEnvWarp = DirectRLEnvWarp
    for name in ("isaaclab_experimental", "isaaclab_experimental.envs"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, warp_env_mod.__name__, warp_env_mod)
    fake_warp = types.ModuleType("warp")
    fake_warp.from_torch = lambda tensor: tensor
    monkeypatch.setitem(sys.modules, "warp", fake_warp)
    monkeypatch.setattr(isaac_lab_lib, "_has_isaaclab_experimental", True)
    monkeypatch.setattr(isaac_lab_lib, "_has_warp", True)

    obs_buf = torch.zeros(4, 2)
    received = []
    unwrapped = DirectRLEnvWarp() if warp_env else DirectRLEnv()
    unwrapped.device = torch.device("cpu")
    unwrapped.extras = {}
    unwrapped.scene = types.SimpleNamespace(write_data_to_sim=lambda: None)
    unwrapped.sim = types.SimpleNamespace(forward=lambda: None)
    unwrapped._reset_idx = received.append
    unwrapped._get_observations = lambda: {"policy": obs_buf}
    env = IsaacLabWrapper.__new__(IsaacLabWrapper)
    env._env = types.SimpleNamespace(unwrapped=unwrapped)

    reset = torch.tensor([[True], [False], [True], [False]])
    obs, _ = env._partial_reset(reset=reset)
    obs_buf.fill_(1.0)

    if warp_env:
        assert torch.equal(received[0], reset.reshape(-1))
        assert (obs["policy"] == 0).all()
    else:
        assert received[0].tolist() == [0, 2]


@pytest.mark.skipif(not _has_isaac, reason="IsaacGym not found")
@pytest.mark.parametrize(
    "task",
    [
        "AllegroHand",
        # "AllegroKuka",
        # "AllegroKukaTwoArms",
        # "AllegroHandManualDR",
        # "AllegroHandADR",
        "Ant",
        # "Anymal",
        # "AnymalTerrain",
        # "BallBalance",
        # "Cartpole",
        # "FactoryTaskGears",
        # "FactoryTaskInsertion",
        # "FactoryTaskNutBoltPick",
        # "FactoryTaskNutBoltPlace",
        # "FactoryTaskNutBoltScrew",
        # "FrankaCabinet",
        # "FrankaCubeStack",
        "Humanoid",
        # "HumanoidAMP",
        # "Ingenuity",
        # "Quadcopter",
        # "ShadowHand",
        "Trifinger",
    ],
)
@pytest.mark.parametrize("num_envs", [10, 20])
@pytest.mark.parametrize("device", get_default_devices())
@pytest.mark.parametrize("from_pixels", [False])
class TestIsaacGym:
    @classmethod
    def _run_on_proc(cls, q, task, num_envs, device, from_pixels):
        try:
            env = IsaacGymEnv(
                task=task, num_envs=num_envs, device=device, from_pixels=from_pixels
            )
            check_env_specs(env)
            q.put(("succeeded!", None))
        except Exception as err:
            q.put(("failed!", err))
            raise err

    def test_env(self, task, num_envs, device, from_pixels):
        q = mp.Queue(1)
        self._run_on_proc(q, task, num_envs, device, from_pixels)
        proc = mp.Process(
            target=self._run_on_proc, args=(q, task, num_envs, device, from_pixels)
        )
        try:
            proc.start()
            msg, error = q.get()
            if msg != "succeeded!":
                raise error
        finally:
            q.close()
            proc.join()

    #
    # def test_collector(self, task, num_envs, device):
    #     env = IsaacGymEnv(task=task, num_envs=num_envs, device=device)
    #     collector = Collector(
    #         env,
    #         policy=SafeModule(nn.LazyLinear(out_features=env.observation_spec['obs'].shape[-1]), in_keys=["obs"], out_keys=["action"]),
    #         frames_per_batch=20,
    #         total_frames=-1
    #     )
    #     for c in collector:
    #         assert c.shape == torch.Size([num_envs, 20])
    #         break


@pytest.mark.skipif(not _has_isaaclab, reason="Isaaclab not found")
class TestIsaacLab:
    @pytest.fixture(scope="class")
    def env(self):
        env = torchrl.testing.env_helper.make_isaac_env()
        try:
            yield env
        finally:
            torchrl_logger.info("Closing IsaacLab env...")
            env.close()
            torchrl_logger.info("Closed")

    def test_isaaclab(self, env):
        assert env.batch_size == (4096,)
        assert env._is_batched
        torchrl_logger.info("Checking env specs...")
        env.check_env_specs(break_when_any_done="both")
        torchrl_logger.info("Check succeeded!")

    def test_isaaclab_rb(self, env):
        env = env.append_transform(StepCounter())
        rb = ReplayBuffer(
            storage=LazyTensorStorage(100_000, ndim=2),
            sampler=SliceSampler(num_slices=5),
            batch_size=20,
        )
        r = env.rollout(20, break_when_any_done=False)
        rb.extend(r)
        # check that rb["step_count"].flatten() is made of sequences of 4 consecutive numbers
        flat_ranges = rb.sample()["step_count"]
        flat_ranges = flat_ranges.view(-1, 4)
        flat_ranges = flat_ranges - flat_ranges[:, :1]  # subtract baseline
        flat_ranges = flat_ranges.flatten()
        arange = torch.arange(flat_ranges.numel(), device=flat_ranges.device) % 4
        assert (flat_ranges == arange).all()

    def test_isaac_collector(self, env):
        col = Collector(
            env, env.rand_action, frames_per_batch=1000, total_frames=100_000_000
        )
        try:
            for data in col:
                assert data.shape == (4096, 1)
                break
        finally:
            # We must do that, otherwise `__del__` calls `shutdown` and the next test will fail
            col.shutdown(close_env=False)

    @pytest.fixture(scope="function")
    def clean_ray(self):
        # Clean up any existing process group from previous tests
        if dist.is_initialized():
            dist.destroy_process_group()

        ray.shutdown()
        ray.init(ignore_reinit_error=True)
        yield
        ray.shutdown()

        # Clean up process group after test
        if dist.is_initialized():
            dist.destroy_process_group()

    @pytest.mark.skipif(not _has_ray, reason="Ray not found")
    @pytest.mark.parametrize("use_rb", [False, True], ids=["rb_false", "rb_true"])
    @pytest.mark.parametrize("num_collectors", [1, 4], ids=["1_col", "4_col"])
    def test_isaaclab_ray_collector(self, env, use_rb, clean_ray, num_collectors):
        # Create replay buffer if requested
        replay_buffer = None
        if use_rb:
            replay_buffer = RayReplayBuffer(
                # We place the storage on memmap to make it shareable
                storage=partial(LazyMemmapStorage, 10_000, ndim=2),
                ray_init_config={"num_cpus": 4},
            )

        col = RayCollector(
            [torchrl.testing.env_helper.make_isaac_env] * num_collectors,
            env.full_action_spec.rand_update,
            frames_per_batch=8192,
            total_frames=65536,
            replay_buffer=replay_buffer,
            num_collectors=num_collectors,
            collector_kwargs={
                "trust_policy": True,
                "no_cuda_sync": True,
                "extend_buffer": True,
            },
        )

        try:
            if use_rb:
                # When replay buffer is provided, collector yields None and populates buffer
                for i, data in enumerate(col):
                    # Data is None when using replay buffer
                    assert data is None, "Expected None when using replay buffer"

                    # Check replay buffer is being populated
                    if i >= 0:
                        # Wait for buffer to have enough data to sample
                        if len(replay_buffer) >= 32:
                            sample = replay_buffer.sample(32)
                            assert sample.batch_size == (32,)
                            # Check that we have meaningful data (not all zeros/nans)
                            assert sample["policy"].isfinite().any()
                            assert sample["action"].isfinite().any()
                            # Check shape is correct for Isaac Lab env (should have batch dim from env)
                            assert len(sample.shape) == 1

                    # Only collect a few batches for the test
                    if i >= 2:
                        break

                # Verify replay buffer has data
                assert len(replay_buffer) > 0, "Replay buffer should not be empty"
                # Test that we can sample multiple times
                for _ in range(5):
                    sample = replay_buffer.sample(16)
                    assert sample.batch_size == (16,)
                    assert sample["policy"].isfinite().any()

            else:
                # Without replay buffer, collector yields data normally
                collected_frames = 0
                for i, data in enumerate(col):
                    assert (
                        data is not None
                    ), "Expected data when not using replay buffer"
                    # Check the data shape matches the batch size
                    assert (
                        data.numel() >= 1000
                    ), f"Expected at least 1000 frames, got {data.numel()}"
                    collected_frames += data.numel()

                    # Only collect a few batches for the test
                    if i >= 2:
                        break

                # Verify we collected some data
                assert collected_frames > 0, "No frames were collected"

        finally:
            # Clean shutdown
            col.shutdown()
            if use_rb:
                replay_buffer.close()

    @pytest.mark.skipif(not _has_ray, reason="Ray not found")
    @pytest.mark.parametrize("num_collectors", [1, 4], ids=["1_col", "4_col"])
    def test_isaaclab_ray_collector_start(self, env, clean_ray, num_collectors):
        rb = RayReplayBuffer(
            storage=partial(LazyTensorStorage, 100_000, ndim=2),
            ray_init_config={"num_cpus": 4},
        )
        col = RayCollector(
            [torchrl.testing.env_helper.make_isaac_env] * num_collectors,
            env.full_action_spec.rand_update,
            frames_per_batch=8192,
            total_frames=65536,
            trust_policy=True,
            replay_buffer=rb,
            num_collectors=num_collectors,
        )
        col.start()
        try:
            time_waiting = 0
            while time_waiting < 30:
                if len(rb) >= 4096:
                    break
                time.sleep(0.1)
                time_waiting += 0.1
            else:
                raise RuntimeError("Timeout waiting for data")
            sample = rb.sample(4096)
            assert sample.batch_size == (4096,)
            assert sample["policy"].isfinite().any()
            assert sample["action"].isfinite().any()
        finally:
            col.shutdown()
            rb.close()

    def test_isaaclab_reset(self, env):
        # Make a rollout that will stop as soon as a trajectory reaches a done state
        r = env.rollout(1_000_000)

        # Check that done obs are None
        assert not r["next", "policy"][r["next", "done"].squeeze(-1)].isfinite().any()

    def test_isaaclab_native_autoreset_vecnorm_step_and_maybe_reset(self):
        env = make_isaac_env(native_autoreset=True)
        try:
            obs_keys = list(env.full_observation_spec.keys(True, True))
            obs_key = "policy" if "policy" in obs_keys else obs_keys[0]
            vecnorm = CountingVecNormV2(
                in_keys=[obs_key],
                reduce_batch_dims=True,
            )
            env = TransformedEnv(env, vecnorm)
            td = env.reset()
            initial_step_calls = vecnorm.step_calls
            initial_call_count = vecnorm.step_calls + vecnorm.reset_calls

            isaac_env = env
            while isinstance(isaac_env, TransformedEnv):
                isaac_env = isaac_env.base_env
            raw_env = isaac_env._env.unwrapped
            if not hasattr(raw_env, "episode_length_buf") or not hasattr(
                raw_env, "max_episode_length"
            ):
                pytest.skip("Isaac Lab env does not expose episode length buffers.")
            raw_env.episode_length_buf.fill_(raw_env.max_episode_length - 1)

            td = env.rand_action(td)
            td, td_ = env.step_and_maybe_reset(td)

            assert td["next", "done"].any()
            done = td["next", "done"].squeeze(-1)
            assert torch.isnan(td["next", obs_key][done]).all()
            assert not td_["done"].any()
            assert td_[obs_key][done].isfinite().all()
            assert vecnorm.step_calls == initial_step_calls + 1
            assert vecnorm.step_calls + vecnorm.reset_calls == initial_call_count + 1
        finally:
            env.close()

    @pytest.mark.parametrize("seed", [0, 1])
    def test_isaaclab_native_autoreset_rollout_seeded(self, seed):
        rollout0 = _isaaclab_native_rollout(seed)
        rollout1 = _isaaclab_native_rollout(seed)

        assert rollout0["next", "done"].any()
        _assert_rollouts_match(rollout0, rollout1)

    @pytest.mark.parametrize("seed", [0, 1])
    def test_isaaclab_native_autoreset_rollout_matches_default_signals(self, seed):
        rollout = _isaaclab_rollout(seed, native_autoreset=False)
        rollout_native = _isaaclab_rollout(seed, native_autoreset=True)
        keys = _isaaclab_transition_keys(rollout_native)

        assert rollout_native["next", "done"].any()
        done = rollout["next", "done"].squeeze(-1)
        done_native = rollout_native["next", "done"].squeeze(-1)
        assert torch.isnan(rollout["next", "policy"][done]).all()
        assert torch.isnan(rollout_native["next", "policy"][done_native]).all()
        _assert_rollouts_match(rollout.select(*keys), rollout_native.select(*keys))

    @pytest.mark.parametrize("seed", [0, 1])
    def test_isaaclab_native_autoreset_rollout_reset_obs_continuity(self, seed):
        rollout = _isaaclab_native_rollout(seed)
        done = rollout["next", "done"].squeeze(-1)

        assert done.any()
        assert not rollout["done"].any()
        if done[..., :-1].any():
            assert torch.isnan(
                rollout["next", "policy"][..., :-1, :][done[..., :-1]]
            ).all()
            assert rollout["policy"][..., 1:, :][done[..., :-1]].isfinite().all()

    @pytest.mark.parametrize(
        "env_name",
        ["Isaac-Cartpole-Direct-v0"],
    )
    def test_isaaclab_direct_env_native_autoreset(self, env_name):
        """Direct-workflow envs must bridge to ``native_autoreset`` too.

        Mirrors :meth:`test_isaaclab_native_autoreset_vecnorm_step_and_maybe_reset`
        but on a Direct env (``DirectRLEnv``): when ``native_autoreset=True``,
        ``step_and_maybe_reset`` must skip the synthetic ``env.reset()`` call,
        mark the terminal ``("next", obs)`` as NaN at the done rows, and
        return finite obs at the same rows on the next root tensordict.
        """
        result = _isaaclab_direct_native_autoreset(env_name)
        assert result["any_done"], "Forced terminal step did not flip done."
        assert result["terminal_nan_at_done"]
        assert result["next_finite_at_done"]
        assert result["next_done_zero"]

    # ------------------------------------------------------------------
    # Per-index reset bridge (IsaacLabWrapper._reset)
    # ------------------------------------------------------------------

    def test_isaaclab_partial_reset_via_reset_mask(self):
        """A partial ``_reset`` mask must reset only the masked sub-envs.

        Asserted invariants:
            - ``episode_length_buf`` is 0 only for the masked envs.
            - Non-masked envs keep their prior step counter (verified by
              stepping the env several times before the partial reset).
        """
        env = make_isaac_env(native_autoreset=True)
        try:
            raw_env = _isaaclab_raw_env(env)
            if not hasattr(raw_env, "episode_length_buf"):
                pytest.skip("Isaac Lab env does not expose episode_length_buf.")
            num_envs = env.batch_size[0]
            assert num_envs >= 2

            td = env.reset()
            for _ in range(3):
                td = env.rand_action(td)
                td, td_ = env.step_and_maybe_reset(td)
                td = td_
            pre_lengths = raw_env.episode_length_buf.clone()
            assert (pre_lengths > 0).all()

            half = num_envs // 2
            reset_mask = torch.zeros(num_envs, 1, dtype=torch.bool, device=env.device)
            reset_mask[:half] = True
            td.set("_reset", reset_mask)
            env.reset(td)

            post_lengths = raw_env.episode_length_buf
            assert (post_lengths[:half] == 0).all()
            assert (
                post_lengths[half:] == pre_lengths[half:].to(post_lengths.device)
            ).all()
        finally:
            env.close()

    def test_isaaclab_partial_reset_triggers_transforms(self):
        """A partial reset must reset transform state only for the masked envs.

        Uses ``RewardSum`` as a proxy: its ``"episode_reward"`` running
        accumulator must zero out on the masked rows and stay untouched on
        the others.
        """
        env = make_isaac_env(native_autoreset=True)
        try:
            num_envs = env.batch_size[0]
            assert num_envs >= 2

            env_rs = TransformedEnv(env, RewardSum())
            td = env_rs.reset()
            assert "episode_reward" in td.keys()

            for _ in range(3):
                td = env_rs.rand_action(td)
                td, td_ = env_rs.step_and_maybe_reset(td)
                td = td_
            pre_episode_reward = td["episode_reward"].clone()
            assert (pre_episode_reward != 0).any()

            half = num_envs // 2
            reset_mask = torch.zeros(num_envs, 1, dtype=torch.bool, device=td.device)
            reset_mask[:half] = True
            td.set("_reset", reset_mask)
            td_after = env_rs.reset(td)

            assert (td_after["episode_reward"][:half] == 0).all()
            assert torch.allclose(
                td_after["episode_reward"][half:], pre_episode_reward[half:]
            )
        finally:
            env_rs.close()

    def test_isaaclab_full_reset_unchanged_by_bridge(self):
        """A full reset (no ``_reset`` mask, or all-True mask) must keep the
        existing semantics intact, including with ``native_autoreset=True``.
        """
        env = make_isaac_env(native_autoreset=True)
        try:
            raw_env = _isaaclab_raw_env(env)
            num_envs = env.batch_size[0]

            td = env.reset()
            for _ in range(3):
                td = env.rand_action(td)
                td, td_ = env.step_and_maybe_reset(td)
                td = td_
            if hasattr(raw_env, "episode_length_buf"):
                assert (raw_env.episode_length_buf > 0).all()

            env.reset()
            if hasattr(raw_env, "episode_length_buf"):
                assert (raw_env.episode_length_buf == 0).all()

            # Same with an all-True ``_reset`` mask.
            for _ in range(2):
                td = env.rand_action(td)
                td, td_ = env.step_and_maybe_reset(td)
                td = td_
            if hasattr(raw_env, "episode_length_buf"):
                assert (raw_env.episode_length_buf > 0).all()
            all_true = torch.ones(num_envs, 1, dtype=torch.bool, device=td.device)
            td.set("_reset", all_true)
            env.reset(td)
            if hasattr(raw_env, "episode_length_buf"):
                assert (raw_env.episode_length_buf == 0).all()
        finally:
            env.close()

    # ------------------------------------------------------------------
    # State-based reset bridge (IsaacLabWrapper.reset_to_state / get_state)
    # ------------------------------------------------------------------

    def test_isaaclab_reset_to_state_roundtrip(self):
        """Snapshot the scene, step, then ``reset_to_state`` for a subset.

        The masked envs should land back on the snapshot state; the rest
        should keep evolving from the post-step state.
        """
        env = make_isaac_env(native_autoreset=True)
        try:
            raw_env = _isaaclab_raw_env(env)
            if not hasattr(raw_env, "reset_to"):
                pytest.skip("Isaac Lab env does not expose reset_to.")
            num_envs = env.batch_size[0]
            assert num_envs >= 2

            env.reset()
            snapshot = raw_env.scene.get_state()

            td = env.reset()
            for _ in range(3):
                td = env.rand_action(td)
                td, td_ = env.step_and_maybe_reset(td)
                td = td_

            half = num_envs // 2
            reset_mask = torch.zeros(num_envs, 1, dtype=torch.bool, device=td.device)
            reset_mask[:half] = True
            td.set("_reset", reset_mask)

            td_after = env.reset(
                td,
                set_state=True,
                scene_state=snapshot,
                is_relative=False,
            )

            # Verify the masked envs have ``episode_length_buf`` zeroed.
            if hasattr(raw_env, "episode_length_buf"):
                buf = raw_env.episode_length_buf
                assert (buf[:half] == 0).all()
                # And the rest were untouched -- this confirms reset_to was
                # called with env_ids rather than as a full reset.
                assert (buf[half:] > 0).all()
            assert td_after.batch_size == env.batch_size
        finally:
            env.close()

    def test_isaaclab_get_state_returns_scene_state(self):
        """``get_state`` must mirror ``InteractiveScene.get_state()``."""
        env = make_isaac_env()
        try:
            raw_env = _isaaclab_raw_env(env)
            # IsaacLabWrapper exposes ``get_state``; reach it through the
            # transform stack's __getattr__ forwarding.
            state = env.get_state()
            raw = raw_env.scene.get_state()
            assert type(state) is type(raw)
        finally:
            env.close()

    def test_isaaclab_lstm(self, env):
        """Test that LSTM/RNN works with pre-vectorized IsaacLab environments (Issue #1493).

        This test verifies that TensorDictPrimer correctly expands hidden state specs
        to match the environment's batch size when using vectorized environments like IsaacLab.
        """
        # Create a fresh env with InitTracker (required for LSTM)
        test_env = TransformedEnv(env, InitTracker())

        # Get observation size from the env
        obs_size = test_env.observation_spec["policy"].shape[-1]
        action_size = test_env.action_spec.shape[-1]

        # Create LSTM module
        lstm = LSTMModule(
            input_size=obs_size,
            hidden_size=32,
            in_keys=["policy", "recurrent_state_h", "recurrent_state_c"],
            out_keys=[
                "lstm_out",
                ("next", "recurrent_state_h"),
                ("next", "recurrent_state_c"),
            ],
        )

        # Add the primer transform - this was the original failure point in Issue #1493
        primer = lstm.make_tensordict_primer()
        test_env = test_env.append_transform(primer)

        # Verify reset works (this was the original failure point)
        td = test_env.reset()
        assert "recurrent_state_h" in td.keys()
        assert "recurrent_state_c" in td.keys()
        # Hidden states should have shape (num_envs, num_layers, hidden_size)
        assert td["recurrent_state_h"].shape[0] == env.batch_size[0]
        assert td["recurrent_state_c"].shape[0] == env.batch_size[0]

        # Create a simple policy using the LSTM and move to correct device
        policy = Seq(
            lstm,
            Mod(
                MLP(in_features=32, out_features=action_size, num_cells=[]),
                in_keys=["lstm_out"],
                out_keys=["action"],
            ),
        ).to(env.device)

        # Verify rollout works with the LSTM policy
        rollout = test_env.rollout(10, policy=policy, break_when_any_done=False)
        assert rollout["action"].requires_grad
        assert rollout.shape[0] == env.batch_size[0]
        assert rollout.shape[1] == 10
        # Verify recurrent states are carried through the rollout
        assert ("next", "recurrent_state_h") in rollout.keys(True)
        assert ("next", "recurrent_state_c") in rollout.keys(True)


@pytest.mark.skipif(not _has_isaaclab, reason="Isaaclab not found")
class TestIsaacLabEvaluator:
    """End-to-end coverage for the Evaluator with Isaac Lab.

    Isaac Lab has two quirks that stress every Evaluator backend:
      * ``AppLauncher`` must run before ``import torch`` in whatever process
        hosts the env, so the ``process`` / ``ray`` backends must expose an
        ``init_fn`` hook.
      * The env is GPU-native and pinned to a CUDA device, so device
        assignment must be exercised on a dedicated GPU.
    """

    @pytest.fixture(scope="class")
    def env(self):
        env = make_isaac_env()
        try:
            yield env
        finally:
            torchrl_logger.info("Closing IsaacLab env (evaluator tests)...")
            env.close()
            torchrl_logger.info("Closed")

    @pytest.fixture(scope="function")
    def clean_ray(self):
        if dist.is_initialized():
            dist.destroy_process_group()
        ray.shutdown()
        ray.init(ignore_reinit_error=True)
        yield
        ray.shutdown()
        if dist.is_initialized():
            dist.destroy_process_group()

    def test_evaluator_thread_backend(self, env):
        """Thread backend with an eagerly-constructed env + policy.

        This is the simplest case: ``AppLauncher`` has already run in the
        main process via the ``env`` fixture, so the daemon thread spawned
        by the Evaluator inherits the ready-to-use Isaac state.
        """
        policy = make_isaac_policy(env)
        evaluator = Evaluator(
            env=env,
            policy=policy,
            num_trajectories=1,
            max_steps=32,
            backend="thread",
        )
        try:
            result = evaluator.evaluate(step=0)
            assert "eval/reward" in result
            assert "eval/episode_length" in result
            assert torch.isfinite(torch.as_tensor(result["eval/reward"]))
        finally:
            evaluator.shutdown()

    def test_evaluator_process_backend(self):
        """Process backend: AppLauncher must be started in the child via init_fn.

        Uses ``_isaac_app_launcher_init`` as ``init_fn`` and a factory that
        skips the in-process AppLauncher (``init_app=False``).  Exercises
        the newly plumbed ``init_fn`` support in ``_ThreadEvalBackend`` →
        ``MultiSyncCollector`` → ``_main_async_collector``.
        """
        evaluator = Evaluator(
            env=_isaac_env_maker,
            policy_factory=_isaac_policy_maker,
            num_trajectories=1,
            max_steps=32,
            backend="process",
            init_fn=_isaac_app_launcher_init,
        )
        try:
            result = evaluator.evaluate(step=0)
            assert "eval/reward" in result
            assert "eval/episode_length" in result
            assert torch.isfinite(torch.as_tensor(result["eval/reward"]))
        finally:
            evaluator.shutdown()

    @pytest.mark.skipif(not _has_ray, reason="Ray not found")
    def test_evaluator_ray_backend(self, clean_ray):
        """Ray backend: the canonical Isaac-friendly path.

        The Ray actor process is fresh, so ``init_fn`` runs before any torch
        import and the env / policy are built inside the actor.
        """
        evaluator = Evaluator(
            env=_isaac_env_maker,
            policy_factory=_isaac_policy_maker,
            num_trajectories=1,
            max_steps=32,
            backend="ray",
            init_fn=_isaac_app_launcher_init,
            num_gpus=1,
        )
        try:
            result = evaluator.evaluate(step=0)
            assert "eval/reward" in result
            assert "eval/episode_length" in result
            assert torch.isfinite(torch.as_tensor(result["eval/reward"]))
        finally:
            evaluator.shutdown()

    @pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < 2,
        reason="Needs 2+ CUDA devices to test dedicated-device eval",
    )
    @pytest.mark.skipif(not _has_ray, reason="Ray not found")
    def test_evaluator_dedicated_device(self, clean_ray):
        """Run Isaac + policy on cuda:1 while the main process keeps cuda:0.

        Reserved GPU 0 for training; evaluation runs on GPU 1.  Uses Ray
        backend so that (a) ``init_fn`` fires before torch is imported in
        the actor and (b) the actor gets its own CUDA context on the target
        device.
        """
        # ``num_gpus=2`` so the actor gets both cuda:0 and cuda:1 visible and
        # can place Isaac + policy on cuda:1 explicitly.  With ``num_gpus=1``
        # Ray would map a single physical GPU onto the actor's cuda:0 and
        # cuda:1 would be 'invalid device ordinal'.
        evaluator = Evaluator(
            env=_isaac_env_maker_cuda1,
            policy_factory=_isaac_policy_maker_cuda1,
            num_trajectories=1,
            max_steps=32,
            backend="ray",
            init_fn=_isaac_app_launcher_init,
            num_gpus=2,
        )
        try:
            result = evaluator.evaluate(step=0)
            assert "eval/reward" in result
            assert torch.isfinite(torch.as_tensor(result["eval/reward"]))
        finally:
            evaluator.shutdown()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
