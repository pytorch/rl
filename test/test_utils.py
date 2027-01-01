# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
import threading
import time
import warnings
from copy import copy
from importlib import import_module
from unittest import mock

import pytest

import torch
import torchrl

import torchrl.envs.libs.gym as _gym_lib
from packaging import version
from torchrl import (
    _utils,
    cuda_memory_profile,
    cuda_memory_stats,
    reset_cuda_peak_stats,
    service_backend,
    transport_backend,
)
from torchrl._comm.backends import _get_service_backend, _get_transport_backend
from torchrl._utils import _rng_decorator, as_remote, get_binary_env_var, implement_for
from torchrl.data import (
    PrioritizedReplayBuffer,
    ReplayBuffer,
    TensorDictPrioritizedReplayBuffer,
)
from torchrl.envs.libs.gym import gym_backend, GymWrapper, set_gym_backend

from torchrl.objectives.utils import _pseudo_vmap

from torchrl.testing import get_default_devices, gym_helpers as _gym_helpers

TORCH_VERSION = version.parse(version.parse(torch.__version__).base_version)

_SPAWN_BOOTSTRAP_WARNING = "TorchRL spawn-bootstrap test warning"


def test_backend_contexts_are_nested_and_process_local():
    assert _get_service_backend() is None
    assert _get_transport_backend() is None

    with service_backend("ray"), transport_backend("distributed"):
        assert _get_service_backend() == "ray"
        assert _get_transport_backend() == "distributed"
        with service_backend("process"):
            assert _get_service_backend() == "process"
        assert _get_service_backend() == "ray"
        with transport_backend("ray"):
            assert _get_transport_backend() == "ray"
        assert _get_transport_backend() == "distributed"

        with mock.patch(
            "torchrl._comm.backends.os.getpid", return_value=os.getpid() + 1
        ):
            assert _get_service_backend() is None
            assert _get_transport_backend() is None

    assert _get_service_backend() is None
    assert _get_transport_backend() is None


@pytest.mark.parametrize(
    "process_cls", [_utils._ProcessNoWarn, _utils._ProcessNoWarnSpawn]
)
@pytest.mark.parametrize("filter_warnings", [True, False])
def test_process_spawn_filters_bootstrap_warnings(
    process_cls, filter_warnings, tmp_path, monkeypatch, capfd
):
    module_name = f"_torchrl_spawn_warning_{os.getpid()}_{filter_warnings}"
    module_path = tmp_path / f"{module_name}.py"
    module_path.write_text(
        "import warnings\n"
        f"warnings.warn({_SPAWN_BOOTSTRAP_WARNING!r}, UserWarning)\n"
        "def target():\n"
        "    pass\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    with warnings.catch_warnings(record=True) as parent_warnings:
        warnings.simplefilter("always")
        module = import_module(module_name)
    assert [str(item.message) for item in parent_warnings] == [_SPAWN_BOOTSTRAP_WARNING]

    monkeypatch.setattr(torchrl, "filter_warnings_subprocess", filter_warnings)
    monkeypatch.setenv("PYTHONWARNINGS", "always")
    process = process_cls(target=module.target)
    capfd.readouterr()
    try:
        process.start()
        process.join(timeout=30)
        if process.is_alive():
            process.terminate()
            process.join(timeout=30)
        assert process.exitcode == 0
    finally:
        process.close()
        sys.modules.pop(module_name, None)

    assert os.environ["PYTHONWARNINGS"] == "always"
    captured = capfd.readouterr()
    warning_line = f"UserWarning: {_SPAWN_BOOTSTRAP_WARNING}"
    assert captured.err.count(warning_line) == int(not filter_warnings)


def test_process_spawn_restores_warning_environment_on_start_failure(monkeypatch):
    monkeypatch.setattr(torchrl, "filter_warnings_subprocess", True)
    monkeypatch.setenv("PYTHONWARNINGS", "error::DeprecationWarning")
    process_cls = _utils._make_process_no_warn_cls(
        torch.multiprocessing.get_context("spawn")
    )
    process = process_cls()

    def fail_start(process):
        assert os.environ["PYTHONWARNINGS"] == "ignore"
        raise RuntimeError("start failed")

    with mock.patch.object(_utils._spawn_ctx.Process, "start", fail_start):
        with pytest.raises(RuntimeError, match="start failed"):
            process.start()

    assert os.environ["PYTHONWARNINGS"] == "error::DeprecationWarning"


def test_backend_contexts_restore_after_error_and_do_not_cross_threads():
    thread_values = []

    with pytest.raises(RuntimeError, match="context failure"):
        with service_backend("ray"), transport_backend("distributed"):
            thread = threading.Thread(
                target=lambda: thread_values.append(
                    (_get_service_backend(), _get_transport_backend())
                )
            )
            thread.start()
            thread.join()
            raise RuntimeError("context failure")

    assert thread_values == [(None, None)]
    assert _get_service_backend() is None
    assert _get_transport_backend() is None


def test_backend_contexts_are_isolated_between_async_tasks():
    async def read_in_context(backend):
        with service_backend(backend):
            await asyncio.sleep(0)
            return _get_service_backend()

    async def gather_values():
        return await asyncio.gather(read_in_context("ray"), read_in_context("process"))

    assert asyncio.run(gather_values()) == ["ray", "process"]
    assert _get_service_backend() is None


def test_explicit_backend_values_override_context():
    with service_backend("ray"), transport_backend("distributed"):
        replay = ReplayBuffer(service_backend="direct", transport="auto")
    try:
        assert replay.service_backend == "direct"
    finally:
        replay.shutdown()


def test_context_selected_backend_errors_report_the_context():
    with service_backend("process"):
        with pytest.raises(
            ValueError, match="enclosing torchrl.service_backend context"
        ):
            ReplayBuffer()

    with transport_backend("distributed"):
        with pytest.raises(
            ValueError, match="enclosing torchrl.transport_backend context"
        ):
            ReplayBuffer()


@pytest.mark.parametrize(
    "buffer_cls", [PrioritizedReplayBuffer, TensorDictPrioritizedReplayBuffer]
)
def test_transport_default_is_not_injected_into_constructors(buffer_cls):
    # Regression test: the service metaclass used to inject transport="auto"
    # into every construction, breaking subclasses whose __init__ did not
    # accept the keyword (e.g. PrioritizedReplayBuffer(alpha=..., beta=...)).
    replay = buffer_cls(alpha=1.1, beta=1.1)
    try:
        assert replay.service_backend == "direct"
    finally:
        replay.shutdown()


@pytest.mark.parametrize(
    "buffer_cls", [PrioritizedReplayBuffer, TensorDictPrioritizedReplayBuffer]
)
def test_prioritized_buffers_accept_transport_kwargs(buffer_cls):
    replay = buffer_cls(alpha=1.1, beta=1.1, transport="auto")
    try:
        assert replay.service_backend == "direct"
    finally:
        replay.shutdown()

    with transport_backend("distributed"):
        with pytest.raises(
            ValueError, match="enclosing torchrl.transport_backend context"
        ):
            buffer_cls(alpha=1.1, beta=1.1)


def _clear_gym_implement_for_state():
    """Clear all gym/gymnasium-related state from implement_for caches.

    This is necessary for test isolation when mocking gym/gymnasium modules.
    Clears _cache_modules, _implementations, and resets DEFAULT_GYM, then
    re-resolves the correct implementations based on the real installed backend.
    Does NOT clear _lazy_impl since it contains all registered implementations
    from import time.
    """
    # Reset the global DEFAULT_GYM to force re-initialization
    _gym_lib.DEFAULT_GYM = None

    # Clear module cache to force re-import
    implement_for._cache_modules.pop("gym", None)
    implement_for._cache_modules.pop("gymnasium", None)

    # Clear implementations to force re-evaluation of which implementation wins
    keys_to_remove = [
        k
        for k in implement_for._implementations
        if "gym" in k.lower() or "gymnasium" in k.lower()
    ]
    for k in keys_to_remove:
        implement_for._implementations.pop(k, None)

    # Re-resolve gym-related module-level functions from _lazy_impl.
    # set_gym_backend().module_set() may have replaced module-level functions
    # (like _set_gym_environments, _set_gym_args) with implementations for a
    # mocked backend. We must re-dispatch via _lazy_impl so that implement_for
    # re-evaluates the real installed gym version and calls module_set() with
    # the correct implementation.
    for func_name in list(implement_for._lazy_impl.keys()):
        if "gym" in func_name.lower():
            for local_call in implement_for._lazy_impl[func_name]:
                local_call()


@pytest.mark.parametrize("value", ["True", "1", "true"])
def test_get_binary_env_var_positive(value):
    try:
        key = "SOME_ENVIRONMENT_VARIABLE_UNLIKELY_TO_BE_IN_ENVIRONMENT"

        assert key not in os.environ

        os.environ[key] = value
        assert get_binary_env_var(key)

    finally:
        if key in os.environ:
            del os.environ[key]


@pytest.mark.parametrize("value", ["False", "0", "false"])
def test_get_binary_env_var_negative(value):
    try:
        key = "SOME_ENVIRONMENT_VARIABLE_UNLIKELY_TO_BE_IN_ENVIRONMENT"

        assert key not in os.environ

        os.environ[key] = "True"
        assert get_binary_env_var(key)
        os.environ[key] = value
        assert not get_binary_env_var(key)

    finally:
        if key in os.environ:
            del os.environ[key]


def test_get_binary_env_var_missing():
    try:
        key = "SOME_ENVIRONMENT_VARIABLE_UNLIKELY_TO_BE_IN_ENVIRONMENT"

        assert key not in os.environ
        assert not get_binary_env_var(key)

    finally:
        if key in os.environ:
            del os.environ[key]


def test_get_binary_env_var_wrong_value():
    try:
        key = "SOME_ENVIRONMENT_VARIABLE_UNLIKELY_TO_BE_IN_ENVIRONMENT"

        assert key not in os.environ
        os.environ[key] = "smthwrong"
        with pytest.raises(ValueError):
            get_binary_env_var(key)

    finally:
        if key in os.environ:
            del os.environ[key]


def uncallable(f):
    class UncallableObject:
        def __init__(self, other):
            for k, v in other.__dict__.items():
                if k not in ("__call__", "__dict__", "__weakref__"):
                    setattr(self, k, v)

    g = UncallableObject(f)
    return g


class implement_for_test_functions:
    """
    Groups functions that are used in tests for `implement_for` decorator.
    """

    @staticmethod
    @implement_for(lambda: import_module("torchrl.testing.utils"), "0.3")
    def select_correct_version():
        """To test from+ range and that this function is not selected as the implementation."""
        return "0.3+V1"

    @staticmethod
    @implement_for("torchrl.testing.utils", "0.3")
    def select_correct_version():  # noqa: F811
        """To test that this function is selected as the implementation (last implementation)."""
        return "0.3+"

    @staticmethod
    @implement_for(lambda: import_module("torchrl.testing.utils"), "0.2", "0.3")
    def select_correct_version():  # noqa: F811
        """To test that right bound is not included."""
        return "0.2-0.3"

    @staticmethod
    @implement_for("torchrl.testing.utils", "0.1", "0.2")
    def select_correct_version():  # noqa: F811
        """To test that function with missing from-to range is ignored."""
        return "0.1-0.2"

    @staticmethod
    @implement_for("missing_module")
    def missing_module():
        """To test that calling decorated function with missing module raises an exception."""
        return "missing"

    @staticmethod
    @implement_for("torchrl.testing.utils", None, "0.3")
    def missing_version():
        return "0-0.3"

    @staticmethod
    @implement_for("torchrl.testing.utils", "0.4")
    def missing_version():  # noqa: F811
        return "0.4+"


def test_implement_for():
    assert implement_for_test_functions.select_correct_version() == "0.3+"


def test_implement_for_missing_module():
    msg = r"Supported version of 'test_utils.implement_for_test_functions.missing_module' has not been found."
    with pytest.raises(ModuleNotFoundError, match=msg):
        implement_for_test_functions.missing_module()


def test_implement_for_missing_version():
    msg = r"Supported version of 'test_utils.implement_for_test_functions.missing_version' has not been found."
    with pytest.raises(ModuleNotFoundError, match=msg):
        implement_for_test_functions.missing_version()


def test_implement_for_reset():
    assert implement_for_test_functions.select_correct_version() == "0.3+"
    _impl = copy(implement_for._implementations)
    name = implement_for.get_func_name(
        implement_for_test_functions.select_correct_version
    )
    for setter in implement_for._setters:
        if implement_for.get_func_name(setter.fn) == name and setter.fn() != "0.3+":
            setter.module_set()
    assert implement_for_test_functions.select_correct_version() != "0.3+"
    implement_for.reset(_impl)
    assert implement_for_test_functions.select_correct_version() == "0.3+"


@pytest.mark.parametrize(
    "version, from_version, to_version, expected_check",
    [
        ("0.21.0", "0.21.0", None, True),
        ("0.21.0", None, "0.21.0", False),
        ("0.9.0", "0.11.0", "0.21.0", False),
        ("0.9.0", "0.1.0", "0.21.0", True),
        ("0.19.99", "0.19.9", "0.21.0", True),
        ("0.19.99", None, "0.19.0", False),
        ("0.99.0", "0.21.0", None, True),
        ("0.99.0", None, "0.21.0", False),
    ],
)
def test_implement_for_check_versions(
    version, from_version, to_version, expected_check
):
    assert (
        implement_for.check_version(version, from_version, to_version) == expected_check
    )


def test_import_warns_on_deprecated_torch(tmp_path):
    script = tmp_path / "spawn_worker.py"
    script.write_text(
        "import multiprocessing\n"
        "import torchrl\n"
        "if __name__ == '__main__':\n"
        "    worker = multiprocessing.get_context('spawn').Process(target=print)\n"
        "    worker.start()\n"
        "    worker.join()\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONWARNINGS"}
    env["RL_WARNINGS"] = "1"
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    warnings_emitted = result.stderr.count("TorchRL support for torch<2.13")
    assert warnings_emitted == int(TORCH_VERSION < version.parse("2.13"))


@pytest.mark.isolate
@pytest.mark.parametrize(
    "gymnasium_version, expected_from_version_gymnasium, expected_to_version_gymnasium",
    [
        ("0.27.0", None, "1.0.0"),
        ("0.27.2", None, "1.0.0"),
        # ("1.0.1", "1.0.0", None),
    ],
)
@pytest.mark.parametrize(
    "gym_version, expected_from_version_gym, expected_to_version_gym",
    [
        ("0.21.0", "0.21.0", None),
        ("0.22.0", "0.21.0", None),
        ("0.99.0", "0.21.0", None),
        ("0.9.0", None, "0.21.0"),
        ("0.20.0", None, "0.21.0"),
        ("0.19.99", None, "0.21.0"),
    ],
)
def test_set_gym_environments(
    gym_version,
    expected_from_version_gym,
    expected_to_version_gym,
    gymnasium_version,
    expected_from_version_gymnasium,
    expected_to_version_gymnasium,
):
    # Save original modules to restore after the test
    original_gym = sys.modules.get("gym")
    original_gymnasium = sys.modules.get("gymnasium")

    try:
        # mock gym and gymnasium imports
        mock_gym = uncallable(mock.MagicMock())
        mock_gym.__version__ = gym_version
        mock_gym.__name__ = "gym"
        sys.modules["gym"] = mock_gym

        mock_gymnasium = uncallable(mock.MagicMock())
        mock_gymnasium.__version__ = gymnasium_version
        mock_gymnasium.__name__ = "gymnasium"
        sys.modules["gymnasium"] = mock_gymnasium

        import gym
        import gymnasium

        # look for the right function that should be called according to gym versions (and same for gymnasium)
        expected_fn_gymnasium = None
        expected_fn_gym = None
        for impfor in implement_for._setters:
            if impfor.fn.__name__ == "_set_gym_environments":
                if (impfor.module_name, impfor.from_version, impfor.to_version) == (
                    "gym",
                    expected_from_version_gym,
                    expected_to_version_gym,
                ):
                    expected_fn_gym = impfor.fn
                elif (impfor.module_name, impfor.from_version, impfor.to_version) == (
                    "gymnasium",
                    expected_from_version_gymnasium,
                    expected_to_version_gymnasium,
                ):
                    expected_fn_gymnasium = impfor.fn
                if expected_fn_gym is not None and expected_fn_gymnasium is not None:
                    break

        with set_gym_backend(gymnasium):
            assert (
                _gym_helpers._set_gym_environments is expected_fn_gymnasium
            ), expected_fn_gym

        with set_gym_backend(gym):
            assert (
                _gym_helpers._set_gym_environments is expected_fn_gym
            ), expected_fn_gymnasium

        with set_gym_backend(gymnasium):
            assert (
                _gym_helpers._set_gym_environments is expected_fn_gymnasium
            ), expected_fn_gym

    finally:
        # Restore original modules to avoid polluting other tests
        if original_gym is not None:
            sys.modules["gym"] = original_gym
        else:
            sys.modules.pop("gym", None)
        if original_gymnasium is not None:
            sys.modules["gymnasium"] = original_gymnasium
        else:
            sys.modules.pop("gymnasium", None)
        _clear_gym_implement_for_state()


@pytest.mark.isolate
def test_set_gym_environments_no_version_gymnasium_found():
    # Save original module to restore after the test
    original_gymnasium = sys.modules.get("gymnasium")

    try:
        gymnasium_version = "0.26.0"
        gymnasium_name = "gymnasium"
        mock_gymnasium = uncallable(mock.MagicMock())
        mock_gymnasium.__version__ = gymnasium_version
        mock_gymnasium.__name__ = gymnasium_name
        sys.modules["gymnasium"] = mock_gymnasium

        import gymnasium

        assert gymnasium.__version__ == "0.26.0"

        # this version of gymnasium does not exist in implement_for
        # therefore, set_gym_backend will not set anything and raise an ImportError.
        msg = f"could not set anything related to gym backend {gymnasium_name} with version={gymnasium_version}."
        with pytest.raises(ImportError, match=msg):
            with set_gym_backend(gymnasium):
                _gym_helpers._set_gym_environments()

    finally:
        # Restore original module to avoid polluting other tests
        if original_gymnasium is not None:
            sys.modules["gymnasium"] = original_gymnasium
        else:
            sys.modules.pop("gymnasium", None)
        _clear_gym_implement_for_state()


@pytest.mark.isolate
def test_set_gym_backend_types():
    # Save original module to restore after the test
    original_gym = sys.modules.get("gym")

    try:
        mock_gym = uncallable(mock.MagicMock())
        gym_version = "0.26.0"
        mock_gym.__version__ = gym_version
        mock_gym.__name__ = "gym"
        sys.modules["gym"] = mock_gym

        import gym

        assert not callable(gym)

        with set_gym_backend("gym"):
            assert gym_backend() == gym
        with set_gym_backend(lambda: gym):
            assert gym_backend() == gym
        with set_gym_backend(gym):
            assert gym_backend() == gym

    finally:
        # Restore original module to avoid polluting other tests
        if original_gym is not None:
            sys.modules["gym"] = original_gym
        else:
            sys.modules.pop("gym", None)
        _clear_gym_implement_for_state()


# we check that the order where these funs are defined won't affect which is called
@implement_for("torch", "1.0", "1.8")
def torch_foo():
    return 0


@implement_for("torch", "1.8", None)
def torch_foo():  # noqa: F811
    return 1


@implement_for("torch", None, "1.0")
def torch_foo():  # noqa: F811
    return 1


@pytest.mark.isolate
def test_set_gym_nested():
    # Save original modules to restore after the test
    original_gym = sys.modules.get("gym")
    original_gymnasium = sys.modules.get("gymnasium")

    try:
        mock_gym = uncallable(mock.MagicMock())
        mock_gym.__version__ = "0.21.0"
        mock_gym.__name__ = "gym"
        sys.modules["gym"] = mock_gym

        mock_gymnasium = uncallable(mock.MagicMock())
        mock_gymnasium.__version__ = "0.28.0"
        mock_gymnasium.__name__ = "gymnasium"
        sys.modules["gymnasium"] = mock_gymnasium

        import gym
        import gymnasium

        assert torch_foo() == 1

        class MockGym:
            _is_batched = False

        with set_gym_backend(gym):
            GymWrapper._output_transform(
                MockGym, (1, 2, True, {})
            )  # would break with gymnasium
            assert torch_foo() == 1
            with set_gym_backend(gymnasium):
                GymWrapper._output_transform(
                    MockGym, (1, 2, True, True, {})
                )  # would break with gym
                assert torch_foo() == 1
            GymWrapper._output_transform(
                MockGym, (1, 2, True, {})
            )  # would break with gymnasium
        with set_gym_backend("gym"):
            GymWrapper._output_transform(
                MockGym, (1, 2, True, {})
            )  # would break with gymnasium
            assert torch_foo() == 1
            with set_gym_backend("gymnasium"):
                GymWrapper._output_transform(
                    MockGym, (1, 2, True, True, {})
                )  # would break with gym
                assert torch_foo() == 1
            GymWrapper._output_transform(
                MockGym, (1, 2, True, {})
            )  # would break with gymnasium

    finally:
        # Restore original modules to avoid polluting other tests
        if original_gym is not None:
            sys.modules["gym"] = original_gym
        else:
            sys.modules.pop("gym", None)
        if original_gymnasium is not None:
            sys.modules["gymnasium"] = original_gymnasium
        else:
            sys.modules.pop("gymnasium", None)
        _clear_gym_implement_for_state()


@pytest.mark.parametrize("device", get_default_devices())
def test_rng_decorator(device):
    with torch.device(device):
        torch.manual_seed(10)
        s0a = torch.randn(3)
        with _rng_decorator(0):
            torch.randn(3)
        s0b = torch.randn(3)
        torch.manual_seed(10)
        s1a = torch.randn(3)
        s1b = torch.randn(3)
        torch.testing.assert_close(s0a, s1a)
        torch.testing.assert_close(s0b, s1b)


def add_one(x):
    return x + 1


@pytest.mark.skipif(
    TORCH_VERSION < version.parse("2.5.0"), reason="requires Torch >= 2.5.0"
)
@pytest.mark.parametrize("in_dim, out_dim", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_vmap_in_out_dims(in_dim, out_dim):
    # Create a tensor with batch dimension
    x = torch.arange(10).reshape(2, 5)
    # Move the input dimension to match in_dim
    x_moved = torch.moveaxis(x, 0, in_dim)
    # Using vmap with specified in_dim and out_dim
    vmapped_add_one = torch.vmap(add_one, in_dims=in_dim, out_dims=out_dim)
    actual_result = vmapped_add_one(x_moved)
    pseudo_vmapped_add_one = _pseudo_vmap(add_one, in_dims=in_dim, out_dims=out_dim)
    pseudo_actual_result = pseudo_vmapped_add_one(x_moved)

    # Expected result by applying add_one on each element of the batch separately
    expected_result = x + 1
    # Move the output dimension to match the expected result
    if out_dim == 1:
        actual_result = torch.moveaxis(actual_result, out_dim, 0)
        pseudo_actual_result = torch.moveaxis(pseudo_actual_result, out_dim, 0)
    # Assert the results are as expected
    assert torch.allclose(actual_result, expected_result)
    assert torch.allclose(pseudo_actual_result, expected_result)


class TestProfilingDecorator:
    """Tests for the TORCHRL_PROFILING-gated profiling decorator."""

    def test_decorator_is_identity_when_unarmed(self, monkeypatch):
        # Force the decorator's import-time gate to "off" regardless of how the
        # test process was launched, so we can assert the zero-overhead branch.
        monkeypatch.setattr(_utils, "_PROFILING_ALLOWED", False)

        def fn(x):
            return x + 1

        decorated = _utils._maybe_record_function_decorator("test")(fn)
        assert decorated is fn  # truly identity, no closure

    def test_decorator_wraps_when_armed(self, monkeypatch):
        monkeypatch.setattr(_utils, "_PROFILING_ALLOWED", True)
        monkeypatch.setattr(_utils, "_PROFILING_ENABLED", True)

        def fn(x):
            return x + 1

        decorated = _utils._maybe_record_function_decorator("test")(fn)
        assert decorated is not fn
        assert decorated.__wrapped__ is fn  # functools.wraps preserves
        assert decorated(5) == 6

    def test_set_profiling_enabled_warns_when_unarmed(self, monkeypatch):
        monkeypatch.setattr(_utils, "_PROFILING_ALLOWED", False)
        monkeypatch.setattr(_utils, "_PROFILING_ENABLED", False)

        with pytest.warns(UserWarning, match="TORCHRL_PROFILING=1 was"):
            _utils.set_profiling_enabled(True)
        # Must remain off — the warning is a no-op gate, not a soft enable.
        assert _utils._PROFILING_ENABLED is False

    def test_set_profiling_enabled_toggles_when_armed(self, monkeypatch):
        monkeypatch.setattr(_utils, "_PROFILING_ALLOWED", True)
        monkeypatch.setattr(_utils, "_PROFILING_ENABLED", True)

        _utils.set_profiling_enabled(False)
        assert _utils._PROFILING_ENABLED is False
        _utils.set_profiling_enabled(True)
        assert _utils._PROFILING_ENABLED is True

    def test_maybe_record_function_returns_nullcontext_when_disabled(self, monkeypatch):
        monkeypatch.setattr(_utils, "_PROFILING_ENABLED", False)
        ctx = _utils._maybe_record_function("test")
        assert ctx is _utils._NULL_CONTEXT

    def test_as_remote_propagates_torchrl_profiling(self, monkeypatch):
        # Mock the ray module so we can capture what `ray.remote` was called with.
        ray_mock = mock.MagicMock()
        captured = {}

        def fake_remote(**kwargs):
            captured.update(kwargs)
            return lambda cls: cls

        ray_mock.remote = fake_remote
        monkeypatch.setitem(sys.modules, "ray", ray_mock)
        monkeypatch.setenv("TORCHRL_PROFILING", "1")

        class Dummy:
            pass

        as_remote.__func__(Dummy, remote_config={"num_cpus": 1})
        env_vars = captured["runtime_env"]["env_vars"]
        assert env_vars["TORCHRL_PROFILING"] == "1"
        assert captured["num_cpus"] == 1

    def test_as_remote_no_op_when_torchrl_profiling_unset(self, monkeypatch):
        ray_mock = mock.MagicMock()
        captured = {}

        def fake_remote(**kwargs):
            captured.update(kwargs)
            return lambda cls: cls

        ray_mock.remote = fake_remote
        monkeypatch.setitem(sys.modules, "ray", ray_mock)
        monkeypatch.delenv("TORCHRL_PROFILING", raising=False)

        class Dummy:
            pass

        as_remote.__func__(Dummy, remote_config={"num_cpus": 1})
        assert "runtime_env" not in captured


class TestCudaMemoryHelpers:
    EXPECTED_KEYS = {
        "allocated_gb",
        "reserved_gb",
        "max_allocated_gb",
        "max_reserved_gb",
    }

    def test_stats_keys_and_types(self):
        stats = cuda_memory_stats()
        assert set(stats) == self.EXPECTED_KEYS
        for key, value in stats.items():
            assert isinstance(value, float), key
            assert value >= 0.0, key

    def test_stats_zero_on_cpu_device(self):
        stats = cuda_memory_stats("cpu")
        assert stats == {key: 0.0 for key in self.EXPECTED_KEYS}

    def test_reset_peak_safe_without_cuda_target(self):
        reset_cuda_peak_stats("cpu")
        reset_cuda_peak_stats()

    def test_int_device_is_normalized_as_cuda_ordinal(self, monkeypatch):
        calls = []

        def record_call(device):
            calls.append(device)
            return _utils._GB

        monkeypatch.setattr(_utils.torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(_utils.torch.cuda, "memory_allocated", record_call)
        monkeypatch.setattr(_utils.torch.cuda, "memory_reserved", record_call)
        monkeypatch.setattr(_utils.torch.cuda, "max_memory_allocated", record_call)
        monkeypatch.setattr(_utils.torch.cuda, "max_memory_reserved", record_call)

        stats = cuda_memory_stats(0)

        assert stats == {key: 1.0 for key in self.EXPECTED_KEYS}
        assert calls == [torch.device("cuda", 0)] * 4

    def test_reset_peak_accepts_int_device(self, monkeypatch):
        calls = []
        monkeypatch.setattr(_utils.torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(_utils.torch.cuda, "reset_peak_memory_stats", calls.append)

        reset_cuda_peak_stats(1)

        assert calls == [torch.device("cuda", 1)]

    def test_profile_populates_stats_attribute(self):
        with cuda_memory_profile("unit-test", log=False) as prof:
            pass
        assert set(prof.stats) == self.EXPECTED_KEYS
        assert prof.label == "unit-test"

    def test_profile_decorator_clone(self):
        @cuda_memory_profile("decorated", log=False)
        def f(x):
            return x + 1

        assert f(1) == 2

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_stats_reflect_allocation(self):
        device = torch.device("cuda", torch.cuda.current_device())
        reset_cuda_peak_stats(device)
        before = cuda_memory_stats(device)["allocated_gb"]
        x = torch.empty(1024 * 1024, dtype=torch.float32, device=device)
        after = cuda_memory_stats(device)["allocated_gb"]
        assert after > before
        del x

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_profile_resets_peaks(self):
        device = torch.device("cuda", torch.cuda.current_device())
        big = torch.empty(2_000_000, dtype=torch.float32, device=device)
        del big
        # Outside the manager, prior max_allocated still reflects the big alloc.
        baseline_max = cuda_memory_stats(device)["max_allocated_gb"]
        with cuda_memory_profile("scoped", device=device, log=False) as prof:
            small = torch.empty(1024, dtype=torch.float32, device=device)
            del small
        assert prof.stats["max_allocated_gb"] <= baseline_max


class TestTimeitMark:
    """Tests for the ``timeit.mark_start`` / ``mark_end`` non-context-manager API."""

    def setup_method(self):
        _utils.timeit._REG.clear()
        _utils.timeit._MARKS.clear()

    def test_mark_start_end_records_into_reg(self):
        _utils.timeit.mark_start("alpha")
        _utils.timeit.mark_end("alpha")
        assert "alpha" in _utils.timeit._REG
        avg, total, count = _utils.timeit._REG["alpha"]
        assert count == 1
        assert total >= 0.0
        assert avg == total

    def test_mark_end_pops_outstanding_mark(self):
        _utils.timeit.mark_start("beta")
        assert "beta" in _utils.timeit._MARKS
        _utils.timeit.mark_end("beta")
        assert "beta" not in _utils.timeit._MARKS

    def test_context_manager_still_records(self):
        with _utils.timeit("delta"):
            pass
        assert "delta" in _utils.timeit._REG


@pytest.mark.parametrize("cuda_available", [False, True])
def test_timeit_cuda_sync_boundaries(monkeypatch, cuda_available):
    events = mock.Mock()
    events.perf_counter.side_effect = [1.0, 3.0]
    monkeypatch.setattr(_utils.time, "perf_counter", events.perf_counter)
    monkeypatch.setattr(
        torch.cuda, "is_available", mock.Mock(return_value=cuda_available)
    )
    monkeypatch.setattr(torch.cuda, "synchronize", events.synchronize)
    _utils.timeit._REG.pop("cuda_sync", None)

    with _utils.timeit("cuda_sync", sync=True):
        pass

    if cuda_available:
        assert events.mock_calls == [
            mock.call.synchronize(),
            mock.call.perf_counter(),
            mock.call.synchronize(),
            mock.call.perf_counter(),
        ]
    else:
        assert events.mock_calls == [
            mock.call.perf_counter(),
            mock.call.perf_counter(),
        ]
    assert _utils.timeit._REG["cuda_sync"] == [2.0, 2.0, 1]


def test_timeit_measures_intervals_below_wall_clock_resolution(monkeypatch):
    """Intervals shorter than the wall clock's tick still measure as positive.

    On Windows with Python 3.10, ``time.time()`` advances in steps of about
    15.6 ms, so a 2 ms interval read from it measures as zero. A wall clock
    that never advances models that resolution.
    """
    monkeypatch.setattr(_utils.time, "time", lambda: 1_000_000.0)
    _utils.timeit._REG.pop("short_interval", None)
    _utils.timeit._MARKS.pop("short_mark", None)

    timer = _utils.timeit("short_interval").start()
    time.sleep(0.002)
    elapsed = timer.elapsed()
    with _utils.timeit("short_interval"):
        time.sleep(0.002)
    _utils.timeit.mark_start("short_mark")
    time.sleep(0.002)
    _utils.timeit.mark_end("short_mark")

    assert elapsed >= 0.001
    assert _utils.timeit._REG["short_interval"][1] >= 0.001
    assert _utils.timeit._REG["short_mark"][1] >= 0.001


def test_make_ordinal_device_tpu(monkeypatch):
    """Unindexed TPU devices resolve via torch.accelerator.current_device_index()."""
    real_device = torch.device

    class _FakeTpuDevice:
        def __init__(self, index=None):
            self.type = "tpu"
            self.index = index

        def __eq__(self, other):
            return (
                getattr(other, "type", None) == self.type
                and getattr(other, "index", None) == self.index
            )

    def _fake_device(dev, index=None):
        if isinstance(dev, _FakeTpuDevice):
            return dev if index is None else _FakeTpuDevice(index)
        if dev == "tpu":
            return _FakeTpuDevice(index)
        return real_device(dev) if index is None else real_device(dev, index)

    monkeypatch.setattr(torch, "device", _fake_device)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 1)

    assert _utils._make_ordinal_device("tpu") == _FakeTpuDevice(1)
    assert _utils._make_ordinal_device(_FakeTpuDevice(2)) == _FakeTpuDevice(2)
    assert _utils._make_ordinal_device("cpu") == real_device("cpu")


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
