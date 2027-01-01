# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import collections
import contextvars
import functools
import importlib.metadata
import inspect
import logging
import math
import os
import pickle
import sys
import threading
import time
import traceback
import warnings
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from functools import wraps
from textwrap import indent
from typing import Any, cast, TypeVar

import numpy as np
import torch
from packaging import version as _packaging_version

from pyvers import implement_for  # noqa: F401
from tensordict import unravel_key
from tensordict.utils import NestedKey
from torch import multiprocessing as mp, Tensor
from torch.autograd.profiler import record_function

from torchrl._comm.backends import (
    _contextual_backend_error,
    _get_service_backend,
    _get_transport_backend,
    _resolve_service_backend,
)

try:
    from torch.compiler import is_compiling
except ImportError:
    from torch._dynamo import is_compiling


def _get_default_mp_start_method() -> str:
    """Returns TorchRL's preferred multiprocessing start method.

    If the user has explicitly set a global start method via ``mp.set_start_method()``,
    that method is returned. Otherwise, defaults to ``"spawn"`` for improved safety
    across backends and to avoid known issues with ``fork`` in multi-threaded programs.
    """
    # Check if user has explicitly set a global start method
    try:
        current = mp.get_start_method(allow_none=True)
        if current is not None:
            return current
    except (TypeError, RuntimeError):
        pass
    return "spawn"


def _get_mp_ctx(start_method: str | None = None):
    """Return a multiprocessing context with TorchRL's preferred start method.

    This is intentionally context-based (instead of relying on global
    ``mp.set_start_method``) so that TorchRL components can consistently allocate
    primitives (Queue/Pipe/Lock/Process) with a matching context.
    """
    if start_method is None:
        start_method = _get_default_mp_start_method()
    try:
        return mp.get_context(start_method)
    except ValueError:
        # Best effort fallback if a start method isn't supported on this platform.
        return mp.get_context("spawn")


def _set_mp_start_method_if_unset(start_method: str | None = None) -> str | None:
    """Set the global start method only if it hasn't been set yet.

    Returns the (possibly pre-existing) start method, or ``None`` if it cannot be
    determined.
    """
    if start_method is None:
        start_method = _get_default_mp_start_method()

    current = None
    try:
        current = mp.get_start_method(allow_none=True)
    except TypeError:
        # Older python/torch wrappers may not accept allow_none.
        try:
            current = mp.get_start_method()
        except Exception:
            current = None
    except Exception:
        current = None

    if current is None:
        try:
            mp.set_start_method(start_method, force=False)
            current = start_method
        except Exception:
            # If another library already touched the context, we should not
            # override it here.
            pass
    return current


@implement_for("torch", None, "2.8")
def _mp_sharing_strategy_for_spawn() -> str | None:
    # On older torch stacks, pickling Process objects for "spawn" can end up
    # passing file descriptors for shared storages; using "file_system" reduces
    # FD passing and avoids spawn-time failures on some old Python versions.
    return "file_system"


@implement_for("torch", "2.8")
def _mp_sharing_strategy_for_spawn() -> str | None:  # noqa: F811
    return None


@implement_for("torch", None, "2.13")
def _warn_if_torch_deprecated() -> None:
    if mp.current_process().name != "MainProcess":
        return
    warnings.warn(
        f"TorchRL support for torch<2.13 (found torch {torch.__version__}) is "
        "deprecated and will be removed in v0.17. torch 2.11 and 2.12 remain "
        "supported until then for stacks that pin them, such as Isaac Lab 3.0. "
        "Upgrade to torch>=2.13 to silence this warning.",
        DeprecationWarning,
    )


@implement_for("torch", "2.13")
def _warn_if_torch_deprecated() -> None:  # noqa: F811
    return None


def _triton_version_at_least(minimum: str) -> bool:
    """Return whether the installed triton distribution is at least ``minimum``.

    The version is read from package metadata rather than by importing triton:
    importing triton is expensive and can fail at probe time on older or
    partial installs, and ``find_spec`` cannot report a version.
    """
    try:
        triton_version = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        return False
    return _packaging_version.parse(triton_version) >= _packaging_version.parse(minimum)


def strtobool(val: Any) -> bool:
    """Convert a string representation of truth to a boolean.

    True values are 'y', 'yes', 't', 'true', 'on', and '1'; false values are 'n', 'no', 'f', 'false', 'off', and '0'.
    Raises ValueError if 'val' is anything else.
    """
    val = val.lower()
    if val in ("y", "yes", "t", "true", "on", "1"):
        return True
    if val in ("n", "no", "f", "false", "off", "0"):
        return False
    raise ValueError(f"Invalid truth value {val!r}")


LOGGING_LEVEL = os.environ.get("RL_LOGGING_LEVEL", "INFO")
logger = logging.getLogger("torchrl")
logger.setLevel(LOGGING_LEVEL)
logger.propagate = False
# Clear existing handlers
while logger.hasHandlers():
    logger.removeHandler(logger.handlers[0])
stream_handlers = {
    "stdout": sys.stdout,
    "stderr": sys.stderr,
}
TORCHRL_CONSOLE_STREAM = os.getenv("TORCHRL_CONSOLE_STREAM")
stream_handler = stream_handlers.get(TORCHRL_CONSOLE_STREAM, sys.stdout)


# Create colored handler
class _CustomFormatter(logging.Formatter):
    def format(self, record):
        # Format the initial part in green
        green_format = "\033[92m%(asctime)s [%(name)s][%(levelname)s]\033[0m"
        # Format the message part
        message_format = "%(message)s"
        # End marker in green
        end_marker = "\033[92m [END]\033[0m"
        # Combine all parts
        formatted_message = logging.Formatter(
            green_format + indent(message_format, " " * 4) + end_marker
        ).format(record)

        return formatted_message


console_handler = logging.StreamHandler(stream=stream_handler)
console_handler.setFormatter(_CustomFormatter())
logger.addHandler(console_handler)

console_handler.setLevel(LOGGING_LEVEL)
logger.debug(f"Logging level: {logger.getEffectiveLevel()}")

VERBOSE = strtobool(os.environ.get("VERBOSE", str(logger.isEnabledFor(logging.DEBUG))))
_os_is_windows = sys.platform == "win32"
RL_WARNINGS = strtobool(os.environ.get("RL_WARNINGS", "1"))
if RL_WARNINGS:
    warnings.filterwarnings("once", category=DeprecationWarning, module="torchrl")

BATCHED_PIPE_TIMEOUT = float(os.environ.get("BATCHED_PIPE_TIMEOUT", "10000.0"))
WEIGHT_SYNC_TIMEOUT = float(os.environ.get("WEIGHT_SYNC_TIMEOUT", "60.0"))

_TORCH_DTYPES = (
    torch.bfloat16,
    torch.bool,
    torch.complex128,
    torch.complex32,
    torch.complex64,
    torch.float16,
    torch.float32,
    torch.float64,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.int8,
    torch.qint32,
    torch.qint8,
    torch.quint4x2,
    torch.quint8,
    torch.uint8,
)
if hasattr(torch, "uint16"):
    _TORCH_DTYPES = _TORCH_DTYPES + (torch.uint16,)
if hasattr(torch, "uint32"):
    _TORCH_DTYPES = _TORCH_DTYPES + (torch.uint32,)
if hasattr(torch, "uint64"):
    _TORCH_DTYPES = _TORCH_DTYPES + (torch.uint64,)
_STR_DTYPE_TO_DTYPE = {str(dtype): dtype for dtype in _TORCH_DTYPES}
_STRDTYPE2DTYPE = _STR_DTYPE_TO_DTYPE
_DTYPE_TO_STR_DTYPE = {
    dtype: str_dtype for str_dtype, dtype in _STR_DTYPE_TO_DTYPE.items()
}
_DTYPE2STRDTYPE = _STR_DTYPE_TO_DTYPE


class timeit:
    """A dirty but easy to use decorator for profiling code.

    Args:
        name (str): The name of the timer.
        sync (bool, optional): If ``True``, synchronize CUDA before taking each
            start and elapsed timestamp. This measures completed CUDA work rather
            than asynchronous launch time. This is a no-op when CUDA is unavailable.
            Defaults to ``False``.

    Examples:
        >>> from torchrl import timeit
        >>> @timeit("my_function")
        >>> def my_function():
            ...
        >>> my_function()
        >>> with timeit("my_other_function"):
        ...     my_other_function()
        >>> timeit.print()  # prints the state of the timer for each function

        The timer can also be queried mid-execution using the :meth:`elapsed` method:

        >>> with timeit("my_function") as timer:
        ...     # do some work
        ...     print(f"Elapsed so far: {timer.elapsed():.3f}s")
        ...     # do more work

        For long-running processes where a context manager isn't practical,
        use the :meth:`start` method:

        >>> timer = timeit("long_process").start()
        >>> for i in range(100):
        ...     # do work
        ...     print(f"Elapsed: {timer.elapsed():.3f}s")
    """

    _REG = {}
    _MARKS = {}

    def __init__(self, name: str, *, sync: bool = False):
        self.name = name
        self._sync = sync

    def __call__(self, fn: Callable) -> Callable:
        @wraps(fn)
        def decorated_fn(*args, **kwargs):
            with self:
                out = fn(*args, **kwargs)
                return out

        return decorated_fn

    def __enter__(self) -> timeit:
        if self._sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def start(self) -> timeit:
        """Starts the timer without using a context manager.

        This is useful when you need to track elapsed time over a long-running
        loop or process where a context manager isn't practical.

        Returns:
            timeit: Returns self for method chaining.

        Examples:
            >>> timer = timeit("my_long_process").start()
            >>> for i in range(100):
            ...     # do work
            ...     if i % 10 == 0:
            ...         print(f"Elapsed: {timer.elapsed():.3f}s")
        """
        if self._sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def elapsed(self) -> float:
        """Returns the elapsed time in seconds since the timer was started.

        This can be called during execution to query the current elapsed time.

        Returns:
            float: Elapsed time in seconds.

        Examples:
            >>> with timeit("my_function") as timer:
            ...     # do some work
            ...     print(f"Elapsed so far: {timer.elapsed():.3f}s")
            ...     # do more work
        """
        if self._sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter() - self.t0

    @classmethod
    def _record(cls, name: str, elapsed: float) -> None:
        val = cls._REG.setdefault(name, [0.0, 0.0, 0])

        count = val[2]
        N = count + 1
        val[0] = val[0] * (count / N) + elapsed / N
        val[1] += elapsed
        val[2] = N

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._record(self.name, self.elapsed())

    @classmethod
    def mark_start(cls, name: str) -> None:
        """Mark the start of a named timed event."""
        cls._MARKS[name] = time.perf_counter()

    @classmethod
    def mark_end(cls, name: str) -> None:
        """Mark the end of a named timed event and record its elapsed time."""
        cls._record(name, time.perf_counter() - cls._MARKS.pop(name))

    @staticmethod
    def print(prefix: str | None = None) -> str:  # noqa: T202
        """Prints the state of the timer.

        Args:
            prefix (str): The prefix to add to the keys. If `None`, no prefix is added.

        Returns:
            the string printed using the logger.
        """
        keys = list(timeit._REG)
        keys.sort()
        string = []
        for name in keys:
            strings = []
            if prefix:
                strings.append(prefix)
            strings.append(
                f"{name} took {timeit._REG[name][0] * 1000:4.4f} msec (total = {timeit._REG[name][1]: 4.4f} sec since last reset)."
            )
            string.append(" -- ".join(strings))
            logger.info(string[-1])
        return "\n".join(string)

    _printevery_count = 0

    @classmethod
    def printevery(
        cls,
        num_prints: int,
        total_count: int,
        *,
        prefix: str | None = None,
        erase: bool = False,
    ) -> None:
        """Prints the state of the timer at regular intervals.

        Args:
            num_prints (int): The number of times to print the state of the timer, given the total_count.
            total_count (int): The total number of times to print the state of the timer.
            prefix (str): The prefix to add to the keys. If `None`, no prefix is added.
            erase (bool): If True, erase the timer after printing. Default is `False`.

        """
        interval = max(1, total_count // num_prints)
        if cls._printevery_count % interval == 0:
            cls.print(prefix=prefix)
            if erase:
                cls.erase()
        cls._printevery_count += 1

    @classmethod
    def todict(
        cls, percall: bool = True, prefix: str | None = None
    ) -> dict[str, float]:
        """Convert the timer to a dictionary.

        Args:
            percall (bool): If True, return the average time per call.
            prefix (str): The prefix to add to the keys.
        """

        def _make_key(key):
            if prefix:
                return f"{prefix}/{key}"
            return key

        if percall:
            return {_make_key(key): val[0] for key, val in cls._REG.items()}
        return {_make_key(key): val[1] for key, val in cls._REG.items()}

    @staticmethod
    def erase():
        """Erase the timer.

        .. seealso:: :meth:`reset`
        """
        for k in timeit._REG:
            timeit._REG[k] = [0.0, 0.0, 0]

    @classmethod
    def reset(cls):
        """Reset the timer.

        .. seealso:: :meth:`erase`
        """
        cls.erase()


# Profiling instrumentation is gated by the TORCHRL_PROFILING env var, read
# once at import time. When unset, `_maybe_record_function_decorator` returns
# an identity decorator with zero per-call overhead, so instrumentation can be
# sprinkled across hot paths (collectors, envs, modules) without penalty in
# production. When set to "1", the instrumentation is armed and can still be
# toggled at runtime via :func:`set_profiling_enabled` for dynamic control
# during a session (e.g. enabling profiling only around a specific iteration).
_PROFILING_ALLOWED = os.environ.get("TORCHRL_PROFILING", "0") == "1"
_PROFILING_ENABLED = _PROFILING_ALLOWED

# Singleton nullcontext to avoid repeated object creation
_NULL_CONTEXT = nullcontext()


def set_profiling_enabled(enabled: bool) -> None:
    """Enable or disable detailed profiling instrumentation at runtime.

    Profiling must first be armed at import time by setting the
    ``TORCHRL_PROFILING=1`` environment variable before importing torchrl.
    When the env var is unset, decorators added via
    :func:`_maybe_record_function_decorator` are pure identity functions and
    cannot be toggled on after the fact — calling this with ``enabled=True``
    in that case emits a warning and is a no-op.

    Args:
        enabled: If True, enable profiling instrumentation.
    """
    global _PROFILING_ENABLED
    if enabled and not _PROFILING_ALLOWED:
        warnings.warn(
            "set_profiling_enabled(True) called but TORCHRL_PROFILING=1 was "
            "not set before importing torchrl. Decorated functions are pure "
            "identities and cannot be toggled on at runtime. Set the env var "
            "before import and retry.",
            stacklevel=2,
        )
        return
    _PROFILING_ENABLED = enabled


def _maybe_timeit(name):
    """Return timeit context if not compiling, nullcontext otherwise.

    torch.compiler.is_compiling() returns True when inside a compiled region,
    and timeit reads time.perf_counter(), which dynamo cannot trace.
    """
    if is_compiling():
        return _NULL_CONTEXT
    return timeit(name)


def _maybe_record_function(name):
    """Return record_function context if profiling enabled and not compiling.

    When profiling was not armed via ``TORCHRL_PROFILING=1`` at import, or was
    disabled at runtime via :func:`set_profiling_enabled`, returns a shared
    nullcontext with minimal overhead.
    """
    if not _PROFILING_ENABLED:
        return _NULL_CONTEXT
    if is_compiling():
        return _NULL_CONTEXT

    return record_function(name)


def _maybe_record_function_decorator(name: str) -> Callable[[Callable], Callable]:
    """Decorator form of :func:`_maybe_record_function`.

    Prefer this over sprinkling context managers in hot code paths: when
    ``TORCHRL_PROFILING=1`` is not set at import time, the returned decorator
    is a pure identity (``lambda f: f``) with zero per-call overhead. This
    makes it safe to decorate collectors, envs, and modules methods for a
    ready-to-ship profiler infrastructure.

    When the env var is set, the decorator wraps the function in a
    ``record_function`` context, gated by the runtime
    :func:`set_profiling_enabled` flag so the profiler timeline can be scoped
    to specific regions of interest.
    """
    if not _PROFILING_ALLOWED:
        return _identity_decorator

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapped(*args, **kwargs):
            if not _PROFILING_ENABLED:
                return fn(*args, **kwargs)
            with _maybe_record_function(name):
                return fn(*args, **kwargs)

        return wrapped

    return decorator


def _identity_decorator(fn: Callable) -> Callable:
    """Shared identity decorator used when profiling is not armed."""
    return fn


def _check_for_faulty_process(processes):
    terminate = False
    for i, p in enumerate(processes):
        if not p._closed and not p.is_alive():
            terminate = True
            failed = f"worker {i} (exit code {p.exitcode})"
            for _p in processes:
                _p: mp.Process
                if not _p._closed and _p.is_alive():
                    try:
                        _p.terminate()
                    except Exception:
                        _p.kill()
                    finally:
                        time.sleep(0.1)
                        _p.close()
            if terminate:
                break
    if terminate:
        raise RuntimeError(
            f"At least one process failed: {failed}. Check for more infos in the log."
        )


def seed_generator(seed):
    """A seed generator function.

    Given a seeding integer, generates a deterministic next seed to be used in a
    seeding sequence.

    Args:
        seed (int): initial seed.

    Returns: Next seed of the chain.

    """
    max_seed_val = (
        2**32 - 1
    )  # https://discuss.pytorch.org/t/what-is-the-max-seed-you-can-set-up/145688
    rng = np.random.default_rng(seed)
    seed = int.from_bytes(rng.bytes(8), "big")
    return seed % max_seed_val


class KeyDependentDefaultDict(collections.defaultdict):
    """A key-dependent default dict.

    Examples:
        >>> my_dict = KeyDependentDefaultDict(lambda key: "foo_" + key)
        >>> print(my_dict["bar"])
        foo_bar
    """

    def __init__(self, fun):
        self.fun = fun
        super().__init__()

    def __missing__(self, key):
        value = self.fun(key)
        self[key] = value
        return value


def prod(sequence):
    """General prod function, that generalised usage across math and np.

    Created for multiple python versions compatibility).

    """
    if hasattr(math, "prod"):
        return math.prod(sequence)
    else:
        return int(np.prod(sequence))


def get_binary_env_var(key):
    """Parses and returns the binary environment variable value.

    If not present in environment, it is considered `False`.

    Args:
        key (str): name of the environment variable.
    """
    val = os.environ.get(key, "False")
    if val in ("0", "False", "false"):
        val = False
    elif val in ("1", "True", "true"):
        val = True
    else:
        raise ValueError(
            f"Environment variable {key} should be in 'True', 'False', '0' or '1'. "
            f"Got {val} instead."
        )
    return val


class _Dynamic_CKPT_BACKEND:
    """Allows CKPT_BACKEND to be changed on-the-fly."""

    backends = ["torch", "torchsnapshot", "memmap"]

    def _get_backend(self):
        backend = os.environ.get("CKPT_BACKEND", "torch")
        if backend == "torchsnapshot":
            try:
                import torchsnapshot  # noqa: F401
            except ImportError as err:
                raise ImportError(
                    f"torchsnapshot not found, but the backend points to this library. "
                    f"Consider installing torchsnapshot or choose another backend (available backends: {self.backends})"
                ) from err
        return backend

    def __getattr__(self, item):
        return getattr(self._get_backend(), item)

    def __eq__(self, other):
        return self._get_backend() == other

    def __ne__(self, other):
        return self._get_backend() != other

    def __repr__(self):
        return self._get_backend()


_CKPT_BACKEND = _Dynamic_CKPT_BACKEND()


def accept_remote_rref_invocation(func):
    """Decorator that allows a method to be invoked remotely.

    Passes the `rpc.RRef` associated with the remote object construction as first argument in place of the object reference.

    """

    @wraps(func)
    def unpack_rref_and_invoke_function(self, *args, **kwargs):
        # windows does not know torch._C._distributed_rpc.PyRRef
        if not _os_is_windows and isinstance(self, torch._C._distributed_rpc.PyRRef):
            self = self.local_value()
        return func(self, *args, **kwargs)

    return unpack_rref_and_invoke_function


def accept_remote_rref_udf_invocation(decorated_class):
    """Class decorator that applies `accept_remote_rref_invocation` to all public methods."""
    # ignores private methods
    for name in dir(decorated_class):
        method = getattr(decorated_class, name, None)
        if method is None:
            continue
        if callable(method) and not name.startswith("_"):
            setattr(decorated_class, name, accept_remote_rref_invocation(method))
    return decorated_class


# We copy this from torch as older versions do not have it
# see torch.utils._contextlib

# Extra utilities for working with context managers that should have been
# in the standard library but are not

# Used for annotating the decorator usage of _DecoratorContextManager (e.g.,
# 'no_grad' and 'enable_grad').
# See https://mypy.readthedocs.io/en/latest/generics.html#declaring-decorators
FuncType = Callable[..., Any]
F = TypeVar("F", bound=FuncType)


def _wrap_generator(ctx_factory, func):
    """Wrap each generator invocation with the context manager factory.

    The input should be a function that returns a context manager,
    not a context manager itself, to handle one-shot context managers.
    """

    @functools.wraps(func)
    def generator_context(*args, **kwargs):
        gen = func(*args, **kwargs)

        # Generators are suspended and unsuspended at `yield`, hence we
        # make sure the grad mode is properly set every time the execution
        # flow returns into the wrapped generator and restored when it
        # returns through our `yield` to our caller (see PR #49017).
        try:
            # Issuing `None` to a generator fires it up
            with ctx_factory():
                response = gen.send(None)

            while True:
                try:
                    # Forward the response to our caller and get its next request
                    request = yield response

                except GeneratorExit:
                    # Inform the still active generator about its imminent closure
                    with ctx_factory():
                        gen.close()
                    raise

                except BaseException:
                    # Propagate the exception thrown at us by the caller
                    with ctx_factory():
                        response = gen.throw(*sys.exc_info())

                else:
                    # Pass the last request to the generator and get its response
                    with ctx_factory():
                        response = gen.send(request)

        # We let the exceptions raised above by the generator's `.throw` or
        # `.send` methods bubble up to our caller, except for StopIteration
        except StopIteration as e:
            # The generator informed us that it is done: take whatever its
            # returned value (if any) was and indicate that we're done too
            # by returning it (see docs for python's return-statement).
            return e.value

    return generator_context


def context_decorator(ctx, func):
    """Context decorator.

    Like contextlib.ContextDecorator, but:

    1. Is done by wrapping, rather than inheritance, so it works with context
       managers that are implemented from C and thus cannot easily inherit from
       Python classes
    2. Wraps generators in the intuitive way (c.f. https://bugs.python.org/issue37743)
    3. Errors out if you try to wrap a class, because it is ambiguous whether
       or not you intended to wrap only the constructor

    The input argument can either be a context manager (in which case it must
    be a multi-shot context manager that can be directly invoked multiple times)
    or a callable that produces a context manager.
    """
    if callable(ctx) and hasattr(ctx, "__enter__"):
        raise RuntimeError(
            f"Passed in {ctx} is both callable and also a valid context manager "
            "(has __enter__), making it ambiguous which interface to use.  If you "
            "intended to pass a context manager factory, rewrite your call as "
            "context_decorator(lambda: ctx()); if you intended to pass a context "
            "manager directly, rewrite your call as context_decorator(lambda: ctx)"
        )

    if not callable(ctx):

        def ctx_factory():
            return ctx

    else:
        ctx_factory = ctx

    if inspect.isclass(func):
        raise RuntimeError(
            "Cannot decorate classes; it is ambiguous whether only the "
            "constructor or all methods should have the context manager applied; "
            "additionally, decorating a class at definition-site will prevent "
            "use of the identifier as a conventional type.  "
            "To specify which methods to decorate, decorate each of them "
            "individually."
        )

    if inspect.isgeneratorfunction(func):
        return _wrap_generator(ctx_factory, func)

    @functools.wraps(func)
    def decorate_context(*args, **kwargs):
        with ctx_factory():
            return func(*args, **kwargs)

    return decorate_context


class _DecoratorContextManager:
    """Allow a context manager to be used as a decorator."""

    def __call__(self, orig_func: F) -> F:
        if inspect.isclass(orig_func):
            warnings.warn(
                "Decorating classes is deprecated and will be disabled in "
                "future versions. You should only decorate functions or methods. "
                "To preserve the current behavior of class decoration, you can "
                "directly decorate the `__init__` method and nothing else."
            )
            func = cast(F, lambda *args, **kwargs: orig_func(*args, **kwargs))
        else:
            func = orig_func

        return cast(F, context_decorator(self.clone, func))

    def __enter__(self) -> None:
        raise NotImplementedError

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        raise NotImplementedError

    def clone(self):
        # override this method if your children class takes __init__ parameters
        return self.__class__()


def get_trace():
    """A simple debugging util to spot where a function is being called."""
    traceback.print_stack()


_PROCESS_START_LOCK = threading.Lock()


@contextmanager
def _filter_warnings_during_spawn(process):
    """Filter warnings while a spawned interpreter imports its bootstrap modules.

    This extends the existing run-time suppression backwards to cover imports
    performed while the spawned interpreter bootstraps.
    """
    start_method = getattr(process, "_start_method", None)
    if start_method is None:
        start_method = mp.get_start_method()
    if start_method != "spawn":
        yield
        return

    with _PROCESS_START_LOCK:
        if not process.filter_warnings_subprocess:
            yield
            return
        previous = os.environ.get("PYTHONWARNINGS")
        os.environ["PYTHONWARNINGS"] = "ignore"
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("PYTHONWARNINGS", None)
            else:
                os.environ["PYTHONWARNINGS"] = previous


def _make_process_no_warn_cls(ctx=None):
    """Create a _ProcessNoWarn class that inherits from the appropriate Process class.

    When using multiprocessing contexts (e.g., fork or spawn), the Process class
    used must match the context to ensure synchronization primitives like locks
    work correctly. This factory function creates a _ProcessNoWarn class that
    inherits from the context's Process class.

    Args:
        ctx: A multiprocessing context (e.g., from mp.get_context('fork')).
            If None, uses the default mp.Process.

    Returns:
        A _ProcessNoWarn class that inherits from the appropriate Process base.

    .. note::
        For the "spawn" start method, this returns pre-defined module-level classes
        to ensure they can be pickled correctly.
    """
    if ctx is None:
        return _ProcessNoWarn

    start_method = ctx.get_start_method()
    if start_method == "fork":
        return _ProcessNoWarnFork
    elif start_method == "spawn":
        return _ProcessNoWarnSpawn
    elif start_method == "forkserver":
        return _ProcessNoWarnForkserver
    else:
        # For unknown start methods, fall back to default
        return _ProcessNoWarn


# Keep the old class name as a default for backwards compatibility
class _ProcessNoWarn(mp.Process):
    """A private Process class that shuts down warnings on the subprocess and controls the number of threads in the subprocess.

    .. note::
        When using multiprocessing contexts with synchronization primitives (locks, etc.),
        use :func:`_make_process_no_warn_cls` with the context to ensure compatibility.
    """

    @wraps(mp.Process.__init__)
    def __init__(self, *args, num_threads=None, _start_method=None, **kwargs):
        import torchrl

        self.filter_warnings_subprocess = torchrl.filter_warnings_subprocess
        self.num_threads = num_threads
        if _start_method is not None:
            self._start_method = _start_method
        super().__init__(*args, **kwargs)

    def run(self, *args, **kwargs):
        if self.num_threads is not None:
            torch.set_num_threads(self.num_threads)
        if self.filter_warnings_subprocess:
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return mp.Process.run(self, *args, **kwargs)
        return mp.Process.run(self, *args, **kwargs)

    def start(self):
        with _filter_warnings_during_spawn(self):
            return super().start()


# Pre-defined _ProcessNoWarn classes for different multiprocessing start methods.
# These must be defined at module level to be picklable with the "spawn" start method.
#
# We use a mixin pattern to avoid code duplication while still having
# distinct module-level classes that can be pickled.


class _ProcessNoWarnMixin:
    """Mixin class providing the common functionality for _ProcessNoWarn variants."""

    def _init_process_no_warn(self, num_threads=None, _start_method=None):
        import torchrl

        self.filter_warnings_subprocess = torchrl.filter_warnings_subprocess
        self.num_threads = num_threads
        if _start_method is not None:
            self._start_method = _start_method

    def run(self, *args, **kwargs):
        if self.num_threads is not None:
            torch.set_num_threads(self.num_threads)
        if self.filter_warnings_subprocess:
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return super().run(*args, **kwargs)
        return super().run(*args, **kwargs)

    def start(self):
        with _filter_warnings_during_spawn(self):
            return super().start()


# Spawn-specific class (for macOS default and Windows)
try:
    _spawn_ctx = mp.get_context("spawn")

    class _ProcessNoWarnSpawn(_ProcessNoWarnMixin, _spawn_ctx.Process):
        """_ProcessNoWarn for the 'spawn' multiprocessing context."""

        def __init__(self, *args, num_threads=None, _start_method=None, **kwargs):
            self._init_process_no_warn(num_threads, _start_method)
            super().__init__(*args, **kwargs)

except ValueError:
    _ProcessNoWarnSpawn = _ProcessNoWarn


# Fork-specific class (for Linux default, not available on Windows)
try:
    _fork_ctx = mp.get_context("fork")

    class _ProcessNoWarnFork(_ProcessNoWarnMixin, _fork_ctx.Process):
        """_ProcessNoWarn for the 'fork' multiprocessing context."""

        def __init__(self, *args, num_threads=None, _start_method=None, **kwargs):
            self._init_process_no_warn(num_threads, _start_method)
            super().__init__(*args, **kwargs)

except ValueError:
    _ProcessNoWarnFork = _ProcessNoWarn


# Forkserver-specific class (not available on Windows)
try:
    _forkserver_ctx = mp.get_context("forkserver")

    class _ProcessNoWarnForkserver(_ProcessNoWarnMixin, _forkserver_ctx.Process):
        """_ProcessNoWarn for the 'forkserver' multiprocessing context."""

        def __init__(self, *args, num_threads=None, _start_method=None, **kwargs):
            self._init_process_no_warn(num_threads, _start_method)
            super().__init__(*args, **kwargs)

except ValueError:
    _ProcessNoWarnForkserver = _ProcessNoWarn


def print_directory_tree(path, indent="", display_metadata=True):
    """Prints the directory tree starting from the specified path.

    Args:
        path (str): The path of the directory to print.
        indent (str): The current indentation level for formatting.
        display_metadata (bool): if ``True``, metadata of the dir will be
            displayed too.

    """
    if display_metadata:

        def get_directory_size(path="."):
            total_size = 0

            for dirpath, _, filenames in os.walk(path):
                for filename in filenames:
                    file_path = os.path.join(dirpath, filename)
                    total_size += os.path.getsize(file_path)

            return total_size

        def format_size(size):
            # Convert size to a human-readable format
            for unit in ["B", "KB", "MB", "GB", "TB"]:
                if size < 1024.0:
                    return f"{size:.2f} {unit}"
                size /= 1024.0

        total_size_bytes = get_directory_size(path)
        formatted_size = format_size(total_size_bytes)
        logger.info(f"Directory size: {formatted_size}")

    if os.path.isdir(path):
        logger.info(indent + os.path.basename(path) + "/")
        indent += "    "
        for item in os.listdir(path):
            print_directory_tree(
                os.path.join(path, item), indent=indent, display_metadata=False
            )
    else:
        logger.info(indent + os.path.basename(path))


# Canonical end-of-trajectory signal keys in TED (TorchRL Episode Data)
# format. A step can be marked as the last of its trajectory by any of these
# entries (typically read under the "next" sub-tensordict); "done" is the
# union of the other two, but datasets sometimes carry only a subset of the
# entries, so consumers detecting trajectory ends from flags should use the
# union of all three. Defined here (rather than in the replay-buffer layer)
# so that envs and collectors can share it without importing replay-buffer
# utilities; re-exported as torchrl.data.DEFAULT_DONE_KEYS, which is the
# public path. Documented in the "Trajectory boundaries" section of the docs.
DEFAULT_DONE_KEYS: tuple[NestedKey, ...] = ("done", "truncated", "terminated")


def _ends_with(key, match):
    if isinstance(key, str):
        return key == match
    return key[-1] == match


def _replace_last(key: NestedKey, new_ending: str) -> NestedKey:
    if isinstance(key, str):
        return new_ending
    else:
        return key[:-1] + (new_ending,)


def _append_last(key: NestedKey, new_suffix: str) -> NestedKey:
    key = unravel_key(key)
    if isinstance(key, str):
        return key + new_suffix
    else:
        return key[:-1] + (key[-1] + new_suffix,)


class _rng_decorator(_DecoratorContextManager):
    """Temporarily sets the seed and sets back the rng state when exiting."""

    def __init__(self, seed, device=None):
        self.seed = seed
        self.device = device
        self.has_cuda = torch.cuda.is_available()

    def __enter__(self):
        self._get_state()
        torch.manual_seed(self.seed)

    def _get_state(self):
        if self.has_cuda:
            if self.device is None:
                self._state = (torch.random.get_rng_state(), torch.cuda.get_rng_state())
            else:
                self._state = (
                    torch.random.get_rng_state(),
                    torch.cuda.get_rng_state(self.device),
                )

        else:
            self._state = torch.random.get_rng_state()

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.has_cuda:
            torch.random.set_rng_state(self._state[0])
            if self.device is not None:
                torch.cuda.set_rng_state(self._state[1], device=self.device)
            else:
                torch.cuda.set_rng_state(self._state[1])

        else:
            torch.random.set_rng_state(self._state)


def _can_be_pickled(obj):
    try:
        pickle.dumps(obj)
        return True
    except (pickle.PickleError, AttributeError, TypeError):
        return False


def _make_ordinal_device(device: torch.device):
    if device is None:
        return device
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", index=torch.cuda.current_device())
    if device.type == "mps" and device.index is None:
        return torch.device("mps", index=0)
    if device.type == "tpu" and device.index is None:
        return torch.device("tpu", index=torch.accelerator.current_device_index())
    return device


def get_available_device(return_str: bool = False) -> torch.device | str:
    """Return the available accelerator device, or CPU if none is found.

    Checks for accelerator availability in the following order: CUDA, NPU, MPS.
    Returns the first available accelerator, or CPU if none are present.

    .. note::
        PyTorch generally assumes a single accelerator type per system.
        Running with multiple accelerator types (e.g., both CUDA and NPU)
        is not officially supported. This function simply returns the first
        available accelerator it finds.

    Args:
        return_str: If ``True``, returns a string representation of the device
            instead of a :class:`~torch.device` object. Defaults to ``False``.

    Returns:
        The available accelerator device as a :class:`~torch.device` object,
        or as a string if ``return_str`` is ``True``. Falls back to CPU if
        no accelerator is available.

    Examples:
        >>> from torchrl._utils import get_available_device
        >>> device = get_available_device()
        >>> # Use with config fallback:
        >>> device = cfg.device or get_available_device()
    """
    if torch.cuda.is_available():
        device = "cuda:0"
    elif hasattr(torch, "npu") and torch.npu.is_available():
        device = "npu:0"
    elif torch.backends.mps.is_available():
        device = "mps:0"
    else:
        device = "cpu"
    if return_str:
        return device
    return torch.device(device)


class _ContextManager:
    def __init__(self):
        self._mode: Any | None = None
        self._lock = threading.Lock()

    def get_mode(self) -> Any | None:
        cm = self._lock if not is_compiling() else nullcontext()
        with cm:
            return self._mode

    def set_mode(self, type: Any | None) -> None:
        cm = self._lock if not is_compiling() else nullcontext()
        with cm:
            self._mode = type


def _standardize(
    input: Tensor,
    exclude_dims: tuple[int] = (),
    mean: Tensor | None = None,
    std: Tensor | None = None,
    eps: float | None = None,
):
    """Standardizes the input tensor with the possibility of excluding specific dims from the statistics.

    Useful when processing multi-agent data to keep the agent dimensions independent.

    Args:
        input (Tensor): the input tensor to be standardized.
        exclude_dims (Tuple[int]): dimensions to exclude from the statistics, can be negative. Default: ().
        mean (Tensor): a mean to be used for standardization. Must be of shape broadcastable to input. Default: None.
        std (Tensor): a standard deviation to be used for standardization. Must be of shape broadcastable to input. Default: None.
        eps (:obj:`float`): epsilon to be used for numerical stability. Default: float32 resolution.

    """
    if eps is None:
        if input.dtype.is_floating_point:
            eps = torch.finfo(torch.float).resolution
        else:
            eps = 1e-6

    len_exclude_dims = len(exclude_dims)
    if not len_exclude_dims:
        if mean is None:
            mean = input.mean()
        else:
            # Assume dtypes are compatible
            mean = torch.as_tensor(mean, device=input.device)
        if std is None:
            std = input.std()
        else:
            # Assume dtypes are compatible
            std = torch.as_tensor(std, device=input.device)
        return (input - mean) / std.clamp_min(eps)

    input_shape = input.shape
    exclude_dims = [
        d if d >= 0 else d + len(input_shape) for d in exclude_dims
    ]  # Make negative dims positive

    if len(set(exclude_dims)) != len_exclude_dims:
        raise ValueError("Exclude dims has repeating elements")
    if any(dim < 0 or dim >= len(input_shape) for dim in exclude_dims):
        raise ValueError(
            f"exclude_dims={exclude_dims} provided outside bounds for input of shape={input_shape}"
        )
    if len_exclude_dims == len(input_shape):
        warnings.warn(
            "_standardize called but all dims were excluded from the statistics, returning unprocessed input"
        )
        return input

    included_dims = tuple(d for d in range(len(input_shape)) if d not in exclude_dims)
    if mean is None:
        mean = torch.mean(input, keepdim=True, dim=included_dims)
    if std is None:
        std = torch.std(input, keepdim=True, dim=included_dims)
    return (input - mean) / std.clamp_min(eps)


@wraps(torch.compile)
def compile_with_warmup(*args, warmup: int = 1, **kwargs):
    """Compile a model with warm-up.

    This function wraps :func:`~torch.compile` to add a warm-up phase. During the warm-up phase,
    the original model is used. After the warm-up phase, the model is compiled using
    `torch.compile`.

    Args:
        *args: Arguments to be passed to `torch.compile`.
        warmup (int): Number of calls to the model before compiling it. Defaults to 1.
        **kwargs: Keyword arguments to be passed to `torch.compile`.

    Returns:
        A callable that wraps the original model. If no model is provided, returns a
        lambda function that takes a model as input and returns the wrapped model.

    Notes:
        If no model is provided, this function returns a lambda function that can be
        used to wrap a model later. This allows for delayed compilation of the model.

    Example:
        >>> model = torch.nn.Linear(5, 3)
        >>> compiled_model = compile_with_warmup(model, warmup=10)
        >>> # First 10 calls use the original model
        >>> # After 10 calls, the model is compiled and used
    """
    if len(args):
        model = args[0]
        args = ()
    else:
        model = kwargs.pop("model", None)
    if model is None:
        return lambda model: compile_with_warmup(model, warmup=warmup, **kwargs)
    else:
        count = -1
        compiled_model = model

        @wraps(model)
        def count_and_compile(*model_args, **model_kwargs):
            nonlocal count
            nonlocal compiled_model
            count += 1
            if count == warmup:
                compiled_model = torch.compile(model, *args, **kwargs)
            return compiled_model(*model_args, **model_kwargs)

        return count_and_compile


# auto unwrap control
_DEFAULT_AUTO_UNWRAP = True
_AUTO_UNWRAP = os.environ.get("AUTO_UNWRAP_TRANSFORMED_ENV")


class set_auto_unwrap_transformed_env(_DecoratorContextManager):
    """A context manager or decorator to control whether TransformedEnv should automatically unwrap nested TransformedEnv instances.

    Args:
        mode (bool): Whether to automatically unwrap nested :class:`~torchrl.envs.TransformedEnv`
            instances. If ``False``, :class:`~torchrl.envs.TransformedEnv` will not unwrap nested instances.
            Defaults to ``True``.

    .. note:: If this value is not set explicitly, nesting
        :class:`~torchrl.envs.TransformedEnv` instances emits an informational
        warning and uses ``auto_unwrap=True``.
        You can set the value of :func:`~torchrl.envs.auto_unwrap_transformed_env`
        through:

        - The ``AUTO_UNWRAP_TRANSFORMED_ENV`` environment variable;
        - By setting ``torchrl.set_auto_unwrap_transformed_env(val: bool).set()`` at the
          beginning of your script;
        - By using ``torchrl.set_auto_unwrap_transformed_env(val: bool)`` as a context
          manager or a decorator.

    .. seealso:: :class:`~torchrl.envs.TransformedEnv`

    Examples:
        >>> with set_auto_unwrap_transformed_env(False):
        ...     env = TransformedEnv(TransformedEnv(env))
        ...     assert not isinstance(env.base_env, TransformedEnv)
        >>> @set_auto_unwrap_transformed_env(False)
        ... def my_function():
        ...     env = TransformedEnv(TransformedEnv(env))
        ...     assert not isinstance(env.base_env, TransformedEnv)
        ...     return env

    """

    def __init__(self, mode: bool) -> None:
        super().__init__()
        self.mode = mode

    def clone(self) -> set_auto_unwrap_transformed_env:
        # override this method if your children class takes __init__ parameters
        return type(self)(self.mode)

    def __enter__(self) -> None:
        self.set()

    def set(self) -> None:
        global _AUTO_UNWRAP
        self._old_mode = _AUTO_UNWRAP
        _AUTO_UNWRAP = bool(self.mode)
        # we do this such that sub-processes see the same lazy op than the main one
        os.environ["AUTO_UNWRAP_TRANSFORMED_ENV"] = str(_AUTO_UNWRAP)

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        global _AUTO_UNWRAP
        _AUTO_UNWRAP = self._old_mode
        if _AUTO_UNWRAP is None:
            # Restoring the unset state must remove the variable: writing
            # str(None) would poison subprocesses spawned later, which parse
            # the inherited value with strtobool.
            os.environ.pop("AUTO_UNWRAP_TRANSFORMED_ENV", None)
        else:
            os.environ["AUTO_UNWRAP_TRANSFORMED_ENV"] = str(_AUTO_UNWRAP)


def auto_unwrap_transformed_env(allow_none=False):
    """Get the current setting for automatically unwrapping TransformedEnv instances.

    Args:
        allow_none (bool, optional): If True, returns ``None`` if no setting has been
            specified. Otherwise, returns the default setting. Defaults to ``False``.

    seealso: :func:`~torchrl.set_auto_unwrap_transformed_env`

    Returns:
        bool or None: The current setting for automatically unwrapping TransformedEnv
            instances.
    """
    global _AUTO_UNWRAP  # noqa: F824
    if _AUTO_UNWRAP is None and allow_none:
        return None
    elif _AUTO_UNWRAP is None:
        return _DEFAULT_AUTO_UNWRAP
    return strtobool(_AUTO_UNWRAP) if isinstance(_AUTO_UNWRAP, str) else _AUTO_UNWRAP


def safe_is_current_stream_capturing():
    """A safe proxy to torch.cuda.is_current_stream_capturing."""
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception as error:
        warnings.warn(
            f"torch.cuda.is_current_stream_capturing() exited unexpectedly with the error message {error=}. "
            f"Returning False by default."
        )
        return False


_GB = 1024**3
_EMPTY_CUDA_STATS = {
    "allocated_gb": 0.0,
    "reserved_gb": 0.0,
    "max_allocated_gb": 0.0,
    "max_reserved_gb": 0.0,
}


def _cuda_memory_device(device: torch.device | int | str | None) -> torch.device | None:
    """Normalize a user CUDA memory device, or return ``None`` for no-op devices."""
    if not torch.cuda.is_available():
        return None
    if device is None:
        return _make_ordinal_device(torch.device("cuda"))
    if isinstance(device, int):
        return torch.device("cuda", device)
    device = torch.device(device)
    if device.type != "cuda":
        return None
    return _make_ordinal_device(device)


def cuda_memory_stats(
    device: torch.device | int | str | None = None,
) -> dict[str, float]:
    """Return current CUDA memory statistics for ``device`` in gigabytes.

    Wraps :func:`torch.cuda.memory_allocated`, :func:`torch.cuda.memory_reserved`,
    :func:`torch.cuda.max_memory_allocated` and :func:`torch.cuda.max_memory_reserved`
    into a single dict suitable for logging or comparing phases of a training loop.

    Args:
        device: CUDA device to query. ``None`` (default) targets the current
            CUDA device. CPU/MPS/unset devices return zeros (no warning) so the
            helper can be called unconditionally from device-agnostic code.

    Returns:
        Mapping with keys ``"allocated_gb"``, ``"reserved_gb"``,
        ``"max_allocated_gb"``, ``"max_reserved_gb"``. Values are floats in
        gigabytes. When CUDA is not available, all values are ``0.0``.

    Examples:
        >>> from torchrl import cuda_memory_stats
        >>> stats = cuda_memory_stats()
        >>> sorted(stats)
        ['allocated_gb', 'max_allocated_gb', 'max_reserved_gb', 'reserved_gb']

    .. seealso::
        :func:`reset_cuda_peak_stats`, :class:`cuda_memory_profile`.
    """
    dev = _cuda_memory_device(device)
    if dev is None:
        return dict(_EMPTY_CUDA_STATS)
    return {
        "allocated_gb": torch.cuda.memory_allocated(dev) / _GB,
        "reserved_gb": torch.cuda.memory_reserved(dev) / _GB,
        "max_allocated_gb": torch.cuda.max_memory_allocated(dev) / _GB,
        "max_reserved_gb": torch.cuda.max_memory_reserved(dev) / _GB,
    }


def reset_cuda_peak_stats(
    device: torch.device | int | str | None = None,
) -> None:
    """Reset the peak-memory counters for ``device``.

    Thin wrapper around :func:`torch.cuda.reset_peak_memory_stats`. No-op when
    CUDA is unavailable or ``device`` is non-CUDA.

    Args:
        device: CUDA device whose peaks should be cleared. ``None`` (default)
            targets the current CUDA device.

    Examples:
        >>> from torchrl import reset_cuda_peak_stats
        >>> reset_cuda_peak_stats()  # safe even without CUDA

    .. seealso::
        :func:`cuda_memory_stats`, :class:`cuda_memory_profile`.
    """
    dev = _cuda_memory_device(device)
    if dev is None:
        return
    torch.cuda.reset_peak_memory_stats(dev)


class cuda_memory_profile(_DecoratorContextManager):
    """Context manager / decorator that reports CUDA memory deltas for a code block.

    On ``__enter__`` (optionally) clears the peak-memory counters; on
    ``__exit__`` reads :func:`cuda_memory_stats` and logs the delta (current -
    pre-block) plus the new peaks. The collected stats are stored on the
    ``stats`` attribute for programmatic access after the block exits.

    Args:
        label: Short identifier prepended to the log line and stored on the
            instance for downstream metric routing.
        device: CUDA device to profile. ``None`` (default) targets the current
            CUDA device. On non-CUDA devices the manager is a no-op.
        log: When ``True`` (default), emit a single ``INFO`` line via
            :data:`torchrl.torchrl_logger` at exit. When ``False`` only the
            ``stats`` attribute is populated.
        reset_peaks: When ``True`` (default), reset peak counters on enter so
            the reported ``max_*`` values reflect the block only.

    Examples:
        >>> import torch
        >>> from torchrl import cuda_memory_profile
        >>> with cuda_memory_profile("warmup", log=False) as prof:
        ...     if torch.cuda.is_available():
        ...         _ = torch.zeros(1, device="cuda")
        >>> sorted(prof.stats)
        ['allocated_gb', 'max_allocated_gb', 'max_reserved_gb', 'reserved_gb']

    .. seealso::
        :func:`cuda_memory_stats`, :func:`reset_cuda_peak_stats`, :class:`timeit`.
    """

    def __init__(
        self,
        label: str,
        *,
        device: torch.device | int | str | None = None,
        log: bool = True,
        reset_peaks: bool = True,
    ) -> None:
        self.label = label
        self.device = device
        self.log = log
        self.reset_peaks = reset_peaks
        self.stats: dict[str, float] = dict(_EMPTY_CUDA_STATS)
        self._pre: dict[str, float] = dict(_EMPTY_CUDA_STATS)

    def clone(self) -> cuda_memory_profile:
        return type(self)(
            self.label,
            device=self.device,
            log=self.log,
            reset_peaks=self.reset_peaks,
        )

    def __enter__(self) -> cuda_memory_profile:
        if self.reset_peaks:
            reset_cuda_peak_stats(self.device)
        self._pre = cuda_memory_stats(self.device)
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.stats = cuda_memory_stats(self.device)
        if self.log:
            delta_alloc = self.stats["allocated_gb"] - self._pre["allocated_gb"]
            delta_reserved = self.stats["reserved_gb"] - self._pre["reserved_gb"]
            logger.info(
                "cuda_memory_profile[%s]: alloc=%.3f GB (Δ%+.3f), "
                "reserved=%.3f GB (Δ%+.3f), max_alloc=%.3f GB, max_reserved=%.3f GB",
                self.label,
                self.stats["allocated_gb"],
                delta_alloc,
                self.stats["reserved_gb"],
                delta_reserved,
                self.stats["max_allocated_gb"],
                self.stats["max_reserved_gb"],
            )


_SERVICE_BACKEND_DISPATCHING = contextvars.ContextVar(
    "torchrl_service_backend_dispatching", default=None
)


class _RayServiceMetaClass(type):
    """Metaclass that selects direct or service-backed implementations.

    ``use_ray_service`` remains supported as a compatibility spelling for
    ``service_backend="ray"`` until v0.16.

    Usage:
        >>> class MyRayClass():
        ...     def __init__(self, **kwargs):
        ...         ...
        ...
        >>> class MyClass(metaclass=_RayServiceMetaClass):
        ...     _RayServiceClass = MyRayClass
        ...
        ...     def __init__(self, use_ray_service=False, **kwargs):
        ...         # Regular implementation
        ...         pass
        ...
        >>> # Returns MyClass instance
        >>> obj1 = MyClass(use_ray_service=False)
        >>>
        >>> # Returns MyRayClass instance
        >>> obj2 = MyClass(use_ray_service=True)
    """

    def __instancecheck__(cls, instance):
        # Standard isinstance check
        if super().__instancecheck__(instance):
            return True
        # If the instance wraps a class (e.g. RayLogger), check if the
        # wrapped class is a subclass of cls.
        wrapped_cls = getattr(instance, "_service_cls", None)
        if wrapped_cls is None:
            wrapped_cls = getattr(instance, "_logger_cls", None)
        if wrapped_cls is not None:
            return issubclass(wrapped_cls, cls)
        return False

    def __call__(
        cls,
        *args,
        use_ray_service=False,
        service_backend=None,
        service_backend_options=None,
        **kwargs,
    ):
        if use_ray_service:
            if service_backend not in (None, "ray"):
                raise ValueError(
                    "use_ray_service=True conflicts with "
                    f"service_backend={service_backend!r}."
                )
            warnings.warn(
                "use_ray_service is deprecated and will be removed in v0.16. "
                "Use service_backend='ray' instead.",
                FutureWarning,
                stacklevel=2,
            )
            service_backend = "ray"

        if service_backend is None and (
            _SERVICE_BACKEND_DISPATCHING.get() == os.getpid()
            or getattr(cls, "_service_backend_resolved", False)
        ):
            # A service factory may construct a wrapper that uses this same
            # metaclass (for example RayReplayBuffer). The backend has already
            # been resolved by the outer construction and must not dispatch a
            # second time from the still-active context.
            service_backend = "direct"
        service_backend_from_context = (
            service_backend is None and _get_service_backend() is not None
        )
        service_backend = _resolve_service_backend(service_backend, default="direct")
        options = dict(service_backend_options or {})

        transport_backend_from_context = False
        if (
            getattr(cls, "_accepts_transport_backend", False)
            and kwargs.get("transport") is None
        ):
            # Only inject the scoped default: not every subclass accepts a
            # ``transport`` keyword, and absent any context the constructor
            # default is equivalent.
            contextual_transport = _get_transport_backend()
            if contextual_transport is not None:
                transport_backend_from_context = True
                kwargs["transport"] = contextual_transport

        def construct(factory):
            try:
                return factory()
            except ValueError as err:
                message = str(err)
                service_error = (
                    service_backend_from_context and "service_backend" in message
                )
                transport_error = (
                    transport_backend_from_context and "transport" in message
                )
                if not service_error and not transport_error:
                    raise
                raise ValueError(
                    _contextual_backend_error(
                        message,
                        service=service_error,
                        transport=transport_error,
                    )
                ) from err

        if service_backend == "direct":
            if options:
                raise ValueError(
                    "service_backend_options are only valid for non-direct services."
                )
            direct_constructor = super().__call__
            return construct(lambda: direct_constructor(*args, **kwargs))

        if hasattr(cls, "_ServiceClass"):
            token = _SERVICE_BACKEND_DISPATCHING.set(os.getpid())
            try:
                return construct(
                    lambda: cls._ServiceClass(
                        service_backend,
                        *args,
                        service_backend_options=options,
                        **kwargs,
                    )
                )
            finally:
                _SERVICE_BACKEND_DISPATCHING.reset(token)
        if service_backend == "ray" and hasattr(cls, "_RayServiceClass"):
            if options and "ray_actor_options" not in kwargs:
                kwargs["ray_actor_options"] = options.get("actor_options", options)
            return construct(lambda: cls._RayServiceClass(*args, **kwargs))
        raise ValueError(
            _contextual_backend_error(
                f"{cls.__name__} does not support service_backend={service_backend!r}.",
                service=service_backend_from_context,
            )
        )


@classmethod
def as_remote(cls, remote_config: dict[str, Any] | None = None):
    """Creates an instance of a remote ray class.

    Args:
        cls (Python Class): class to be remotely instantiated.
        remote_config (dict): the quantity of CPU cores to reserve for this class.

    Returns:
        A function that creates ray remote class instances.
    """
    import ray

    if remote_config is None:
        remote_config = {}
    else:
        remote_config = dict(remote_config)

    # Propagate TORCHRL_PROFILING to the remote actor so ``_maybe_record_function_decorator``
    # is armed inside it. We must ensure the env var is set in the actor's process before
    # torchrl is imported there — the decorator captures ``_PROFILING_ALLOWED`` at import.
    profiling = os.environ.get("TORCHRL_PROFILING")
    if profiling:
        runtime_env = remote_config.get("runtime_env") or {}
        if not isinstance(runtime_env, dict):
            runtime_env = dict(runtime_env)
        env_vars = runtime_env.get("env_vars") or {}
        if not isinstance(env_vars, dict):
            env_vars = dict(env_vars)
        env_vars.setdefault("TORCHRL_PROFILING", profiling)
        runtime_env["env_vars"] = env_vars
        remote_config["runtime_env"] = runtime_env

    remote_collector = ray.remote(**remote_config)(cls)
    remote_collector.is_remote = True
    return remote_collector


def get_ray_default_runtime_env() -> dict[str, Any]:
    """Get the default Ray runtime environment configuration for TorchRL.

    This function returns a runtime environment configuration that excludes
    large directories and files that should not be uploaded to Ray workers.
    This helps prevent issues with Ray's working_dir size limits (512MB default).

    Returns:
        dict: A dictionary containing the default runtime_env configuration with
            excludes for common large directories.

    Examples:
        >>> import ray
        >>> from torchrl._utils import get_ray_default_runtime_env
        >>> ray_init_config = {"num_cpus": 4}
        >>> ray_init_config["runtime_env"] = get_ray_default_runtime_env()
        >>> ray.init(**ray_init_config)

    Note:
        The excludes list includes:
        - Virtual environments (.venv/, venv/, etc.)
        - Test files and caches
        - Documentation builds
        - Benchmarks
        - Examples and tutorials
        - CI/CD configurations
        - IDE configurations

    """
    return {
        "excludes": [
            ".venv/",
            "venv/",
            "env/",
            "ENV/",
            "env.bak/",
            "venv.bak/",
            "test/",
            "tests/",
            "docs/",
            "benchmarks/",
            "tutorials/",
            "examples/",
            ".github/",
            ".pytest_cache/",
            ".mypy_cache/",
            ".ruff_cache/",
            "__pycache__/",
            "*.pyc",
            "*.pyo",
            "*.egg-info/",
            ".idea/",
            ".vscode/",
            "dev/",
            "main/",
            "*.html",
        ]
    }


def merge_ray_runtime_env(ray_init_config: dict[str, Any]) -> dict[str, Any]:
    """Merge user-provided ray_init_config with default runtime_env excludes.

    This function ensures that the default TorchRL runtime_env excludes are applied
    to prevent large directories from being uploaded to Ray workers, while preserving
    any user-provided configuration.

    Args:
        ray_init_config (dict): The ray init configuration dictionary to merge.

    Returns:
        dict: The merged configuration with default runtime_env excludes applied.

    Examples:
        >>> from torchrl._utils import merge_ray_runtime_env
        >>> ray_init_config = {"num_cpus": 4}
        >>> ray_init_config = merge_ray_runtime_env(ray_init_config)
        >>> ray.init(**ray_init_config)

    """
    default_runtime_env = get_ray_default_runtime_env()
    runtime_env = ray_init_config.get("runtime_env")

    # Handle None or missing runtime_env
    if runtime_env is None:
        runtime_env = {}
        ray_init_config["runtime_env"] = runtime_env
    elif not isinstance(runtime_env, dict):
        runtime_env = dict(runtime_env)
        ray_init_config["runtime_env"] = runtime_env

    # Merge excludes lists
    excludes = runtime_env.get("excludes", [])
    runtime_env["excludes"] = list(set(default_runtime_env["excludes"] + excludes))

    # Ensure env_vars exists
    if "env_vars" not in runtime_env:
        runtime_env["env_vars"] = {}
    elif not isinstance(runtime_env["env_vars"], dict):
        runtime_env["env_vars"] = dict(runtime_env["env_vars"])

    # Auto-propagate common env vars to Ray workers
    for key in ("WANDB_API_KEY", "HF_TOKEN", "HF_HOME", "TORCHRL_PROFILING"):
        val = os.environ.get(key)
        if val and key not in runtime_env["env_vars"]:
            runtime_env["env_vars"][key] = val

    return ray_init_config


def rl_warnings():
    """Checks the status of the RL_WARNINGS env varioble."""
    return RL_WARNINGS


def mark_weight_update(module: Any) -> None:
    """Notify a policy that its weights were just replaced.

    Modules that keep inference-time state derived from their parameters, such
    as the key/value cache of :class:`~torchrl.modules.TransformerModule`,
    implement a ``mark_weight_update()`` method that discards that state.
    TorchRL's weight-synchronization paths call this helper after applying new
    weights so every such module below ``module`` is notified; user code that
    updates parameters by other means should call it too.

    Args:
        module (Any): the policy that received new weights. Objects that are
            not :class:`torch.nn.Module` instances are ignored.
    """
    if not isinstance(module, torch.nn.Module):
        return
    for submodule in module.modules():
        hook = getattr(submodule, "mark_weight_update", None)
        if callable(hook):
            hook()
