# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import threading
import time

import torch
from tensordict import TensorDict
from torchrl.collectors import Collector
from torchrl.data import Bounded, Composite, LazyTensorStorage, ReplayBuffer, Unbounded
from torchrl.envs import EnvBase


class _TinyEnv(EnvBase):
    def __init__(self):
        super().__init__()
        self.observation_spec = Composite(observation=Unbounded(shape=(1,)))
        self.action_spec = Bounded(-1.0, 1.0, shape=(1,))
        self.reward_spec = Unbounded(shape=(1,))

    def _reset(self, td=None):
        return TensorDict({"observation": torch.zeros(1)}, [])

    def _step(self, td):
        return TensorDict(
            {
                "observation": torch.zeros(1),
                "reward": torch.zeros(1),
                "done": torch.zeros(1, dtype=torch.bool),
            },
            [],
        )

    def _set_seed(self, seed):
        pass


def _collector(postproc=None):
    return Collector(
        _TinyEnv(),
        policy=None,
        frames_per_batch=5,
        total_frames=-1,
        replay_buffer=ReplayBuffer(storage=LazyTensorStorage(100)),
        postproc=postproc,
        extend_buffer=True,
    )


def test_async_shutdown_from_the_worker_thread():
    errors = []
    previous = threading.excepthook
    threading.excepthook = lambda args: errors.append(args.exc_value)
    holder = {}

    def postproc(td):
        holder["collector"].async_shutdown()
        return td

    collector = _collector(postproc)
    holder["collector"] = collector
    try:
        collector.start()
        deadline = time.time() + 20
        while not errors and collector.is_running() and time.time() < deadline:
            time.sleep(0.05)
        time.sleep(0.5)
    finally:
        threading.excepthook = previous
        if collector.is_running():
            collector.shutdown(timeout=5)
    assert errors == []
    assert collector.is_running() is False
    assert collector.closed is True


def test_async_shutdown_from_another_thread_still_joins():
    errors = []
    previous = threading.excepthook
    threading.excepthook = lambda args: errors.append(args.exc_value)
    collector = _collector()
    try:
        collector.start()
        deadline = time.time() + 5
        while collector.replay_buffer.write_count == 0 and time.time() < deadline:
            time.sleep(0.05)
        collector.async_shutdown(timeout=5)
    finally:
        threading.excepthook = previous
        if collector.is_running():
            collector.shutdown(timeout=5)
    assert errors == []
    assert collector.is_running() is False
    assert collector.closed is True
