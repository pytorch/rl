# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Literal, TYPE_CHECKING

from omegaconf import MISSING

from torchrl.trainers.algorithms.configs.common import ConfigBase
from torchrl.trainers.algorithms.configs.envs import EnvConfig

if TYPE_CHECKING:
    _CollectorBackend = Literal[
        "direct", "process", "ray", "rpc", "distributed", "submitit"
    ]
else:
    # OmegaConf structured configs do not support Literal on all supported
    # versions.
    _CollectorBackend = str


def _partial_env_configs(create_env_fn):
    # Multi-collectors take one env config per worker, or a single one that
    # every worker uses (with ``num_workers``). Mark copies as partial, so each
    # worker builds its own env and the caller's configs are left unchanged
    # (e.g. to build an evaluation env from the same config).
    if isinstance(create_env_fn, ConfigBase):
        return replace(create_env_fn, _partial_=True)
    return [replace(env_cfg, _partial_=True) for env_cfg in create_env_fn]


@dataclass
class BaseCollectorConfig(ConfigBase):
    """Parent class to configure a data collector."""


@dataclass
class CollectorConfig(BaseCollectorConfig):
    """Hydra configuration for :class:`~torchrl.collectors.Collector`.

    Every kwarg accepted by ``Collector.__init__`` is exposed as a field here.
    """

    create_env_fn: ConfigBase = MISSING
    policy: Any = None
    policy_factory: Any = None
    backend: _CollectorBackend | None = None
    backend_options: dict[str, Any] | None = None
    num_collectors: int | None = None
    sync: bool | None = None
    frames_per_batch: int | None = None
    total_frames: int = -1
    init_random_frames: int | None = None
    device: str | None = None
    storing_device: str | None = None
    policy_device: str | None = None
    env_device: str | None = None
    create_env_kwargs: dict | None = None
    max_frames_per_traj: int | None = None
    reset_at_each_iter: bool = False
    postproc: Any = None
    split_trajs: bool | None = None
    track_traj_ids: bool = True
    exploration_type: str = "RANDOM"
    return_same_td: bool = False
    reset_when_done: bool = True
    interruptor: Any = None
    set_truncated: bool = False
    use_buffers: bool | None = None
    replay_buffer: Any = None
    extend_buffer: bool = True
    trust_policy: bool | None = None
    compile_policy: Any = None
    cudagraph_policy: Any = None
    no_cuda_sync: bool = False
    weight_updater: Any = None
    weight_sync_schemes: Any = None
    weight_recv_schemes: Any = None
    track_policy_version: bool = False
    worker_idx: int | None = None
    trajs_per_batch: int | None = None
    trajs_per_write: int | None = None
    replay_write_mode: str | None = None
    traj_format: str | None = None
    auto_register_policy_transforms: bool | None = None
    pre_collect_hook: Any = None
    post_collect_hook: Any = None
    compact_obs: bool = False

    _target_: str = "torchrl.collectors.Collector"
    _partial_: bool = False

    def __post_init__(self):
        self.create_env_fn._partial_ = True
        if self.policy_factory is not None:
            self.policy_factory._partial_ = True
        if self.weight_updater is not None:
            self.weight_updater._partial_ = True


@dataclass
class AsyncCollectorConfig(BaseCollectorConfig):
    """Hydra configuration for :class:`~torchrl.collectors.AsyncCollector`.

    Every kwarg accepted by ``AsyncCollector.__init__`` is exposed as a field here.
    Fields that AsyncCollector forwards to its inner ``Collector`` via ``**kwargs``
    (replay buffer, weight sync, ...) are also exposed for convenience.
    """

    create_env_fn: ConfigBase = field(
        default_factory=partial(EnvConfig, _partial_=True)
    )
    policy: Any = None
    policy_factory: Any = None
    frames_per_batch: int | None = None
    init_random_frames: int | None = 0
    total_frames: int = -1
    device: str | None = None
    storing_device: str | None = None
    policy_device: str | None = None
    env_device: str | None = None
    create_env_kwargs: dict | None = None
    max_frames_per_traj: int | None = None
    reset_at_each_iter: bool = False
    postproc: ConfigBase | None = None
    split_trajs: bool = False
    exploration_type: str = "RANDOM"
    reset_when_done: bool = True
    update_at_each_batch: bool = False
    preemptive_threshold: float | None = None
    num_threads: int | None = None
    num_sub_threads: int = 1
    set_truncated: bool = False
    use_buffers: bool = False
    replay_buffer: ConfigBase | None = None
    extend_buffer: bool = False
    replay_write_mode: str | None = None
    trajs_per_write: int | None = None
    trust_policy: bool = True
    compile_policy: Any = None
    cudagraph_policy: Any = None
    no_cuda_sync: bool = False
    weight_updater: Any = None
    weight_sync_schemes: Any = None
    track_policy_version: bool = False

    _target_: str = "torchrl.collectors.AsyncCollector"
    _partial_: bool = False

    def __post_init__(self):
        self.create_env_fn._partial_ = True
        if self.policy_factory is not None:
            self.policy_factory._partial_ = True
        if self.weight_updater is not None:
            self.weight_updater._partial_ = True


@dataclass
class MultiSyncCollectorConfig(BaseCollectorConfig):
    """Hydra configuration for :class:`~torchrl.collectors.MultiSyncCollector`.

    Every kwarg accepted by ``MultiSyncCollector.__init__`` is exposed as a field here.
    """

    create_env_fn: Any = MISSING
    num_workers: int | None = None
    policy: Any = None
    policy_factory: Any = None
    frames_per_batch: int | None = None
    init_random_frames: int | None = None
    total_frames: int = -1
    device: str | None = None
    storing_device: str | None = None
    policy_device: str | None = None
    env_device: str | None = None
    create_env_kwargs: dict | None = None
    collector_class: Any = None
    max_frames_per_traj: int | None = None
    reset_at_each_iter: bool = False
    postproc: ConfigBase | None = None
    split_trajs: bool | None = None
    exploration_type: str = "RANDOM"
    reset_when_done: bool = True
    update_at_each_batch: bool = False
    preemptive_threshold: float | None = None
    num_threads: int | None = None
    num_sub_threads: int = 1
    cat_results: Any = None
    set_truncated: bool = False
    use_buffers: bool | None = None
    replay_buffer: ConfigBase | None = None
    extend_buffer: bool = True
    trust_policy: bool | None = None
    compile_policy: Any = None
    cudagraph_policy: Any = None
    no_cuda_sync: bool = False
    weight_updater: Any = None
    weight_sync_schemes: Any = None
    weight_recv_schemes: Any = None
    track_policy_version: bool = False
    worker_idx: int | None = None
    trajs_per_batch: int | None = None
    trajs_per_write: int | None = None
    replay_write_mode: str | None = None
    traj_format: str | None = None
    init_fn: Any = None
    auto_register_policy_transforms: bool | None = None
    pre_collect_hook: Any = None
    post_collect_hook: Any = None
    compact_obs: bool = False

    _target_: str = "torchrl.collectors.MultiSyncCollector"
    _partial_: bool = False

    def __post_init__(self):
        self.create_env_fn = _partial_env_configs(self.create_env_fn)
        if self.policy_factory is not None:
            self.policy_factory._partial_ = True
        if self.weight_updater is not None:
            self.weight_updater._partial_ = True


@dataclass
class MultiAsyncCollectorConfig(BaseCollectorConfig):
    """Hydra configuration for :class:`~torchrl.collectors.MultiAsyncCollector`.

    ``MultiAsyncCollector`` shares its constructor surface with
    ``MultiSyncCollector`` (both forward to the same multi-worker base), so the
    same kwargs are exposed here.
    """

    create_env_fn: Any = MISSING
    num_workers: int | None = None
    policy: Any = None
    policy_factory: Any = None
    frames_per_batch: int | None = None
    init_random_frames: int | None = None
    total_frames: int = -1
    device: str | None = None
    storing_device: str | None = None
    policy_device: str | None = None
    env_device: str | None = None
    create_env_kwargs: dict | None = None
    collector_class: Any = None
    max_frames_per_traj: int | None = None
    reset_at_each_iter: bool = False
    postproc: ConfigBase | None = None
    split_trajs: bool | None = None
    exploration_type: str = "RANDOM"
    reset_when_done: bool = True
    update_at_each_batch: bool = False
    preemptive_threshold: float | None = None
    num_threads: int | None = None
    num_sub_threads: int = 1
    cat_results: Any = None
    set_truncated: bool = False
    use_buffers: bool | None = None
    replay_buffer: ConfigBase | None = None
    extend_buffer: bool = True
    trust_policy: bool | None = None
    compile_policy: Any = None
    cudagraph_policy: Any = None
    no_cuda_sync: bool = False
    weight_updater: Any = None
    weight_sync_schemes: Any = None
    weight_recv_schemes: Any = None
    track_policy_version: bool = False
    worker_idx: int | None = None
    trajs_per_batch: int | None = None
    trajs_per_write: int | None = None
    replay_write_mode: str | None = None
    traj_format: str | None = None
    init_fn: Any = None
    auto_register_policy_transforms: bool | None = None
    pre_collect_hook: Any = None
    post_collect_hook: Any = None
    compact_obs: bool = False

    _target_: str = "torchrl.collectors.MultiAsyncCollector"
    _partial_: bool = False

    def __post_init__(self):
        self.create_env_fn = _partial_env_configs(self.create_env_fn)
        if self.policy_factory is not None:
            self.policy_factory._partial_ = True
        if self.weight_updater is not None:
            self.weight_updater._partial_ = True
