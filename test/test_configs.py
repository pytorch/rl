# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import dataclasses
import enum
import importlib.util
import inspect
import math
import multiprocessing as mp
import os
import pkgutil
import subprocess
import sys
import types
import typing
import warnings
from functools import partial
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from tensordict import TensorDict
from tensordict.nn import NormalParamExtractor, TensorDictModule, TensorDictSequential
from torchrl import logger as torchrl_logger, trainers as trainers_module
from torchrl.checkpoint import Checkpoint
from torchrl.collectors import (
    AsyncCollector,
    BaseCollector,
    MultiAsyncCollector,
    MultiSyncCollector,
)
from torchrl.data import Bounded
from torchrl.data.replay_buffers.replay_buffers import (
    ReplayBuffer,
    ReplayBufferEnsemble,
    TensorDictReplayBuffer,
)
from torchrl.data.replay_buffers.samplers import (
    PrioritizedSampler,
    PrioritizedSliceSampler,
    RandomSampler,
    SamplerWithoutReplacement,
    SliceSampler,
    SliceSamplerWithoutReplacement,
    StreamingSliceSampler,
)
from torchrl.data.replay_buffers.storages import (
    LazyMemmapStorage,
    LazyStackStorage,
    LazyTensorStorage,
    ListStorage,
    StorageEnsemble,
    TensorStorage,
)
from torchrl.data.replay_buffers.writers import (
    ImmutableDatasetWriter,
    RoundRobinWriter,
    TensorDictMaxValueWriter,
    TensorDictRoundRobinWriter,
    WriterEnsemble,
)
from torchrl.envs import AsyncEnvPool, EnvBase, ParallelEnv, SerialEnv, TransformedEnv
from torchrl.envs.libs.vmas import VmasEnv
from torchrl.modules import (
    ConvNet,
    DreamerV3DiscreteActor,
    DreamerV3MLP,
    MLP,
    ProbabilisticActor,
    RSSMPosteriorV3,
    RSSMPriorV3,
    RSSMStateEstimatorV3,
    TanhModule,
    TanhNormal,
    TdMpc2QEnsemble,
    ValueOperator,
)
from torchrl.modules.tensordict_module.exploration import AdditiveGaussianModule
from torchrl.objectives import DQNLoss, SACLoss, SoftUpdate
from torchrl.objectives.common import LossModule
from torchrl.objectives.ppo import ClipPPOLoss, KLPENPPOLoss, PPOLoss
from torchrl.record.loggers import (
    trackio as trackio_logger_module,
    wandb as wandb_logger_module,
)
from torchrl.record.loggers.trackio import TrackioLogger
from torchrl.record.loggers.wandb import WandbLogger
from torchrl.testing.mocking_classes import ContinuousActionVecMockEnv, CountingEnv
from torchrl.trainers import OptimizationStepper, TargetNetUpdaterHook, Trainer
from torchrl.trainers.algorithms.sac import SACOptimizationStepper
from torchrl.trainers.trainers import CountFramesLog

# Test if configs can be imported (requires hydra)
try:
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.errors import InstantiationException
    from hydra.utils import instantiate as instantiate_config
    from torchrl.trainers.algorithms import configs as algorithm_configs
    from torchrl.trainers.algorithms.configs.modules import (
        ActivationConfig,
        DreamerV3MLPConfig,
        LayerConfig,
    )

    _configs_available = True
except ImportError:
    _configs_available = False
    instantiate_config = None
    ActivationConfig = DreamerV3MLPConfig = LayerConfig = None


_has_gym = (importlib.util.find_spec("gym") is not None) or (
    importlib.util.find_spec("gymnasium") is not None
)
_has_gymnasium = importlib.util.find_spec("gymnasium") is not None
_has_hydra = importlib.util.find_spec("hydra") is not None
_python_version_compatible = sys.version_info >= (3, 10)
_has_vmas = importlib.util.find_spec("vmas") is not None
# Make sure that warnings raise an exception
pytestmark = pytest.mark.filterwarnings("error")


def _discover_leaf_configs() -> dict[str, type]:
    """Collects every concrete ``*Config`` dataclass defined under the configs package.

    A class is "concrete" here if it declares its own ``_target_`` field (as
    opposed to an abstract base like ``TransformConfig`` that subclasses share).
    """
    from torchrl.trainers.algorithms.configs.common import ConfigBase

    configs = {}
    for modinfo in pkgutil.iter_modules(
        algorithm_configs.__path__, algorithm_configs.__name__ + "."
    ):
        module = importlib.import_module(modinfo.name)
        for name, obj in vars(module).items():
            if (
                isinstance(obj, type)
                and dataclasses.is_dataclass(obj)
                and issubclass(obj, ConfigBase)
                and obj.__module__ == module.__name__
            ):
                configs[name] = obj
    return configs


def _resolve_wrapped_class(target_path: str) -> type | None:
    """Resolves a ``_target_`` dotted path to the class it ultimately constructs.

    ``_target_`` either names a class directly (most transforms, storages,
    samplers, ...) or a ``_make_*``/``make_*`` factory function (trainers and a
    few composite modules). For the factory case, the wrapped class is read off
    the factory's return-type annotation rather than parsed out of its body.
    Returns ``None`` if neither resolution path yields a class.
    """
    module_path, _, attr = target_path.rpartition(".")
    target = getattr(importlib.import_module(module_path), attr)
    if inspect.isclass(target):
        return target
    if inspect.isfunction(target):
        return_type = typing.get_type_hints(target).get("return")
        if inspect.isclass(return_type):
            return return_type
    return None


class _ResumeTestCollector:
    """Minimal collector for instantiate_trainer tests."""

    init_random_frames = 0

    def __iter__(self):
        return iter(())

    def set_seed(self, seed, **kwargs):
        return seed

    def update_policy_weights_(self, policy=None):
        pass

    def shutdown(self):
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict):
        pass


def _make_resume_test_trainer(
    total_frames, checkpoint, checkpoint_rotation, logger=None
):
    return Trainer(
        collector=_ResumeTestCollector(),
        total_frames=total_frames,
        frame_skip=1,
        optim_steps_per_batch=1,
        loss_module=torch.nn.Module(),
        optimizer=None,
        logger=logger,
        progress_bar=False,
        checkpoint=checkpoint,
        checkpoint_rotation=checkpoint_rotation,
    )


_CONFIG_PARITY_UNRESOLVED = {
    "BatchedEnvConfig": "make_batched_env dispatches to ParallelEnv, SerialEnv or "
    "AsyncEnvPool based on batched_env_type, and per-backend kwargs pass through "
    "the create_env_kwargs dict rather than individual fields; there is no single "
    "wrapped class to diff kwargs against.",
    "TanhNormalModelConfig": "_make_tanh_normal_model composes a TensorDictModule "
    "and a ProbabilisticTensorDictModule into a ProbabilisticTensorDictSequential; "
    "there is no single wrapped class whose __init__ the Config fields mirror.",
    "TdMpc2MLPConfig": "_make_tdmpc2_mlp fixes the TorchRL MLP architecture and "
    "initialization to the TDMPC2-specific MLP kwargs; the remaining MLP kwargs "
    "are intentionally not configurable.",
    "TdMpc2WorldModelConfig": "The composite factory uses high-level architecture "
    "and key fields that do not correspond to WorldModel.__init__ parameters.",
    "TdMpc2PolicyPriorConfig": "The factory uses high-level architecture fields "
    "but instantiates a TensorDictModule, so the kwargs do not match.",
    "TdMpc2QEnsembleConfig": "The composite factory builds and parameterizes a "
    "vectorized distributional Q-function ensemble.",
    "LionConfig": "_target_ references torch.optim.Lion, which is not available in "
    "the torch versions TorchRL currently supports.",
}

_CONFIG_PARITY_SIGNATURE_OVERRIDES = {
    "MultiAsyncCollectorConfig": "torchrl.collectors.MultiCollector",
}

_CONFIG_PARITY_DEFAULTS_CHECKED = frozenset(
    {
        "CatTensorsConfig",
        "CollectorConfig",
        "ClosedLoopMultiActionConfig",
        "InitTrackerConfig",
        "LowLevelControllerConfig",
        "MultiActionConfig",
        "MultiAsyncCollectorConfig",
        "MultiSyncCollectorConfig",
        "SamplerEnsembleConfig",
        "SubgoalTripletConfig",
        "TransitiveQLossConfig",
    }
)

_CONFIG_PARITY_KNOWN_GAPS = frozenset(
    {
        "ActionMaskConfig",
        "AggregatorConfig",
        "BurnInTransformConfig",
        "CatTensorsConfig",
        "CenterCropConfig",
        "CropConfig",
        "DTypeCastTransformConfig",
        "DeviceCastTransformConfig",
        "DiscreteActionProjectionConfig",
        "ExcludeTransformConfig",
        "FlattenObservationConfig",
        "FlattenTensorDictConfig",
        "HashConfig",
        "ImmutableDatasetWriterConfig",
        "IsaacGymEnvConfig",
        "LayerConfig",
        "LazyStackStorageConfig",
        "MeltingpotEnvConfig",
        "ModuleTransformConfig",
        "MultiStepTransformConfig",
        "MultiThreadedEnvConfig",
        "NormConfig",
        "ObservationNormConfig",
        "OpenMLEnvConfig",
        "OpenSpielEnvConfig",
        "PermuteTransformConfig",
        "PettingZooEnvConfig",
        "PrioritizedSamplerConfig",
        "PrioritizedSliceSamplerConfig",
        "QValueModelConfig",
        "R3MTransformConfig",
        "RandomCropTensorDictConfig",
        "RemoveEmptySpecsConfig",
        "RenameTransformConfig",
        "Reward2GoTransformConfig",
        "RewardSumConfig",
        "SMACv2EnvConfig",
        "SelectTransformConfig",
        "SignTransformConfig",
        "SliceSamplerWithoutReplacementConfig",
        "SqueezeTransformConfig",
        "StackConfig",
        "StorageConfig",
        "TensorDictModuleConfig",
        "TensorDictPrimerConfig",
        "TimeMaxPoolConfig",
        "TokenizerConfig",
        "UnaryTransformConfig",
        "UnityMLAgentsEnvConfig",
        "UnsqueezeTransformConfig",
        "VC1TransformConfig",
        "VIPRewardTransformConfig",
        "VIPTransformConfig",
        "ValueModelConfig",
        "VecGymEnvTransformConfig",
        "VecNormConfig",
        "VecNormV2Config",
        "WriterConfig",
    }
)


def _has_concrete_target(cfg_cls: type) -> bool:
    target_field = next(
        (f for f in dataclasses.fields(cfg_cls) if f.name == "_target_"), None
    )
    return target_field is not None and target_field.default not in (
        dataclasses.MISSING,
        None,
    )


def _config_parity_cases() -> list:
    if not _configs_available:
        return []
    cases = []
    for name, cfg_cls in sorted(_discover_leaf_configs().items()):
        if not _has_concrete_target(cfg_cls):
            continue
        if name in _CONFIG_PARITY_UNRESOLVED:
            cases.append(
                pytest.param(
                    name,
                    marks=pytest.mark.skip(reason=_CONFIG_PARITY_UNRESOLVED[name]),
                )
            )
        elif name in _CONFIG_PARITY_KNOWN_GAPS:
            cases.append(
                pytest.param(
                    name,
                    marks=pytest.mark.xfail(
                        reason="pre-existing config/class kwarg-parity gap; see "
                        "CLAUDE.md section 14 (run with -rx for the missing kwargs)",
                        strict=True,
                    ),
                )
            )
        else:
            cases.append(name)
    return cases


def _normalize_default(value):
    """Compare enum members by their string value, case-insensitively."""
    if isinstance(value, enum.Enum):
        value = value.value
    if isinstance(value, str):
        return value.lower()
    return value


def _resolve_parity_target(config_name: str) -> tuple[dict, type, list]:
    """Resolve a Config to the class whose ``__init__`` defines its contract.

    Returns the Config's dataclass fields, the wrapped class and its named
    ``__init__`` parameters; the leading positional parameter is dropped for
    ``_partial_`` configs, which bind it at call time rather than from the
    config. Skips the calling test when the target needs a missing optional
    dependency.
    """
    cfg_cls = _discover_leaf_configs()[config_name]
    fields = {f.name: f for f in dataclasses.fields(cfg_cls)}
    target_path = fields["_target_"].default
    signature_target_path = _CONFIG_PARITY_SIGNATURE_OVERRIDES.get(
        config_name, target_path
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wrapped_cls = _resolve_wrapped_class(signature_target_path)
    except ImportError as err:
        # Resolving a _target_ may import modules that require optional
        # dependencies (e.g. the vLLM weight-sync schemes pull in modules
        # that need `requests`); on a minimal install that is a skip, not
        # a parity failure.
        pytest.skip(
            f"optional dependency missing while resolving "
            f"{config_name} signature target = {signature_target_path!r}: {err}"
        )
    assert wrapped_cls is not None, (
        f"{config_name} signature target = {signature_target_path!r} could not "
        "be resolved to "
        "a class (not a class itself, and not a function with a class "
        "return annotation)."
    )

    params = [
        (pname, param)
        for pname, param in inspect.signature(wrapped_cls.__init__).parameters.items()
        if pname != "self"
    ]
    if (
        fields.get("_partial_") is not None
        and fields["_partial_"].default is True
        and params
    ):
        params = params[1:]
    return fields, wrapped_cls, params


@pytest.mark.skipif(
    not _python_version_compatible, reason="Python 3.10+ required for config system"
)
@pytest.mark.skipif(
    not _configs_available, reason="Config system requires hydra-core and omegaconf"
)
class TestConfigClassParity:
    """Checks that every leaf ``*Config`` dataclass stays in sync with the class it wraps.

    CLAUDE.md section 14 requires every kwarg accepted by a wrapped class's
    ``__init__`` to appear as a Config field with the same default; otherwise a
    user setting that kwarg through Hydra has no effect and the failure is
    silent. This walks every concrete Config dataclass reachable from
    ``torchrl.trainers.algorithms.configs``, resolves the class or factory named
    by its ``_target_``, and asserts every named constructor parameter --
    required or optional -- has a same-named Config field.

    Two deliberate limitations, left as follow-ups:

    - Default-value *equality* between a Config field and the corresponding
      ``__init__`` kwarg is only enforced for the configs listed in
      ``_CONFIG_PARITY_DEFAULTS_CHECKED``; for every other config a default
      that drifts from the constructor's default still passes. The list is
      meant to grow one area at a time, as the allowlist below shrinks.
    - Wrapped ``__init__`` signatures made up purely of ``*args``/``**kwargs``
      expose no named parameters to diff. Known wrappers can point to the class
      that owns their constructor contract through
      ``_CONFIG_PARITY_SIGNATURE_OVERRIDES``. An unmapped wrapper still passes
      vacuously, and a ``**kwargs`` catch-all next to named parameters hides any
      kwarg that is only reachable through it.

    Resolving a ``_target_`` can import optional-dependency modules; when such
    an import fails the case is skipped rather than failed, so the test stays
    green on minimal installs.

    A handful of configs cannot be checked this way (composite or polymorphic
    factories with no single wrapped class, or a ``_target_`` that references a
    class which no longer exists) and are skipped with an explicit reason
    instead of silently passing. A further set of configs have a known,
    pre-existing gap and are marked ``xfail(strict=True)``: fixing one of them
    without removing it from ``_CONFIG_PARITY_KNOWN_GAPS`` turns CI red, which
    is the point -- the allowlist should only shrink.
    """

    @pytest.mark.parametrize("config_name", _config_parity_cases())
    def test_wrapped_class_kwargs_have_config_fields(self, config_name):
        fields, wrapped_cls, params = _resolve_parity_target(config_name)

        missing = [
            pname
            for pname, param in params
            if param.kind
            not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            and not pname.startswith("_")
            and pname not in fields
        ]
        assert not missing, (
            f"{config_name} is missing Config field(s) for "
            f"{wrapped_cls.__name__}.__init__ kwarg(s) {missing}: these can be "
            f"set on {wrapped_cls.__name__} directly but are silently "
            f"unreachable through Hydra. See CLAUDE.md section 14."
        )

    @pytest.mark.parametrize("config_name", sorted(_CONFIG_PARITY_DEFAULTS_CHECKED))
    def test_wrapped_class_kwarg_defaults_match_config(self, config_name):
        fields, wrapped_cls, params = _resolve_parity_target(config_name)

        drift = {
            pname: (fields[pname].default, param.default)
            for pname, param in params
            if pname in fields
            and param.default is not inspect.Parameter.empty
            and fields[pname].default is not dataclasses.MISSING
            and _normalize_default(fields[pname].default)
            != _normalize_default(param.default)
        }
        assert not drift, (
            f"{config_name} default(s) drift from {wrapped_cls.__name__}.__init__ "
            f"as {{field: (config default, constructor default)}} = {drift}: a "
            "Hydra user who leaves the field unset gets different behavior from "
            "a caller of the constructor. See CLAUDE.md section 14."
        )


@pytest.mark.skipif(
    not _python_version_compatible, reason="Python 3.10+ required for config system"
)
@pytest.mark.skipif(
    not _configs_available, reason="Config system requires hydra-core and omegaconf"
)
class TestEnvConfigs:
    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_gym_env_config(self):
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.envs_libs import GymEnvConfig

        cfg = GymEnvConfig(env_name="CartPole-v1")
        assert cfg.env_name == "CartPole-v1"
        assert cfg.backend == "gymnasium"
        assert cfg.from_pixels is False
        instantiate(cfg)

    def test_vmas_env_config(self):
        from torchrl.trainers.algorithms.configs.envs_libs import VmasEnvConfig

        cfg = VmasEnvConfig(
            scenario="balance",
            num_envs=4,
            continuous_actions=True,
            max_steps=100,
            scenario_kwargs={"n_agents": 3},
        )
        assert cfg._target_ == "torchrl.envs.libs.vmas.VmasEnv"
        assert cfg.scenario == "balance"
        assert cfg.scenario_kwargs["n_agents"] == 3

    @pytest.mark.skipif(not _has_vmas, reason="Vmas is not installed")
    def test_vmas_env_config_instantiation(self):
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.envs_libs import VmasEnvConfig

        cfg = VmasEnvConfig(scenario="balance", num_envs=1)
        env = instantiate(cfg)
        assert isinstance(env, VmasEnv)

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    @pytest.mark.parametrize("cls", [ParallelEnv, SerialEnv, AsyncEnvPool])
    def test_batched_env_config(self, cls):
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.envs import BatchedEnvConfig
        from torchrl.trainers.algorithms.configs.envs_libs import GymEnvConfig

        batched_env_type = (
            "parallel"
            if cls == ParallelEnv
            else "serial"
            if cls == SerialEnv
            else "async"
        )
        cfg = BatchedEnvConfig(
            create_env_fn=GymEnvConfig(env_name="CartPole-v1"),
            num_workers=2,
            batched_env_type=batched_env_type,
        )
        env = instantiate(cfg)
        try:
            assert isinstance(env, cls)
        finally:
            env.close(raise_if_closed=False)

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_async_env_shared_exchange_config(self):
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.envs import BatchedEnvConfig
        from torchrl.trainers.algorithms.configs.envs_libs import GymEnvConfig

        cfg = BatchedEnvConfig(
            create_env_fn=GymEnvConfig(env_name="CartPole-v1"),
            num_workers=2,
            batched_env_type="async",
            backend="multiprocessing",
            exchange="shm",
            envs_per_worker=2,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="hydra.utils.instantiate", category=UserWarning
            )
            env = instantiate(cfg)
        try:
            assert isinstance(env, AsyncEnvPool)
            assert env.exchange == "shm"
            assert env.num_workers == 1
        finally:
            env.close(raise_if_closed=False)

    def test_batched_env_config_omegaconf_schema(self):
        from omegaconf import OmegaConf
        from torchrl.trainers.algorithms.configs.envs import BatchedEnvConfig

        config = OmegaConf.structured(BatchedEnvConfig)
        assert config.batched_env_type == "parallel"
        assert config.backend == "threading"
        assert config.stack == "dense"
        assert config.exchange == "queue"
        assert config.worker_affinity is None

        config = OmegaConf.merge(config, {"worker_affinity": [[0, 1], [2, 3]]})
        assert config.worker_affinity == [[0, 1], [2, 3]]
        assert config.envs_per_worker == 1

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("batched_env_type", "invalid"),
            ("backend", "invalid"),
            ("stack", "invalid"),
            ("exchange", "invalid"),
        ],
    )
    def test_batched_env_config_validation(self, field, value):
        from torchrl.trainers.algorithms.configs.envs import make_batched_env

        kwargs = {
            "batched_env_type": "parallel",
            "backend": "threading",
            "stack": "dense",
            "exchange": "queue",
        }
        kwargs[field] = value
        with pytest.raises(ValueError, match=field):
            make_batched_env(lambda: None, 1, **kwargs)


@pytest.mark.skipif(
    not _python_version_compatible, reason="Python 3.10+ required for config system"
)
@pytest.mark.skipif(
    not _configs_available, reason="Config system requires hydra-core and omegaconf"
)
class TestDataConfigs:
    """Test cases for data.py configuration classes."""

    def test_writer_config(self):
        """Test basic WriterConfig."""
        from torchrl.trainers.algorithms.configs.data import WriterConfig

        cfg = WriterConfig()
        assert cfg._target_ == "torchrl.data.replay_buffers.Writer"

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_round_robin_writer_config(self):
        """Test RoundRobinWriterConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import RoundRobinWriterConfig

        cfg = RoundRobinWriterConfig(compilable=True, track_generations=True)
        assert cfg._target_ == "torchrl.data.replay_buffers.RoundRobinWriter"
        assert cfg.compilable is True
        assert cfg.track_generations is True

        # Test instantiation
        writer = instantiate(cfg)
        assert isinstance(writer, RoundRobinWriter)
        assert writer._compilable is True
        assert writer.tracks_generations is True

    def test_sampler_config(self):
        """Test basic SamplerConfig."""
        from torchrl.trainers.algorithms.configs.data import SamplerConfig

        cfg = SamplerConfig()
        assert cfg._target_ == "torchrl.data.replay_buffers.Sampler"

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_random_sampler_config(self):
        """Test RandomSamplerConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import RandomSamplerConfig

        cfg = RandomSamplerConfig()
        assert cfg._target_ == "torchrl.data.replay_buffers.RandomSampler"

        # Test instantiation
        sampler = instantiate(cfg)
        assert isinstance(sampler, RandomSampler)

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_sample_unit_configs(self):
        """Test TransitionConfig, SequenceConfig and SubgoalTripletConfig."""
        from hydra.utils import instantiate
        from torchrl.data.replay_buffers import Sequence, SubgoalTriplet, Transition
        from torchrl.trainers.algorithms.configs.data import (
            SequenceConfig,
            SubgoalTripletConfig,
            TransitionConfig,
        )

        cfg = TransitionConfig()
        assert cfg._target_ == "torchrl.data.replay_buffers.Transition"
        assert isinstance(instantiate(cfg), Transition)

        cfg = SequenceConfig(length=8, episode_boundary="stop")
        assert cfg._target_ == "torchrl.data.replay_buffers.Sequence"
        unit = instantiate(cfg)
        assert isinstance(unit, Sequence)
        assert unit.length == 8
        assert unit.episode_boundary == "stop"
        assert unit.done_key == ("next", "done")

        cfg = SubgoalTripletConfig(goal_discount=None, policy_goal_discount=0.9)
        unit = instantiate(cfg)
        assert isinstance(unit, SubgoalTriplet)
        assert unit.goal_discount is None
        assert unit.policy_goal_discount == 0.9
        assert unit.done_key == ("next", "done")

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_tensor_storage_config(self):
        """Test TensorStorageConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import TensorStorageConfig

        cfg = TensorStorageConfig(max_size=1000, device="cpu", ndim=2, compilable=True)
        assert cfg._target_ == "torchrl.data.replay_buffers.TensorStorage"
        assert cfg.max_size == 1000
        assert cfg.device == "cpu"
        assert cfg.ndim == 2
        assert cfg.compilable is True

        # Test instantiation (requires storage parameter)
        storage_tensor = torch.zeros(1000, 10)
        cfg.storage = storage_tensor
        storage = instantiate(cfg)
        assert isinstance(storage, TensorStorage)
        assert storage.max_size == 1000
        assert storage.ndim == 2

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_tensordict_replay_buffer_config(self):
        """Test TensorDictReplayBufferConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import (
            ListStorageConfig,
            RandomSamplerConfig,
            RoundRobinWriterConfig,
            TensorDictReplayBufferConfig,
        )

        cfg = TensorDictReplayBufferConfig(
            sampler=RandomSamplerConfig(),
            storage=ListStorageConfig(max_size=1000),
            writer=RoundRobinWriterConfig(),
            batch_size=32,
        )
        assert cfg._target_ == "torchrl.data.replay_buffers.TensorDictReplayBuffer"
        assert cfg.batch_size == 32

        # Test instantiation
        buffer = instantiate(cfg)
        assert isinstance(buffer, TensorDictReplayBuffer)
        assert buffer._batch_size == 32

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_list_storage_config(self):
        """Test ListStorageConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import ListStorageConfig

        cfg = ListStorageConfig(max_size=1000, compilable=True)
        assert cfg._target_ == "torchrl.data.replay_buffers.ListStorage"
        assert cfg.max_size == 1000
        assert cfg.compilable is True

        # Test instantiation
        storage = instantiate(cfg)
        assert isinstance(storage, ListStorage)
        assert storage.max_size == 1000

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_replay_buffer_config(self):
        """Test ReplayBufferConfig."""
        from hydra.errors import InstantiationException
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import (
            ListStorageConfig,
            RandomSamplerConfig,
            ReplayBufferConfig,
            RoundRobinWriterConfig,
        )

        # Test with all fields provided
        cfg = ReplayBufferConfig(
            sampler=RandomSamplerConfig(),
            storage=ListStorageConfig(max_size=1000),
            writer=RoundRobinWriterConfig(),
            batch_size=32,
        )
        assert cfg._target_ == "torchrl.data.replay_buffers.ReplayBuffer"
        assert cfg.batch_size == 32

        # Test instantiation
        buffer = instantiate(cfg)
        assert isinstance(buffer, ReplayBuffer)
        assert buffer._batch_size == 32

        # Test with optional fields omitted (new functionality)
        cfg_optional = ReplayBufferConfig()
        assert cfg_optional._target_ == "torchrl.data.replay_buffers.ReplayBuffer"
        assert cfg_optional.sampler is None
        assert cfg_optional.storage is None
        assert cfg_optional.writer is None
        assert cfg_optional.transform is None
        assert cfg_optional.batch_size is None
        assert cfg_optional.transport == "auto"
        assert cfg_optional.transport_options is None
        assert isinstance(instantiate(cfg_optional), ReplayBuffer)

        # Test that transport fields are forwarded to ReplayBuffer.__init__.
        cfg_transport = ReplayBufferConfig(transport="distributed")
        with pytest.raises(
            InstantiationException,
            match="A direct ReplayBuffer only supports transport='auto' or 'direct'",
        ):
            instantiate(cfg_transport)

        cfg_transport_options = ReplayBufferConfig(transport_options={"timeout": 1})
        with pytest.raises(
            InstantiationException,
            match="transport_options are only valid for a remote ReplayBuffer",
        ):
            instantiate(cfg_transport_options)

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_tensordict_replay_buffer_config_optional_fields(self):
        """Test that optional fields can be omitted from TensorDictReplayBuffer config."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import (
            TensorDictReplayBufferConfig,
        )

        cfg = TensorDictReplayBufferConfig()
        assert cfg._target_ == "torchrl.data.replay_buffers.TensorDictReplayBuffer"
        assert cfg.sampler is None
        assert cfg.storage is None
        assert cfg.writer is None
        assert cfg.transform is None
        assert cfg.batch_size is None
        assert isinstance(instantiate(cfg), ReplayBuffer)

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_writer_ensemble_config(self):
        """Test WriterEnsembleConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import (
            RoundRobinWriterConfig,
            WriterEnsembleConfig,
        )

        cfg = WriterEnsembleConfig(
            writers=[RoundRobinWriterConfig(), RoundRobinWriterConfig()], p=[0.5, 0.5]
        )
        assert cfg._target_.endswith("._make_writer_ensemble")
        assert len(cfg.writers) == 2
        assert cfg.p == [0.5, 0.5]

        writer = instantiate(cfg)
        assert isinstance(writer, WriterEnsemble)
        assert len(writer._writers) == 2

    def test_tensor_dict_max_value_writer_config(self):
        """Test TensorDictMaxValueWriterConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import (
            TensorDictMaxValueWriterConfig,
        )

        cfg = TensorDictMaxValueWriterConfig(rank_key="priority", reduction="max")
        assert cfg._target_ == "torchrl.data.replay_buffers.TensorDictMaxValueWriter"
        assert cfg.rank_key == "priority"
        assert cfg.reduction == "max"

        # Test instantiation
        writer = instantiate(cfg)
        assert isinstance(writer, TensorDictMaxValueWriter)

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_tensor_dict_round_robin_writer_config(self):
        """Test TensorDictRoundRobinWriterConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import (
            TensorDictRoundRobinWriterConfig,
        )

        cfg = TensorDictRoundRobinWriterConfig(compilable=True, track_generations=True)
        assert cfg._target_ == "torchrl.data.replay_buffers.TensorDictRoundRobinWriter"
        assert cfg.compilable is True
        assert cfg.track_generations is True

        # Test instantiation
        writer = instantiate(cfg)
        assert isinstance(writer, TensorDictRoundRobinWriter)
        assert writer._compilable is True
        assert writer.tracks_generations is True

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_immutable_dataset_writer_config(self):
        """Test ImmutableDatasetWriterConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import (
            ImmutableDatasetWriterConfig,
        )

        cfg = ImmutableDatasetWriterConfig()
        assert cfg._target_ == "torchrl.data.replay_buffers.ImmutableDatasetWriter"

        # Test instantiation
        writer = instantiate(cfg)
        assert isinstance(writer, ImmutableDatasetWriter)

    @staticmethod
    def _ensemble_buffer(sampler):
        storages = StorageEnsemble(LazyTensorStorage(4), LazyTensorStorage(4))
        for member, storage in enumerate(storages._storages):
            storage.set(
                torch.arange(4),
                TensorDict(
                    member=torch.full((4,), member),
                    step=torch.arange(4),
                    batch_size=[4],
                ),
            )
        return ReplayBufferEnsemble(
            storages=storages,
            samplers=sampler,
            writers=WriterEnsemble(RoundRobinWriter(), RoundRobinWriter()),
            batch_size=8,
        )

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    @pytest.mark.parametrize(
        "strategy,expected_members",
        [
            ({"p": [0.0, 1.0]}, [[1] * 4, [1] * 4]),
            ({"sample_from_all": True}, [[0] * 4, [1] * 4]),
            ({"p": [1.0, 0.0], "num_buffer_sampled": 1}, [[0] * 8]),
            ({"fractions": [0.25, 0.75]}, [0] * 2 + [1] * 6),
        ],
    )
    def test_sampler_ensemble_config(self, strategy, expected_members):
        """A YAML-shaped SamplerEnsembleConfig drives sampling in a buffer ensemble."""
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from torchrl.trainers.algorithms.configs.data import SamplerEnsembleConfig

        cfg = OmegaConf.merge(
            OmegaConf.structured(SamplerEnsembleConfig),
            {
                "samplers": [
                    {"_target_": "torchrl.data.replay_buffers.RandomSampler"},
                    {"_target_": "torchrl.data.replay_buffers.RandomSampler"},
                ],
                **strategy,
            },
        )
        rb = self._ensemble_buffer(instantiate(cfg))
        assert rb.sample()["member"].tolist() == expected_members

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_sampler_ensemble_config_member_samplers(self):
        """Each nested sampler config drives its own ensemble member."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import (
            RandomSamplerConfig,
            SamplerEnsembleConfig,
            SamplerWithoutReplacementConfig,
        )

        cfg = SamplerEnsembleConfig(
            samplers=[SamplerWithoutReplacementConfig(), RandomSamplerConfig()],
            sample_from_all=True,
        )
        rb = self._ensemble_buffer(instantiate(cfg))
        for _ in range(5):
            steps = rb.sample()["step"]
            assert sorted(steps[0].tolist()) == [0, 1, 2, 3]

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_sampler_ensemble_config_conflicting_strategy(self):
        """Hydra surfaces the p / sample_from_all conflict at instantiation."""
        from hydra.errors import InstantiationException
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import (
            RandomSamplerConfig,
            SamplerEnsembleConfig,
        )

        cfg = SamplerEnsembleConfig(
            samplers=[RandomSamplerConfig(), RandomSamplerConfig()],
            p=[0.5, 0.5],
            sample_from_all=True,
        )
        with pytest.raises(InstantiationException, match="sample_from_all"):
            instantiate(cfg)

    def test_prioritized_slice_sampler_config(self):
        """Test PrioritizedSliceSamplerConfig."""
        from torchrl.trainers.algorithms.configs.data import (
            PrioritizedSliceSamplerConfig,
        )

        cfg = PrioritizedSliceSamplerConfig(
            num_slices=10,
            slice_len=None,  # Only set one of num_slices or slice_len
            end_key=("next", "done"),
            traj_key="episode",
            cache_values=True,
            truncated_key=("next", "truncated"),
            strict_length=True,
            compile=False,  # Use bool instead of Union[bool, dict]
            span=False,  # Use bool instead of Union[bool, int, tuple]
            use_gpu=False,  # Use bool instead of Union[torch.device, bool]
            max_capacity=1000,
            alpha=0.7,
            beta=0.9,
            eps=1e-8,
            reduction="max",
        )
        assert cfg._target_ == "torchrl.data.replay_buffers.PrioritizedSliceSampler"
        assert cfg.num_slices == 10
        assert cfg.slice_len is None
        assert cfg.end_key == ("next", "done")
        assert cfg.traj_key == "episode"
        assert cfg.cache_values is True
        assert cfg.truncated_key == ("next", "truncated")
        assert cfg.strict_length is True
        assert cfg.compile is False
        assert cfg.span is False
        assert cfg.use_gpu is False
        assert cfg.max_capacity == 1000
        assert cfg.alpha == 0.7
        assert cfg.beta == 0.9
        assert cfg.eps == 1e-8
        assert cfg.reduction == "max"

        # Test instantiation - use direct instantiation to avoid Union type issues
        sampler = PrioritizedSliceSampler(
            num_slices=10,
            max_capacity=1000,
            alpha=0.7,
            beta=0.9,
            eps=1e-8,
            reduction="max",
        )
        assert isinstance(sampler, PrioritizedSliceSampler)
        assert sampler.num_slices == 10
        assert sampler.alpha == 0.7
        assert sampler.beta == 0.9

    def test_slice_sampler_without_replacement_config(self):
        """Test SliceSamplerWithoutReplacementConfig."""
        from torchrl.trainers.algorithms.configs.data import (
            SliceSamplerWithoutReplacementConfig,
        )

        cfg = SliceSamplerWithoutReplacementConfig(
            num_slices=10,
            slice_len=None,  # Only set one of num_slices or slice_len
            end_key=("next", "done"),
            traj_key="episode",
            cache_values=True,
            truncated_key=("next", "truncated"),
            strict_length=True,
            compile=False,  # Use bool instead of Union[bool, dict]
            span=False,  # Use bool instead of Union[bool, int, tuple]
            use_gpu=False,  # Use bool instead of Union[torch.device, bool]
        )
        assert (
            cfg._target_ == "torchrl.data.replay_buffers.SliceSamplerWithoutReplacement"
        )
        assert cfg.num_slices == 10
        assert cfg.slice_len is None
        assert cfg.end_key == ("next", "done")
        assert cfg.traj_key == "episode"
        assert cfg.cache_values is True
        assert cfg.truncated_key == ("next", "truncated")
        assert cfg.strict_length is True
        assert cfg.compile is False
        assert cfg.span is False
        assert cfg.use_gpu is False

        # Test instantiation - use direct instantiation to avoid Union type issues
        sampler = SliceSamplerWithoutReplacement(num_slices=10)
        assert isinstance(sampler, SliceSamplerWithoutReplacement)
        assert sampler.num_slices == 10

    def test_slice_sampler_config(self):
        """Test SliceSamplerConfig."""
        from torchrl.trainers.algorithms.configs.data import SliceSamplerConfig

        cfg = SliceSamplerConfig(
            num_slices=10,
            slice_len=None,  # Only set one of num_slices or slice_len
            end_key=("next", "done"),
            traj_key="episode",
            step_key="step_count",
            fragmented=False,
            cache_values=True,
            truncated_key=("next", "truncated"),
            strict_length=True,
            compile=False,  # Use bool instead of Union[bool, dict]
            span=False,  # Use bool instead of Union[bool, int, tuple]
            use_gpu=False,  # Use bool instead of Union[torch.device, bool]
        )
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.data._make_slice_sampler"
        )
        assert cfg.num_slices == 10
        assert cfg.slice_len is None
        assert cfg.end_key == ("next", "done")
        assert cfg.traj_key == "episode"
        assert cfg.step_key == "step_count"
        assert cfg.fragmented is False
        assert cfg.cache_values is True
        assert cfg.truncated_key == ("next", "truncated")
        assert cfg.strict_length is True
        assert cfg.compile is False
        assert cfg.span is False
        assert cfg.use_gpu is False

        # Test instantiation - use direct instantiation to avoid Union type issues
        sampler = SliceSampler(num_slices=10)
        assert isinstance(sampler, SliceSampler)
        assert sampler.num_slices == 10

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_slice_sampler_structured_config_instantiation(self):
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import SliceSamplerConfig

        sampler = instantiate(
            SliceSamplerConfig(
                num_slices=2,
                output_layout="batch_time",
                end_key=["next", "done"],
                truncated_key=["next", "truncated"],
                init_key=["metadata", "is_init"],
                slice_end_key=("metadata", "slice_end"),
                time_dim_name="sequence",
            )
        )

        assert sampler.output_layout == "batch_time"
        assert sampler.end_key == ("next", "done")
        assert sampler.end_keys is None
        assert sampler.truncated_key == ("next", "truncated")
        assert sampler.init_key == ("metadata", "is_init")
        assert sampler.slice_end_key == ("metadata", "slice_end")
        assert sampler.time_dim_name == "sequence"

        sampler_with_end_keys = instantiate(
            SliceSamplerConfig(num_slices=2, end_keys=[["next", "done"]])
        )
        assert sampler_with_end_keys.end_keys == (("next", "done"),)

    def test_streaming_slice_sampler_config(self):
        """Test StreamingSliceSamplerConfig."""
        from torchrl.trainers.algorithms.configs.data import StreamingSliceSamplerConfig

        cfg = StreamingSliceSamplerConfig(slice_len=8, traj_key="episode")

        assert cfg._target_ == "torchrl.data.replay_buffers.StreamingSliceSampler"
        assert cfg.slice_len == 8
        sampler = StreamingSliceSampler(slice_len=cfg.slice_len, traj_key=cfg.traj_key)
        assert sampler.slice_len == 8
        assert sampler.traj_key == "episode"

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_prioritized_sampler_config(self):
        """Test PrioritizedSamplerConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import PrioritizedSamplerConfig

        cfg = PrioritizedSamplerConfig(
            max_capacity=1000, alpha=0.7, beta=0.9, eps=1e-8, reduction="max"
        )
        assert cfg._target_ == "torchrl.data.replay_buffers.PrioritizedSampler"
        assert cfg.max_capacity == 1000
        assert cfg.alpha == 0.7
        assert cfg.beta == 0.9
        assert cfg.eps == 1e-8
        assert cfg.reduction == "max"

        # Test instantiation
        sampler = instantiate(cfg)
        assert isinstance(sampler, PrioritizedSampler)
        assert sampler._max_capacity == 1000
        assert sampler._alpha == 0.7
        assert sampler._beta == 0.9
        assert sampler._eps == 1e-8
        assert sampler.reduction == "max"

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_sampler_without_replacement_config(self):
        """Test SamplerWithoutReplacementConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import (
            SamplerWithoutReplacementConfig,
        )

        cfg = SamplerWithoutReplacementConfig(drop_last=True, shuffle=False)
        assert cfg._target_ == "torchrl.data.replay_buffers.SamplerWithoutReplacement"
        assert cfg.drop_last is True
        assert cfg.shuffle is False

        # Test instantiation
        sampler = instantiate(cfg)
        assert isinstance(sampler, SamplerWithoutReplacement)
        assert sampler.drop_last is True
        assert sampler.shuffle is False

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_storage_ensemble_writer_config(self):
        """Test StorageEnsembleWriterConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import (
            RoundRobinWriterConfig,
            StorageEnsembleWriterConfig,
        )

        cfg = StorageEnsembleWriterConfig(
            writers=[RoundRobinWriterConfig(), RoundRobinWriterConfig()], p=[0.5, 0.5]
        )
        assert cfg._target_.endswith("._make_writer_ensemble")
        assert len(cfg.writers) == 2
        assert cfg.p == [0.5, 0.5]
        assert cfg.writers[0]._target_ == "torchrl.data.replay_buffers.RoundRobinWriter"

        writer = instantiate(cfg)
        assert isinstance(writer, WriterEnsemble)
        assert len(writer._writers) == 2

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_lazy_stack_storage_config(self):
        """Test LazyStackStorageConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import LazyStackStorageConfig

        cfg = LazyStackStorageConfig(max_size=1000, compilable=True, stack_dim=1)
        assert cfg._target_ == "torchrl.data.replay_buffers.LazyStackStorage"
        assert cfg.max_size == 1000
        assert cfg.compilable is True
        assert cfg.stack_dim == 1

        # Test instantiation
        storage = instantiate(cfg)
        assert isinstance(storage, LazyStackStorage)
        assert storage.max_size == 1000
        assert storage.stack_dim == 1

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_storage_ensemble_config(self):
        """Test StorageEnsembleConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import (
            ListStorageConfig,
            StorageEnsembleConfig,
        )

        cfg = StorageEnsembleConfig(
            storages=[ListStorageConfig(max_size=100), ListStorageConfig(max_size=200)],
        )
        storage = instantiate(cfg)
        assert isinstance(storage, StorageEnsemble)
        assert storage.max_size == 300
        assert [member.max_size for member in storage._storages] == [100, 200]

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_lazy_memmap_storage_config(self):
        """Test LazyMemmapStorageConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import LazyMemmapStorageConfig

        cfg = LazyMemmapStorageConfig(
            max_size=1000, device="cpu", ndim=2, compilable=True
        )
        assert cfg._target_ == "torchrl.data.replay_buffers.LazyMemmapStorage"
        assert cfg.max_size == 1000
        assert cfg.device == "cpu"
        assert cfg.ndim == 2
        assert cfg.compilable is True

        # Test instantiation
        storage = instantiate(cfg)
        assert isinstance(storage, LazyMemmapStorage)
        assert storage.max_size == 1000
        assert storage.ndim == 2

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_lazy_tensor_storage_config(self):
        """Test LazyTensorStorageConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.data import LazyTensorStorageConfig

        cfg = LazyTensorStorageConfig(
            max_size=1000, device="cpu", ndim=2, compilable=True
        )
        assert cfg._target_ == "torchrl.data.replay_buffers.LazyTensorStorage"
        assert cfg.max_size == 1000
        assert cfg.device == "cpu"
        assert cfg.ndim == 2
        assert cfg.compilable is True

        # Test instantiation
        storage = instantiate(cfg)
        assert isinstance(storage, LazyTensorStorage)
        assert storage.max_size == 1000
        assert storage.ndim == 2

    def test_storage_config(self):
        """Test StorageConfig."""
        from torchrl.trainers.algorithms.configs.data import StorageConfig

        cfg = StorageConfig()
        # This is a base class, so it should have a _target_
        assert hasattr(cfg, "_target_")
        assert cfg._target_ == "torchrl.data.replay_buffers.Storage"

    def test_complex_replay_buffer_configuration(self):
        """Test a complex replay buffer configuration with all components."""
        from torchrl.trainers.algorithms.configs.data import (
            LazyMemmapStorageConfig,
            PrioritizedSliceSamplerConfig,
            TensorDictReplayBufferConfig,
            TensorDictRoundRobinWriterConfig,
        )

        # Create a complex configuration
        cfg = TensorDictReplayBufferConfig(
            sampler=PrioritizedSliceSamplerConfig(
                num_slices=10,
                slice_len=5,
                max_capacity=1000,
                alpha=0.7,
                beta=0.9,
                compile=False,  # Use bool instead of Union[bool, dict]
                span=False,  # Use bool instead of Union[bool, int, tuple]
                use_gpu=False,  # Use bool instead of Union[torch.device, bool]
            ),
            storage=LazyMemmapStorageConfig(max_size=1000, device="cpu", ndim=2),
            writer=TensorDictRoundRobinWriterConfig(compilable=True),
            batch_size=64,
        )

        assert cfg._target_ == "torchrl.data.replay_buffers.TensorDictReplayBuffer"
        assert cfg.batch_size == 64

        # Test instantiation - use direct instantiation to avoid Union type issues
        sampler = PrioritizedSliceSampler(
            num_slices=10, max_capacity=1000, alpha=0.7, beta=0.9
        )
        storage = LazyMemmapStorage(max_size=1000, device=torch.device("cpu"), ndim=2)
        writer = TensorDictRoundRobinWriter(compilable=True)

        buffer = TensorDictReplayBuffer(
            sampler=sampler, storage=storage, writer=writer, batch_size=64
        )

        assert isinstance(buffer, TensorDictReplayBuffer)
        assert isinstance(buffer._sampler, PrioritizedSliceSampler)
        assert isinstance(buffer._storage, LazyMemmapStorage)
        assert isinstance(buffer._writer, TensorDictRoundRobinWriter)
        assert buffer._batch_size == 64
        assert buffer._sampler.num_slices == 10
        assert buffer._sampler.alpha == 0.7
        assert buffer._sampler.beta == 0.9
        assert buffer._storage.max_size == 1000
        assert buffer._storage.ndim == 2
        assert buffer._writer._compilable is True


@pytest.mark.skipif(
    not _python_version_compatible, reason="Python 3.10+ required for config system"
)
@pytest.mark.skipif(
    not _configs_available, reason="Config system requires hydra-core and omegaconf"
)
class TestModuleConfigs:
    """Test cases for modules.py configuration classes."""

    @pytest.mark.skipif(not _configs_available, reason="Hydra is not installed")
    def test_controller_deployment_from_config(self):
        policy = TensorDictModule(
            torch.nn.Identity(),
            in_keys=[("decision", "command")],
            out_keys=[("motor", "output")],
        )
        controller = instantiate_config(
            algorithm_configs.LowLevelControllerConfig(
                state_key=["state", "low"],
                policy_action_key=["motor", "output"],
                decision_spec={
                    "_target_": "torchrl.data.Composite",
                    "decision": {
                        "_target_": "torchrl.data.Composite",
                        "command": {
                            "_target_": "torchrl.data.Bounded",
                            "low": 0,
                            "high": 1,
                            "shape": [1],
                        },
                    },
                },
            ),
            policy=policy,
        )
        env = instantiate_config(
            algorithm_configs.ClosedLoopMultiActionConfig(
                steps=2,
                _target_="torchrl.envs.transforms.ClosedLoopMultiAction.from_env",
            ),
            env=CountingEnv(),
            controller=controller,
        )
        td = env.reset().set(("decision", "command"), torch.ones(1))
        transition = env.step(td)
        assert transition["next", "observation"].item() == 2
        assert not transition["next", "state", "low", "is_init"].any()
        assert env.action_key == ("decision", "command")
        env.close()

    def test_network_config(self):
        """Test basic NetworkConfig."""
        from torchrl.trainers.algorithms.configs.modules import NetworkConfig

        cfg = NetworkConfig()
        # This is a base class, so it should not have a _target_
        assert not hasattr(cfg, "_target_")

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_mlp_config(self):
        """Test MLPConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.modules import MLPConfig

        cfg = MLPConfig(
            in_features=10,
            out_features=5,
            depth=2,
            num_cells=32,
            activation_class=ActivationConfig(_target_="torch.nn.ReLU", _partial_=True),
            dropout=0.1,
            bias_last_layer=True,
            single_bias_last_layer=False,
            layer_class=LayerConfig(_target_="torch.nn.Linear", _partial_=True),
            activate_last_layer=False,
            device="cpu",
        )
        assert cfg._target_ == "torchrl.modules.MLP"
        assert cfg.in_features == 10
        assert cfg.out_features == 5
        assert cfg.depth == 2
        assert cfg.num_cells == 32
        assert cfg.activation_class._target_ == "torch.nn.ReLU"
        assert cfg.dropout == 0.1
        assert cfg.bias_last_layer is True
        assert cfg.single_bias_last_layer is False
        assert cfg.layer_class._target_ == "torch.nn.Linear"
        assert cfg.activate_last_layer is False
        assert cfg.device == "cpu"

        mlp = instantiate(cfg)
        assert isinstance(mlp, MLP)
        mlp(torch.randn(10, 10))
        # Note: instantiate() has issues with string class names for MLP
        # This is a known limitation - the MLP constructor expects actual classes

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_tdmpc2_mlp_config(self):
        """Test TdMpc2MLPConfig."""
        from hydra.core.config_store import ConfigStore
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs import TdMpc2MLPConfig

        cfg = TdMpc2MLPConfig(
            in_features=10,
            out_features=5,
            depth=2,
            num_cells=32,
            device="cpu",
        )
        network = instantiate(cfg)

        assert isinstance(network, MLP)
        assert isinstance(network[-2], torch.nn.Mish)
        assert isinstance(network[-1], torch.nn.Linear)
        assert network(torch.randn(3, 10)).shape == (3, 5)
        assert all(parameter.device.type == "cpu" for parameter in network.parameters())

        registered = ConfigStore.instance().load("network/tdmpc2_mlp.yaml")
        assert registered.node["_target_"] == cfg._target_

        configured = instantiate(
            TdMpc2MLPConfig(
                in_features=10,
                out_features=8,
                depth=2,
                num_cells=16,
                dropout=0.1,
                output_activation={
                    "_target_": "torch.nn.Tanh",
                },
                device="cpu",
            )
        )
        assert isinstance(configured, MLP)
        assert isinstance(configured[-1], torch.nn.Tanh)
        assert [
            module.p for module in configured if isinstance(module, torch.nn.Dropout)
        ] == [0.1, 0.0]
        assert configured(torch.randn(3, 10)).shape == (3, 8)

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_tdmpc2_world_model_config(self):
        """Test TdMpc2WorldModelConfig."""
        from hydra.core.config_store import ConfigStore
        from hydra.utils import instantiate
        from torchrl.modules import WorldModel
        from torchrl.trainers.algorithms.configs import TdMpc2WorldModelConfig

        cfg = TdMpc2WorldModelConfig(
            observation_dim=7,
            action_dim=3,
            latent_dim=16,
            encoder_dim=11,
            encoder_depth=1,
            mlp_dim=13,
            simnorm_dim=4,
            num_bins=5,
            observation_key=["agent", "observation"],
            action_key=["agent", "action"],
            latent_key=["agent", "latent"],
            reward_logits_key=["agent", "reward_logits"],
        )
        world_model = instantiate(cfg)

        assert isinstance(world_model, WorldModel)
        assert world_model.encoder.in_keys == [("agent", "observation")]
        assert world_model.encoder.out_keys == [("agent", "latent")]
        assert world_model.dynamics.in_keys == [
            ("agent", "latent"),
            ("agent", "action"),
        ]
        assert world_model.dynamics.out_keys == [("next", "agent", "latent")]
        assert world_model.reward_head.in_keys == [
            ("agent", "latent"),
            ("agent", "action"),
        ]
        assert world_model.reward_head.out_keys == [("next", "agent", "reward_logits")]

        batch_shape = torch.Size((2, 3))
        td = TensorDict(
            {
                ("agent", "observation"): torch.randn(*batch_shape, 7),
                ("agent", "action"): torch.randn(*batch_shape, 3),
            },
            batch_size=batch_shape,
        )
        out = world_model(td)

        assert out["agent", "latent"].shape == (*batch_shape, 16)
        assert out["next", "agent", "latent"].shape == (*batch_shape, 16)
        assert out["next", "agent", "reward_logits"].shape == (
            *batch_shape,
            5,
        )
        assert torch.count_nonzero(out["next", "agent", "reward_logits"]) == 0

        registered = ConfigStore.instance().load("model/tdmpc2_world_model.yaml")
        assert registered.node["_target_"] == cfg._target_

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_tdmpc2_policy_prior_config(self):
        """Test TdMpc2PolicyPriorConfig."""
        from hydra.core.config_store import ConfigStore
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs import TdMpc2PolicyPriorConfig

        cfg = TdMpc2PolicyPriorConfig(
            latent_dim=16,
            action_dim=3,
            mlp_dim=13,
        )
        policy_prior = instantiate(cfg)

        assert isinstance(policy_prior, TensorDictModule)
        assert policy_prior.in_keys == ["latent"]
        assert policy_prior.out_keys == [
            "action",
            "mean",
            "log_std",
            "entropy",
            "scaled_entropy",
        ]
        output = policy_prior(TensorDict({"latent": torch.randn(2, 16)}, [2]))
        assert output["action"].shape == (2, 3)

        registered = ConfigStore.instance().load("model/tdmpc2_policy_prior.yaml")
        assert registered.node["_target_"] == cfg._target_

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_tdmpc2_q_ensemble_config(self):
        """Test TdMpc2QEnsembleConfig."""
        from hydra.core.config_store import ConfigStore
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.modules import TdMpc2QEnsembleConfig

        cfg = TdMpc2QEnsembleConfig(
            latent_dim=16,
            action_dim=3,
            mlp_dim=13,
            num_q=5,
            num_bins=5,
        )
        q_ensemble = instantiate(cfg)

        assert isinstance(q_ensemble, TdMpc2QEnsemble)
        assert q_ensemble.in_keys == ["latent", "action"]
        assert q_ensemble.out_keys == ["q_logits"]
        assert q_ensemble.q_value_key == "q_value"
        batch_shape = torch.Size((2, 3))
        td = TensorDict(
            {
                "latent": torch.randn(*batch_shape, 16),
                "action": torch.randn(*batch_shape, 3),
            },
            batch_size=batch_shape,
        )
        output = q_ensemble(td)
        assert output["q_logits"].shape == (*batch_shape, 5, 5)

        torch.manual_seed(0)
        output = q_ensemble.reduce(output, reduction="min")
        assert output["q_value"].shape == (*batch_shape, 1)

        registered = ConfigStore.instance().load("model/tdmpc2_q_ensemble.yaml")
        assert registered.node["_target_"] == cfg._target_

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_tdmpc2_planner_config(self):
        """Test TdMpc2PlannerConfig."""
        from hydra.core.config_store import ConfigStore
        from hydra.utils import instantiate
        from torchrl.modules import TdMpc2Planner
        from torchrl.trainers.algorithms.configs.modules import (
            TdMpc2PlannerConfig,
            TdMpc2PolicyPriorConfig,
            TdMpc2QEnsembleConfig,
            TdMpc2WorldModelConfig,
        )

        world_model = instantiate(
            TdMpc2WorldModelConfig(
                observation_dim=5,
                action_dim=2,
                latent_dim=8,
                encoder_dim=12,
                mlp_dim=16,
                simnorm_dim=4,
                num_bins=5,
            )
        )
        policy_prior = instantiate(
            TdMpc2PolicyPriorConfig(latent_dim=8, action_dim=2, mlp_dim=16)
        )
        q_ensemble = instantiate(
            TdMpc2QEnsembleConfig(
                latent_dim=8,
                action_dim=2,
                mlp_dim=16,
                num_q=2,
                num_bins=5,
                dropout=0.0,
            )
        )
        cfg = TdMpc2PlannerConfig(
            world_model=world_model,
            policy_prior=policy_prior,
            q_ensemble=q_ensemble,
            horizon=2,
            discount=0.97,
            num_samples=4,
            num_elites=2,
            num_pi_trajs=0,
            iterations=1,
        )
        planner = instantiate(cfg)
        assert isinstance(planner, TdMpc2Planner)
        assert planner.world_model is world_model
        assert planner.policy_prior is policy_prior
        assert planner.q_ensemble is q_ensemble
        registered = ConfigStore.instance().load("model/tdmpc2_planner.yaml")
        assert registered.node["_target_"] == cfg._target_

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    @pytest.mark.parametrize(("out_features", "expected_features"), [(4, 4), (None, 8)])
    def test_dreamer_v3_mlp_config(self, out_features, expected_features):
        """Test DreamerV3MLPConfig."""
        from hydra.utils import instantiate

        cfg = DreamerV3MLPConfig(
            in_features=6,
            out_features=out_features,
            depth=2,
            num_cells=8,
            outscale=0.25,
            norm_eps=1e-5,
            device="cpu",
        )
        module = instantiate(cfg)
        assert isinstance(module, DreamerV3MLP)
        output = module(torch.randn(3, 2), torch.randn(3, 4))
        assert output.shape == (3, expected_features)

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_dreamer_v3_discrete_actor_nested_config(self):
        options = {
            "in_features": 12,
            "out_features": 3,
            "depth": 2,
            "num_cells": 16,
            "norm_eps": 1e-5,
            "unimix": 0.2,
            "device": "cpu",
        }
        configured = instantiate_config(
            algorithm_configs.DreamerV3DiscreteActorConfig(
                **options,
                in_keys=[["latent", "state"], ["latent", "belief"]],
                action_key=["policy", "action"],
                logits_key=["policy", "logits"],
                log_prob_key=["policy", "log_prob"],
            )
        )
        actor = DreamerV3DiscreteActor(**options)
        actor.load_state_dict(configured.state_dict())
        data = TensorDict(
            {"state": torch.randn(4, 8), "belief": torch.randn(4, 4)}, [4]
        )
        expected = actor.get_dist(data.clone())
        torch.manual_seed(0)
        actual = configured(TensorDict({"latent": data}, [4]))
        torch.testing.assert_close(
            actual["policy", "logits"].softmax(-1), expected.probs
        )
        torch.testing.assert_close(
            actual["policy", "log_prob"], expected.log_prob(actual["policy", "action"])
        )

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_rssm_state_estimator_nested_config(self):
        prior = RSSMPriorV3(
            action_shape=(2,),
            action_dim=2,
            hidden_dim=8,
            rnn_hidden_dim=8,
            num_categoricals=2,
            num_classes=4,
        )
        posterior = RSSMPosteriorV3(
            hidden_dim=8,
            rnn_hidden_dim=8,
            num_categoricals=2,
            num_classes=4,
            obs_embed_dim=6,
        )
        names = ["state", "belief", "previous_action", "encoded_latents", "is_init"]
        configured = instantiate_config(
            algorithm_configs.RSSMStateEstimatorV3Config(
                in_keys=[["input", name] for name in names],
                out_keys=[["output", "state"], ["output", "belief"]],
            ),
            prior=prior,
            posterior=posterior,
        )
        data = TensorDict(
            {
                "state": torch.randn(2, 8),
                "belief": torch.randn(2, 8),
                "previous_action": torch.randn(2, 2),
                "encoded_latents": torch.randn(2, 6),
                "is_init": torch.tensor([True, False]),
            },
            [2],
        )
        torch.manual_seed(1)
        expected = RSSMStateEstimatorV3(prior, posterior)(data.clone())
        torch.manual_seed(1)
        actual = configured(TensorDict({"input": data}, [2]))
        torch.testing.assert_close(actual["output", "state"], expected["state"])
        torch.testing.assert_close(actual["output", "belief"], expected["belief"])

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_dreamer_v3_image_configs(self):
        encoder = instantiate_config(
            algorithm_configs.DreamerV3ImageEncoderConfig(depth=4, mults=[1, 2])
        )
        decoder = instantiate_config(
            algorithm_configs.DreamerV3ImageDecoderConfig(
                in_features=128,
                image_shape=[3, 16, 16],
                depth=4,
                mults=[1, 2],
                num_blocks=2,
            )
        )
        image = torch.rand(2, 3, 16, 16)
        output = decoder(encoder(image))
        assert output.shape == image.shape
        (output - image).square().mean().backward()
        assert all(parameter.grad is not None for parameter in encoder.parameters())

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_convnet_config(self):
        """Test ConvNetConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.modules import (
            ActivationConfig,
            AggregatorConfig,
            ConvNetConfig,
        )

        cfg = ConvNetConfig(
            in_features=3,
            depth=2,
            num_cells=[32, 64],
            kernel_sizes=[3, 5],
            strides=[1, 2],
            paddings=[1, 2],
            activation_class=ActivationConfig(_target_="torch.nn.ReLU", _partial_=True),
            bias_last_layer=True,
            aggregator_class=AggregatorConfig(
                _target_="torchrl.modules.models.utils.SquashDims", _partial_=True
            ),
            squeeze_output=False,
            device="cpu",
        )
        assert cfg._target_ == "torchrl.modules.ConvNet"
        assert cfg.in_features == 3
        assert cfg.depth == 2
        assert cfg.num_cells == [32, 64]
        assert cfg.kernel_sizes == [3, 5]
        assert cfg.strides == [1, 2]
        assert cfg.paddings == [1, 2]
        assert cfg.activation_class._target_ == "torch.nn.ReLU"
        assert cfg.bias_last_layer is True
        assert (
            cfg.aggregator_class._target_ == "torchrl.modules.models.utils.SquashDims"
        )
        assert cfg.squeeze_output is False
        assert cfg.device == "cpu"

        convnet = instantiate(cfg)
        assert isinstance(convnet, ConvNet)
        convnet(torch.randn(1, 3, 32, 32))  # Test forward pass

    def test_tensor_dict_module_config(self):
        """Test TensorDictModuleConfig."""
        from torchrl.trainers.algorithms.configs.modules import (
            MLPConfig,
            TensorDictModuleConfig,
        )

        cfg = TensorDictModuleConfig(
            module=MLPConfig(in_features=10, out_features=10, depth=2, num_cells=32),
            in_keys=["observation"],
            out_keys=["action"],
        )
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.modules._make_tensordict_module"
        )
        assert cfg.module._target_ == "torchrl.modules.MLP"
        assert cfg.in_keys == ["observation"]
        assert cfg.out_keys == ["action"]
        # Note: We can't test instantiation due to missing tensordict dependency

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_tanh_normal_model_config(self):
        """Test TanhNormalModelConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.modules import (
            MLPConfig,
            TanhNormalModelConfig,
        )

        network_cfg = MLPConfig(in_features=10, out_features=10, depth=2, num_cells=32)
        cfg = TanhNormalModelConfig(
            network=network_cfg,
            eval_mode=True,
            extract_normal_params=True,
            in_keys=["observation"],
            param_keys=["loc", "scale"],
            out_keys=["action"],
            exploration_type="RANDOM",
            return_log_prob=True,
        )
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.modules._make_tanh_normal_model"
        )
        assert cfg.network == network_cfg
        assert cfg.eval_mode is True
        assert cfg.extract_normal_params is True
        assert cfg.in_keys == ["observation"]
        assert cfg.param_keys == ["loc", "scale"]
        assert cfg.out_keys == ["action"]
        assert cfg.exploration_type == "RANDOM"
        assert cfg.return_log_prob is True
        instantiate(cfg)

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_tanh_normal_model_config_defaults(self):
        """Test TanhNormalModelConfig with default values."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.modules import (
            MLPConfig,
            TanhNormalModelConfig,
        )

        network_cfg = MLPConfig(in_features=10, out_features=10, depth=2, num_cells=32)
        cfg = TanhNormalModelConfig(network=network_cfg)

        # Test that defaults are set in __post_init__
        assert cfg.in_keys == ["observation"]
        assert cfg.param_keys == ["loc", "scale"]
        assert cfg.out_keys == ["action"]
        assert cfg.extract_normal_params is True
        assert cfg.return_log_prob is False
        assert cfg.exploration_type == "RANDOM"
        instantiate(cfg)

    @pytest.mark.parametrize("bounds", [(-2.0, 2.0), ([-2.0], [2.0])])
    def test_tanh_normal_model_config_bounds(self, bounds):
        # low/high must reach the TanhNormal support; the default stays [-1, 1]
        from hydra.utils import instantiate
        from tensordict import TensorDict
        from torchrl.trainers.algorithms.configs.modules import (
            MLPConfig,
            TanhNormalModelConfig,
        )

        low, high = bounds
        network_cfg = MLPConfig(in_features=3, out_features=2, depth=1, num_cells=8)
        td = TensorDict({"observation": torch.randn(4, 3)}, [4])
        dist = instantiate(TanhNormalModelConfig(network=network_cfg)).get_dist(td)
        assert dist.low == -1.0 and dist.high == 1.0
        dist = instantiate(
            TanhNormalModelConfig(network=network_cfg, low=low, high=high)
        ).get_dist(td)
        torch.testing.assert_close(dist.low, torch.as_tensor(low))
        torch.testing.assert_close(dist.high, torch.as_tensor(high))
        assert dist.sample((256,)).abs().max() <= 2.0
        assert dist.tanh_loc is False
        dist = instantiate(
            TanhNormalModelConfig(network=network_cfg, tanh_loc=True)
        ).get_dist(td)
        assert dist.tanh_loc is True

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_tensordict_sequential_config(self):
        """Test TensorDictSequentialConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.modules import (
            MLPConfig,
            TensorDictModuleConfig,
            TensorDictSequentialConfig,
        )

        cfg = TensorDictSequentialConfig(
            modules=[
                TensorDictModuleConfig(
                    module=MLPConfig(
                        in_features=10, out_features=10, depth=2, num_cells=32
                    ),
                    in_keys=["observation"],
                    out_keys=["hidden"],
                ),
                TensorDictModuleConfig(
                    module=MLPConfig(
                        in_features=10, out_features=5, depth=2, num_cells=32
                    ),
                    in_keys=["hidden"],
                    out_keys=["action"],
                ),
            ],
            partial_tolerant=False,
            selected_out_keys=None,
            inplace=None,
        )
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.modules._make_tensordict_sequential"
        )
        assert cfg.modules is not None
        assert len(cfg.modules) == 2
        assert cfg.partial_tolerant is False
        assert cfg.selected_out_keys is None
        assert cfg.inplace is None

        seq = instantiate(cfg)
        assert isinstance(seq, TensorDictSequential)
        assert len(seq.module) == 2
        assert all(isinstance(m, TensorDictModule) for m in seq.module)
        assert seq.in_keys == ["observation"]
        assert "action" in seq.out_keys

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_tanh_module_config(self):
        """Test TanhModuleConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.modules import TanhModuleConfig

        cfg = TanhModuleConfig(
            in_keys=["action"],
            out_keys=["action"],
            low=-1.0,
            high=1.0,
            clamp=False,
        )
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.modules._make_tanh_module"
        )
        assert cfg.in_keys == ["action"]
        assert cfg.out_keys == ["action"]
        assert cfg.low == -1.0
        assert cfg.high == 1.0
        assert cfg.clamp is False

        # Test instantiation
        tanh_module = instantiate(cfg)
        assert isinstance(tanh_module, TanhModule)
        assert tanh_module.in_keys == ["action"]
        assert tanh_module.out_keys == ["action"]

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_value_model_config(self):
        """Test ValueModelConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.modules import (
            MLPConfig,
            ValueModelConfig,
        )

        network_cfg = MLPConfig(in_features=10, out_features=1, depth=2, num_cells=32)
        cfg = ValueModelConfig(network=network_cfg)
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.modules._make_value_model"
        )
        assert cfg.network == network_cfg

        # Test instantiation - this should work now with the new config structure
        value_model = instantiate(cfg)
        assert isinstance(value_model, ValueOperator)
        assert isinstance(value_model.module, MLP)
        assert value_model.module.in_features == 10
        assert value_model.module.out_features == 1

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_qvalue_model_config(self):
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.modules import (
            MLPConfig,
            QValueModelConfig,
        )

        network = MLPConfig(in_features=4, out_features=2, depth=2, num_cells=64)
        cfg = QValueModelConfig(
            network=network,
            in_keys=["observation"],
            action_space="one-hot",
            action_key=("agent", "action"),
            action_value_key=("agent", "action_value"),
            chosen_action_value_key=("agent", "chosen_action_value"),
        )
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.modules._make_qvalue_model"
        )
        assert cfg.action_space == "one-hot"

        actor = instantiate(cfg)
        assert actor.module[1].out_keys == [
            ("agent", "action"),
            ("agent", "action_value"),
            ("agent", "chosen_action_value"),
        ]

    def test_qmixer_network_config(self):
        from torchrl.trainers.algorithms.configs.modules import QMixerNetworkConfig

        cfg = QMixerNetworkConfig(state_shape=[8], n_agents=3)
        assert cfg._target_ == "torchrl.modules.models.multiagent.QMixer"
        assert cfg.mixing_embed_dim == 32

    def test_vdn_network_config(self):
        from torchrl.trainers.algorithms.configs.modules import VDNMixerNetworkConfig

        cfg = VDNMixerNetworkConfig(n_agents=3)
        assert cfg._target_ == "torchrl.modules.models.multiagent.VDNMixer"

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_additive_gaussian_module_config(self):
        """Test AdditiveGaussianModuleConfig."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.modules import (
            AdditiveGaussianModuleConfig,
        )

        cfg = AdditiveGaussianModuleConfig(
            spec=None,
            sigma_init=1.0,
            sigma_end=0.1,
            annealing_num_steps=1000,
            mean=0.0,
            std=0.1,
            action_key="action",
        )
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.modules._make_additive_gaussian_module"
        )
        assert cfg.spec is None
        assert cfg.sigma_init == 1.0
        assert cfg.sigma_end == 0.1
        assert cfg.action_key == "action"

        module = instantiate(cfg)
        assert isinstance(module, AdditiveGaussianModule)
        assert module._spec is None
        assert module.action_key == "action"


@pytest.mark.skipif(
    not _python_version_compatible, reason="Python 3.10+ required for config system"
)
@pytest.mark.skipif(
    not _configs_available, reason="Config system requires hydra-core and omegaconf"
)
class TestCollectorsConfig:
    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_generic_collector_backend_fields(self):
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.collectors import CollectorConfig
        from torchrl.trainers.algorithms.configs.envs_libs import GymEnvConfig

        cfg = CollectorConfig(
            create_env_fn=GymEnvConfig(env_name="Pendulum-v1"),
            backend="process",
            num_collectors=1,
            sync=True,
            frames_per_batch=10,
            total_frames=10,
        )
        collector = instantiate(cfg)
        try:
            assert isinstance(collector, MultiSyncCollector)
            assert next(iter(collector)).numel() == 10
        finally:
            collector.shutdown()

    @pytest.mark.parametrize("collector", ["multi_sync", "multi_async"])
    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_multi_collector_config_without_policy(self, collector):
        """Leaving ``policy`` unset falls back to a random policy, as in the constructor."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.collectors import (
            MultiAsyncCollectorConfig,
            MultiSyncCollectorConfig,
        )
        from torchrl.trainers.algorithms.configs.envs_libs import GymEnvConfig

        cfg_cls = {
            "multi_sync": MultiSyncCollectorConfig,
            "multi_async": MultiAsyncCollectorConfig,
        }[collector]
        cfg = cfg_cls(
            create_env_fn=[GymEnvConfig(env_name="Pendulum-v1")],
            frames_per_batch=10,
            total_frames=10,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="SharedMemWeightSyncScheme was created without",
                category=FutureWarning,
            )
            collector_instance = instantiate(cfg)
        try:
            assert next(iter(collector_instance)).numel() == 10
        finally:
            collector_instance.shutdown(timeout=10)

    @pytest.mark.parametrize("env_cfg_type", ["dataclass", "dictconfig"])
    @pytest.mark.parametrize("collector", ["multi_sync", "multi_async"])
    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_multi_collector_config_single_env(self, collector, env_cfg_type):
        """A single env config plus ``num_workers`` is shared by every worker."""
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from torchrl.trainers.algorithms.configs.collectors import (
            MultiAsyncCollectorConfig,
            MultiSyncCollectorConfig,
        )
        from torchrl.trainers.algorithms.configs.envs_libs import GymEnvConfig

        cfg_cls = {
            "multi_sync": MultiSyncCollectorConfig,
            "multi_async": MultiAsyncCollectorConfig,
        }[collector]
        env_cfg = GymEnvConfig(env_name="Pendulum-v1")
        if env_cfg_type == "dictconfig":
            env_cfg = OmegaConf.structured(env_cfg)
        cfg = cfg_cls(
            create_env_fn=env_cfg,
            num_workers=2,
            frames_per_batch=10,
            total_frames=10,
        )
        assert cfg.create_env_fn._partial_
        # The caller's config is not marked partial, so it can still build an
        # env directly, e.g. for evaluation.
        assert not env_cfg._partial_
        eval_env = instantiate(env_cfg)
        try:
            assert isinstance(eval_env, EnvBase)
        finally:
            eval_env.close()
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="SharedMemWeightSyncScheme was created without",
                category=FutureWarning,
            )
            collector_instance = instantiate(cfg)
        try:
            assert collector_instance.num_workers == 2
            assert next(iter(collector_instance)).numel() == 10
        finally:
            collector_instance.shutdown(timeout=10)

    @pytest.mark.parametrize("factory", [True, False])
    @pytest.mark.parametrize("collector", ["async", "multi_sync", "multi_async"])
    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_collector_config(self, factory, collector):
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.collectors import (
            AsyncCollectorConfig,
            MultiAsyncCollectorConfig,
            MultiSyncCollectorConfig,
        )
        from torchrl.trainers.algorithms.configs.envs_libs import GymEnvConfig
        from torchrl.trainers.algorithms.configs.modules import (
            MLPConfig,
            TanhNormalModelConfig,
        )
        from torchrl.trainers.algorithms.configs.weight_update import (
            RemoteModuleWeightUpdaterConfig,
        )

        # We need an env config and a policy config
        env_cfg = GymEnvConfig(env_name="Pendulum-v1")
        policy_cfg = TanhNormalModelConfig(
            network=MLPConfig(in_features=3, out_features=2, depth=2, num_cells=32),
            in_keys=["observation"],
            out_keys=["action"],
        )

        # Define cfg_cls and kwargs based on collector type
        if collector == "async":
            cfg_cls = AsyncCollectorConfig
            kwargs = {"create_env_fn": env_cfg, "frames_per_batch": 10}
        elif collector == "multi_sync":
            cfg_cls = MultiSyncCollectorConfig
            kwargs = {"create_env_fn": [env_cfg], "frames_per_batch": 10}
        elif collector == "multi_async":
            cfg_cls = MultiAsyncCollectorConfig
            kwargs = {"create_env_fn": [env_cfg], "frames_per_batch": 10}
        else:
            raise ValueError(f"Unknown collector type: {collector}")

        if factory:
            # When using policy_factory, use RemoteModuleWeightUpdater to suppress warnings
            cfg = cfg_cls(
                policy_factory=policy_cfg,
                weight_updater=RemoteModuleWeightUpdaterConfig(),
                **kwargs,
            )
        else:
            cfg = cfg_cls(policy=policy_cfg, **kwargs)

        # Check create_env_fn
        if collector in ["multi_sync", "multi_async"]:
            # A partial copy: the caller's env_cfg is left unchanged.
            assert cfg.create_env_fn == [dataclasses.replace(env_cfg, _partial_=True)]
            assert not env_cfg._partial_
        else:
            assert cfg.create_env_fn == env_cfg

        if factory:
            assert cfg.policy_factory._partial_
        else:
            assert not cfg.policy._partial_

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="SharedMemWeightSyncScheme was created without",
                category=FutureWarning,
            )
            collector_instance = instantiate(cfg)
        try:
            if collector == "async":
                assert isinstance(collector_instance, AsyncCollector)
            elif collector == "multi_sync":
                assert isinstance(collector_instance, MultiSyncCollector)
            elif collector == "multi_async":
                assert isinstance(collector_instance, MultiAsyncCollector)
            for _c in collector_instance:
                # Just check that we can iterate
                break
        finally:
            collector_instance.shutdown(timeout=10)

    @pytest.mark.parametrize("factory", [True, False])
    @pytest.mark.parametrize("collector", ["async", "multi_sync", "multi_async"])
    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_collector_auto_configures_exploration_modules(self, factory, collector):
        """Test that collector instantiation auto-configures exploration modules.

        This tests that when an exploration module (e.g. AdditiveGaussianModule) is configured
        without a spec (spec=None), the collector's __init__ automatically sets the spec
        from the environment's action_spec.
        """
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.collectors import (
            AsyncCollectorConfig,
            MultiAsyncCollectorConfig,
            MultiSyncCollectorConfig,
        )
        from torchrl.trainers.algorithms.configs.envs_libs import GymEnvConfig
        from torchrl.trainers.algorithms.configs.modules import (
            AdditiveGaussianModuleConfig,
            MLPConfig,
            TanhNormalModelConfig,
            TensorDictSequentialConfig,
        )
        from torchrl.trainers.algorithms.configs.weight_update import (
            RemoteModuleWeightUpdaterConfig,
        )

        env_cfg = GymEnvConfig(env_name="Pendulum-v1")

        policy_cfg = TanhNormalModelConfig(
            network=MLPConfig(in_features=3, out_features=2, depth=2, num_cells=32),
            in_keys=["observation"],
            out_keys=["action"],
        )

        exploration_cfg = AdditiveGaussianModuleConfig(
            spec=None,  # Will be auto-set by collector from environment
            sigma_init=0.5,
            sigma_end=0.1,
            annealing_num_steps=100,
            action_key="action",
        )

        exploratory_policy_cfg = TensorDictSequentialConfig(
            modules=[policy_cfg, exploration_cfg],
        )

        if collector == "async":
            cfg_cls = AsyncCollectorConfig
            expected_cls = AsyncCollector
            kwargs = {"create_env_fn": env_cfg, "frames_per_batch": 10}
        elif collector == "multi_sync":
            cfg_cls = MultiSyncCollectorConfig
            expected_cls = MultiSyncCollector
            kwargs = {"create_env_fn": [env_cfg], "frames_per_batch": 10}
        elif collector == "multi_async":
            cfg_cls = MultiAsyncCollectorConfig
            expected_cls = MultiAsyncCollector
            kwargs = {"create_env_fn": [env_cfg], "frames_per_batch": 10}
        else:
            raise ValueError(f"Unknown collector type: {collector}")

        if factory:
            cfg = cfg_cls(
                policy_factory=exploratory_policy_cfg,
                weight_updater=RemoteModuleWeightUpdaterConfig(),
                **kwargs,
            )
        else:
            cfg = cfg_cls(policy=exploratory_policy_cfg, **kwargs)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="SharedMemWeightSyncScheme was created without",
                category=FutureWarning,
            )
            collector_instance = instantiate(cfg)

        try:
            assert isinstance(collector_instance, expected_cls)
            # This would raise RuntimeError if spec was not set on workers' exploration module
            for batch in collector_instance:
                assert "action" in batch.keys()
                assert batch["action"].shape[-1] == 1
                assert (batch["action"] >= -2.0).all() and (
                    batch["action"] <= 2.0
                ).all(), "Actions should be clipped to environment spec bounds [-2, 2]"
                break

        finally:
            collector_instance.shutdown(timeout=10)


@pytest.mark.skipif(
    not _python_version_compatible, reason="Python 3.10+ required for config system"
)
@pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
class TestLossConfigs:
    def test_gae_config_instantiates_nested_group_key(self):
        from hydra.utils import instantiate

        from torchrl.objectives.value import GAE
        from torchrl.trainers.algorithms.configs.objectives import GAEConfig

        cfg = GAEConfig(
            gamma=0.99,
            lmbda=0.95,
            value_chunk_dim=1,
            group_key=["metadata", "task_id"],
            valid_key=["collector", "mask"],
        )
        module = instantiate(cfg)
        assert isinstance(module, GAE)
        assert module.value_chunk_dim == 1
        assert module.group_key == ("metadata", "task_id")
        assert module.tensor_keys.valid == ("collector", "mask")

    def test_gae_config_average_gae_default_matches_gae(self):
        from hydra.utils import instantiate

        from torchrl.objectives.value import GAE
        from torchrl.trainers.algorithms.configs.objectives import GAEConfig

        gae = GAE(gamma=0.99, lmbda=0.95, value_network=None)
        assert gae.average_gae is False
        assert GAEConfig().average_gae is False
        module = instantiate(GAEConfig(gamma=0.99, lmbda=0.95))
        assert isinstance(module, GAE)
        assert module.average_gae is False
        assert module.average_gae is gae.average_gae

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_tdmpc2_loss_config(self):
        from hydra.core.config_store import ConfigStore
        from hydra.utils import instantiate

        from torchrl.objectives import TdMpc2Loss
        from torchrl.trainers.algorithms.configs import (
            TdMpc2LossConfig,
            TdMpc2PolicyPriorConfig,
            TdMpc2QEnsembleConfig,
            TdMpc2WorldModelConfig,
        )

        cfg = TdMpc2LossConfig(
            world_model=TdMpc2WorldModelConfig(
                observation_dim=5,
                action_dim=2,
                latent_dim=8,
                encoder_dim=12,
                mlp_dim=16,
                simnorm_dim=4,
                num_bins=5,
            ),
            policy_prior=TdMpc2PolicyPriorConfig(
                latent_dim=8, action_dim=2, mlp_dim=16
            ),
            q_ensemble=TdMpc2QEnsembleConfig(
                latent_dim=8,
                action_dim=2,
                mlp_dim=16,
                num_bins=5,
                dropout=0.0,
            ),
        )
        loss = instantiate(cfg)

        assert isinstance(loss, TdMpc2Loss)
        assert loss.in_keys == [
            "observation",
            "action",
            ("next", "observation"),
            ("next", "reward"),
            ("next", "terminated"),
        ]
        assert loss.out_keys == [
            "loss_consistency",
            "loss_reward",
            "loss_value",
        ]
        assert loss.horizon == cfg.horizon
        assert loss.discount.item() == pytest.approx(cfg.discount)
        assert loss.q_ensemble.num_bins == cfg.q_ensemble.num_bins
        assert ConfigStore.instance().load("loss/tdmpc2.yaml").node["_target_"] == (
            cfg._target_
        )

    @pytest.mark.parametrize("loss_type", ["clip", "kl", "ppo"])
    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_ppo_loss_config(self, loss_type):
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.modules import (
            MLPConfig,
            TanhNormalModelConfig,
            TensorDictModuleConfig,
        )
        from torchrl.trainers.algorithms.configs.objectives import PPOLossConfig

        actor_network = TanhNormalModelConfig(
            network=MLPConfig(in_features=10, out_features=10, depth=2, num_cells=32),
            in_keys=["observation"],
            out_keys=["action"],
        )
        critic_network = TensorDictModuleConfig(
            module=MLPConfig(in_features=10, out_features=1, depth=2, num_cells=32),
            in_keys=["observation"],
            out_keys=["state_value"],
        )
        cfg = PPOLossConfig(
            actor_network=actor_network,
            critic_network=critic_network,
            loss_type=loss_type,
        )
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.objectives._make_ppo_loss"
        )

        loss = instantiate(cfg)
        assert isinstance(loss, PPOLoss)
        if loss_type == "clip":
            assert isinstance(loss, ClipPPOLoss)
        elif loss_type == "kl":
            assert isinstance(loss, KLPENPPOLoss)

    @pytest.mark.parametrize("loss_type", ["clip", "kl"])
    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_ppo_loss_config_delay_actor(self, loss_type):
        # the PPO-EWMA fields reach the loss: a proximal copy of the actor is
        # created and the behavior-ratio cap is registered
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.modules import (
            MLPConfig,
            TanhNormalModelConfig,
            TensorDictModuleConfig,
        )
        from torchrl.trainers.algorithms.configs.objectives import PPOLossConfig

        cfg = PPOLossConfig(
            actor_network=TanhNormalModelConfig(
                network=MLPConfig(
                    in_features=10, out_features=10, depth=2, num_cells=32
                ),
                in_keys=["observation"],
                out_keys=["action"],
            ),
            critic_network=TensorDictModuleConfig(
                module=MLPConfig(in_features=10, out_features=1, depth=2, num_cells=32),
                in_keys=["observation"],
                out_keys=["state_value"],
            ),
            loss_type=loss_type,
            delay_actor=True,
            max_importance_ratio=100.0,
        )
        loss = instantiate(cfg)
        assert loss.delay_actor
        assert "target_actor_network_params" in dict(loss.named_children())
        assert loss.max_importance_ratio == 100.0

    @pytest.mark.parametrize("discrete", [False, True])
    def test_sac_loss_config(self, discrete):
        # SACLoss and DiscreteSACLoss accept different kwargs, so each variant
        # must only receive the config fields that apply to it
        from hydra.utils import instantiate
        from torchrl.modules import ProbabilisticActor
        from torchrl.modules.distributions import OneHotCategorical
        from torchrl.objectives.sac import DiscreteSACLoss, SACLoss
        from torchrl.trainers.algorithms.configs.modules import (
            MLPConfig,
            TanhNormalModelConfig,
            TensorDictModuleConfig,
        )
        from torchrl.trainers.algorithms.configs.objectives import SACLossConfig

        num_actions = 4
        if discrete:
            actor_network = ProbabilisticActor(
                TensorDictModule(
                    torch.nn.Linear(10, num_actions),
                    in_keys=["observation"],
                    out_keys=["logits"],
                ),
                in_keys=["logits"],
                distribution_class=OneHotCategorical,
            )
            qvalue_network = TensorDictModuleConfig(
                module=MLPConfig(
                    in_features=10, out_features=num_actions, depth=2, num_cells=32
                ),
                in_keys=["observation"],
                out_keys=["action_value"],
            )
        else:
            actor_network = TanhNormalModelConfig(
                network=MLPConfig(
                    in_features=10, out_features=4, depth=2, num_cells=32
                ),
                in_keys=["observation"],
                out_keys=["action"],
            )
            qvalue_network = TensorDictModuleConfig(
                module=MLPConfig(in_features=12, out_features=1, depth=2, num_cells=32),
                in_keys=["observation", "action"],
                out_keys=["state_action_value"],
            )
        cfg = SACLossConfig(
            actor_network=actor_network,
            qvalue_network=qvalue_network,
            discrete=discrete,
            action_space="one-hot",
            num_actions=num_actions,
            target_entropy_weight=0.5,
            num_qvalue_nets=3,
        )

        loss = instantiate(cfg)
        assert loss.num_qvalue_nets == 3
        if discrete:
            assert type(loss) is DiscreteSACLoss
            # target_entropy="auto" is derived from num_actions and target_entropy_weight
            expected_entropy = 0.5 * math.log(num_actions)
            assert loss.target_entropy.item() == pytest.approx(expected_entropy)
        else:
            assert type(loss) is SACLoss

    def test_transitive_q_loss_config(self):
        from hydra.utils import instantiate
        from torchrl.modules import (
            IndependentNormal,
            MLP,
            NormalParamExtractor,
            ProbabilisticActor,
        )
        from torchrl.objectives import TransitiveQLoss
        from torchrl.trainers.algorithms.configs.modules import (
            MLPConfig,
            TensorDictModuleConfig,
        )
        from torchrl.trainers.algorithms.configs.objectives import TransitiveQLossConfig

        actor = ProbabilisticActor(
            TensorDictSequential(
                TensorDictModule(
                    MLP(in_features=6, out_features=4, num_cells=[8]),
                    in_keys=["observation", "goal"],
                    out_keys=["param"],
                ),
                TensorDictModule(
                    NormalParamExtractor(),
                    in_keys=["param"],
                    out_keys=["loc", "scale"],
                ),
            ),
            in_keys=["loc", "scale"],
            distribution_class=IndependentNormal,
        )
        critic = TensorDictModuleConfig(
            module=MLPConfig(in_features=8, out_features=1, num_cells=[8]),
            in_keys=["observation", "goal", "action"],
            out_keys=["state_action_value"],
        )
        cfg = TransitiveQLossConfig(
            actor_network=actor,
            qvalue_network=[critic, critic],
            discount=0.9,
            expectile=0.6,
        )
        loss = instantiate(cfg)
        assert type(loss) is TransitiveQLoss
        assert loss.discount == 0.9
        assert loss.expectile == 0.6
        weights = loss.qvalue_network_params["module", "0", "weight"]
        assert weights.shape[0] == 2
        assert not torch.equal(weights[0], weights[1])

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_dqn_loss_config(self):
        from torchrl.trainers.algorithms.configs.objectives import DQNLossConfig

        cfg = DQNLossConfig()
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.objectives._make_dqn_loss"
        )
        assert cfg.loss_function == "l2"
        assert cfg.delay_value is True
        assert cfg.double_dqn is False

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_qmixer_loss_config(self):
        from torchrl.trainers.algorithms.configs.objectives import QMixerLossConfig

        cfg = QMixerLossConfig(gamma=0.9)
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.objectives._make_qmixer_loss"
        )
        assert cfg.loss_function == "l2"
        assert cfg.delay_value is True
        assert cfg.gamma == 0.9

    def test_qmixer_loss_config_priority_weight_key(self):
        from torchrl.data import OneHot
        from torchrl.modules import QMixer, QValueActor
        from torchrl.trainers.algorithms.configs.objectives import (
            _make_qmixer_loss,
            QMixerLossConfig,
        )

        assert QMixerLossConfig().priority_weight_key is None
        local_value_network = QValueActor(
            torch.nn.Linear(3, 2),
            in_keys=[("agents", "observation")],
            spec=OneHot(2),
            action_space="one-hot",
        )
        mixer_network = TensorDictModule(
            QMixer(state_shape=(3,), mixing_embed_dim=4, n_agents=2, device="cpu"),
            in_keys=[("agents", "chosen_action_value"), "state"],
            out_keys=["chosen_action_value"],
        )
        loss = _make_qmixer_loss(
            local_value_network=local_value_network,
            mixer_network=mixer_network,
            priority_weight_key=["sampler", "weight"],
        )
        assert loss.tensor_keys.priority_weight == ("sampler", "weight")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_ddpg_loss_config(self):
        from torchrl.trainers.algorithms.configs.objectives import DDPGLossConfig

        cfg = DDPGLossConfig()
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.objectives._make_ddpg_loss"
        )
        assert cfg.loss_function == "l2"
        assert cfg.delay_actor is False
        assert cfg.delay_value is True

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_iql_loss_config(self):
        from torchrl.trainers.algorithms.configs.objectives import IQLLossConfig

        cfg = IQLLossConfig(temperature=3.0, expectile=0.7)
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.objectives._make_iql_loss"
        )
        assert cfg.temperature == 3.0
        assert cfg.expectile == 0.7
        assert cfg.num_qvalue_nets == 2

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_cql_loss_config(self):
        from torchrl.trainers.algorithms.configs.objectives import CQLLossConfig

        cfg = CQLLossConfig(min_q_weight=5.0, with_lagrange=True, lagrange_thresh=10.0)
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.objectives._make_cql_loss"
        )
        assert cfg.min_q_weight == 5.0
        assert cfg.with_lagrange is True
        assert cfg.lagrange_thresh == 10.0
        assert cfg.num_random == 10

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_td3_loss_config(self):
        from torchrl.trainers.algorithms.configs.objectives import TD3LossConfig

        cfg = TD3LossConfig()
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.objectives._make_td3_loss"
        )
        assert cfg.num_qvalue_nets == 2
        assert cfg.policy_noise == 0.2
        assert cfg.noise_clip == 0.5
        assert cfg.delay_actor is True
        assert cfg.delay_qvalue is True

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_a2c_loss_config(self):
        from hydra.utils import instantiate
        from torchrl.objectives.a2c import A2CLoss
        from torchrl.trainers.algorithms.configs.modules import (
            MLPConfig,
            TanhNormalModelConfig,
            TensorDictModuleConfig,
        )
        from torchrl.trainers.algorithms.configs.objectives import A2CLossConfig

        actor_network = TanhNormalModelConfig(
            network=MLPConfig(in_features=10, out_features=10, depth=2, num_cells=32),
            in_keys=["observation"],
            out_keys=["action"],
        )
        critic_network = TensorDictModuleConfig(
            module=MLPConfig(in_features=10, out_features=1, depth=2, num_cells=32),
            in_keys=["observation"],
            out_keys=["state_value"],
        )
        cfg = A2CLossConfig(
            actor_network=actor_network,
            critic_network=critic_network,
            gamma=0.98,
            advantage_key=["custom", "advantage"],
        )
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.objectives._make_a2c_loss"
        )

        # gamma and advantage_key must be routed through make_value_estimator /
        # set_keys, not the constructor (which rejects them)
        loss = instantiate(cfg)
        assert isinstance(loss, A2CLoss)
        assert loss.tensor_keys.advantage == ("custom", "advantage")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_reinforce_loss_config(self):
        from hydra.utils import instantiate
        from torchrl.objectives.reinforce import ReinforceLoss
        from torchrl.trainers.algorithms.configs.modules import (
            MLPConfig,
            TanhNormalModelConfig,
            TensorDictModuleConfig,
        )
        from torchrl.trainers.algorithms.configs.objectives import ReinforceLossConfig

        actor_network = TanhNormalModelConfig(
            network=MLPConfig(in_features=10, out_features=10, depth=2, num_cells=32),
            in_keys=["observation"],
            out_keys=["action"],
        )
        critic_network = TensorDictModuleConfig(
            module=MLPConfig(in_features=10, out_features=1, depth=2, num_cells=32),
            in_keys=["observation"],
            out_keys=["state_value"],
        )
        cfg = ReinforceLossConfig(
            actor_network=actor_network,
            critic_network=critic_network,
            gamma=0.98,
            advantage_key=["custom", "advantage"],
        )
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.objectives._make_reinforce_loss"
        )

        # gamma and advantage_key must be routed through make_value_estimator /
        # set_keys, not the constructor (which rejects them)
        loss = instantiate(cfg)
        assert isinstance(loss, ReinforceLoss)
        assert loss.tensor_keys.advantage == ("custom", "advantage")


@pytest.mark.skipif(
    not _python_version_compatible, reason="Python 3.10+ required for config system"
)
@pytest.mark.skipif(
    not _configs_available, reason="Config system requires hydra-core and omegaconf"
)
class TestOptimizerConfigs:
    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_adam_config(self):
        """Test AdamConfig."""
        from torchrl.trainers.algorithms.configs.utils import AdamConfig

        cfg = AdamConfig(lr=1e-4, weight_decay=1e-5, betas=(0.95, 0.999))
        assert cfg._target_ == "torch.optim.Adam"
        assert cfg.lr == 1e-4
        assert cfg.weight_decay == 1e-5
        assert cfg.betas == (0.95, 0.999)
        assert cfg.eps == 1e-4  # Still default


@pytest.mark.skipif(
    not _python_version_compatible, reason="Python 3.10+ required for config system"
)
@pytest.mark.skipif(
    not _configs_available, reason="Config system requires hydra-core and omegaconf"
)
class TestLoggerConfigs:
    def test_wandb_logger_config(self):
        """Test WandbLoggerConfig."""
        from torchrl.trainers.algorithms.configs.logging import WandbLoggerConfig

        cfg = WandbLoggerConfig(
            exp_name="test",
            project="torchrl",
            wandb_kwargs={"entity": "unit-test"},
        )
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.logging._make_wandb_logger"
        )
        assert cfg.exp_name == "test"
        assert cfg.project == "torchrl"
        assert cfg.video_fps == 32
        assert cfg.wandb_kwargs == {"entity": "unit-test"}

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_wandb_logger_config_instantiation(self, monkeypatch, tmp_path):
        """Test WandbLoggerConfig instantiation."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.logging import WandbLoggerConfig

        init_kwargs = {}
        log_dir = tmp_path / "wandb_logs" / "nested"

        def init(**kwargs):
            assert log_dir.is_dir()
            init_kwargs.update(kwargs)
            return argparse.Namespace(config={})

        wandb = argparse.Namespace(init=init)
        monkeypatch.setitem(sys.modules, "wandb", wandb)
        monkeypatch.setattr(wandb_logger_module, "_has_wandb", True)
        cfg = WandbLoggerConfig(
            exp_name="test",
            project="torchrl",
            log_dir=str(log_dir),
            wandb_kwargs={"entity": "unit-test"},
        )
        logger = instantiate(cfg)
        assert isinstance(logger, WandbLogger)
        assert init_kwargs["name"] == "test"
        assert init_kwargs["project"] == "torchrl"
        assert init_kwargs["dir"] == str(log_dir)
        assert init_kwargs["entity"] == "unit-test"

    def test_trackio_logger_config(self):
        """Test TrackioLoggerConfig."""
        from torchrl.trainers.algorithms.configs.logging import TrackioLoggerConfig

        cfg = TrackioLoggerConfig(
            exp_name="test",
            project="torchrl",
            trackio_kwargs={"entity": "unit-test"},
        )
        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.logging._make_trackio_logger"
        )
        assert cfg.exp_name == "test"
        assert cfg.project == "torchrl"
        assert cfg.video_fps == 32
        assert cfg.trackio_kwargs == {"entity": "unit-test"}

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_trackio_logger_config_instantiation(self, monkeypatch):
        """Test TrackioLoggerConfig instantiation."""
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.logging import TrackioLoggerConfig

        init_kwargs = {}

        def init(**kwargs):
            init_kwargs.update(kwargs)
            return argparse.Namespace(config={})

        trackio = argparse.Namespace(init=init)
        monkeypatch.setitem(sys.modules, "trackio", trackio)
        monkeypatch.setattr(trackio_logger_module, "_has_trackio", True)
        cfg = TrackioLoggerConfig(
            exp_name="test",
            project="torchrl",
            trackio_kwargs={"entity": "unit-test"},
        )
        logger = instantiate(cfg)
        assert isinstance(logger, TrackioLogger)
        assert init_kwargs["name"] == "test"
        assert init_kwargs["project"] == "torchrl"
        assert init_kwargs["entity"] == "unit-test"


class _TdMpc2ConfigCollector:
    def __init__(self, policy, total_frames=100, auto_register_policy_transforms=False):
        self.policy = policy
        self.total_frames = total_frames
        self.auto_register_policy_transforms = auto_register_policy_transforms


def _make_tdmpc2_config_collector(
    *, policy, total_frames=100, auto_register_policy_transforms=False
):
    return _TdMpc2ConfigCollector(
        policy,
        total_frames=total_frames,
        auto_register_policy_transforms=auto_register_policy_transforms,
    )


def _make_tdmpc2_config_replay_buffer():
    return ReplayBuffer(
        storage=LazyTensorStorage(12),
        sampler=SliceSampler(
            slice_len=3,
            output_layout="batch_time",
            end_key=("next", "done"),
            truncated_key=("next", "truncated"),
            strict_length=True,
            init_key=None,
        ),
        batch_size=6,
    )


def _make_tdmpc2_config_components():
    from hydra.utils import instantiate
    from torchrl.trainers.algorithms.configs import (
        TdMpc2LossConfig,
        TdMpc2PolicyPriorConfig,
        TdMpc2QEnsembleConfig,
        TdMpc2WorldModelConfig,
    )

    world_model = instantiate(
        TdMpc2WorldModelConfig(
            observation_dim=5,
            action_dim=2,
            latent_dim=8,
            encoder_dim=12,
            mlp_dim=16,
            simnorm_dim=4,
            num_bins=5,
        )
    )
    policy_prior = instantiate(
        TdMpc2PolicyPriorConfig(latent_dim=8, action_dim=2, mlp_dim=16)
    )
    q_ensemble = instantiate(
        TdMpc2QEnsembleConfig(
            latent_dim=8,
            action_dim=2,
            mlp_dim=16,
            num_q=2,
            num_bins=5,
            dropout=0.0,
        )
    )
    loss = instantiate(
        TdMpc2LossConfig(
            world_model=world_model,
            policy_prior=policy_prior,
            q_ensemble=q_ensemble,
            horizon=3,
            discount=0.97,
            rho=0.5,
        )
    )
    return world_model, policy_prior, q_ensemble, loss


@pytest.mark.skipif(
    not _python_version_compatible, reason="Python 3.10+ required for config system"
)
@pytest.mark.skipif(
    not _configs_available, reason="Config system requires hydra-core and omegaconf"
)
class TestTrainerConfigs:
    @pytest.mark.parametrize(
        "config_name",
        [
            "A2CTrainerConfig",
            "CQLTrainerConfig",
            "DDPGTrainerConfig",
            "DQNTrainerConfig",
            "IQLTrainerConfig",
            "OfflineToOnlineTrainerConfig",
            "PPOTrainerConfig",
            "ReinforceTrainerConfig",
            "SACTrainerConfig",
            "TD3TrainerConfig",
            "TdMpc2TrainerConfig",
        ],
    )
    @pytest.mark.parametrize(
        "field_name",
        ["checkpoint", "checkpoint_rotation", "checkpoint_metadata"],
    )
    def test_checkpoint_config_parity(self, config_name, field_name):
        field = getattr(algorithm_configs, config_name).__dataclass_fields__[field_name]
        assert field.default is None

    def test_checkpoint_configs(self, tmp_path):
        from hydra.utils import instantiate
        from torchrl.checkpoint import Checkpoint, CheckpointRotation
        from torchrl.trainers.algorithms.configs.checkpoint import (
            CheckpointConfig,
            CheckpointRotationConfig,
        )

        checkpoint = instantiate(CheckpointConfig(format="archive", strict="warn"))
        assert isinstance(checkpoint, Checkpoint)
        assert checkpoint.format == "archive"
        assert checkpoint.strict == "warn"
        rotation = instantiate(
            CheckpointRotationConfig(
                directory=str(tmp_path), keep_last=3, keep_best=["reward", "max"]
            )
        )
        assert isinstance(rotation, CheckpointRotation)
        assert rotation.keep_last == 3
        assert rotation.keep_best == ("reward", "max")

    def test_tdmpc2_default_optimizers(self):
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs import TdMpc2TrainerConfig
        from torchrl.trainers.algorithms.tdmpc2 import TdMpc2Trainer

        _, _, _, loss = _make_tdmpc2_config_components()
        trainer = instantiate(
            TdMpc2TrainerConfig(
                collector=_make_tdmpc2_config_collector,
                total_frames=100,
                loss_module=loss,
                replay_buffer=_make_tdmpc2_config_replay_buffer(),
                progress_bar=False,
            )
        )

        assert isinstance(trainer, TdMpc2Trainer)
        assert trainer.optimization_stepper.optimizer_model.param_groups[0][
            "lr"
        ] == pytest.approx(3e-4 * 0.3)
        assert trainer.optimization_stepper.optimizer_actor.param_groups[0][
            "eps"
        ] == pytest.approx(1e-5)
        assert trainer.optimization_stepper.optimizer_model.param_groups[1][
            "lr"
        ] == pytest.approx(3e-4)
        assert (
            trainer.optimization_stepper.optimizer_model.defaults["capturable"] is False
        )
        assert (
            trainer.optimization_stepper.optimizer_actor.defaults["capturable"] is False
        )
        assert trainer.clip_norm == pytest.approx(20.0)

    def test_tdmpc2_shared_execution_graph(self):
        from hydra.utils import instantiate
        from torchrl.modules import TdMpc2Planner
        from torchrl.trainers.algorithms.configs import (
            TdMpc2LossConfig,
            TdMpc2PolicyPriorConfig,
            TdMpc2QEnsembleConfig,
            TdMpc2TrainerConfig,
            TdMpc2WorldModelConfig,
        )
        from torchrl.trainers.algorithms.tdmpc2 import TdMpc2Trainer

        world_model = TdMpc2WorldModelConfig(
            observation_dim=5,
            action_dim=2,
            latent_dim=8,
            encoder_dim=12,
            mlp_dim=16,
            simnorm_dim=4,
            num_bins=5,
        )
        policy_prior = TdMpc2PolicyPriorConfig(
            latent_dim=8,
            action_dim=2,
            mlp_dim=16,
        )
        q_ensemble = TdMpc2QEnsembleConfig(
            latent_dim=8,
            action_dim=2,
            mlp_dim=16,
            num_q=2,
            num_bins=5,
            dropout=0.0,
        )
        loss = TdMpc2LossConfig(
            world_model=None,
            policy_prior=None,
            q_ensemble=None,
            horizon=3,
            discount=0.97,
            rho=0.5,
            _partial_=True,
        )
        trainer = instantiate(
            TdMpc2TrainerConfig(
                collector=partial(_make_tdmpc2_config_collector, total_frames=123),
                total_frames=None,
                loss_module=loss,
                world_model=world_model,
                policy_prior=policy_prior,
                q_ensemble=q_ensemble,
                replay_buffer=_make_tdmpc2_config_replay_buffer(),
                progress_bar=False,
            )
        )
        loss = trainer.loss_module
        planner = trainer.planner

        assert isinstance(trainer, TdMpc2Trainer)
        assert trainer.total_frames == 123
        assert trainer.collector.policy is planner
        assert trainer.collector.auto_register_policy_transforms is True
        assert isinstance(planner, TdMpc2Planner)
        assert planner.world_model is loss.world_model
        assert planner.policy_prior is loss.policy_prior
        assert planner.q_ensemble is loss.q_ensemble
        assert trainer._checkpoint_policy() is planner

        encoder_ids = {
            id(parameter) for parameter in loss.world_model.encoder.parameters()
        }
        policy_ids = {id(parameter) for parameter in loss.policy_prior.parameters()}
        q_ids = {id(parameter) for parameter in loss.q_ensemble.q_params.parameters()}
        model_optimizer_ids = {
            id(parameter)
            for group in trainer.optimization_stepper.optimizer_model.param_groups
            for parameter in group["params"]
        }
        actor_optimizer_ids = {
            id(parameter)
            for group in trainer.optimization_stepper.optimizer_actor.param_groups
            for parameter in group["params"]
        }

        planner_ids = {id(parameter) for parameter in planner.parameters()}
        assert encoder_ids | policy_ids | q_ids <= planner_ids
        assert encoder_ids <= model_optimizer_ids
        assert (
            model_optimizer_ids
            == {id(parameter) for parameter in loss.world_model.parameters()} | q_ids
        )
        assert actor_optimizer_ids == policy_ids
        assert not model_optimizer_ids & actor_optimizer_ids
        for online, target in zip(
            loss.q_ensemble.q_params.data.values(True, True),
            loss.q_ensemble.target_q_params.data.values(True, True),
        ):
            assert online.data_ptr() != target.data_ptr()
            torch.testing.assert_close(online, target, atol=0, rtol=0)

    @staticmethod
    def _resume_cfg(rotation_dir, budget, logger, resume=None):
        from omegaconf import OmegaConf

        return OmegaConf.create(
            {
                "resume": resume,
                "budget": budget,
                "checkpoint": {"_target_": "torchrl.checkpoint.Checkpoint"},
                "checkpoint_rotation": {
                    "_target_": "torchrl.checkpoint.CheckpointRotation",
                    "directory": str(rotation_dir),
                    "keep_last": 2,
                },
                "logger": logger,
                "trainer": {
                    "_target_": "_torchrl_resume_targets.make_trainer",
                    "total_frames": "${budget}",
                    "checkpoint": "${checkpoint}",
                    "checkpoint_rotation": "${checkpoint_rotation}",
                    "logger": "${logger}",
                },
            }
        )

    @pytest.fixture
    def resume_targets(self, monkeypatch):
        module = types.ModuleType("_torchrl_resume_targets")
        module.make_trainer = _make_resume_test_trainer
        monkeypatch.setitem(sys.modules, "_torchrl_resume_targets", module)

    def test_resume_saved_config(self, tmp_path, monkeypatch, resume_targets):
        from torchrl.trainers.algorithms.configs import instantiate_trainer

        rotation_dir = tmp_path / "checkpoints"
        csv_logger = {
            "_target_": "torchrl.record.loggers.csv.CSVLogger",
            "exp_name": "run",
            "log_dir": "logs",
        }
        monkeypatch.chdir(tmp_path)
        trainer = instantiate_trainer(self._resume_cfg(rotation_dir, 100, csv_logger))
        assert "config" in trainer.checkpoint.components
        trainer.collected_frames = 7
        trainer.logger.log_scalar("reward", 1.0)
        trainer.save_trainer(force_save=True)

        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        # The current file disagrees with the saved run (budget 999): the saved
        # configuration wins, and group overrides cannot apply to it.
        restored = instantiate_trainer(
            self._resume_cfg(rotation_dir, 999, csv_logger, resume=str(rotation_dir)),
            overrides=[f"resume={rotation_dir}", "logger@logger=wandb"],
        )
        assert restored.total_frames == 100
        assert restored.collected_frames == 7
        assert restored.checkpoint_rotation.directory == rotation_dir.resolve()
        # CSV logging continues in the saved directory, not the new run dir.
        assert os.path.abspath(restored.logger.log_dir) == str(tmp_path / "logs")
        assert restored.logger.experiment.scalars["reward"] == [(0, 1.0)]

        # A value override applies through the saved interpolation.
        extended = instantiate_trainer(
            self._resume_cfg(rotation_dir, 999, csv_logger, resume=str(rotation_dir)),
            overrides=[f"resume={rotation_dir}", "budget=200"],
        )
        assert extended.total_frames == 200
        assert extended.collected_frames == 7
        extended.save_trainer(force_save=True)
        saved = Checkpoint.read_component(
            extended.checkpoint_rotation.latest(), "config"
        )
        assert saved["budget"] == 200

    def test_resume_wandb(self, tmp_path, monkeypatch, resume_targets):
        from torchrl.trainers.algorithms.configs import instantiate_trainer

        initializations = []

        def init(**kwargs):
            initializations.append(kwargs)
            return argparse.Namespace(
                config={},
                define_metric=MagicMock(),
                id=kwargs.get("id") or "generated-run",
                log=MagicMock(),
            )

        monkeypatch.setitem(sys.modules, "wandb", argparse.Namespace(init=init))
        monkeypatch.setattr(wandb_logger_module, "_has_wandb", True)
        rotation_dir = tmp_path / "checkpoints"
        wandb_logger = {
            "_target_": "torchrl.trainers.algorithms.configs.logging._make_wandb_logger",
            "exp_name": "run",
            "log_env_packages": False,
        }
        trainer = instantiate_trainer(self._resume_cfg(rotation_dir, 100, wandb_logger))
        trainer.save_trainer(force_save=True)
        assert initializations[-1].get("id") is None

        restored = instantiate_trainer(
            self._resume_cfg(rotation_dir, 100, wandb_logger, resume=str(rotation_dir)),
            overrides=[f"resume={rotation_dir}"],
        )
        assert initializations[-1]["id"] == "generated-run"
        assert initializations[-1]["resume"] == "must"
        assert restored.logger.id == "generated-run"

    def test_nested_key_normalization_for_hydra_lists(self):
        from omegaconf import ListConfig
        from torchrl.trainers.algorithms.configs.common import (
            _normalize_hydra_key,
            _normalize_hydra_keys,
        )

        assert _normalize_hydra_key(["agents", "done"]) == ("agents", "done")
        assert _normalize_hydra_key(ListConfig(["agents", "done"])) == (
            "agents",
            "done",
        )
        assert _normalize_hydra_key(["action"]) == "action"
        assert _normalize_hydra_key(ListConfig(["action"])) == "action"
        assert _normalize_hydra_key("observation") == "observation"
        assert _normalize_hydra_key(None) is None

        assert _normalize_hydra_keys(None) is None
        assert _normalize_hydra_keys(["action"]) == ["action"]
        assert _normalize_hydra_keys([["agents", "observation"], "action"]) == [
            ("agents", "observation"),
            "action",
        ]
        assert _normalize_hydra_keys(["next", "reward"]) == ["next", "reward"]

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_ppo_trainer_config(self):
        from torchrl.trainers.algorithms.configs.trainers import PPOTrainerConfig

        # Test that we can create a basic config
        cfg = PPOTrainerConfig(
            collector=None,
            total_frames=100,
            frame_skip=1,
            optim_steps_per_batch=1,
            loss_module=None,
            optimizer=None,
            logger=None,
            clip_grad_norm=True,
            clip_norm=1.0,
            progress_bar=True,
            seed=1,
            save_trainer_interval=10000,
            log_interval=10000,
            save_trainer_file=None,
            replay_buffer=None,
        )

        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.trainers._make_ppo_trainer"
        )
        assert cfg.total_frames == 100
        assert cfg.frame_skip == 1
        assert cfg.telemetry == "standard"

    def test_ppo_telemetry_config_and_factory_parity(self):
        from omegaconf import OmegaConf
        from torchrl.trainers.algorithms.configs.trainers import (
            _make_onpolicy_trainer,
            PPOTrainerConfig,
        )

        config = PPOTrainerConfig(
            collector=None,
            total_frames=100,
            optim_steps_per_batch=1,
            loss_module=None,
            optimizer=None,
            logger=None,
            save_trainer_file=None,
            replay_buffer=None,
        )
        config = OmegaConf.merge(
            OmegaConf.structured(config), OmegaConf.create({"telemetry": "minimal"})
        )
        assert config.telemetry == "minimal"

        collector = MagicMock(spec=BaseCollector)
        loss_module = MagicMock(spec=LossModule)
        loss_module.critic_network = torch.nn.Linear(1, 1)
        parameter = torch.nn.Parameter(torch.ones(()))
        optimizer = torch.optim.SGD([parameter], lr=0.1)

        class CapturingTrainer:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        trainer = _make_onpolicy_trainer(
            CapturingTrainer,
            collector=collector,
            total_frames=100,
            optim_steps_per_batch=1,
            loss_module=loss_module,
            optimizer=optimizer,
            logger=None,
            replay_buffer=None,
            add_gae=False,
            telemetry=config.telemetry,
        )
        assert trainer.kwargs["telemetry"] == "minimal"

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_a2c_trainer_config(self):
        from torchrl.trainers.algorithms.configs.trainers import A2CTrainerConfig

        cfg = A2CTrainerConfig(
            collector=None,
            total_frames=100,
            frame_skip=1,
            optim_steps_per_batch=1,
            loss_module=None,
            optimizer=None,
            logger=None,
            clip_grad_norm=True,
            clip_norm=1.0,
            progress_bar=True,
            seed=1,
            save_trainer_interval=10000,
            log_interval=10000,
            save_trainer_file=None,
            replay_buffer=None,
        )

        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.trainers._make_a2c_trainer"
        )
        assert cfg.total_frames == 100
        assert cfg.frame_skip == 1
        assert cfg.num_epochs == 1

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_reinforce_trainer_config(self):
        from torchrl.trainers.algorithms.configs.trainers import ReinforceTrainerConfig

        cfg = ReinforceTrainerConfig(
            collector=None,
            total_frames=100,
            frame_skip=1,
            optim_steps_per_batch=1,
            loss_module=None,
            optimizer=None,
            logger=None,
            clip_grad_norm=True,
            clip_norm=1.0,
            progress_bar=True,
            seed=1,
            save_trainer_interval=10000,
            log_interval=10000,
            save_trainer_file=None,
            replay_buffer=None,
        )

        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.trainers._make_reinforce_trainer"
        )
        assert cfg.total_frames == 100
        assert cfg.frame_skip == 1
        assert cfg.num_epochs == 1

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_ppo_trainer_config_optional_fields(self):
        """Test that optional fields can be omitted from PPO trainer config."""
        from torchrl.trainers.algorithms.configs.collectors import CollectorConfig
        from torchrl.trainers.algorithms.configs.data import (
            TensorDictReplayBufferConfig,
        )
        from torchrl.trainers.algorithms.configs.envs_libs import GymEnvConfig
        from torchrl.trainers.algorithms.configs.modules import (
            MLPConfig,
            TanhNormalModelConfig,
            TensorDictModuleConfig,
        )
        from torchrl.trainers.algorithms.configs.objectives import PPOLossConfig
        from torchrl.trainers.algorithms.configs.trainers import PPOTrainerConfig
        from torchrl.trainers.algorithms.configs.utils import AdamConfig

        # Create minimal config with only required fields
        env_config = GymEnvConfig(env_name="CartPole-v1")

        actor_network = MLPConfig(
            in_features=4,  # CartPole observation space
            out_features=2,  # CartPole action space
            depth=2,
            num_cells=64,
        )

        critic_network = MLPConfig(in_features=4, out_features=1, depth=2, num_cells=64)

        actor_model = TanhNormalModelConfig(
            network=actor_network, in_keys=["observation"], out_keys=["action"]
        )

        critic_model = TensorDictModuleConfig(
            module=critic_network, in_keys=["observation"], out_keys=["state_value"]
        )

        loss_config = PPOLossConfig(
            actor_network=actor_model, critic_network=critic_model
        )

        optimizer_config = AdamConfig(lr=0.001)

        collector_config = CollectorConfig(
            create_env_fn=env_config,
            policy=actor_model,
            total_frames=1000,
            frames_per_batch=100,
        )

        replay_buffer_config = TensorDictReplayBufferConfig()

        # Create trainer config with minimal required fields only
        trainer_config = PPOTrainerConfig(
            collector=collector_config,
            total_frames=1000,
            optim_steps_per_batch=1,
            loss_module=loss_config,
            optimizer=optimizer_config,
            logger=None,  # Optional field
            save_trainer_file="/tmp/test.pt",
            replay_buffer=replay_buffer_config,
            # All optional fields are omitted to test defaults
        )

        # Verify that optional fields have default values
        assert trainer_config.frame_skip == 1
        assert trainer_config.clip_grad_norm is True
        assert trainer_config.clip_norm is None
        assert trainer_config.progress_bar is True
        assert trainer_config.seed is None
        assert trainer_config.save_trainer_interval == 10000
        assert trainer_config.log_interval == 10000
        assert trainer_config.create_env_fn is None
        assert trainer_config.actor_network is None
        assert trainer_config.critic_network is None

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_dqn_trainer_config(self):
        from torchrl.trainers.algorithms.configs.trainers import DQNTrainerConfig

        cfg = DQNTrainerConfig(
            collector=None,
            total_frames=100,
            optim_steps_per_batch=1,
            loss_module=None,
            optimizer=None,
            logger=None,
            save_trainer_file=None,
            replay_buffer=None,
        )

        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.trainers._make_dqn_trainer"
        )
        assert cfg.total_frames == 100
        assert cfg.frame_skip == 1
        assert cfg.clip_grad_norm is True

    def test_hook_config(self):
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.hooks import CountFramesLogConfig

        cfg = CountFramesLogConfig(frame_skip=2, log_pbar=True)
        assert cfg._target_ == "torchrl.trainers.trainers.CountFramesLog"
        hook = instantiate(cfg)
        assert isinstance(hook, CountFramesLog)
        assert hook.frame_skip == 2
        assert hook.log_pbar is True

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    @pytest.mark.parametrize(
        "config_cls, kwargs, hook_cls",
        [
            (
                "BatchSubSamplerConfig",
                {"batch_size": 8, "sub_traj_len": 2, "min_sub_traj_len": 1},
                "BatchSubSampler",
            ),
            ("ClearCudaCacheConfig", {"interval": 10}, "ClearCudaCache"),
            (
                "LogScalarConfig",
                {
                    "key": ["next", "reward"],
                    "logname": "train_reward",
                    "reduction": "max",
                },
                "LogScalar",
            ),
            (
                "LogTimingConfig",
                {"prefix": "perf", "percall": False, "erase": True},
                "LogTiming",
            ),
            (
                "RewardNormalizerConfig",
                {"decay": 0.99, "scale": 0.5},
                "RewardNormalizer",
            ),
            (
                "SelectKeysConfig",
                {"keys": ["observation", "action"]},
                "SelectKeys",
            ),
            (
                "CountFramesLogConfig",
                {"frame_skip": 2, "log_pbar": True},
                "CountFramesLog",
            ),
            (
                "EarlyStoppingConfig",
                {
                    "monitor": "r_training",
                    "mode": "max",
                    "min_delta": 0.01,
                    "patience": 3,
                    "wait_for": 0,
                    "check_finite": True,
                },
                "EarlyStopping",
            ),
        ],
    )
    def test_individual_hook_configs(self, config_cls, kwargs, hook_cls):
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms import configs as configs_module

        cfg = getattr(configs_module, config_cls)(**kwargs)
        hook = instantiate(cfg)
        assert isinstance(hook, getattr(trainers_module, hook_cls))

        # Verify the hook can be registered on a trainer through the same path
        # _register_trainer_hooks uses (i.e. ``hook.register(trainer)`` with no
        # name argument). This catches missing register/state_dict/load_state_dict
        # methods which would otherwise only fail at trainer build time.
        class _MockCollector:
            def set_seed(self, seed, **kwargs):
                return seed

            def update_policy_weights_(self):
                pass

            def shutdown(self):
                pass

            def state_dict(self):
                return {}

            def load_state_dict(self, state_dict):
                pass

        trainer = Trainer(
            collector=_MockCollector(),
            total_frames=None,
            frame_skip=None,
            optim_steps_per_batch=None,
            loss_module=torch.nn.Module(),
            optimizer=None,
            save_trainer_file=None,
        )
        hook.register(trainer)
        # Round-trip the state dict to verify state_dict/load_state_dict are
        # implemented (Trainer.state_dict iterates registered modules).
        hook.load_state_dict(hook.state_dict())

    @pytest.mark.parametrize("name", [None, "custom_name"])
    def test_target_net_updater_hook_registration(self, name):
        class OneBatchCollector:
            init_random_frames = 0

            def __iter__(self):
                yield TensorDict({}, batch_size=[1])

            def shutdown(self):
                pass

        class NoOpStepper(OptimizationStepper):
            def step(self, trainer, sub_batch):
                return TensorDict({"loss": torch.zeros(())}, [])

        loss = DQNLoss(
            TensorDictModule(torch.nn.Linear(1, 2), ["observation"], ["action_value"]),
            action_space="one-hot",
            delay_value=True,
        )
        with torch.no_grad():
            for parameter in loss.value_network_params.values(True, True):
                parameter.zero_()
        updater = SoftUpdate(loss, eps=0.5)
        with torch.no_grad():
            for parameter in loss.value_network_params.values(True, True):
                parameter.fill_(1)
        trainer = Trainer(
            collector=OneBatchCollector(),
            total_frames=1,
            frame_skip=1,
            optim_steps_per_batch=1,
            loss_module=loss,
            optimization_stepper=NoOpStepper(),
            progress_bar=False,
        )
        hook = TargetNetUpdaterHook(updater)
        with pytest.warns(UserWarning, match="From v0.15.1"):
            if name is None:
                hook.register(trainer)
            else:
                hook.register(trainer, name=name)
        trainer.train()
        for target in loss.target_value_network_params.values(True, True):
            torch.testing.assert_close(target, torch.full_like(target, 0.5))

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_ddpg_trainer_config(self):
        from torchrl.trainers.algorithms.configs.trainers import DDPGTrainerConfig

        cfg = DDPGTrainerConfig(
            collector=None,
            total_frames=200,
            optim_steps_per_batch=4,
            loss_module=None,
            optimizer=None,
            logger=None,
            save_trainer_file=None,
            replay_buffer=None,
        )

        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.trainers._make_ddpg_trainer"
        )
        assert cfg.total_frames == 200
        assert cfg.optim_steps_per_batch == 4
        assert cfg.async_collection is False

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_iql_trainer_config(self):
        from torchrl.trainers.algorithms.configs.trainers import IQLTrainerConfig

        cfg = IQLTrainerConfig(
            collector=None,
            total_frames=300,
            optim_steps_per_batch=2,
            loss_module=None,
            optimizer=None,
            logger=None,
            save_trainer_file=None,
            replay_buffer=None,
        )

        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.trainers._make_iql_trainer"
        )
        assert cfg.total_frames == 300
        assert cfg.actor_network is None
        assert cfg.qvalue_network is None
        assert cfg.value_network is None

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_cql_trainer_config(self):
        from torchrl.trainers.algorithms.configs.trainers import CQLTrainerConfig

        cfg = CQLTrainerConfig(
            collector=None,
            total_frames=400,
            optim_steps_per_batch=3,
            loss_module=None,
            optimizer=None,
            logger=None,
            save_trainer_file=None,
            replay_buffer=None,
        )

        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.trainers._make_cql_trainer"
        )
        assert cfg.total_frames == 400
        assert cfg.actor_network is None
        assert cfg.qvalue_network is None

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_td3_trainer_config(self):
        from torchrl.trainers.algorithms.configs.trainers import TD3TrainerConfig

        cfg = TD3TrainerConfig(
            collector=None,
            total_frames=500,
            loss_module=None,
            logger=None,
            replay_buffer=None,
            save_trainer_file=None,
        )

        assert (
            cfg._target_
            == "torchrl.trainers.algorithms.configs.trainers._make_td3_trainer"
        )
        assert cfg.total_frames == 500
        assert cfg.optim_steps_per_batch == 1
        assert cfg.policy_update_delay == 2
        assert cfg.clip_grad_norm is True

    @pytest.mark.parametrize(
        "collector_cls", [AsyncCollector, MultiSyncCollector, MultiAsyncCollector]
    )
    def test_td3_trainer_uses_loss_bounds_without_collector_env(self, collector_cls):
        from torchrl.objectives import SoftUpdate, TD3Loss
        from torchrl.trainers.algorithms.configs.trainers import _make_td3_trainer

        actor = TensorDictSequential(
            TensorDictModule(
                torch.nn.Linear(7, 7),
                in_keys=["observation"],
                out_keys=["param"],
            ),
            TanhModule(
                in_keys=["param"],
                out_keys=["action"],
                low=-1.0,
                high=1.0,
            ),
        )
        qvalue = ValueOperator(
            torch.nn.Linear(14, 1),
            in_keys=["observation", "action"],
            out_keys=["state_action_value"],
        )
        collector = MagicMock(spec=collector_cls)
        collector.total_frames = 16

        with pytest.warns(UserWarning, match="TD3Trainer is an experimental"):
            trainer = _make_td3_trainer(
                collector=collector,
                total_frames=16,
                loss_module=partial(TD3Loss, bounds=(-1.0, 1.0)),
                actor_network=actor,
                qvalue_network=qvalue,
                target_net_updater=partial(SoftUpdate, eps=0.99),
                optimizer=partial(torch.optim.Adam, lr=1e-3),
                logger=None,
                clip_norm=None,
                replay_buffer=None,
                save_trainer_file=None,
                seed=0,
                create_env_fn=None,
            )

        torch.testing.assert_close(trainer.loss_module.min_action, torch.tensor(-1.0))
        torch.testing.assert_close(trainer.loss_module.max_action, torch.tensor(1.0))

    @staticmethod
    def _tanh_normal_actor():
        return ProbabilisticActor(
            TensorDictModule(
                torch.nn.Sequential(torch.nn.Linear(3, 2), NormalParamExtractor()),
                in_keys=["observation"],
                out_keys=["loc", "scale"],
            ),
            in_keys=["loc", "scale"],
            distribution_class=TanhNormal,
        )

    @staticmethod
    def _mock_collector():
        collector = MagicMock(spec=AsyncCollector)
        collector.total_frames = 16
        collector._weight_sync_schemes = None
        return collector

    @pytest.mark.parametrize("with_critic", [True, False])
    def test_ppo_trainer_networks_with_partial_loss(self, with_critic):
        from hydra.utils import instantiate
        from torchrl.objectives import ClipPPOLoss
        from torchrl.trainers.algorithms.configs.trainers import PPOTrainerConfig

        actor = self._tanh_normal_actor()
        critic = (
            ValueOperator(torch.nn.Linear(3, 1), in_keys=["observation"])
            if with_critic
            else None
        )
        cfg = PPOTrainerConfig(
            collector=self._mock_collector,
            total_frames=16,
            optim_steps_per_batch=1,
            loss_module=partial(ClipPPOLoss),
            optimizer=partial(torch.optim.Adam, lr=1e-3),
            actor_network=actor,
            critic_network=critic,
            replay_buffer=None,
            logger=None,
            save_trainer_file=None,
            progress_bar=False,
        )

        with warnings.catch_warnings():
            # experimental-trainer and deprecated-hook warnings
            warnings.simplefilter("ignore")
            trainer = instantiate(cfg)

        assert trainer.loss_module.actor_network is actor
        assert trainer.loss_module.critic_network is critic

    @pytest.mark.parametrize("trainer_name", ["iql", "cql"])
    def test_offline_trainer_networks_as_modules(self, trainer_name):
        from hydra.utils import instantiate
        from torchrl.objectives import CQLLoss, IQLLoss, SoftUpdate
        from torchrl.trainers.algorithms.configs.trainers import (
            CQLTrainerConfig,
            IQLTrainerConfig,
        )

        networks = {
            "actor_network": self._tanh_normal_actor(),
            "qvalue_network": ValueOperator(
                torch.nn.Linear(4, 1), in_keys=["observation", "action"]
            ),
        }
        if trainer_name == "iql":
            config_cls, loss = IQLTrainerConfig, partial(IQLLoss)
            networks["value_network"] = ValueOperator(
                torch.nn.Linear(3, 1), in_keys=["observation"]
            )
        else:
            # The mocked collector has no action spec for CQL's target entropy.
            config_cls = CQLTrainerConfig
            loss = partial(CQLLoss, action_spec=Bounded(-1.0, 1.0, (1,)))
        cfg = config_cls(
            collector=self._mock_collector,
            total_frames=16,
            optim_steps_per_batch=1,
            loss_module=loss,
            optimizer=partial(torch.optim.Adam, lr=1e-3),
            target_net_updater=partial(SoftUpdate, eps=0.99),
            replay_buffer=None,
            logger=None,
            save_trainer_file=None,
            progress_bar=False,
            **networks,
        )

        with warnings.catch_warnings():
            # experimental-trainer and deprecated-hook warnings
            warnings.simplefilter("ignore")
            trainer = instantiate(cfg)

        assert trainer.loss_module.actor_network is networks["actor_network"]
        if trainer_name == "iql":
            assert trainer.loss_module.value_network is networks["value_network"]

    def _sac_loss(self, value_network=False):
        loss = SACLoss(
            self._tanh_normal_actor(),
            ValueOperator(MLP(4, 1, num_cells=[8]), in_keys=["observation", "action"]),
            value_network=ValueOperator(
                MLP(3, 1, num_cells=[8]), in_keys=["observation"]
            )
            if value_network
            else None,
            target_entropy=-1.0,
        )
        loss.make_value_estimator(gamma=0.9)
        return loss

    def _sac_config(self, config_name, loss_module=None, **kwargs):
        return getattr(algorithm_configs, config_name)(
            collector=self._mock_collector,
            total_frames=16,
            optim_steps_per_batch=1,
            loss_module=self._sac_loss() if loss_module is None else loss_module,
            target_net_updater=partial(SoftUpdate, eps=0.99),
            replay_buffer=ReplayBuffer(storage=LazyTensorStorage(4)),
            logger=None,
            save_trainer_file=None,
            progress_bar=False,
            enable_logging=False,
            **kwargs,
        )

    @pytest.mark.parametrize(
        "config_name,value_network",
        [
            ("SACTrainerConfig", False),
            ("OfflineToOnlineTrainerConfig", False),
            ("SACTrainerConfig", True),
        ],
    )
    def test_sac_stepper_built_from_trainer_loss(self, config_name, value_network):

        torch.manual_seed(0)
        cfg = self._sac_config(
            config_name,
            loss_module=self._sac_loss(value_network=value_network),
            optimizer=partial(torch.optim.SGD, lr=0.1),
            actor_update_interval=2,
            collector_policy=partial(TensorDictSequential),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            trainer = instantiate_config(cfg)
        assert trainer.optimizer is None
        loss = trainer.loss_module
        assert trainer.collector_policy[0] is loss.actor_network
        batch = TensorDict(
            {
                "observation": torch.randn(8, 3),
                "action": torch.rand(8, 1) * 2 - 1,
                ("next", "observation"): torch.randn(8, 3),
                ("next", "reward"): torch.randn(8, 1),
                ("next", "done"): torch.zeros(8, 1, dtype=torch.bool),
                ("next", "terminated"): torch.zeros(8, 1, dtype=torch.bool),
            },
            [8],
        )
        moved = []
        for _ in range(2):
            actor = loss.actor_network_params.detach().clone()
            critic = loss.qvalue_network_params.detach().clone()
            alpha = loss.log_alpha.detach().clone()
            value = (
                loss.value_network_params.detach().clone() if value_network else None
            )
            trainer.optimization_stepper.step(trainer, batch)
            if value_network:
                assert not (loss.value_network_params == value).all()
            moved.append(
                (
                    not (loss.actor_network_params == actor).all(),
                    not (loss.qvalue_network_params == critic).all(),
                    not torch.equal(loss.log_alpha.detach(), alpha),
                )
            )
        assert moved == [(True, True, True), (False, True, False)]

    def test_sac_config_rejects_collector_policy_copy(self):

        cfg = self._sac_config(
            "SACTrainerConfig",
            optimizer=partial(torch.optim.SGD, lr=0.1),
            collector_policy=TensorDictSequential(self._tanh_normal_actor()),
        )
        with warnings.catch_warnings(), pytest.raises(
            InstantiationException, match="not a copy"
        ):
            warnings.simplefilter("ignore")
            instantiate_config(cfg)

    def test_sac_config_rejects_stepper_of_another_loss(self):

        other = self._sac_loss()
        stepper = SACOptimizationStepper(
            torch.optim.SGD(
                other.qvalue_network_params.flatten_keys().values(), lr=0.1
            ),
            torch.optim.SGD(other.actor_network_params.flatten_keys().values(), lr=0.1),
        )
        cfg = self._sac_config(
            "SACTrainerConfig", optimizer=None, optimization_stepper=stepper
        )
        with warnings.catch_warnings(), pytest.raises(
            InstantiationException, match="not in the trainer's"
        ):
            warnings.simplefilter("ignore")
            instantiate_config(cfg)


_DQN_TRAINER_YAML = """
defaults:
  - transform@transform0: step_counter
  - transform@transform1: reward_sum
  - env@training_env: batched_env
  - env@training_env.create_env_fn: transformed_env
  - env@training_env.create_env_fn.base_env: gym
  - transform@training_env.create_env_fn.transform: compose
  - model@models.qvalue_model: qvalue
  - network@networks.qvalue_network: mlp
  - collector@collector: sync
  - replay_buffer@replay_buffer: base
  - storage@replay_buffer.storage: lazy_tensor
  - writer@replay_buffer.writer: round_robin
  - sampler@replay_buffer.sampler: random
  - trainer@trainer: dqn
  - optimizer@optimizer: adam
  - loss@loss: dqn
  - target_net_updater@target_net_updater: hard
  - logger@logger: csv
  - _self_

networks:
  qvalue_network:
    out_features: 2
    in_features: 4
    num_cells: [64, 64]

models:
  qvalue_model:
    in_keys: ["observation"]
    action_space: "one-hot"
    network: ${networks.qvalue_network}

transform0:
  max_steps: 500
  step_count_key: "step_count"

transform1:
  in_keys: ["reward"]
  out_keys: ["reward_sum"]

training_env:
  num_workers: 1
  create_env_fn:
    base_env:
      env_name: CartPole-v1
    transform:
      transforms:
        - ${transform0}
        - ${transform1}
    _partial_: true

loss:
  value_network: ${models.qvalue_model}
  loss_function: l2
  delay_value: true
  action_space: "one-hot"
  reward_key: reward
  done_key: done
  terminated_key: terminated
  action_key: action
  action_value_key: action_value
  value_key: chosen_action_value

target_net_updater:
  value_network_update_interval: 50

optimizer:
  lr: 2.5e-4

collector:
  create_env_fn: ${training_env}
  policy: ${models.qvalue_model}
  total_frames: 500
  frames_per_batch: 100
  init_random_frames: 100
  _partial_: true

replay_buffer:
  storage:
    max_size: 1000
    device: cpu
    ndim: 1
  sampler:
  writer:
    compilable: false
  batch_size: 32

logger:
  exp_name: test_dqn

trainer:
  collector: ${collector}
  optimizer: ${optimizer}
  replay_buffer: ${replay_buffer}
  target_net_updater: ${target_net_updater}
  loss_module: ${loss}
  value_network: ${models.qvalue_model}
  logger: ${logger}
  total_frames: ${collector.total_frames}
  frame_skip: 1
  clip_grad_norm: true
  clip_norm: 10.0
  progress_bar: false
  seed: 42
  save_trainer_interval: 10000
  log_interval: 10000
  save_trainer_file: null
  optim_steps_per_batch: 2
  async_collection: false
"""


_SOTA_DIR = Path(__file__).parents[1] / "sota-implementations"
_SOTA_TRAINER_CONFIGS = sorted(
    [
        *_SOTA_DIR.glob("*_trainer/config/*.yaml"),
        *_SOTA_DIR.glob("vla_grpo/config/*.yaml"),
    ]
)


@pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
@pytest.mark.parametrize(
    "config_file",
    _SOTA_TRAINER_CONFIGS,
    ids=[f"{path.parents[1].name}/{path.stem}" for path in _SOTA_TRAINER_CONFIGS],
)
def test_sota_trainer_config_runs_in_output_dir(config_file):
    """Every SOTA trainer config makes Hydra run in its own output dir, so runs don't share checkpoints and logs."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(config_file.parent), version_base="1.3"):
        cfg = compose(config_name=config_file.stem, return_hydra_config=True)
    assert cfg.hydra.job.chdir is True


# Overrides that let the MuJoCo recipes run on Pendulum-v1 and keep the number
# of worker processes small. They do not touch the settings under test.
_SOTA_RECIPE_OVERRIDES = {
    "sac_trainer": [
        "training_env.create_env_fn.base_env.env_name=Pendulum-v1",
        "training_env.num_workers=1",
        "collector.num_workers=2",
        "networks.policy_network.in_features=3",
        "networks.policy_network.out_features=2",
        "networks.qvalue_network.in_features=4",
        "networks.value_network.in_features=3",
    ],
    "td3_trainer": [
        "training_env.base_env.create_env_fn.env_name=Pendulum-v1",
        "training_env.base_env.num_workers=1",
        "networks.policy_network.in_features=3",
        "networks.policy_network.out_features=1",
        "networks.qvalue_network.in_features=4",
    ],
}


@pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
@pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
@pytest.mark.skipif(
    not _configs_available, reason="Config system requires hydra-core and omegaconf"
)
@pytest.mark.parametrize(
    "recipe,config_name,trainer_cls_name",
    [
        ("a2c_trainer", "config", "A2CTrainer"),
        ("reinforce_trainer", "config", "ReinforceTrainer"),
        ("sac_trainer", "config", "SACTrainer"),
        ("sac_trainer", "config_async", "SACTrainer"),
        ("td3_trainer", "config", "TD3Trainer"),
    ],
)
def test_sota_trainer_recipe_builds(recipe, config_name, trainer_cls_name):
    """The shipped trainer recipes build their trainer on any machine (#4731)."""
    from torchrl.trainers.algorithms.configs import instantiate_trainer

    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(_SOTA_DIR / recipe / "config"), version_base="1.3"
    ):
        cfg = compose(
            config_name=config_name,
            overrides=["trainer.logger=null", *_SOTA_RECIPE_OVERRIDES.get(recipe, [])],
        )
    with warnings.catch_warnings():
        # building a recipe emits unrelated deprecation and future warnings
        warnings.simplefilter("ignore")
        trainer = instantiate_trainer(cfg)
    try:
        assert type(trainer).__name__ == trainer_cls_name
        policy_devices = {
            p.device.type for p in trainer.loss_module.actor_network.parameters()
        }
        assert policy_devices == {"cpu"}
    finally:
        trainer.collector.shutdown()


@pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
@pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
@pytest.mark.skipif(
    not _configs_available, reason="Config system requires hydra-core and omegaconf"
)
def test_onpolicy_trainer_build_error_shuts_down_collector():
    """A trainer that fails to build does not leave collector workers running."""
    from torchrl.trainers.algorithms.configs import instantiate_trainer

    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(_SOTA_DIR / "a2c_trainer" / "config"), version_base="1.3"
    ):
        cfg = compose(
            config_name="config",
            overrides=["trainer.logger=null", "trainer.weight_update_map=null"],
        )
    children_before = set(mp.active_children())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(Exception, match="weight_update_map was not provided"):
            instantiate_trainer(cfg)
    assert set(mp.active_children()) <= children_before


@pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
@pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
@pytest.mark.skipif(
    not _python_version_compatible, reason="Python 3.10+ required for config system"
)
@pytest.mark.skipif(
    not _configs_available, reason="Config system requires hydra-core and omegaconf"
)
@pytest.mark.skipif(
    sys.version_info >= (3, 14),
    reason="hydra-core argparse integration is not compatible with Python 3.14+",
)
class TestHydraParsing:
    @pytest.fixture(autouse=True, scope="module")
    @classmethod
    def init_hydra(cls):
        from hydra.core.global_hydra import GlobalHydra

        GlobalHydra.instance().clear()
        from hydra import initialize_config_module
        from torchrl.trainers.algorithms.configs import _register_configs

        # Register the configs manually for testing
        _register_configs()
        initialize_config_module(
            "torchrl.trainers.algorithms.configs", version_base="1.3"
        )

    def _run_hydra_test(
        self, tmpdir, yaml_config, test_script_content, success_message="SUCCESS"
    ):
        """Helper function to run a Hydra test with subprocess approach."""
        # Create a test script that follows the pattern
        test_script = tmpdir / "test.py"

        script_content = f"""
import hydra
import torchrl
from torchrl.trainers.algorithms.configs.common import Config

@hydra.main(config_path="config", config_name="config", version_base="1.3")
def main(cfg):
{test_script_content}
    print("{success_message}")
    return True

if __name__ == "__main__":
    main()
"""

        with open(test_script, "w") as f:
            f.write(script_content)

        # Create the config directory structure
        config_dir = tmpdir / "config"
        config_dir.mkdir()

        config_file = config_dir / "config.yaml"
        with open(config_file, "w") as f:
            f.write(yaml_config)

        # Run the test script using subprocess
        try:
            result = subprocess.run(
                [sys.executable, str(test_script)],
                cwd=str(tmpdir),
                capture_output=True,
                text=True,
                timeout=120,
            )

            if result.returncode == 0:
                assert success_message in result.stdout
                torchrl_logger.info("Test passed!")
            else:
                # Filter out known Hydra warnings that shouldn't cause test failures
                stderr_lines = (
                    result.stderr.strip().split("\n") if result.stderr.strip() else []
                )
                filtered_stderr = []
                for line in stderr_lines:
                    # Skip the Hydra working directory warning and related warnings
                    if any(
                        warning_text in line
                        for warning_text in [
                            "Future Hydra versions will no longer change working directory at job runtime by default",
                            "UserWarning: Future Hydra versions will no longer change working directory",
                            "hydra/_internal/hydra.py",
                        ]
                    ):
                        continue
                    filtered_stderr.append(line)

                filtered_stderr_text = "\n".join(filtered_stderr).strip()

                # Only fail if there are actual errors after filtering warnings
                if filtered_stderr_text:
                    torchrl_logger.error(f"Test failed: {filtered_stderr_text}")
                    torchrl_logger.error(f"stdout: {result.stdout}")
                    raise AssertionError(f"Test failed: {filtered_stderr_text}")
                else:
                    # No real errors, just warnings - treat as success if stdout contains success message
                    assert success_message in result.stdout
                    torchrl_logger.info("Test passed (with warnings filtered)!")

        except subprocess.TimeoutExpired:
            raise AssertionError("Test timed out")
        except Exception:
            raise

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_simple_env_config(self, tmpdir):
        """Test simple environment configuration without any transforms or batching."""
        yaml_config = """
defaults:
  - env: gym
  - _self_

env:
  env_name: CartPole-v1
"""

        test_code = """
    env = hydra.utils.instantiate(cfg.env)
    assert isinstance(env, torchrl.envs.EnvBase)
    assert env.env_name == "CartPole-v1"
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_batched_env_config(self, tmpdir):
        """Test batched environment configuration without transforms."""
        yaml_config = """
defaults:
  - env@training_env: batched_env
  - env@training_env.create_env_fn: gym
  - _self_

training_env:
  num_workers: 2
  create_env_fn:
    env_name: CartPole-v1
    _partial_: true
"""

        test_code = """
    env = hydra.utils.instantiate(cfg.training_env)
    assert isinstance(env, torchrl.envs.EnvBase)
    assert env.num_workers == 2
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_batched_env_with_one_transform(self, tmpdir):
        """Test batched environment with one transform."""
        yaml_config = """
defaults:
  - env@training_env: batched_env
  - env@training_env.create_env_fn: transformed_env
  - env@training_env.create_env_fn.base_env: gym
  - transform@training_env.create_env_fn.transform: noop_reset
  - _self_

training_env:
  num_workers: 2
  create_env_fn:
    base_env:
      env_name: CartPole-v1
    transform:
      noops: 10
      random: true
"""

        test_code = """
    env = hydra.utils.instantiate(cfg.training_env)
    assert isinstance(env, torchrl.envs.EnvBase)
    assert env.num_workers == 2
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_batched_env_with_two_transforms(self, tmpdir):
        """Test batched environment with two transforms using Compose."""
        yaml_config = """
defaults:
  - env@training_env: batched_env
  - env@training_env.create_env_fn: transformed_env
  - env@training_env.create_env_fn.base_env: gym
  - transform@training_env.create_env_fn.transform: compose
  - transform@transform0: noop_reset
  - transform@transform1: step_counter
  - _self_

transform0:
  noops: 10
  random: true

transform1:
  max_steps: 200
  step_count_key: "step_count"

training_env:
  num_workers: 2
  create_env_fn:
    base_env:
      env_name: CartPole-v1
    transform:
      transforms:
        - ${transform0}
        - ${transform1}
    _partial_: true
"""

        test_code = """
    env = hydra.utils.instantiate(cfg.training_env)
    assert isinstance(env, torchrl.envs.EnvBase)
    assert env.num_workers == 2
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_simple_config_instantiation(self, tmpdir):
        """Test that simple configs can be instantiated using registered names."""
        yaml_config = """
defaults:
  - env: gym
  - network: mlp
  - _self_

env:
  env_name: CartPole-v1

network:
  in_features: 10
  out_features: 5
"""

        test_code = """
    # Test environment config
    env = hydra.utils.instantiate(cfg.env)
    assert isinstance(env, torchrl.envs.EnvBase)
    assert env.env_name == "CartPole-v1"

    # Test network config
    network = hydra.utils.instantiate(cfg.network)
    assert isinstance(network, torchrl.modules.MLP)
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_env_parsing(self, tmpdir):
        """Test environment parsing with overrides."""
        yaml_config = """
defaults:
  - env: gym
  - _self_

env:
  env_name: CartPole-v1
"""

        test_code = """
    env = hydra.utils.instantiate(cfg.env)
    assert isinstance(env, torchrl.envs.EnvBase)
    assert env.env_name == "CartPole-v1"
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_env_parsing_with_file(self, tmpdir):
        """Test environment parsing with file config."""
        yaml_config = """
defaults:
  - env: gym
  - _self_

env:
  env_name: CartPole-v1
"""

        test_code = """
    env = hydra.utils.instantiate(cfg.env)
    assert isinstance(env, torchrl.envs.EnvBase)
    assert env.env_name == "CartPole-v1"
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_collector_parsing_with_file(self, tmpdir):
        """Test collector parsing with file config."""
        yaml_config = """
defaults:
  - env: gym
  - model: tanh_normal
  - network: mlp
  - collector: sync
  - _self_

network:
  out_features: 2
  in_features: 4

model:
  return_log_prob: true
  in_keys: ["observation"]
  param_keys: ["loc", "scale"]
  out_keys: ["action"]
  network:
    out_features: 2
    in_features: 4

env:
  env_name: CartPole-v1

collector:
  create_env_fn: ${env}
  policy: ${model}
  total_frames: 1000
  frames_per_batch: 100
"""

        test_code = """
    collector = hydra.utils.instantiate(cfg.collector)
    assert isinstance(collector, torchrl.collectors.Collector)
    # Just verify we can create the collector without running it
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_trainer_parsing_with_file(self, tmpdir):
        """Test trainer parsing with file config."""
        os.makedirs(tmpdir / "save", exist_ok=True)

        yaml_config = f"""
defaults:
  - env@training_env: gym
  - model@models.policy_model: tanh_normal
  - model@models.value_model: value
  - network@networks.policy_network: mlp
  - network@networks.value_network: mlp
  - collector@data_collector: sync
  - replay_buffer@replay_buffer: base
  - storage@storage: tensor
  - sampler@sampler: without_replacement
  - writer@writer: round_robin
  - trainer@trainer: ppo
  - optimizer@optimizer: adam
  - loss@loss: ppo
  - logger@logger: csv
  - _self_

networks:
  policy_network:
    out_features: 2
    in_features: 4

  value_network:
    out_features: 1
    in_features: 4

models:
  policy_model:
    return_log_prob: true
    in_keys: ["observation"]
    param_keys: ["loc", "scale"]
    out_keys: ["action"]
    network: ${{networks.policy_network}}

  value_model:
    in_keys: ["observation"]
    out_keys: ["state_value"]
    network: ${{networks.value_network}}

training_env:
  env_name: CartPole-v1

storage:
  max_size: 1000
  device: cpu
  ndim: 1

replay_buffer:
  storage: ${{storage}}
  sampler: ${{sampler}}
  writer: ${{writer}}

loss:
  actor_network: ${{models.policy_model}}
  critic_network: ${{models.value_model}}

data_collector:
  create_env_fn: ${{training_env}}
  policy: ${{models.policy_model}}
  total_frames: 1000
  frames_per_batch: 100

optimizer:
  lr: 0.001

logger:
  exp_name: test_exp

trainer:
  collector: ${{data_collector}}
  optimizer: ${{optimizer}}
  replay_buffer: ${{replay_buffer}}
  loss_module: ${{loss}}
  logger: ${{logger}}
  total_frames: 1000
  frame_skip: 1
  clip_grad_norm: true
  clip_norm: 100.0
  progress_bar: false
  seed: 42
  save_trainer_interval: 100
  log_interval: 100
  save_trainer_file: {tmpdir}/save/ckpt.pt
  optim_steps_per_batch: 1
"""

        test_code = """
    # Just verify we can instantiate the main components without running
    loss = hydra.utils.instantiate(cfg.loss)
    assert isinstance(loss, torchrl.objectives.PPOLoss)

    collector = hydra.utils.instantiate(cfg.data_collector)
    assert isinstance(collector, torchrl.collectors.Collector)

    trainer = hydra.utils.instantiate(cfg.trainer)
    assert isinstance(trainer, torchrl.trainers.algorithms.ppo.PPOTrainer)
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_ppo_ewma_trainer_parsing_with_file(self, tmpdir):
        """PPO-EWMA: a soft target updater on a delay_actor loss reaches the trainer."""
        os.makedirs(tmpdir / "save", exist_ok=True)

        yaml_config = f"""
defaults:
  - env@training_env: gym
  - model@models.policy_model: tanh_normal
  - model@models.value_model: value
  - network@networks.policy_network: mlp
  - network@networks.value_network: mlp
  - collector@data_collector: sync
  - replay_buffer@replay_buffer: base
  - storage@storage: tensor
  - sampler@sampler: without_replacement
  - writer@writer: round_robin
  - trainer@trainer: ppo
  - optimizer@optimizer: adam
  - loss@loss: ppo
  - target_net_updater@target_net_updater: soft
  - logger@logger: csv
  - _self_

networks:
  policy_network:
    out_features: 2
    in_features: 4

  value_network:
    out_features: 1
    in_features: 4

models:
  policy_model:
    return_log_prob: true
    in_keys: ["observation"]
    param_keys: ["loc", "scale"]
    out_keys: ["action"]
    network: ${{networks.policy_network}}

  value_model:
    in_keys: ["observation"]
    out_keys: ["state_value"]
    network: ${{networks.value_network}}

training_env:
  env_name: CartPole-v1

storage:
  max_size: 1000
  device: cpu
  ndim: 1

replay_buffer:
  storage: ${{storage}}
  sampler: ${{sampler}}
  writer: ${{writer}}

loss:
  actor_network: ${{models.policy_model}}
  critic_network: ${{models.value_model}}
  delay_actor: true
  max_importance_ratio: 100.0

target_net_updater:
  eps: 0.889
  tau: null

data_collector:
  create_env_fn: ${{training_env}}
  policy: ${{models.policy_model}}
  total_frames: 1000
  frames_per_batch: 100

optimizer:
  lr: 0.001

logger:
  exp_name: test_exp

trainer:
  collector: ${{data_collector}}
  optimizer: ${{optimizer}}
  replay_buffer: ${{replay_buffer}}
  loss_module: ${{loss}}
  target_net_updater: ${{target_net_updater}}
  logger: ${{logger}}
  total_frames: 1000
  frame_skip: 1
  clip_grad_norm: true
  clip_norm: 100.0
  progress_bar: false
  seed: 42
  save_trainer_interval: 100
  log_interval: 100
  save_trainer_file: {tmpdir}/save/ckpt.pt
  optim_steps_per_batch: 1
"""

        test_code = """
    trainer = hydra.utils.instantiate(cfg.trainer)
    assert isinstance(trainer, torchrl.trainers.algorithms.ppo.PPOTrainer)
    assert trainer.loss_module.delay_actor
    assert float(trainer.loss_module.max_importance_ratio) == 100.0
    assert isinstance(trainer.target_net_updater, torchrl.objectives.SoftUpdate)
    assert trainer.target_net_updater.eps == 0.889
    # the updater is stepped after every optimizer step
    assert any(
        isinstance(getattr(op, "__wrapped__", op), torchrl.trainers.trainers.TargetNetUpdaterHook)
        for op, _ in trainer._post_optim_ops
    )
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_a2c_trainer_parsing_with_file(self, tmpdir):
        """Test A2C trainer parsing with file config."""
        os.makedirs(tmpdir / "save", exist_ok=True)

        yaml_config = f"""
defaults:
  - env@training_env: gym
  - model@models.policy_model: tanh_normal
  - model@models.value_model: value
  - network@networks.policy_network: mlp
  - network@networks.value_network: mlp
  - collector@data_collector: sync
  - replay_buffer@replay_buffer: base
  - storage@storage: tensor
  - sampler@sampler: without_replacement
  - writer@writer: round_robin
  - trainer@trainer: a2c
  - optimizer@optimizer: adam
  - loss@loss: a2c
  - logger@logger: csv
  - _self_

networks:
  policy_network:
    out_features: 2
    in_features: 4

  value_network:
    out_features: 1
    in_features: 4

models:
  policy_model:
    return_log_prob: true
    in_keys: ["observation"]
    param_keys: ["loc", "scale"]
    out_keys: ["action"]
    network: ${{networks.policy_network}}

  value_model:
    in_keys: ["observation"]
    out_keys: ["state_value"]
    network: ${{networks.value_network}}

training_env:
  env_name: CartPole-v1

storage:
  max_size: 1000
  device: cpu
  ndim: 1

replay_buffer:
  storage: ${{storage}}
  sampler: ${{sampler}}
  writer: ${{writer}}

loss:
  actor_network: ${{models.policy_model}}
  critic_network: ${{models.value_model}}

data_collector:
  create_env_fn: ${{training_env}}
  policy: ${{models.policy_model}}
  total_frames: 1000
  frames_per_batch: 100

optimizer:
  lr: 0.001

logger:
  exp_name: test_exp

trainer:
  collector: ${{data_collector}}
  optimizer: ${{optimizer}}
  replay_buffer: ${{replay_buffer}}
  loss_module: ${{loss}}
  logger: ${{logger}}
  total_frames: 1000
  frame_skip: 1
  clip_grad_norm: true
  clip_norm: 100.0
  progress_bar: false
  seed: 42
  save_trainer_interval: 100
  log_interval: 100
  save_trainer_file: {tmpdir}/save/ckpt.pt
  optim_steps_per_batch: 1
"""

        test_code = """
    # Just verify we can instantiate the main components without running
    loss = hydra.utils.instantiate(cfg.loss)
    assert isinstance(loss, torchrl.objectives.A2CLoss)

    collector = hydra.utils.instantiate(cfg.data_collector)
    assert isinstance(collector, torchrl.collectors.Collector)

    trainer = hydra.utils.instantiate(cfg.trainer)
    assert isinstance(trainer, torchrl.trainers.algorithms.a2c.A2CTrainer)
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_reinforce_trainer_parsing_with_file(self, tmpdir):
        """Test REINFORCE trainer parsing with file config."""
        os.makedirs(tmpdir / "save", exist_ok=True)

        yaml_config = f"""
defaults:
  - env@training_env: gym
  - model@models.policy_model: tanh_normal
  - model@models.value_model: value
  - network@networks.policy_network: mlp
  - network@networks.value_network: mlp
  - collector@data_collector: sync
  - replay_buffer@replay_buffer: base
  - storage@storage: tensor
  - sampler@sampler: without_replacement
  - writer@writer: round_robin
  - trainer@trainer: reinforce
  - optimizer@optimizer: adam
  - loss@loss: reinforce
  - logger@logger: csv
  - _self_

networks:
  policy_network:
    out_features: 2
    in_features: 4

  value_network:
    out_features: 1
    in_features: 4

models:
  policy_model:
    return_log_prob: true
    in_keys: ["observation"]
    param_keys: ["loc", "scale"]
    out_keys: ["action"]
    network: ${{networks.policy_network}}

  value_model:
    in_keys: ["observation"]
    out_keys: ["state_value"]
    network: ${{networks.value_network}}

training_env:
  env_name: CartPole-v1

storage:
  max_size: 1000
  device: cpu
  ndim: 1

replay_buffer:
  storage: ${{storage}}
  sampler: ${{sampler}}
  writer: ${{writer}}

loss:
  actor_network: ${{models.policy_model}}
  critic_network: ${{models.value_model}}

data_collector:
  create_env_fn: ${{training_env}}
  policy: ${{models.policy_model}}
  total_frames: 1000
  frames_per_batch: 100

optimizer:
  lr: 0.001

logger:
  exp_name: test_exp

trainer:
  collector: ${{data_collector}}
  optimizer: ${{optimizer}}
  replay_buffer: ${{replay_buffer}}
  loss_module: ${{loss}}
  logger: ${{logger}}
  total_frames: 1000
  frame_skip: 1
  clip_grad_norm: true
  clip_norm: 100.0
  progress_bar: false
  seed: 42
  save_trainer_interval: 100
  log_interval: 100
  save_trainer_file: {tmpdir}/save/ckpt.pt
  optim_steps_per_batch: 1
"""

        test_code = """
    # Just verify we can instantiate the main components without running
    loss = hydra.utils.instantiate(cfg.loss)
    assert isinstance(loss, torchrl.objectives.ReinforceLoss)

    collector = hydra.utils.instantiate(cfg.data_collector)
    assert isinstance(collector, torchrl.collectors.Collector)

    trainer = hydra.utils.instantiate(cfg.trainer)
    assert isinstance(trainer, torchrl.trainers.algorithms.reinforce.ReinforceTrainer)
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_dqn_trainer_parsing_with_file(self, tmpdir):
        """Test DQN trainer parsing with Hydra config."""
        yaml_config = _DQN_TRAINER_YAML

        test_code = """
    trainer = hydra.utils.instantiate(cfg.trainer)
    assert isinstance(trainer, torchrl.trainers.algorithms.dqn.DQNTrainer)
    trainer.shutdown()
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_dqn_resume(self, tmpdir):
        """Train, then resume from the rotation directory in a fresh trainer."""
        yaml_config = (
            _DQN_TRAINER_YAML.replace(
                "  - _self_\n",
                "  - checkpoint@checkpoint: base\n"
                "  - checkpoint_rotation@checkpoint_rotation: base\n"
                "  - _self_\n",
            )
            .replace(
                "\ntrainer:\n",
                "\nresume: null\n\ncheckpoint_rotation:\n"
                "  directory: checkpoints\n  keep_last: 2\n\ntrainer:\n",
            )
            .replace(
                "  save_trainer_file: null\n",
                "  save_trainer_file: null\n"
                "  checkpoint: ${checkpoint}\n"
                "  checkpoint_rotation: ${checkpoint_rotation}\n",
            )
        )

        test_code = """
    from torchrl.trainers.algorithms.configs import instantiate_trainer
    trainer = instantiate_trainer(cfg)
    assert {"config", "rng", "replay_buffer"} <= set(trainer.checkpoint.components)
    trainer.train()
    assert trainer.collected_frames == 500
    assert trainer.checkpoint_rotation.latest() is not None
    cfg.resume = "checkpoints"
    restored = instantiate_trainer(
        cfg, overrides=["resume=checkpoints", "collector.total_frames=800"]
    )
    assert restored.collected_frames == 500
    assert restored.total_frames == 800
    assert len(restored.replay_buffer) == 500
    restored.train()
    assert restored.collected_frames == 800
    assert restored.checkpoint_rotation.directory == trainer.checkpoint_rotation.directory
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_dqn_trainer_parsing_with_hook_config(self, tmpdir):
        """Test DQN trainer parsing with hook configs."""
        yaml_config = """
defaults:
  - transform@transform0: step_counter
  - transform@transform1: reward_sum
  - env@training_env: batched_env
  - env@training_env.create_env_fn: transformed_env
  - env@training_env.create_env_fn.base_env: gym
  - transform@training_env.create_env_fn.transform: compose
  - model@models.qvalue_model: qvalue
  - network@networks.qvalue_network: mlp
  - collector@collector: sync
  - replay_buffer@replay_buffer: base
  - storage@replay_buffer.storage: lazy_tensor
  - writer@replay_buffer.writer: round_robin
  - sampler@replay_buffer.sampler: random
  - trainer@trainer: dqn
  - optimizer@optimizer: adam
  - loss@loss: dqn
  - target_net_updater@target_net_updater: hard
  - logger@logger: csv
  - hook@hook0: count_frames_log
  - _self_

networks:
  qvalue_network:
    out_features: 2
    in_features: 4
    num_cells: [64, 64]

models:
  qvalue_model:
    in_keys: ["observation"]
    action_space: "one-hot"
    network: ${networks.qvalue_network}

transform0:
  max_steps: 500
  step_count_key: "step_count"

transform1:
  in_keys: ["reward"]
  out_keys: ["reward_sum"]

training_env:
  num_workers: 1
  create_env_fn:
    base_env:
      env_name: CartPole-v1
    transform:
      transforms:
        - ${transform0}
        - ${transform1}
    _partial_: true

loss:
  value_network: ${models.qvalue_model}
  loss_function: l2
  delay_value: true
  action_space: "one-hot"

target_net_updater:
  value_network_update_interval: 50

optimizer:
  lr: 2.5e-4

collector:
  create_env_fn: ${training_env}
  policy: ${models.qvalue_model}
  total_frames: 500
  frames_per_batch: 100
  init_random_frames: 100
  _partial_: true

replay_buffer:
  storage:
    max_size: 1000
    device: cpu
    ndim: 1
  sampler:
  writer:
    compilable: false
  batch_size: 32

logger:
  exp_name: test_dqn_with_hook

hook0:
  frame_skip: 1
  log_pbar: false

trainer:
  collector: ${collector}
  optimizer: ${optimizer}
  replay_buffer: ${replay_buffer}
  target_net_updater: ${target_net_updater}
  loss_module: ${loss}
  value_network: ${models.qvalue_model}
  logger: ${logger}
  total_frames: ${collector.total_frames}
  frame_skip: 1
  clip_grad_norm: true
  clip_norm: 10.0
  progress_bar: false
  seed: 42
  save_trainer_interval: 10000
  log_interval: 10000
  save_trainer_file: null
  optim_steps_per_batch: 2
  async_collection: false
  hooks:
    - ${hook0}
"""

        test_code = """
    trainer = hydra.utils.instantiate(cfg.trainer)
    assert isinstance(trainer, torchrl.trainers.algorithms.dqn.DQNTrainer)
    assert any(
        isinstance(module, torchrl.trainers.CountFramesLog)
        for module in trainer._modules.values()
    )
    trainer.collector.shutdown()
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_dqn_trainer_iql_style_parsing_with_file(self, tmpdir):
        """Test DQN trainer parsing with iql-style key routing."""
        yaml_config = """
defaults:
  - transform@transform0: step_counter
  - transform@transform1: reward_sum
  - env@training_env: batched_env
  - env@training_env.create_env_fn: transformed_env
  - env@training_env.create_env_fn.base_env: gym
  - transform@training_env.create_env_fn.transform: compose
  - model@models.qvalue_model: qvalue
  - network@networks.qvalue_network: mlp
  - collector@collector: sync
  - replay_buffer@replay_buffer: base
  - storage@replay_buffer.storage: lazy_tensor
  - writer@replay_buffer.writer: round_robin
  - sampler@replay_buffer.sampler: random
  - trainer@trainer: dqn
  - optimizer@optimizer: adam
  - loss@loss: dqn
  - target_net_updater@target_net_updater: hard
  - logger@logger: csv
  - _self_

networks:
  qvalue_network:
    out_features: 2
    in_features: 4
    num_cells: [64, 64]

models:
  qvalue_model:
    in_keys: ["observation"]
    action_space: "one-hot"
    network: ${networks.qvalue_network}

transform0:
  max_steps: 500
  step_count_key: "step_count"

transform1:
  in_keys: ["reward"]
  out_keys: ["reward_sum"]

training_env:
  num_workers: 1
  create_env_fn:
    base_env:
      env_name: CartPole-v1
    transform:
      transforms:
        - ${transform0}
        - ${transform1}
    _partial_: true

loss:
  value_network: ${models.qvalue_model}
  loss_function: l2
  delay_value: true
  action_space: "one-hot"

target_net_updater:
  value_network_update_interval: 50

optimizer:
  lr: 2.5e-4

collector:
  create_env_fn: ${training_env}
  policy: ${models.qvalue_model}
  total_frames: 500
  frames_per_batch: 100
  init_random_frames: 100
  _partial_: true

replay_buffer:
  storage:
    max_size: 1000
    device: cpu
    ndim: 1
  sampler:
  writer:
    compilable: false
  batch_size: 32

logger:
  exp_name: test_dqn_iql_style

trainer:
  collector: ${collector}
  optimizer: ${optimizer}
  replay_buffer: ${replay_buffer}
  target_net_updater: ${target_net_updater}
  loss_module: ${loss}
  value_network: ${models.qvalue_model}
  logger: ${logger}
  total_frames: ${collector.total_frames}
  frame_skip: 1
  clip_grad_norm: true
  clip_norm: 10.0
  progress_bar: false
  seed: 42
  save_trainer_interval: 10000
  log_interval: 10000
  save_trainer_file: null
  optim_steps_per_batch: 2
  mixing_strategy: iql
  reward_key: reward
  episode_reward_key: reward_sum
  done_key: done
  terminated_key: terminated
  action_key: action
  observation_key: observation
  async_collection: false
"""

        test_code = """
    trainer = hydra.utils.instantiate(cfg.trainer)
    assert isinstance(trainer, torchrl.trainers.algorithms.dqn.DQNTrainer)
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_dqn_trainer_qmix_style_parsing_with_file(self, tmpdir):
        """Test DQN trainer parsing with qmix-style loss and mixer config."""
        yaml_config = """
defaults:
  - transform@transform0: step_counter
  - transform@transform1: reward_sum
  - env@training_env: batched_env
  - env@training_env.create_env_fn: transformed_env
  - env@training_env.create_env_fn.base_env: gym
  - transform@training_env.create_env_fn.transform: compose
  - model@models.qvalue_model: qvalue
  - network@networks.qvalue_network: mlp
  - network@networks.mixer_network: qmixer
  - collector@collector: sync
  - replay_buffer@replay_buffer: base
  - storage@replay_buffer.storage: lazy_tensor
  - writer@replay_buffer.writer: round_robin
  - sampler@replay_buffer.sampler: random
  - trainer@trainer: dqn
  - optimizer@optimizer: adam
  - loss@loss: mixer
  - target_net_updater@target_net_updater: soft
  - logger@logger: csv
  - _self_

networks:
  qvalue_network:
    out_features: 2
    in_features: 4
    num_cells: [64, 64]

  mixer_network:
    state_shape: [4]
    n_agents: 1
    mixing_embed_dim: 16

models:
  qvalue_model:
    in_keys: ["observation"]
    action_space: "one-hot"
    network: ${networks.qvalue_network}

  mixer_model:
    _target_: torchrl.trainers.algorithms.configs.modules._make_tensordict_module
    module: ${networks.mixer_network}
    in_keys: ["chosen_action_value", "observation"]
    out_keys: ["chosen_action_value"]

transform0:
  max_steps: 500
  step_count_key: "step_count"

transform1:
  in_keys: ["reward"]
  out_keys: ["reward_sum"]

training_env:
  num_workers: 1
  create_env_fn:
    base_env:
      env_name: CartPole-v1
    transform:
      transforms:
        - ${transform0}
        - ${transform1}
    _partial_: true

loss:
  local_value_network: ${models.qvalue_model}
  mixer_network: ${models.mixer_model}
  loss_function: l2
  delay_value: true
  action_space: "one-hot"
  gamma: 0.99
  reward_key: reward
  done_key: done
  terminated_key: terminated
  action_key: action
  action_value_key: action_value
  local_value_key: chosen_action_value
  global_value_key: chosen_action_value

target_net_updater:
  tau: 0.005

optimizer:
  lr: 2.5e-4

collector:
  create_env_fn: ${training_env}
  policy: ${models.qvalue_model}
  total_frames: 500
  frames_per_batch: 100
  init_random_frames: 100
  _partial_: true

replay_buffer:
  storage:
    max_size: 1000
    device: cpu
    ndim: 1
  sampler:
  writer:
    compilable: false
  batch_size: 32

logger:
  exp_name: test_dqn_qmix_style

trainer:
  collector: ${collector}
  optimizer: ${optimizer}
  replay_buffer: ${replay_buffer}
  target_net_updater: ${target_net_updater}
  loss_module: ${loss}
  value_network: ${models.qvalue_model}
  logger: ${logger}
  total_frames: ${collector.total_frames}
  frame_skip: 1
  clip_grad_norm: true
  clip_norm: 10.0
  progress_bar: false
  seed: 42
  save_trainer_interval: 10000
  log_interval: 10000
  save_trainer_file: null
  optim_steps_per_batch: 2
  mixing_strategy: qmix
  reward_key: reward
  episode_reward_key: reward_sum
  aggregated_reward_key: reward
  aggregated_episode_reward_key: reward_sum
  done_key: done
  terminated_key: terminated
  action_key: action
  observation_key: observation
  async_collection: false
"""

        test_code = """
    trainer = hydra.utils.instantiate(cfg.trainer)
    assert isinstance(trainer, torchrl.trainers.algorithms.dqn.DQNTrainer)
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_ddpg_trainer_parsing_with_file(self, tmpdir):
        """Test DDPG trainer parsing with Hydra config."""
        yaml_config = """
defaults:
  - transform@transform0: step_counter
  - transform@transform1: double_to_float
  - transform@transform2: reward_sum
  - env@training_env: batched_env
  - env@training_env.create_env_fn: transformed_env
  - env@training_env.create_env_fn.base_env: gym
  - transform@training_env.create_env_fn.transform: compose
  - model@models.value_model: value
  - network@networks.actor_network: mlp
  - network@networks.value_network: mlp
  - collector@collector: sync
  - replay_buffer@replay_buffer: base
  - storage@replay_buffer.storage: lazy_tensor
  - writer@replay_buffer.writer: round_robin
  - sampler@replay_buffer.sampler: random
  - trainer@trainer: ddpg
  - optimizer@optimizer: adam
  - loss@loss: ddpg
  - target_net_updater@target_net_updater: soft
  - logger@logger: csv
  - _self_

networks:
  actor_network:
    out_features: 1
    in_features: 3
    num_cells: [64, 64]

  value_network:
    out_features: 1
    in_features: 4
    num_cells: [64, 64]

models:
  actor_module:
    _target_: torchrl.trainers.algorithms.configs.modules._make_tensordict_module
    module: ${networks.actor_network}
    in_keys: ["observation"]
    out_keys: ["param"]

  actor_tanh:
    _target_: torchrl.trainers.algorithms.configs.modules._make_tanh_module
    in_keys: ["param"]
    out_keys: ["action"]
    low: -2.0
    high: 2.0

  actor_model:
    _target_: torchrl.trainers.algorithms.configs.modules._make_tensordict_sequential
    modules:
      - ${models.actor_module}
      - ${models.actor_tanh}

  value_model:
    in_keys: ["observation", "action"]
    out_keys: ["state_action_value"]
    network: ${networks.value_network}

transform0:
  max_steps: 200
  step_count_key: "step_count"

transform1:
  in_keys: null
  out_keys: null

transform2:
  in_keys: ["reward"]
  out_keys: ["reward_sum"]

training_env:
  num_workers: 1
  create_env_fn:
    base_env:
      env_name: Pendulum-v1
    transform:
      transforms:
        - ${transform0}
        - ${transform1}
        - ${transform2}
    _partial_: true

loss:
  actor_network: ${models.actor_model}
  value_network: ${models.value_model}
  loss_function: l2
  delay_value: true

target_net_updater:
  tau: 0.005

optimizer:
  lr: 3.0e-4

collector:
  create_env_fn: ${training_env}
  policy: ${models.actor_model}
  total_frames: 500
  frames_per_batch: 100
  init_random_frames: 100
  _partial_: true

replay_buffer:
  storage:
    max_size: 1000
    device: cpu
    ndim: 1
  sampler:
  writer:
    compilable: false
  batch_size: 32

logger:
  exp_name: test_ddpg

trainer:
  collector: ${collector}
  optimizer: ${optimizer}
  replay_buffer: ${replay_buffer}
  target_net_updater: ${target_net_updater}
  loss_module: ${loss}
  logger: ${logger}
  total_frames: ${collector.total_frames}
  frame_skip: 1
  clip_grad_norm: false
  clip_norm: null
  progress_bar: false
  seed: 42
  save_trainer_interval: 10000
  log_interval: 10000
  save_trainer_file: null
  optim_steps_per_batch: 2
  async_collection: false
"""

        test_code = """
    trainer = hydra.utils.instantiate(cfg.trainer)
    assert isinstance(trainer, torchrl.trainers.algorithms.ddpg.DDPGTrainer)
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_iql_trainer_parsing_with_file(self, tmpdir):
        """Test IQL trainer parsing with Hydra config."""
        yaml_config = """
defaults:
  - transform@transform0: step_counter
  - transform@transform1: double_to_float
  - transform@transform2: reward_sum
  - env@training_env: batched_env
  - env@training_env.create_env_fn: transformed_env
  - env@training_env.create_env_fn.base_env: gym
  - transform@training_env.create_env_fn.transform: compose
  - model@models.policy_model: tanh_normal
  - model@models.qvalue_model: value
  - model@models.value_model: value
  - network@networks.policy_network: mlp
  - network@networks.qvalue_network: mlp
  - network@networks.value_network: mlp
  - collector@collector: sync
  - replay_buffer@replay_buffer: base
  - storage@replay_buffer.storage: lazy_tensor
  - writer@replay_buffer.writer: round_robin
  - sampler@replay_buffer.sampler: random
  - trainer@trainer: iql
  - optimizer@optimizer: adam
  - loss@loss: iql
  - target_net_updater@target_net_updater: soft
  - logger@logger: csv
  - _self_

networks:
  policy_network:
    out_features: 2
    in_features: 3
    num_cells: [64, 64]

  qvalue_network:
    out_features: 1
    in_features: 4
    num_cells: [64, 64]

  value_network:
    out_features: 1
    in_features: 3
    num_cells: [64, 64]

models:
  policy_model:
    return_log_prob: true
    in_keys: ["observation"]
    param_keys: ["loc", "scale"]
    out_keys: ["action"]
    network: ${networks.policy_network}

  qvalue_model:
    in_keys: ["observation", "action"]
    out_keys: ["state_action_value"]
    network: ${networks.qvalue_network}

  value_model:
    in_keys: ["observation"]
    out_keys: ["state_value"]
    network: ${networks.value_network}

transform0:
  max_steps: 200
  step_count_key: "step_count"

transform1:
  in_keys: null
  out_keys: null

transform2:
  in_keys: ["reward"]
  out_keys: ["reward_sum"]

training_env:
  num_workers: 1
  create_env_fn:
    base_env:
      env_name: Pendulum-v1
    transform:
      transforms:
        - ${transform0}
        - ${transform1}
        - ${transform2}
    _partial_: true

loss:
  actor_network: ${models.policy_model}
  qvalue_network: ${models.qvalue_model}
  value_network: ${models.value_model}
  temperature: 3.0
  expectile: 0.7
  loss_function: smooth_l1

target_net_updater:
  tau: 0.005

optimizer:
  lr: 3.0e-4

collector:
  create_env_fn: ${training_env}
  policy: ${models.policy_model}
  total_frames: 500
  frames_per_batch: 100
  init_random_frames: 100
  _partial_: true

replay_buffer:
  storage:
    max_size: 1000
    device: cpu
    ndim: 1
  sampler:
  writer:
    compilable: false
  batch_size: 32

logger:
  exp_name: test_iql

trainer:
  collector: ${collector}
  optimizer: ${optimizer}
  replay_buffer: ${replay_buffer}
  target_net_updater: ${target_net_updater}
  loss_module: ${loss}
  logger: ${logger}
  total_frames: ${collector.total_frames}
  frame_skip: 1
  clip_grad_norm: false
  clip_norm: null
  progress_bar: false
  seed: 42
  save_trainer_interval: 10000
  log_interval: 10000
  save_trainer_file: null
  optim_steps_per_batch: 2
  async_collection: false
"""

        test_code = """
    trainer = hydra.utils.instantiate(cfg.trainer)
    assert isinstance(trainer, torchrl.trainers.algorithms.iql.IQLTrainer)
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_cql_trainer_parsing_with_file(self, tmpdir):
        """Test CQL trainer parsing with Hydra config."""
        yaml_config = """
defaults:
  - transform@transform0: step_counter
  - transform@transform1: double_to_float
  - transform@transform2: reward_sum
  - env@training_env: batched_env
  - env@training_env.create_env_fn: transformed_env
  - env@training_env.create_env_fn.base_env: gym
  - transform@training_env.create_env_fn.transform: compose
  - model@models.policy_model: tanh_normal
  - model@models.qvalue_model: value
  - network@networks.policy_network: mlp
  - network@networks.qvalue_network: mlp
  - collector@collector: sync
  - replay_buffer@replay_buffer: base
  - storage@replay_buffer.storage: lazy_tensor
  - writer@replay_buffer.writer: round_robin
  - sampler@replay_buffer.sampler: random
  - trainer@trainer: cql
  - optimizer@optimizer: adam
  - loss@loss: cql
  - target_net_updater@target_net_updater: soft
  - logger@logger: csv
  - _self_

networks:
  policy_network:
    out_features: 2
    in_features: 3
    num_cells: [64, 64]

  qvalue_network:
    out_features: 1
    in_features: 4
    num_cells: [64, 64]

models:
  policy_model:
    return_log_prob: true
    in_keys: ["observation"]
    param_keys: ["loc", "scale"]
    out_keys: ["action"]
    network: ${networks.policy_network}

  qvalue_model:
    in_keys: ["observation", "action"]
    out_keys: ["state_action_value"]
    network: ${networks.qvalue_network}

transform0:
  max_steps: 200
  step_count_key: "step_count"

transform1:
  in_keys: null
  out_keys: null

transform2:
  in_keys: ["reward"]
  out_keys: ["reward_sum"]

training_env:
  num_workers: 1
  create_env_fn:
    base_env:
      env_name: Pendulum-v1
    transform:
      transforms:
        - ${transform0}
        - ${transform1}
        - ${transform2}
    _partial_: true

loss:
  actor_network: ${models.policy_model}
  qvalue_network: ${models.qvalue_model}
  loss_function: smooth_l1
  alpha_init: 1.0
  target_entropy: -1.0
  delay_qvalue: true
  temperature: 1.0
  min_q_weight: 1.0
  with_lagrange: true
  lagrange_thresh: 10.0
  num_random: 10

target_net_updater:
  tau: 0.005

optimizer:
  lr: 3.0e-4

collector:
  create_env_fn: ${training_env}
  policy: ${models.policy_model}
  total_frames: 500
  frames_per_batch: 100
  init_random_frames: 100
  _partial_: true

replay_buffer:
  storage:
    max_size: 1000
    device: cpu
    ndim: 1
  sampler:
  writer:
    compilable: false
  batch_size: 32

logger:
  exp_name: test_cql

trainer:
  collector: ${collector}
  optimizer: ${optimizer}
  replay_buffer: ${replay_buffer}
  target_net_updater: ${target_net_updater}
  loss_module: ${loss}
  logger: ${logger}
  total_frames: ${collector.total_frames}
  frame_skip: 1
  clip_grad_norm: false
  clip_norm: null
  progress_bar: false
  seed: 42
  save_trainer_interval: 10000
  log_interval: 10000
  save_trainer_file: null
  optim_steps_per_batch: 2
  async_collection: false
"""

        test_code = """
    trainer = hydra.utils.instantiate(cfg.trainer)
    assert isinstance(trainer, torchrl.trainers.algorithms.cql.CQLTrainer)
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")

    @pytest.mark.skipif(not _has_gymnasium, reason="Gymnasium is not installed")
    def test_transformed_env_parsing_with_file(self, tmpdir):
        """Test transformed environment configuration using the same pattern as the working PPO trainer."""
        yaml_config = """
defaults:
  - env@training_env: batched_env
  - env@training_env.create_env_fn: transformed_env
  - env@training_env.create_env_fn.base_env: gym
  - transform@training_env.create_env_fn.transform: compose
  - transform@transform0: noop_reset
  - transform@transform1: step_counter
  - _self_

transform0:
  noops: 30
  random: true

transform1:
  max_steps: 200
  step_count_key: "step_count"

training_env:
  num_workers: 2
  create_env_fn:
    base_env:
      env_name: Pendulum-v1
    transform:
      transforms:
        - ${transform0}
        - ${transform1}
    _partial_: true
"""

        test_code = """
    env = hydra.utils.instantiate(cfg.training_env)
    assert isinstance(env, torchrl.envs.EnvBase)
"""

        self._run_hydra_test(tmpdir, yaml_config, test_code, "SUCCESS")


@pytest.mark.skipif(
    not _python_version_compatible, reason="Python 3.10+ required for config system"
)
@pytest.mark.skipif(
    not _configs_available, reason="Config system requires hydra-core and omegaconf"
)
class TestWeightUpdaterConfigs:
    """Test cases for weight_update.py configuration classes."""

    def test_weight_updater_config(self):
        """Test basic WeightUpdaterConfig."""
        from torchrl.trainers.algorithms.configs.weight_update import (
            WeightUpdaterConfig,
        )

        cfg = WeightUpdaterConfig()
        assert cfg._target_ == "torchrl.collectors.WeightUpdaterBase"
        assert cfg._partial_ is True

    def test_vanilla_weight_updater_config(self):
        """Test VanillaWeightUpdaterConfig."""
        from torchrl.trainers.algorithms.configs.weight_update import (
            VanillaWeightUpdaterConfig,
        )

        cfg = VanillaWeightUpdaterConfig()
        assert cfg._target_ == "torchrl.collectors.VanillaWeightUpdater"
        assert cfg._partial_ is True
        assert cfg.weight_getter is None
        assert cfg.policy_weights is None

    def test_multiprocessed_weight_updater_config(self):
        """Test MultiProcessedWeightUpdaterConfig."""
        from torchrl.trainers.algorithms.configs.weight_update import (
            MultiProcessedWeightUpdaterConfig,
        )

        cfg = MultiProcessedWeightUpdaterConfig()
        assert cfg._target_ == "torchrl.collectors.MultiProcessedWeightUpdater"
        assert cfg._partial_ is True
        assert cfg.get_server_weights is None
        assert cfg.policy_weights is None

    def test_ray_weight_updater_config(self):
        """Test RayWeightUpdaterConfig."""
        from torchrl.trainers.algorithms.configs.weight_update import (
            RayWeightUpdaterConfig,
        )

        cfg = RayWeightUpdaterConfig(max_interval=5)
        assert cfg._target_ == "torchrl.collectors.RayWeightUpdater"
        assert cfg._partial_ is True
        assert cfg.policy_weights is None
        assert cfg.remote_collectors is None
        assert cfg.max_interval == 5

    def test_rpc_weight_updater_config(self):
        """Test RPCWeightUpdaterConfig."""
        from torchrl.trainers.algorithms.configs.weight_update import (
            RPCWeightUpdaterConfig,
        )

        cfg = RPCWeightUpdaterConfig(num_workers=4)
        assert cfg._target_ == "torchrl.collectors.distributed.RPCWeightUpdater"
        assert cfg._partial_ is True
        assert cfg.collector_infos is None
        assert cfg.collector_class is None
        assert cfg.collector_rrefs is None
        assert cfg.policy_weights is None
        assert cfg.num_workers == 4

    def test_distributed_weight_updater_config(self):
        """Test DistributedWeightUpdaterConfig."""
        from torchrl.trainers.algorithms.configs.weight_update import (
            DistributedWeightUpdaterConfig,
        )

        cfg = DistributedWeightUpdaterConfig(num_workers=8, sync=False)
        assert cfg._target_ == "torchrl.collectors.distributed.DistributedWeightUpdater"
        assert cfg._partial_ is True
        assert cfg.store is None
        assert cfg.policy_weights is None
        assert cfg.num_workers == 8
        assert cfg.sync is False

    def test_remote_module_weight_updater_config(self):
        """Test RemoteModuleWeightUpdaterConfig."""
        from torchrl.trainers.algorithms.configs.weight_update import (
            RemoteModuleWeightUpdaterConfig,
        )

        cfg = RemoteModuleWeightUpdaterConfig()
        assert cfg._target_ == "torchrl.collectors.RemoteModuleWeightUpdater"
        assert cfg._partial_ is True

    def test_vllm_updater_config(self):
        """Test vLLMUpdaterConfig."""
        from torchrl.trainers.algorithms.configs.weight_update import vLLMUpdaterConfig

        cfg = vLLMUpdaterConfig(
            master_address="localhost", master_port=12345, vllm_tp_size=2
        )
        assert cfg._target_ == "torchrl.collectors.llm.vLLMUpdater"
        assert cfg._partial_ is True
        assert cfg.master_address == "localhost"
        assert cfg.master_port == 12345
        assert cfg.model_metadata is None
        assert cfg.vllm_tp_size == 2


@pytest.mark.skipif(
    not _python_version_compatible, reason="Python 3.10+ required for config system"
)
@pytest.mark.skipif(
    not _configs_available, reason="Config system requires hydra-core and omegaconf"
)
class TestTransformConfigs:
    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    @pytest.mark.parametrize(
        "kwargs, init_key",
        [({}, "is_init"), ({"init_key": "is_test_init"}, "is_test_init")],
    )
    def test_init_tracker_config(self, kwargs, init_key):
        transform = instantiate_config(algorithm_configs.InitTrackerConfig(**kwargs))
        env = TransformedEnv(ContinuousActionVecMockEnv(), transform)
        rollout = env.rollout(3)
        env.close()
        assert rollout[0][init_key].all()
        assert not rollout["next", init_key].any()

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_cat_tensors_config(self):
        from hydra.utils import instantiate
        from torchrl.envs.transforms import CatTensors
        from torchrl.trainers.algorithms.configs.transforms import CatTensorsConfig

        transform = instantiate(
            CatTensorsConfig(in_keys=["position", "velocity"], out_key="observation")
        )
        assert isinstance(transform, CatTensors)

        td = TensorDict(
            {
                "position": torch.ones(2, 2),
                "velocity": torch.ones(2, 1),
            },
            batch_size=[2],
        )
        transformed = transform(td)
        assert transformed["observation"].shape == (2, 3)

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_last_action_config(self):
        from hydra.utils import instantiate
        from torchrl.trainers.algorithms.configs.transforms import LastActionConfig

        transform = instantiate(LastActionConfig(default=-1.0))
        env = TransformedEnv(ContinuousActionVecMockEnv(), transform)
        td = env.reset()
        assert (td["last_action"] == -1).all()
        rollout = env.rollout(3)
        torch.testing.assert_close(rollout["next", "last_action"], rollout["action"])

    @pytest.mark.skipif(not _has_hydra, reason="Hydra is not installed")
    def test_done_transform_config(self):
        import torchrl.trainers.algorithms.configs
        from hydra.utils import instantiate
        from torchrl.envs.transforms import DoneTransform
        from torchrl.trainers.algorithms.configs.transforms import DoneTransformConfig

        assert torchrl.trainers.algorithms.configs is not None

        flat = instantiate(DoneTransformConfig(reward_key="reward"))
        assert isinstance(flat, DoneTransform)
        assert flat.reward_key == "reward"

        nested = instantiate(DoneTransformConfig(reward_key=["player0", "reward"]))
        assert isinstance(nested, DoneTransform)
        assert nested.reward_key == ("player0", "reward")


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
