# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from .adapters import ReplayDatasetAdapter, ReplayDatasetExporter, ReplayDatasetImporter

# Import classes that don't have external dependencies
from .atari_dqn import AtariDQNExperienceReplay
from .common import BaseDatasetExperienceReplay
from .huggingface import HuggingFaceDatasetAdapter
from .lerobot import lerobot_columns_to_tensordict, LeRobotExperienceReplay
from .lerobot_adapter import LeRobotDatasetAdapter
from .utils import load_dataset, register_dataset

# Conditional imports for classes with external dependencies
try:
    from .d4rl import D4RLExperienceReplay
except ImportError:
    pass

try:
    from .minari_data import MinariExperienceReplay
except ImportError:
    pass

try:
    from .gen_dgrl import GenDGRLExperienceReplay
except ImportError:
    pass

try:
    from .openml import OpenMLExperienceReplay
except ImportError:
    pass

try:
    from .openx import OpenXExperienceReplay
except ImportError:
    pass

try:
    from .roboset import RobosetExperienceReplay
except ImportError:
    pass

try:
    from .robomimic import RobomimicDatasetAdapter
except ImportError:
    pass

try:
    from .vd4rl import VD4RLExperienceReplay
except ImportError:
    pass

__all__ = [
    "HuggingFaceDatasetAdapter",
    "LeRobotDatasetAdapter",
    "ReplayDatasetAdapter",
    "ReplayDatasetExporter",
    "ReplayDatasetImporter",
    "AtariDQNExperienceReplay",
    "BaseDatasetExperienceReplay",
    "load_dataset",
    "register_dataset",
    "D4RLExperienceReplay",
    "MinariExperienceReplay",
    "GenDGRLExperienceReplay",
    "LeRobotExperienceReplay",
    "lerobot_columns_to_tensordict",
    "OpenMLExperienceReplay",
    "OpenXExperienceReplay",
    "RobosetExperienceReplay",
    "RobomimicDatasetAdapter",
    "VD4RLExperienceReplay",
]
