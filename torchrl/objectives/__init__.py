# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from torchrl.objectives.a2c import A2CLoss
from torchrl.objectives.act import ACTLoss
from torchrl.objectives.amp import AMPLoss
from torchrl.objectives.bc import BCLoss
from torchrl.objectives.common import add_random_module, AUTO_LOSS_MASK_KEYS, LossModule
from torchrl.objectives.cql import CQLLoss, DiscreteCQLLoss
from torchrl.objectives.crossq import CrossQLoss
from torchrl.objectives.ddpg import DDPGLoss
from torchrl.objectives.decision_transformer import DTLoss, OnlineDTLoss
from torchrl.objectives.diffusion_bc import DiffusionBCLoss
from torchrl.objectives.dqn import DistributionalDQNLoss, DQNLoss
from torchrl.objectives.dreamer import (
    DreamerActorLoss,
    DreamerModelLoss,
    DreamerValueLoss,
)
from torchrl.objectives.dreamer_v3 import (
    categorical_kl_balanced,
    categorical_kl_terms,
    DreamerV3ActorLoss,
    DreamerV3Loss,
    DreamerV3ModelLoss,
    DreamerV3ValueLoss,
    symexp,
    symlog,
    two_hot_cross_entropy,
    two_hot_decode,
    two_hot_encode,
)
from torchrl.objectives.fql import FQLLoss
from torchrl.objectives.gail import GAILLoss
from torchrl.objectives.iql import DiscreteIQLLoss, IQLLoss
from torchrl.objectives.multiagent import IPPOLoss, MAPPOLoss, QMixerLoss
from torchrl.objectives.pilco import ExponentialQuadraticCost
from torchrl.objectives.ppo import ClipPPOLoss, KLPENPPOLoss, PPOLoss
from torchrl.objectives.ppo_lagrangian import PPOLagrangianLoss
from torchrl.objectives.redq import REDQLoss
from torchrl.objectives.reinforce import ReinforceLoss
from torchrl.objectives.rnd import RNDLoss
from torchrl.objectives.sac import DiscreteSACLoss, SACLoss
from torchrl.objectives.td3 import TD3Loss
from torchrl.objectives.td3_bc import TD3BCLoss
from torchrl.objectives.tdmpc2 import TdMpc2Loss
from torchrl.objectives.tqc import TQCLoss
from torchrl.objectives.transitive_q import TransitiveQLoss
from torchrl.objectives.utils import (
    default_value_kwargs,
    distance_loss,
    group_optimizers,
    HardUpdate,
    hold_out_net,
    hold_out_params,
    KLAdaptiveLR,
    next_state_value,
    SoftUpdate,
    TargetNetUpdater,
    ValueEstimators,
)
from torchrl.objectives.world_model_loss import WorldModelLoss

__all__ = [
    "A2CLoss",
    "ACTLoss",
    "AMPLoss",
    "BCLoss",
    "CQLLoss",
    "FQLLoss",
    "DiffusionBCLoss",
    "ClipPPOLoss",
    "CrossQLoss",
    "DDPGLoss",
    "DQNLoss",
    "DTLoss",
    "DiscreteCQLLoss",
    "DiscreteIQLLoss",
    "DiscreteSACLoss",
    "DistributionalDQNLoss",
    "DreamerActorLoss",
    "DreamerModelLoss",
    "DreamerV3ActorLoss",
    "DreamerV3Loss",
    "DreamerV3ModelLoss",
    "DreamerV3ValueLoss",
    "DreamerValueLoss",
    "ExponentialQuadraticCost",
    "GAILLoss",
    "HardUpdate",
    "KLAdaptiveLR",
    "IPPOLoss",
    "IQLLoss",
    "KLPENPPOLoss",
    "LossModule",
    "MAPPOLoss",
    "OnlineDTLoss",
    "PPOLagrangianLoss",
    "PPOLoss",
    "QMixerLoss",
    "REDQLoss",
    "ReinforceLoss",
    "RNDLoss",
    "SACLoss",
    "SoftUpdate",
    "TD3BCLoss",
    "TransitiveQLoss",
    "TD3Loss",
    "TdMpc2Loss",
    "TargetNetUpdater",
    "TQCLoss",
    "ValueEstimators",
    "WorldModelLoss",
    "add_random_module",
    "AUTO_LOSS_MASK_KEYS",
    "categorical_kl_balanced",
    "categorical_kl_terms",
    "default_value_kwargs",
    "distance_loss",
    "group_optimizers",
    "hold_out_net",
    "hold_out_params",
    "next_state_value",
    "symexp",
    "symlog",
    "two_hot_cross_entropy",
    "two_hot_decode",
    "two_hot_encode",
]
