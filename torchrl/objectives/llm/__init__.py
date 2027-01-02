# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

from .distillation import DistillationLoss, DistillationLossOutput, k3_kl_token_estimate
from .fipo import (
    compute_discounted_future_kl,
    compute_fipo_influence,
    compute_fipo_token_kl,
    FIPOLoss,
    FIPOLossOutput,
)
from .grpo import (
    CISPOLoss,
    CISPOLossOutput,
    DAPO,
    DAPOLossOutput,
    GRPOLoss,
    GRPOLossOutput,
    GSPOLoss,
    GSPOLossOutput,
    LLMLossOutput,
    MCAdvantage,
    MCAdvantageSelector,
    RayMCAdvantage,
)
from .reward import reward_model_loss, RewardModelLoss, RewardModelLossOutput
from .sft import SFTLoss, SFTLossOutput

__all__ = [
    "CISPOLoss",
    "CISPOLossOutput",
    "compute_discounted_future_kl",
    "compute_fipo_influence",
    "compute_fipo_token_kl",
    "DAPO",
    "DAPOLossOutput",
    "DistillationLoss",
    "DistillationLossOutput",
    "FIPOLoss",
    "FIPOLossOutput",
    "GRPOLoss",
    "GRPOLossOutput",
    "GSPOLoss",
    "GSPOLossOutput",
    "k3_kl_token_estimate",
    "LLMLossOutput",
    "MCAdvantage",
    "MCAdvantageSelector",
    "RayMCAdvantage",
    "reward_model_loss",
    "RewardModelLoss",
    "RewardModelLossOutput",
    "SFTLoss",
    "SFTLossOutput",
]
