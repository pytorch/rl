# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Window validation, training and prefix evaluation for the offline DDT recipe."""

from __future__ import annotations

from pathlib import Path

import torch
from tensordict import TensorDict, TensorDictBase
from tensordict.nn import TensorDictModule
from torch import nn
from torchrl.data import Bounded
from torchrl.envs import (
    CatFrames,
    Compose,
    EnvBase,
    StepCounter,
    TargetReturn,
    TensorDictPrimer,
    TransformedEnv,
    UnsqueezeTransform,
)
from torchrl.modules.models.decision_transformer import _DecoupledDT
from torchrl.objectives import DTLoss
from torchrl.objectives.value.functional import reward2go


def _episode_windows(
    episode: TensorDictBase, context: int, return_scale: float
) -> TensorDictBase:
    """Crop one complete normalized trajectory after computing full returns."""
    done = episode["next", "done"]
    if episode.ndim != 1 or not 0 < context <= len(episode):
        raise ValueError("Expected a single episode at least as long as context")
    if (
        done.dtype != torch.bool
        or done.shape != (len(episode), 1)
        or not done[-1].all()
        or done[:-1].any()
    ):
        raise ValueError("Mark only the last transition as done, including timeouts")
    returns = reward2go(episode["next", "reward"], done, gamma=1.0)
    starts = torch.zeros_like(done)
    starts[0] = True
    data = TensorDict(
        {
            "observation_cat": episode["observation"],
            "action_cat": episode["action"],
            "return_to_go_cat": returns * return_scale,
            ("collector", "mask"): torch.ones_like(done),
            "is_init": starts,
        },
        episode.shape,
    )
    return data[: len(episode) // context * context].reshape(-1, context)


def _valid_steps(data: TensorDictBase) -> torch.Tensor:
    """Require any redundant validity flag to agree without broadcasting."""
    mask = data["collector", "mask"]
    if mask.dtype != torch.bool or mask.shape != (*data.shape, 1):
        raise ValueError("Expected boolean [windows, time, 1] for collector/mask")
    valid = mask.squeeze(-1)
    shifted = data.get("shifted_valid", None)
    if shifted is not None:
        if (
            not isinstance(shifted, torch.Tensor)
            or shifted.dtype != torch.bool
            or shifted.shape not in (valid.shape, mask.shape)
            or not torch.equal(shifted.reshape_as(valid), valid)
        ):
            raise ValueError(
                "Resolve conflicting shifted_valid before training. Remove the redundant "
                "key or supply a boolean [windows, time] or [windows, time, 1] copy "
                "of collector/mask. Keep episode starts aligned with valid steps."
            )
    return valid


def _valid_windows(data: TensorDictBase) -> TensorDictBase:
    """Exclude empty rows before random sampling and reject malformed datasets."""
    if data.ndim != 2:
        raise ValueError("Expected [windows, time] batch dimensions")
    valid = _valid_steps(data)
    if data["is_init"].dtype != torch.bool or data["is_init"].shape != (*data.shape, 1):
        raise ValueError("Expected boolean [windows, time, 1] for is_init")
    rows = valid.any(-1)
    if not rows.any():
        raise ValueError("No valid steps in offline windows")
    if (data["is_init"].squeeze(-1) & ~valid).any():
        raise ValueError("is_init must mark a valid step")
    for key in ("observation_cat", "action_cat", "return_to_go_cat"):
        value = data[key]
        if value.ndim != 3 or not value.size(-1) or value.dtype != torch.float32:
            raise ValueError(f"Expected float32 [windows, time, features] for {key}")
        if not torch.isfinite(value).all():
            raise ValueError(f"Expected finite values for {key}, including padding")
    if data["return_to_go_cat"].size(-1) != 1:
        raise ValueError("Expected one return per step")
    if (data["action_cat"][valid].abs() > 1).any():
        raise ValueError("Normalize actions to [-1, 1]")
    return data if rows.all() else data[rows]


def _update(
    batch: TensorDictBase,
    loss: DTLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    clip_grad: float,
) -> torch.Tensor | None:
    """Return the training loss only when an optimizer update took place."""
    if not _valid_steps(batch).any():
        return None
    loss.loss_mask_key = ("collector", "mask")
    optimizer.zero_grad(set_to_none=True)
    value = loss(batch)["loss"]
    if not torch.isfinite(value):
        raise FloatingPointError("Non-finite DDT loss")
    value.backward()
    torch.nn.utils.clip_grad_norm_(
        loss.parameters(), clip_grad, error_if_nonfinite=True
    )
    optimizer.step()
    scheduler.step()
    return value.detach()


class _Prefix(nn.Module):
    """Align past actions and scale observations, returns and bounded actions."""

    def __init__(self, model: _DecoupledDT, normalization: dict, spec: Bounded) -> None:
        super().__init__()
        self.model = model
        for key, value in normalization.items():
            self.register_buffer(
                key, torch.as_tensor(value, dtype=torch.float32, device=spec.device)
            )
        # Keep the original limits. Reconstructing them can round out of bounds.
        self.register_buffer("low", spec.low.clone())
        self.register_buffer("high", spec.high.clone())
        radius = (spec.high - spec.low) / 2
        if (
            not torch.isfinite(spec.high + spec.low).all()
            or not torch.isfinite(radius).all()
            or (radius <= 0).any()
        ):
            raise ValueError("Expected finite nondegenerate action bounds")
        # Adjacent float32 limits need an extra bit for their midpoint.
        low, high = self.low.double(), self.high.double()
        self.register_buffer("mid", (high + low) / 2)
        self.register_buffer("radius", (high - low) / 2)

    def forward(
        self,
        observation: torch.Tensor,
        previous: torch.Tensor,
        target: torch.Tensor,
        count: torch.Tensor,
    ) -> torch.Tensor:
        length = observation.size(-2)
        age = torch.arange(length - 1, -1, -1, device=count.device)
        valid = age <= count
        # At step t, the primer holds a_(t-1). Shift one slot to the left.
        # Normalize the actual (already quantized) environment actions.
        actions = ((previous.double() - self.mid) / self.radius).float()
        actions = torch.cat(
            (actions[..., 1:, :], torch.zeros_like(actions[..., :1, :])), -2
        )
        pred = self.model(
            (observation - self.loc) / self.scale,
            actions.masked_fill(~valid.unsqueeze(-1), 0),
            target * self.return_scale,
            valid,
            age == count,
        )
        prediction = pred[..., -1, :]
        # At saturation, avoid cancellation even for very different magnitudes.
        action = (self.mid + self.radius * prediction.double()).float()
        action = torch.where(prediction == -1, self.low, action)
        action = torch.where(prediction == 1, self.high, action)
        if not torch.isfinite(action).all():
            raise FloatingPointError("Non-finite DDT action during evaluation")
        return action.clamp(self.low, self.high)


def _restore(
    path: Path,
    env: EnvBase,
    target: float,
    context: int,
) -> tuple[TransformedEnv, TensorDictModule]:
    """Restore a CPU policy and attach reset-aware history to a vector environment."""
    # This offline checkpoint is explicitly loaded on the host for CPU evaluation.
    state = torch.load(path, weights_only=True, map_location="cpu")
    if not 1 <= context <= state["window"]:
        raise ValueError("Context must fit the training window")
    # Match TargetReturn and the policy's normalization buffer before reset.
    initial = torch.tensor(target, dtype=torch.float32, device="cpu")
    scale = initial.new_tensor(state["normalization"]["return_scale"])
    # torch.full rejects values just above float32 max even if they round down.
    if abs(target) > torch.finfo(initial.dtype).max or not torch.isfinite(
        initial * scale
    ):
        raise ValueError(
            "Initial target must be finite in float32 before and after scaling"
        )
    observation = env.observation_spec_unbatched["observation"]
    action = env.action_spec_unbatched
    for name, spec, size in (
        ("observation", observation, state["state_dim"]),
        ("action", action, state["action_dim"]),
    ):
        if spec.shape != (size,):
            raise ValueError(f"Expected {name} shape ({size},), got {spec.shape}")
        if spec.dtype != torch.float32:
            raise TypeError(f"Expected float32 {name} spec, got {spec.dtype}")
        if spec.device.type != "cpu":
            raise ValueError(f"Expected CPU {name} spec, got {spec.device}")
    if not isinstance(action, Bounded):
        raise ValueError("Expected bounded continuous actions")
    model = _DecoupledDT(state["state_dim"], state["action_dim"], state["config"])
    model.load_state_dict(state["weights"])
    keys = ["obs_history", "previous_actions", "targets"]
    policy = TensorDictModule(
        _Prefix(model, state["normalization"], action),
        in_keys=[*keys, "ddt_step"],
        out_keys=["action"],
    ).eval()
    history = Compose(
        StepCounter(step_count_key="ddt_step"),
        TargetReturn(target, mode="reduce"),
        TensorDictPrimer(env.full_action_spec),
        UnsqueezeTransform(
            -2, in_keys=["observation", "action", "target_return"], out_keys=keys
        ),
        CatFrames(N=context, dim=-2, in_keys=keys, padding="constant"),
    )
    return TransformedEnv(env, history), policy
