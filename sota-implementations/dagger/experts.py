# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Scripted experts for the robosuite tasks of the DAgger example.

Each expert maps the flat observation made of ``OBS_KEYS`` to the seven
robosuite action components. They only read the current observation, so they
can label any state the policy visits.
"""
from __future__ import annotations

import torch
from torch import nn

OBS_KEYS = ("object-state", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
CUBE_POS = slice(0, 3)
EEF_POS = slice(10, 13)
GRIPPER_QPOS = slice(17, 19)


class ScriptedLiftController(nn.Module):
    """A hand-written Lift controller: move above the cube, go down, close, lift.

    Returns the seven robosuite action components with zero rotation.
    """

    def __init__(
        self,
        gain: float = 20.0,
        hover: float = 0.06,
        lift: float = 0.2,
        near: float = 0.02,
        closed_width: float = 0.032,
        in_hand: float = 0.03,
        min_width: float = 0.01,
        grasp_depth: float = 0.01,
    ):
        super().__init__()
        self.gain = gain
        self.hover = hover
        self.lift = lift
        self.near = near
        self.closed_width = closed_width
        self.in_hand = in_hand
        self.min_width = min_width
        self.grasp_depth = grasp_depth

    def forward(self, observation):
        cube = observation[..., CUBE_POS]
        eef = observation[..., EEF_POS]
        offset = cube - eef
        xy_far = offset[..., :2].norm(dim=-1, keepdim=True) > 0.015
        near = offset.norm(dim=-1, keepdim=True) < self.near
        width = observation[..., GRIPPER_QPOS][..., :1]
        closed = (width < self.closed_width) & (width > self.min_width)
        in_hand = (eef[..., 2:] - cube[..., 2:]) < self.in_hand
        holding = closed & ~xy_far & in_hand
        grasping = near & ~xy_far & ~holding
        hover_target = cube + cube.new_tensor([0.0, 0.0, self.hover])
        lift_target = eef + eef.new_tensor([0.0, 0.0, self.lift])
        target = torch.where(
            xy_far,
            hover_target,
            torch.where(
                holding,
                lift_target,
                torch.where(
                    grasping, eef, cube - cube.new_tensor([0.0, 0.0, self.grasp_depth])
                ),
            ),
        )
        move = ((target - eef) * self.gain).clamp(-1.0, 1.0)
        grip = torch.where(grasping | holding, 1.0, -1.0)
        return torch.cat([move, torch.zeros_like(move), grip], -1)


EXPERTS = {"Lift": ScriptedLiftController}
