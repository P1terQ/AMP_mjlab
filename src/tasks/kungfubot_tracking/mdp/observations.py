"""Observation helpers for PBHC/KungfuBot-style tracking."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.tasks.tracking.mdp import MotionCommand
from mjlab.utils.lab_api.math import quat_apply, quat_inv

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def ref_motion_phase(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Reference phase in [0, 1], matching PBHC's old actor input."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  denom = max(command.motion.time_step_total - 1, 1)
  phase = command.time_steps.float() / float(denom)
  return phase.unsqueeze(-1)


def dif_local_rigid_body_pos(
  env: ManagerBasedRlEnv,
  command_name: str,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  """Reference minus current tracked body positions in the robot anchor frame."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _body_indexes(command, body_names)
  diff_w = (
    command.body_pos_relative_w[:, body_indexes]
    - command.robot_body_pos_w[:, body_indexes]
  )
  anchor_quat_inv = quat_inv(command.robot_anchor_quat_w)
  diff_b = quat_apply(
    anchor_quat_inv[:, None, :].expand(-1, len(body_indexes), -1).reshape(-1, 4),
    diff_w.reshape(-1, 3),
  ).reshape(env.num_envs, len(body_indexes), 3)
  return diff_b.reshape(env.num_envs, -1)


def local_ref_rigid_body_pos(
  env: ManagerBasedRlEnv,
  command_name: str,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  """Reference tracked body positions in the reference anchor frame."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _body_indexes(command, body_names)
  ref_pos_w = command.body_pos_w[:, body_indexes]
  anchor_pos_w = command.anchor_pos_w[:, None, :]
  anchor_quat_inv = quat_inv(command.anchor_quat_w)
  ref_pos_b = quat_apply(
    anchor_quat_inv[:, None, :].expand(-1, len(body_indexes), -1).reshape(-1, 4),
    (ref_pos_w - anchor_pos_w).reshape(-1, 3),
  ).reshape(env.num_envs, len(body_indexes), 3)
  return ref_pos_b.reshape(env.num_envs, -1)


def _body_indexes(
  command: MotionCommand, body_names: tuple[str, ...] | None
) -> list[int]:
  return [
    i
    for i, name in enumerate(command.cfg.body_names)
    if body_names is None or name in body_names
  ]
