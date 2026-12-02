from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.tasks.tracking.mdp import MotionCommand
from mjlab.utils.lab_api.math import quat_apply, quat_inv, quat_mul

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _future_frame_ids(command: MotionCommand, horizon: int) -> torch.Tensor:
  offsets = torch.arange(horizon, device=command.device, dtype=torch.long)
  frame_ids = command.time_steps[:, None] + offsets[None, :]
  return torch.clamp(frame_ids, max=command.motion.time_step_total - 1)


def _quat_to_tan_norm(quat: torch.Tensor) -> torch.Tensor:
  ref_tan = torch.zeros_like(quat[..., 0:3])
  ref_tan[..., 0] = 1.0
  tan = quat_apply(quat, ref_tan)

  ref_norm = torch.zeros_like(quat[..., 0:3])
  ref_norm[..., 2] = 1.0
  norm = quat_apply(quat, ref_norm)
  return torch.cat([tan, norm], dim=-1)


def future_joint_pos_ref(
  env: ManagerBasedRlEnv,
  command_name: str,
  horizon: int = 10,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  frame_ids = _future_frame_ids(command, horizon)
  joint_pos = command.motion.joint_pos[frame_ids]
  default_joint_pos = command.robot.data.default_joint_pos
  assert default_joint_pos is not None
  joint_pos = joint_pos - default_joint_pos[:, None, :]
  return joint_pos.reshape(env.num_envs, -1)


def future_joint_vel_ref(
  env: ManagerBasedRlEnv,
  command_name: str,
  horizon: int = 10,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  frame_ids = _future_frame_ids(command, horizon)
  joint_vel = command.motion.joint_vel[frame_ids]
  default_joint_vel = command.robot.data.default_joint_vel
  assert default_joint_vel is not None
  joint_vel = joint_vel - default_joint_vel[:, None, :]
  return joint_vel.reshape(env.num_envs, -1)


def future_position_ref_b(
  env: ManagerBasedRlEnv,
  command_name: str,
  horizon: int = 10,
) -> torch.Tensor:
  """Future reference anchor positions in the first reference anchor frame."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  frame_ids = _future_frame_ids(command, horizon)
  anchor_body_id = command.motion_anchor_body_index
  ref_pos_w = command.motion.body_pos_w[frame_ids, anchor_body_id]
  ref_quat_w0 = command.motion.body_quat_w[frame_ids[:, 0], anchor_body_id]

  ref_pos_w0 = ref_pos_w[:, 0]
  ref_quat_w0_inv = quat_inv(ref_quat_w0)
  rel_pos = quat_apply(
    ref_quat_w0_inv[:, None, :].expand(-1, horizon, -1).reshape(-1, 4),
    (ref_pos_w - ref_pos_w0[:, None, :]).reshape(-1, 3),
  ).reshape(env.num_envs, horizon, 3)
  return rel_pos.reshape(env.num_envs, -1)


def future_rotation_ref_tan_norm(
  env: ManagerBasedRlEnv,
  command_name: str,
  horizon: int = 10,
) -> torch.Tensor:
  """Future reference anchor orientations relative to current robot anchor."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  frame_ids = _future_frame_ids(command, horizon)
  anchor_body_id = command.motion_anchor_body_index
  ref_quat_w = command.motion.body_quat_w[frame_ids, anchor_body_id]

  robot_anchor_quat_w_inv = quat_inv(command.robot_anchor_quat_w)
  quat_ref_b = quat_mul(
    robot_anchor_quat_w_inv[:, None, :].expand(-1, horizon, -1).reshape(-1, 4),
    ref_quat_w.reshape(-1, 4),
  ).reshape(env.num_envs, horizon, 4)
  return _quat_to_tan_norm(quat_ref_b).reshape(env.num_envs, -1)
