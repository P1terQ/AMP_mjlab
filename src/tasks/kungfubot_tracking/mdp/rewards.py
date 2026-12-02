"""Reward helpers for PBHC/KungfuBot-style tracking."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.tasks.tracking.mdp import MotionCommand
from mjlab.utils.lab_api.math import quat_error_magnitude

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def motion_joint_position_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = torch.sum(torch.square(command.joint_pos - command.robot_joint_pos), dim=-1)
  return torch.exp(-error / std**2)


def motion_joint_velocity_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = torch.sum(torch.square(command.joint_vel - command.robot_joint_vel), dim=-1)
  return torch.exp(-error / std**2)


def motion_max_joint_position_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  error = torch.max(torch.abs(command.joint_pos - command.robot_joint_pos), dim=-1)[0]
  return torch.exp(-error / std)


def motion_global_body_position_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _body_indexes(command, body_names)
  error = torch.sum(
    torch.square(
      command.body_pos_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes]
    ),
    dim=-1,
  )
  return torch.exp(-error.mean(-1) / std**2)


def motion_global_body_orientation_error_exp(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float,
  body_names: tuple[str, ...] | None = None,
) -> torch.Tensor:
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  body_indexes = _body_indexes(command, body_names)
  error = (
    quat_error_magnitude(
      command.body_quat_w[:, body_indexes],
      command.robot_body_quat_w[:, body_indexes],
    )
    ** 2
  )
  return torch.exp(-error.mean(-1) / std**2)


def feet_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize xy foot velocity while the foot is in contact."""
  asset = env.scene[asset_cfg.name]
  contact_sensor = cast(ContactSensor, env.scene[sensor_name])
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
  slip_speed = torch.norm(foot_vel_xy, dim=-1)
  slip_cost = torch.sum(torch.square(slip_speed) * in_contact, dim=1)

  num_contacts = torch.sum(in_contact)
  mean_slip = torch.sum(slip_speed * in_contact) / torch.clamp(num_contacts, min=1)
  env.extras["log"]["Metrics/kungfubot_slip_velocity_mean"] = mean_slip
  return slip_cost


def soft_landing(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Penalize large first-contact impact forces."""
  contact_sensor = cast(ContactSensor, env.scene[sensor_name])
  assert contact_sensor.data.force is not None
  force = torch.norm(contact_sensor.data.force, dim=-1)
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt).float()
  impact = force * first_contact
  cost = torch.sum(impact, dim=1)

  num_landings = torch.sum(first_contact)
  mean_impact = torch.sum(impact) / torch.clamp(num_landings, min=1)
  env.extras["log"]["Metrics/kungfubot_landing_force_mean"] = mean_impact
  return cost


def _body_indexes(
  command: MotionCommand, body_names: tuple[str, ...] | None
) -> list[int]:
  return [
    i
    for i, name in enumerate(command.cfg.body_names)
    if body_names is None or name in body_names
  ]
