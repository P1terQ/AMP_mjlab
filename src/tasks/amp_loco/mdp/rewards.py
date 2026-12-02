from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensor, ContactSensor
from mjlab.utils.lab_api.math import (
  quat_apply_inverse, 
  yaw_quat, 
  quat_apply
)
from mjlab.utils.lab_api.string import (
  resolve_matching_names_values,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _get_delay_env_mask(env: ManagerBasedRlEnv) -> torch.Tensor | None:
  """Get delaying env mask from DelayedTerminationManager if installed."""
  tm = env.termination_manager
  delay_env_mask = getattr(tm, "_delay_env_mask", None)
  delay_counters = getattr(tm, "_delay_counters", None)
  if isinstance(delay_env_mask, torch.Tensor) and isinstance(delay_counters, torch.Tensor):
    return delay_env_mask & (delay_counters > 0)
  return None


def _apply_delay_env_reward_scaling(
  env: ManagerBasedRlEnv,
  reward: torch.Tensor,
  mask_delay: bool,
  delay_env_rew_ratio: float,
) -> torch.Tensor:
  if not mask_delay:
    return reward

  delay_env_mask = _get_delay_env_mask(env)
  if delay_env_mask is None:
    return reward

  scaled_reward = reward * delay_env_rew_ratio
  return torch.where(delay_env_mask, scaled_reward, reward)


def _apply_delay_env_reward_mask_only(
  env: ManagerBasedRlEnv,
  reward: torch.Tensor,
  mask_delay: bool,
  delay_env_rew_ratio: float,
) -> torch.Tensor:
  if not mask_delay:
    return reward

  delay_env_mask = _get_delay_env_mask(env)
  if delay_env_mask is None:
    return reward

  scaled_reward = reward * delay_env_rew_ratio
  masked_reward = torch.where(delay_env_mask, scaled_reward, reward)
  return masked_reward

def track_anchor_linear_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
  """Reward for tracking the commanded anchor linear velocity.

  The commanded z velocity is assumed to be zero.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."

  command_xyz_b = torch.cat((command[:, :2], torch.zeros_like(command[:, :1])), dim=-1)
  command_xyz_w = quat_apply(
    yaw_quat(asset.data.body_link_quat_w[:, anchor_cfg.body_ids[0]]),
    command_xyz_b,
  )
  lin_vel_error = torch.sum(torch.square(command_xyz_w[:,:3] - asset.data.body_link_lin_vel_w[:, anchor_cfg.body_ids[0], :3]), dim=1)
  reward = torch.exp(-lin_vel_error / std**2)
  return _apply_delay_env_reward_scaling(env, reward, mask_delay, delay_env_rew_ratio)


def track_anchor_angular_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  anchor_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
  """Reward heading error for heading-controlled envs, angular velocity for others.

  The commanded xy angular velocities are assumed to be zero.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."

  anchor_ang_vel_w = asset.data.body_link_ang_vel_w[:, anchor_cfg.body_ids[0]]
  anchor_ang_z_vel_w = anchor_ang_vel_w[:, 2]
  command_ang_vel_w = command[:, 2]
  ang_vel_z_error = torch.square(command_ang_vel_w - anchor_ang_z_vel_w)

  anchor_ang_vel_b =  quat_apply_inverse(
    asset.data.body_link_quat_w[:, anchor_cfg.body_ids[0]],
    anchor_ang_vel_w,
  )
  ang_vel_xy_error = torch.sum(torch.square(anchor_ang_vel_b[:, :2]), dim=-1)

  total_error = ang_vel_z_error + ang_vel_xy_error

  reward = torch.exp(-total_error / std**2)
  return _apply_delay_env_reward_scaling(env, reward, mask_delay, delay_env_rew_ratio)

def body_ang_vel_xy_l2(
  env: ManagerBasedRlEnv,
  std: float,
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
  body_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
  """Reward heading error for heading-controlled envs, angular velocity for others.

  The commanded xy angular velocities are assumed to be zero.
  """
  asset: Entity = env.scene[body_cfg.name]
  body_ang_vel_w = asset.data.body_link_ang_vel_w[:, body_cfg.body_ids[0]]
  body_ang_vel_b = quat_apply_inverse(
    asset.data.body_link_quat_w[:, body_cfg.body_ids[0]],
    body_ang_vel_w,
  )
  body_ang_vel_xy_b = body_ang_vel_b[:, :2]
  ang_vel_xy_error = torch.sum(torch.square(body_ang_vel_xy_b), dim=-1)

  reward = torch.exp(-ang_vel_xy_error / std**2)
  return _apply_delay_env_reward_scaling(env, reward, mask_delay, delay_env_rew_ratio)

def body_orientation_l2(
  env: ManagerBasedRlEnv,
  body_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=()),
) -> torch.Tensor:
  """Penalize body roll/pitch by measuring gravity projected into the body frame."""
  asset: Entity = env.scene[body_cfg.name]
  body_quat_w = asset.data.body_link_quat_w[:, body_cfg.body_ids[0]]
  projected_gravity_b = quat_apply_inverse(body_quat_w, asset.data.gravity_vec_w)
  return torch.sum(torch.square(projected_gravity_b[:, :2]), dim=1)

def track_root_height(
  env: ManagerBasedRlEnv,
  std: float,
  mask_delay: bool = False,
  delay_env_rew_ratio: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for tracking the commanded anchor height."""
  asset: Entity = env.scene[asset_cfg.name]

  desired_height = asset.data.default_root_state[:, 2]
  cur_root_height = asset.data.body_link_pos_w[:, 0, 2]
  height_error = torch.square(desired_height - cur_root_height)
  reward = torch.exp(-height_error / std**2)
  return _apply_delay_env_reward_mask_only(env, reward, mask_delay, delay_env_rew_ratio)

def stand_still_velocity_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.1,
  linear_weight: float = 1.0,
  angular_weight: float = 1.0,
  joint_vel_weight: float = 0.05,
  joint_pos_weight: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize motion and posture drift when commanded velocity is near zero."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  linear_norm = torch.norm(command[:, :2], dim=1)
  angular_norm = torch.abs(command[:, 2])
  standing = (linear_norm + angular_norm <= command_threshold).float()
  linear_cost = torch.sum(torch.square(asset.data.root_link_lin_vel_b[:, :2]), dim=1)
  angular_cost = torch.square(asset.data.root_link_ang_vel_b[:, 2])
  joint_vel_cost = torch.mean(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)
  joint_pos_error = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  joint_pos_cost = torch.mean(torch.square(joint_pos_error), dim=1)
  return standing * (
    linear_weight * linear_cost
    + angular_weight * angular_cost
    + joint_vel_weight * joint_vel_cost
    + joint_pos_weight * joint_pos_cost
  )

def joint_vel_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize selected joint velocities."""
  asset: Entity = env.scene[asset_cfg.name]
  cost = torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)
  env.extras["log"]["Metrics/selected_joint_vel_l2_mean"] = torch.mean(cost)
  return cost

def feet_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize foot sliding (xy velocity while in contact)."""
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  linear_norm = torch.norm(command[:, :2], dim=1)
  angular_norm = torch.abs(command[:, 2])
  total_command = linear_norm + angular_norm
  active = (total_command > command_threshold).float()
  assert contact_sensor.data.found is not None
  in_contact_bool = contact_sensor.data.found > 0  # [B, N]
  in_contact = in_contact_bool.float()
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
  vel_xy_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
  vel_xy_norm_contact = torch.where(
    in_contact_bool,
    vel_xy_norm,
    torch.zeros_like(vel_xy_norm),
  )
  cost = torch.sum(torch.square(vel_xy_norm_contact), dim=1) * active
  num_in_contact = torch.sum(in_contact)
  mean_slip_vel = torch.sum(vel_xy_norm_contact) / torch.clamp(
    num_in_contact, min=1
  )
  env.extras["log"]["Metrics/slip_velocity_mean"] = mean_slip_vel
  return cost

def feet_air_time(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold: float = 0.4,
  command_name: str | None = None,
  command_threshold: float = 0.1,
) -> torch.Tensor:
  """Reward single-support timing without imposing an explicit gait phase clock."""
  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  air_time = sensor_data.current_air_time
  contact_time = sensor_data.current_contact_time
  in_contact = contact_time > 0.0
  in_mode_time = torch.where(in_contact, contact_time, air_time)
  single_stance = torch.mean(in_contact.float(), dim=1) == 0.5
  mode_time = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
  reward = torch.clamp(mode_time, max=threshold)
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      active = (linear_norm + angular_norm > command_threshold).float()
      reward *= active
  env.extras["log"]["Metrics/feet_single_stance_ratio"] = torch.mean(single_stance.float())
  env.extras["log"]["Metrics/feet_single_stance_mode_time_mean"] = torch.mean(mode_time)
  env.extras["log"]["Metrics/feet_air_time_reward_mean"] = torch.mean(reward)
  return reward

def feet_step_length(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  min_step_length: float = 0.25,
  max_reward: float = 0.20,
  command_threshold: float = 0.15,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward sagittal foot separation during active single-support gait.

  This is a weak gait-shaping term for H2-sized humanoids.  It encourages
  longer forward/backward step geometry only when the command is active and the
  contact state is single support, avoiding a static split-stance reward at
  standstill.
  """
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  assert contact_sensor.data.found is not None
  assert len(asset_cfg.site_ids) == 2

  command_norm = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  active = (command_norm > command_threshold).float()

  in_contact = contact_sensor.data.found > 0
  single_stance = (torch.sum(in_contact.int(), dim=1) == 1).float()

  foot_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids, :]
  foot_delta_w = foot_pos_w[:, 0] - foot_pos_w[:, 1]
  foot_delta_b = quat_apply_inverse(asset.data.root_link_quat_w, foot_delta_w)
  sagittal_distance = torch.abs(foot_delta_b[:, 0])

  reward = torch.clamp(
    sagittal_distance - min_step_length,
    min=0.0,
    max=max_reward,
  )
  reward = reward * active * single_stance

  env.extras["log"]["Metrics/feet_step_length_mean"] = torch.mean(sagittal_distance)
  env.extras["log"]["Metrics/feet_step_length_reward_mean"] = torch.mean(reward)
  return reward

def feet_clearance(
  env: ManagerBasedRlEnv,
  target_height: float,
  command_name: str | None = None,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize low/over-high swing feet, weighted by horizontal foot speed."""
  asset: Entity = env.scene[asset_cfg.name]
  foot_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
  vel_norm = torch.norm(foot_vel_xy, dim=-1)
  cost = torch.sum(torch.abs(foot_z - target_height) * vel_norm, dim=1)
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      active = (linear_norm + angular_norm > command_threshold).float()
      cost *= active
  env.extras["log"]["Metrics/feet_clearance_cost_mean"] = torch.mean(cost)
  return cost

def feet_too_near(
  env: ManagerBasedRlEnv,
  threshold: float,
  command_name: str | None = None,
  lateral_command_threshold: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize feet that become too close in the root body lateral direction.

  This is intentionally a lower-bound cost, not a fixed-width target.  It
  discourages cross-over/feet-clipping gaits while still allowing natural step
  width changes, especially for lateral commands.
  """
  asset: Entity = env.scene[asset_cfg.name]
  assert len(asset_cfg.site_ids) == 2
  foot_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids, :]
  foot_delta_w = foot_pos_w[:, 0] - foot_pos_w[:, 1]
  foot_delta_b = quat_apply_inverse(asset.data.root_link_quat_w, foot_delta_w)
  lateral_distance = torch.abs(foot_delta_b[:, 1])
  cost = torch.clamp(threshold - lateral_distance, min=0.0)
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      low_lateral_command = (torch.abs(command[:, 1]) < lateral_command_threshold).float()
      cost *= low_lateral_command
  env.extras["log"]["Metrics/feet_lateral_distance_mean"] = torch.mean(lateral_distance)
  return cost

def feet_too_far(
  env: ManagerBasedRlEnv,
  threshold: float,
  command_name: str | None = None,
  lateral_command_threshold: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize overly wide feet in the root body lateral direction.

  This complements feet_too_near with an upper-bound cost.  The cost is disabled
  for large lateral commands so commanded side stepping can still widen stance.
  """
  asset: Entity = env.scene[asset_cfg.name]
  assert len(asset_cfg.site_ids) == 2
  foot_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids, :]
  foot_delta_w = foot_pos_w[:, 0] - foot_pos_w[:, 1]
  foot_delta_b = quat_apply_inverse(asset.data.root_link_quat_w, foot_delta_w)
  lateral_distance = torch.abs(foot_delta_b[:, 1])
  cost = torch.clamp(lateral_distance - threshold, min=0.0)
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      low_lateral_command = (torch.abs(command[:, 1]) < lateral_command_threshold).float()
      cost *= low_lateral_command
  env.extras["log"]["Metrics/feet_lateral_distance_mean"] = torch.mean(lateral_distance)
  env.extras["log"]["Metrics/feet_too_far_cost_mean"] = torch.mean(cost)
  return cost

def feet_orientation_l2(
  env: ManagerBasedRlEnv,
  command_name: str | None = None,
  toe_out_threshold: float = 0.12,
  lateral_command_threshold: float = 0.25,
  angular_command_threshold: float = 0.25,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize excessive toe-out foot yaw relative to the root body.

  The first configured body is treated as the left foot and the second as the
  right foot.  The cost only penalizes outward yaw beyond ``toe_out_threshold``:
  left foot yaw positive and right foot yaw negative.  This keeps a small
  natural toe-out allowance and avoids constraining foot roll/pitch.

  The cost is disabled for large lateral or yaw commands so side stepping and
  turning can still rotate the feet when needed.
  """
  asset: Entity = env.scene[asset_cfg.name]
  assert len(asset_cfg.body_ids) == 2
  foot_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]
  num_feet = foot_quat_w.shape[1]
  foot_forward_local = torch.zeros(
    foot_quat_w.shape[0],
    num_feet,
    3,
    device=foot_quat_w.device,
    dtype=foot_quat_w.dtype,
  )
  foot_forward_local[..., 0] = 1.0
  foot_forward_w = quat_apply(
    foot_quat_w.reshape(-1, 4),
    foot_forward_local.reshape(-1, 3),
  ).reshape(foot_quat_w.shape[0], num_feet, 3)
  root_quat_w = asset.data.root_link_quat_w[:, None, :].expand(-1, num_feet, -1)
  foot_forward_b = quat_apply_inverse(
    root_quat_w.reshape(-1, 4),
    foot_forward_w.reshape(-1, 3),
  ).reshape(foot_quat_w.shape[0], num_feet, 3)
  yaw_error = torch.atan2(foot_forward_b[..., 1], foot_forward_b[..., 0])
  left_yaw = yaw_error[:, 0]
  right_yaw = yaw_error[:, 1]
  toe_out = 0.5 * (left_yaw - right_yaw)
  cost = torch.square(torch.clamp(toe_out - toe_out_threshold, min=0.0))
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      low_lateral_command = (torch.abs(command[:, 1]) < lateral_command_threshold).float()
      low_angular_command = (torch.abs(command[:, 2]) < angular_command_threshold).float()
      cost *= low_lateral_command * low_angular_command
  env.extras["log"]["Metrics/feet_yaw_error_mean"] = torch.mean(torch.abs(yaw_error))
  env.extras["log"]["Metrics/feet_left_yaw_mean"] = torch.mean(left_yaw)
  env.extras["log"]["Metrics/feet_right_yaw_mean"] = torch.mean(right_yaw)
  env.extras["log"]["Metrics/feet_toe_out_mean"] = torch.mean(toe_out)
  env.extras["log"]["Metrics/feet_toe_out_cost_mean"] = torch.mean(cost)
  return cost

def soft_landing(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str | None = None,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize high impact forces at landing to encourage soft footfalls."""
  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force  # [B, N, 3]
  force_magnitude = torch.norm(forces, dim=-1)  # [B, N]
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)  # [B, N]
  landing_impact = force_magnitude * first_contact.float()  # [B, N]
  cost = torch.sum(landing_impact, dim=1)  # [B]
  num_landings = torch.sum(first_contact.float())
  mean_landing_force = torch.sum(landing_impact) / torch.clamp(num_landings, min=1)
  env.extras["log"]["Metrics/landing_force_mean"] = mean_landing_force
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      active = (total_command > command_threshold).float()
      cost = cost * active
  return cost

def self_collision_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """Penalize self-collisions.

  When the sensor provides force history (from ``history_length > 0``),
  counts substeps where any contact force exceeds *force_threshold*.
  Falls back to the instantaneous ``found`` count otherwise.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3]
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (force_mag > force_threshold).any(dim=1)  # [B, H]
    return hit.sum(dim=-1).float()  # [B]
  assert data.found is not None
  return data.found.squeeze(-1)
