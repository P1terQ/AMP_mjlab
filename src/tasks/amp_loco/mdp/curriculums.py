from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict, cast

import torch

from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from src.tasks.amp_loco.mdp.terminations import DelayedTerminationManager

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class VelocityStage(TypedDict):
  step: int
  lin_vel_x: tuple[float, float] | None
  lin_vel_y: tuple[float, float] | None
  ang_vel_z: tuple[float, float] | None


class DelayResetRatioStage(TypedDict):
  step: int
  ratio: float


class TerrainLevelStage(TypedDict):
  step: int
  max_level: int


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def commands_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  velocity_stages: list[VelocityStage],
) -> dict[str, torch.Tensor]:
  """Update velocity command ranges according to the global training step."""
  del env_ids
  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None
  cfg = cast(UniformVelocityCommandCfg, command_term.cfg)

  for stage in velocity_stages:
    if env.common_step_counter > stage["step"]:
      if stage.get("lin_vel_x") is not None:
        cfg.ranges.lin_vel_x = stage["lin_vel_x"]
      if stage.get("lin_vel_y") is not None:
        cfg.ranges.lin_vel_y = stage["lin_vel_y"]
      if stage.get("ang_vel_z") is not None:
        cfg.ranges.ang_vel_z = stage["ang_vel_z"]

  return {
    "lin_vel_x_min": torch.tensor(cfg.ranges.lin_vel_x[0], device=env.device),
    "lin_vel_x_max": torch.tensor(cfg.ranges.lin_vel_x[1], device=env.device),
    "lin_vel_y_min": torch.tensor(cfg.ranges.lin_vel_y[0], device=env.device),
    "lin_vel_y_max": torch.tensor(cfg.ranges.lin_vel_y[1], device=env.device),
    "ang_vel_z_min": torch.tensor(cfg.ranges.ang_vel_z[0], device=env.device),
    "ang_vel_z_max": torch.tensor(cfg.ranges.ang_vel_z[1], device=env.device),
  }


def delayed_reset_ratio(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  ratio_stages: list[DelayResetRatioStage],
) -> dict[str, torch.Tensor]:
  """Update delayed-termination env ratio according to training progress."""
  del env_ids

  tm = env.termination_manager
  if not isinstance(tm, DelayedTerminationManager):
    return {"delay_reset_env_ratio": torch.tensor(0.0, device=env.device)}

  ratio = float(torch.sum(tm._delay_env_mask).item()) / float(env.num_envs)
  for stage in ratio_stages:
    if env.common_step_counter >= stage["step"]:
      ratio = float(stage["ratio"])

  active_count = tm.set_delay_env_ratio(ratio)
  return {
    "delay_reset_env_ratio": torch.tensor(active_count / env.num_envs, device=env.device),
  }


def terrain_levels_vel_capped(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  level_stages: list[TerrainLevelStage],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> dict[str, torch.Tensor]:
  """Update locomotion levels by performance and resample recovery levels."""
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  command = env.command_manager.get_command(command_name)
  assert command is not None
  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2],
    dim=1,
  )
  move_up = distance > terrain_generator.size[0] / 2
  move_down = (
    distance
    < torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
  )
  move_down &= ~move_up

  termination_manager = env.termination_manager
  recovery = torch.zeros_like(move_up)
  if isinstance(termination_manager, DelayedTerminationManager):
    recovery = termination_manager._delay_env_mask[env_ids]
    move_up &= ~recovery
    move_down &= ~recovery

  max_level = 0
  for stage in level_stages:
    if env.common_step_counter >= stage["step"]:
      max_level = stage["max_level"]
  max_level = min(max_level, terrain.max_terrain_level - 1)
  current_levels = terrain.terrain_levels[env_ids]
  move_up &= current_levels < max_level

  terrain.update_env_origins(env_ids, move_up, move_down)

  # Recovery performance cannot be measured by walking distance. Instead, sample
  # a fresh level up to the currently unlocked cap on every episode reset.
  recovery_env_ids = env_ids[recovery]
  if recovery_env_ids.numel() > 0:
    terrain.terrain_levels[recovery_env_ids] = torch.randint(
      0,
      max_level + 1,
      (recovery_env_ids.numel(),),
      device=terrain.terrain_levels.device,
      dtype=terrain.terrain_levels.dtype,
    )

  terrain.terrain_levels[env_ids] = torch.clamp(
    terrain.terrain_levels[env_ids], min=0, max=max_level
  )
  assert terrain.terrain_origins is not None
  assert terrain.env_origins is not None
  terrain.env_origins[env_ids] = terrain.terrain_origins[
    terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]
  ]

  levels = terrain.terrain_levels.float()
  result: dict[str, torch.Tensor] = {
    "mean": torch.mean(levels),
    "max": torch.max(levels),
    "cap": torch.tensor(max_level, device=env.device, dtype=torch.float),
  }
  sub_terrain_names = list(terrain_generator.sub_terrains.keys())
  if terrain.terrain_origins.shape[1] == len(sub_terrain_names):
    for terrain_type, name in enumerate(sub_terrain_names):
      mask = terrain.terrain_types == terrain_type
      if mask.any():
        result[name] = torch.mean(levels[mask])
  if isinstance(termination_manager, DelayedTerminationManager):
    recovery_mask = termination_manager._delay_env_mask
    if recovery_mask.any():
      result["recovery_mean"] = torch.mean(levels[recovery_mask])
  return result
