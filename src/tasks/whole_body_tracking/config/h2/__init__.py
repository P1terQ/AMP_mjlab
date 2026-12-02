"""Unitree H2 whole-body tracking task registration."""

from mjlab.tasks.registry import register_mjlab_task
from src.tasks.whole_body_tracking.rl import WholeBodyTrackingOnPolicyRunner

from .env_cfgs import (
  h2_wbt_flat_env_cfg,
  h2_wbt_flat_wo_state_estimation_env_cfg,
  h2_wbt_short_motion_uniform_env_cfg,
  h2_wbt_short_motion_uniform_wo_state_estimation_env_cfg,
)
from .rl_cfg import h2_wbt_ppo_runner_cfg


register_mjlab_task(
  task_id="Unitree-H2-WBT-Flat",
  env_cfg=h2_wbt_flat_env_cfg(),
  play_env_cfg=h2_wbt_flat_env_cfg(play=True),
  rl_cfg=h2_wbt_ppo_runner_cfg(),
  runner_cls=WholeBodyTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-H2-WBT-Flat-Wo-State-Estimation",
  env_cfg=h2_wbt_flat_wo_state_estimation_env_cfg(),
  play_env_cfg=h2_wbt_flat_wo_state_estimation_env_cfg(play=True),
  rl_cfg=h2_wbt_ppo_runner_cfg(),
  runner_cls=WholeBodyTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-H2-WBT-ShortMotion-Uniform",
  env_cfg=h2_wbt_short_motion_uniform_env_cfg(),
  play_env_cfg=h2_wbt_short_motion_uniform_env_cfg(play=True),
  rl_cfg=h2_wbt_ppo_runner_cfg(),
  runner_cls=WholeBodyTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-H2-WBT-ShortMotion-Uniform-Wo-State-Estimation",
  env_cfg=h2_wbt_short_motion_uniform_wo_state_estimation_env_cfg(),
  play_env_cfg=h2_wbt_short_motion_uniform_wo_state_estimation_env_cfg(play=True),
  rl_cfg=h2_wbt_ppo_runner_cfg(),
  runner_cls=WholeBodyTrackingOnPolicyRunner,
)
