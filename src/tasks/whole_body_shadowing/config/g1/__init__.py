"""Unitree G1 whole-body shadowing task registration."""

from mjlab.tasks.registry import register_mjlab_task
from src.tasks.whole_body_tracking.rl import WholeBodyTrackingOnPolicyRunner

from .env_cfgs import (
  g1_wholebody_shadowing_flat_env_cfg,
  g1_wholebody_shadowing_short_motion_uniform_env_cfg,
)
from .rl_cfg import g1_wholebody_shadowing_ppo_runner_cfg


register_mjlab_task(
  task_id="Unitree-G1-WholeBody-Shadowing-Flat",
  env_cfg=g1_wholebody_shadowing_flat_env_cfg(),
  play_env_cfg=g1_wholebody_shadowing_flat_env_cfg(play=True),
  rl_cfg=g1_wholebody_shadowing_ppo_runner_cfg(),
  runner_cls=WholeBodyTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-WholeBody-Shadowing-ShortMotion-Uniform",
  env_cfg=g1_wholebody_shadowing_short_motion_uniform_env_cfg(),
  play_env_cfg=g1_wholebody_shadowing_short_motion_uniform_env_cfg(play=True),
  rl_cfg=g1_wholebody_shadowing_ppo_runner_cfg(),
  runner_cls=WholeBodyTrackingOnPolicyRunner,
)
