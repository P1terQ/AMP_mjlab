from mjlab.tasks.registry import register_mjlab_task
from src.tasks.amp_loco.rl import AMPOnPolicyRunner

from .env_cfgs import (
  g1_amp_flat_env_cfg,
  g1_amp_getup_flat_env_cfg,
  g1_amp_loco_flat_env_cfg,
  g1_amp_rough_curriculum_env_cfg,
  g1_amp_rough_curriculum_stable_env_cfg,
  g1_amp_rough_env_cfg,
)
from .rl_cfg import (
  g1_amp_getup_ppo_runner_cfg,
  g1_amp_loco_ppo_runner_cfg,
  g1_amp_ppo_runner_cfg,
  g1_amp_rough_curriculum_ppo_runner_cfg,
  g1_amp_rough_curriculum_stable_ppo_runner_cfg,
)

register_mjlab_task(
  task_id="Unitree-G1-AMP-Rough",
  env_cfg=g1_amp_rough_env_cfg(),
  play_env_cfg=g1_amp_rough_env_cfg(play=True),
  rl_cfg=g1_amp_ppo_runner_cfg(),
  runner_cls=AMPOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-AMP-Rough-Curriculum",
  env_cfg=g1_amp_rough_curriculum_env_cfg(),
  play_env_cfg=g1_amp_rough_curriculum_env_cfg(play=True),
  rl_cfg=g1_amp_rough_curriculum_ppo_runner_cfg(),
  runner_cls=AMPOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-AMP-Rough-Curriculum-Stable",
  env_cfg=g1_amp_rough_curriculum_stable_env_cfg(),
  play_env_cfg=g1_amp_rough_curriculum_stable_env_cfg(play=True),
  rl_cfg=g1_amp_rough_curriculum_stable_ppo_runner_cfg(),
  runner_cls=AMPOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-AMP-Flat",
  env_cfg=g1_amp_flat_env_cfg(),
  play_env_cfg=g1_amp_flat_env_cfg(play=True),
  rl_cfg=g1_amp_ppo_runner_cfg(),
  runner_cls=AMPOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-AMP-Flat-Loco",
  env_cfg=g1_amp_loco_flat_env_cfg(),
  play_env_cfg=g1_amp_loco_flat_env_cfg(play=True),
  rl_cfg=g1_amp_loco_ppo_runner_cfg(),
  runner_cls=AMPOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-AMP-Flat-Getup",
  env_cfg=g1_amp_getup_flat_env_cfg(),
  play_env_cfg=g1_amp_getup_flat_env_cfg(play=True),
  rl_cfg=g1_amp_getup_ppo_runner_cfg(),
  runner_cls=AMPOnPolicyRunner,
)
