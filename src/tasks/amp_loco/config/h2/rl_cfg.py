"""RL configuration for Unitree H2 AMP locomotion task."""

import os
from dataclasses import dataclass, field
from typing import Any

from mjlab.rl import (
  RslRlModelCfg,
  RslRlPpoAlgorithmCfg,
)
from src.tasks.amp_loco.config.g1.rl_cfg import RslRlAmpRunnerCfg


@dataclass
class RslRlPpoAlgorithmWithSymmetryCfg(RslRlPpoAlgorithmCfg):
  """PPO algorithm config with RSL-RL symmetry augmentation settings."""
  symmetry_cfg: dict[str, Any] | None = field(default=None)


_MOTION_DATA_DIR = os.path.join(
  os.path.dirname(os.path.abspath(__file__)),
  os.pardir, os.pardir, os.pardir, os.pardir, os.pardir,
  "src", "assets", "motions", "h2", "amp",
)
_H2_G1STYLE_EXCLUDED_WALK_MOTIONS = ["220713_walk_forward_loop_003__A021"]
_H2_LOCO_EXCLUDED_WALK_MOTIONS = ["221118_walk_arc_cw_loop_002__A071"]


def h2_amp_ppo_runner_cfg() -> RslRlAmpRunnerCfg:
  """Create RL runner configuration for Unitree H2 AMP locomotion task."""
  return RslRlAmpRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.5,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmWithSymmetryCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=3.0e-4,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
      class_name="AMPPPO",
    ),
    experiment_name="h2_amp_locomotion",
    logger="tensorboard",
    save_interval=2000,
    num_steps_per_env=24,
    max_iterations=100001,
    amp_reward_coef=0.25,
    amp_motion_files=os.path.normpath(_MOTION_DATA_DIR),
    amp_num_preload_transitions=200000,
    amp_task_reward_lerp=0.75,
    amp_discr_hidden_dims=[1024, 512, 256],
    min_normalized_std=[0.05] * 31,
    amp_body_names=(
      "pelvis",
      "left_hip_roll_link",
      "left_knee_link",
      "left_ankle_pitch_link",
      "right_hip_roll_link",
      "right_knee_link",
      "right_ankle_pitch_link",
      "head_yaw_link",
      "left_shoulder_roll_link",
      "left_elbow_link",
      "left_wrist_yaw_link",
      "right_shoulder_roll_link",
      "right_elbow_link",
      "right_wrist_yaw_link",
    ),
    amp_anchor_name="torso_link",
  )


def h2_amp_loco_ppo_runner_cfg() -> RslRlAmpRunnerCfg:
  """RL config for pure H2 locomotion (no recovery). AMP uses WalkandRun clips."""
  cfg = h2_amp_ppo_runner_cfg()
  cfg.experiment_name = "h2_amp_locomotion_only"
  cfg.actor.distribution_cfg["init_std"] = 0.5
  cfg.algorithm.learning_rate = 3.0e-4
  cfg.amp_reward_coef = 0.30
  cfg.amp_task_reward_lerp = 0.78
  cfg.algorithm.symmetry_cfg = {
    "use_data_augmentation": True,
    "use_mirror_loss": False,
    "data_augmentation_func": (
      "src.tasks.amp_loco.config.h2.symmetry:h2_amp_loco_symmetry"
    ),
    "mirror_loss_coeff": 0.0,
  }
  # Restrict AMP motion data to WalkandRun/ only, excluding Recovery clips.
  cfg.amp_motion_files = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 os.pardir, os.pardir, os.pardir, os.pardir, os.pardir,
                 "src", "assets", "motions", "h2", "amp", "WalkandRun")
  )
  cfg.amp_motion_exclude_names = list(_H2_LOCO_EXCLUDED_WALK_MOTIONS)
  return cfg


def h2_amp_g1style_ppo_runner_cfg() -> RslRlAmpRunnerCfg:
  """RL config aligned with the converged G1-AMP-Flat recipe."""
  cfg = h2_amp_ppo_runner_cfg()
  cfg.experiment_name = "h2_amp_locomotion_g1style"
  cfg.actor.distribution_cfg["init_std"] = 1.0
  cfg.algorithm.learning_rate = 1.0e-3
  cfg.amp_reward_coef = 0.10
  cfg.amp_task_reward_lerp = 0.75
  cfg.amp_motion_files = os.path.normpath(_MOTION_DATA_DIR)
  cfg.amp_motion_exclude_names = list(_H2_G1STYLE_EXCLUDED_WALK_MOTIONS)
  if hasattr(cfg.algorithm, "symmetry_cfg"):
    cfg.algorithm.symmetry_cfg = None
  return cfg


def h2_amp_loco_g1style_ppo_runner_cfg() -> RslRlAmpRunnerCfg:
  """Loco-only H2 RL config using G1-AMP-Flat-style PPO/AMP weights."""
  cfg = h2_amp_g1style_ppo_runner_cfg()
  cfg.experiment_name = "h2_amp_locomotion_only_g1style"
  cfg.amp_motion_files = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 os.pardir, os.pardir, os.pardir, os.pardir, os.pardir,
                 "src", "assets", "motions", "h2", "amp", "WalkandRun")
  )
  cfg.amp_motion_exclude_names = []
  return cfg
