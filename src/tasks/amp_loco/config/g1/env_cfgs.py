"""Unitree G1 AMP Locomotion environment configurations."""

import os
from dataclasses import replace

from src.assets.robots import (
  G1_ACTION_SCALE,
  get_g1_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from src.tasks.amp_loco.amp_env_cfg import make_amp_env_cfg
from src.tasks.amp_loco.mdp.terrain import (
  CURRICULUM_ROUGH_TERRAINS_CFG,
  RANDOM_ROUGH_TERRAINS_CFG,
  STABLE_CURRICULUM_ROUGH_TERRAINS_CFG,
)

# Local AMP MDP functions (track_root_height, body_ang_vel_xy_l2, etc.).
# Imported under a distinct name to avoid shadowing mjlab.tasks.velocity.mdp.
import src.tasks.amp_loco.mdp as amp_mdp

def g1_amp_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 rough terrain velocity configuration."""
  cfg = make_amp_env_cfg()

  # Keep the G1 rough teacher focused on continuous rough-ground robustness:
  # 40% flat terrain and 60% 2-5 cm random rough terrain.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = replace(RANDOM_ROUGH_TERRAINS_CFG)
  cfg.scene.terrain.terrain_generator.curriculum = True

  # Keep CCD high enough for stability but avoid Warp OOM from excessive EPA buffers.
  cfg.sim.mujoco.ccd_iterations = 128
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 70 #48

  cfg.scene.entities = {"robot": get_g1_robot_cfg()}

  # Set raycast sensor frame to G1 pelvis.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = "pelvis"

  site_names = ("left_foot", "right_foot")
  geom_names = tuple(
    f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
  )
  body_names = ("pelvis",
                "left_hip_roll_link",
                "left_knee_link",
                "left_ankle_roll_link",
                "right_hip_roll_link",
                "right_knee_link",
                "right_ankle_roll_link",
                "left_shoulder_roll_link",
                "left_elbow_link",
                "left_wrist_yaw_link",
                "right_shoulder_roll_link",
                "right_elbow_link",
                "right_wrist_yaw_link",)
  anchor_name = "torso_link"
  root_name = "pelvis"

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )

  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )

  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    self_collision_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = G1_ACTION_SCALE

  cfg.viewer.body_name = "torso_link"

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.15

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

  # Configure motion reset to sample from the entire motion with a delay.
  cfg.events["init_motion_loader"].params["delay_reset_env_ratio"] = 0.4
  cfg.events["init_motion_loader"].params["max_delay_steps"] = 250

  # Set motion data path for startup loader and reset.
  _motion_base = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "assets", "motions", "g1", "amp"
  )
  _motion_dir = os.path.abspath(os.path.join(_motion_base, "WalkandRun"))
  _recovery_dir = os.path.abspath(os.path.join(_motion_base, "Recovery"))

  cfg.events["init_motion_loader"].params["motion_dir"] = _motion_dir
  cfg.events["init_motion_loader"].params["recovery_dir"] = _recovery_dir
  cfg.events["reset_from_motion"].params["motion_dir"] = _motion_dir

  cfg.rewards["track_anchor_linear_velocity"].params["anchor_cfg"].body_names = (anchor_name,)
  cfg.rewards["track_anchor_angular_velocity"].params["anchor_cfg"].body_names = (anchor_name,)
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-0.1,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
  )
  cfg.rewards["body_ang_vel_xy_l2"].params["body_cfg"].body_names = (root_name,)

  cfg.observations["critic"].terms["body_pos_b"].params["anchor_cfg"].body_names = (anchor_name,)
  cfg.observations["critic"].terms["body_pos_b"].params["body_cfg"].body_names = body_names
 
  cfg.observations["critic"].terms["body_ori_b"].params["anchor_cfg"].body_names = (anchor_name,)
  cfg.observations["critic"].terms["body_ori_b"].params["body_cfg"].body_names = body_names

  cfg.observations["amp"].terms["body_pos_b"].params["anchor_cfg"].body_names = (anchor_name,)
  cfg.observations["amp"].terms["body_pos_b"].params["body_cfg"].body_names = body_names

  cfg.observations["amp"].terms["body_ori_b"].params["anchor_cfg"].body_names = (anchor_name,)
  cfg.observations["amp"].terms["body_ori_b"].params["body_cfg"].body_names = body_names

  cfg.observations["amp"].terms["body_lin_vel_b"].params["anchor_cfg"].body_names = (anchor_name,)
  cfg.observations["amp"].terms["body_lin_vel_b"].params["body_cfg"].body_names = body_names

  cfg.observations["amp"].terms["body_ang_vel_b"].params["anchor_cfg"].body_names = (anchor_name,)
  cfg.observations["amp"].terms["body_ang_vel_b"].params["body_cfg"].body_names = body_names

  

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )

    cfg.events["init_motion_loader"].params["delay_reset_env_ratio"] = 1.0

    # if cfg.scene.terrain is not None:
    #   if cfg.scene.terrain.terrain_generator is not None:
    #     cfg.scene.terrain.terrain_generator.curriculum = False
    #     cfg.scene.terrain.terrain_generator.num_cols = 5
    #     cfg.scene.terrain.terrain_generator.num_rows = 5
    #     cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def g1_amp_rough_curriculum_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """G1 rough teacher with adaptive terrain, command, and recovery curricula."""
  cfg = g1_amp_rough_env_cfg(play=play)

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = replace(CURRICULUM_ROUGH_TERRAINS_CFG)
  cfg.scene.terrain.max_init_terrain_level = 1

  linear_tracking = cfg.rewards["track_anchor_linear_velocity"]
  linear_tracking.weight = 1.5
  linear_tracking.params["std"] = 0.8
  cfg.rewards["track_anchor_angular_velocity"].params["std"] = 2.0

  if play:
    return cfg

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.ranges.lin_vel_x = (-0.6, 1.2)
  twist_cmd.ranges.lin_vel_y = (-0.4, 0.4)
  twist_cmd.ranges.ang_vel_z = (-0.8, 0.8)

  cfg.events["init_motion_loader"].params["delay_reset_env_ratio"] = 0.1
  cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
    func=mdp.terrain_levels_vel,
    params={"command_name": "twist"},
  )
  cfg.curriculum["command_vel"] = CurriculumTermCfg(
    func=amp_mdp.commands_vel,
    params={
      "command_name": "twist",
      "velocity_stages": [
        {
          "step": 0,
          "lin_vel_x": (-0.6, 1.2),
          "lin_vel_y": (-0.4, 0.4),
          "ang_vel_z": (-0.8, 0.8),
        },
        {
          "step": 5000 * 24,
          "lin_vel_x": (-1.0, 2.0),
          "lin_vel_y": (-0.7, 0.7),
          "ang_vel_z": (-1.2, 1.2),
        },
        {
          "step": 15000 * 24,
          "lin_vel_x": (-1.5, 3.0),
          "lin_vel_y": (-1.0, 1.0),
          "ang_vel_z": (-3.14 / 2, 3.14 / 2),
        },
      ],
    },
  )
  cfg.curriculum["delay_reset_ratio"] = CurriculumTermCfg(
    func=amp_mdp.delayed_reset_ratio,
    params={
      "ratio_stages": [
        {"step": 0, "ratio": 0.1},
        {"step": 10000 * 24, "ratio": 0.2},
        {"step": 25000 * 24, "ratio": 0.3},
        {"step": 35000 * 24, "ratio": 0.4},
      ],
    },
  )
  return cfg


def g1_amp_rough_curriculum_stable_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Stability-first blind rough teacher with capped terrain progression."""
  cfg = g1_amp_rough_env_cfg(play=play)

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = replace(
    STABLE_CURRICULUM_ROUGH_TERRAINS_CFG
  )
  cfg.scene.terrain.max_init_terrain_level = 1

  # Moderately improve tracking without changing the old teacher's reward set.
  cfg.rewards["track_anchor_linear_velocity"].weight = 1.15
  cfg.rewards["track_anchor_linear_velocity"].params["std"] = 1.0
  cfg.rewards["track_anchor_angular_velocity"].weight = 1.0
  cfg.rewards["track_anchor_angular_velocity"].params["std"] = 3.14
  cfg.rewards["action_rate_l2"].weight = -0.02

  # Keep the old stable teacher's full commands and 40% recovery distribution.
  cfg.events["init_motion_loader"].params["delay_reset_env_ratio"] = 0.4
  cfg.events["init_motion_loader"].params["max_delay_steps"] = 250
  cfg.events["init_motion_loader"].params["immediate_termination_names"] = (
    "nan_detection",
  )
  cfg.terminations["nan_detection"] = TerminationTermCfg(
    func=envs_mdp.nan_detection
  )

  if play:
    return cfg

  cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
    func=amp_mdp.terrain_levels_vel_capped,
    params={
      "command_name": "twist",
      "level_stages": [
        {"step": 0, "max_level": 1},
        {"step": 5000 * 24, "max_level": 3},
        {"step": 15000 * 24, "max_level": 5},
        {"step": 25000 * 24, "max_level": 7},
        {"step": 35000 * 24, "max_level": 9},
      ],
    },
  )
  return cfg


def g1_amp_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 flat terrain velocity configuration."""
  cfg = g1_amp_rough_env_cfg(play=play)

  cfg.sim.njmax = 640
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 256
  cfg.sim.nconmax = None

  # Switch to flat terrain.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Remove raycast sensor and height scan (no terrain to scan).
  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )
  # del cfg.observations["actor"].terms["height_scan"]
  # del cfg.observations["critic"].terms["height_scan"]

  # Disable terrain curriculum (not present in play mode since rough clears all).
  # cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-1.5, 3.0)
    twist_cmd.ranges.lin_vel_y = (-1.0, 1.0)
    twist_cmd.ranges.ang_vel_z = (-3.14 / 2, 3.14 / 2)

  return cfg


def g1_amp_loco_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pure locomotion AMP task (no recovery). Reference: TienKung-Lab."""
  cfg = g1_amp_flat_env_cfg(play=play)

  # Disable delayed termination / recovery entirely.
  cfg.events["init_motion_loader"].params["delay_reset_env_ratio"] = 0.0
  cfg.events["init_motion_loader"].params["max_delay_steps"] = 0
  cfg.events["init_motion_loader"].params["recovery_dir"] = None

  # Remove recovery-only rewards.
  del cfg.rewards["track_root_height"]
  del cfg.rewards["body_ang_vel_xy_l2"]

  # Simplify velocity tracking rewards (no delay masking needed).
  cfg.rewards["track_anchor_linear_velocity"].params["mask_delay"] = False
  cfg.rewards["track_anchor_angular_velocity"].params["mask_delay"] = False

  # Tighter velocity command ranges (ref: TienKung-Lab).
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.ranges.lin_vel_x = (-0.6, 1.0)
  twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
  twist_cmd.ranges.ang_vel_z = (-1.57, 1.57)
  twist_cmd.rel_standing_envs = 0.2

  # Remove delay-only metric.
  del cfg.metrics["mean_delay_steps"]

  return cfg


def g1_amp_getup_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pure getup/recovery task (no locomotion). Reference: HumanUP.

  Design rationale:
  - All envs start from random recovery motion frames (fallen/getup poses).
  - Delayed termination suppresses immediate reset so the robot has time to stand up.
  - AMP discriminator (rl_cfg) provides style guidance from the recovery clip.
  - Task rewards focus on height + orientation (no velocity tracking).
  - mask_delay=False throughout because 100% of envs are recovery envs —
    there is no split between "normal" and "delay" envs like in AMP-Flat.
  """
  cfg = g1_amp_flat_env_cfg(play=play)

  # All envs are delay envs — always start from recovery frames.
  cfg.events["init_motion_loader"].params["delay_reset_env_ratio"] = 1.0
  cfg.events["init_motion_loader"].params["max_delay_steps"] = 300

  # Point both motion and recovery to the Recovery directory.
  _motion_base = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "assets", "motions", "g1", "amp"
  )
  _recovery_dir = os.path.abspath(os.path.join(_motion_base, "Recovery"))
  cfg.events["init_motion_loader"].params["motion_dir"] = _recovery_dir
  cfg.events["init_motion_loader"].params["recovery_dir"] = _recovery_dir
  cfg.events["reset_from_motion"].params["motion_dir"] = _recovery_dir

  # Remove locomotion-specific rewards.
  del cfg.rewards["track_anchor_linear_velocity"]
  del cfg.rewards["track_anchor_angular_velocity"]
  del cfg.rewards["foot_slip"]

  # ------------------------------------------------------------------
  # Recovery reward tuning
  # ------------------------------------------------------------------

  # Height: reward pelvis at default standing height.
  # mask_delay=False: all envs always get this reward (no counter-gating
  # needed since there are no "normal" locomotion envs).
  cfg.rewards["track_root_height"] = RewardTermCfg(
    func=amp_mdp.track_root_height,
    weight=2.0,
    params={"std": 0.3, "mask_delay": False},
  )

  # Orientation: penalize non-upright torso via projected gravity.
  # This is the key signal that tells the robot "torso up = good".
  # flat_orientation_l2 returns ||gravity_xy||² (0 when upright, ~2 when flat).
  cfg.rewards["flat_orientation"] = RewardTermCfg(
    func=envs_mdp.flat_orientation_l2,
    weight=-2.0,
  )

  # Torso stability: penalize pelvis angular velocity to reduce flailing.
  cfg.rewards["body_ang_vel_xy_l2"] = RewardTermCfg(
    func=amp_mdp.body_ang_vel_xy_l2,
    weight=0.3,
    params={
      "std": 3.14,
      "mask_delay": False,
      "body_cfg": SceneEntityCfg("robot", body_names=("pelvis",)),
    },
  )

  # Softer termination penalty to encourage exploration of fallen states.
  cfg.rewards["is_terminated"] = RewardTermCfg(
    func=envs_mdp.is_terminated, weight=-50.0,
  )

  # Longer episode gives more time for repeated fall-and-recover cycles.
  cfg.episode_length_s = 15.0

  if play:
    cfg.episode_length_s = int(1e9)

  return cfg
