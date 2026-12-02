"""Unitree H2 AMP Locomotion environment configurations."""

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from src.assets.robots import (
  H2_ACTION_SCALE,
  get_h2_robot_cfg,
)
import src.tasks.amp_loco.mdp as amp_mdp
from src.tasks.amp_loco.amp_env_cfg import make_amp_env_cfg


H2_AMP_BODY_NAMES: tuple[str, ...] = (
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
)

H2_AMP_ANCHOR_BODY_NAME = "torso_link"
H2_AMP_ROOT_BODY_NAME = "pelvis"
H2_AMP_FOOT_SITE_NAMES = ("left_foot", "right_foot")
H2_AMP_FOOT_GEOM_NAMES = tuple(
  f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
)
H2_AMP_FOOT_BODY_PATTERN = r"^(left_ankle_pitch_link|right_ankle_pitch_link)$"
H2_LOCO_EXCLUDED_WALK_MOTIONS = ("221118_walk_arc_cw_loop_002__A071",)
H2_G1STYLE_EXCLUDED_WALK_MOTIONS = ("220713_walk_forward_loop_003__A021",)


def h2_amp_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree H2 rough terrain velocity configuration."""
  cfg = make_amp_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 128
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 70

  cfg.scene.entities = {
    "robot": get_h2_robot_cfg(
      action_delay_range=None if play else (0, 1),
      action_delay_hold_prob=0.0,
      action_delay_update_period=10,
    )
  }

  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = H2_AMP_ROOT_BODY_NAME

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=H2_AMP_FOOT_BODY_PATTERN,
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
    primary=ContactMatch(mode="subtree", pattern=H2_AMP_ROOT_BODY_NAME, entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern=H2_AMP_ROOT_BODY_NAME, entity="robot"),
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
  joint_pos_action.scale = H2_ACTION_SCALE

  cfg.viewer.body_name = H2_AMP_ANCHOR_BODY_NAME

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.35

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = H2_AMP_FOOT_GEOM_NAMES
  cfg.events["base_com"].params["asset_cfg"].body_names = (H2_AMP_ANCHOR_BODY_NAME,)
  cfg.events["foot_friction"].params["ranges"] = (0.25, 1.35)
  cfg.events["encoder_bias"].params["bias_range"] = (-0.02, 0.02)
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.03, 0.03),
    1: (-0.03, 0.03),
    2: (-0.04, 0.04),
  }
  cfg.events["base_pseudo_inertia"] = EventTermCfg(
    func=envs_mdp.dr.pseudo_inertia,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=(H2_AMP_ANCHOR_BODY_NAME,)),
      "alpha_range": (-0.01, 0.01),
    },
  )

  cfg.events["init_motion_loader"].params["delay_reset_env_ratio"] = 0.4
  cfg.events["init_motion_loader"].params["max_delay_steps"] = 250

  _motion_base = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "assets", "motions", "h2", "amp"
  )
  _motion_dir = os.path.abspath(os.path.join(_motion_base, "WalkandRun"))
  _recovery_dir = os.path.abspath(os.path.join(_motion_base, "Recovery"))

  cfg.events["init_motion_loader"].params["motion_dir"] = _motion_dir
  cfg.events["init_motion_loader"].params["recovery_dir"] = _recovery_dir
  cfg.events["reset_from_motion"].params["motion_dir"] = _motion_dir

  cfg.rewards["track_anchor_linear_velocity"].params["anchor_cfg"].body_names = (
    H2_AMP_ANCHOR_BODY_NAME,
  )
  cfg.rewards["track_anchor_angular_velocity"].params["anchor_cfg"].body_names = (
    H2_AMP_ANCHOR_BODY_NAME,
  )
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = H2_AMP_FOOT_SITE_NAMES
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-0.1,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
  )
  cfg.rewards["body_ang_vel_xy_l2"].params["body_cfg"].body_names = (H2_AMP_ROOT_BODY_NAME,)

  cfg.observations["critic"].terms["body_pos_b"].params["anchor_cfg"].body_names = (
    H2_AMP_ANCHOR_BODY_NAME,
  )
  cfg.observations["critic"].terms["body_pos_b"].params["body_cfg"].body_names = (
    H2_AMP_BODY_NAMES
  )

  cfg.observations["critic"].terms["body_ori_b"].params["anchor_cfg"].body_names = (
    H2_AMP_ANCHOR_BODY_NAME,
  )
  cfg.observations["critic"].terms["body_ori_b"].params["body_cfg"].body_names = (
    H2_AMP_BODY_NAMES
  )

  cfg.observations["amp"].terms["body_pos_b"].params["anchor_cfg"].body_names = (
    H2_AMP_ANCHOR_BODY_NAME,
  )
  cfg.observations["amp"].terms["body_pos_b"].params["body_cfg"].body_names = (
    H2_AMP_BODY_NAMES
  )

  cfg.observations["amp"].terms["body_ori_b"].params["anchor_cfg"].body_names = (
    H2_AMP_ANCHOR_BODY_NAME,
  )
  cfg.observations["amp"].terms["body_ori_b"].params["body_cfg"].body_names = (
    H2_AMP_BODY_NAMES
  )

  cfg.observations["amp"].terms["body_lin_vel_b"].params["anchor_cfg"].body_names = (
    H2_AMP_ANCHOR_BODY_NAME,
  )
  cfg.observations["amp"].terms["body_lin_vel_b"].params["body_cfg"].body_names = (
    H2_AMP_BODY_NAMES
  )

  cfg.observations["amp"].terms["body_ang_vel_b"].params["anchor_cfg"].body_names = (
    H2_AMP_ANCHOR_BODY_NAME,
  )
  cfg.observations["amp"].terms["body_ang_vel_b"].params["body_cfg"].body_names = (
    H2_AMP_BODY_NAMES
  )

  if play:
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

  return cfg


def h2_amp_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree H2 flat terrain velocity configuration."""
  cfg = h2_amp_rough_env_cfg(play=play)

  cfg.sim.njmax = 640
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 256
  # H2 can exceed MuJoCo's automatic/default contact budget when falling or
  # replaying unstable policies because each foot has multiple collision geoms.
  cfg.sim.nconmax = 128

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )

  # Use the same root body-frame velocity tracking that was validated in
  # H2-AMP-Flat-Loco, while keeping recovery-specific rewards/events enabled.
  cfg.rewards["track_anchor_linear_velocity"].func = mdp.track_linear_velocity
  cfg.rewards["track_anchor_linear_velocity"].weight = 3.0
  cfg.rewards["track_anchor_linear_velocity"].params = {
    "command_name": "twist",
    "std": 0.5,
  }
  cfg.rewards["track_anchor_angular_velocity"].func = mdp.track_angular_velocity
  cfg.rewards["track_anchor_angular_velocity"].weight = 2.0
  cfg.rewards["track_anchor_angular_velocity"].params = {
    "command_name": "twist",
    "std": 0.7,
  }

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.ranges.lin_vel_x = (-1.5, 3.0)
  twist_cmd.ranges.lin_vel_y = (-1.0, 1.0)
  twist_cmd.ranges.ang_vel_z = (-3.14 / 2, 3.14 / 2)
  twist_cmd.rel_standing_envs = 0.05

  if play:
    twist_cmd.ranges.lin_vel_x = (-1.5, 3.0)
    twist_cmd.ranges.lin_vel_y = (-1.0, 1.0)
    twist_cmd.ranges.ang_vel_z = (-3.14 / 2, 3.14 / 2)

  return cfg


def h2_amp_flat_g1style_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """H2 flat AMP task aligned with the converged G1-AMP-Flat recipe.

  This intentionally avoids the current H2 tracking/reward overrides so it can
  be tested independently from the existing H2 tasks.
  """
  cfg = h2_amp_rough_env_cfg(play=play)

  cfg.sim.njmax = 640
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 256
  cfg.sim.nconmax = 128

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.rel_standing_envs = 0.05

  _motion_base = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "assets", "motions", "h2", "amp"
  )
  _motion_dir = os.path.abspath(os.path.join(_motion_base, "WalkandRun"))
  _recovery_dir = os.path.abspath(os.path.join(_motion_base, "Recovery"))
  cfg.events["init_motion_loader"].params["motion_dir"] = _motion_dir
  cfg.events["init_motion_loader"].params["recovery_dir"] = _recovery_dir
  cfg.events["init_motion_loader"].params["delay_reset_env_ratio"] = 0.1
  cfg.events["init_motion_loader"].params["motion_exclude_names"] = (
    H2_G1STYLE_EXCLUDED_WALK_MOTIONS
  )
  cfg.events["reset_from_motion"].params["motion_dir"] = _motion_dir
  cfg.events["reset_from_motion"].params["motion_exclude_names"] = (
    H2_G1STYLE_EXCLUDED_WALK_MOTIONS
  )

  if play:
    twist_cmd.ranges.lin_vel_x = (-1.5, 3.0)
    twist_cmd.ranges.lin_vel_y = (-1.0, 1.0)
    twist_cmd.ranges.ang_vel_z = (-1.57, 1.57)
    cfg.curriculum = {}
  else:
    twist_cmd.ranges.lin_vel_x = (-0.6, 1.2)
    twist_cmd.ranges.lin_vel_y = (-0.4, 0.4)
    twist_cmd.ranges.ang_vel_z = (-0.8, 0.8)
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
            "ang_vel_z": (-1.57, 1.57),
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
          {"step": 30000 * 24, "ratio": 0.3},
          {"step": 50000 * 24, "ratio": 0.4},
        ],
      },
    )

  return cfg


def h2_amp_loco_flat_g1style_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """H2 loco-only task with G1-AMP-Flat-style reward/command settings."""
  cfg = h2_amp_flat_g1style_env_cfg(play=play)

  # Keep this variant loco-only: no delayed recovery distribution.
  _motion_base = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "..", "assets", "motions", "h2", "amp"
  )
  _motion_dir = os.path.abspath(os.path.join(_motion_base, "WalkandRun"))
  cfg.events["init_motion_loader"].params["motion_dir"] = _motion_dir
  cfg.events["init_motion_loader"].params["delay_reset_env_ratio"] = 0.0
  cfg.events["init_motion_loader"].params["max_delay_steps"] = 0
  cfg.events["init_motion_loader"].params["recovery_dir"] = None
  cfg.events["init_motion_loader"].params["motion_exclude_names"] = ()
  cfg.events["reset_from_motion"].params["motion_dir"] = _motion_dir
  cfg.events["reset_from_motion"].params["motion_exclude_names"] = ()
  cfg.curriculum = {}

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.ranges.lin_vel_x = (-1.5, 3.0)
  twist_cmd.ranges.lin_vel_y = (-1.0, 1.0)
  twist_cmd.ranges.ang_vel_z = (-1.57, 1.57)
  twist_cmd.rel_standing_envs = 0.05

  if play:
    cfg.events.pop("push_robot", None)

  # This task intentionally keeps the G1-AMP-Flat reward set:
  # track_anchor_{linear,angular}_velocity, track_root_height,
  # body_ang_vel_xy_l2, joint/action penalties, foot_slip, self_collisions.

  # Remove delay-only metric because this variant has no delayed recovery envs.
  del cfg.metrics["mean_delay_steps"]

  return cfg


def h2_amp_loco_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Pure H2 locomotion AMP task (no recovery). Reference: TienKung-Lab."""
  cfg = h2_amp_flat_env_cfg(play=play)

  # Disable delayed termination / recovery entirely.
  cfg.events["init_motion_loader"].params["delay_reset_env_ratio"] = 0.0
  cfg.events["init_motion_loader"].params["max_delay_steps"] = 0
  cfg.events["init_motion_loader"].params["recovery_dir"] = None
  cfg.events["init_motion_loader"].params["motion_exclude_names"] = (
    H2_LOCO_EXCLUDED_WALK_MOTIONS
  )
  cfg.events["reset_from_motion"].params["motion_exclude_names"] = (
    H2_LOCO_EXCLUDED_WALK_MOTIONS
  )

  if play:
    cfg.events.pop("push_robot", None)
  else:
    cfg.events["push_robot"] = EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(3.0, 6.0),
      params={
        "velocity_range": {
          "x": (-0.3, 0.3),
          "y": (-0.2, 0.2),
          "z": (0.0, 0.0),
          "roll": (-0.15, 0.15),
          "pitch": (-0.15, 0.15),
          "yaw": (-0.2, 0.2),
        },
      },
    )

  # Bias loco-only training toward cleaner humanoid style without over-constraining
  # the gait.  The previous feet-yaw/width shaping was too strong for H2 and
  # tended to create toe-out or wide-stance compensation in downstream playback.
  cfg.rewards["foot_slip"].weight = -0.4
  cfg.rewards["foot_slip"].params["command_threshold"] = 0.05
  cfg.rewards["action_rate_l2"].weight = -0.022
  cfg.rewards["joint_acc_l2"].weight = -5.5e-7
  cfg.rewards["track_anchor_linear_velocity"].weight = 3.0
  cfg.rewards["track_anchor_angular_velocity"].weight = 2.25
  cfg.rewards["torso_orientation_l2"] = RewardTermCfg(
    func=amp_mdp.body_orientation_l2,
    weight=-0.06,
    params={"body_cfg": SceneEntityCfg("robot", body_names=(H2_AMP_ANCHOR_BODY_NAME,))},
  )
  cfg.rewards["feet_air_time"] = RewardTermCfg(
    func=amp_mdp.feet_air_time,
    weight=0.10,
    params={
      "sensor_name": "feet_ground_contact",
      "threshold": 0.50,
      "command_name": "twist",
      # Do not reward stepping for near-stop commands.  H2 previously learned a
      # low-speed "creep" mode where zero command was not a stable attractor.
      "command_threshold": 0.12,
    },
  )
  cfg.rewards["feet_step_length"] = RewardTermCfg(
    func=amp_mdp.feet_step_length,
    weight=0.05,
    params={
      "sensor_name": "feet_ground_contact",
      "command_name": "twist",
      "min_step_length": 0.28,
      "max_reward": 0.25,
      "command_threshold": 0.15,
      "asset_cfg": SceneEntityCfg("robot", site_names=H2_AMP_FOOT_SITE_NAMES),
    },
  )
  cfg.rewards["stand_still"] = RewardTermCfg(
    func=amp_mdp.stand_still_velocity_penalty,
    weight=-0.45,
    params={
      "command_name": "twist",
      "command_threshold": 0.15,
      "linear_weight": 2.0,
      "angular_weight": 1.0,
      "joint_vel_weight": 0.03,
      "joint_pos_weight": 0.20,
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
    },
  )
  cfg.rewards["feet_too_near"] = RewardTermCfg(
    func=amp_mdp.feet_too_near,
    weight=-0.05,
    params={
      "threshold": 0.16,
      "command_name": "twist",
      "lateral_command_threshold": 0.20,
      "asset_cfg": SceneEntityCfg("robot", site_names=H2_AMP_FOOT_SITE_NAMES),
    },
  )
  cfg.rewards["feet_too_far"] = RewardTermCfg(
    func=amp_mdp.feet_too_far,
    weight=-0.10,
    params={
      "threshold": 0.23,
      "command_name": "twist",
      "lateral_command_threshold": 0.20,
      "asset_cfg": SceneEntityCfg("robot", site_names=H2_AMP_FOOT_SITE_NAMES),
    },
  )

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.rel_standing_envs = 0.15
  if play:
    # Playback should expose the full command envelope for checkpoint checks.
    twist_cmd.ranges.lin_vel_x = (-1.5, 3.0)
    twist_cmd.ranges.lin_vel_y = (-1.0, 1.0)
    twist_cmd.ranges.ang_vel_z = (-3.14 / 2, 3.14 / 2)
    cfg.curriculum = {}
  else:
    # Start from a smaller command envelope so loco-only learns posture and
    # tracking before seeing the full H2 range.  No recovery/delay curriculum.
    twist_cmd.ranges.lin_vel_x = (-0.6, 1.2)
    twist_cmd.ranges.lin_vel_y = (-0.4, 0.4)
    twist_cmd.ranges.ang_vel_z = (-0.8, 0.8)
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

  # Remove delay-only metric.
  del cfg.metrics["mean_delay_steps"]

  return cfg
