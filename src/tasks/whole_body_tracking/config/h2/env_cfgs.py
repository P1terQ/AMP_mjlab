"""Unitree H2 whole-body tracking environment configurations."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from src.assets.motions import DEFAULT_H2_WBT_MOTION_FILE
from src.assets.robots import H2_ACTION_SCALE, get_h2_robot_cfg


H2_WBT_BODY_NAMES: tuple[str, ...] = (
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_pitch_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_pitch_link",
  "torso_link",
  "head_yaw_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
)

H2_WBT_ANCHOR_BODY_NAME = "torso_link"

H2_WBT_END_EFFECTOR_BODY_NAMES: tuple[str, ...] = (
  "left_ankle_pitch_link",
  "right_ankle_pitch_link",
  "left_wrist_yaw_link",
  "right_wrist_yaw_link",
)

H2_WBT_FOOT_GEOM_NAMES = r"^(left|right)_foot[1-7]_collision$"


def h2_wbt_flat_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create Unitree H2 flat whole-body tracking configuration."""
  cfg = make_tracking_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 128
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 128
  cfg.sim.njmax = 640

  cfg.scene.entities = {"robot": get_h2_robot_cfg()}

  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (self_collision_cfg,)

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = H2_ACTION_SCALE

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.motion_file = str(DEFAULT_H2_WBT_MOTION_FILE)
  motion_cmd.anchor_body_name = H2_WBT_ANCHOR_BODY_NAME
  motion_cmd.body_names = H2_WBT_BODY_NAMES

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = H2_WBT_FOOT_GEOM_NAMES
  cfg.events["base_com"].params["asset_cfg"].body_names = (H2_WBT_ANCHOR_BODY_NAME,)

  cfg.terminations["ee_body_pos"].params["body_names"] = H2_WBT_END_EFFECTOR_BODY_NAMES

  cfg.viewer.body_name = H2_WBT_ANCHOR_BODY_NAME

  if not has_state_estimation:
    actor_terms = {
      key: term
      for key, term in cfg.observations["actor"].terms.items()
      if key not in ("motion_anchor_pos_b", "base_lin_vel")
    }
    cfg.observations["actor"] = ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
    )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)

    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.joint_position_range = (0.0, 0.0)
    motion_cmd.sampling_mode = "start"

  return cfg


def h2_wbt_flat_wo_state_estimation_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the H2 WBT actor-observation variant used for deployment."""
  return h2_wbt_flat_env_cfg(has_state_estimation=False, play=play)


def h2_wbt_short_motion_uniform_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create an H2 WBT config for short full-trajectory training."""
  cfg = h2_wbt_flat_env_cfg(has_state_estimation=has_state_estimation, play=play)
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.pose_range = {}
  motion_cmd.velocity_range = {}
  motion_cmd.joint_position_range = (0.0, 0.0)
  if not play:
    motion_cmd.sampling_mode = "uniform"
  return cfg


def h2_wbt_short_motion_uniform_wo_state_estimation_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the H2 uniform short-motion WBT actor-observation variant."""
  return h2_wbt_short_motion_uniform_env_cfg(
    has_state_estimation=False, play=play
  )
