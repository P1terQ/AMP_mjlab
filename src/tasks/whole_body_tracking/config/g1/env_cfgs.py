"""Unitree G1 whole-body tracking environment configurations.

This task keeps the AMP_mjlab code path native to MJLab while matching the
IsaacLab Whole Body Tracking / BeyondMimic G1 task interface closely.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

from src.assets.motions import DEFAULT_G1_WBT_MOTION_FILE
from src.assets.robots import G1_ACTION_SCALE, get_g1_robot_cfg


G1_WBT_BODY_NAMES: tuple[str, ...] = (
  "pelvis",
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "torso_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
)

G1_WBT_ANCHOR_BODY_NAME = "torso_link"

G1_WBT_END_EFFECTOR_BODY_NAMES: tuple[str, ...] = (
  "left_ankle_roll_link",
  "right_ankle_roll_link",
  "left_wrist_yaw_link",
  "right_wrist_yaw_link",
)

G1_WBT_FOOT_GEOM_NAMES = r"^(left|right)_foot[1-7]_collision$"


def g1_wbt_flat_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 flat whole-body tracking configuration."""
  cfg = make_tracking_env_cfg()

  # Dynamic whole-body clips can create more self/ground contact candidates than
  # the upstream default tracking buffer allows.
  cfg.sim.mujoco.ccd_iterations = 128
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.sim.nconmax = 70

  cfg.scene.entities = {"robot": get_g1_robot_cfg()}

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
  joint_pos_action.scale = G1_ACTION_SCALE

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.motion_file = str(DEFAULT_G1_WBT_MOTION_FILE)
  motion_cmd.anchor_body_name = G1_WBT_ANCHOR_BODY_NAME
  motion_cmd.body_names = G1_WBT_BODY_NAMES

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = G1_WBT_FOOT_GEOM_NAMES
  cfg.events["base_com"].params["asset_cfg"].body_names = (G1_WBT_ANCHOR_BODY_NAME,)

  cfg.terminations["ee_body_pos"].params["body_names"] = G1_WBT_END_EFFECTOR_BODY_NAMES

  cfg.viewer.body_name = G1_WBT_ANCHOR_BODY_NAME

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

    # Deterministic visual playback starts from the first reference frame.
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.joint_position_range = (0.0, 0.0)
    motion_cmd.sampling_mode = "start"

  return cfg


def g1_wbt_flat_wo_state_estimation_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the WBT actor-observation variant used for real deployment."""
  return g1_wbt_flat_env_cfg(has_state_estimation=False, play=play)


def g1_wbt_short_motion_uniform_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create a WBT config for short full-trajectory training.

  This follows the KungfuBot-style single-motion setup more closely than the
  default WBT config: sample exact reference states uniformly across the clip,
  but do not use adaptive sampling or reset-time perturbations.  In play mode
  it still starts from frame 0 for deterministic visualization/deployment.
  """
  cfg = g1_wbt_flat_env_cfg(has_state_estimation=has_state_estimation, play=play)
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.pose_range = {}
  motion_cmd.velocity_range = {}
  motion_cmd.joint_position_range = (0.0, 0.0)
  if not play:
    motion_cmd.sampling_mode = "uniform"
  return cfg


def g1_wbt_short_motion_uniform_wo_state_estimation_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the uniform short-motion WBT actor-observation variant."""
  return g1_wbt_short_motion_uniform_env_cfg(has_state_estimation=False, play=play)


def g1_wbt_short_motion_uniform_perturb_wo_state_estimation_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the uniform short-motion WBT variant with conservative reset noise."""
  cfg = g1_wbt_short_motion_uniform_env_cfg(has_state_estimation=False, play=play)
  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  if not play:
    motion_cmd.pose_range = {
      "x": (-0.02, 0.02),
      "y": (-0.02, 0.02),
      "z": (-0.005, 0.005),
      "roll": (-0.03, 0.03),
      "pitch": (-0.03, 0.03),
      "yaw": (-0.05, 0.05),
    }
    motion_cmd.velocity_range = {
      "x": (-0.05, 0.05),
      "y": (-0.05, 0.05),
      "z": (-0.02, 0.02),
      "roll": (-0.05, 0.05),
      "pitch": (-0.05, 0.05),
      "yaw": (-0.1, 0.1),
    }
    motion_cmd.joint_position_range = (-0.03, 0.03)
  return cfg
