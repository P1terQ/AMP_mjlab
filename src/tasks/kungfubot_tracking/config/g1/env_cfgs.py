"""Unitree G1 PBHC/KungfuBot tracking environment configuration."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking import mdp as tracking_mdp
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from src.assets.motions import DEFAULT_G1_KUNGFUBOT_MOTION_FILE
from src.assets.robots import G1_23DOF_ACTION_SCALE, get_g1_23dof_robot_cfg
from src.tasks.kungfubot_tracking import mdp as kungfu_mdp


G1_KUNGFUBOT_BODY_NAMES: tuple[str, ...] = (
  "pelvis",
  "left_hip_pitch_link",
  "left_hip_roll_link",
  "left_hip_yaw_link",
  "left_knee_link",
  "left_ankle_pitch_link",
  "left_ankle_roll_link",
  "right_hip_pitch_link",
  "right_hip_roll_link",
  "right_hip_yaw_link",
  "right_knee_link",
  "right_ankle_pitch_link",
  "right_ankle_roll_link",
  "torso_link",
  "left_shoulder_pitch_link",
  "left_shoulder_roll_link",
  "left_shoulder_yaw_link",
  "left_elbow_link",
  "left_wrist_roll_rubber_hand",
  "right_shoulder_pitch_link",
  "right_shoulder_roll_link",
  "right_shoulder_yaw_link",
  "right_elbow_link",
  "right_wrist_roll_rubber_hand",
)

G1_KUNGFUBOT_ANCHOR_BODY_NAME = "pelvis"

G1_KUNGFUBOT_LOWER_BODY_NAMES: tuple[str, ...] = (
  "pelvis",
  "left_hip_pitch_link",
  "left_hip_roll_link",
  "left_hip_yaw_link",
  "left_knee_link",
  "left_ankle_pitch_link",
  "left_ankle_roll_link",
  "right_hip_pitch_link",
  "right_hip_roll_link",
  "right_hip_yaw_link",
  "right_knee_link",
  "right_ankle_pitch_link",
  "right_ankle_roll_link",
)

G1_KUNGFUBOT_UPPER_BODY_NAMES: tuple[str, ...] = (
  "torso_link",
  "left_shoulder_pitch_link",
  "left_shoulder_roll_link",
  "left_shoulder_yaw_link",
  "left_elbow_link",
  "left_wrist_roll_rubber_hand",
  "right_shoulder_pitch_link",
  "right_shoulder_roll_link",
  "right_shoulder_yaw_link",
  "right_elbow_link",
  "right_wrist_roll_rubber_hand",
)

G1_KUNGFUBOT_FEET_BODY_NAMES: tuple[str, ...] = (
  "left_ankle_roll_link",
  "right_ankle_roll_link",
)

G1_KUNGFUBOT_VR_3POINT_BODY_NAMES: tuple[str, ...] = (
  "torso_link",
  "left_wrist_roll_rubber_hand",
  "right_wrist_roll_rubber_hand",
)

G1_KUNGFUBOT_END_EFFECTOR_BODY_NAMES: tuple[str, ...] = (
  "left_ankle_roll_link",
  "right_ankle_roll_link",
  "left_wrist_roll_rubber_hand",
  "right_wrist_roll_rubber_hand",
)

G1_KUNGFUBOT_FOOT_GEOM_NAMES = r"^(left|right)_foot[1-7]_collision$"

G1_KUNGFUBOT_FOOT_SITE_NAMES: tuple[str, ...] = (
  "left_foot",
  "right_foot",
)


def _make_actor_observations(play: bool) -> ObservationGroupCfg:
  return ObservationGroupCfg(
    terms={
      "base_ang_vel": ObservationTermCfg(
        func=envs_mdp.base_ang_vel,
        noise=Unoise(n_min=-0.2, n_max=0.2),
        scale=0.25,
      ),
      "projected_gravity": ObservationTermCfg(
        func=envs_mdp.projected_gravity,
        noise=Unoise(n_min=-0.05, n_max=0.05),
      ),
      "joint_pos": ObservationTermCfg(
        func=envs_mdp.joint_pos_rel,
        params={"biased": True},
        noise=Unoise(n_min=-0.01, n_max=0.01),
      ),
      "joint_vel": ObservationTermCfg(
        func=envs_mdp.joint_vel_rel,
        noise=Unoise(n_min=-0.5, n_max=0.5),
        scale=0.05,
      ),
      "actions": ObservationTermCfg(func=envs_mdp.last_action),
      "ref_motion_phase": ObservationTermCfg(
        func=kungfu_mdp.ref_motion_phase,
        params={"command_name": "motion"},
      ),
    },
    concatenate_terms=True,
    enable_corruption=not play,
    history_length=4,
    history_ordering="time",
  )


def _make_critic_observations() -> ObservationGroupCfg:
  return ObservationGroupCfg(
    terms={
      "base_lin_vel": ObservationTermCfg(
        func=envs_mdp.base_lin_vel,
        scale=2.0,
      ),
      "base_ang_vel": ObservationTermCfg(
        func=envs_mdp.base_ang_vel,
        scale=0.25,
      ),
      "projected_gravity": ObservationTermCfg(func=envs_mdp.projected_gravity),
      "joint_pos": ObservationTermCfg(func=envs_mdp.joint_pos_rel),
      "joint_vel": ObservationTermCfg(
        func=envs_mdp.joint_vel_rel,
        scale=0.05,
      ),
      "actions": ObservationTermCfg(func=envs_mdp.last_action),
      "ref_motion_phase": ObservationTermCfg(
        func=kungfu_mdp.ref_motion_phase,
        params={"command_name": "motion"},
      ),
      "dif_local_rigid_body_pos": ObservationTermCfg(
        func=kungfu_mdp.dif_local_rigid_body_pos,
        params={"command_name": "motion"},
      ),
      "local_ref_rigid_body_pos": ObservationTermCfg(
        func=kungfu_mdp.local_ref_rigid_body_pos,
        params={"command_name": "motion"},
      ),
      "motion_command": ObservationTermCfg(
        func=tracking_mdp.generated_commands,
        params={"command_name": "motion"},
      ),
      "robot_body_pos": ObservationTermCfg(
        func=tracking_mdp.robot_body_pos_b,
        params={"command_name": "motion"},
      ),
      "robot_body_ori": ObservationTermCfg(
        func=tracking_mdp.robot_body_ori_b,
        params={"command_name": "motion"},
      ),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )


def g1_kungfubot_tracking_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the PBHC/KungfuBot-style 23DoF tracking task."""
  cfg = make_tracking_env_cfg()

  cfg.scene.entities = {"robot": get_g1_23dof_robot_cfg()}

  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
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
  cfg.scene.sensors = (feet_ground_cfg, self_collision_cfg)

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = G1_23DOF_ACTION_SCALE

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.motion_file = str(DEFAULT_G1_KUNGFUBOT_MOTION_FILE)
  motion_cmd.anchor_body_name = G1_KUNGFUBOT_ANCHOR_BODY_NAME
  motion_cmd.body_names = G1_KUNGFUBOT_BODY_NAMES
  motion_cmd.pose_range = {}
  motion_cmd.velocity_range = {}
  motion_cmd.joint_position_range = (0.0, 0.0)
  motion_cmd.sampling_mode = "uniform"
  motion_cmd.viz.mode = "ghost"

  cfg.observations["actor"] = _make_actor_observations(play=play)
  cfg.observations["critic"] = _make_critic_observations()

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = G1_KUNGFUBOT_FOOT_GEOM_NAMES
  cfg.events["base_com"].params["asset_cfg"].body_names = (G1_KUNGFUBOT_ANCHOR_BODY_NAME,)

  cfg.rewards["motion_global_root_pos"].weight = 0.5
  cfg.rewards["motion_global_root_pos"].params["std"] = 0.3
  cfg.rewards["motion_global_root_ori"].weight = 0.5
  cfg.rewards["motion_global_root_ori"].params["std"] = 0.4

  cfg.rewards["motion_body_pos"].weight = 0.0
  cfg.rewards["motion_body_ori"].weight = 0.0
  cfg.rewards["motion_body_lin_vel"].weight = 0.5
  cfg.rewards["motion_body_lin_vel"].params["std"] = 1.0
  cfg.rewards["motion_body_ang_vel"].weight = 0.5
  cfg.rewards["motion_body_ang_vel"].params["std"] = 3.14
  cfg.rewards["action_rate_l2"].weight = -0.5
  cfg.rewards["self_collisions"].weight = -30.0

  cfg.rewards["motion_body_pos_lower"] = RewardTermCfg(
    func=tracking_mdp.motion_relative_body_position_error_exp,
    weight=1.0,
    params={
      "command_name": "motion",
      "std": 0.12,
      "body_names": G1_KUNGFUBOT_LOWER_BODY_NAMES,
    },
  )
  cfg.rewards["motion_body_pos_upper"] = RewardTermCfg(
    func=tracking_mdp.motion_relative_body_position_error_exp,
    weight=1.0,
    params={
      "command_name": "motion",
      "std": 0.12,
      "body_names": G1_KUNGFUBOT_UPPER_BODY_NAMES,
    },
  )
  cfg.rewards["motion_body_pos_feet"] = RewardTermCfg(
    func=tracking_mdp.motion_relative_body_position_error_exp,
    weight=1.5,
    params={
      "command_name": "motion",
      "std": 0.08,
      "body_names": G1_KUNGFUBOT_FEET_BODY_NAMES,
    },
  )
  cfg.rewards["motion_vr_3point"] = RewardTermCfg(
    func=kungfu_mdp.motion_global_body_position_error_exp,
    weight=1.6,
    params={
      "command_name": "motion",
      "std": 0.12,
      "body_names": G1_KUNGFUBOT_VR_3POINT_BODY_NAMES,
    },
  )
  cfg.rewards["motion_body_ori_pb"] = RewardTermCfg(
    func=tracking_mdp.motion_relative_body_orientation_error_exp,
    weight=0.5,
    params={"command_name": "motion", "std": 0.4},
  )
  cfg.rewards["motion_joint_pos"] = RewardTermCfg(
    func=kungfu_mdp.motion_joint_position_error_exp,
    weight=1.0,
    params={"command_name": "motion", "std": 1.0},
  )
  cfg.rewards["motion_joint_vel"] = RewardTermCfg(
    func=kungfu_mdp.motion_joint_velocity_error_exp,
    weight=1.0,
    params={"command_name": "motion", "std": 30.0},
  )
  cfg.rewards["motion_max_joint_pos"] = RewardTermCfg(
    func=kungfu_mdp.motion_max_joint_position_error_exp,
    weight=1.0,
    params={"command_name": "motion", "std": 1.0},
  )
  cfg.rewards["foot_slip"] = RewardTermCfg(
    func=kungfu_mdp.feet_slip,
    weight=-1.0,
    params={
      "sensor_name": "feet_ground_contact",
      "asset_cfg": SceneEntityCfg(
        "robot",
        site_names=G1_KUNGFUBOT_FOOT_SITE_NAMES,
      ),
    },
  )
  cfg.rewards["soft_landing"] = RewardTermCfg(
    func=kungfu_mdp.soft_landing,
    weight=-0.01,
    params={"sensor_name": "feet_ground_contact"},
  )

  cfg.terminations["anchor_pos"].params["threshold"] = 0.5
  cfg.terminations["anchor_ori"].params["threshold"] = 1.2
  cfg.terminations["ee_body_pos"].params["threshold"] = 0.5
  cfg.terminations["ee_body_pos"].params["body_names"] = G1_KUNGFUBOT_END_EFFECTOR_BODY_NAMES

  cfg.viewer.body_name = G1_KUNGFUBOT_ANCHOR_BODY_NAME
  cfg.viewer.distance = 3.2
  cfg.episode_length_s = 10.0

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    motion_cmd.sampling_mode = "start"

  return cfg
