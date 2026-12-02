"""Unitree H2 constants."""

from dataclasses import replace
from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg
from src import SRC_PATH
from src.assets.utils import update_assets

##
# MJCF and assets.
##

H2_XML: Path = (
  SRC_PATH / "assets" / "robots" / "unitree_h2" / "xmls" / "h2.xml"
)
assert H2_XML.exists()


def get_assets(meshdir: str) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  update_assets(assets, H2_XML.parent / "assets", meshdir)
  return assets


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(H2_XML))
  spec.assets = get_assets(spec.meshdir)
  return spec


##
# Actuator config.
##

# Stiffness and damping follow the H2 IsaacLab/GR00T setup. Effort limits follow
# the Unitree ROS H2 URDF used for deployment-facing model descriptions.
ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.00425

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10Hz
DAMPING_RATIO = 2.0

STIFFNESS_5020 = ARMATURE_5020 * NATURAL_FREQ**2
STIFFNESS_7520_14 = ARMATURE_7520_14 * NATURAL_FREQ**2
STIFFNESS_7520_22 = ARMATURE_7520_22 * NATURAL_FREQ**2
STIFFNESS_4010 = ARMATURE_4010 * NATURAL_FREQ**2

DAMPING_5020 = 2.0 * DAMPING_RATIO * ARMATURE_5020 * NATURAL_FREQ
DAMPING_7520_14 = 2.0 * DAMPING_RATIO * ARMATURE_7520_14 * NATURAL_FREQ
DAMPING_7520_22 = 2.0 * DAMPING_RATIO * ARMATURE_7520_22 * NATURAL_FREQ
DAMPING_4010 = 2.0 * DAMPING_RATIO * ARMATURE_4010 * NATURAL_FREQ

H2_ACTUATOR_HIP_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_yaw_joint",),
  stiffness=STIFFNESS_7520_14,
  damping=DAMPING_7520_14,
  effort_limit=360.0,
  armature=ARMATURE_7520_14,
)

H2_ACTUATOR_LEG_7520_22 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_hip_pitch_joint", ".*_hip_roll_joint", ".*_knee_joint"),
  stiffness=STIFFNESS_7520_22,
  damping=DAMPING_7520_22,
  effort_limit=360.0,
  armature=ARMATURE_7520_22,
)

H2_ACTUATOR_ANKLE_ROLL = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ankle_roll_joint",),
  stiffness=STIFFNESS_5020 * 2,
  damping=DAMPING_5020 * 2,
  effort_limit=19.0,
  armature=ARMATURE_5020 * 2,
)

H2_ACTUATOR_ANKLE_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_ankle_pitch_joint",),
  stiffness=STIFFNESS_5020 * 2,
  damping=DAMPING_5020 * 2,
  effort_limit=66.88,
  armature=ARMATURE_5020 * 2,
)

H2_ACTUATOR_WAIST = BuiltinPositionActuatorCfg(
  target_names_expr=("waist_pitch_joint", "waist_roll_joint"),
  stiffness=STIFFNESS_5020 * 2,
  damping=DAMPING_5020 * 2,
  effort_limit=180.0,
  armature=ARMATURE_5020 * 2,
)

H2_ACTUATOR_WAIST_YAW = BuiltinPositionActuatorCfg(
  target_names_expr=("waist_yaw_joint",),
  stiffness=STIFFNESS_7520_14,
  damping=DAMPING_7520_14,
  effort_limit=120.0,
  armature=ARMATURE_7520_14,
)

H2_ACTUATOR_HEAD = BuiltinPositionActuatorCfg(
  target_names_expr=("head_pitch_joint", "head_yaw_joint"),
  stiffness=STIFFNESS_5020 * 2,
  damping=DAMPING_5020 * 2,
  effort_limit=50.0,
  armature=ARMATURE_5020 * 2,
)

H2_ACTUATOR_SHOULDER_PITCH = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_shoulder_pitch_joint",),
  stiffness=STIFFNESS_5020,
  damping=DAMPING_5020,
  effort_limit=130.0,
  armature=ARMATURE_5020,
)

H2_ACTUATOR_ARM_5020 = BuiltinPositionActuatorCfg(
  target_names_expr=(
    ".*_shoulder_roll_joint",
    ".*_shoulder_yaw_joint",
    ".*_elbow_joint",
    ".*_wrist_roll_joint",
  ),
  stiffness=STIFFNESS_5020,
  damping=DAMPING_5020,
  effort_limit=60.0,
  armature=ARMATURE_5020,
)

H2_ACTUATOR_WRIST_4010 = BuiltinPositionActuatorCfg(
  target_names_expr=(".*_wrist_pitch_joint", ".*_wrist_yaw_joint"),
  stiffness=STIFFNESS_4010,
  damping=DAMPING_4010,
  effort_limit=10.0,
  armature=ARMATURE_4010,
)

##
# Keyframe config.
##

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 1.04),
  joint_pos={
    ".*_hip_pitch_joint": -0.1,
    ".*_knee_joint": 0.3,
    ".*_ankle_pitch_joint": -0.2,
    ".*_shoulder_pitch_joint": 0.35,
    ".*_elbow_joint": 0.87,
    "left_shoulder_roll_joint": 0.18,
    "right_shoulder_roll_joint": -0.18,
  },
  joint_vel={".*": 0.0},
)

KNEES_BENT_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 1.04),
  joint_pos={
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
    ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

H2_FOOT_COLLISION_GEOM_EXPR = r"^(left|right)_foot[1-7]_collision$"

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  condim={H2_FOOT_COLLISION_GEOM_EXPR: 3, ".*_collision": 1},
  priority={H2_FOOT_COLLISION_GEOM_EXPR: 1},
  friction={H2_FOOT_COLLISION_GEOM_EXPR: (0.6,)},
)

FULL_COLLISION_WITHOUT_SELF = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=0,
  conaffinity=1,
  condim={H2_FOOT_COLLISION_GEOM_EXPR: 3, ".*_collision": 1},
  priority={H2_FOOT_COLLISION_GEOM_EXPR: 1},
  friction={H2_FOOT_COLLISION_GEOM_EXPR: (0.6,)},
)

FEET_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(H2_FOOT_COLLISION_GEOM_EXPR,),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.6,),
)

##
# Final config.
##

H2_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    H2_ACTUATOR_HIP_YAW,
    H2_ACTUATOR_LEG_7520_22,
    H2_ACTUATOR_ANKLE_ROLL,
    H2_ACTUATOR_ANKLE_PITCH,
    H2_ACTUATOR_WAIST,
    H2_ACTUATOR_WAIST_YAW,
    H2_ACTUATOR_HEAD,
    H2_ACTUATOR_SHOULDER_PITCH,
    H2_ACTUATOR_ARM_5020,
    H2_ACTUATOR_WRIST_4010,
  ),
  soft_joint_pos_limit_factor=0.9,
)


def get_h2_robot_cfg(
  action_delay_range: tuple[int, int] | None = None,
  action_delay_hold_prob: float = 0.0,
  action_delay_update_period: int = 0,
) -> EntityCfg:
  """Get a fresh H2 robot configuration instance."""
  articulation = H2_ARTICULATION
  if action_delay_range is not None:
    delay_min_lag, delay_max_lag = action_delay_range
    actuators = tuple(
      replace(
        a,
        delay_min_lag=delay_min_lag,
        delay_max_lag=delay_max_lag,
        delay_hold_prob=action_delay_hold_prob,
        delay_update_period=action_delay_update_period,
      )
      for a in H2_ARTICULATION.actuators
    )
    articulation = replace(H2_ARTICULATION, actuators=actuators)

  return EntityCfg(
    init_state=KNEES_BENT_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=articulation,
  )


H2_ACTION_SCALE: dict[str, float] = {}
for a in H2_ARTICULATION.actuators:
  assert isinstance(a, BuiltinPositionActuatorCfg)
  e = a.effort_limit
  s = a.stiffness
  names = a.target_names_expr
  assert e is not None
  for n in names:
    H2_ACTION_SCALE[n] = 0.25 * e / s


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_h2_robot_cfg())

  viewer.launch(robot.spec.compile())
