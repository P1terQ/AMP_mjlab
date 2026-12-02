"""Unitree G1 Instinct-style whole-body shadowing task configuration."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.tasks.tracking import mdp as tracking_mdp
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from src.tasks.whole_body_shadowing import mdp as shadowing_mdp
from src.tasks.whole_body_tracking.config.g1.env_cfgs import (
  g1_wbt_flat_env_cfg,
  g1_wbt_short_motion_uniform_env_cfg,
)


SHADOWING_REF_HORIZON = 10


def _make_actor_observations(play: bool) -> ObservationGroupCfg:
  return ObservationGroupCfg(
    terms={
      "joint_pos_ref": ObservationTermCfg(
        func=shadowing_mdp.future_joint_pos_ref,
        params={"command_name": "motion", "horizon": SHADOWING_REF_HORIZON},
      ),
      "joint_vel_ref": ObservationTermCfg(
        func=shadowing_mdp.future_joint_vel_ref,
        params={"command_name": "motion", "horizon": SHADOWING_REF_HORIZON},
      ),
      "position_ref": ObservationTermCfg(
        func=shadowing_mdp.future_position_ref_b,
        params={"command_name": "motion", "horizon": SHADOWING_REF_HORIZON},
        noise=Unoise(n_min=-0.25, n_max=0.25),
      ),
      "rotation_ref": ObservationTermCfg(
        func=shadowing_mdp.future_rotation_ref_tan_norm,
        params={"command_name": "motion", "horizon": SHADOWING_REF_HORIZON},
        noise=Unoise(n_min=-0.05, n_max=0.05),
      ),
      "projected_gravity": ObservationTermCfg(
        func=envs_mdp.projected_gravity,
        noise=Unoise(n_min=-0.05, n_max=0.05),
      ),
      "base_ang_vel": ObservationTermCfg(
        func=envs_mdp.base_ang_vel,
        noise=Unoise(n_min=-0.2, n_max=0.2),
      ),
      "joint_pos": ObservationTermCfg(
        func=envs_mdp.joint_pos_rel,
        params={"biased": True},
        noise=Unoise(n_min=-0.01, n_max=0.01),
      ),
      "joint_vel": ObservationTermCfg(
        func=envs_mdp.joint_vel_rel,
        noise=Unoise(n_min=-0.5, n_max=0.5),
      ),
      "last_action": ObservationTermCfg(func=envs_mdp.last_action),
    },
    concatenate_terms=True,
    enable_corruption=not play,
  )


def _make_critic_observations() -> ObservationGroupCfg:
  return ObservationGroupCfg(
    terms={
      "joint_pos_ref": ObservationTermCfg(
        func=shadowing_mdp.future_joint_pos_ref,
        params={"command_name": "motion", "horizon": SHADOWING_REF_HORIZON},
      ),
      "joint_vel_ref": ObservationTermCfg(
        func=shadowing_mdp.future_joint_vel_ref,
        params={"command_name": "motion", "horizon": SHADOWING_REF_HORIZON},
      ),
      "position_ref": ObservationTermCfg(
        func=shadowing_mdp.future_position_ref_b,
        params={"command_name": "motion", "horizon": SHADOWING_REF_HORIZON},
      ),
      "rotation_ref": ObservationTermCfg(
        func=shadowing_mdp.future_rotation_ref_tan_norm,
        params={"command_name": "motion", "horizon": SHADOWING_REF_HORIZON},
      ),
      "body_pos": ObservationTermCfg(
        func=tracking_mdp.robot_body_pos_b,
        params={"command_name": "motion"},
      ),
      "body_ori": ObservationTermCfg(
        func=tracking_mdp.robot_body_ori_b,
        params={"command_name": "motion"},
      ),
      "base_lin_vel": ObservationTermCfg(
        func=envs_mdp.base_lin_vel,
      ),
      "base_ang_vel": ObservationTermCfg(
        func=envs_mdp.base_ang_vel,
      ),
      "joint_pos": ObservationTermCfg(func=envs_mdp.joint_pos_rel),
      "joint_vel": ObservationTermCfg(func=envs_mdp.joint_vel_rel),
      "last_action": ObservationTermCfg(func=envs_mdp.last_action),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )


def g1_wholebody_shadowing_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create a WBT-based task with InstinctMJ WholeBody-style actor observations."""
  cfg = g1_wbt_flat_env_cfg(has_state_estimation=True, play=play)
  cfg.observations["actor"] = _make_actor_observations(play=play)
  cfg.observations["critic"] = _make_critic_observations()
  return cfg


def g1_wholebody_shadowing_short_motion_uniform_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create a shadowing config for KungfuBot-style short full-trajectory training."""
  cfg = g1_wbt_short_motion_uniform_env_cfg(has_state_estimation=True, play=play)
  cfg.observations["actor"] = _make_actor_observations(play=play)
  cfg.observations["critic"] = _make_critic_observations()
  return cfg
