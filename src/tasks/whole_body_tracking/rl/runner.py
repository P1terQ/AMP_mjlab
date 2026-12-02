"""Local runner adapter for whole-body tracking tasks.

AMP_mjlab vendors a local rsl_rl runner whose logging/checkpoint API differs
from the upstream mjlab tracking runner. This class keeps the WBT ONNX export
behavior while using the local checkpoint save/load path.
"""

import os
from typing import cast

import torch
import wandb
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.tasks.tracking.mdp import MotionCommand
from rsl_rl.runners import OnPolicyRunner
from torch import nn


class _OnnxMotionModel(nn.Module):
  """ONNX-exportable model that bundles policy and reference motion data."""

  def __init__(self, policy: nn.Module, motion, obs_normalizer: nn.Module | None):
    super().__init__()
    self.policy = policy
    self.obs_normalizer = obs_normalizer
    self.register_buffer("joint_pos", motion.joint_pos.to("cpu"))
    self.register_buffer("joint_vel", motion.joint_vel.to("cpu"))
    self.register_buffer("body_pos_w", motion.body_pos_w.to("cpu"))
    self.register_buffer("body_quat_w", motion.body_quat_w.to("cpu"))
    self.register_buffer("body_lin_vel_w", motion.body_lin_vel_w.to("cpu"))
    self.register_buffer("body_ang_vel_w", motion.body_ang_vel_w.to("cpu"))
    self.time_step_total: int = self.joint_pos.shape[0]  # type: ignore[index]

  def forward(self, obs: torch.Tensor, time_step: torch.Tensor):
    if self.obs_normalizer is not None:
      obs = self.obs_normalizer(obs)
    time_step_clamped = torch.clamp(
      time_step.long().squeeze(-1), max=self.time_step_total - 1
    )
    return (
      self.policy.act_inference(obs),
      self.joint_pos[time_step_clamped],  # type: ignore[index]
      self.joint_vel[time_step_clamped],  # type: ignore[index]
      self.body_pos_w[time_step_clamped],  # type: ignore[index]
      self.body_quat_w[time_step_clamped],  # type: ignore[index]
      self.body_lin_vel_w[time_step_clamped],  # type: ignore[index]
      self.body_ang_vel_w[time_step_clamped],  # type: ignore[index]
    )


def _onnx_export_kwargs_single_file() -> dict:
  try:
    import inspect

    params = inspect.signature(torch.onnx.export).parameters
  except (TypeError, ValueError):
    return {}

  if "external_data" in params:
    return {"external_data": False}
  if "use_external_data_format" in params:
    return {"use_external_data_format": False}
  return {}


def _inline_external_onnx_data(onnx_path: str) -> None:
  data_path = f"{onnx_path}.data"
  if not os.path.exists(data_path):
    return

  try:
    import onnx

    model = onnx.load(onnx_path, load_external_data=True)
    onnx.save_model(model, onnx_path, save_as_external_data=False)
    if os.path.exists(data_path):
      os.remove(data_path)
    print(f"[INFO]: Inlined external ONNX data into single file: {onnx_path}")
  except Exception as exc:
    print(f"[WARN]: Failed to inline ONNX external data for {onnx_path}: {exc}")


def _policy_num_actor_obs(policy: nn.Module) -> int:
  if hasattr(policy, "num_actor_obs"):
    return int(policy.num_actor_obs)
  return int(policy.actor[0].in_features)


class WholeBodyTrackingOnPolicyRunner(OnPolicyRunner):
  """On-policy runner with WBT motion-reference ONNX export."""

  env: RslRlVecEnvWrapper

  def export_policy_to_onnx(self, path: str, filename: str = "policy.onnx") -> None:
    os.makedirs(path, exist_ok=True)
    motion_cmd = cast(
      MotionCommand, self.env.unwrapped.command_manager.get_term("motion")
    )

    obs_normalizer = None
    if self.empirical_normalization:
      obs_normalizer = self.obs_normalizer
      obs_normalizer.to("cpu")
      obs_normalizer.eval()

    policy = self.alg.policy
    policy.to("cpu")
    policy.eval()
    model = _OnnxMotionModel(policy, motion_cmd.motion, obs_normalizer)
    model.to("cpu")
    model.eval()

    num_obs = _policy_num_actor_obs(policy)
    obs = torch.zeros(1, num_obs)
    time_step = torch.zeros(1, 1)
    onnx_path = os.path.join(path, filename)
    torch.onnx.export(
      model,
      (obs, time_step),
      onnx_path,
      export_params=True,
      opset_version=18,
      input_names=["obs", "time_step"],
      output_names=[
        "actions",
        "joint_pos",
        "joint_vel",
        "body_pos_w",
        "body_quat_w",
        "body_lin_vel_w",
        "body_ang_vel_w",
      ],
      dynamic_axes={},
      dynamo=False,
      **_onnx_export_kwargs_single_file(),
    )
    _inline_external_onnx_data(onnx_path)

    policy.to(self.device)
    if obs_normalizer is not None:
      obs_normalizer.to(self.device)

  def save(self, path: str, infos=None):
    super().save(path, infos)
    policy_dir = os.path.dirname(path)
    filename = "policy.onnx"
    onnx_path = os.path.join(policy_dir, filename)
    try:
      self.export_policy_to_onnx(policy_dir, filename)
      run_name: str = (
        wandb.run.name if self.logger_type == "wandb" and wandb.run else "local"
      )  # type: ignore[assignment]
      metadata = get_base_metadata(self.env.unwrapped, run_name)
      motion_cmd = cast(
        MotionCommand, self.env.unwrapped.command_manager.get_term("motion")
      )
      metadata.update(
        {
          "anchor_body_name": motion_cmd.cfg.anchor_body_name,
          "body_names": list(motion_cmd.cfg.body_names),
        }
      )
      attach_metadata_to_onnx(onnx_path, metadata)
      _inline_external_onnx_data(onnx_path)
      if self.logger_type == "wandb" and not self.disable_logs:
        wandb.save(onnx_path, base_path=policy_dir)
    except Exception as exc:
      print(f"[WARN] ONNX export failed (training continues): {exc}")
