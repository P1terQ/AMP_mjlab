"""Convert PBHC/KungfuBot retargeted NPZ motions to MJLab tracking NPZ.

PBHC's BeyondMimic-style files contain 29DoF G1 joint positions plus root pose.
The old KungfuBot policy used a 23DoF G1 model, so this script selects the
matching 23 joints, replays the motion through the AMP_mjlab 23DoF MuJoCo model,
and writes the body FK/velocity arrays required by ``MotionCommand``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import tyro
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import mjlab
import src.tasks  # noqa: F401  # Registers local tasks.
from mjlab.scene import Scene
from mjlab.sim.sim import Simulation, SimulationCfg
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_conjugate,
  quat_mul,
  quat_slerp,
)


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "src/assets/motions/g1/kungfubot"
DEFAULT_TASK = "Unitree-G1-KungfuBot-Flat"


def _normalize_quat(quat: torch.Tensor) -> torch.Tensor:
  return quat / torch.clamp(torch.norm(quat, dim=-1, keepdim=True), min=1e-8)


def _ensure_wxyz(quat: torch.Tensor, quat_format: str) -> torch.Tensor:
  if quat_format == "xyzw":
    quat = quat[:, [3, 0, 1, 2]]
  elif quat_format != "wxyz":
    raise ValueError(f"Unsupported quaternion format: {quat_format}")
  return _normalize_quat(quat)


def _interpolate(
  root_pos: torch.Tensor,
  root_quat: torch.Tensor,
  joint_pos: torch.Tensor,
  input_fps: float,
  output_fps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  if root_pos.shape[0] < 2:
    raise ValueError("Motion must contain at least two frames")

  input_dt = 1.0 / input_fps
  output_dt = 1.0 / output_fps
  duration = (root_pos.shape[0] - 1) * input_dt
  times = torch.arange(0.0, duration + 0.5 * output_dt, output_dt, device=root_pos.device)
  times = torch.clamp(times, max=duration)
  phase = times / max(duration, 1e-8)
  frame_f = phase * (root_pos.shape[0] - 1)
  frame0 = torch.floor(frame_f).long()
  frame1 = torch.clamp(frame0 + 1, max=root_pos.shape[0] - 1)
  blend = frame_f - frame0

  root_pos_out = root_pos[frame0] * (1.0 - blend[:, None]) + root_pos[frame1] * blend[:, None]
  joint_pos_out = joint_pos[frame0] * (1.0 - blend[:, None]) + joint_pos[frame1] * blend[:, None]
  root_quat_out = torch.stack(
    [quat_slerp(root_quat[i0], root_quat[i1], float(t)) for i0, i1, t in zip(frame0, frame1, blend, strict=False)],
    dim=0,
  )
  return root_pos_out, _normalize_quat(root_quat_out), joint_pos_out


def _finite_difference(tensor: torch.Tensor, dt: float) -> torch.Tensor:
  return torch.gradient(tensor, spacing=dt, dim=0)[0]


def _so3_derivative(quat: torch.Tensor, dt: float) -> torch.Tensor:
  if quat.shape[0] < 3:
    q_rel = quat_mul(quat[1:], quat_conjugate(quat[:-1]))
    omega = axis_angle_from_quat(q_rel) / dt
    return torch.cat([omega[:1], omega], dim=0)
  q_rel = quat_mul(quat[2:], quat_conjugate(quat[:-2]))
  omega = axis_angle_from_quat(q_rel) / (2.0 * dt)
  return torch.cat([omega[:1], omega, omega[-1:]], dim=0)


def _source_joint_indexes(source_joint_names: list[str], target_joint_names: tuple[str, ...]) -> list[int]:
  missing = [name for name in target_joint_names if name not in source_joint_names]
  if missing:
    raise ValueError(f"Source motion is missing target joints: {missing}")
  return [source_joint_names.index(name) for name in target_joint_names]


def _output_name_for(input_path: Path, suffix: str) -> str:
  stem = input_path.stem
  if stem.endswith(suffix):
    return f"{stem}.npz"
  return f"{stem}{suffix}.npz"


def _write_frame(robot: Any, root_pos: torch.Tensor, root_quat: torch.Tensor, root_lin_vel: torch.Tensor, root_ang_vel: torch.Tensor, joint_pos: torch.Tensor, joint_vel: torch.Tensor) -> None:
  root_state = robot.data.default_root_state.clone()
  root_state[:, 0:3] = root_pos[None, :]
  root_state[:, 3:7] = root_quat[None, :]
  root_state[:, 7:10] = root_lin_vel[None, :]
  root_state[:, 10:13] = root_ang_vel[None, :]
  robot.write_root_state_to_sim(root_state)
  robot.write_joint_state_to_sim(joint_pos[None, :], joint_vel[None, :])


def convert_file(
  input_path: Path,
  output_path: Path,
  task: str,
  output_fps: float,
  quat_format: str,
  device: str,
  root_height_offset: float,
) -> None:
  data = np.load(input_path, allow_pickle=True)
  required = ("joint_names", "joint_pos", "base_pos_w", "base_quat_w")
  missing = [key for key in required if key not in data]
  if missing:
    raise KeyError(f"{input_path} is missing keys: {missing}")

  input_fps = float(np.asarray(data["framerate"]).reshape(-1)[0]) if "framerate" in data else 30.0
  source_joint_names = [str(name) for name in data["joint_names"].tolist()]

  env_cfg = load_env_cfg(task, play=True)
  env_cfg.scene.num_envs = 1
  scene = Scene(env_cfg.scene, device=device)
  model = scene.compile()

  sim_cfg = SimulationCfg()
  sim_cfg.mujoco.timestep = 1.0 / output_fps
  sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  robot = scene["robot"]
  scene.reset()

  target_joint_names = tuple(robot.joint_names)
  source_indexes = _source_joint_indexes(source_joint_names, target_joint_names)

  root_pos = torch.as_tensor(data["base_pos_w"], dtype=torch.float32, device=device)
  root_pos[:, 2] += float(root_height_offset)
  root_quat = _ensure_wxyz(
    torch.as_tensor(data["base_quat_w"], dtype=torch.float32, device=device),
    quat_format=quat_format,
  )
  joint_pos = torch.as_tensor(data["joint_pos"], dtype=torch.float32, device=device)[:, source_indexes]

  root_pos, root_quat, joint_pos = _interpolate(
    root_pos=root_pos,
    root_quat=root_quat,
    joint_pos=joint_pos,
    input_fps=input_fps,
    output_fps=output_fps,
  )
  dt = 1.0 / output_fps
  root_lin_vel = _finite_difference(root_pos, dt)
  root_ang_vel = _so3_derivative(root_quat, dt)
  joint_vel = _finite_difference(joint_pos, dt)

  log: dict[str, Any] = {
    "fps": np.asarray([output_fps], dtype=np.float32),
    "joint_pos": [],
    "joint_vel": [],
    "body_pos_w": [],
    "body_quat_w": [],
    "body_lin_vel_w": [],
    "body_ang_vel_w": [],
    "source_file": np.asarray(str(input_path)),
    "source_fps": np.asarray([input_fps], dtype=np.float32),
    "joint_names": np.asarray(target_joint_names),
    "body_names": np.asarray(robot.body_names),
  }

  for frame in tqdm(range(root_pos.shape[0]), desc=input_path.name, unit="frame"):
    _write_frame(
      robot=robot,
      root_pos=root_pos[frame],
      root_quat=root_quat[frame],
      root_lin_vel=root_lin_vel[frame],
      root_ang_vel=root_ang_vel[frame],
      joint_pos=joint_pos[frame],
      joint_vel=joint_vel[frame],
    )
    sim.forward()
    scene.update(sim.mj_model.opt.timestep)

    log["joint_pos"].append(robot.data.joint_pos[0].detach().cpu().numpy().copy())
    log["joint_vel"].append(robot.data.joint_vel[0].detach().cpu().numpy().copy())
    log["body_pos_w"].append(robot.data.body_link_pos_w[0].detach().cpu().numpy().copy())
    log["body_quat_w"].append(robot.data.body_link_quat_w[0].detach().cpu().numpy().copy())
    log["body_lin_vel_w"].append(robot.data.body_link_lin_vel_w[0].detach().cpu().numpy().copy())
    log["body_ang_vel_w"].append(robot.data.body_link_ang_vel_w[0].detach().cpu().numpy().copy())

  for key in (
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
  ):
    log[key] = np.stack(log[key], axis=0)

  output_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(output_path, **log)
  print(
    f"[INFO] Saved {output_path} "
    f"frames={root_pos.shape[0]} fps={output_fps:g} joints={len(target_joint_names)} bodies={len(robot.body_names)}"
  )

  if hasattr(sim, "close"):
    sim.close()


def main(
  input_file: str | None = None,
  input_dir: str | None = None,
  output_dir: str = str(DEFAULT_OUTPUT_DIR),
  output_fps: float = 50.0,
  task: str = DEFAULT_TASK,
  device: str = "cpu",
  quat_format: str = "xyzw",
  output_suffix: str = "_23dof",
  root_height_offset: float = 0.0,
  overwrite: bool = False,
) -> None:
  """Convert one PBHC/KungfuBot npz file or all npz files in a directory."""
  if input_file is not None:
    input_paths = [Path(input_file).expanduser().resolve()]
  else:
    if input_dir is None:
      raise ValueError("Provide either input_file or input_dir.")
    input_root = Path(input_dir).expanduser().resolve()
    input_paths = sorted(input_root.glob("*.npz"))
    if not input_paths:
      raise FileNotFoundError(f"No .npz files found in {input_root}")

  output_root = Path(output_dir).expanduser().resolve()
  for path in input_paths:
    output_path = output_root / _output_name_for(path, output_suffix)
    if output_path.exists() and not overwrite:
      print(f"[SKIP] Existing output: {output_path}")
      continue
    convert_file(
      input_path=path,
      output_path=output_path,
      task=task,
      output_fps=output_fps,
      quat_format=quat_format,
      device=device,
      root_height_offset=root_height_offset,
    )


if __name__ == "__main__":
  tyro.cli(main, config=mjlab.TYRO_FLAGS)
