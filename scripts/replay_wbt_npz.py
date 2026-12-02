"""Replay a WBT NPZ motion directly in MuJoCo.

This is different from ``scripts/play.py --agent zero``: it writes the
reference root and joint state into MuJoCo frame by frame, so it is the right
tool for checking whether a motion file is in MJLab-native joint/body order.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer as mj_viewer
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import src.tasks  # noqa: F401  # Registers local tasks.
from mjlab.scene import Scene
from mjlab.sim.sim import Simulation, SimulationCfg
from mjlab.tasks.registry import load_env_cfg
from src.assets.motions import DEFAULT_G1_WBT_MOTION_FILE


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--task",
    default="Unitree-G1-WBT-Flat-Wo-State-Estimation",
    help="MJLab task id used to build the G1 scene.",
  )
  parser.add_argument(
    "--motion-file",
    default=str(DEFAULT_G1_WBT_MOTION_FILE),
    help="WBT NPZ motion file to replay.",
  )
  parser.add_argument("--device", default="cpu", help="Simulation device.")
  parser.add_argument("--start", type=int, default=0, help="First frame to replay.")
  parser.add_argument(
    "--end",
    type=int,
    default=None,
    help="Exclusive end frame. Defaults to the last frame.",
  )
  parser.add_argument("--loop", action="store_true", help="Loop playback.")
  parser.add_argument(
    "--realtime-scale",
    type=float,
    default=1.0,
    help="1.0 is realtime, 0.5 is half speed, 2.0 is double speed.",
  )
  parser.add_argument(
    "--print-every",
    type=int,
    default=50,
    help="Print every N frames. Use 0 to disable.",
  )
  parser.add_argument(
    "--check-only",
    action="store_true",
    help="Do not open a viewer; verify MuJoCo FK matches body_pos_w.",
  )
  parser.add_argument(
    "--check-frames",
    type=int,
    default=8,
    help="Number of frames sampled by --check-only.",
  )
  parser.add_argument(
    "--tolerance",
    type=float,
    default=1e-5,
    help="Max body position error allowed by --check-only.",
  )
  return parser.parse_args()


def load_motion(path: Path) -> dict[str, np.ndarray]:
  data = np.load(path)
  required_keys = (
    "fps",
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
  )
  missing = [key for key in required_keys if key not in data]
  if missing:
    raise KeyError(f"Motion file is missing keys: {missing}")
  return {key: data[key] for key in required_keys}


def write_frame(robot, motion: dict[str, np.ndarray], frame: int) -> None:
  device = robot.data.default_root_state.device
  root_state = robot.data.default_root_state.clone()
  root_state[:, 0:3] = torch.as_tensor(
    motion["body_pos_w"][frame : frame + 1, 0], dtype=torch.float32, device=device
  )
  root_state[:, 3:7] = torch.as_tensor(
    motion["body_quat_w"][frame : frame + 1, 0], dtype=torch.float32, device=device
  )
  root_state[:, 7:10] = torch.as_tensor(
    motion["body_lin_vel_w"][frame : frame + 1, 0],
    dtype=torch.float32,
    device=device,
  )
  root_state[:, 10:13] = torch.as_tensor(
    motion["body_ang_vel_w"][frame : frame + 1, 0],
    dtype=torch.float32,
    device=device,
  )
  robot.write_root_state_to_sim(root_state)
  robot.write_joint_state_to_sim(
    torch.as_tensor(
      motion["joint_pos"][frame : frame + 1], dtype=torch.float32, device=device
    ),
    torch.as_tensor(
      motion["joint_vel"][frame : frame + 1], dtype=torch.float32, device=device
    ),
  )


def validate_shapes(robot, motion: dict[str, np.ndarray]) -> None:
  num_joints = len(robot.joint_names)
  num_bodies = len(robot.body_names)
  if motion["joint_pos"].shape[1] != num_joints:
    raise ValueError(
      f"joint_pos has {motion['joint_pos'].shape[1]} joints, "
      f"but robot has {num_joints}. This motion is not in this robot order."
    )
  if motion["body_pos_w"].shape[1] != num_bodies:
    raise ValueError(
      f"body_pos_w has {motion['body_pos_w'].shape[1]} bodies, "
      f"but robot has {num_bodies}. This motion is not in this robot order."
    )


def sync_viewer_data(sim: Simulation) -> None:
  if sim.mj_model.nq > 0:
    sim.mj_data.qpos[:] = sim.data.qpos[0].cpu().numpy()
    sim.mj_data.qvel[:] = sim.data.qvel[0].cpu().numpy()
  if sim.mj_model.nmocap > 0:
    sim.mj_data.mocap_pos[:] = sim.data.mocap_pos[0].cpu().numpy()
    sim.mj_data.mocap_quat[:] = sim.data.mocap_quat[0].cpu().numpy()
  sim.mj_data.xfrc_applied[:] = sim.data.xfrc_applied[0].cpu().numpy()
  mujoco.mj_forward(sim.mj_model, sim.mj_data)


def main() -> None:
  args = parse_args()
  motion_path = Path(args.motion_file).expanduser().resolve()
  if not motion_path.exists():
    raise FileNotFoundError(f"Motion file not found: {motion_path}")

  motion = load_motion(motion_path)
  fps = float(np.asarray(motion["fps"]).reshape(-1)[0])
  total_frames = int(motion["joint_pos"].shape[0])
  start = max(0, args.start)
  end = min(total_frames, args.end if args.end is not None else total_frames)
  if start >= end:
    raise ValueError(f"Invalid frame range: start={start}, end={end}")

  env_cfg = load_env_cfg(args.task, play=True)
  env_cfg.scene.num_envs = 1
  scene = Scene(env_cfg.scene, device=args.device)
  model = scene.compile()
  sim_cfg = SimulationCfg()
  sim_cfg.mujoco.timestep = 1.0 / fps
  sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=args.device)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  robot = scene["robot"]
  scene.reset()
  validate_shapes(robot, motion)

  print(f"[INFO] Replaying: {motion_path}")
  print(f"[INFO] Frames: {start}..{end - 1} / {total_frames}, fps={fps:g}")

  if args.check_only:
    frames = np.linspace(start, end - 1, min(args.check_frames, end - start), dtype=int)
    max_err = 0.0
    for frame in frames:
      write_frame(robot, motion, int(frame))
      sim.forward()
      scene.update(sim.mj_model.opt.timestep)
      err = np.linalg.norm(
        robot.data.body_link_pos_w[0].cpu().numpy() - motion["body_pos_w"][frame],
        axis=-1,
      ).max()
      max_err = max(max_err, float(err))
      print(f"[CHECK] frame={int(frame)} max_body_err={err:.8f}")
    if max_err > args.tolerance:
      raise RuntimeError(
        f"Motion FK check failed: max_body_err={max_err:.8f} > {args.tolerance}"
      )
    print(f"[CHECK] passed, max_body_err={max_err:.8f}")
    return

  frame = start
  wall_start = time.perf_counter()
  with mj_viewer.launch_passive(sim.mj_model, sim.mj_data) as viewer:
    while viewer.is_running():
      write_frame(robot, motion, frame)
      sim.forward()
      scene.update(sim.mj_model.opt.timestep)
      sync_viewer_data(sim)
      viewer.sync()

      elapsed_frames = frame - start
      if args.print_every > 0 and elapsed_frames % args.print_every == 0:
        print(f"[REPLAY] frame={frame} t={frame / fps:.3f}s")

      target_elapsed = (elapsed_frames + 1) / fps / max(args.realtime_scale, 1e-6)
      sleep_s = target_elapsed - (time.perf_counter() - wall_start)
      if sleep_s > 0:
        time.sleep(sleep_s)

      frame += 1
      if frame >= end:
        if not args.loop:
          break
        frame = start
        wall_start = time.perf_counter()


if __name__ == "__main__":
  main()
