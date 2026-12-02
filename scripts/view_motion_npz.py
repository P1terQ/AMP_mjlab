"""Visualize an AMP-format NPZ motion file in the MuJoCo viewer.

Usage:
  # H2 recovery
  python scripts/view_motion_npz.py \
    --npz-file src/assets/motions/h2/amp/Recovery/H2_LAFAN_fallandGetUp1_subject1_v3.npz \
    --task Unitree-H2-AMP-Flat

  # H2 walk
  python scripts/view_motion_npz.py \
    --npz-file src/assets/motions/h2/amp/WalkandRun/220713_walk_forward_loop_002__A022.npz \
    --task Unitree-H2-AMP-Flat

  # G1 (for comparison)
  python scripts/view_motion_npz.py \
    --npz-file src/assets/motions/g1/amp/WalkandRun/arc_walk_left_loop_001__A029.npz \
    --task Unitree-G1-AMP-Flat
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer as mj_viewer
import numpy as np
import torch
import tyro

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.tasks  # noqa: F401  register tasks
from mjlab.entity import Entity
from mjlab.scene import Scene
from mjlab.sim.sim import Simulation, SimulationCfg
from mjlab.tasks.registry import load_env_cfg


def load_motion(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    required = (
        "fps", "joint_pos", "joint_vel",
        "body_pos_w", "body_quat_w",
        "body_lin_vel_w", "body_ang_vel_w",
    )
    missing = [k for k in required if k not in data]
    if missing:
        raise KeyError(f"Motion file missing keys: {missing}")
    return {k: data[k] for k in required}


def write_frame(robot: Entity, motion: dict[str, np.ndarray], frame: int) -> None:
    """Write root + joint state into MuJoCo for a single frame."""
    device = robot.data.default_root_state.device
    root_state = robot.data.default_root_state.clone()
    # Root pose (pelvis = body index 0, stored as wxyz)
    root_state[:, 0:3] = torch.as_tensor(
        motion["body_pos_w"][frame : frame + 1, 0], dtype=torch.float32, device=device
    )
    root_state[:, 3:7] = torch.as_tensor(
        motion["body_quat_w"][frame : frame + 1, 0], dtype=torch.float32, device=device
    )
    root_state[:, 7:10] = torch.as_tensor(
        motion["body_lin_vel_w"][frame : frame + 1, 0], dtype=torch.float32, device=device
    )
    root_state[:, 10:13] = torch.as_tensor(
        motion["body_ang_vel_w"][frame : frame + 1, 0], dtype=torch.float32, device=device
    )
    robot.write_root_state_to_sim(root_state)
    robot.write_joint_state_to_sim(
        torch.as_tensor(motion["joint_pos"][frame : frame + 1], dtype=torch.float32, device=device),
        torch.as_tensor(motion["joint_vel"][frame : frame + 1], dtype=torch.float32, device=device),
    )


def sync_viewer(sim: Simulation) -> None:
    """Copy mjlab sim state → MuJoCo data for viewer rendering."""
    if sim.mj_model.nq > 0:
        sim.mj_data.qpos[:] = sim.data.qpos[0].cpu().numpy()
        sim.mj_data.qvel[:] = sim.data.qvel[0].cpu().numpy()
    if sim.mj_model.nmocap > 0:
        sim.mj_data.mocap_pos[:] = sim.data.mocap_pos[0].cpu().numpy()
        sim.mj_data.mocap_quat[:] = sim.data.mocap_quat[0].cpu().numpy()
    sim.mj_data.xfrc_applied[:] = sim.data.xfrc_applied[0].cpu().numpy()
    mujoco.mj_forward(sim.mj_model, sim.mj_data)


def validate(robot: Entity, motion: dict[str, np.ndarray]) -> None:
    nj, nb = len(robot.joint_names), len(robot.body_names)
    if motion["joint_pos"].shape[1] != nj:
        raise ValueError(f"joint_pos has {motion['joint_pos'].shape[1]} DoF, robot has {nj}")
    if motion["body_pos_w"].shape[1] != nb:
        raise ValueError(f"body_pos_w has {motion['body_pos_w'].shape[1]} bodies, robot has {nb}")
    print(f"[OK] {nj} joints, {nb} bodies — motion matches robot")


def main(
    npz_file: str,
    task: str = "Unitree-H2-AMP-Flat",
    fps: float | None = None,
    start: int = 0,
    end: int | None = None,
    loop: bool = True,
    realtime_scale: float = 1.0,
    device: str = "cpu",
) -> None:
    """Play back an AMP-format NPZ motion file.

    Uses the task's play env_cfg so the scene includes terrain, lighting,
    and camera settings matching training.

    Args:
        npz_file: Path to NPZ motion file.
        task: MJLab task ID (determines robot model + scene).
        fps: Playback frame rate (default: NPZ fps).
        start: First frame to replay.
        end: Exclusive end frame (default: last frame).
        loop: Loop playback.
        realtime_scale: 1.0 = realtime, 0.5 = half speed.
        device: Torch device.
    """
    motion_path = Path(npz_file).expanduser().resolve()
    if not motion_path.exists():
        raise FileNotFoundError(f"File not found: {motion_path}")

    motion = load_motion(motion_path)
    src_fps = float(np.asarray(motion["fps"]).reshape(-1)[0])
    if fps is None:
        fps = src_fps
    total_frames = int(motion["joint_pos"].shape[0])
    first, last = max(0, start), min(total_frames, end if end is not None else total_frames)
    if first >= last:
        raise ValueError(f"Invalid range: start={start}, end={end}")

    # Build scene from the task's play config (includes terrain + lighting)
    env_cfg = load_env_cfg(task, play=True)
    env_cfg.scene.num_envs = 1
    scene = Scene(env_cfg.scene, device=device)
    model = scene.compile()

    sim_cfg = SimulationCfg()
    sim_cfg.mujoco.timestep = 1.0 / fps
    sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
    scene.initialize(sim.mj_model, sim.model, sim.data)
    robot: Entity = scene["robot"]
    scene.reset()
    validate(robot, motion)

    print(f"File:  {motion_path}")
    print(f"Task:  {task}")
    print(f"Frames: {first}..{last - 1} / {total_frames}, fps={src_fps:.1f} → {fps:.1f}")
    print(f"Scale: {realtime_scale}x  |  [Space] pause  |  [Esc] quit")

    frame = first
    wall_start = time.perf_counter()
    with mj_viewer.launch_passive(sim.mj_model, sim.mj_data) as viewer:
        while viewer.is_running():
            write_frame(robot, motion, frame)
            sim.forward()
            scene.update(sim.mj_model.opt.timestep)
            sync_viewer(sim)
            viewer.sync()

            elapsed = frame - first
            target_t = (elapsed + 1) / fps / max(realtime_scale, 1e-6)
            sleep_s = target_t - (time.perf_counter() - wall_start)
            if sleep_s > 0:
                time.sleep(sleep_s)

            frame += 1
            if frame >= last:
                if not loop:
                    break
                frame = first
                wall_start = time.perf_counter()


if __name__ == "__main__":
    tyro.cli(main)
