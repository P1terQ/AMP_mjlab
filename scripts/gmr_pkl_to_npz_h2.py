"""Convert GMR-retargeted H2 PKL motion data to AMP-compatible NPZ format.

Source: GMR retargeting pipeline (30 Hz, root_pos in meters, xyzw quat, radians).
Output: 50 Hz NPZ with full body kinematics via MuJoCo FK replay.

Automatically aligns root Z to the H2 MuJoCo model default standing height.
Default params are preset for the standard workflow:
  --output-fps 50

Usage:
  python scripts/gmr_pkl_to_npz_h2.py \
    --input-file src/assets/motions/h2/amp/recovery/some_motion.pkl
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
import tyro
from tqdm import tqdm

from mjlab.entity import Entity
from mjlab.scene import Scene, SceneCfg
from mjlab.sim.sim import Simulation, SimulationCfg
from src.assets.robots import get_h2_robot_cfg
from motion_velocity_utils import finite_difference, quat_angular_velocity_wxyz


def load_pkl(pkl_path: str) -> dict[str, np.ndarray]:
    """Load H2 PKL motion file.

    Returns:
      root_pos_m:      (T, 3)  float32, meters
      root_quat_wxyz:  (T, 4)  float32, wxyz quaternion
      joint_pos_rad:   (T, N)  float32, radians
      fps:             int
    """
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f)

    # Convert xyzw -> wxyz
    quat_xyzw = raw["root_rot"]  # (T, 4)
    quat_wxyz = quat_xyzw[:, [3, 0, 1, 2]]

    return {
        "root_pos_m": raw["root_pos"].astype(np.float32),
        "root_quat_wxyz": quat_wxyz.astype(np.float32),
        "joint_pos_rad": raw["dof_pos"].astype(np.float32),
        "fps": int(raw["fps"]),
    }


def convert_pkl_to_npz(
    pkl_path: str,
    output_path: str,
    output_fps: float = 50.0,
    device: str = "cuda:0",
) -> None:
    """Replay PKL motion through MuJoCo FK, interpolating to output_fps."""
    print(f"\nLoading: {pkl_path}")
    data = load_pkl(pkl_path)
    T_in = data["root_pos_m"].shape[0]
    src_fps = data["fps"]
    print(f"  Frames: {T_in}, source_fps={src_fps}, output_fps={output_fps}")

    # ---- Align root Z to H2 MuJoCo model ----
    # GMR retargeting may produce root_pos in a different reference frame.
    # Shift Z so the model's default standing height matches the PKL's.
    # The PKL standing reference is the max Z among the first 100 frames.
    model_default_z = get_h2_robot_cfg().init_state.pos[2]
    pkl_ref_z = float(data["root_pos_m"][:100, 2].max())
    z_offset = model_default_z - pkl_ref_z
    data["root_pos_m"][:, 2] += z_offset
    print(f"  Root Z offset: {z_offset:+.3f}m (model_default={model_default_z:.3f}, pkl_ref={pkl_ref_z:.3f})")

    # ---- Interpolate to output_fps (lerp + nlerp) ----
    dt_in = 1.0 / src_fps
    duration = (T_in - 1) * dt_in
    T_out = int(duration * output_fps) + 1
    times = np.arange(T_out) * (1.0 / output_fps)
    idx0 = np.clip(np.floor(times / dt_in).astype(int), 0, T_in - 2)
    idx1 = idx0 + 1
    blend = (times / dt_in) - idx0  # (T_out,) in [0, 1)
    blend_b = blend[:, None]

    root_pos_interp = data["root_pos_m"][idx0] * (1 - blend_b) + data["root_pos_m"][idx1] * blend_b

    # nlerp quaternions (wxyz)
    q0 = data["root_quat_wxyz"][idx0]
    q1 = data["root_quat_wxyz"][idx1]
    flip = np.where(np.sum(q0 * q1, axis=1) < 0, -1.0, 1.0)[:, None]
    q1 = q1 * flip
    q_nlerp = q0 * (1 - blend_b) + q1 * blend_b
    root_quat_interp = q_nlerp / np.linalg.norm(q_nlerp, axis=1, keepdims=True)

    jp0, jp1 = data["joint_pos_rad"][idx0], data["joint_pos_rad"][idx1]
    joint_pos_interp = jp0 * (1 - blend_b) + jp1 * blend_b
    print(f"  Interpolated: {T_in} -> {T_out} frames")

    dt = 1.0 / output_fps
    root_lin_vel = finite_difference(root_pos_interp, dt)
    root_ang_vel = quat_angular_velocity_wxyz(root_quat_interp, dt)
    joint_vel_interp = finite_difference(joint_pos_interp, dt)

    # ---- FK Replay ----
    scene = Scene(SceneCfg(entities={"robot": get_h2_robot_cfg()}), device=device)
    model = scene.compile()
    sim_cfg = SimulationCfg()
    sim_cfg.mujoco.timestep = 1.0 / output_fps
    sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
    scene.initialize(sim.mj_model, sim.model, sim.data)
    robot: Entity = scene["robot"]

    _, resolved = robot.find_joints(list(robot.joint_names)[:3], preserve_order=True)
    assert resolved == list(robot.joint_names[:3]), "Joint order mismatch!"
    print(f"  Joint order verified ({len(robot.joint_names)} joints)")

    log: dict[str, list[np.ndarray]] = {
        "joint_pos": [], "joint_vel": [],
        "body_pos_w": [], "body_quat_w": [],
        "body_lin_vel_w": [], "body_ang_vel_w": [],
    }
    scene.reset()

    for t in tqdm(range(T_out), desc="Replaying FK", unit="frame"):
        rs = robot.data.default_root_state.clone()
        rs[0, 0:3] = torch.tensor(root_pos_interp[t], dtype=torch.float32, device=device)
        rs[0, 3:7] = torch.tensor(root_quat_interp[t], dtype=torch.float32, device=device)
        rs[0, 7:10] = torch.tensor(root_lin_vel[t], dtype=torch.float32, device=device)
        rs[0, 10:13] = torch.tensor(root_ang_vel[t], dtype=torch.float32, device=device)
        robot.write_root_state_to_sim(rs)
        jp = torch.tensor(joint_pos_interp[t:t+1], dtype=torch.float32, device=device)
        jv = torch.tensor(joint_vel_interp[t:t+1], dtype=torch.float32, device=device)
        robot.write_joint_state_to_sim(jp, jv)
        sim.forward()
        scene.update(sim.mj_model.opt.timestep)
        log["joint_pos"].append(robot.data.joint_pos[0].cpu().numpy().copy())
        log["joint_vel"].append(robot.data.joint_vel[0].cpu().numpy().copy())
        log["body_pos_w"].append(robot.data.body_link_pos_w[0].cpu().numpy().copy())
        log["body_quat_w"].append(robot.data.body_link_quat_w[0].cpu().numpy().copy())
        log["body_lin_vel_w"].append(robot.data.body_link_lin_vel_w[0].cpu().numpy().copy())
        log["body_ang_vel_w"].append(robot.data.body_link_ang_vel_w[0].cpu().numpy().copy())

    print("Saving...")
    npz_data = {"fps": np.array([output_fps], dtype=np.float64)}
    for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
        npz_data[k] = np.stack(log[k], axis=0)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **npz_data)
    print(f"  -> {output_path}  ({T_out} frames, {npz_data['joint_pos'].shape[1]} joints, {npz_data['body_pos_w'].shape[1]} bodies)")


def main(
    input_file: str,
    output_dir: str = "src/assets/motions/h2/amp/Recovery",
    output_name: str | None = None,
    output_fps: float = 50.0,
    device: str = "cuda:0",
) -> None:
    """Convert H2 PKL motion file to NPZ via MuJoCo FK replay.

    Args:
        input_file: Path to PKL file (required).
        output_dir: Output directory for the NPZ file.
        output_name: Output filename (default: derived from input).
        output_fps: Target output frame rate (default 50 Hz).
        device: Torch device.
    """
    if output_name is None:
        output_name = Path(input_file).with_suffix(".npz").name
    output_path = str(Path(output_dir) / output_name)

    convert_pkl_to_npz(
        input_file, output_path,
        output_fps=output_fps, device=device,
    )


if __name__ == "__main__":
    tyro.cli(main)
