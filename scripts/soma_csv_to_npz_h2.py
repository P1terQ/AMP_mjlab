"""Convert SOMA-retargeted H2 CSV motion data to AMP-compatible NPZ format.

Source: SOMA retargeting pipeline (120 Hz output, cm + degrees + Euler angles).
Output: 50 Hz NPZ with full body kinematics via MuJoCo FK replay.

Default params are preset for the standard SOMA → AMP workflow:
  --input-fps 120  --output-fps 50

Usage:
  # Batch convert all CSVs (standard)
  python scripts/soma_csv_to_npz_h2.py \
    --input-dir src/assets/motions/h2/amp/seed-walk

  # Custom output dir
  python scripts/soma_csv_to_npz_h2.py \
    --input-dir src/assets/motions/h2/amp/seed-walk \
    --output-dir /path/to/output
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import tyro
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

from mjlab.entity import Entity
from mjlab.scene import Scene, SceneCfg
from mjlab.sim.sim import Simulation, SimulationCfg
from motion_velocity_utils import (
    finite_difference,
    infer_body_velocities,
    quat_angular_velocity_wxyz,
)
from src.assets.robots import get_h2_robot_cfg


_HEAD_JOINT_NAMES = ("head_pitch_joint", "head_yaw_joint")


def _csv_joint_name(column_name: str) -> str:
    return column_name.removesuffix("_dof")


def _load_h2_csv(
    csv_path: str,
    joint_names: tuple[str, ...],
    default_joint_pos: np.ndarray,
) -> dict[str, np.ndarray]:
    """Parse an H2 retargeted CSV.

    Returns:
      root_pos_m:      (T, 3)  root position in meters
      root_quat_wxyz:  (T, 4)  root orientation as wxyz quaternion
      joint_pos_rad:   (T, 31) joint angles in radians
    """
    with Path(csv_path).open("r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")

    raw = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    if raw.ndim == 1:
        raw = raw[np.newaxis, :]
    if raw.shape[1] != len(header):
        raise ValueError(
            f"{csv_path}: header has {len(header)} columns but data has {raw.shape[1]}"
        )
    if not np.isfinite(raw).all():
        raise ValueError(f"{csv_path}: CSV contains NaN/Inf values")

    # Col 0: Frame
    # Cols 1-3: root_translateX/Y/Z (cm) -> m
    # Cols 4-6: root_rotateX/Y/Z (deg, XYZ Euler) -> wxyz quaternion
    root_pos_m = raw[:, 1:4] / 100.0  # cm -> m
    r = R.from_euler("xyz", raw[:, 4:7], degrees=True)
    quat_xyzw = r.as_quat()
    quat_wxyz = quat_xyzw[:, [3, 0, 1, 2]]

    csv_joint_columns = {
        _csv_joint_name(name): idx
        for idx, name in enumerate(header[7:], start=7)
    }
    model_joint_names = set(joint_names)
    unexpected = sorted(set(csv_joint_columns) - model_joint_names)
    if unexpected:
        raise ValueError(f"{csv_path}: CSV has unknown joints: {unexpected}")

    joint_rad = np.empty((raw.shape[0], len(joint_names)), dtype=np.float32)
    filled_defaults: list[str] = []
    missing: list[str] = []
    for joint_idx, joint_name in enumerate(joint_names):
        csv_idx = csv_joint_columns.get(joint_name)
        if csv_idx is not None:
            joint_rad[:, joint_idx] = np.deg2rad(raw[:, csv_idx])
        elif joint_name in _HEAD_JOINT_NAMES:
            joint_rad[:, joint_idx] = float(default_joint_pos[joint_idx])
            filled_defaults.append(joint_name)
        else:
            missing.append(joint_name)
    if missing:
        raise ValueError(f"{csv_path}: CSV is missing non-head joints: {missing}")
    if filled_defaults:
        print(f"  Filled missing joints with defaults: {', '.join(filled_defaults)}")

    return {
        "root_pos_m": root_pos_m.astype(np.float32),
        "root_quat_wxyz": quat_wxyz.astype(np.float32),
        "joint_pos_rad": joint_rad.astype(np.float32),
    }


def convert_single(
    csv_path: str,
    output_path: str,
    input_fps: float = 60.0,
    output_fps: float = 50.0,
    device: str = "cuda:0",
    ground_align: bool = True,
) -> None:
    """Convert a single H2 CSV file to NPZ via MuJoCo FK replay.

    Interpolates from *input_fps* to *output_fps* using lerp (positions)
    and slerp (quaternions).
    """
    print(f"\nLoading: {csv_path}")

    # ---- FK Replay setup ----
    scene = Scene(SceneCfg(entities={"robot": get_h2_robot_cfg()}), device=device)
    model = scene.compile()
    sim_cfg = SimulationCfg()
    sim_cfg.mujoco.timestep = 1.0 / output_fps
    sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
    scene.initialize(sim.mj_model, sim.model, sim.data)
    robot: Entity = scene["robot"]
    joint_names = tuple(robot.joint_names)
    default_joint_pos = robot.data.default_joint_pos[0].cpu().numpy()

    data = _load_h2_csv(csv_path, joint_names, default_joint_pos)
    T_in = data["root_pos_m"].shape[0]
    print(f"  Frames: {T_in}, input_fps={input_fps}, output_fps={output_fps}")

    # ---- Interpolate to output_fps (lerp + nlerp) ----
    dt_in = 1.0 / input_fps
    duration = (T_in - 1) * dt_in
    T_out = int(duration * output_fps) + 1
    times = np.arange(T_out) * (1.0 / output_fps)
    idx0 = np.clip(np.floor(times / dt_in).astype(int), 0, T_in - 2)
    idx1 = idx0 + 1
    blend = (times / dt_in) - idx0  # (T_out,) in [0, 1)
    blend_b = blend[:, None]

    # Root position: lerp
    root_pos_interp = data["root_pos_m"][idx0] * (1 - blend_b) + data["root_pos_m"][idx1] * blend_b

    # Root quaternion: nlerp (normalized lerp, good approximation for dense motion data)
    q0 = data["root_quat_wxyz"][idx0]  # (T_out, 4) wxyz
    q1 = data["root_quat_wxyz"][idx1]
    dot = np.abs(np.sum(q0 * q1, axis=1, keepdims=True))
    # Flip sign if dot < 0 for shortest path
    flip = np.where(np.sum(q0 * q1, axis=1) < 0, -1.0, 1.0)[:, None]
    q1 = q1 * flip
    q_nlerp = q0 * (1 - blend_b) + q1 * blend_b
    root_quat_interp = q_nlerp / np.linalg.norm(q_nlerp, axis=1, keepdims=True)

    # Joint positions: lerp
    jp0, jp1 = data["joint_pos_rad"][idx0], data["joint_pos_rad"][idx1]
    joint_pos_interp = jp0 * (1 - blend_b) + jp1 * blend_b

    print(f"  Interpolated: {T_in} -> {T_out} frames")

    dt = 1.0 / output_fps
    root_lin_vel = finite_difference(root_pos_interp, dt)
    root_ang_vel = quat_angular_velocity_wxyz(root_quat_interp, dt)
    joint_vel_interp = finite_difference(joint_pos_interp, dt)
    print(f"  Joint mapping verified ({len(joint_names)} model joints)")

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

    npz_data = {"fps": np.array([output_fps], dtype=np.float64)}
    for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
        npz_data[k] = np.stack(log[k], axis=0)

    if ground_align:
        z_offset = -float(np.min(npz_data["body_pos_w"][..., 2]))
        root_pos_interp[:, 2] += z_offset
        npz_data["body_pos_w"][..., 2] += z_offset
        npz_data["body_lin_vel_w"], npz_data["body_ang_vel_w"] = (
            infer_body_velocities(
                npz_data["body_pos_w"],
                npz_data["body_quat_w"],
                output_fps,
            )
        )
        print(f"  Ground Z offset: {z_offset:+.6f}m")

    print("Saving...")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **npz_data)
    print(f"  -> {output_path}  ({T_out} frames, {npz_data['joint_pos'].shape[1]} joints, {npz_data['body_pos_w'].shape[1]} bodies)")


def main(
    input_file: str | None = None,
    input_dir: str | None = None,
    output_dir: str = "src/assets/motions/h2/amp/WalkandRun",
    input_fps: float = 120.0,
    output_fps: float = 50.0,
    device: str = "cuda:0",
    ground_align: bool = True,
) -> None:
    """Convert SOMA H2 CSV motion files to 50 Hz NPZ via MuJoCo FK replay.

    Args:
        input_file: Single CSV file path.
        input_dir: Directory of CSV files for batch conversion.
        output_dir: Output directory for NPZ files (default: WalkandRun/).
        input_fps: Frame rate of the source SOMA CSV (default 120 Hz).
        output_fps: Target NPZ frame rate (default 50 Hz).
        device: Torch device for simulation.
        ground_align: Shift each clip up so its lowest body z is at ground.
    """
    if input_file is None and input_dir is None:
        raise ValueError("Either --input-file or --input-dir is required.")

    if input_dir is not None:
        csv_files = sorted(Path(input_dir).glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files in: {input_dir}")
        file_pairs = [
            (str(f), str(Path(output_dir) / f.with_suffix(".npz").name))
            for f in csv_files
        ]
        print(f"Found {len(csv_files)} CSV files in {input_dir}")
    else:
        assert input_file is not None
        name = Path(input_file).with_suffix(".npz").name
        file_pairs = [(input_file, str(Path(output_dir) / name))]

    for i, (csv_path, npz_path) in enumerate(file_pairs):
        if len(file_pairs) > 1:
            print(f"\n{'=' * 60}")
            print(f"[{i + 1}/{len(file_pairs)}] {Path(csv_path).name}")
            print(f"{'=' * 60}")
        convert_single(
            csv_path,
            npz_path,
            input_fps=input_fps,
            output_fps=output_fps,
            device=device,
            ground_align=ground_align,
        )


if __name__ == "__main__":
    tyro.cli(main)
