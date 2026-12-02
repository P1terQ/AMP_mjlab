"""Convert BONES-SEED Unitree G1 CSVs to AMP_mjlab WBT NPZ motions.

The BONES-SEED G1 CSV format is:

  Frame, root_translate{X,Y,Z}, root_rotate{X,Y,Z}, <29 joint *_dof columns>

where root translations are in centimeters and all rotations/joint DOFs are in
degrees.  Whole-body tracking and shadowing in this repository expect NPZ files
with MJLab-native G1 arrays:

  fps, joint_pos, joint_vel, body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w

This script converts each SEED CSV to that NPZ format by replaying the root and
joint trajectory through the MJLab G1 model and logging the resulting body FK.

Examples:

  # Convert one motion for a quick WBT/shadowing run.
  python scripts/seedcsv_to_npz.py \
    --input-file /data/dataset/seed/g1/csv/210531/walk_forward_amateur_001__A001.csv \
    --output-dir src/assets/motions/g1/seed_wbt \
    --device cpu

  # Convert a full SEED date folder, preserving filenames.
  python scripts/seedcsv_to_npz.py \
    --input-dir /data/dataset/seed/g1/csv/210531 \
    --output-dir src/assets/motions/g1/seed_wbt/210531 \
    --skip-mirrors \
    --device cuda:0

  # Convert selected locomotion-like names from the full SEED G1 CSV tree.
  python scripts/seedcsv_to_npz.py \
    --input-dir /data/dataset/seed/g1/csv \
    --output-dir src/assets/motions/g1/seed_wbt \
    --include-keywords walk jog turn idle \
    --exclude-keywords chair sitting ladder stair box crate door \
    --skip-mirrors
"""

from __future__ import annotations

import csv
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("MPLCONFIGDIR", "/tmp/amp_mjlab_matplotlib")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import mujoco.viewer as mj_viewer
import numpy as np
import torch
import tyro
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from mjlab.entity import Entity
from mjlab.scene import Scene
from mjlab.sim.sim import Simulation, SimulationCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_conjugate,
  quat_mul,
  quat_slerp,
)
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig


BONES_SEED_JOINT_COLUMNS: tuple[str, ...] = (
  "left_hip_pitch_joint_dof",
  "left_hip_roll_joint_dof",
  "left_hip_yaw_joint_dof",
  "left_knee_joint_dof",
  "left_ankle_pitch_joint_dof",
  "left_ankle_roll_joint_dof",
  "right_hip_pitch_joint_dof",
  "right_hip_roll_joint_dof",
  "right_hip_yaw_joint_dof",
  "right_knee_joint_dof",
  "right_ankle_pitch_joint_dof",
  "right_ankle_roll_joint_dof",
  "waist_yaw_joint_dof",
  "waist_roll_joint_dof",
  "waist_pitch_joint_dof",
  "left_shoulder_pitch_joint_dof",
  "left_shoulder_roll_joint_dof",
  "left_shoulder_yaw_joint_dof",
  "left_elbow_joint_dof",
  "left_wrist_roll_joint_dof",
  "left_wrist_pitch_joint_dof",
  "left_wrist_yaw_joint_dof",
  "right_shoulder_pitch_joint_dof",
  "right_shoulder_roll_joint_dof",
  "right_shoulder_yaw_joint_dof",
  "right_elbow_joint_dof",
  "right_wrist_roll_joint_dof",
  "right_wrist_pitch_joint_dof",
  "right_wrist_yaw_joint_dof",
)

MJLAB_G1_JOINT_NAMES: tuple[str, ...] = tuple(
  name.removesuffix("_dof") for name in BONES_SEED_JOINT_COLUMNS
)

REQUIRED_BONES_COLUMNS: tuple[str, ...] = (
  "Frame",
  "root_translateX",
  "root_translateY",
  "root_translateZ",
  "root_rotateX",
  "root_rotateY",
  "root_rotateZ",
  *BONES_SEED_JOINT_COLUMNS,
)


@dataclass(frozen=True)
class ConversionResult:
  input_file: Path
  output_file: Path
  frames: int
  status: str
  message: str = ""


class SeedCsvMotionLoader:
  """Load and resample a BONES-SEED G1 CSV motion."""

  def __init__(
    self,
    motion_file: str | Path,
    input_fps: float,
    output_fps: float,
    device: torch.device | str,
    line_range: tuple[int, int] | None = None,
  ):
    self.motion_file = Path(motion_file)
    self.input_fps = float(input_fps)
    self.output_fps = float(output_fps)
    self.input_dt = 1.0 / self.input_fps
    self.output_dt = 1.0 / self.output_fps
    self.current_idx = 0
    self.device = device
    self.line_range = line_range
    self._load_motion()
    self._interpolate_motion()
    self._compute_velocities()

  def _load_motion(self) -> None:
    data = _load_seed_csv_arrays(self.motion_file, self.line_range)
    self.motion_base_poss_input = torch.as_tensor(
      data["base_pos"], dtype=torch.float32, device=self.device
    )
    self.motion_base_rots_input = torch.as_tensor(
      data["base_quat_wxyz"], dtype=torch.float32, device=self.device
    )
    self.motion_dof_poss_input = torch.as_tensor(
      data["joint_pos"], dtype=torch.float32, device=self.device
    )

    self.input_frames = int(self.motion_base_poss_input.shape[0])
    if self.input_frames < 2:
      raise ValueError(f"Need at least 2 frames, got {self.input_frames}: {self.motion_file}")
    self.duration = (self.input_frames - 1) * self.input_dt

  def _interpolate_motion(self) -> None:
    times = torch.arange(
      0.0,
      self.duration,
      self.output_dt,
      device=self.device,
      dtype=torch.float32,
    )
    if times.numel() == 0:
      times = torch.zeros(1, device=self.device, dtype=torch.float32)
    self.output_frames = int(times.shape[0])
    index_0, index_1, blend = self._compute_frame_blend(times)
    self.motion_base_poss = self._lerp(
      self.motion_base_poss_input[index_0],
      self.motion_base_poss_input[index_1],
      blend.unsqueeze(1),
    )
    self.motion_base_rots = self._slerp(
      self.motion_base_rots_input[index_0],
      self.motion_base_rots_input[index_1],
      blend,
    )
    self.motion_dof_poss = self._lerp(
      self.motion_dof_poss_input[index_0],
      self.motion_dof_poss_input[index_1],
      blend.unsqueeze(1),
    )
    print(
      f"Motion interpolated, input frames: {self.input_frames}, "
      f"input fps: {self.input_fps:g}, output frames: {self.output_frames}, "
      f"output fps: {self.output_fps:g}"
    )

  @staticmethod
  def _lerp(a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
    return a * (1.0 - blend) + b * blend

  @staticmethod
  def _slerp(a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
    slerped_quats = torch.zeros_like(a)
    for i in range(a.shape[0]):
      slerped_quats[i] = quat_slerp(a[i], b[i], float(blend[i]))
    return slerped_quats

  def _compute_frame_blend(
    self, times: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    phase = times / max(self.duration, 1e-8)
    frame_float = phase * (self.input_frames - 1)
    index_0 = frame_float.floor().long()
    index_1 = torch.clamp(index_0 + 1, max=self.input_frames - 1)
    blend = frame_float - index_0
    return index_0, index_1, blend

  def _compute_velocities(self) -> None:
    if self.output_frames < 2:
      self.motion_base_lin_vels = torch.zeros_like(self.motion_base_poss)
      self.motion_dof_vels = torch.zeros_like(self.motion_dof_poss)
      self.motion_base_ang_vels = torch.zeros_like(self.motion_base_poss)
      return
    self.motion_base_lin_vels = torch.gradient(
      self.motion_base_poss, spacing=self.output_dt, dim=0
    )[0]
    self.motion_dof_vels = torch.gradient(
      self.motion_dof_poss, spacing=self.output_dt, dim=0
    )[0]
    self.motion_base_ang_vels = self._so3_derivative(
      self.motion_base_rots, self.output_dt
    )

  @staticmethod
  def _so3_derivative(rotations: torch.Tensor, dt: float) -> torch.Tensor:
    if rotations.shape[0] < 3:
      return torch.zeros((rotations.shape[0], 3), dtype=rotations.dtype, device=rotations.device)
    q_prev, q_next = rotations[:-2], rotations[2:]
    q_rel = quat_mul(q_next, quat_conjugate(q_prev))
    omega = axis_angle_from_quat(q_rel) / (2.0 * dt)
    return torch.cat([omega[:1], omega, omega[-1:]], dim=0)

  def get_next_state(
    self,
  ) -> tuple[
    tuple[
      torch.Tensor,
      torch.Tensor,
      torch.Tensor,
      torch.Tensor,
      torch.Tensor,
      torch.Tensor,
    ],
    bool,
  ]:
    state = (
      self.motion_base_poss[self.current_idx : self.current_idx + 1],
      self.motion_base_rots[self.current_idx : self.current_idx + 1],
      self.motion_base_lin_vels[self.current_idx : self.current_idx + 1],
      self.motion_base_ang_vels[self.current_idx : self.current_idx + 1],
      self.motion_dof_poss[self.current_idx : self.current_idx + 1],
      self.motion_dof_vels[self.current_idx : self.current_idx + 1],
    )
    self.current_idx += 1
    reset_flag = False
    if self.current_idx >= self.output_frames:
      self.current_idx = 0
      reset_flag = True
    return state, reset_flag


def _load_seed_csv_arrays(
  csv_path: Path, line_range: tuple[int, int] | None
) -> dict[str, np.ndarray]:
  with csv_path.open("r", newline="") as f:
    reader = csv.reader(f)
    try:
      header = next(reader)
    except StopIteration as exc:
      raise ValueError(f"Empty CSV file: {csv_path}") from exc

  missing = [name for name in REQUIRED_BONES_COLUMNS if name not in header]
  if missing:
    raise ValueError(f"{csv_path} is not a BONES-SEED G1 CSV; missing columns: {missing}")

  col = {name: header.index(name) for name in REQUIRED_BONES_COLUMNS}
  usecols = [
    col["root_translateX"],
    col["root_translateY"],
    col["root_translateZ"],
    col["root_rotateX"],
    col["root_rotateY"],
    col["root_rotateZ"],
    *[col[name] for name in BONES_SEED_JOINT_COLUMNS],
  ]

  skip_header = 1
  max_rows = None
  if line_range is not None:
    start, end = line_range
    if start < 1 or end < start:
      raise ValueError(f"line_range must be 1-based inclusive data rows, got {line_range}")
    skip_header += start - 1
    max_rows = end - start + 1

  raw = np.loadtxt(
    csv_path,
    delimiter=",",
    skiprows=skip_header,
    max_rows=max_rows,
    usecols=usecols,
    dtype=np.float32,
  )
  raw = np.atleast_2d(raw)
  if raw.shape[1] != 35:
    raise ValueError(f"Expected 35 selected columns, got {raw.shape[1]} in {csv_path}")

  root_pos_m = raw[:, 0:3] / 100.0
  root_euler_deg = raw[:, 3:6].astype(np.float64)
  root_quat_xyzw = Rotation.from_euler("xyz", root_euler_deg, degrees=True).as_quat()
  root_quat_wxyz = root_quat_xyzw[:, [3, 0, 1, 2]].astype(np.float32)
  joint_pos_rad = np.deg2rad(raw[:, 6:]).astype(np.float32)

  return {
    "base_pos": root_pos_m.astype(np.float32),
    "base_quat_wxyz": root_quat_wxyz,
    "joint_pos": joint_pos_rad,
  }


def _build_scene_and_sim(
  output_fps: float,
  device: str,
) -> tuple[Scene, Simulation, OffscreenRenderer | None]:
  sim_cfg = SimulationCfg()
  sim_cfg.mujoco.timestep = 1.0 / output_fps
  scene = Scene(unitree_g1_flat_tracking_env_cfg().scene, device=device)
  model = scene.compile()
  sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  return scene, sim, None


def _make_renderer(
  sim: Simulation,
  scene: Scene,
  render_entity_name: str | None,
) -> OffscreenRenderer:
  viewer_cfg = ViewerConfig(
    height=480,
    width=640,
    origin_type=ViewerConfig.OriginType.ASSET_ROOT,
    distance=2.0,
    elevation=-5.0,
    azimuth=20,
  )
  if viewer_cfg.origin_type == ViewerConfig.OriginType.ASSET_ROOT:
    if render_entity_name is not None:
      viewer_cfg.entity_name = render_entity_name
    elif len(scene.entities) == 1:
      viewer_cfg.entity_name = next(iter(scene.entities.keys()))

  renderer = OffscreenRenderer(model=sim.mj_model, cfg=viewer_cfg, scene=scene)
  renderer.initialize()
  return renderer


def _sync_window_viewer(sim: Simulation) -> None:
  if sim.mj_model.nq > 0:
    sim.mj_data.qpos[:] = sim.data.qpos[0].cpu().numpy()
    sim.mj_data.qvel[:] = sim.data.qvel[0].cpu().numpy()
  if sim.mj_model.nmocap > 0:
    sim.mj_data.mocap_pos[:] = sim.data.mocap_pos[0].cpu().numpy()
    sim.mj_data.mocap_quat[:] = sim.data.mocap_quat[0].cpu().numpy()
  sim.mj_data.xfrc_applied[:] = sim.data.xfrc_applied[0].cpu().numpy()
  mujoco.mj_forward(sim.mj_model, sim.mj_data)


def convert_one_motion(
  *,
  sim: Simulation,
  scene: Scene,
  input_file: Path,
  output_file: Path,
  input_fps: float,
  output_fps: float,
  line_range: tuple[int, int] | None,
  render: bool,
  render_backend: Literal["offscreen", "window"],
  renderer: OffscreenRenderer | None,
  video_output: Path | None,
  window_realtime: bool,
  window_realtime_scale: float,
) -> ConversionResult:
  motion = SeedCsvMotionLoader(
    motion_file=input_file,
    input_fps=input_fps,
    output_fps=output_fps,
    device=sim.device,
    line_range=line_range,
  )

  robot: Entity = scene["robot"]
  robot_joint_indexes = robot.find_joints(MJLAB_G1_JOINT_NAMES, preserve_order=True)[0]

  log: dict[str, Any] = {
    "fps": [output_fps],
    "joint_pos": [],
    "joint_vel": [],
    "body_pos_w": [],
    "body_quat_w": [],
    "body_lin_vel_w": [],
    "body_ang_vel_w": [],
  }
  frames = []
  file_saved = False
  scene.reset()

  window_viewer = None
  if render and render_backend == "window":
    window_viewer = mj_viewer.launch_passive(sim.mj_model, sim.mj_data)

  print(f"\nStarting simulation with {motion.output_frames} frames...")
  pbar = tqdm(
    total=motion.output_frames,
    desc=f"Processing {input_file.name}",
    unit="frame",
    ncols=100,
  )
  frame_count = 0
  wall_start_time = time.perf_counter()

  try:
    while not file_saved:
      (
        (
          motion_base_pos,
          motion_base_rot,
          motion_base_lin_vel,
          motion_base_ang_vel,
          motion_dof_pos,
          motion_dof_vel,
        ),
        reset_flag,
      ) = motion.get_next_state()

      root_states = robot.data.default_root_state.clone()
      root_states[:, 0:3] = motion_base_pos
      root_states[:, :2] += scene.env_origins[:, :2]
      root_states[:, 3:7] = motion_base_rot
      root_states[:, 7:10] = motion_base_lin_vel
      root_states[:, 10:] = motion_base_ang_vel
      robot.write_root_state_to_sim(root_states)

      joint_pos = robot.data.default_joint_pos.clone()
      joint_vel = robot.data.default_joint_vel.clone()
      joint_pos[:, robot_joint_indexes] = motion_dof_pos
      joint_vel[:, robot_joint_indexes] = motion_dof_vel
      robot.write_joint_state_to_sim(joint_pos, joint_vel)

      sim.forward()
      scene.update(sim.mj_model.opt.timestep)

      if render and renderer is not None:
        renderer.update(sim.data)
        frames.append(renderer.render())
      if window_viewer is not None:
        if not window_viewer.is_running():
          print("Window closed by user, stopping conversion loop.")
          break
        _sync_window_viewer(sim)
        window_viewer.sync()
        if window_realtime:
          sim_elapsed = frame_count / output_fps
          target_elapsed = sim_elapsed / max(window_realtime_scale, 1e-6)
          sleep_s = target_elapsed - (time.perf_counter() - wall_start_time)
          if sleep_s > 0:
            time.sleep(sleep_s)

      log["joint_pos"].append(robot.data.joint_pos[0, :].cpu().numpy().copy())
      log["joint_vel"].append(robot.data.joint_vel[0, :].cpu().numpy().copy())
      log["body_pos_w"].append(robot.data.body_link_pos_w[0, :].cpu().numpy().copy())
      log["body_quat_w"].append(robot.data.body_link_quat_w[0, :].cpu().numpy().copy())
      log["body_lin_vel_w"].append(robot.data.body_link_lin_vel_w[0, :].cpu().numpy().copy())
      log["body_ang_vel_w"].append(robot.data.body_link_ang_vel_w[0, :].cpu().numpy().copy())

      torch.testing.assert_close(
        robot.data.body_link_lin_vel_w[0, 0],
        motion_base_lin_vel[0],
        rtol=1e-5,
        atol=1e-5,
      )
      torch.testing.assert_close(
        robot.data.body_link_ang_vel_w[0, 0],
        motion_base_ang_vel[0],
        rtol=1e-5,
        atol=1e-5,
      )

      frame_count += 1
      pbar.update(1)

      if reset_flag:
        file_saved = True
  finally:
    pbar.close()
    if window_viewer is not None:
      window_viewer.close()

  if frame_count == 0:
    raise RuntimeError(f"No frames were converted for {input_file}")

  for key in (
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
  ):
    log[key] = np.stack(log[key], axis=0)

  output_file.parent.mkdir(parents=True, exist_ok=True)
  np.savez(str(output_file), **log)
  print(f"[INFO] Saved: {output_file} ({frame_count} frames)")

  if render and renderer is not None and frames:
    mp4_path = video_output or output_file.with_suffix(".mp4")
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    try:
      import imageio.v3 as iio
    except ImportError as exc:
      raise RuntimeError("Saving mp4 requires imageio. Install imageio[ffmpeg].") from exc
    iio.imwrite(str(mp4_path), np.stack(frames, axis=0), fps=output_fps)
    print(f"[INFO] Saved video: {mp4_path}")

  return ConversionResult(input_file=input_file, output_file=output_file, frames=frame_count, status="ok")


def _iter_input_files(
  input_file: str | None,
  input_dir: str | None,
  recursive: bool,
  skip_mirrors: bool,
  include_keywords: tuple[str, ...],
  exclude_keywords: tuple[str, ...],
  max_files: int | None,
) -> list[Path]:
  if input_file is None and input_dir is None:
    raise ValueError("Either --input-file or --input-dir must be specified.")
  if input_file is not None and input_dir is not None:
    raise ValueError("Use only one of --input-file or --input-dir.")

  if input_file is not None:
    files = [Path(input_file).expanduser().resolve()]
  else:
    root = Path(input_dir).expanduser().resolve()  # type: ignore[arg-type]
    pattern = "**/*.csv" if recursive else "*.csv"
    files = sorted(path.resolve() for path in root.glob(pattern) if path.is_file())

  include = tuple(keyword.lower() for keyword in include_keywords)
  exclude = tuple(keyword.lower() for keyword in exclude_keywords)
  selected = []
  for path in files:
    haystack = str(path).lower()
    if skip_mirrors and path.stem.endswith("_M"):
      continue
    if include and not any(keyword in haystack for keyword in include):
      continue
    if exclude and any(keyword in haystack for keyword in exclude):
      continue
    selected.append(path)
    if max_files is not None and len(selected) >= max_files:
      break

  if not selected:
    raise FileNotFoundError("No BONES-SEED CSV files matched the requested inputs/filters.")
  return selected


def _output_path_for(
  input_path: Path,
  input_file: str | None,
  input_dir: str | None,
  output_dir: Path,
  output_name: str | None,
  preserve_subdirs: bool,
) -> Path:
  if input_file is not None:
    return output_dir / (output_name or input_path.with_suffix(".npz").name)

  root = Path(input_dir).expanduser().resolve()  # type: ignore[arg-type]
  rel = input_path.relative_to(root)
  if preserve_subdirs:
    return output_dir / rel.with_suffix(".npz")
  return output_dir / rel.with_suffix(".npz").name


def _write_manifest(results: list[ConversionResult], output_dir: Path) -> None:
  manifest = output_dir / "manifest.csv"
  manifest.parent.mkdir(parents=True, exist_ok=True)
  with manifest.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["status", "frames", "input_file", "output_file", "message"])
    for result in results:
      writer.writerow(
        [
          result.status,
          result.frames,
          str(result.input_file),
          str(result.output_file),
          result.message,
        ]
      )
  print(f"[INFO] Wrote manifest: {manifest}")


def main(
  input_file: str | None = None,
  input_dir: str | None = None,
  output_dir: str = "src/assets/motions/g1/seed_wbt",
  output_name: str | None = None,
  input_fps: float = 120.0,
  output_fps: float = 50.0,
  device: str = "cuda:0",
  line_range: tuple[int, int] | None = None,
  recursive: bool = True,
  preserve_subdirs: bool = True,
  skip_existing: bool = True,
  skip_mirrors: bool = False,
  include_keywords: tuple[str, ...] = (),
  exclude_keywords: tuple[str, ...] = (),
  max_files: int | None = None,
  dry_run: bool = False,
  continue_on_error: bool = True,
  write_manifest: bool = True,
  render: bool = False,
  render_backend: Literal["offscreen", "window"] = "offscreen",
  video_output: str | None = None,
  render_entity_name: str | None = "robot",
  window_realtime: bool = False,
  window_realtime_scale: float = 1.0,
) -> None:
  """Convert BONES-SEED G1 CSV files to WBT/shadowing NPZ files."""
  output_root = Path(output_dir).expanduser().resolve()
  files = _iter_input_files(
    input_file=input_file,
    input_dir=input_dir,
    recursive=recursive,
    skip_mirrors=skip_mirrors,
    include_keywords=include_keywords,
    exclude_keywords=exclude_keywords,
    max_files=max_files,
  )

  jobs = [
    (
      path,
      _output_path_for(
        input_path=path,
        input_file=input_file,
        input_dir=input_dir,
        output_dir=output_root,
        output_name=output_name,
        preserve_subdirs=preserve_subdirs,
      ),
    )
    for path in files
  ]

  print(f"[INFO] Matched {len(jobs)} CSV file(s).")
  for src, dst in jobs[:10]:
    print(f"[INFO] {src} -> {dst}")
  if len(jobs) > 10:
    print(f"[INFO] ... {len(jobs) - 10} more")
  if dry_run:
    return

  scene, sim, _ = _build_scene_and_sim(output_fps=output_fps, device=device)
  renderer = None
  if render and render_backend == "offscreen":
    renderer = _make_renderer(sim, scene, render_entity_name)

  video_path = Path(video_output).expanduser().resolve() if video_output is not None else None
  results: list[ConversionResult] = []

  for index, (src, dst) in enumerate(jobs, start=1):
    print(f"\n{'=' * 80}")
    print(f"[INFO] Converting {index}/{len(jobs)}: {src}")
    print(f"[INFO] Output: {dst}")
    print(f"{'=' * 80}")
    if skip_existing and dst.exists():
      print(f"[INFO] Skipping existing output: {dst}")
      results.append(ConversionResult(src, dst, 0, "skipped", "output exists"))
      continue
    try:
      result = convert_one_motion(
        sim=sim,
        scene=scene,
        input_file=src,
        output_file=dst,
        input_fps=input_fps,
        output_fps=output_fps,
        line_range=line_range,
        render=render,
        render_backend=render_backend,
        renderer=renderer,
        video_output=video_path,
        window_realtime=window_realtime,
        window_realtime_scale=window_realtime_scale,
      )
      results.append(result)
    except Exception as exc:
      if not continue_on_error:
        raise
      print(f"[ERROR] Failed to convert {src}: {exc}")
      results.append(ConversionResult(src, dst, 0, "failed", str(exc)))

  ok = sum(result.status == "ok" for result in results)
  skipped = sum(result.status == "skipped" for result in results)
  failed = sum(result.status == "failed" for result in results)
  print(f"\n[INFO] Conversion summary: ok={ok}, skipped={skipped}, failed={failed}")
  if write_manifest:
    _write_manifest(results, output_root)


if __name__ == "__main__":
  tyro.cli(main)
