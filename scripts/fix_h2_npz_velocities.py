"""Repair H2 AMP NPZ body velocity fields from body pose samples."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np

from motion_velocity_utils import infer_body_velocities


def _fps_value(fps: np.ndarray) -> float:
    return float(np.asarray(fps).reshape(-1)[0])


def _rewrite_npz(
    path: Path,
    *,
    motion_dir: Path,
    backup_dir: Path | None,
    dry_run: bool,
) -> bool:
    with np.load(path, allow_pickle=True) as data:
        arrays = {key: data[key] for key in data.files}

    old_lin = arrays["body_lin_vel_w"]
    old_ang = arrays["body_ang_vel_w"]
    old_lin_max = float(np.nanmax(np.abs(old_lin)))
    old_ang_max = float(np.nanmax(np.abs(old_ang)))

    fps = _fps_value(arrays["fps"])
    body_lin_vel_w, body_ang_vel_w = infer_body_velocities(
        arrays["body_pos_w"],
        arrays["body_quat_w"],
        fps,
    )
    if body_lin_vel_w.shape != old_lin.shape or body_ang_vel_w.shape != old_ang.shape:
        raise ValueError(
            f"{path}: inferred velocity shape mismatch "
            f"{body_lin_vel_w.shape}/{body_ang_vel_w.shape} vs {old_lin.shape}/{old_ang.shape}"
        )
    if not np.isfinite(body_lin_vel_w).all() or not np.isfinite(body_ang_vel_w).all():
        raise ValueError(f"{path}: inferred velocity contains NaN/Inf")

    new_lin_max = float(np.nanmax(np.abs(body_lin_vel_w)))
    new_ang_max = float(np.nanmax(np.abs(body_ang_vel_w)))
    print(
        f"{path}: lin {old_lin_max:.6g}->{new_lin_max:.6g}, "
        f"ang {old_ang_max:.6g}->{new_ang_max:.6g}"
    )

    if dry_run:
        return False

    if backup_dir is not None:
        rel = path.relative_to(motion_dir)
        backup_path = backup_dir / rel
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup_path)

    arrays["body_lin_vel_w"] = body_lin_vel_w.astype(old_lin.dtype, copy=False)
    arrays["body_ang_vel_w"] = body_ang_vel_w.astype(old_ang.dtype, copy=False)

    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp_path, path)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--motion-dir",
        default="src/assets/motions/h2/amp",
        help="Directory containing H2 AMP NPZ files.",
    )
    parser.add_argument(
        "--backup-dir",
        default=None,
        help="Optional directory for backups before rewriting files.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print changes without writing files.")
    args = parser.parse_args()

    motion_dir = Path(args.motion_dir)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None
    files = sorted(motion_dir.rglob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No NPZ files found under {motion_dir}")

    changed = 0
    for path in files:
        if _rewrite_npz(path, motion_dir=motion_dir, backup_dir=backup_dir, dry_run=args.dry_run):
            changed += 1
    print(f"Processed {len(files)} files, rewrote {changed}.")


if __name__ == "__main__":
    main()
