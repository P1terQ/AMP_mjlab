"""Validate H2 AMP NPZ motion files before training.

This script is read-only. It checks the fields used by AMP reset and
discriminator observations, then reports files/frames with non-finite or
outlier values.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


REQUIRED_KEYS = (
    "fps",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
    "joint_pos",
    "joint_vel",
)


def _as_float(value: np.ndarray) -> float:
    return float(np.asarray(value).reshape(-1)[0])


def _first_bad_index(mask: np.ndarray) -> tuple[int, ...]:
    indices = np.argwhere(mask)
    if indices.size == 0:
        return ()
    return tuple(int(v) for v in indices[0])


def _finite_range(array: np.ndarray) -> tuple[float, float]:
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan"), float("nan")
    return float(np.min(finite)), float(np.max(finite))


def _report_array(path: Path, key: str, array: np.ndarray) -> int:
    issues = 0
    finite = np.isfinite(array)
    if not finite.all():
        first = _first_bad_index(~finite)
        mn, mx = _finite_range(array)
        print(
            f"[BAD] {path}: {key} has {np.size(array) - int(np.count_nonzero(finite))} "
            f"NaN/Inf values, first_index={first}, finite_range=({mn:.6g}, {mx:.6g})"
        )
        issues += 1
    return issues


def _report_outlier(
    path: Path,
    key: str,
    array: np.ndarray,
    *,
    threshold: float,
) -> int:
    abs_array = np.abs(array)
    max_value = float(np.nanmax(abs_array))
    if max_value <= threshold:
        return 0
    first = _first_bad_index(abs_array > threshold)
    print(
        f"[WARN] {path}: {key} max_abs={max_value:.6g} exceeds {threshold:.6g}, "
        f"first_index={first}"
    )
    return 1


def validate_file(
    path: Path,
    *,
    root_height_min: float,
    root_height_max: float,
    quat_norm_tol: float,
    body_lin_vel_max: float,
    body_ang_vel_max: float,
    joint_vel_max: float,
) -> tuple[int, int]:
    errors = 0
    warnings = 0
    with np.load(path, allow_pickle=True) as data:
        missing = [key for key in REQUIRED_KEYS if key not in data.files]
        if missing:
            print(f"[BAD] {path}: missing keys: {missing}")
            return 1, 0

        arrays = {key: data[key] for key in REQUIRED_KEYS}

    for key, array in arrays.items():
        errors += _report_array(path, key, np.asarray(array))

    if errors:
        return errors, warnings

    fps = _as_float(arrays["fps"])
    if fps <= 0:
        print(f"[BAD] {path}: fps must be positive, got {fps}")
        errors += 1

    body_pos_w = np.asarray(arrays["body_pos_w"])
    body_quat_w = np.asarray(arrays["body_quat_w"])
    body_lin_vel_w = np.asarray(arrays["body_lin_vel_w"])
    body_ang_vel_w = np.asarray(arrays["body_ang_vel_w"])
    joint_pos = np.asarray(arrays["joint_pos"])
    joint_vel = np.asarray(arrays["joint_vel"])

    if body_pos_w.ndim != 3 or body_pos_w.shape[-1] != 3:
        print(f"[BAD] {path}: body_pos_w shape should be (T, B, 3), got {body_pos_w.shape}")
        errors += 1
    if body_quat_w.ndim != 3 or body_quat_w.shape[-1] != 4:
        print(f"[BAD] {path}: body_quat_w shape should be (T, B, 4), got {body_quat_w.shape}")
        errors += 1
    if body_lin_vel_w.shape != body_pos_w.shape:
        print(f"[BAD] {path}: body_lin_vel_w shape {body_lin_vel_w.shape} != body_pos_w {body_pos_w.shape}")
        errors += 1
    if body_ang_vel_w.shape != body_pos_w.shape:
        print(f"[BAD] {path}: body_ang_vel_w shape {body_ang_vel_w.shape} != body_pos_w {body_pos_w.shape}")
        errors += 1
    if joint_pos.shape != joint_vel.shape:
        print(f"[BAD] {path}: joint_pos shape {joint_pos.shape} != joint_vel {joint_vel.shape}")
        errors += 1
    if errors:
        return errors, warnings

    root_height = body_pos_w[:, 0, 2]
    low = root_height < root_height_min
    high = root_height > root_height_max
    if low.any() or high.any():
        first = _first_bad_index(low | high)
        print(
            f"[WARN] {path}: root height range=({np.min(root_height):.6g}, {np.max(root_height):.6g}) "
            f"outside [{root_height_min:.6g}, {root_height_max:.6g}], first_index={first}"
        )
        warnings += 1

    quat_norm = np.linalg.norm(body_quat_w, axis=-1)
    quat_bad = np.abs(quat_norm - 1.0) > quat_norm_tol
    if quat_bad.any():
        first = _first_bad_index(quat_bad)
        print(
            f"[WARN] {path}: quat norm range=({np.min(quat_norm):.6g}, {np.max(quat_norm):.6g}) "
            f"outside 1 +/- {quat_norm_tol:.6g}, first_index={first}"
        )
        warnings += 1

    warnings += _report_outlier(path, "body_lin_vel_w", body_lin_vel_w, threshold=body_lin_vel_max)
    warnings += _report_outlier(path, "body_ang_vel_w", body_ang_vel_w, threshold=body_ang_vel_max)
    warnings += _report_outlier(path, "joint_vel", joint_vel, threshold=joint_vel_max)

    print(
        f"[OK] {path}: frames={joint_pos.shape[0]}, joints={joint_pos.shape[1]}, "
        f"bodies={body_pos_w.shape[1]}, fps={fps:g}"
    )
    return errors, warnings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--motion-dir",
        default="src/assets/motions/h2/amp/WalkandRun",
        help="Directory containing H2 WalkandRun AMP NPZ files.",
    )
    parser.add_argument("--root-height-min", type=float, default=0.35)
    parser.add_argument("--root-height-max", type=float, default=1.6)
    parser.add_argument("--quat-norm-tol", type=float, default=1e-3)
    parser.add_argument("--body-lin-vel-max", type=float, default=20.0)
    parser.add_argument("--body-ang-vel-max", type=float, default=50.0)
    parser.add_argument("--joint-vel-max", type=float, default=80.0)
    args = parser.parse_args()

    motion_dir = Path(args.motion_dir)
    files = sorted(motion_dir.rglob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No NPZ files found under {motion_dir}")

    total_errors = 0
    total_warnings = 0
    for path in files:
        errors, warnings = validate_file(
            path,
            root_height_min=args.root_height_min,
            root_height_max=args.root_height_max,
            quat_norm_tol=args.quat_norm_tol,
            body_lin_vel_max=args.body_lin_vel_max,
            body_ang_vel_max=args.body_ang_vel_max,
            joint_vel_max=args.joint_vel_max,
        )
        total_errors += errors
        total_warnings += warnings

    print(
        f"Checked {len(files)} files. errors={total_errors}, warnings={total_warnings}."
    )
    if total_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
