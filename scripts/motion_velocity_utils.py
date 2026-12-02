"""Velocity reconstruction helpers for sampled motion trajectories."""

from __future__ import annotations

import numpy as np


def finite_difference(values: np.ndarray, dt: float) -> np.ndarray:
    """Return time derivative using central differences where possible."""
    values = np.asarray(values, dtype=np.float32)
    if values.shape[0] <= 1:
        return np.zeros_like(values, dtype=np.float32)
    edge_order = 2 if values.shape[0] > 2 else 1
    return np.gradient(values, dt, axis=0, edge_order=edge_order).astype(np.float32)


def normalize_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    """Normalize wxyz quaternions and keep neighboring samples sign-continuous."""
    quat = np.asarray(quat, dtype=np.float32).copy()
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    quat = quat / np.maximum(norm, 1.0e-8)

    flat = quat.reshape(quat.shape[0], -1, 4)
    for t in range(1, flat.shape[0]):
        flip = np.sum(flat[t - 1] * flat[t], axis=-1) < 0.0
        flat[t, flip] *= -1.0
    return quat


def quat_angular_velocity_wxyz(quat_wxyz: np.ndarray, dt: float) -> np.ndarray:
    """Compute world-frame angular velocity from body-to-world wxyz quaternions."""
    quat = normalize_quat_wxyz(quat_wxyz)
    ang_vel = np.zeros(quat.shape[:-1] + (3,), dtype=np.float32)
    if quat.shape[0] <= 1:
        return ang_vel

    if quat.shape[0] == 2:
        vel = _quat_delta_to_rotvec(quat[1], quat[0]) / dt
        ang_vel[0] = vel
        ang_vel[1] = vel
        return ang_vel.astype(np.float32)

    ang_vel[0] = _quat_delta_to_rotvec(quat[1], quat[0]) / dt
    ang_vel[-1] = _quat_delta_to_rotvec(quat[-1], quat[-2]) / dt
    ang_vel[1:-1] = _quat_delta_to_rotvec(quat[2:], quat[:-2]) / (2.0 * dt)
    return ang_vel.astype(np.float32)


def infer_body_velocities(
    body_pos_w: np.ndarray,
    body_quat_w: np.ndarray,
    fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Infer world-frame body linear and angular velocities from pose samples."""
    dt = 1.0 / float(fps)
    return finite_difference(body_pos_w, dt), quat_angular_velocity_wxyz(body_quat_w, dt)


def _quat_delta_to_rotvec(next_quat: np.ndarray, prev_quat: np.ndarray) -> np.ndarray:
    delta = _quat_mul(next_quat, _quat_conjugate(prev_quat))
    delta = delta / np.maximum(np.linalg.norm(delta, axis=-1, keepdims=True), 1.0e-8)
    delta = np.where(delta[..., :1] < 0.0, -delta, delta)

    w = np.clip(delta[..., 0], -1.0, 1.0)
    v = delta[..., 1:4]
    v_norm = np.linalg.norm(v, axis=-1)
    angle = 2.0 * np.arctan2(v_norm, w)
    scale = np.divide(angle, v_norm, out=np.full_like(angle, 2.0), where=v_norm > 1.0e-8)
    return (v * scale[..., None]).astype(np.float32)


def _quat_conjugate(quat: np.ndarray) -> np.ndarray:
    result = quat.copy()
    result[..., 1:4] *= -1.0
    return result


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )
