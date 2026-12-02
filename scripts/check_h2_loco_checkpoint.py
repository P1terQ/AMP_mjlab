"""Validate finite values and deployment dimensions in an H2-Loco checkpoint.

Only run this script on trusted checkpoints: loading a PyTorch checkpoint may
execute pickled code. The checkpoint is read but never modified.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch


EXPECTED_ACTOR_OBS = 408
EXPECTED_CRITIC_OBS = 924
EXPECTED_ACTIONS = 31
EXPECTED_AMP_OBS = 210


def _non_finite_tensor_paths(value: Any, prefix: str) -> list[str]:
    failures: list[str] = []
    if isinstance(value, torch.Tensor):
        if value.is_floating_point() and not torch.isfinite(value).all():
            failures.append(prefix)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            failures.extend(_non_finite_tensor_paths(item, f"{prefix}.{key}"))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            failures.extend(_non_finite_tensor_paths(item, f"{prefix}[{index}]"))
    return failures


def _check_shape(
    errors: list[str],
    state_dict: Mapping[str, Any],
    key: str,
    expected: tuple[int, ...],
) -> None:
    value = state_dict.get(key)
    if not isinstance(value, torch.Tensor):
        errors.append(f"missing tensor {key!r}")
    elif tuple(value.shape) != expected:
        errors.append(f"{key} shape={tuple(value.shape)}, expected={expected}")


def validate_checkpoint(path: Path) -> list[str]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    errors: list[str] = []

    model = checkpoint.get("model_state_dict")
    discriminator = checkpoint.get("discriminator_state_dict")
    optimizer = checkpoint.get("optimizer_state_dict")
    if not isinstance(model, Mapping):
        errors.append("missing model_state_dict")
    else:
        _check_shape(
            state_dict=model,
            errors=errors,
            key="actor.0.weight",
            expected=(512, EXPECTED_ACTOR_OBS),
        )
        _check_shape(
            state_dict=model,
            errors=errors,
            key="actor.6.bias",
            expected=(EXPECTED_ACTIONS,),
        )
        errors.extend(_non_finite_tensor_paths(model, "model_state_dict"))

    if not isinstance(discriminator, Mapping):
        errors.append("missing discriminator_state_dict")
    else:
        _check_shape(
            state_dict=discriminator,
            errors=errors,
            key="trunk.0.weight",
            expected=(1024, 2 * EXPECTED_AMP_OBS),
        )
        errors.extend(_non_finite_tensor_paths(discriminator, "discriminator_state_dict"))

    if not isinstance(optimizer, Mapping):
        errors.append("missing optimizer_state_dict")
    else:
        errors.extend(_non_finite_tensor_paths(optimizer, "optimizer_state_dict"))

    normalizer_shapes = {
        "obs_norm_state_dict": (1, EXPECTED_ACTOR_OBS),
        "privileged_obs_norm_state_dict": (1, EXPECTED_CRITIC_OBS),
    }
    for key, expected_shape in normalizer_shapes.items():
        normalizer = checkpoint.get(key)
        if not isinstance(normalizer, Mapping):
            errors.append(f"missing {key}")
            continue
        for statistic in ("_mean", "_var", "_std"):
            _check_shape(
                state_dict=normalizer,
                errors=errors,
                key=statistic,
                expected=expected_shape,
            )
        errors.extend(_non_finite_tensor_paths(normalizer, key))

    amp_normalizer = checkpoint.get("amp_normalizer")
    if amp_normalizer is None:
        errors.append("missing amp_normalizer")
    else:
        mean_value = getattr(amp_normalizer, "mean", None)
        var_value = getattr(amp_normalizer, "var", None)
        count_value = getattr(amp_normalizer, "count", None)
        if mean_value is None:
            errors.append("amp_normalizer.mean is missing")
        else:
            mean = np.asarray(mean_value)
            if mean.shape != (EXPECTED_AMP_OBS,):
                errors.append(
                    f"amp_normalizer.mean shape={mean.shape}, expected={(EXPECTED_AMP_OBS,)}"
                )
            if not np.isfinite(mean).all():
                errors.append("amp_normalizer.mean contains NaN/Inf")
        if var_value is None:
            errors.append("amp_normalizer.var is missing")
        else:
            var = np.asarray(var_value)
            if var.shape != (EXPECTED_AMP_OBS,):
                errors.append(
                    f"amp_normalizer.var shape={var.shape}, expected={(EXPECTED_AMP_OBS,)}"
                )
            if not np.isfinite(var).all() or np.any(var < 0.0):
                errors.append("amp_normalizer.var contains NaN/Inf or negative values")
        try:
            count = float(count_value)
        except (TypeError, ValueError):
            count = float("nan")
        if not np.isfinite(count) or count <= 0.0:
            errors.append(f"amp_normalizer.count is invalid: {count_value}")

    iteration = checkpoint.get("iter", "unknown")
    print(f"Checkpoint: {path}")
    print(f"Iteration: {iteration}")
    print(f"Actor: {EXPECTED_ACTOR_OBS} observations -> {EXPECTED_ACTIONS} actions")
    print(f"AMP observation: {EXPECTED_AMP_OBS} ({2 * EXPECTED_AMP_OBS} discriminator inputs)")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Trusted H2-Loco model_*.pt checkpoint.")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    errors = validate_checkpoint(args.checkpoint)
    if errors:
        for error in errors:
            print(f"[BAD] {error}")
        raise SystemExit(1)
    print("[OK] All checked tensors and normalizers are finite.")


if __name__ == "__main__":
    main()
