"""Mirror augmentation for Unitree H2 AMP locomotion policies."""

from __future__ import annotations

from collections.abc import Sequence

import torch


H2_JOINT_NAMES: tuple[str, ...] = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_roll_joint",
  "left_ankle_pitch_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_roll_joint",
  "right_ankle_pitch_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "head_pitch_joint",
  "head_yaw_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)

H2_POLICY_FRAME_WIDTH = 102
H2_POLICY_HISTORY_LENGTH = 4
H2_POLICY_OBS_WIDTH = H2_POLICY_FRAME_WIDTH * H2_POLICY_HISTORY_LENGTH

_POLAR_VECTOR_SIGNS = (1.0, -1.0, 1.0)
_ANGULAR_VECTOR_SIGNS = (-1.0, 1.0, -1.0)
_COMMAND_SIGNS = (1.0, -1.0, -1.0)


def _joint_sign(joint_name: str) -> float:
  if any(token in joint_name for token in ("_roll_joint", "_yaw_joint")):
    return -1.0
  return 1.0


def _mirror_joint_map(joint_names: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
  name_to_index = {name: index for index, name in enumerate(joint_names)}
  indices: list[int] = []
  signs: list[float] = []
  for joint_name in joint_names:
    if joint_name.startswith("left_"):
      mirror_name = "right_" + joint_name[len("left_"):]
    elif joint_name.startswith("right_"):
      mirror_name = "left_" + joint_name[len("right_"):]
    else:
      mirror_name = joint_name
    indices.append(name_to_index[mirror_name])
    signs.append(_joint_sign(joint_name))
  return torch.tensor(indices, dtype=torch.long), torch.tensor(signs, dtype=torch.float32)


_H2_JOINT_MIRROR_INDICES, _H2_JOINT_MIRROR_SIGNS = _mirror_joint_map(H2_JOINT_NAMES)


def _as_device_tensor(values: Sequence[float], tensor: torch.Tensor) -> torch.Tensor:
  return torch.tensor(values, dtype=tensor.dtype, device=tensor.device)


def _mirror_joint_tensor(values: torch.Tensor) -> torch.Tensor:
  if values.shape[-1] != len(H2_JOINT_NAMES):
    raise ValueError(
      f"Expected {len(H2_JOINT_NAMES)} H2 joints, got tensor width {values.shape[-1]}."
    )
  indices = _H2_JOINT_MIRROR_INDICES.to(device=values.device)
  signs = _H2_JOINT_MIRROR_SIGNS.to(device=values.device, dtype=values.dtype)
  return values.index_select(-1, indices) * signs


def _mirror_vector(values: torch.Tensor, signs: Sequence[float]) -> torch.Tensor:
  if values.shape[-1] != len(signs):
    raise ValueError(f"Expected vector width {len(signs)}, got {values.shape[-1]}.")
  return values * _as_device_tensor(signs, values)


def _mirror_policy_frame(frame: torch.Tensor) -> torch.Tensor:
  if frame.shape[-1] != H2_POLICY_FRAME_WIDTH:
    raise ValueError(
      f"Expected H2 policy frame width {H2_POLICY_FRAME_WIDTH}, got {frame.shape[-1]}."
    )

  mirrored = frame.clone()
  offset = 0
  mirrored[..., offset:offset + 3] = _mirror_vector(
    frame[..., offset:offset + 3], _ANGULAR_VECTOR_SIGNS
  )
  offset += 3
  mirrored[..., offset:offset + 3] = _mirror_vector(
    frame[..., offset:offset + 3], _POLAR_VECTOR_SIGNS
  )
  offset += 3
  mirrored[..., offset:offset + 3] = _mirror_vector(
    frame[..., offset:offset + 3], _COMMAND_SIGNS
  )
  offset += 3
  mirrored[..., offset:offset + 31] = _mirror_joint_tensor(frame[..., offset:offset + 31])
  offset += 31
  mirrored[..., offset:offset + 31] = _mirror_joint_tensor(frame[..., offset:offset + 31])
  offset += 31
  mirrored[..., offset:offset + 31] = _mirror_joint_tensor(frame[..., offset:offset + 31])
  return mirrored


def _mirror_policy_obs(obs: torch.Tensor) -> torch.Tensor:
  if obs.shape[-1] != H2_POLICY_OBS_WIDTH:
    raise ValueError(
      f"Expected H2 policy obs width {H2_POLICY_OBS_WIDTH}, got {obs.shape[-1]}."
    )
  frames = obs.reshape(*obs.shape[:-1], H2_POLICY_HISTORY_LENGTH, H2_POLICY_FRAME_WIDTH)
  return _mirror_policy_frame(frames).reshape_as(obs)


def _group_term_blocks(env, group_name: str) -> list[tuple[str, list[slice]]]:
  if env is None:
    return []
  manager = getattr(env.unwrapped, "observation_manager", None)
  if manager is None:
    return []
  active_terms = getattr(manager, "active_terms", {})
  term_dims = getattr(manager, "group_obs_term_dim", {})
  group_cfg = getattr(manager, "cfg", {}).get(group_name)
  names = active_terms.get(group_name, [])
  dims = term_dims.get(group_name, [])
  history_length = int(getattr(group_cfg, "history_length", 0) or 0)
  time_ordered = (
    getattr(group_cfg, "history_ordering", "term") == "time" and history_length > 0
  )
  if not names or not dims or not time_ordered:
    return []

  widths: list[int] = []
  for dim in dims:
    term_dim = tuple(int(value) for value in dim)
    if len(term_dim) > 1 and term_dim[0] == history_length:
      term_dim = term_dim[1:]
    width = 1
    for value in term_dim:
      width *= int(value)
    widths.append(width)

  per_step_width = sum(widths)
  offsets: list[int] = []
  offset = 0
  for width in widths:
    offsets.append(offset)
    offset += width

  blocks: list[tuple[str, list[slice]]] = []
  for name, width, offset in zip(names, widths, offsets, strict=False):
    term_blocks = []
    for hist_idx in range(history_length):
      start = hist_idx * per_step_width + offset
      term_blocks.append(slice(start, start + width))
    blocks.append((name, term_blocks))
  return blocks


def _mirror_obs_terms(obs: torch.Tensor, env, obs_type: str) -> torch.Tensor:
  if obs_type == "critic":
    return obs.clone()

  group_name = "actor" if obs_type == "policy" else obs_type
  term_blocks = _group_term_blocks(env, group_name)
  if not term_blocks:
    if obs_type == "policy" and obs.shape[-1] == H2_POLICY_OBS_WIDTH:
      return _mirror_policy_obs(obs)
    mirrored = obs.clone()
    if obs.shape[-1] >= H2_POLICY_OBS_WIDTH:
      mirrored[..., :H2_POLICY_OBS_WIDTH] = _mirror_policy_obs(obs[..., :H2_POLICY_OBS_WIDTH])
      return mirrored
    raise ValueError(
      f"Cannot infer H2 mirror layout for obs_type={obs_type!r}, width={obs.shape[-1]}."
    )

  mirrored = obs.clone()
  for term_name, blocks in term_blocks:
    for block in blocks:
      values = obs[..., block]
      if term_name in ("base_ang_vel",):
        mirrored[..., block] = _mirror_vector(values, _ANGULAR_VECTOR_SIGNS)
      elif term_name in ("projected_gravity", "base_lin_vel"):
        mirrored[..., block] = _mirror_vector(values, _POLAR_VECTOR_SIGNS)
      elif term_name == "command":
        mirrored[..., block] = _mirror_vector(values, _COMMAND_SIGNS)
      elif term_name in ("joint_pos", "joint_vel", "actions"):
        mirrored[..., block] = _mirror_joint_tensor(values)
  return mirrored


def h2_amp_loco_symmetry(
  obs: torch.Tensor | None = None,
  actions: torch.Tensor | None = None,
  env=None,
  obs_type: str = "policy",
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
  """Return original and sagittal-mirrored H2 batches for RSL-RL symmetry.

  Critic-only privileged body-state terms are not mirrored here; for critic
  batches we duplicate the original observation to align with mirrored actor
  samples without fabricating partial privileged states.
  """
  mirrored_obs = None
  mirrored_actions = None

  if obs is not None:
    mirrored_obs = torch.cat((obs, _mirror_obs_terms(obs, env, obs_type)), dim=0)
  if actions is not None:
    mirrored_actions = torch.cat((actions, _mirror_joint_tensor(actions)), dim=0)

  return mirrored_obs, mirrored_actions
