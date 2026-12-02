"""Evaluate local SEED WBT checkpoints without launching a viewer."""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

os.environ.setdefault("MPLCONFIGDIR", "/tmp/amp_mjlab_matplotlib")
os.environ.setdefault("WARP_CACHE_PATH", "/tmp/amp_mjlab_warp_cache")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import torch
import tyro

import mjlab.tasks  # noqa: F401
import src.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.tasks.tracking.mdp.metrics import (
  compute_ee_orientation_error,
  compute_ee_position_error,
  compute_joint_velocity_error,
  compute_mpkpe,
  compute_root_relative_mpkpe,
)
from mjlab.utils.torch import configure_torch_backends


DEFAULT_RUNS: tuple[str, ...] = (
  "logs/rsl_rl/g1_whole_body_tracking/2026-07-02_16-57-08_seed_wbt_uniform_itching_head",
  "logs/rsl_rl/g1_whole_body_tracking/2026-07-02_16-58-08_seed_wbt_uniform_i_got_this",
  "logs/rsl_rl/g1_whole_body_tracking/2026-07-02_16-58-53_seed_wbt_uniform_kneeling_down",
  "logs/rsl_rl/g1_whole_body_tracking/2026-07-02_16-59-51_seed_wbt_uniform_greetings_hat",
  "logs/rsl_rl/g1_whole_body_tracking/2026-07-02_17-00-12_seed_wbt_uniform_salute",
  "logs/rsl_rl/g1_whole_body_tracking/2026-07-02_17-32-11_seed_wbt_uniform_pertub_salute",
  "logs/rsl_rl/g1_whole_body_tracking/2026-07-02_17-32-50_seed_wbt_uniform_pertub_thinking",
  "logs/rsl_rl/g1_whole_body_tracking/2026-07-02_17-33-22_seed_wbt_uniform_pertub_itching_head",
  "logs/rsl_rl/g1_whole_body_tracking/2026-07-02_17-34-04_seed_wbt_uniform_pertub_kneeling_down",
)

NO_PERTURB_TASK = "Unitree-G1-WBT-ShortMotion-Uniform-Wo-State-Estimation"
PERTURB_TASK = "Unitree-G1-WBT-ShortMotion-Uniform-Perturb-Wo-State-Estimation"


@dataclass(frozen=True)
class EvalSeedRunsCfg:
  runs: tuple[str, ...] = DEFAULT_RUNS
  checkpoint: str = "model_10000.pt"
  num_repeats: int = 3
  device: str = "cpu"
  output_file: str | None = "logs/rsl_rl/g1_whole_body_tracking/seed_wbt_eval_summary.json"


def _read_text(path: Path) -> str:
  return path.read_text()


def _latest_checkpoint(run_dir: Path, checkpoint: str) -> Path:
  ckpt = run_dir / checkpoint
  if ckpt.exists():
    return ckpt
  matches = sorted(run_dir.glob("model_*.pt"))
  if not matches:
    raise FileNotFoundError(f"No checkpoints found in {run_dir}")

  def key(path: Path) -> int:
    match = re.search(r"model_(\d+)\.pt$", path.name)
    return int(match.group(1)) if match else -1

  return max(matches, key=key)


def _resolve_motion(run_dir: Path) -> Path:
  env_text = _read_text(run_dir / "params" / "env.yaml")
  matches = re.findall(r"^\s*motion_file:\s*(.+?)\s*$", env_text, flags=re.MULTILINE)
  if not matches:
    raise ValueError(f"No motion_file entry found in {run_dir / 'params' / 'env.yaml'}")
  configured = Path(matches[-1])
  candidates = [
    configured,
    PROJECT_ROOT / "src" / "assets" / "motions" / "g1" / "seed" / configured.name,
  ]
  if configured.name.endswith(".csv.npz"):
    candidates.append(
      PROJECT_ROOT
      / "src"
      / "assets"
      / "motions"
      / "g1"
      / "seed"
      / f"{configured.name.removesuffix('.csv.npz')}.npz"
    )
  if not configured.name.endswith(".csv.npz"):
    candidates.append(
      PROJECT_ROOT
      / "src"
      / "assets"
      / "motions"
      / "g1"
      / "seed"
      / f"{configured.stem}.csv.npz"
    )
  for candidate in candidates:
    if candidate.exists():
      return candidate.resolve()
  raise FileNotFoundError(f"Motion file not found for {run_dir}: {configured}")


def _is_perturb_run(run_dir: Path) -> bool:
  if "pertub" in run_dir.name or "perturb" in run_dir.name:
    return True
  env_text = _read_text(run_dir / "params" / "env.yaml")
  motion_block_match = re.search(
    r"(?ms)^  motion:\n(?P<body>.*?)(?:^curriculum:|\Z)",
    env_text,
  )
  if motion_block_match is None:
    return False
  motion_block = motion_block_match.group("body")
  return re.search(r"(?m)^    pose_range:\n      [a-z]", motion_block) is not None


def _make_env(
  task_id: str,
  motion_file: Path,
  device: str,
  perturb: bool,
) -> tuple[RslRlVecEnvWrapper, Any]:
  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)
  motion_cmd = env_cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.motion_file = str(motion_file)
  motion_cmd.sampling_mode = "start"
  env_cfg.scene.num_envs = 1
  env_cfg.auto_reset = False
  env_cfg.observations["actor"].enable_corruption = False
  env_cfg.events.pop("push_robot", None)
  if perturb:
    motion_cmd.pose_range = {
      "x": (-0.02, 0.02),
      "y": (-0.02, 0.02),
      "z": (-0.005, 0.005),
      "roll": (-0.03, 0.03),
      "pitch": (-0.03, 0.03),
      "yaw": (-0.05, 0.05),
    }
    motion_cmd.velocity_range = {
      "x": (-0.05, 0.05),
      "y": (-0.05, 0.05),
      "z": (-0.02, 0.02),
      "roll": (-0.05, 0.05),
      "pitch": (-0.05, 0.05),
      "yaw": (-0.1, 0.1),
    }
    motion_cmd.joint_position_range = (-0.03, 0.03)
  else:
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.joint_position_range = (0.0, 0.0)

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  return wrapped, agent_cfg


def _load_policy(
  env: RslRlVecEnvWrapper,
  agent_cfg: Any,
  task_id: str,
  checkpoint: Path,
  device: str,
):
  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  runner.load(str(checkpoint), load_optimizer=False)
  return runner.get_inference_policy(device=device)


def _rollout_once(
  run_dir: Path,
  checkpoint: Path,
  motion_file: Path,
  task_id: str,
  device: str,
  perturb: bool,
) -> dict[str, float | int | str | bool]:
  env, agent_cfg = _make_env(task_id, motion_file, device, perturb)
  policy = _load_policy(env, agent_cfg, task_id, checkpoint, device)
  command = cast(MotionCommand, env.unwrapped.command_manager.get_term("motion"))
  ee_body_names = env.unwrapped.cfg.terminations["ee_body_pos"].params["body_names"]
  motion_steps = int(command.motion.time_step_total)
  obs = env.get_observations()

  metrics: dict[str, list[torch.Tensor]] = {
    "mpkpe": [],
    "r_mpkpe": [],
    "joint_vel_error": [],
    "ee_pos_error": [],
    "ee_ori_error": [],
    "anchor_pos": [],
    "anchor_rot": [],
    "body_pos": [],
    "joint_pos": [],
  }
  reward_sum = 0.0
  done = False
  done_step = motion_steps
  done_terms: list[str] = []

  try:
    for step in range(motion_steps):
      ref = SimpleNamespace(
        num_envs=command.num_envs,
        device=command.device,
        cfg=command.cfg,
        body_pos_w=command.body_pos_w.clone(),
        body_pos_relative_w=command.body_pos_relative_w.clone(),
        body_quat_relative_w=command.body_quat_relative_w.clone(),
        joint_vel=command.joint_vel.clone(),
      )
      with torch.no_grad():
        actions = policy(obs)
      obs, reward, dones, _ = env.step(actions)
      reward_sum += float(reward.mean().detach().cpu())

      ref.robot_body_pos_w = command.robot_body_pos_w
      ref.robot_body_quat_w = command.robot_body_quat_w
      ref.robot_joint_vel = command.robot_joint_vel
      ref_command = cast(MotionCommand, ref)
      metrics["mpkpe"].append(compute_mpkpe(ref_command).detach())
      metrics["r_mpkpe"].append(compute_root_relative_mpkpe(ref_command).detach())
      metrics["joint_vel_error"].append(compute_joint_velocity_error(ref_command).detach())
      metrics["ee_pos_error"].append(
        compute_ee_position_error(ref_command, ee_body_names).detach()
      )
      metrics["ee_ori_error"].append(
        compute_ee_orientation_error(ref_command, ee_body_names).detach()
      )
      metrics["anchor_pos"].append(command.metrics["error_anchor_pos"].detach().clone())
      metrics["anchor_rot"].append(command.metrics["error_anchor_rot"].detach().clone())
      metrics["body_pos"].append(command.metrics["error_body_pos"].detach().clone())
      metrics["joint_pos"].append(command.metrics["error_joint_pos"].detach().clone())

      if bool(dones.bool().any().item()):
        done = True
        done_step = step + 1
        for term_name in env.unwrapped.termination_manager.active_terms:
          term = env.unwrapped.termination_manager.get_term(term_name)
          if bool(term.any().item()):
            done_terms.append(term_name)
        break
  finally:
    env.close()

  result: dict[str, float | int | str | bool] = {
    "run": run_dir.name,
    "task": task_id,
    "checkpoint": checkpoint.name,
    "motion": motion_file.name,
    "perturb_eval": perturb,
    "success": not done,
    "done_step": int(done_step),
    "motion_steps": motion_steps,
    "completion": float(done_step / motion_steps),
    "reward_sum": reward_sum,
    "done_terms": ",".join(done_terms),
  }
  for name, values in metrics.items():
    if values:
      stacked = torch.stack(values, dim=0)
      result[f"{name}_mean"] = float(stacked.mean().cpu())
      result[f"{name}_max"] = float(stacked.max().cpu())
  return result


def run_eval(cfg: EvalSeedRunsCfg) -> list[dict[str, float | int | str | bool]]:
  configure_torch_backends()
  results = []
  for run in cfg.runs:
    run_dir = (PROJECT_ROOT / run).resolve() if not Path(run).is_absolute() else Path(run)
    checkpoint = _latest_checkpoint(run_dir, cfg.checkpoint).resolve()
    motion_file = _resolve_motion(run_dir)
    task_id = PERTURB_TASK if _is_perturb_run(run_dir) else NO_PERTURB_TASK
    for perturb_eval in (False, True):
      repeats = cfg.num_repeats if perturb_eval else 1
      for repeat in range(repeats):
        print(
          f"[INFO] Evaluating {run_dir.name} repeat={repeat} "
          f"perturb_eval={perturb_eval}",
          flush=True,
        )
        result = _rollout_once(
          run_dir=run_dir,
          checkpoint=checkpoint,
          motion_file=motion_file,
          task_id=task_id,
          device=cfg.device,
          perturb=perturb_eval,
        )
        result["repeat"] = repeat
        results.append(result)
        print(
          "[RESULT] "
          f"{result['run']} perturb={perturb_eval} success={result['success']} "
          f"completion={result['completion']:.3f} "
          f"r_mpkpe={result.get('r_mpkpe_mean', float('nan')):.4f} "
          f"ee={result.get('ee_pos_error_mean', float('nan')):.4f} "
          f"terms={result['done_terms']}",
          flush=True,
        )
  if cfg.output_file:
    output_path = Path(cfg.output_file)
    if not output_path.is_absolute():
      output_path = PROJECT_ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
      json.dump(results, f, indent=2)
    print(f"[INFO] Wrote {output_path}")
  return results


def main() -> None:
  cfg = tyro.cli(EvalSeedRunsCfg)
  run_eval(cfg)


if __name__ == "__main__":
  main()
