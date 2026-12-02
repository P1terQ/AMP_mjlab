# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AMP_mjlab implements **Adversarial Motion Priors (AMP)** on top of the **mjlab** framework (MuJoCo-based simulation with Isaac Lab-style manager API). It trains a **unified policy** for the **Unitree G1 humanoid** that handles both locomotion (walk/run) and fall recovery in a single network. The AMP discriminator regularizes motion style from reference clips.

Deployment integration code lives in [ccrpRepo/wbc_fsm](https://github.com/ccrpRepo/wbc_fsm) under `MJAmp State`.

## Setup & Installation

```bash
conda activate mjlab
cd /path/to/AMP_mjlab
python -m pip install -e .
```

The vendored `rsl_rl/` library (v2.3.1, forked from RSL-RL) is installed alongside. Core runtime dependency is `mjlab==1.4.0`.

**Optional mjlab patch** (adds `history_ordering` option to observation manager — controls whether observation history is flattened by `time` or by `term`). If not applied, remove `history_ordering` configuration from the code:
```bash
cp mjlab_patch/mjlab/managers/observation_manager.py \
  <mjlab_site_packages>/mjlab/managers/observation_manager.py
```

## Common Commands

```bash
# List registered tasks
python scripts/list_envs.py --keyword AMP

# Training (AMP locomotion)
python scripts/train.py Unitree-G1-AMP-Flat --env.scene.num-envs=4096

# Training (whole-body tracking) — defaults to walk1_subject2.npz
python scripts/train.py Unitree-G1-WBT-Flat-Wo-State-Estimation --env.scene.num-envs=4096

# Training with a specific motion file (--motion-file works for WBT/shadowing/kungfubot)
python scripts/train.py Unitree-G1-WBT-Flat-Wo-State-Estimation \
  --motion-file src/assets/motions/g1/lafan_wbt/jumps1_subject1.npz \
  --env.scene.num-envs=4096

# Training (whole-body shadowing — 8-expert MoE actor, 10-frame future references)
python scripts/train.py Unitree-G1-WholeBody-Shadowing-Flat --env.scene.num-envs=4096

# Quick smoke test (0 iterations, 1 env, no GPU)
python scripts/train.py Unitree-G1-WholeBody-Shadowing-Flat \
  --motion-file src/assets/motions/g1/lafan_wbt/walk1_subject2.npz \
  --env.scene.num-envs=1 --agent.max-iterations=0 --gpu-ids None \
  --agent.run-name shadowing_smoke

# Multi-GPU training
python scripts/train.py Unitree-G1-AMP-Flat --env.scene.num-envs=4096 --gpu-ids=0,1

# Evaluation / ONNX export (ONNX export is enabled by default)
python scripts/play.py Unitree-G1-AMP-Flat \
  --checkpoint-file logs/rsl_rl/g1_amp_locomotion/<run>/model_<iter>.pt

# Motion data conversion
python scripts/csv_to_npz.py --help
python scripts/convert_pbhc_kungfu_npz.py --input-dir <src> --output-dir <dst>
# If home cache is read-only:
WARP_CACHE_PATH=/tmp/amp_mjlab_warp_cache python scripts/convert_pbhc_kungfu_npz.py ...

# One-file launcher scripts (edit constants at top of file, then run)
python scripts/train_shadowing.py
python scripts/train_kungfubot.py
```

No test suite or CI pipeline exists. Linting/formatting follows mjlab conventions (ruff).

**Training curve note**: Around 20k iterations, the policy often suddenly learns fall-recovery behavior, causing abrupt jumps in multiple logged metrics. This is expected, not a training failure.

**Log output paths** (checkpoints + TensorBoard):
- AMP: `logs/rsl_rl/g1_amp_locomotion/<timestamp_run>/`
- WBT: `logs/rsl_rl/g1_whole_body_tracking/<timestamp_run>/`
- Shadowing: `logs/rsl_rl/g1_whole_body_shadowing/<timestamp_run>/`
- KungfuBot: `logs/rsl_rl/g1_kungfubot_tracking/<timestamp_run>/`

## Architecture

### Registered Task IDs (11 total)

| Category | Task ID |
|----------|---------|
| AMP Locomotion | `Unitree-G1-AMP-Flat`, `Unitree-G1-AMP-Rough` |
| Whole-Body Tracking | `Unitree-G1-WBT-Flat`, `Unitree-G1-WBT-Flat-Wo-State-Estimation`, `Unitree-G1-WBT-ShortMotion-Uniform`, `Unitree-G1-WBT-ShortMotion-Uniform-Wo-State-Estimation`, `Unitree-G1-WBT-ShortMotion-Uniform-Perturb-Wo-State-Estimation` |
| Whole-Body Shadowing | `Unitree-G1-WholeBody-Shadowing-Flat`, `Unitree-G1-WholeBody-Shadowing-ShortMotion-Uniform` |
| KungfuBot Tracking | `Unitree-G1-KungfuBot-Flat` |

### Task Registration Flow

1. `src/tasks/__init__.py` auto-discovers task subpackages via `mjlab.tasks.registry.import_packages`
2. Each task's `config/g1/__init__.py` calls `register_mjlab_task()` binding task ID → env config + RL config + runner class
3. `scripts/train.py` imports `src.tasks` to populate the registry, then uses `tyro` CLI to select a task by name

### Runner Hierarchy

- `rsl_rl.runners.AmpOnPolicyRunner` — base AMP runner (discriminator training, AMP replay buffer, AMP reward)
- `src/tasks/amp_loco.rl.AMPOnPolicyRunner` — extends base, adds ONNX export with obs normalizer inlining
- `src/tasks/whole_body_tracking.rl.WholeBodyTrackingOnPolicyRunner` — used by WBT, shadowing, and kungfubot tasks

### Environment Config Hierarchy

- `mjlab.envs.ManagerBasedRlEnvCfg` — base from mjlab
- `src/tasks/amp_loco/amp_env_cfg.py:make_amp_env_cfg()` — factory creating base AMP config (observations, rewards, events, terminations, sensors)
- `src/tasks/amp_loco/config/g1/env_cfgs.py:g1_amp_rough_env_cfg()` — G1-specific overrides (robot model, body names, motion paths, contact sensors)

### Key MDP Modules (`src/tasks/amp_loco/mdp/`)

- **rewards.py** — Custom rewards (`track_anchor_linear_velocity`, `track_root_height`, `feet_slip`, `soft_landing`, `self_collision_cost`, etc.). All support delayed-env reward masking for recovery training.
- **events.py** — `MotionResetManager` singleton: loads motion NPZ data, handles delayed reset logic (splits envs into normal vs delay groups, samples recovery frames for delay envs)
- **terminations.py** — `DelayedTerminationManager` wrapper that delays termination for a configurable fraction of envs
- **observations.py** — Body pos/ori/vel in body frame
- **command.py** — Custom command terms
- **terrain.py** — Rough terrain config

### Design Patterns

- **Singleton MotionResetManager**: Global instance manages motion frame data across all envs; accessed via `MotionResetManager.instance()`
- **Delayed termination**: A fraction of envs don't reset on termination — they get a recovery window and are reset from recovery motion clips. This trains the unified locomotion+recovery policy.
- **AMP discriminator**: Separate network trained with expert (motion data) vs policy transitions, with gradient penalty
- **Anchor body**: Tracking reference point — `torso_link` for G1 full-body, `pelvis` for KungfuBot 23DoF. The MuJoCo/XML floating root is still `pelvis` regardless.
- **Shadowing task**: Uses 8-expert MoE actor-critic with 10-frame future references. Actor does NOT use `base_lin_vel`. Uses single-file `MotionCommand` loader (not a full InstinctMJ multi-motion `MotionReferenceManager` port).

### Observation Groups (AMP task)

- **actor**: proprioception (angular vel, gravity, command, joint pos/vel, last action) with 4-frame history
- **critic**: actor terms + linear velocity + full body positions/orientations with 4-frame history
- **amp**: body positions, orientations, linear/angular velocities (for discriminator)

### Motion Data

Reference motion clips are stored as `.npz` files under `src/assets/motions/g1/`:
- `amp/WalkandRun/` — 18 walk/run clips
- `amp/Recovery/` — 1 recovery clip
- `lafan_wbt/` — 14 LAFAN1 whole-body tracking clips (default for WBT/shadowing)
- `kungfubot/` — 7 KungfuBot retargeted clips
- `kungfu_wbt/` — 7 KungfuBot WBT clips
- `seed/` — 16 SEED dataset clips

WBT `.npz` files must contain: `fps`, `joint_pos`, `joint_vel`, `body_pos_w`, `body_quat_w`, `body_lin_vel_w`, `body_ang_vel_w`.

KungfuBot source `.npz` files contain `framerate`, `joint_names`, `joint_pos`, `base_pos_w`, `base_quat_w` — use `scripts/convert_pbhc_kungfu_npz.py` to convert to MJLab tracking format (selects 23DoF joints, converts root quaternions XYZW→WXYZ, replays FK through MuJoCo).

### Robot Assets

- **G1 29-DoF** (`src/assets/robots/unitree_g1/g1_constants.py`): Full humanoid, used by AMP/WBT/shadowing tasks
- **G1 23-DoF** (`src/assets/robots/unitree_g1/g1_23dof_constants.py`): Reduced DoF, used by KungfuBot task
- **H2** (`src/assets/robots/unitree_h2/`): Preliminary support
- MuJoCo XML models in `src/assets/robots/unitree_g1/xmls/`

### Vendored rsl_rl

The `rsl_rl/` directory is a modified fork of RSL-RL v2.3.1 with AMP-specific additions:
- `algorithms/amp_ppo.py` — AMP-PPO algorithm
- `modules/discriminator.py` — AMP discriminator network
- `modules/mixture_of_experts.py` — MoE actor (used by shadowing task)
- `runners/amp_on_policy_runner.py` — AMP training loop with replay buffer
- `utils/amp_loader.py` — Motion data loading utilities
