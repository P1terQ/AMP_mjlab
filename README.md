# AMP_mjlab

[中文 README](README_zh.md)

Deployment integration code is in [ccrpRepo/wbc_fsm](https://github.com/ccrpRepo/wbc_fsm), under `MJAmp State`.

G1 AMP motion control project built on top of mjlab + rsl_rl.

Key features of this repository:

- A single policy learns both locomotion (walk/run) and recovery (fall-and-get-up)
- AMP discriminator regularizes motion style and priors
- Training and deployment pipelines are consistent, with direct ONNX policy export support

## Core Idea

Instead of training separate policies for locomotion and recovery and switching between them, this project learns both capabilities in one unified policy.

Implementation highlights:

- Motion data split:
  - Walk/Run data: `src/assets/motions/g1/amp/WalkandRun`
  - Recovery data: `src/assets/motions/g1/amp/Recovery`
- Delayed termination/reset:
  - A subset of environments does not reset immediately after termination
  - These environments receive a recovery window and reset states sampled from recovery clips
- Unified AMP training:
  - One actor-critic + One AMP discriminator
  - Velocity tracking, perturbation robustness, and recovery are learned together

This reduces discontinuities caused by policy switching and yields more consistent behavior.

## Requirements

- Linux
- Python 3.11 (recommended)
- Working MuJoCo and GPU driver setup

The repository includes motion data and robot mesh assets. They are required by
the bundled tasks and add several hundred megabytes to a checkout. If the
company Git server supports Git LFS, enable it before the first push:

```bash
git lfs install
git lfs track "*.npz" "*.stl" "*.STL"
git add .gitattributes
```

Do not commit training logs, checkpoints, ONNX exports, or local caches; these
are covered by `.gitignore` and should be stored in the experiment/artifact
system instead.

## Quick Start

### 1. Install

```bash
conda activate mjlab
cd AMP_mjlab
python -m pip install -e .
```

### 2. Apply mjlab Patch (Optional)

If you do not apply this patch, remove `history_ordering` configuration from the code.

What this patch does:

- It adds an option for how observation history is flattened: by time (`time`) or by term (`term`).
- Default mjlab behavior supports only `term` ordering.

Patch file:

- `mjlab_patch/mjlab/managers/observation_manager.py`

Example command:

```bash
cp mjlab_patch/mjlab/managers/observation_manager.py \
  <path-to-your-python-env>/lib/python3.11/site-packages/mjlab/managers/observation_manager.py
```

### 3. List Available Tasks

```bash
python scripts/list_envs.py --keyword AMP
```

Main tasks:

- `Unitree-G1-AMP-Rough`
- `Unitree-G1-AMP-Flat`
- `Unitree-G1-WBT-Flat`
- `Unitree-G1-WBT-Flat-Wo-State-Estimation`
- `Unitree-G1-WholeBody-Shadowing-Flat`
- `Unitree-G1-KungfuBot-Flat`

## Training

```bash
python scripts/train.py Unitree-G1-AMP-Flat --env.scene.num-envs=4096
```

Logs are saved by default to:

- `logs/rsl_rl/g1_amp_locomotion/<time_stamp_run>/`

Whole-body tracking / BeyondMimic-style training defaults to the bundled `walk1_subject2.npz` motion:

```bash
python scripts/train.py Unitree-G1-WBT-Flat-Wo-State-Estimation \
  --env.scene.num-envs=4096
```

To switch to another bundled WBT motion:

```bash
python scripts/train.py Unitree-G1-WBT-Flat-Wo-State-Estimation \
  --motion-file src/assets/motions/g1/wbt/jumps1_subject1.npz \
  --env.scene.num-envs=4096
```

Logs are saved by default to:

- `logs/rsl_rl/g1_whole_body_tracking/<time_stamp_run>/`

InstinctMJ-style whole-body shadowing keeps the AMP_mjlab WBT motion pipeline,
but changes the actor observations to 10-frame future references and uses an
8-expert MoE actor-critic. The actor does not use `base_lin_vel`.

Train with the default bundled WBT motion:

```bash
python scripts/train.py Unitree-G1-WholeBody-Shadowing-Flat \
  --env.scene.num-envs=4096 \
  --agent.run-name wholebody_shadowing_walk1subject2
```

Train with an explicit single motion file:

```bash
python scripts/train.py Unitree-G1-WholeBody-Shadowing-Flat \
  --motion-file src/assets/motions/g1/wbt/walk1_subject2.npz \
  --env.scene.num-envs=4096 \
  --agent.run-name wholebody_shadowing_walk1subject2
```

You can also edit the constants in `scripts/train_shadowing.py` and run:

```bash
python scripts/train_shadowing.py
```

Quick initialization check:

```bash
python scripts/train.py Unitree-G1-WholeBody-Shadowing-Flat \
  --motion-file src/assets/motions/g1/wbt/walk1_subject2.npz \
  --env.scene.num-envs=1 \
  --agent.max-iterations=0 \
  --gpu-ids None \
  --agent.run-name shadowing_smoke
```

Logs are saved by default to:

- `logs/rsl_rl/g1_whole_body_shadowing/<time_stamp_run>/`

Important implementation detail:

- The MuJoCo/XML floating root is still the root body defined by the XML, usually `pelvis`.
- The tracking anchor used for imitation/reference observations and rewards is `torso_link`.
- This task currently uses AMP_mjlab's single-file `MotionCommand` loader. It is not a full
  InstinctMJ multi-motion `MotionReferenceManager` port.

PBHC/KungfuBot-style tracking uses the AMP_mjlab MJLab/MuJoCo simulator but keeps
the old KungfuBot route closer than WBT:

- G1 23DoF XML, with `pelvis` as the tracking anchor/root.
- Actor observations are proprioception + `ref_motion_phase` + 4-frame history.
- Critic and rewards still use the reference motion body/joint targets.
- The default motion is `src/assets/motions/g1/kungfubot/Hooks_punch_retargeted_23dof.npz`.

Convert PBHC BeyondMimic-format KungfuBot motions first:

```bash
WARP_CACHE_PATH=/tmp/amp_mjlab_warp_cache \
python scripts/convert_pbhc_kungfu_npz.py \
  --input-dir <PBHC_REPO>/example/kungfu_motion_data_beyondmimic \
  --output-dir src/assets/motions/g1/kungfubot \
  --device cpu
```

Train the converted hooks-punch task:

```bash
python scripts/train.py Unitree-G1-KungfuBot-Flat \
  --motion-file src/assets/motions/g1/kungfubot/Hooks_punch_retargeted_23dof.npz \
  --env.scene.num-envs=4096 \
  --agent.run-name kungfubot_hooks_punch
```

You can also edit the constants in `scripts/train_kungfubot.py` and run:

```bash
python scripts/train_kungfubot.py
```

Logs are saved by default to:

- `logs/rsl_rl/g1_kungfubot_tracking/<time_stamp_run>/`

## Training Curve Note (Important)

- Around `2w` iterations (about 20k), the policy often suddenly learns fall-recovery behavior.
- As a result, multiple metrics in `logs` may show abrupt jumps. This is expected and not necessarily a training failure.

![Training log transition example](logs.png)

## Evaluation and Visualization

Replay with a trained checkpoint:

```bash
python scripts/play.py Unitree-G1-AMP-Rough \
  --checkpoint-file logs/rsl_rl/g1_amp_locomotion/<run_dir>/model_<iter>.pt
```

Replay a trained whole-body tracking checkpoint:

```bash
python scripts/play.py Unitree-G1-WBT-Flat-Wo-State-Estimation \
  --checkpoint-file logs/rsl_rl/g1_whole_body_tracking/<run_dir>/model_<iter>.pt
```

Replay a trained whole-body shadowing checkpoint:

```bash
python scripts/play.py Unitree-G1-WholeBody-Shadowing-Flat \
  --checkpoint-file logs/rsl_rl/g1_whole_body_shadowing/<run_dir>/model_<iter>.pt \
  --motion-file src/assets/motions/g1/wbt/walk1_subject2.npz
```

Replay a trained KungfuBot checkpoint:

```bash
python scripts/play.py Unitree-G1-KungfuBot-Flat \
  --checkpoint-file logs/rsl_rl/g1_kungfubot_tracking/<run_dir>/model_<iter>.pt \
  --motion-file src/assets/motions/g1/kungfubot/Hooks_punch_retargeted_23dof.npz
```

Note: ONNX export is enabled by default in both training and play workflows.

## Motion Data Preparation

CSV-to-NPZ conversion script:

```bash
python scripts/csv_to_npz.py --help
```

Recommended data layout:

- Raw CSV: `motion_data_csv/amp`
- Converted NPZ: `src/assets/motions/g1/amp/WalkandRun` and `src/assets/motions/g1/amp/Recovery`
- WBT reference motions: `src/assets/motions/g1/wbt`
- Converted KungfuBot motions: `src/assets/motions/g1/kungfubot`

WBT `.npz` files must contain `fps`, `joint_pos`, `joint_vel`, `body_pos_w`, `body_quat_w`, `body_lin_vel_w`, and `body_ang_vel_w`. This repository bundles:

- `src/assets/motions/g1/wbt/walk1_subject2.npz`
- `src/assets/motions/g1/wbt/dance1_subject1.npz`
- `src/assets/motions/g1/wbt/jumps1_subject1.npz`

PBHC/KungfuBot source `.npz` files usually contain `framerate`, `joint_names`,
`joint_pos`, `base_pos_w`, and `base_quat_w`. Use
`scripts/convert_pbhc_kungfu_npz.py` to select the 23DoF joints, convert root
quaternions from XYZW to WXYZ, replay FK through MuJoCo, and write MJLab tracking
fields. If your home cache is read-only, set `WARP_CACHE_PATH=/tmp/amp_mjlab_warp_cache`.

## Repository Structure

- `src/tasks/amp_loco`: AMP locomotion/recovery task implementation
- `src/tasks/whole_body_tracking`: MJLab-native G1 whole-body tracking task interface
- `src/tasks/whole_body_shadowing`: WBT-based InstinctMJ-style whole-body shadowing task
- `src/tasks/kungfubot_tracking`: PBHC/KungfuBot-style 23DoF tracking task
- `src/tasks/amp_loco/config/g1`: G1 task registration, env configs, RL configs
- `src/tasks/amp_loco/mdp`: rewards, observations, events, termination logic
- `scripts/train.py`: training entry point
- `scripts/train_shadowing.py`: one-file whole-body shadowing training launcher
- `scripts/train_kungfubot.py`: one-file KungfuBot tracking training launcher
- `scripts/play.py`: playback entry point
- `scripts/csv_to_npz.py`: motion data conversion tool
- `scripts/convert_pbhc_kungfu_npz.py`: PBHC KungfuBot motion conversion tool
- `mjlab_patch`: required local patch for mjlab

## Highlights

- One policy unifies walk/run and recovery skills
- AMP + velocity objective jointly optimize style and task performance
- Delayed reset with recovery sampling explicitly improves recovery ability
- End-to-end pipeline supports ONNX export for deployment

## Acknowledgements

- Thanks to [unitreerobotics/unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) for open-sourcing their work and inspiration.
- Thanks to [Open-X-Humanoid/TienKung-Lab](https://github.com/Open-X-Humanoid/TienKung-Lab); the rsl_rl AMP part in this project references their implementation.
