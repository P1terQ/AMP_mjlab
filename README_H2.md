# H2 Workflow Quick Reference

This file records common H2 commands for motion conversion, data checks,
training, resume, playback, and replay. Run commands from the repository root.

## Environment

```bash
conda activate g1_mjlab
python -m pip install -e .
```

List registered H2 and AMP tasks:

```bash
python scripts/list_envs.py --keyword H2
python scripts/list_envs.py --keyword AMP
```

Main H2 task IDs:

- `Unitree-H2-WBT-Flat`
- `Unitree-H2-WBT-Flat-Wo-State-Estimation`
- `Unitree-H2-WBT-ShortMotion-Uniform`
- `Unitree-H2-WBT-ShortMotion-Uniform-Wo-State-Estimation`
- `Unitree-H2-AMP-Rough`
- `Unitree-H2-AMP-Flat`
- `Unitree-H2-AMP-Flat-Loco`

## Retargeted Motion Conversion

Convert SOMA-retargeted H2 CSV files to NPZ:

```bash
python scripts/soma_csv_to_npz_h2.py \
  --input-dir src/assets/motions/h2/amp/seed-walk \
  --output-dir src/assets/motions/h2/amp/WalkandRun
```

Convert a single SOMA CSV:

```bash
python scripts/soma_csv_to_npz_h2.py \
  --input-file src/assets/motions/h2/amp/seed-walk/example.csv \
  --output-dir src/assets/motions/h2/amp/WalkandRun
```

Convert GMR PKL recovery data:

```bash
python scripts/gmr_pkl_to_npz_h2.py \
  --input-file src/assets/motions/h2/amp/recovery/example.pkl \
  --output-dir src/assets/motions/h2/amp/Recovery
```

## AMP Motion Data Checks

Repair body velocity fields after conversion:

```bash
python scripts/fix_h2_npz_velocities.py \
  --motion-dir src/assets/motions/h2/amp/WalkandRun \
  --backup-dir /tmp/h2_amp_npz_backup
```

Validate WalkandRun NPZ files before training:

```bash
python scripts/check_h2_amp_npz.py \
  --motion-dir src/assets/motions/h2/amp/WalkandRun
```

For a read-only velocity repair preview:

```bash
python scripts/fix_h2_npz_velocities.py \
  --motion-dir src/assets/motions/h2/amp/WalkandRun \
  --dry-run
```

## WBT Replay And Training

Replay an H2 WBT NPZ directly in MuJoCo:

```bash
python scripts/replay_wbt_npz.py \
  --task Unitree-H2-WBT-ShortMotion-Uniform-Wo-State-Estimation \
  --motion-file src/assets/motions/h2/soma/npz/example.npz
```

Check motion FK without opening a viewer:

```bash
python scripts/replay_wbt_npz.py \
  --task Unitree-H2-WBT-ShortMotion-Uniform-Wo-State-Estimation \
  --motion-file src/assets/motions/h2/soma/npz/example.npz \
  --check-only
```

Train H2 WBT on a motion file:

Unitree-H2-WBT-Flat-Wo-State-Estimation

```bash
python scripts/train.py Unitree-H2-WBT-ShortMotion-Uniform-Wo-State-Estimation \
  --motion-file src/assets/motions/h2/soma/npz/example.npz \
  --env.scene.num_envs=4096 \
  --gpu-ids=[1] \
  --agent.run_name=h2-wbt-test
```

Play a trained H2 WBT checkpoint:

```bash
python scripts/play.py Unitree-H2-WBT-ShortMotion-Uniform-Wo-State-Estimation \
  --checkpoint-file logs/rsl_rl/h2_whole_body_tracking/<run>/model_*.pt \
  --motion-file src/assets/motions/h2/soma/npz/example.npz
```

## AMP Locomotion Training

Train locomotion-only AMP. This is the preferred H2 walking/running task when
recovery is not needed:

```bash
python scripts/train.py Unitree-H2-AMP-Flat-Loco \
  --env.scene.num_envs=4096 \
  --gpu-ids=[1] \
  --agent.run_name=h2-loco-test
```

Start a new baseline run without loading a previous policy, discriminator,
optimizer, or normalizer:

```bash
python scripts/train.py Unitree-H2-AMP-Flat-Loco \
  --env.scene.num-envs=4096 \
  --gpu-ids=[1] \
  --agent.resume=False \
  --agent.max-iterations=10001 \
  --agent.run-name=h2-loco-baseline
```

Do not add delay, gain, mass, or command curriculum randomization to this
baseline. The task already uses observation noise, foot friction in
`0.3-1.2`, encoder bias in `+/-0.015 rad`, torso COM offsets, and a weak push
every `3-6 s`. Its command ranges remain `x=(-1.5, 3.0)`, `y=(-1.0, 1.0)`,
and `yaw=(-1.57, 1.57)`.

Review the first `5k-10k` iterations in TensorBoard before extending the run.
Episode length, root-height reward, and body-angular-velocity reward should
improve while `bad_orientation` and `bad_base_height` decrease. Velocity
tracking, foot slip, and action rate should not regress materially. Confirm
that `Loss/amp`, `Loss/amp_grad_pen`, and the normalizer remain finite, and
that `Loss/skipped_non_finite_batches` stays at zero. Compare playbacks at
iterations `20000`, `40000`, and `60000` before selecting a deployment model.

Check policy, discriminator, optimizer, and normalizer values in a checkpoint:

```bash
python scripts/check_h2_loco_checkpoint.py \
  logs/rsl_rl/h2_amp_locomotion_only/<run>/model_10000.pt
```

Resume a locomotion-only run:

```bash
python scripts/train.py Unitree-H2-AMP-Flat-Loco \
  --agent.resume=True \
  --agent.load-run=<run_dir_name> \
  --agent.load-checkpoint=model_40000.pt \
  --env.scene.num_envs=4096 \
  --gpu-ids=[1] \
  --agent.run_name=<new_run_name>
```

Use `--agent.load-run` with the run directory name only, for example
`2026-07-22_18-07-53_722-lr1e-3-initstd0.5`, not the absolute path.

Play a locomotion-only checkpoint:

```bash
python scripts/play.py Unitree-H2-AMP-Flat-Loco \
  --checkpoint-file logs/rsl_rl/h2_amp_locomotion_only/<run>/model_*.pt
```

If native GLFW viewer fails on a server, use Viser:

```bash
python scripts/play.py Unitree-H2-AMP-Flat-Loco \
  --checkpoint-file logs/rsl_rl/h2_amp_locomotion_only/<run>/model_*.pt \
  --viewer viser
```

## H2 Locomotion Deployment Contract

The locomotion policy runs at 50 Hz (`0.005 s` physics timestep with a
decimation of 4), takes a 408-element observation, and returns 31 actions.
Each of the four history frames contains 102 values in this order:

1. body angular velocity (3)
2. projected gravity (3)
3. velocity command (3)
4. joint position relative to the default pose (31)
5. joint velocity (31)
6. previous action (31)

History is flattened in time-major order from oldest to newest: all 102 values
for one frame precede all values for the next frame. The controller's joint
order must exactly match the `joint_names` array stored in ONNX metadata.

The exported ONNX policy includes the empirical observation normalizer and
therefore expects raw observations. Do not normalize observations again in the
deployment controller. Convert each output using the `action_scale` and
`default_joint_pos` arrays stored in the same metadata:

```text
joint_position_target = default_joint_pos + action_scale * policy_action
```

Before hardware playback, feed one captured sensor frame through both the
Python observation path and the deployment controller. Compare all 408 inputs
and all 31 outputs element by element. Keep joint-limit clamping, a
communication watchdog, attitude emergency stop, and command ramping enabled
on hardware. Bring up the policy in this order: standing, slow forward motion,
turning, lateral motion, then the full command range.

Only add targeted randomization after a repeatable hardware failure is
identified. Use measured delay for phase lag, gain randomization for globally
soft or stiff joints, body mass/COM randomization for load-dependent bias, and
friction changes for repeatable ground-contact failures. For high-frequency
oscillation, first verify control rate, history layout, damping, joint
velocity, and action scaling.

## AMP Flat And Rough

Train flat locomotion plus recovery:

```bash
python scripts/train.py Unitree-H2-AMP-Flat \
  --env.scene.num_envs=4096 \
  --gpu-ids=[1] \
  --agent.run_name=h2-flat-recovery-test
```

Train rough terrain AMP:

```bash
python scripts/train.py Unitree-H2-AMP-Rough \
  --env.scene.num_envs=4096 \
  --gpu-ids=[1] \
  --agent.run_name=h2-rough-test
```

## Common Issues

`joint_pos has 31 joints, but robot has 29` in `replay_wbt_npz.py` means the
script used its default G1 task. Add an H2 `--task` argument.

Use `--checkpoint-file` for `scripts/play.py`. Use
`--agent.resume=True --agent.load-run=... --agent.load-checkpoint=...` for
`scripts/train.py`.

Training logs are written under `logs/rsl_rl/<experiment_name>/<timestamp>`.
Treat `logs/` as experiment output and avoid overwriting old runs.
