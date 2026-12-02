# Repository Guidelines

## Project Structure & Module Organization

This repository implements AMP and whole-body humanoid training on top of `mjlab` and a vendored `rsl_rl`.

- `src/tasks/`: task registration, environment configs, rewards, observations, events, and task-specific runners.
- `src/assets/`: robot descriptions and motion assets, including `src/assets/motions/g1` and `src/assets/motions/h2`.
- `scripts/`: training, playback, motion conversion, analysis, and data repair utilities.
- `rsl_rl/`: local fork of RSL-RL used by the runners and algorithms.
- `logs/rsl_rl/`: generated training logs and checkpoints. Treat as experiment output, not source.
- `mjlab_patch/`: optional patch files for the installed `mjlab` package.

## Build, Test, and Development Commands

Set up the editable package:

```bash
conda activate mjlab
python -m pip install -e .
```

List registered AMP tasks:

```bash
python scripts/list_envs.py --keyword AMP
```

Train H2 AMP tasks:

```bash
python scripts/train.py Unitree-H2-AMP-Flat-Loco --env.scene.num-envs=4096
python scripts/train.py Unitree-H2-AMP-Flat --env.scene.num-envs=4096
```

Run playback/export from a checkpoint:

```bash
python scripts/play.py Unitree-H2-AMP-Flat --checkpoint-file logs/rsl_rl/.../model_*.pt
```

Check Python syntax for touched files:

```bash
python -m py_compile path/to/file.py
```

## Coding Style & Naming Conventions

Follow the style of the surrounding file. Config modules commonly use two-space indentation; standalone scripts often use four spaces. Prefer type hints, dataclass/config objects, explicit task names, and small helper functions over ad hoc inline logic. Use `snake_case` for functions, variables, and script names. Keep generated assets and training logs out of unrelated code changes.

## Testing Guidelines

There is no formal test suite or coverage target. Validate with the smallest relevant check: `py_compile` for scripts/configs, `scripts/list_envs.py` for task registration, a short smoke train with `--agent.max-iterations=0`, and data integrity checks for NPZ motion files. For training changes, report TensorBoard metrics such as episode length, reward, and `Loss/skipped_non_finite_batches`.

## Commit & Pull Request Guidelines

Recent commits use short date-prefixed summaries, for example `7-16-fix_h2ampdata_vel` or `7-14-tune-g1getup`. Keep commits focused and name the affected robot/task when useful. PRs should include the goal, changed configs/scripts/assets, commands run, relevant log directory, and any expected training-risk changes. For motion data updates, state source data, conversion command, frame rate, and validation results.

## Agent-Specific Instructions

Do not overwrite user experiments in `logs/`. Before editing generated assets or large NPZ files, record the command used and keep or document a backup path when practical.
