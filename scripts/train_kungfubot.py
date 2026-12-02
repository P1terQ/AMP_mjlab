"""One-file launcher for Unitree G1 KungfuBot tracking training.

Edit the constants near the top, then run:

    python scripts/train_kungfubot.py
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import mjlab.tasks  # noqa: F401
import src.tasks  # noqa: F401
from scripts.train import TrainConfig, launch_training


TASK_ID = "Unitree-G1-KungfuBot-Flat"

# Convert PBHC motions with scripts/convert_pbhc_kungfu_npz.py, then point here.
MOTION_FILE = PROJECT_ROOT / "src/assets/motions/g1/kungfubot/Hooks_punch_retargeted_23dof.npz"

# Common training knobs.
NUM_ENVS = 4096
MAX_ITERATIONS = 50_000
GPU_IDS = [0]  # Use None for CPU, "all" for all visible GPUs, or [0, 1].
RUN_NAME = "kungfubot_hooks_punch"

# Optional video recording during training.
VIDEO = False
VIDEO_INTERVAL = 2000
VIDEO_LENGTH = 200

# Useful when debugging unstable motions.
ENABLE_NAN_GUARD = False


def main() -> None:
  cfg = TrainConfig.from_task(TASK_ID)

  cfg.env.scene.num_envs = NUM_ENVS
  cfg.agent.max_iterations = MAX_ITERATIONS
  cfg.agent.run_name = RUN_NAME
  cfg = replace(
    cfg,
    motion_file=str(MOTION_FILE),
    gpu_ids=GPU_IDS,
    video=VIDEO,
    video_interval=VIDEO_INTERVAL,
    video_length=VIDEO_LENGTH,
    enable_nan_guard=ENABLE_NAN_GUARD,
  )

  launch_training(TASK_ID, cfg)


if __name__ == "__main__":
  main()
