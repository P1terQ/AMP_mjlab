"""Motion asset paths bundled with this repository."""

from pathlib import Path

from src import SRC_PATH


G1_WBT_MOTION_DIR: Path = SRC_PATH / "assets" / "motions" / "g1" / "lafan_wbt"
DEFAULT_G1_WBT_MOTION_FILE: Path = G1_WBT_MOTION_DIR / "walk1_subject2.npz"
H2_WBT_MOTION_DIR: Path = SRC_PATH / "assets" / "motions" / "h2" / "lafan_wbt"
DEFAULT_H2_WBT_MOTION_FILE: Path = H2_WBT_MOTION_DIR / "walk1_subject2.npz"
G1_KUNGFUBOT_MOTION_DIR: Path = SRC_PATH / "assets" / "motions" / "g1" / "kungfubot"
DEFAULT_G1_KUNGFUBOT_MOTION_FILE: Path = (
  G1_KUNGFUBOT_MOTION_DIR / "Hooks_punch_retargeted_23dof.npz"
)


def get_g1_wbt_motion_path(name: str = "walk1_subject2.npz") -> Path:
  """Return the path to a bundled G1 whole-body-tracking motion."""
  path = G1_WBT_MOTION_DIR / name
  if not path.exists():
    available = ", ".join(sorted(p.name for p in G1_WBT_MOTION_DIR.glob("*.npz")))
    raise FileNotFoundError(
      f"G1 WBT motion not found: {path}. Available motions: {available}"
    )
  return path


def get_h2_wbt_motion_path(name: str = "walk1_subject2.npz") -> Path:
  """Return the path to a bundled H2 whole-body-tracking motion."""
  path = H2_WBT_MOTION_DIR / name
  if not path.exists():
    available = ", ".join(sorted(p.name for p in H2_WBT_MOTION_DIR.glob("*.npz")))
    raise FileNotFoundError(
      f"H2 WBT motion not found: {path}. Available motions: {available}"
    )
  return path


def get_g1_kungfubot_motion_path(name: str = "Hooks_punch_retargeted_23dof.npz") -> Path:
  """Return the path to a converted G1 KungfuBot tracking motion."""
  path = G1_KUNGFUBOT_MOTION_DIR / name
  if not path.exists():
    available = ", ".join(sorted(p.name for p in G1_KUNGFUBOT_MOTION_DIR.glob("*.npz")))
    raise FileNotFoundError(
      f"G1 KungfuBot motion not found: {path}. Available motions: {available}"
    )
  return path
