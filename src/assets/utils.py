"""Asset loading helpers."""

from pathlib import Path


def update_assets(assets: dict[str, bytes], asset_dir: Path, meshdir: str) -> None:
  for path in sorted(asset_dir.rglob("*")):
    if not path.is_file():
      continue
    rel_path = path.relative_to(asset_dir).as_posix()
    assets[f"{meshdir.rstrip('/')}/{rel_path}"] = path.read_bytes()
