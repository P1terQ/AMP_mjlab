from dataclasses import dataclass, replace

import mujoco
import numpy as np

import mjlab.terrains as terrain_gen
from mjlab.terrains.terrain_generator import TerrainOutput
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg


@dataclass(kw_only=True)
class HfDifficultyRandomUniformTerrainCfg(terrain_gen.HfRandomUniformTerrainCfg):
  """Random heightfield whose maximum relief increases with difficulty."""

  max_height_range: tuple[float, float] = (0.005, 0.05)
  """Maximum sampled height at difficulty zero and one, in meters."""

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    difficulty = float(np.clip(difficulty, 0.0, 1.0))
    max_height = self.max_height_range[0] + difficulty * (
      self.max_height_range[1] - self.max_height_range[0]
    )
    effective_cfg = replace(self, noise_range=(0.0, max_height))
    return terrain_gen.HfRandomUniformTerrainCfg.function(
      effective_cfg, difficulty, spec, rng
    )

RANDOM_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(8.0, 8.0),
  border_width=20.0,
  num_rows=10,
  num_cols=20,
  sub_terrains={
    "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.4),
    "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
      proportion=0.6,
      noise_range=(0.02, 0.05),
      noise_step=0.02,
      border_width=0.25,
    ),
    # "wave_terrain": terrain_gen.HfWaveTerrainCfg(
    #   proportion=0.1,
    #   amplitude_range=(0.0, 0.2),
    #   num_waves=4,
    #   border_width=0.25,
    # ),
  },
  add_lights=True,
)


CURRICULUM_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(8.0, 8.0),
  border_width=20.0,
  num_rows=10,
  num_cols=2,
  curriculum=True,
  sub_terrains={
    "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.2),
    "random_rough": HfDifficultyRandomUniformTerrainCfg(
      proportion=0.8,
      noise_range=(0.0, 0.05),
      noise_step=0.005,
      max_height_range=(0.005, 0.05),
      border_width=0.25,
    ),
  },
  add_lights=True,
)


STABLE_CURRICULUM_ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(8.0, 8.0),
  border_width=20.0,
  num_rows=10,
  num_cols=2,
  curriculum=True,
  sub_terrains={
    "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.4),
    "random_rough": HfDifficultyRandomUniformTerrainCfg(
      proportion=0.6,
      noise_range=(0.0, 0.04),
      noise_step=0.005,
      max_height_range=(0.005, 0.04),
      border_width=0.25,
    ),
  },
  add_lights=True,
)
