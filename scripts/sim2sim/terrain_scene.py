"""Procedural terrain for the sim2sim harness.

This is the only sim2sim module that imports mjlab. ``mujoco_rl`` imports it
lazily, so the flat-ground path keeps the harness's zero-mjlab-dependency
property (it must stay copy-pastable onto the robot).

The terrain is generated in-process at launch: the sim2sim scene XML is loaded
as an ``MjSpec``, its ground plane is deleted and mjlab's ``TerrainGenerator``
writes the patch grid into the same spec. Exporting to XML instead would drop
the heightfield color textures, which cannot be serialized.

Every sub-terrain type appears exactly once, all at the same difficulty, packed
into a compact grid ``num_cols`` patches wide.
"""

from typing import Any

import mujoco
import numpy as np

from mjlab.terrains.config import ALL_TERRAIN_PRESETS
from mjlab.terrains.primitive_terrains import BoxFlatTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGenerator, TerrainGeneratorCfg


def _tuples(value: Any) -> Any:
  """Recursively turn YAML lists into tuples (terrain cfg fields are tuples)."""
  if isinstance(value, list):
    return tuple(_tuples(v) for v in value)
  return value


def terrain_difficulty(terrain: dict) -> float:
  """Difficulty in [0, 1] from the terrain block's ``level``, else ``difficulty``.

  Training grades ``num_levels`` rows linearly over that range, so level i sits
  at i / (num_levels - 1) and a run's mean terrain level drops straight in.
  """
  level = terrain.get("level")
  if level is None:
    return float(terrain["difficulty"])
  num_levels = int(terrain.get("num_levels", 10))
  if num_levels < 2:
    raise ValueError(f"terrain.num_levels must be >= 2, got {num_levels}")
  return min(max(float(level) / (num_levels - 1), 0.0), 1.0)


class _PackedTerrainGenerator(TerrainGenerator):
  """Lays out each sub-terrain exactly once, packed row-major into the grid.

  Neither stock mode fits: curriculum mode gives every type its own column, so
  six types become a 48 m long 1x6 strip, and random mode samples with
  replacement, so it both repeats and drops types. Only the placement loop
  differs, hence the override. Trailing cells are filled with flat patches --
  the scene has no ground plane left, so a gap in the grid is a hole in the
  world.
  """

  def _generate_random_terrains(self, spec: mujoco.MjSpec) -> None:
    # difficulty_range is degenerate here: one difficulty for the whole grid.
    difficulty = self.cfg.difficulty_range[0]
    filler = BoxFlatTerrainCfg(size=self.cfg.size)
    sub_cfgs = list(self.cfg.sub_terrains.values())
    for index in range(self.cfg.num_rows * self._num_cols):
      row, col = divmod(index, self._num_cols)
      sub_cfg = sub_cfgs[index] if index < len(sub_cfgs) else filler
      self.terrain_origins[row, col] = self._create_terrain_geom(
        spec,
        self._get_sub_terrain_position(row, col),
        difficulty,
        sub_cfg,
        row,
        col,
      )


def _build_sub_terrain_cfgs(terrain: dict) -> dict[str, Any]:
  """Resolve named patches, allowing several aliases of one terrain preset."""
  sub_terrains = {}
  for name, overrides in terrain["sub_terrains"].items():
    overrides = dict(overrides or {})
    preset_name = overrides.pop("preset", name)
    preset = ALL_TERRAIN_PRESETS.get(preset_name)
    if preset is None:
      raise KeyError(
        f"unknown terrain preset '{preset_name}' for patch '{name}'; "
        f"available: {sorted(ALL_TERRAIN_PRESETS)}"
      )
    sub_terrains[name] = preset(**{k: _tuples(v) for k, v in overrides.items()})
  return sub_terrains


def build_terrain_model(
  scene_xml: str, terrain: dict
) -> tuple[mujoco.MjModel, dict[str, np.ndarray]]:
  """Build the sim2sim scene with generated terrain in place of the ground plane.

  Returns the compiled model and, per sub-terrain name, the world-frame spawn
  origin of its patch.
  """
  sub_terrains = _build_sub_terrain_cfgs(terrain)

  difficulty = terrain_difficulty(terrain)
  num_cols = int(terrain.get("num_cols", 3))
  num_rows = -(-len(sub_terrains) // num_cols)  # ceil, so every type gets a cell
  cfg = TerrainGeneratorCfg(
    seed=terrain.get("seed"),
    curriculum=False,  # _PackedTerrainGenerator overrides the placement anyway
    size=_tuples(terrain["size"]),
    border_width=terrain.get("border_width", 0.0),
    num_rows=num_rows,
    num_cols=num_cols,
    color_scheme=terrain.get("color_scheme", "height"),
    sub_terrains=sub_terrains,
    difficulty_range=(difficulty, difficulty),
    add_lights=terrain.get("add_lights", True),
  )
  generator = _PackedTerrainGenerator(cfg)

  spec = mujoco.MjSpec.from_file(scene_xml)
  spec.delete(spec.geom("floor"))
  generator.compile(spec)
  model = spec.compile()

  # Patches are placed row-major in sub_terrains insertion order.
  origins = {
    name: generator.terrain_origins[divmod(index, num_cols)]
    for index, name in enumerate(sub_terrains)
  }
  return model, origins


def spawn_position(
  origins: dict[str, np.ndarray], spawn: str, base_height: float
) -> np.ndarray:
  """World-frame base position for spawning on the ``spawn`` patch.

  The patch origin carries its own height (a pyramid slope spawns on its peak,
  an inverted one in its pit), so the keyframe's base height is added on top.
  """
  if spawn not in origins:
    raise KeyError(f"unknown spawn terrain '{spawn}'; available: {sorted(origins)}")
  origin = origins[spawn]
  return np.array([origin[0], origin[1], origin[2] + base_height])
