"""Tests for terrain generation."""

from dataclasses import dataclass

import mujoco
import numpy as np
import pytest

from mjlab.terrains.config import ALL_TERRAIN_PRESETS
from mjlab.terrains.heightfield_terrains import HfPyramidSlopedTerrainCfg
from mjlab.terrains.primitive_terrains import (
  _MIN_BORDER_HEIGHT,
  BoxFlatTerrainCfg,
  BoxInvertedPyramidStairsTerrainCfg,
  BoxLinearStairsTerrainCfg,
  BoxPyramidStairsTerrainCfg,
  BoxSteppingStonesTerrainCfg,
)
from mjlab.terrains.terrain_generator import (
  FlatPatchSamplingCfg,
  SubTerrainCfg,
  TerrainGenerator,
  TerrainGeneratorCfg,
  TerrainGeometry,
  TerrainOutput,
)

_CFG = BoxSteppingStonesTerrainCfg(
  proportion=1.0,
  size=(8.0, 8.0),
  stone_size_range=(0.2, 0.6),
  stone_distance_range=(0.05, 0.25),
  stone_height=0.2,
  stone_height_variation=0.05,
  stone_size_variation=0.05,
  displacement_range=0.1,
  floor_depth=2.0,
  platform_width=1.5,
  border_width=0.25,
)


def test_linear_stairs_have_known_approach_risers_and_landing() -> None:
  cfg = BoxLinearStairsTerrainCfg(
    size=(8.0, 8.0),
    step_height_levels=(0.10,),
    num_steps=5,
    step_width=0.30,
    approach_length=0.50,
    platform_length=0.75,
    stair_width=2.0,
  )
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")
  output = cfg.function(0.0, spec, np.random.default_rng(0))
  raised = [item.geom for item in output.geometries[1:] if item.geom is not None]
  assert len(raised) == 6
  first_left_edge = raised[0].pos[0] - raised[0].size[0]
  assert first_left_edge - output.origin[0] == pytest.approx(0.50)
  assert [geom.pos[2] + geom.size[2] for geom in raised[:5]] == pytest.approx(
    [0.10, 0.20, 0.30, 0.40, 0.50]
  )
  assert raised[-1].pos[2] + raised[-1].size[2] == pytest.approx(0.50)
  assert cfg.goal_distance == pytest.approx(2.20)


def _generate_stones(
  cfg: BoxSteppingStonesTerrainCfg,
  difficulty: float,
  rng: np.random.Generator,
) -> list[tuple[float, float, float, float]]:
  """Generate terrain and return stone (cx, cy, half_x, half_y) tuples."""
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")
  output = cfg.function(difficulty=difficulty, spec=spec, rng=rng)

  center = cfg.size[0] / 2
  stones = []
  for geom_info in output.geometries:
    geom = geom_info.geom
    if geom is None:
      continue
    pos, size = geom.pos, geom.size
    # Skip platform, floor, and border geoms. The platform is the geom centered
    # exactly at the patch center (its size is grid-snapped, not the configured
    # width, so it is identified by position alone).
    is_platform = np.isclose(pos[0], center) and np.isclose(pos[1], center)
    is_full_span = np.isclose(size[0], cfg.size[0] / 2) or np.isclose(
      size[1], cfg.size[1] / 2
    )
    if is_platform or is_full_span:
      continue
    stones.append((pos[0], pos[1], size[0], size[1]))
  return stones


def test_no_stone_centers_inside_platform():
  """No stone center should fall inside the platform."""
  center = _CFG.size[0] / 2
  p_half = _CFG.platform_width / 2
  p_min, p_max = center - p_half, center + p_half

  for difficulty in [0.0, 0.5, 1.0]:
    stones = _generate_stones(_CFG, difficulty, np.random.default_rng(42))
    for cx, cy, _, _ in stones:
      assert not (p_min <= cx <= p_max and p_min <= cy <= p_max), (
        f"Stone at ({cx:.3f}, {cy:.3f}) inside platform at difficulty={difficulty}"
      )


def test_stone_size_decreases_with_difficulty():
  """Average stone size should be smaller at higher difficulty."""
  sizes = {}
  for difficulty in [0.0, 1.0]:
    stones = _generate_stones(_CFG, difficulty, np.random.default_rng(42))
    sizes[difficulty] = np.mean([hx + hy for _, _, hx, hy in stones])

  assert sizes[0.0] > sizes[1.0]


@pytest.mark.parametrize(
  "cfg_cls", [BoxPyramidStairsTerrainCfg, BoxInvertedPyramidStairsTerrainCfg]
)
def test_pyramid_stairs_border_present_at_zero_difficulty(cfg_cls):
  """At difficulty 0 the step height collapses to 0, but the flat border frame
  must still be generated as solid, non-degenerate geometry (regression for the
  empty-boundary bug, issue #1033)."""
  cfg = cfg_cls(
    size=(8.0, 8.0),
    step_height_range=(0.0, 0.2),
    step_width=0.3,
    platform_width=3.0,
    border_width=1.0,
  )
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")
  output = cfg.function(difficulty=0.0, spec=spec, rng=np.random.default_rng(0))

  # The border frame sits below z=0 (top flush at ground level); inner step
  # boxes are centered at z=0. Identify the frame by its downward offset.
  border_geoms = [
    g.geom for g in output.geometries if g.geom is not None and g.geom.pos[2] < -1e-4
  ]
  assert len(border_geoms) == 4, "Expected four border frame boxes."
  for geom in border_geoms:
    # Each frame box must be solid, not a degenerate zero-height geom, and its
    # top must be flush with the ground plane at z=0.
    assert geom.size[2] >= _MIN_BORDER_HEIGHT / 2 - 1e-9
    assert np.isclose(geom.pos[2] + geom.size[2], 0.0, atol=1e-6)


@pytest.mark.parametrize("preset_name", sorted(ALL_TERRAIN_PRESETS))
@pytest.mark.parametrize("difficulty", [0.0, 1.0])
def test_preset_compiles_across_difficulty(preset_name, difficulty):
  """Every terrain preset must generate compilable MuJoCo geometry across the
  full difficulty range. Difficulty 0 is exercised explicitly because curriculum
  row 0 lands there deterministically, which previously produced degenerate
  geometry (zero-height hfields, NaN colors, missing borders)."""
  cfg = ALL_TERRAIN_PRESETS[preset_name](size=(8.0, 8.0))
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")
  cfg.function(difficulty=difficulty, spec=spec, rng=np.random.default_rng(0))
  # Compiling validates geom/hfield sizes and rgba values (catches NaNs and
  # non-positive sizes that MuJoCo rejects).
  spec.compile()


@dataclass(kw_only=True)
class _BoxesTerrainCfg(SubTerrainCfg):
  """Test terrain that emits two boxes, named per `names` (None leaves unnamed)."""

  names: tuple[str | None, str | None] = (None, None)

  def function(
    self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
  ) -> TerrainOutput:
    del difficulty, rng
    body = spec.body("terrain")
    geometries = []
    for i in range(2):
      geom = body.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(0.5, 0.5, 0.5),
        pos=(i, 0, 0),
        name=self.names[i],
      )
      geometries.append(TerrainGeometry(geom=geom))
    return TerrainOutput(origin=np.zeros(3), geometries=geometries)


def test_compile_preserves_custom_names_and_defaults_unnamed_geoms():
  """Geoms with a custom name from a sub-terrain must be preserved, while
  unnamed geoms must fall back to the generator's default "terrain_{i}" name."""
  cfg = TerrainGeneratorCfg(
    size=(4.0, 4.0),
    curriculum=True,
    sub_terrains={
      "named": _BoxesTerrainCfg(size=(4.0, 4.0), names=("foo_0", "foo_1")),
      "unnamed": _BoxesTerrainCfg(size=(4.0, 4.0)),
    },
  )
  generator = TerrainGenerator(cfg)
  spec = mujoco.MjSpec()
  generator.compile(spec)
  model = spec.compile()

  names = [model.geom(i).name for i in range(model.ngeom)]
  assert names == ["foo_0", "foo_1", "terrain_2", "terrain_3"]


def _slope_field(roughness: float, difficulty: float, seed: int = 7):
  """Return the compiled surface heights of one pyramid-slope patch, in meters."""
  cfg = HfPyramidSlopedTerrainCfg(
    proportion=1.0,
    size=(8.0, 8.0),
    slope_range=(0.0, 0.2679),  # tan(15 deg)
    platform_width=2.0,
    border_width=0.25,
    roughness=roughness,
  )
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")
  output = cfg.function(difficulty, spec, np.random.default_rng(seed))
  hfield = spec.hfields[0]
  heights = np.array(hfield.userdata).reshape(hfield.nrow, hfield.ncol)
  return heights * hfield.size[2], hfield.size[2], float(output.origin[2])


def test_slope_roughness_leaves_the_patch_envelope_and_spawn_height_untouched() -> None:
  """Roughness is clipped back into the smooth patch's own height range.

  If it were not, the hfield size, z offset and therefore the spawn height would all
  shift by up to the roughness amplitude, and a robot on an inverted pyramid would
  spawn inside the terrain.
  """
  for difficulty in (0.25, 0.5, 1.0):
    smooth, smooth_max, smooth_spawn = _slope_field(0.0, difficulty)
    rough, rough_max, rough_spawn = _slope_field(0.02, difficulty)
    assert rough_max == pytest.approx(smooth_max)
    assert rough_spawn == pytest.approx(smooth_spawn)
    assert rough.min() >= smooth.min() - 1e-9
    assert rough.max() <= smooth.max() + 1e-9


def test_slope_roughness_amplitude_ramps_with_difficulty() -> None:
  """Row 0 of a curriculum must stay smooth, and the top row must be genuinely rough.

  The achieved swing clearance on this robot is 39-45 mm, so a 20 mm p95 bump is about
  half a foot lift: a foothold has to be placed rather than skimmed. Anything near the
  full clearance would be rubble.
  """
  residuals = []
  for difficulty in (0.0, 0.25, 0.5, 1.0):
    smooth, _, _ = _slope_field(0.0, difficulty)
    rough, _, _ = _slope_field(0.02, difficulty)
    residuals.append(np.abs(rough - smooth))

  assert residuals[0].max() == pytest.approx(0.0)
  # Strictly increasing amplitude with difficulty.
  p95 = [float(np.percentile(r, 95)) for r in residuals]
  assert p95[1] < p95[2] < p95[3]
  # And in the intended band at full difficulty: about half the measured foot lift.
  assert 0.015 <= p95[3] <= 0.025
  assert residuals[3].max() <= 0.04


def test_slope_roughness_defaults_to_off_so_existing_tasks_are_unchanged() -> None:
  cfg = HfPyramidSlopedTerrainCfg(slope_range=(0.0, 0.4))
  assert cfg.roughness == 0.0
  identical, _, _ = _slope_field(0.0, 0.6, seed=11)
  again, _, _ = _slope_field(0.0, 0.6, seed=99)
  # With roughness off the rng is never drawn from, so the patch is seed-independent.
  assert np.array_equal(identical, again)


def test_slope_roughness_rejects_a_wavelength_below_the_grid() -> None:
  cfg = HfPyramidSlopedTerrainCfg(
    slope_range=(0.0, 0.4),
    roughness=0.02,
    roughness_downsampled_scale=0.05,
    horizontal_scale=0.1,
  )
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")
  with pytest.raises(ValueError, match="downsampled scale must be >="):
    cfg.function(1.0, spec, np.random.default_rng(0))


def test_box_terrains_produce_flat_patches_on_their_flat_rectangles() -> None:
  """The box terrains had no flat-patch code at all, which silently broke position
  commands: ``max_height_diff`` and ``patch_radius`` are only read by
  ``find_flat_patches_from_heightfield``, which only the heightfield classes call, so a
  ``FlatPatchSamplingCfg`` on a box terrain produced nothing and every target fell back
  to the tile origin (``TerrainGenerator`` fills unproduced slots that way).
  """
  patch_cfg = FlatPatchSamplingCfg(
    num_patches=32, patch_radius=0.2, max_height_diff=0.05
  )
  rng = np.random.default_rng(0)

  flat_cfg = BoxFlatTerrainCfg(
    proportion=1.0, size=(8.0, 8.0), flat_patch_sampling={"target": patch_cfg}
  )
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")
  out = flat_cfg.function(0.5, spec, rng)
  assert out.flat_patches is not None
  patches = out.flat_patches["target"]
  assert patches.shape == (32, 3)
  # Inset by the footprint radius, so the whole patch stays on the tile.
  assert patches[:, 0].min() >= 0.2 and patches[:, 0].max() <= 7.8
  assert patches[:, 1].min() >= 0.2 and patches[:, 1].max() <= 7.8
  assert np.allclose(patches[:, 2], 0.0)

  # Sampling stays opt-in: no cfg, no patches, so every other task is unchanged.
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")
  assert (
    BoxFlatTerrainCfg(proportion=1.0, size=(8.0, 8.0))
    .function(0.5, spec, rng)
    .flat_patches
    is None
  )


def test_linear_stairs_patches_land_on_the_far_platform() -> None:
  """For a directional course the only useful target is across the risers.

  That is what makes a position-target command able to replace a stair-progress reward:
  the command points past the obstacle, so tracking it *is* the crossing incentive.
  """
  stairs = BoxLinearStairsTerrainCfg(
    proportion=1.0,
    size=(10.0, 10.0),
    step_height_levels=(0.10,),
    num_steps=2,
    step_width=0.30,
    approach_length=0.50,
    platform_length=0.75,
    stair_width=2.0,
    flat_patch_sampling={
      "target": FlatPatchSamplingCfg(num_patches=16, patch_radius=0.1)
    },
  )
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")
  out = stairs.function(0.0, spec, np.random.default_rng(0))
  assert out.flat_patches is not None
  patches = out.flat_patches["target"]
  assert patches.shape == (16, 3)

  required = 0.50 + 2 * 0.30 + 0.75
  start_x = 0.5 * (10.0 - required)
  platform_start = start_x + 0.50 + 2 * 0.30
  # Every patch is past the last riser, and at the top of the climb.
  assert patches[:, 0].min() >= platform_start
  assert patches[:, 0].max() <= platform_start + 0.75
  assert np.allclose(patches[:, 2], 2 * 0.10)
  # ...and inside the stair width, not out on the surrounding floor.
  assert np.all(np.abs(patches[:, 1] - 5.0) <= 1.0)
  # The target must be ahead of the spawn, or the command points backwards.
  assert patches[:, 0].min() > out.origin[0]


def test_descending_stairs_patches_are_at_ground_level() -> None:
  stairs = BoxLinearStairsTerrainCfg(
    proportion=1.0,
    size=(10.0, 10.0),
    step_height_levels=(0.10,),
    num_steps=2,
    ascending=False,
    flat_patch_sampling={"target": FlatPatchSamplingCfg(num_patches=8)},
  )
  spec = mujoco.MjSpec()
  spec.worldbody.add_body(name="terrain")
  out = stairs.function(0.0, spec, np.random.default_rng(0))
  assert out.flat_patches is not None
  patches = out.flat_patches["target"]
  # Descending: the far platform is the ground, and the spawn is on top.
  assert np.allclose(patches[:, 2], 0.0)
  assert out.origin[2] == pytest.approx(2 * 0.10)
