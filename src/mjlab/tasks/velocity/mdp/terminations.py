from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def illegal_contact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3]
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    return (force_mag > force_threshold).any(dim=-1).any(dim=-1)  # [B]
  assert data.found is not None
  return torch.any(data.found, dim=-1)


def out_of_terrain_bounds(
  env: ManagerBasedRlEnv,
  margin: float = 0.3,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Truncate if robot leaves the generated terrain footprint.

  Returns all-false for non-generator terrains (e.g. plane).
  """
  terrain = env.scene.terrain
  if terrain is None or terrain.cfg.terrain_type != "generator":
    return torch.zeros(
      (env.num_envs,),
      device=env.device,
      dtype=torch.bool,
    )

  terrain_generator = terrain.cfg.terrain_generator
  if terrain_generator is None or terrain.terrain_origins is None:
    return torch.zeros(
      (env.num_envs,),
      device=env.device,
      dtype=torch.bool,
    )

  asset: Entity = env.scene[asset_cfg.name]
  root_xy_w = asset.data.root_link_pos_w[:, :2]

  # Use the generated grid shape (curriculum mode overrides cfg.num_cols with
  # len(sub_terrains)), and include the flat border around the patch grid.
  num_rows, num_cols = terrain.terrain_origins.shape[:2]
  half_x = 0.5 * (num_rows * terrain_generator.size[0]) + terrain_generator.border_width
  half_y = 0.5 * (num_cols * terrain_generator.size[1]) + terrain_generator.border_width
  limit_x = max(0.0, half_x - margin)
  limit_y = max(0.0, half_y - margin)

  return (root_xy_w[:, 0].abs() > limit_x) | (root_xy_w[:, 1].abs() > limit_y)


def terrain_edge_reached(
  env: ManagerBasedRlEnv,
  threshold_fraction: float = 0.95,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate when robot displacement from spawn exceeds sub-terrain size.

  Intended as ``time_out=True`` (successful traversal, not penalized). Skips the first
  2 steps after reset to avoid stale-position triggers.
  """
  terrain = env.scene.terrain
  if terrain is None or terrain.cfg.terrain_type != "generator":
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

  terrain_generator = terrain.cfg.terrain_generator
  if terrain_generator is None:
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

  asset: Entity = env.scene[asset_cfg.name]
  displacement = (
    asset.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
  ).abs()

  half_x = terrain_generator.size[0] / 2.0 * threshold_fraction
  half_y = terrain_generator.size[1] / 2.0 * threshold_fraction

  at_edge = (displacement[:, 0] > half_x) | (displacement[:, 1] > half_y)

  # Don't fire on the first 2 steps after reset (position may be stale).
  at_edge &= env.episode_length_buf > 2

  return at_edge


def stair_out_of_corridor(
  env: ManagerBasedRlEnv,
  terrain_names: tuple[str, ...],
  max_lateral_distance: float = 0.6,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate stair episodes that leave the obstacle lane."""
  if max_lateral_distance <= 0.0:
    raise ValueError("max_lateral_distance must be positive")
  result = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
  starts = getattr(env, "_stair_episode_start_root_pos_w", None)
  terrain = env.scene.terrain
  if starts is None or terrain is None or terrain.cfg.terrain_generator is None:
    return result
  names = tuple(terrain.cfg.terrain_generator.sub_terrains)
  active_names = tuple(name for name in terrain_names if name in names)
  if not active_names:
    return result
  type_ids = torch.tensor(
    [names.index(name) for name in active_names], device=env.device
  )
  stair_mask = torch.isin(terrain.terrain_types, type_ids)
  asset: Entity = env.scene[asset_cfg.name]
  lateral = torch.abs(asset.data.root_link_pos_w[:, 1] - starts[:, 1])
  return stair_mask & (lateral > max_lateral_distance)


def stair_acquisition_goal_reached(
  env: ManagerBasedRlEnv,
  terrain_names: tuple[str, ...],
  step_height_levels: tuple[float, ...],
  height_sensor_name: str,
  goal_distance: float,
  num_steps: int = 1,
  goal_distances_by_level: tuple[float, ...] = (),
  num_steps_by_level: tuple[int, ...] = (),
  height_tolerance: float = 0.002,
  disable_at_max_level: bool = False,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """End an acquisition episode once x, root z, and two-foot support all advance."""
  result = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
  starts = getattr(env, "_stair_episode_start_root_pos_w", None)
  terrain = env.scene.terrain
  if starts is None or terrain is None or terrain.cfg.terrain_generator is None:
    return result
  names = tuple(terrain.cfg.terrain_generator.sub_terrains)
  active_names = tuple(name for name in terrain_names if name in names)
  if not active_names:
    return result
  type_ids = torch.tensor(
    [names.index(name) for name in active_names], device=env.device
  )
  stair_mask = torch.isin(terrain.terrain_types, type_ids)
  levels = torch.tensor(step_height_levels, device=env.device)
  if num_steps_by_level and len(num_steps_by_level) != len(step_height_levels):
    raise ValueError("num_steps_by_level must match step_height_levels")
  if goal_distances_by_level and len(goal_distances_by_level) != len(
    step_height_levels
  ):
    raise ValueError("goal_distances_by_level must match step_height_levels")
  if disable_at_max_level:
    stair_mask &= terrain.terrain_levels < len(levels) - 1
  level_ids = terrain.terrain_levels.clamp(max=len(levels) - 1)
  heights = levels[level_ids]
  asset: Entity = env.scene[asset_cfg.name]
  displacement = asset.data.root_link_pos_w - starts
  height_sensor = env.scene[height_sensor_name]
  assert isinstance(height_sensor, TerrainHeightSensor)
  ground_z = height_sensor.data.frame_pos_w[..., 2] - height_sensor.data.heights
  support_z = torch.topk(ground_z, k=2, dim=1).values[:, 1]
  support_gain = support_z - env.scene.env_origins[:, 2]
  required_steps = torch.full_like(heights, num_steps)
  if num_steps_by_level:
    required_steps = torch.tensor(
      num_steps_by_level, device=env.device, dtype=heights.dtype
    )[level_ids]
  required_goal = torch.full_like(heights, goal_distance)
  if goal_distances_by_level:
    required_goal = torch.tensor(
      goal_distances_by_level, device=env.device, dtype=heights.dtype
    )[level_ids]
  target_height = required_steps * heights - height_tolerance
  # The climb is measured by the feet, not the body. ``displacement[:, 2]`` needs a
  # baseline captured from a root pose, and the recorded spawn pose carries a 0.05-0.15 m
  # drop clearance: measured on a trained checkpoint over 1200 steps x 76 stair envs, a
  # 10-step settling window still left the baseline 31 mm high -- four times the level-0
  # target -- so the test fired zero times, while a 25-step window overshot 27 mm low and
  # made it nearly free. No window is right, because "minimum root z over a window" is a
  # proxy for standing height that the drop transient dominates.
  #
  # ``support_gain`` needs no baseline at all: it is the second-highest foot's ground
  # height above the tile's own origin, so it is frame-correct by construction and
  # requires two feet genuinely on the riser. Belly-drag and collapse, the only thing the
  # root-z conjunct added, are already covered by the ``root_height`` and
  # ``bad_orientation`` terminations.
  return (
    stair_mask
    & (env.episode_length_buf > 10)
    & (displacement[:, 0] >= required_goal)
    & (support_gain >= target_height)
  )


def root_height_below_terrain_clearance(
  env: ManagerBasedRlEnv,
  minimum_height: float,
  height_sensor_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate when the root sits closer than ``minimum_height`` to the ground below it.

  ``mdp.root_height_below_minimum`` compares ``root_link_pos_w[:, 2]`` against an absolute
  world z, which is only a body-collapse test on terrain whose tiles all sit at z = 0. On
  this curriculum they do not: measured from ``terrain_origins``, the descending
  ``hf_pyramid_slope_inv`` tile drops with the level -- 0.000, -0.090, -0.180, -0.275,
  -0.365, -0.460, -0.550 m for levels 0 to 6 -- while the spawn puts the root about
  0.585 m above its own tile. So from level 5 the spawn itself is at 0.125 m and from
  level 6 at 0.035 m, both under the 0.15 m limit, and a quarter of all environments
  terminate on their first step. Observed exactly that: ``Episode_Termination/root_height``
  went 0.0 at level 0 to 25.6 at level 3 to 256.0 at level 6, with mean episode length
  collapsing to 1.00.

  This was latent for every earlier run because the terrain level was pinned at 0 by the
  unsatisfiable goal test; fixing that exposed it immediately.

  The ground under the robot, not the tile origin, is the right datum: on a descending
  pyramid the root legitimately falls far below its own origin while walking down, so an
  origin-relative test would false-fire on exactly the terrain that motivated this.
  """
  asset: Entity = env.scene[asset_cfg.name]
  height_sensor = env.scene[height_sensor_name]
  assert isinstance(height_sensor, TerrainHeightSensor), (
    f"root_height_below_terrain_clearance requires a TerrainHeightSensor, got "
    f"{type(height_sensor).__name__}"
  )
  ground_z = height_sensor.data.frame_pos_w[..., 2] - height_sensor.data.heights
  # Highest ground under any foot: the surface the body could actually collapse onto.
  support_z = ground_z.max(dim=1).values
  return (asset.data.root_link_pos_w[:, 2] - support_z) < minimum_height
