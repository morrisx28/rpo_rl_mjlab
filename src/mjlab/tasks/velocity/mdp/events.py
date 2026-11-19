"""Velocity-task reset events."""

from __future__ import annotations

import math

import torch

from mjlab.envs.mdp import dr
from mjlab.envs.mdp.events import reset_root_state_uniform, resolve_env_ids
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import sample_uniform

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def reset_joints_by_scale(
  env,
  env_ids: torch.Tensor | None,
  position_scale_range: tuple[float, float],
  velocity_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Reset joints by scaling their nominal positions.

  HIM's reference randomization samples each initial joint position from
  ``[0.5, 1.5] * q_default``.  This differs from the usual additive reset,
  especially for the non-zero thigh and calf defaults, so it is implemented as
  a separate event instead of approximating it with a fixed offset range.
  """
  lo, hi = position_scale_range
  if lo < 0.0 or hi < lo:
    raise ValueError(
      f"position_scale_range must satisfy 0 <= min <= max, got {position_scale_range}"
    )
  env_ids = resolve_env_ids(env, env_ids)
  asset = env.scene[asset_cfg.name]
  default_joint_pos = asset.data.default_joint_pos
  default_joint_vel = asset.data.default_joint_vel
  soft_joint_pos_limits = asset.data.soft_joint_pos_limits
  assert default_joint_pos is not None
  assert default_joint_vel is not None
  assert soft_joint_pos_limits is not None

  joint_pos = default_joint_pos[env_ids][:, asset_cfg.joint_ids].clone()
  joint_pos *= sample_uniform(lo, hi, joint_pos.shape, env.device)
  limits = soft_joint_pos_limits[env_ids][:, asset_cfg.joint_ids]
  joint_pos.clamp_(limits[..., 0], limits[..., 1])

  joint_vel = default_joint_vel[env_ids][:, asset_cfg.joint_ids].clone()
  joint_vel += sample_uniform(*velocity_range, joint_vel.shape, env.device)
  joint_ids = asset_cfg.joint_ids
  if isinstance(joint_ids, list):
    joint_ids = torch.tensor(joint_ids, device=env.device)
  asset.write_joint_state_to_sim(
    joint_pos.view(len(env_ids), -1),
    joint_vel.view(len(env_ids), -1),
    env_ids=env_ids,
    joint_ids=joint_ids,
  )


@requires_model_fields(
  "body_mass",
  "body_ipos",
  "body_inertia",
  "body_iquat",
  recompute=RecomputeLevel.set_const,
)
def randomize_body_inertia_and_payload(
  env,
  env_ids: torch.Tensor | None,
  mass_scale_range: tuple[float, float],
  payload_mass_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Apply independent body-density scaling and a point payload at the COM.

  Calling the generic ``pseudo_inertia`` and ``body_mass(operation='add')``
  events separately would not compose: both read the compile-time defaults, so
  whichever event runs second overwrites the first.  This combined event first
  scales mass and inertia consistently, then adds the paper's payload mass to
  the resulting body mass while leaving inertia unchanged, which represents a
  point payload at the randomized COM.
  """
  lo, hi = mass_scale_range
  if lo <= 0.0 or hi < lo:
    raise ValueError(
      f"mass_scale_range must satisfy 0 < min <= max, got {mass_scale_range}"
    )
  payload_lo, payload_hi = payload_mass_range
  if payload_hi < payload_lo:
    raise ValueError(
      f"payload_mass_range must satisfy min <= max, got {payload_mass_range}"
    )
  alpha_range = (0.5 * math.log(lo), 0.5 * math.log(hi))
  dr.pseudo_inertia(
    env,
    env_ids,
    alpha_range=alpha_range,
    asset_cfg=asset_cfg,
  )

  env_ids = resolve_env_ids(env, env_ids)
  asset = env.scene[asset_cfg.name]
  body_ids = asset.indexing.body_ids[asset_cfg.body_ids].to(
    device=env_ids.device, dtype=env_ids.dtype
  )
  env_grid, body_grid = torch.meshgrid(env_ids, body_ids, indexing="ij")
  payload = sample_uniform(
    payload_lo,
    payload_hi,
    (len(env_ids), len(body_ids)),
    env.device,
  )
  mass = env.sim.model.body_mass[env_grid, body_grid] + payload
  if (mass <= 0.0).any():
    raise ValueError(
      "body mass randomization produced a non-positive mass; narrow the "
      "payload range or increase the nominal body mass"
    )
  env.sim.model.body_mass[env_grid, body_grid] = mass


@requires_model_fields("geom_solref")
def randomize_contact_restitution(
  env,
  env_ids: torch.Tensor | None,
  restitution_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  shared_random: bool = True,
  min_damping_ratio: float = 0.1,
) -> None:
  """Randomize MuJoCo contact damping from a restitution-coefficient range.

  MuJoCo has no direct restitution field.  For its positive ``solref`` format,
  the second value is a damping ratio.  We map a requested coefficient of
  restitution to the equivalent linear second-order damping ratio and preserve
  the model's contact time constant.  The mapping is exact for the linear
  reference system and is the closest simulator-native counterpart for the
  paper's ``restitution=[0, 1]`` randomization. ``min_damping_ratio`` caps the
  nearly elastic endpoint because a zero-damping contact is numerically
  unstable at finite simulation time steps.
  """
  lo, hi = restitution_range
  if lo < 0.0 or hi > 1.0 or hi < lo:
    raise ValueError(
      f"restitution_range must satisfy 0 <= min <= max <= 1, got {restitution_range}"
    )
  if not 0.0 < min_damping_ratio <= 1.0:
    raise ValueError(f"min_damping_ratio must be in (0, 1], got {min_damping_ratio}")
  env_ids = resolve_env_ids(env, env_ids)
  asset = env.scene[asset_cfg.name]
  geom_ids = asset.indexing.geom_ids[asset_cfg.geom_ids].to(
    device=env_ids.device, dtype=env_ids.dtype
  )
  sample_shape = (len(env_ids), 1 if shared_random else len(geom_ids))
  restitution = sample_uniform(lo, hi, sample_shape, env.device)
  if shared_random:
    restitution = restitution.expand(-1, len(geom_ids))

  # For an underdamped second-order contact, e = exp(-pi*zeta/sqrt(1-zeta^2)).
  # Invert it, with the endpoints represented by critical and near-zero damping.
  log_e = torch.log(restitution.clamp(min=1.0e-6, max=1.0 - 1.0e-6))
  damping_ratio = -log_e / torch.sqrt(math.pi**2 + log_e.square())
  damping_ratio = torch.where(
    restitution <= 1.0e-6,
    torch.ones_like(damping_ratio),
    damping_ratio.clamp_min(min_damping_ratio),
  )
  env_grid, geom_grid = torch.meshgrid(env_ids, geom_ids, indexing="ij")
  env.sim.model.geom_solref[env_grid, geom_grid, 1] = damping_ratio


def reset_root_state_uniform_by_terrain(
  env,
  env_ids: torch.Tensor | None,
  pose_range: dict[str, tuple[float, float]],
  terrain_pose_range: dict[str, tuple[float, float]],
  terrain_names: tuple[str, ...],
  velocity_range: dict[str, tuple[float, float]] | None = None,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Reset directional terrains with a course-aligned heading.

  Linear stair courses always run along world +x.  Random yaw on those patches
  turns a forward body-frame command into a lateral or backwards task, so stair
  environments use ``terrain_pose_range`` while every other terrain keeps the
  regular random pose distribution.
  """
  if env_ids is None:
    ids = torch.arange(env.num_envs, device=env.device)
  else:
    ids = env_ids
  if ids.numel() == 0:
    return

  terrain = env.scene.terrain
  if terrain is None or terrain.cfg.terrain_generator is None:
    positions = reset_root_state_uniform(
      env, ids, pose_range, velocity_range, asset_cfg
    )
    starts = getattr(env, "_stair_episode_start_root_pos_w", None)
    if starts is None:
      starts = torch.zeros((env.num_envs, 3), device=env.device)
      env._stair_episode_start_root_pos_w = starts
    starts[ids] = positions
    return

  names = tuple(terrain.cfg.terrain_generator.sub_terrains)
  missing = sorted(set(terrain_names) - set(names))
  if missing:
    raise ValueError(f"Unknown terrain_names {missing}; available terrains: {names}")
  type_ids = torch.tensor(
    [names.index(name) for name in terrain_names], device=env.device
  )
  stair_mask = torch.isin(terrain.terrain_types[ids], type_ids)
  regular_positions = reset_root_state_uniform(
    env, ids[~stair_mask], pose_range, velocity_range, asset_cfg
  )
  stair_positions = reset_root_state_uniform(
    env, ids[stair_mask], terrain_pose_range, velocity_range, asset_cfg
  )
  starts = getattr(env, "_stair_episode_start_root_pos_w", None)
  if starts is None:
    starts = torch.zeros((env.num_envs, 3), device=env.device)
    env._stair_episode_start_root_pos_w = starts
  starts[ids[~stair_mask]] = regular_positions
  starts[ids[stair_mask]] = stair_positions
