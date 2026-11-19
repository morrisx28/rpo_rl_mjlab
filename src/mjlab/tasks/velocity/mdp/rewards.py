from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensor, ContactSensor
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor
from mjlab.tasks.velocity.mdp.stair_baseline import settle_stair_start_height
from mjlab.tasks.velocity.mdp.terrain_utils import terrain_normal_from_sensors
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat
from mjlab.utils.lab_api.string import (
  resolve_matching_names_values,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _upright_factor(asset: Entity) -> torch.Tensor:
  """``clamp(-projected_gravity_z, 0, 1)``: one when level, zero past 90 degrees.

  RPO-Parkour multiplies both tracking rewards by this (its ``rewards.py`` eq. for
  ``track_lin_vel_xy_exp``). The point is that tracking a velocity while falling over is
  not progress: without the factor a tipping robot can still collect most of the largest
  positive term in the reward, which is precisely the regime where it should collect
  none of it.
  """
  return torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 1.0)


def track_linear_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  upright_gate: bool = False,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward for tracking the commanded base linear velocity.

  The commanded z velocity is assumed to be zero. ``upright_gate`` multiplies the result
  by :func:`_upright_factor`; it defaults to ``False`` so every existing task and
  checkpoint keeps the value it trained under.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_lin_vel_b
  xy_error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
  z_error = torch.square(actual[:, 2])
  lin_vel_error = xy_error + z_error
  reward = torch.exp(-lin_vel_error / std**2)
  if upright_gate:
    reward = reward * _upright_factor(asset)
  return reward


def track_angular_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  upright_gate: bool = False,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward heading error for heading-controlled envs, angular velocity for others.

  The commanded xy angular velocities are assumed to be zero. See
  :func:`track_linear_velocity` for ``upright_gate``.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_ang_vel_b
  z_error = torch.square(command[:, 2] - actual[:, 2])
  xy_error = torch.sum(torch.square(actual[:, :2]), dim=1)
  ang_vel_error = z_error + xy_error
  reward = torch.exp(-ang_vel_error / std**2)
  if upright_gate:
    reward = reward * _upright_factor(asset)
  return reward


##
# Reference-faithful tracking, for terrain that requires body motion.
#
# :func:`track_linear_velocity` and :func:`track_angular_velocity` fold OFF-AXIS body
# motion into the tracking exponential -- vertical velocity into the linear term,
# roll/pitch rate into the angular one. The HIM reference that climbs stairs does
# neither (``him_robot.py:1120`` is xy-only, ``:1125`` is yaw-only), and the
# difference is not cosmetic on terrain.
#
# Climbing a riser requires vertical velocity and pitch rate. Because those sit inside
# an exponential that carries ~99% of the positive reward budget, they suppress it
# multiplicatively. Measured on a live 2048-env run of the rough task:
#
#     mean |w_xy|^2 = 0.690  ->  angular tracking x exp(-0.690/0.25) = 0.063
#     mean  v_z^2   = 0.021  ->  linear  tracking x exp(-0.021/0.25) = 0.919
#
# i.e. the angular tracking reward was throttled to 6% of its value by the very motion
# a stair demands. Both quantities are ALSO penalized explicitly by ``lin_vel_z_l2``
# and ``ang_vel_xy_l2``, so the off-axis terms here are a second, much larger count of
# the same thing.
#
# These variants exist rather than a fix in place because the two functions above are
# shared by seven task configs; flat-ground tasks are not affected by the problem and
# are left alone.
##


def track_linear_velocity_xy(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track commanded base linear velocity in xy only.

  The reference's ``_reward_tracking_lin_vel``. Vertical velocity is deliberately
  absent: it is regularized by :func:`lin_vel_z_l2`, and including it here would
  discount the dominant reward by the body motion a climb requires.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_lin_vel_b
  lin_vel_error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
  return torch.exp(-lin_vel_error / std**2)


def track_linear_velocity_xy_yaw_frame(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track commanded linear velocity in the YAW frame, not the full body frame.

  The third member of the family :func:`track_linear_velocity_xy` and
  :func:`track_angular_velocity_yaw` belong to: the tracking reward must not charge
  the robot for the body motion a climb requires.

  Those two removed the off-axis *terms*; this removes the frame error. Even with
  ``v_z`` dropped, comparing the command against ``root_link_lin_vel_b`` measures
  velocity along a *pitched* body axis. At pitch ``t`` the body-frame x component is
  ``v_horiz * cos(t) - v_vert * sin(t)``, so climbing both shrinks the tracked
  quantity and leaks vertical motion into it. With ``v_horiz = 0.5`` and
  ``v_vert = 0.2`` that costs about 4% of this reward at 20 degrees of pitch and 11%
  at 30 -- charged exactly when the robot is doing the right thing.

  Rotating the world velocity by the yaw-only quaternion keeps the heading-relative
  meaning the command needs while making the measurement level, so a pitched robot
  moving horizontally at the commanded speed scores 1.0.

  This is the reference's ``track_lin_vel_xy_yaw_frame_exp``, whose own stair config
  states the reason: "on a pitched base, base-frame x mixes in vertical motion,
  punishing correct climbing."
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  vel_yaw = quat_apply_inverse(
    yaw_quat(asset.data.root_link_quat_w), asset.data.root_link_lin_vel_w
  )
  lin_vel_error = torch.sum(torch.square(command[:, :2] - vel_yaw[:, :2]), dim=1)
  return torch.exp(-lin_vel_error / std**2)


def track_angular_velocity_yaw(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Track commanded base yaw rate only.

  The reference's ``_reward_tracking_ang_vel``. Roll/pitch rate is deliberately
  absent: it is regularized by :func:`ang_vel_xy_l2`, and including it here measured a
  0.063 multiplicative discount on this reward -- effectively switching it off on
  terrain that requires the body to pitch.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_ang_vel_b
  ang_vel_error = torch.square(command[:, 2] - actual[:, 2])
  return torch.exp(-ang_vel_error / std**2)


def directional_velocity_shortfall(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.2,
  required_ratio: float = 0.6,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Bounded cost for failing to make progress along a nonzero command.

  A wide exponential tracking kernel can make standing still locally attractive.
  This term gives zero cost once command-aligned velocity reaches
  ``required_ratio * |command_xy|`` and a maximum cost of one at zero or reverse
  progress.  Lateral drift therefore cannot satisfy a forward command.
  """
  if command_threshold < 0.0:
    raise ValueError("command_threshold must be non-negative")
  if not 0.0 < required_ratio <= 1.0:
    raise ValueError("required_ratio must be in (0, 1]")
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  command_xy = command[:, :2]
  command_speed = torch.linalg.vector_norm(command_xy, dim=1)
  direction = command_xy / command_speed.clamp_min(1.0e-6).unsqueeze(1)
  asset: Entity = env.scene[asset_cfg.name]
  velocity_yaw = quat_apply_inverse(
    yaw_quat(asset.data.root_link_quat_w), asset.data.root_link_lin_vel_w
  )[:, :2]
  progress = torch.sum(velocity_yaw * direction, dim=1)
  required = required_ratio * command_speed
  shortfall = torch.clamp((required - progress) / required.clamp_min(1.0e-6), 0.0, 1.0)
  active = command_speed > command_threshold
  env.extras["log"]["Metrics/command_aligned_progress"] = (
    progress[active].mean() if active.any() else progress.mean() * 0.0
  )
  return torch.square(shortfall) * active.float()


def command_orthogonal_velocity_l2(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.2,
  velocity_scale: float = 0.5,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Bound lateral drift relative to the commanded travel direction.

  This is the command-relative counterpart of the orthogonal-velocity term in
  perceptive-locomotion rewards.  For a forward stair command it measures lateral
  velocity; for a lateral command it measures fore-aft drift.  The cost is gated off
  for standing commands and capped at one so a short terrain-induced slip cannot
  dominate the velocity objective.
  """
  if command_threshold < 0.0:
    raise ValueError("command_threshold must be non-negative")
  if velocity_scale <= 0.0:
    raise ValueError("velocity_scale must be positive")
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  command_xy = command[:, :2]
  command_speed = torch.linalg.vector_norm(command_xy, dim=1)
  direction = command_xy / command_speed.clamp_min(1.0e-6).unsqueeze(1)
  orthogonal = torch.stack((-direction[:, 1], direction[:, 0]), dim=1)

  asset: Entity = env.scene[asset_cfg.name]
  velocity_yaw = quat_apply_inverse(
    yaw_quat(asset.data.root_link_quat_w), asset.data.root_link_lin_vel_w
  )[:, :2]
  drift = torch.abs(torch.sum(velocity_yaw * orthogonal, dim=1))
  cost = torch.square(drift / velocity_scale).clamp(max=1.0)
  active = command_speed > command_threshold
  env.extras["log"]["Metrics/command_orthogonal_velocity"] = (
    drift[active].mean() if active.any() else drift.mean() * 0.0
  )
  return cost * active.float()


def parkour_directional_progress(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.2,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward normalized velocity along the commanded terrain-goal direction.

  This is the bounded quadruped equivalent of Extreme Parkour's
  ``reward_tracking_goal_vel``.  Unlike an exponential tracking reward, standing
  still receives exactly zero and forward progress keeps a direct gradient until
  the commanded speed is reached.  Reverse motion is penalized symmetrically.
  """
  if command_threshold < 0.0:
    raise ValueError("command_threshold must be non-negative")
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  command_xy = command[:, :2]
  command_speed = torch.linalg.vector_norm(command_xy, dim=1)
  direction = command_xy / command_speed.clamp_min(1.0e-6).unsqueeze(1)
  asset: Entity = env.scene[asset_cfg.name]
  velocity_yaw = quat_apply_inverse(
    yaw_quat(asset.data.root_link_quat_w), asset.data.root_link_lin_vel_w
  )[:, :2]
  projected_velocity = torch.sum(velocity_yaw * direction, dim=1)
  normalized = torch.clamp(
    projected_velocity / command_speed.clamp_min(1.0e-6), -1.0, 1.0
  )
  active = command_speed > command_threshold
  return normalized * active.float()


def heading_error_l2(
  env: ManagerBasedRlEnv,
  command_name: str,
) -> torch.Tensor:
  """Penalize squared world-frame heading error under heading control.

  Unlike ``track_angular_velocity``, which flattens once the heading controller
  saturates against ``ranges.ang_vel_z``, this keeps a gradient out to +/-pi.
  Zero for standing and non-heading envs.
  """
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, UniformVelocityCommand), (
    f"Command '{command_name}' carries no heading error."
  )
  active = term.is_heading_env & ~term.is_standing_env
  return torch.where(
    active, torch.square(term.heading_error), torch.zeros_like(term.heading_error)
  )


def stall_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.1,
  speed_threshold: float = 0.2,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize standing still while a nonzero linear velocity command is active.

  Returns the shortfall of the base velocity projected on the commanded
  direction against ``min(commanded speed, speed_threshold)``, so it keeps a
  gradient where ``track_linear_velocity``'s exponential has gone flat. Zero
  when the commanded speed is below ``command_threshold``.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  cmd_speed = torch.linalg.norm(command[:, :2], dim=1)
  direction = command[:, :2] / cmd_speed.clamp(min=1e-6).unsqueeze(-1)
  progress = torch.sum(asset.data.root_link_lin_vel_b[:, :2] * direction, dim=1)
  shortfall = (cmd_speed.clamp(max=speed_threshold) - progress).clamp(min=0.0)
  return torch.where(
    cmd_speed > command_threshold, shortfall, torch.zeros_like(shortfall)
  )


class upright:
  """Reward for keeping the base upright.

  Without ``terrain_sensor_names``, penalizes tilt relative to world up (correct for
  flat ground).

  With ``terrain_sensor_names``, penalizes tilt relative to the terrain surface normal.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self._terrain_sensor_names: tuple[str, ...] | None = cfg.params.get(
      "terrain_sensor_names"
    )
    self._debug_vis_enabled = True
    self._env = env
    self._asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    terrain_sensor_names: tuple[str, ...] | None = None,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]

    if asset_cfg.body_ids:
      body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]  # [B, N, 4]
      body_quat_w = body_quat_w.squeeze(1)  # [B, 4]
    else:
      body_quat_w = asset.data.root_link_quat_w  # [B, 4]

    if terrain_sensor_names is not None:
      terrain_normal = terrain_normal_from_sensors(env, terrain_sensor_names)  # [B, 3]
      # Project terrain normal into body frame. When aligned with the terrain surface
      # this should be (0, 0, 1); XY measures tilt.
      target_b = quat_apply_inverse(body_quat_w, terrain_normal)  # [B, 3]
      xy_squared = torch.sum(torch.square(target_b[:, :2]), dim=1)
    else:
      gravity_w = asset.data.gravity_vec_w  # [3]
      projected_gravity_b = quat_apply_inverse(body_quat_w, gravity_w)
      xy_squared = torch.sum(torch.square(projected_gravity_b[:, :2]), dim=1)

    return torch.exp(-xy_squared / std**2)

  def reset(self, env_ids: torch.Tensor) -> None:
    del env_ids  # Unused.

  def debug_vis(self, visualizer: DebugVisualizer) -> None:
    if not self._debug_vis_enabled or self._terrain_sensor_names is None:
      return

    env = self._env
    asset: Entity = env.scene[self._asset_cfg.name]

    env_indices = list(visualizer.get_env_indices(env.num_envs))
    if not env_indices:
      return

    terrain_normal = terrain_normal_from_sensors(env, self._terrain_sensor_names)
    if self._asset_cfg.body_ids:
      body_quat_w = asset.data.body_link_quat_w[:, self._asset_cfg.body_ids, :].squeeze(
        1
      )
    else:
      body_quat_w = asset.data.root_link_quat_w
    up_local = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand_as(
      body_quat_w[:, :3]
    )
    body_up_w = quat_apply(body_quat_w, up_local)

    positions = asset.data.root_link_pos_w.cpu().numpy()
    offset = np.array([0.0, 0.3, 0.0])
    terrain_normal_np = terrain_normal.cpu().numpy()
    body_up_np = body_up_w.cpu().numpy()
    scale = 0.25

    for i in env_indices:
      origin = positions[i] + offset
      # Terrain normal (magenta).
      visualizer.add_arrow(
        start=origin,
        end=origin + terrain_normal_np[i] * scale,
        color=(0.8, 0.2, 0.8, 0.8),
        width=0.01,
      )
      # Body up (orange).
      visualizer.add_arrow(
        start=origin,
        end=origin + body_up_np[i] * scale,
        color=(1.0, 0.5, 0.0, 0.8),
        width=0.01,
      )


def self_collision_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """Penalize self-collisions.

  When the sensor provides force history (from ``history_length > 0``),
  counts substeps where any contact force exceeds *force_threshold*.
  Falls back to the instantaneous ``found`` count otherwise.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3]
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (force_mag > force_threshold).any(dim=1)  # [B, H]
    return hit.sum(dim=-1).float()  # [B]
  assert data.found is not None
  return data.found.sum(dim=-1).float()


def body_angular_velocity_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize excessive body angular velocities."""
  asset: Entity = env.scene[asset_cfg.name]
  ang_vel = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :]
  ang_vel = ang_vel.squeeze(1)
  ang_vel_xy = ang_vel[:, :2]  # Don't penalize z-angular velocity.
  return torch.sum(torch.square(ang_vel_xy), dim=1)


def angular_momentum_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Penalize whole-body angular momentum to encourage natural arm swing."""
  angmom_sensor: BuiltinSensor = env.scene[sensor_name]
  angmom = angmom_sensor.data
  angmom_magnitude_sq = torch.sum(torch.square(angmom), dim=-1)
  angmom_magnitude = torch.sqrt(angmom_magnitude_sq)
  env.extras["log"]["Metrics/angular_momentum_mean"] = torch.mean(angmom_magnitude)
  return angmom_magnitude_sq


def feet_air_time(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold_min: float = 0.05,
  threshold_max: float = 0.5,
  command_name: str | None = None,
  command_threshold: float = 0.5,
) -> torch.Tensor:
  """Reward feet air time."""
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  current_air_time = sensor_data.current_air_time
  assert current_air_time is not None
  in_range = (current_air_time > threshold_min) & (current_air_time < threshold_max)
  reward = torch.sum(in_range.float(), dim=1)
  in_air = current_air_time > 0
  num_in_air = torch.sum(in_air.float())
  mean_air_time = torch.sum(current_air_time * in_air.float()) / torch.clamp(
    num_in_air, min=1
  )
  env.extras["log"]["Metrics/air_time_mean"] = mean_air_time
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      scale = (total_command > command_threshold).float()
      reward *= scale
  return reward


def feet_air_time_at_touchdown(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold: float,
  command_name: str | None = None,
  command_threshold: float = 0.1,
) -> torch.Tensor:
  """Reward completed swing duration when each foot touches down.

  This is the phase-free formulation used by the standard ANYmal velocity task:
  ``last_air_time - threshold`` is paid once on first contact. Short, chattering
  steps are therefore negative, while sufficiently long swings are positive.
  The existing :func:`feet_air_time` instead rewards every frame inside an
  air-time interval and is retained for tasks that rely on that behavior.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  last_air_time = sensor.data.last_air_time
  assert last_air_time is not None, (
    "feet_air_time_at_touchdown requires track_air_time=True"
  )
  first_contact = sensor.compute_first_contact(dt=env.step_dt)
  reward = torch.sum((last_air_time - threshold) * first_contact.float(), dim=1)

  num_landings = torch.sum(first_contact.float())
  mean_air_time = torch.sum(last_air_time * first_contact.float()) / torch.clamp(
    num_landings, min=1
  )
  env.extras["log"]["Metrics/touchdown_air_time_mean"] = mean_air_time

  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    command_magnitude = torch.linalg.norm(command[:, :2], dim=1) + torch.abs(
      command[:, 2]
    )
    reward *= (command_magnitude > command_threshold).float()
  return reward


def touchdown_impact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 80.0,
  force_scale: float = 80.0,
  max_penalty: float = 25.0,
) -> torch.Tensor:
  """Penalize excessive vertical force at touchdown.

  The maximum vertical force from the sensor history is used for each foot, so
  impacts that occur between policy updates are not lost.  Normal support below
  ``force_threshold`` is free; only the normalized squared excess is penalized.
  The per-environment cost is capped to keep contact outliers from destabilizing
  value learning.
  """
  if force_threshold < 0.0:
    raise ValueError("force_threshold must be non-negative")
  if force_scale <= 0.0:
    raise ValueError("force_scale must be positive")
  if max_penalty <= 0.0:
    raise ValueError("max_penalty must be positive")

  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force_history
  if forces is None:
    forces = sensor_data.force.unsqueeze(2)  # [B, N, 1, 3]

  peak_vertical = torch.amax(torch.abs(forces[..., 2]), dim=-1)  # [B, N]
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)
  excess = torch.clamp(peak_vertical - force_threshold, min=0.0) / force_scale
  cost = torch.sum(torch.square(excess) * first_contact.float(), dim=1)

  landed = first_contact.float()
  num_landings = torch.sum(landed)
  mean_peak_force = torch.sum(peak_vertical * landed) / torch.clamp(num_landings, min=1)
  env.extras["log"]["Metrics/peak_landing_force_mean"] = mean_peak_force
  return torch.clamp(cost, max=max_penalty)


def touchdown_tangential_impact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  max_horizontal_ratio: float = 0.4,
  force_scale: float = 40.0,
  max_penalty: float = 25.0,
) -> torch.Tensor:
  """Penalize sticky horizontal impulses only when a foot touches down.

  Propulsive contact below ``max_horizontal_ratio * |Fz|`` is free.  For each
  foot, the worst excess over the sensor-history window is normalized, squared,
  gated on first contact, and capped.  This targets high-friction trip impulses
  without suppressing ordinary stance forces.
  """
  if max_horizontal_ratio < 0.0:
    raise ValueError("max_horizontal_ratio must be non-negative")
  if force_scale <= 0.0:
    raise ValueError("force_scale must be positive")
  if max_penalty <= 0.0:
    raise ValueError("max_penalty must be positive")

  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force_history
  if forces is None:
    forces = sensor_data.force.unsqueeze(2)  # [B, N, 1, 3]

  horizontal = torch.linalg.vector_norm(forces[..., :2], dim=-1)
  vertical = torch.abs(forces[..., 2])
  excess = torch.clamp(horizontal - max_horizontal_ratio * vertical, min=0.0)
  peak_excess = torch.amax(excess, dim=-1) / force_scale  # [B, N]
  peak_horizontal = torch.amax(horizontal, dim=-1)  # [B, N]
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)
  cost = torch.sum(torch.square(peak_excess) * first_contact.float(), dim=1)

  landed = first_contact.float()
  num_landings = torch.sum(landed)
  mean_peak_horizontal = torch.sum(peak_horizontal * landed) / torch.clamp(
    num_landings, min=1
  )
  env.extras["log"]["Metrics/peak_touchdown_tangential_force_mean"] = (
    mean_peak_horizontal
  )
  return torch.clamp(cost, max=max_penalty)


def root_tilt_barrier(
  env: ManagerBasedRlEnv,
  free_angle: float = 0.261799,
  angle_scale: float = 0.261799,
  max_penalty: float = 25.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize tilt beyond a free recovery margin with a bounded barrier.

  The ordinary flat-orientation cost is deliberately gentle near upright and
  does not strongly distinguish a recoverable lean from an imminent fall. This
  term is zero through ``free_angle`` (15 degrees by default), then grows with
  the squared normalized excess. It teaches active recovery under pushes while
  leaving the normal gait's roll and pitch unmodified.
  """
  if free_angle < 0.0:
    raise ValueError("free_angle must be non-negative")
  if angle_scale <= 0.0:
    raise ValueError("angle_scale must be positive")
  if max_penalty <= 0.0:
    raise ValueError("max_penalty must be positive")

  asset: Entity = env.scene[asset_cfg.name]
  projected_gravity = asset.data.projected_gravity_b
  tilt = torch.acos(torch.clamp(-projected_gravity[:, 2], min=-1.0, max=1.0))
  excess = torch.clamp(tilt - free_angle, min=0.0) / angle_scale
  return torch.clamp(torch.square(excess), max=max_penalty)


class touchdown_foot_velocity:
  """Penalize residual horizontal swing velocity immediately before touchdown.

  High-friction ground can stop a foot almost instantly, so the velocity after
  contact may be near zero even though the resulting impulse tips the robot.
  This stateful term caches the foot-site velocity from the previous policy
  step and charges its thresholded magnitude only when the contact sensor
  reports a new landing.  The cost is capped to keep isolated bad contacts from
  destabilizing value learning.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
    asset: Entity = env.scene[asset_cfg.name]
    current_velocity = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
    self.previous_foot_velocity = torch.zeros_like(current_velocity)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.previous_foot_velocity[env_ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    speed_threshold: float = 0.2,
    speed_scale: float = 0.5,
    max_penalty: float = 25.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    if speed_threshold < 0.0:
      raise ValueError("speed_threshold must be non-negative")
    if speed_scale <= 0.0:
      raise ValueError("speed_scale must be positive")
    if max_penalty <= 0.0:
      raise ValueError("max_penalty must be positive")

    asset: Entity = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene[sensor_name]
    current_velocity = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
    previous_speed = torch.linalg.vector_norm(self.previous_foot_velocity, dim=-1)
    first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)

    excess = torch.clamp(previous_speed - speed_threshold, min=0.0) / speed_scale
    landed = first_contact.float()
    cost = torch.sum(torch.square(excess) * landed, dim=1)
    num_landings = torch.sum(landed)
    mean_touchdown_speed = torch.sum(previous_speed * landed) / torch.clamp(
      num_landings, min=1
    )
    env.extras["log"]["Metrics/touchdown_foot_xy_speed_mean"] = mean_touchdown_speed

    self.previous_foot_velocity.copy_(current_velocity)
    return torch.clamp(cost, max=max_penalty)


def feet_clearance_body(
  env: ManagerBasedRlEnv,
  target_height: float,
  speed_tanh_mult: float | None = None,
  command_name: str | None = None,
  command_threshold: float = 0.05,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize swing-foot height away from a target measured in the BASE frame.

  Port of HIMLoco's ``_reward_foot_clearance`` (the reference implementation for
  blind stair climbing). Two properties distinguish it from :func:`feet_clearance`,
  and both matter:

  * The error is **squared**, so its gradient with respect to foot height grows with
    the error. :func:`feet_clearance` uses an absolute error, whose height gradient
    is constant -- which makes shrinking the velocity factor the cheaper way to
    reduce the cost, i.e. it discourages moving the feet at all while the target is
    out of reach.
  * Height is measured in the **base frame** against a negative target, so the term
    couples to base height: raising the body and folding the leg both help. Pair it
    with :func:`base_height_terrain_l2`, which regulates the other half of that pair.

  Velocity-weighted, so stance feet (which are not moving) contribute ~0 and the
  term shapes the swing phase only.

  Args:
    target_height: Target foot height in the base frame, metres. **Negative** (the
      foot is below the base). Ground clearance is ``base_height + target_height``.
    command_name: If set, the term is gated on a nonzero velocity command.
    command_threshold: Gate threshold on ``|cmd_xy| + |cmd_yaw|``.
    asset_cfg: Must have ``site_names`` populated with the foot sites.
  """
  asset: Entity = env.scene[asset_cfg.name]
  root_pos_w = asset.data.root_link_pos_w.unsqueeze(1)  # [B, 1, 3]
  root_vel_w = asset.data.root_link_lin_vel_w.unsqueeze(1)  # [B, 1, 3]
  foot_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids]  # [B, F, 3]
  foot_vel_w = asset.data.site_lin_vel_w[:, asset_cfg.site_ids]  # [B, F, 3]

  num_feet = foot_pos_w.shape[1]
  quat_w = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, num_feet, -1)
  foot_pos_b = quat_apply_inverse(quat_w, foot_pos_w - root_pos_w)  # [B, F, 3]
  foot_vel_b = quat_apply_inverse(quat_w, foot_vel_w - root_vel_w)  # [B, F, 3]

  height_error = torch.square(foot_pos_b[..., 2] - target_height)  # [B, F]
  lateral_speed = torch.linalg.vector_norm(foot_vel_b[..., :2], dim=-1)  # [B, F]
  if speed_tanh_mult is not None:
    if speed_tanh_mult <= 0.0:
      raise ValueError("speed_tanh_mult must be positive")
    lateral_speed = torch.tanh(speed_tanh_mult * lateral_speed)
  cost = torch.sum(height_error * lateral_speed, dim=1)

  env.extras["log"]["Metrics/foot_height_body_mean"] = foot_pos_b[..., 2].mean()

  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      total_command = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
      cost = cost * (total_command > command_threshold).float()
  return cost


def excessive_contact_force(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 100.0,
) -> torch.Tensor:
  """Penalize the squared foot-contact force above a free threshold.

  The strongest force over the contact sensor's substep history is used so a short
  collision cannot disappear before the policy step.  This mirrors IsaacLab's
  ``contact_forces_l2`` term while preserving Mjlab's contact-history semantics.
  """
  if force_threshold < 0.0:
    raise ValueError("force_threshold must be non-negative")
  sensor: ContactSensor = env.scene[sensor_name]
  force = sensor.data.force
  assert force is not None
  history = sensor.data.force_history
  if history is None:
    peak = torch.linalg.vector_norm(force, dim=-1)
  else:
    peak = torch.linalg.vector_norm(history, dim=-1).amax(dim=-1)
  excess = torch.clamp(peak - force_threshold, min=0.0)
  env.extras["log"]["Metrics/foot_contact_force_excess_mean"] = excess.mean()
  return torch.square(excess).sum(dim=1)


def feet_contact_without_command(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward settled foot contact while the commanded velocity is near zero."""
  sensor: ContactSensor = env.scene[sensor_name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  asset: Entity = env.scene[asset_cfg.name]
  first_contact = sensor.compute_first_contact(dt=env.step_dt).float()
  standing = torch.linalg.vector_norm(command, dim=1) < command_threshold
  upright = torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
  return first_contact.sum(dim=1) * standing.float() * upright


def feet_stumble(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  horizontal_vertical_ratio: float = 4.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Flag feet whose horizontal contact force dominates vertical support."""
  if horizontal_vertical_ratio <= 0.0:
    raise ValueError("horizontal_vertical_ratio must be positive")
  sensor: ContactSensor = env.scene[sensor_name]
  force = sensor.data.force
  assert force is not None
  history = sensor.data.force_history
  forces = force.unsqueeze(2) if history is None else history
  horizontal = torch.linalg.vector_norm(forces[..., :2], dim=-1)
  vertical = torch.abs(forces[..., 2])
  stumbled = (horizontal > horizontal_vertical_ratio * vertical).any(dim=(1, 2))
  asset: Entity = env.scene[asset_cfg.name]
  upright = torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
  env.extras["log"]["Metrics/feet_stumble_frac"] = stumbled.float().mean()
  return stumbled.float() * upright


class diagonal_gait_reward:
  """Lightly bias quadruped contact timing toward a diagonal trot.

  This is the gait term used by the successful blind-stair reference.  It matches
  air/contact clocks within each diagonal pair and anti-synchronizes clocks across
  the two pairs.  The term is inactive while both command and body speed are small.

  Optional ``terrain_names`` confines the bias to those sub-terrains, for tasks
  that want a trot on open ground without prescribing footfall timing on stairs.
  Left at ``None`` the term applies everywhere, unchanged.

  Note that this objective and ``Metrics/diagonal_support`` are only loosely
  coupled: it matches contact *clocks* rather than requiring the strict
  one-diagonal-pair-down instant the metric counts.  A reference run reached a raw
  value of ~0.677 here while ``diagonal_support`` was still 0.246, so judge gait
  changes on the metric rather than on this reward.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    sensor: ContactSensor = env.scene[cfg.params["sensor_name"]]
    pairs: tuple[tuple[str, str], tuple[str, str]] = cfg.params["synced_feet_pairs"]
    if len(pairs) != 2 or any(len(pair) != 2 for pair in pairs):
      raise ValueError("synced_feet_pairs must contain exactly two foot pairs")
    indices = {name: i for i, name in enumerate(sensor.primary_names)}
    missing = sorted({name for pair in pairs for name in pair} - set(indices))
    if missing:
      raise ValueError(
        f"Gait feet {missing} are not primaries of sensor '{sensor.cfg.name}': "
        f"{sensor.primary_names}"
      )
    self._sensor = sensor
    self._pairs = tuple(tuple(indices[name] for name in pair) for pair in pairs)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    synced_feet_pairs: tuple[tuple[str, str], tuple[str, str]],
    std: float,
    max_err: float,
    command_name: str,
    command_threshold: float,
    velocity_threshold: float,
    terrain_names: tuple[str, ...] | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    del sensor_name, synced_feet_pairs
    if std <= 0.0:
      raise ValueError("std must be positive")
    if max_err <= 0.0:
      raise ValueError("max_err must be positive")
    air = self._sensor.data.current_air_time
    contact = self._sensor.data.current_contact_time
    assert air is not None and contact is not None, (
      "diagonal_gait_reward requires track_air_time=True"
    )

    def clipped_square(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
      return torch.square(lhs - rhs).clamp(max=max_err**2)

    def sync(i: int, j: int) -> torch.Tensor:
      error = clipped_square(air[:, i], air[:, j])
      error += clipped_square(contact[:, i], contact[:, j])
      return torch.exp(-error / std)

    def asynchronous(i: int, j: int) -> torch.Tensor:
      error = clipped_square(air[:, i], contact[:, j])
      error += clipped_square(contact[:, i], air[:, j])
      return torch.exp(-error / std)

    (a, b), (c, d) = self._pairs
    reward = sync(a, b) * sync(c, d)
    reward *= asynchronous(a, c) * asynchronous(b, d)
    reward *= asynchronous(a, d) * asynchronous(c, b)

    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    asset: Entity = env.scene[asset_cfg.name]
    commanded = torch.linalg.vector_norm(command, dim=1) > command_threshold
    moving = (
      torch.linalg.vector_norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
      > velocity_threshold
    )
    upright = torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    reward = reward * (commanded | moving).float() * upright

    if terrain_names is not None:
      # Confine the trot bias to the named sub-terrains. A gait that suits flat
      # and sloped ground is not necessarily the gait that clears a riser, so the
      # excluded columns are left to find their own footfall timing.
      mask = _terrain_type_mask(env, terrain_names)
      reward = torch.zeros_like(reward) if mask is None else reward * mask.float()
    return reward


def base_height_terrain_l2(
  env: ManagerBasedRlEnv,
  target_height: float,
  sensor_name: str = "foot_height_scan",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize base height away from a target, measured relative to the terrain.

  Port of HIMLoco's ``_reward_base_height``, which measures against
  ``_get_base_heights()`` rather than world z. :func:`base_height_l2` and
  :func:`track_base_height_exp` both use world z and so assume flat ground -- on a
  raised step they would make the robot crouch to hit the world-z target.

  Ground height is the mean terrain z under the feet, taken from the per-foot
  ``TerrainHeightSensor`` frames; this stays continuous as the robot rolls onto a
  stair, whereas a median over the base footprint jumps by a full step height.

  Without this term nothing prevents the policy from crouching, and a crouched
  quadruped cannot get a foot over a riser -- so it is the necessary partner of
  :func:`feet_clearance_body`.
  """
  return torch.square(
    _base_height_terrain_error(env, target_height, sensor_name, asset_cfg)
  )


def base_height_terrain_l1(
  env: ManagerBasedRlEnv,
  target_height: float,
  sensor_name: str = "foot_height_scan",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Absolute-error variant of :func:`base_height_terrain_l2`.

  This is the form the *working* HIM reference uses. The only functional difference
  between the reference checkout that climbs stairs (terrain level 5.66/9 on this
  robot) and the one that collapses to level 0 is that the working one changed this
  term from ``square`` to ``abs``.

  The reason is gradient scale near the target. At weight -1.0 a 5 cm error costs
  0.05/step under ``abs`` but only 0.0025/step under ``square`` -- the squared form is
  a rounding error next to a tracking reward of ~0.85, and it measured exactly that:
  -0.006/step here versus -0.021 to -0.040 in the working reference. On stairs the
  body height is what keeps the trunk clear of the next riser, so this term has to be
  a real signal rather than a tie-breaker.
  """
  return torch.abs(
    _base_height_terrain_error(env, target_height, sensor_name, asset_cfg)
  )


def _base_height_terrain_error(
  env: ManagerBasedRlEnv,
  target_height: float,
  sensor_name: str,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Signed terrain-relative base-height error, shared by the l1/l2 forms."""
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, TerrainHeightSensor), (
    f"'{sensor_name}' must be a TerrainHeightSensor, got {type(sensor).__name__}."
  )
  data = sensor.data
  ground_z = data.frame_pos_w[..., 2] - data.heights  # [B, F]
  asset: Entity = env.scene[asset_cfg.name]
  height = asset.data.root_link_pos_w[:, 2] - ground_z.mean(dim=-1)
  env.extras["log"]["Metrics/base_height_terrain_mean"] = height.mean()
  return height - target_height


def joint_power(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Penalize mechanical power, ``sum |joint_vel| * |torque|``.

  Port of HIMLoco's ``_reward_joint_power``. Unlike squared velocity or squared
  torque penalties it charges only for work actually done, so it damps thrashing
  without taxing the fast, lightly-loaded joint motion a swing phase needs.
  """
  asset: Entity = env.scene[asset_cfg.name]
  joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
  torque = asset.data.actuator_force[:, asset_cfg.actuator_ids]
  return torch.sum(torch.abs(joint_vel) * torch.abs(torque), dim=1)


def feet_regulation(
  env: ManagerBasedRlEnv,
  height_sensor_name: str,
  base_height_target: float,
  decay_fraction: float = 0.025,
  terrain_names: tuple[str, ...] | None = None,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize horizontal foot motion close to the ground.

  Equation (9) of the CTS paper (Concurrent Teacher-Student RL for Legged Locomotion,
  RA-L 2024), whose stated motivation is exactly the failure mode measured here: an RL
  swing leg "tends to move along the shortest trajectory, keeping [the feet] close to the
  ground throughout", producing motion "neither visually appealing nor well-suited for
  unstructured terrains", where optimal control instead has the feet "takeoff and
  touchdown vertically"::

      r_fr = sum_feet ||v_xy_foot||^2 * exp(-p_z_foot / (0.025 * h_des))

  Unlike :func:`feet_clearance` this names no target height. It simply makes horizontal
  travel expensive in proportion to how close the foot is to the ground, so the cheap way
  to move a foot forward is to lift it first. The exponential decays over
  ``decay_fraction * base_height_target`` -- 8.25 mm at the 0.33 m base target -- so it
  is inert once a foot is properly clear and concentrated exactly where a skimming gait
  operates.
  """
  if base_height_target <= 0.0:
    raise ValueError("base_height_target must be positive")
  if decay_fraction <= 0.0:
    raise ValueError("decay_fraction must be positive")
  asset: Entity = env.scene[asset_cfg.name]
  height_sensor = env.scene[height_sensor_name]
  assert isinstance(height_sensor, TerrainHeightSensor), (
    f"feet_regulation requires a TerrainHeightSensor, got "
    f"{type(height_sensor).__name__}"
  )
  # Height above the terrain directly under each foot, so this stays correct on stairs
  # and slopes rather than measuring world z.
  foot_height = height_sensor.data.heights  # [B, F]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, F, 2]
  speed_squared = torch.sum(torch.square(foot_vel_xy), dim=-1)  # [B, F]
  proximity = torch.exp(
    -foot_height.clamp(min=0.0) / (decay_fraction * base_height_target)
  )
  penalty = torch.sum(speed_squared * proximity, dim=1)
  if terrain_names is not None:
    # Confine the penalty to the named sub-terrains. Measured at -1.0 this term gives
    # the best swing clearance and velocity tracking of any arm on open ground, but on a
    # stair column it penalises exactly the horizontal carry that places a foot on the
    # tread, and the fall rate rose 14x over 8000 iterations until the curriculum
    # demoted. An unresolvable gate leaves the term inert, matching
    # ``diagonal_gait_reward``; fixed-terrain evaluation is that case.
    mask = _terrain_type_mask(env, terrain_names)
    penalty = torch.zeros_like(penalty) if mask is None else penalty * mask.float()
  return penalty


def feet_clearance(
  env: ManagerBasedRlEnv,
  target_height: float,
  height_sensor_name: str,
  command_name: str | None = None,
  command_threshold: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize deviation from target clearance height, weighted by foot velocity."""
  asset: Entity = env.scene[asset_cfg.name]
  height_sensor = env.scene[height_sensor_name]
  assert isinstance(height_sensor, TerrainHeightSensor), (
    f"feet_clearance requires a TerrainHeightSensor, got {type(height_sensor).__name__}"
  )
  foot_height = height_sensor.data.heights  # [B, F]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, F, 2]
  vel_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, F]
  delta = torch.abs(foot_height - target_height)  # [B, F]
  cost = torch.sum(delta * vel_norm, dim=1)  # [B]
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      active = (total_command > command_threshold).float()
      cost = cost * active
  return cost


class feet_swing_height:
  """Penalize deviation from target swing height, evaluated at landing."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    height_sensor = env.scene[cfg.params["height_sensor_name"]]
    assert isinstance(height_sensor, TerrainHeightSensor), (
      f"feet_swing_height requires a TerrainHeightSensor, got {type(height_sensor).__name__}"
    )
    num_feet = height_sensor.num_frames
    self.peak_heights = torch.zeros(
      (env.num_envs, num_feet), device=env.device, dtype=torch.float32
    )
    self.step_dt = env.step_dt

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    height_sensor_name: str,
    target_height: float,
    command_name: str,
    command_threshold: float,
  ) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene[sensor_name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    height_sensor: TerrainHeightSensor = env.scene[height_sensor_name]
    foot_heights = height_sensor.data.heights
    in_air = contact_sensor.data.found == 0
    self.peak_heights = torch.where(
      in_air,
      torch.maximum(self.peak_heights, foot_heights),
      self.peak_heights,
    )
    first_contact = contact_sensor.compute_first_contact(dt=self.step_dt)
    linear_norm = torch.norm(command[:, :2], dim=1)
    angular_norm = torch.abs(command[:, 2])
    total_command = linear_norm + angular_norm
    active = (total_command > command_threshold).float()
    error = self.peak_heights / target_height - 1.0
    cost = torch.sum(torch.square(error) * first_contact.float(), dim=1) * active
    num_landings = torch.sum(first_contact.float())
    peak_heights_at_landing = self.peak_heights * first_contact.float()
    mean_peak_height = torch.sum(peak_heights_at_landing) / torch.clamp(
      num_landings, min=1
    )
    env.extras["log"]["Metrics/peak_height_mean"] = mean_peak_height
    self.peak_heights = torch.where(
      first_contact,
      torch.zeros_like(self.peak_heights),
      self.peak_heights,
    )
    return cost


def _terrain_type_mask(
  env: ManagerBasedRlEnv, terrain_names: tuple[str, ...]
) -> torch.Tensor | None:
  """Boolean mask of envs standing on any of ``terrain_names``.

  Returns ``None`` when the gate cannot be resolved -- no terrain, no generator,
  or none of the requested names present -- so callers can fall back to leaving
  the term inactive instead of raising. Fixed-terrain evaluation swaps the
  training generator for a single sub-terrain, which is exactly that case; see
  the same guard in :func:`_stair_height_per_env`.
  """
  terrain = env.scene.terrain
  if terrain is None or terrain.cfg.terrain_generator is None or not terrain_names:
    return None
  names = tuple(terrain.cfg.terrain_generator.sub_terrains)
  active_names = tuple(name for name in terrain_names if name in names)
  if not active_names:
    return None
  type_ids = torch.tensor(
    [names.index(name) for name in active_names], device=env.device
  )
  return torch.isin(terrain.terrain_types, type_ids)


def _stair_height_per_env(
  env: ManagerBasedRlEnv,
  stair_terrain_names: tuple[str, ...],
  step_height_levels: tuple[float, ...],
) -> torch.Tensor:
  heights = torch.zeros(env.num_envs, device=env.device)
  terrain = env.scene.terrain
  if (
    terrain is None or terrain.cfg.terrain_generator is None or not stair_terrain_names
  ):
    return heights
  if not step_height_levels:
    raise ValueError("step_height_levels must not be empty")
  names = tuple(terrain.cfg.terrain_generator.sub_terrains)
  # Fixed-terrain evaluation replaces the training generator with a single
  # terrain (for example ``flat``).  In that case the stair-only reward must be
  # inactive instead of making an otherwise valid policy rollout fail.
  active_names = tuple(name for name in stair_terrain_names if name in names)
  if not active_names:
    return heights
  type_ids = torch.tensor(
    [names.index(name) for name in active_names], device=env.device
  )
  mask = torch.isin(terrain.terrain_types, type_ids)
  levels = torch.tensor(step_height_levels, device=env.device)
  level_ids = terrain.terrain_levels.clamp(max=len(step_height_levels) - 1)
  heights[mask] = levels[level_ids[mask]]
  return heights


def track_linear_velocity_xy_yaw_frame_off_stairs(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  stair_terrain_names: tuple[str, ...],
  step_height_levels: tuple[float, ...],
  stair_scale: float = 0.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Scale ordinary velocity tracking where a stair waypoint is active.

  The default preserves the historical off-stairs behavior. A small non-zero
  ``stair_scale`` can keep a forward command gradient on stairs without letting
  generic tracking dominate the terrain waypoint objective.
  """
  if not 0.0 <= stair_scale <= 1.0:
    raise ValueError(f"stair_scale must be in [0, 1], got {stair_scale}")
  reward = track_linear_velocity_xy_yaw_frame(env, std, command_name, asset_cfg)
  stair_height = _stair_height_per_env(env, stair_terrain_names, step_height_levels)
  scale = torch.where(
    stair_height > 0.0,
    torch.full_like(stair_height, stair_scale),
    torch.ones_like(stair_height),
  )
  return reward * scale


def bounded_lateral_deviation(
  lateral_error: torch.Tensor, free_width: float, scale: float
) -> torch.Tensor:
  """Unit-bounded corridor cost with a free band around the course centre."""
  if free_width < 0.0 or scale <= 0.0:
    raise ValueError("free_width must be non-negative and scale positive")
  return torch.square(torch.relu(lateral_error - free_width) / scale).clamp(0.0, 1.0)


def stair_lateral_deviation(
  env: ManagerBasedRlEnv,
  stair_terrain_names: tuple[str, ...],
  step_height_levels: tuple[float, ...],
  free_width: float = 0.15,
  scale: float = 0.30,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize leaving the straight stair corridor; inactive elsewhere."""
  starts = getattr(env, "_stair_episode_start_root_pos_w", None)
  if starts is None:
    return torch.zeros(env.num_envs, device=env.device)
  asset: Entity = env.scene[asset_cfg.name]
  lateral_error = torch.abs(asset.data.root_link_pos_w[:, 1] - starts[:, 1])
  stair_height = _stair_height_per_env(env, stair_terrain_names, step_height_levels)
  return (
    bounded_lateral_deviation(lateral_error, free_width, scale)
    * (stair_height > 0.0).float()
  )


def crossed_stair_levels(
  forward_distance: torch.Tensor,
  height_gain: torch.Tensor,
  step_height: torch.Tensor,
  *,
  approach_length: float,
  step_width: float,
  num_steps: int,
  height_tolerance: float,
) -> torch.Tensor:
  """Return the number of stair risers crossed in both x and z.

  Requiring both coordinates prevents running into a riser from being mistaken for
  progress.  The helper accepts either per-environment values or per-foot matrices;
  ``step_height`` is broadcast over the remaining dimensions.
  """
  if approach_length < 0.0 or step_width <= 0.0:
    raise ValueError("approach_length must be non-negative and step_width positive")
  if num_steps <= 0 or height_tolerance < 0.0:
    raise ValueError("num_steps must be positive and height_tolerance non-negative")
  while step_height.ndim < forward_distance.ndim:
    step_height = step_height.unsqueeze(-1)
  x_level = torch.floor((forward_distance - approach_length) / step_width) + 1.0
  x_level = x_level.clamp(0.0, float(num_steps))
  safe_height = step_height.clamp_min(1.0e-6)
  z_level = torch.floor((height_gain + height_tolerance) / safe_height)
  z_level = torch.where(
    step_height > 1.0e-6,
    z_level,
    torch.full_like(z_level, float(num_steps)),
  ).clamp(0.0, float(num_steps))
  return torch.minimum(x_level, z_level).to(dtype=torch.long)


def stair_waypoint_velocity_progress(
  root_pos_w: torch.Tensor,
  root_vel_w: torch.Tensor,
  episode_start_w: torch.Tensor,
  crossed_levels: torch.Tensor,
  command_speed: torch.Tensor,
  *,
  approach_length: float,
  step_width: float,
  num_steps: int,
  landing_distance: float | None = None,
) -> torch.Tensor:
  """Project velocity toward the next tread, then the top landing.

  ``approach_length`` is the first tread-centre distance used by the existing
  curriculum. Once every riser is crossed, ``landing_distance`` prevents the
  final waypoint from remaining behind the robot on the last tread.
  """
  if landing_distance is not None:
    final_tread_center = approach_length + (num_steps - 1) * step_width
    if landing_distance <= final_tread_center:
      raise ValueError(
        "landing_distance must be beyond the final tread centre, got "
        f"{landing_distance} <= {final_tread_center}"
      )
  next_level = crossed_levels.clamp(0, num_steps - 1).to(root_pos_w.dtype)
  target_distance = approach_length + next_level * step_width
  if landing_distance is not None:
    target_distance = torch.where(
      crossed_levels >= num_steps,
      torch.full_like(target_distance, landing_distance),
      target_distance,
    )
  target_xy = episode_start_w[:, :2].clone()
  target_xy[:, 0] += target_distance
  offset = target_xy - root_pos_w[:, :2]
  direction = offset / torch.linalg.vector_norm(offset, dim=1).clamp_min(
    1.0e-6
  ).unsqueeze(1)
  projected = torch.sum(root_vel_w[:, :2] * direction, dim=1)
  return torch.clamp(projected / command_speed.clamp_min(1.0e-6), -1.0, 1.0)


def parkour_stair_waypoint_progress(
  env: ManagerBasedRlEnv,
  command_name: str,
  stair_terrain_names: tuple[str, ...],
  step_height_levels: tuple[float, ...],
  approach_length: float,
  step_width: float,
  num_steps: int,
  landing_distance: float | None = None,
  height_tolerance: float = 0.002,
  command_threshold: float = 0.2,
  non_stair_reward: bool = True,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Extreme-Parkour progress toward the next genuine stair waypoint.

  On non-stair terrain this is the normal command-direction progress.  On an
  upward stair, the target remains the centre of the current tread until both
  root x and z have crossed it.  Walking around a riser therefore points the
  waypoint behind the robot and cannot collect forward progress indefinitely.
  """
  if command_threshold < 0.0:
    raise ValueError("command_threshold must be non-negative")
  reward = parkour_directional_progress(
    env,
    command_name=command_name,
    command_threshold=command_threshold,
    asset_cfg=asset_cfg,
  )
  starts = getattr(env, "_stair_episode_start_root_pos_w", None)
  if starts is None:
    raise RuntimeError(
      "parkour_stair_waypoint_progress requires reset_root_state_uniform_by_terrain"
    )
  heights = _stair_height_per_env(env, stair_terrain_names, step_height_levels)
  stair_mask = heights > 0.0
  if not torch.any(stair_mask):
    return reward if non_stair_reward else torch.zeros_like(reward)

  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  command_speed = torch.linalg.vector_norm(command[:, :2], dim=1)
  asset: Entity = env.scene[asset_cfg.name]
  settle_stair_start_height(env, starts, asset.data.root_link_pos_w[:, 2])
  displacement = asset.data.root_link_pos_w - starts
  level = crossed_stair_levels(
    displacement[:, 0],
    displacement[:, 2],
    heights,
    approach_length=approach_length,
    step_width=step_width,
    num_steps=num_steps,
    height_tolerance=height_tolerance,
  )
  waypoint_reward = stair_waypoint_velocity_progress(
    asset.data.root_link_pos_w,
    asset.data.root_link_lin_vel_w,
    starts,
    level,
    command_speed,
    approach_length=approach_length,
    step_width=step_width,
    num_steps=num_steps,
    landing_distance=landing_distance,
  )
  active = command_speed > command_threshold
  waypoint_reward *= active.float()
  lateral_error = torch.abs(asset.data.root_link_pos_w[:, 1] - starts[:, 1])
  env.extras["log"]["Metrics/stair_waypoint_lateral_error"] = lateral_error[
    stair_mask
  ].mean()
  if not non_stair_reward:
    reward = torch.zeros_like(reward)
  return torch.where(stair_mask, waypoint_reward, reward)


def stair_waypoint_direction(
  env: ManagerBasedRlEnv,
  command_name: str,
  stair_terrain_names: tuple[str, ...],
  step_height_levels: tuple[float, ...],
  approach_length: float,
  step_width: float,
  num_steps: int,
  landing_distance: float | None = None,
  height_tolerance: float = 0.002,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Return the current terrain waypoint direction in the robot yaw frame."""
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  command_xy = command[:, :2]
  direction_b = command_xy / torch.linalg.vector_norm(command_xy, dim=1).clamp_min(
    1.0e-6
  ).unsqueeze(1)
  starts = getattr(env, "_stair_episode_start_root_pos_w", None)
  if starts is None:
    # ObservationManager probes term shapes before reset events run.  The
    # command direction has the same shape and is replaced by the true waypoint
    # immediately after the first reset establishes episode starts.
    return direction_b
  heights = _stair_height_per_env(env, stair_terrain_names, step_height_levels)
  stair_mask = heights > 0.0
  if not torch.any(stair_mask):
    return direction_b

  asset: Entity = env.scene[asset_cfg.name]
  settle_stair_start_height(env, starts, asset.data.root_link_pos_w[:, 2])
  displacement = asset.data.root_link_pos_w - starts
  level = crossed_stair_levels(
    displacement[:, 0],
    displacement[:, 2],
    heights,
    approach_length=approach_length,
    step_width=step_width,
    num_steps=num_steps,
    height_tolerance=height_tolerance,
  )
  next_level = level.clamp(0, num_steps - 1).to(asset.data.root_link_pos_w.dtype)
  target_distance = approach_length + next_level * step_width
  if landing_distance is not None:
    final_tread_center = approach_length + (num_steps - 1) * step_width
    if landing_distance <= final_tread_center:
      raise ValueError(
        "landing_distance must be beyond the final tread centre, got "
        f"{landing_distance} <= {final_tread_center}"
      )
    target_distance = torch.where(
      level >= num_steps,
      torch.full_like(target_distance, landing_distance),
      target_distance,
    )
  target_xy = starts[:, :2].clone()
  target_xy[:, 0] += target_distance
  offset_w = torch.zeros_like(asset.data.root_link_pos_w)
  offset_w[:, :2] = target_xy - asset.data.root_link_pos_w[:, :2]
  offset_b = quat_apply_inverse(yaw_quat(asset.data.root_link_quat_w), offset_w)[:, :2]
  waypoint_b = offset_b / torch.linalg.vector_norm(offset_b, dim=1).clamp_min(
    1.0e-6
  ).unsqueeze(1)
  return torch.where(stair_mask.unsqueeze(1), waypoint_b, direction_b)


class stair_riser_progress:
  """Sparse credit when the base genuinely moves over a new stair riser.

  Extreme Parkour trains against successive terrain waypoints.  The linear stair
  task already has equivalent geometry but previously used it only for curriculum
  promotion.  This term exposes each newly crossed riser to PPO.  Dividing by
  ``step_dt`` makes the integrated bonus independent of control frequency; crossing
  all risers contributes exactly the configured reward weight per episode.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.best_level = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    stair_terrain_names: tuple[str, ...],
    step_height_levels: tuple[float, ...],
    approach_length: float,
    step_width: float,
    num_steps: int,
    height_sensor_name: str,
    height_tolerance: float = 0.02,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    starts = getattr(env, "_stair_episode_start_root_pos_w", None)
    if starts is None:
      raise RuntimeError(
        "stair_riser_progress requires reset_root_state_uniform_by_terrain"
      )
    asset: Entity = env.scene[asset_cfg.name]
    settle_stair_start_height(env, starts, asset.data.root_link_pos_w[:, 2])
    displacement = asset.data.root_link_pos_w - starts
    heights = _stair_height_per_env(env, stair_terrain_names, step_height_levels)
    level = crossed_stair_levels(
      displacement[:, 0],
      displacement[:, 2],
      heights,
      approach_length=approach_length,
      step_width=step_width,
      num_steps=num_steps,
      height_tolerance=height_tolerance,
    )
    height_sensor = env.scene[height_sensor_name]
    assert isinstance(height_sensor, TerrainHeightSensor)
    ground_z = height_sensor.data.frame_pos_w[..., 2] - height_sensor.data.heights
    support_z = torch.topk(ground_z, k=2, dim=1).values[:, 1]
    support_gain = support_z - env.scene.env_origins[:, 2]
    support_level = torch.floor(
      (support_gain + height_tolerance) / heights.clamp_min(1.0e-6)
    ).to(torch.long)
    support_level = torch.where(
      heights > 0.0,
      support_level,
      torch.full_like(support_level, num_steps),
    ).clamp(0, num_steps)
    level = torch.minimum(level, support_level)
    level = torch.where(heights > 0.0, level, torch.zeros_like(level))
    increment = torch.clamp(level - self.best_level, min=0)
    self.best_level = torch.maximum(self.best_level, level)
    env.extras["log"]["Metrics/stair_risers_crossed"] = level.float().mean()
    return increment.float() / (num_steps * env.step_dt)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.best_level[env_ids] = 0


class stair_foothold_progress:
  """Credit first contacts that land a foot on a previously unreached tread."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset_cfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
    asset: Entity = env.scene[asset_cfg.name]
    num_feet = len(asset_cfg.site_ids)
    self.best_level = torch.zeros(
      (env.num_envs, num_feet), dtype=torch.long, device=env.device
    )
    self.initial_foot_z = torch.zeros(
      (env.num_envs, num_feet), dtype=torch.float, device=env.device
    )
    self._asset = asset
    self._asset_cfg = asset_cfg
    self._step_dt = env.step_dt

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    stair_terrain_names: tuple[str, ...],
    step_height_levels: tuple[float, ...],
    approach_length: float,
    step_width: float,
    num_steps: int,
    height_tolerance: float = 0.015,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    del asset_cfg
    starts = getattr(env, "_stair_episode_start_root_pos_w", None)
    if starts is None:
      raise RuntimeError(
        "stair_foothold_progress requires reset_root_state_uniform_by_terrain"
      )
    contact_sensor: ContactSensor = env.scene[sensor_name]
    first_contact = contact_sensor.compute_first_contact(dt=self._step_dt)
    foot_pos = self._asset.data.site_pos_w[:, self._asset_cfg.site_ids]
    settling = env.episode_length_buf <= 10
    self.initial_foot_z[settling] = torch.minimum(
      self.initial_foot_z[settling], foot_pos[settling, :, 2]
    )
    heights = _stair_height_per_env(env, stair_terrain_names, step_height_levels)
    level = crossed_stair_levels(
      foot_pos[:, :, 0] - starts[:, 0].unsqueeze(1),
      foot_pos[:, :, 2] - self.initial_foot_z,
      heights,
      approach_length=approach_length,
      step_width=step_width,
      num_steps=num_steps,
      height_tolerance=height_tolerance,
    )
    level = torch.where(
      (heights > 0.0).unsqueeze(1) & first_contact,
      level,
      self.best_level,
    )
    increment = torch.clamp(level - self.best_level, min=0)
    self.best_level = torch.maximum(self.best_level, level)
    env.extras["log"]["Metrics/stair_foothold_level"] = self.best_level.float().mean()
    num_feet = self.best_level.shape[1]
    return increment.float().sum(dim=1) / (num_steps * num_feet * self._step_dt)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.best_level[env_ids] = 0
    foot_z = self._asset.data.site_pos_w[:, self._asset_cfg.site_ids, 2]
    self.initial_foot_z[env_ids] = foot_z[env_ids]


def clearance_band_score(
  value: torch.Tensor,
  lower: torch.Tensor,
  upper: torch.Tensor,
  falloff: float | torch.Tensor,
) -> torch.Tensor:
  """Unit-bounded score that is flat inside ``[lower, upper]``.

  ``falloff`` may be a tensor broadcastable against ``value``, which lets a caller
  widen the tolerance in proportion to how far the band itself has moved.
  """
  if isinstance(falloff, torch.Tensor):
    if torch.any(falloff <= 0.0):
      raise ValueError("falloff must be positive")
  elif falloff <= 0.0:
    raise ValueError("falloff must be positive")
  if torch.any(upper <= lower):
    raise ValueError("upper clearance must be greater than lower clearance")
  distance = torch.relu(lower - value) + torch.relu(value - upper)
  return torch.exp(-torch.square(distance / falloff)).clamp(0.0, 1.0)


class swing_clearance_band:
  """Bounded dense or touchdown swing-clearance reward.

  Clearance is measured relative to the terrain height saved at lift-off.  The
  policy remains blind: terrain metadata and foot height are reward-side only.
  Scores are one inside the feasible band and decay smoothly outside it.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    height_sensor = env.scene[cfg.params["height_sensor_name"]]
    assert isinstance(height_sensor, TerrainHeightSensor)
    shape = (env.num_envs, height_sensor.num_frames)
    self.liftoff_ground_z = torch.zeros(shape, device=env.device)
    self.peak_clearance = torch.zeros(shape, device=env.device)
    self.initialized = torch.zeros(shape, dtype=torch.bool, device=env.device)
    self.step_dt = env.step_dt

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    height_sensor_name: str,
    command_name: str,
    stair_terrain_names: tuple[str, ...],
    step_height_levels: tuple[float, ...],
    touchdown_only: bool,
    active_terrain_names: tuple[str, ...] = (),
    command_threshold: float = 0.2,
    min_lower: float = 0.06,
    min_upper: float = 0.10,
    lower_margin: float = 0.02,
    upper_margin: float = 0.06,
    falloff: float = 0.03,
    falloff_ratio: float = 0.0,
    speed_tanh_mult: float = 2.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    if min_lower < 0.0 or min_upper <= min_lower:
      raise ValueError("clearance minimums must satisfy 0 <= lower < upper")
    if falloff <= 0.0 or speed_tanh_mult <= 0.0:
      raise ValueError("falloff and speed_tanh_mult must be positive")
    if falloff_ratio < 0.0:
      raise ValueError("falloff_ratio must be non-negative")

    contact_sensor: ContactSensor = env.scene[sensor_name]
    height_sensor = env.scene[height_sensor_name]
    assert isinstance(height_sensor, TerrainHeightSensor)
    found = contact_sensor.data.found
    assert found is not None
    in_air = found == 0
    first_air = contact_sensor.compute_first_air(dt=self.step_dt)
    first_contact = contact_sensor.compute_first_contact(dt=self.step_dt)

    asset: Entity = env.scene[asset_cfg.name]
    foot_pos_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
    local_ground_z = foot_pos_z - height_sensor.data.heights
    initialize = first_air | (in_air & ~self.initialized)
    self.liftoff_ground_z = torch.where(
      initialize, local_ground_z, self.liftoff_ground_z
    )
    self.initialized |= initialize
    clearance = torch.clamp(foot_pos_z - self.liftoff_ground_z, min=0.0)
    self.peak_clearance = torch.where(
      in_air, torch.maximum(self.peak_clearance, clearance), self.peak_clearance
    )

    stair_height = _stair_height_per_env(
      env, stair_terrain_names, step_height_levels
    ).unsqueeze(1)
    lower = torch.maximum(
      torch.full_like(stair_height, min_lower), stair_height + lower_margin
    )
    upper = torch.maximum(
      torch.full_like(stair_height, min_upper), stair_height + upper_margin
    )
    # A fixed absolute falloff makes this reward numerically dead exactly where it is
    # needed. Measured over four full runs the achieved clearance plateaus near 45 mm,
    # while the band's own lower edge is max(min_lower, stair + 0.02). At a 0.10 m
    # riser that is 0.12 m, so the deficit is 75 mm = 2.5 falloffs and the score is
    # exp(-6.25) = 0.002 with a gradient to match: every environment above the 0.06 m
    # rung was optimising a term it could not feel. Scaling the tolerance with the
    # band's own position keeps the signal live at large deficits. taking the max with
    # the absolute value means the flat/low-rung behaviour is unchanged whenever
    # ``falloff_ratio * min_lower <= falloff``.
    band_falloff: float | torch.Tensor = falloff
    if falloff_ratio > 0.0:
      band_falloff = torch.clamp(falloff_ratio * lower, min=falloff)

    command = env.command_manager.get_command(command_name)
    assert command is not None
    active = (
      torch.linalg.vector_norm(command[:, :2], dim=1) > command_threshold
    ).float()
    if touchdown_only:
      landed = first_contact.float()
      score = torch.sum(
        clearance_band_score(self.peak_clearance, lower, upper, band_falloff) * landed,
        dim=1,
      )
      score /= landed.sum(dim=1).clamp_min(1.0)
      reward = score * active
    else:
      speed = torch.linalg.vector_norm(
        asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2], dim=-1
      )
      moving = torch.tanh(speed_tanh_mult * speed)
      reward = (
        clearance_band_score(clearance, lower, upper, band_falloff)
        * moving
        * in_air.float()
      ).mean(dim=1) * active

    if active_terrain_names:
      terrain_mask = _terrain_type_mask(env, active_terrain_names)
      if terrain_mask is None:
        reward = torch.zeros_like(reward)
      else:
        reward *= terrain_mask.float()

    landed_peak = self.peak_clearance * first_contact.float()
    count = first_contact.float().sum()
    env.extras["log"]["Metrics/swing_peak_clearance"] = (
      landed_peak.sum() / count.clamp_min(1.0)
    )
    self.peak_clearance = torch.where(
      first_contact, torch.zeros_like(self.peak_clearance), self.peak_clearance
    )
    self.initialized &= ~first_contact
    return reward.clamp(0.0, 1.0)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.liftoff_ground_z[env_ids] = 0.0
    self.peak_clearance[env_ids] = 0.0
    self.initialized[env_ids] = False


def terrain_height_spread(
  height_sensor: TerrainHeightSensor, max_distance: float
) -> torch.Tensor:
  """[B, F] terrain height variation under each frame's ray pattern.

  The sensor must be built with ``reduction="none"`` so ``heights`` is ``[B, F, N]``.
  Since every ray of a frame shares the same origin z, the spread of *clearance*
  equals the spread of *terrain* z under that frame -- so a foot straddling a step
  reads approximately the step height, and a foot on flat ground reads ~0.

  Rays that missed are excluded. ``TerrainHeightSensor`` reports a miss as
  ``max_distance`` (``terrain_height_sensor.py:80``), which would otherwise fake a
  spread of ~1 m on any foot near a drop-off -- exactly where this is used.
  """
  heights = height_sensor.data.heights
  if heights.ndim != 3:
    raise ValueError(
      "terrain_height_spread needs a TerrainHeightSensor built with "
      f'reduction="none"; got heights of shape {tuple(heights.shape)}'
    )
  valid = heights < (max_distance - 1.0e-4)
  # amax/amin over masked entries: push invalid rays to the opposite extreme so they
  # cannot widen the range.
  lo = heights.where(valid, torch.full_like(heights, float("inf"))).amin(dim=-1)
  hi = heights.where(valid, torch.full_like(heights, float("-inf"))).amax(dim=-1)
  spread = hi - lo
  # Fewer than two valid rays: no local geometry to speak of, so report flat.
  enough = valid.sum(dim=-1) >= 2
  return torch.where(enough, spread, torch.zeros_like(spread))


class feet_on_edge:
  """Penalize a foot bearing load while straddling a terrain discontinuity.

  Port of the ``feet_edge`` term from *Extreme Parkour with Legged Robots*, which
  penalizes foot contacts within 5 cm of a terrain edge, and of the terrain-edge
  detection in *Hiking in the Wild* (arXiv:2601.07718), which samples a ring of foot
  volume points for the same purpose. Both are perception-based methods, but the term
  itself is reward-side: it reads privileged terrain geometry, which a *blind* policy
  may legitimately be shaped by because nothing about it enters the observation.

  The edge test is local height variation under the foot rather than a lookup into the
  terrain definition, so it needs no knowledge of which sub-terrain an environment is
  on and stays valid in play, where the one-column-per-type layout is gone.

  ``edge_threshold`` must be calibrated: this task's ``random_rough`` column carries
  0.02-0.10 m of height noise, so a threshold set below that fires everywhere on it
  and turns a stair term into a tax on rough ground. Log the accompanying metric and
  set the threshold above the rough-terrain distribution.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    height_sensor = env.scene[cfg.params["height_sensor_name"]]
    assert isinstance(height_sensor, TerrainHeightSensor), (
      f"feet_on_edge requires a TerrainHeightSensor, got {type(height_sensor).__name__}"
    )
    self._max_distance = height_sensor.cfg.max_distance

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    height_sensor_name: str,
    edge_threshold: float,
    min_terrain_level: int = 0,
  ) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene[sensor_name]
    height_sensor = env.scene[height_sensor_name]
    assert isinstance(height_sensor, TerrainHeightSensor)
    found = contact_sensor.data.found
    assert found is not None

    spread = terrain_height_spread(height_sensor, self._max_distance)
    in_contact = found > 0
    on_edge = spread > edge_threshold

    log = env.extras["log"]
    log["Metrics/foot_terrain_spread_mean"] = spread.mean()
    log["Metrics/foot_terrain_spread_p95"] = torch.quantile(
      spread.flatten().float(), 0.95
    )
    active = torch.ones(env.num_envs, dtype=torch.bool, device=spread.device)
    terrain = env.scene.terrain
    if terrain is not None and terrain.terrain_levels is not None:
      active = terrain.terrain_levels >= min_terrain_level
    flagged = on_edge & in_contact & active.unsqueeze(1)
    log["Metrics/foot_on_edge_frac"] = flagged.float().mean()
    return flagged.float().sum(dim=1)


class feet_ram_riser:
  """Penalize pushing a foot into a near-vertical surface instead of over it.

  Reuses the riser detector from :mod:`mjlab.tasks.velocity.mdp.ctbc` -- a contact
  whose normal is within ``acos(horizontal_normal_max)`` of horizontal -- but as a
  *penalty* rather than a gait trigger. The CTBC ablation killed the feedforward
  scaffold, not the detector: the detector measured 12.12% occupancy on the ascending
  stair column, against 0.23% on flat.

  This targets what actually goes wrong on ascent. A foot straddling a tread edge
  (:class:`feet_on_edge`) barely happens there -- 0.54% of contacts under a trained
  policy -- because the robot has to be climbing already to straddle anything. Ramming
  the riser *face* is the failure that precedes it, and it is directly observable.

  A flat-ground contact normal is vertical and the policy cannot manufacture a
  horizontal one, so the term is structurally inert off a riser. It still needs its
  normal filter calibrated: at CTBC's 0.7 the detector also fired 15.58% on
  ``random_rough`` and 7.41% on a slope column, which as a penalty would tax terrain
  this task already handles.

  The cost is ``log1p(force)`` rather than raw force: contact forces on a riser are
  large and heavy-tailed, and a linear cost would let one hard collision dominate an
  episode.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    sensor = env.scene[cfg.params["sensor_name"]]
    assert isinstance(sensor, ContactSensor), (
      f"feet_ram_riser requires a ContactSensor, got {type(sensor).__name__}"
    )
    found = sensor.data.found
    assert found is not None, "feet_ram_riser requires contact found data"
    self._num_feet = found.shape[1] // max(sensor.cfg.num_slots, 1)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    horizontal_normal_max: float,
    force_threshold: float,
  ) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    data = sensor.data
    force, normal, found = data.force, data.normal, data.found
    assert force is not None and normal is not None and found is not None, (
      f"Sensor '{sensor_name}' must include 'force', 'normal' and 'found'."
    )
    b, n = found.shape
    assert n % self._num_feet == 0, (
      f"Sensor '{sensor_name}' has {n} slots, not a multiple of {self._num_feet} feet."
    )
    slots = n // self._num_feet  # Primary-major: foot f owns f*slots..(f+1)*slots.
    shape = (b, self._num_feet, slots)

    is_riser = found.view(shape).bool() & (
      normal.view(*shape, 3)[..., 2].abs() < horizontal_normal_max
    )
    magnitude = torch.linalg.vector_norm(force.view(*shape, 3), dim=-1)
    # Strongest riser contact per foot, thresholded to skip grazing touches.
    per_foot = magnitude.where(is_riser, torch.zeros_like(magnitude)).amax(dim=2)
    per_foot = per_foot.where(per_foot > force_threshold, torch.zeros_like(per_foot))

    log = env.extras["log"]
    log["Metrics/riser_contact_frac"] = (per_foot > 0.0).float().mean()
    log["Metrics/riser_contact_force_mean"] = per_foot.mean()
    return torch.log1p(per_foot).sum(dim=1)


def feet_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float | None = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize contact sliding; ``None`` also penalizes zero-command slip."""
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  linear_norm = torch.norm(command[:, :2], dim=1)
  angular_norm = torch.abs(command[:, 2])
  total_command = linear_norm + angular_norm
  active = (
    torch.ones_like(total_command)
    if command_threshold is None
    else (total_command > command_threshold).float()
  )
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()  # [B, N]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
  vel_xy_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
  vel_xy_norm_sq = torch.square(vel_xy_norm)  # [B, N]
  cost = torch.sum(vel_xy_norm_sq * in_contact, dim=1) * active
  num_in_contact = torch.sum(in_contact)
  mean_slip_vel = torch.sum(vel_xy_norm * in_contact) / torch.clamp(
    num_in_contact, min=1
  )
  env.extras["log"]["Metrics/slip_velocity_mean"] = mean_slip_vel
  return cost


def wheel_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  wheel_radius: float,
  spin_axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  lateral: bool = True,
) -> torch.Tensor:
  """Penalize wheels sliding against the ground instead of rolling on it.

  The wheeled counterpart to :func:`feet_slip`, whose site velocity is the hub's
  travel speed on a wheel and so penalizes moving at all. This compares the
  wheel's rotation against the hub's travel instead::

      longitudinal = omega . axle * R - v_hub . forward
      lateral      = v_hub . axle

  Both are zero under pure rolling. Returns the squared sum over the wheels,
  gated on ground contact. ``forward`` is taken in the horizontal plane, so a
  slope reads a small phantom slip (9% at 25 deg).

  Args:
    sensor_name: Contact sensor whose primaries are the wheels, in the same
      order as ``asset_cfg.site_ids``.
    wheel_radius: Rolling radius, in meters.
    spin_axis: Wheel spin axis in the site frame.
    asset_cfg: Must select the wheel sites, one per wheel, at the hubs.
    lateral: Whether to include the lateral scrub term.
  """
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]

  site_ids = asset_cfg.site_ids
  v_hub = asset.data.site_lin_vel_w[:, site_ids]  # [B, N, 3]
  omega = asset.data.site_ang_vel_w[:, site_ids]  # [B, N, 3]
  quat = asset.data.site_quat_w[:, site_ids]  # [B, N, 4]

  axis = torch.tensor(spin_axis, device=quat.device, dtype=quat.dtype)
  axle = quat_apply(quat, axis.expand_as(v_hub))
  world_z = torch.zeros_like(axle)
  world_z[..., 2] = 1.0
  forward = torch.cross(axle, world_z, dim=-1)
  # Degenerate only with a vertical axle, i.e. the robot is on its side.
  forward = forward / forward.norm(dim=-1, keepdim=True).clamp(min=1e-6)

  slip = (omega * axle).sum(-1) * wheel_radius - (v_hub * forward).sum(-1)  # [B, N]
  cost = torch.square(slip)
  if lateral:
    cost = cost + torch.square((v_hub * axle).sum(-1))

  found = sensor.data.found
  assert found is not None
  in_contact = (found > 0).float()  # [B, N]
  env.extras["log"]["Metrics/wheel_slip_mean"] = (slip.abs() * in_contact).sum() / (
    in_contact.sum().clamp(min=1.0)
  )
  return (cost * in_contact).sum(dim=1)


def soft_landing(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str | None = None,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize high impact forces at landing to encourage soft footfalls."""
  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force  # [B, N, 3]
  force_magnitude = torch.norm(forces, dim=-1)  # [B, N]
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)  # [B, N]
  landing_impact = force_magnitude * first_contact.float()  # [B, N]
  cost = torch.sum(landing_impact, dim=1)  # [B]
  num_landings = torch.sum(first_contact.float())
  mean_landing_force = torch.sum(landing_impact) / torch.clamp(num_landings, min=1)
  env.extras["log"]["Metrics/landing_force_mean"] = mean_landing_force
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      active = (total_command > command_threshold).float()
      cost = cost * active
  return cost


def feet_tangential_contact_force(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  max_horizontal_ratio: float = 0.6,
  force_scale: float = 50.0,
) -> torch.Tensor:
  """Penalize excessive horizontal foot force relative to vertical support.

  On high-friction ground, a foot with residual swing velocity can stick at
  touchdown and turn its horizontal momentum into a large pitch/roll impulse.
  Ordinary slip costs do not see this failure because the foot is not sliding.
  This term leaves normal propulsive contact below ``max_horizontal_ratio``
  untouched and applies a squared cost only to the excess. When contact-force
  history is available, the worst substep in the policy interval is used so a
  short impact cannot disappear before the reward is evaluated.

  The sensor force must be expressed in the world frame, as it is for a
  ``ContactSensorCfg`` using ``reduce="netforce"``.
  """
  if max_horizontal_ratio < 0.0:
    raise ValueError("max_horizontal_ratio must be non-negative")
  if force_scale <= 0.0:
    raise ValueError("force_scale must be positive")

  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force_history
  if forces is None:
    forces = sensor_data.force.unsqueeze(2)  # [B, N, 1, 3]

  horizontal = torch.linalg.vector_norm(forces[..., :2], dim=-1)
  vertical = torch.abs(forces[..., 2])
  excess = torch.clamp(horizontal - max_horizontal_ratio * vertical, min=0.0)
  cost_per_substep = torch.sum(torch.square(excess / force_scale), dim=1)
  return torch.amax(cost_per_substep, dim=-1)


class variable_posture:
  """Penalize deviation from default pose with speed-dependent tolerance.

  Uses per-joint standard deviations to control how much each joint can deviate
  from default pose. Smaller std = stricter (less deviation allowed), larger
  std = more forgiving. The reward is: exp(-mean(error² / std²))

  Three speed regimes (based on linear + angular command velocity):
    - std_standing (speed < walking_threshold): Tight tolerance for holding pose.
    - std_walking (walking_threshold <= speed < running_threshold): Moderate.
    - std_running (speed >= running_threshold): Loose tolerance for large motion.

  Tune std values per joint based on how much motion that joint needs at each
  speed. Map joint name patterns to std values, e.g. {".*knee.*": 0.35}.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    self.default_joint_pos = default_joint_pos

    _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)

    _, _, std_standing = resolve_matching_names_values(
      data=cfg.params["std_standing"],
      list_of_strings=joint_names,
    )
    self.std_standing = torch.tensor(
      std_standing, device=env.device, dtype=torch.float32
    )

    _, _, std_walking = resolve_matching_names_values(
      data=cfg.params["std_walking"],
      list_of_strings=joint_names,
    )
    self.std_walking = torch.tensor(std_walking, device=env.device, dtype=torch.float32)

    _, _, std_running = resolve_matching_names_values(
      data=cfg.params["std_running"],
      list_of_strings=joint_names,
    )
    self.std_running = torch.tensor(std_running, device=env.device, dtype=torch.float32)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std_standing,
    std_walking,
    std_running,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    walking_threshold: float = 0.5,
    running_threshold: float = 1.5,
  ) -> torch.Tensor:
    del std_standing, std_walking, std_running  # Unused.

    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None

    linear_speed = torch.norm(command[:, :2], dim=1)
    angular_speed = torch.abs(command[:, 2])
    total_speed = linear_speed + angular_speed

    standing_mask = (total_speed < walking_threshold).float()
    walking_mask = (
      (total_speed >= walking_threshold) & (total_speed < running_threshold)
    ).float()
    running_mask = (total_speed >= running_threshold).float()

    std = (
      self.std_standing * standing_mask.unsqueeze(1)
      + self.std_walking * walking_mask.unsqueeze(1)
      + self.std_running * running_mask.unsqueeze(1)
    )

    current_joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    desired_joint_pos = self.default_joint_pos[:, asset_cfg.joint_ids]
    error_squared = torch.square(current_joint_pos - desired_joint_pos)

    return torch.exp(-torch.mean(error_squared / (std**2), dim=1))


def lin_vel_z_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Penalize vertical base velocity (L2)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(asset.data.root_link_lin_vel_b[:, 2])


def ang_vel_xy_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Penalize roll/pitch base angular velocity (L2)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)


class joint_vel_limits:
  """Penalize joint velocities exceeding a soft fraction of their limit.

  Per-joint velocity limits are resolved once from the ``vel_limits`` param (a
  dict mapping joint-name regexes to limits, in rad/s). mjlab does not expose
  joint velocity limits on ``EntityData``, so they are supplied explicitly.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)
    _, _, values = resolve_matching_names_values(cfg.params["vel_limits"], joint_names)
    self._limits = torch.tensor(values, device=env.device, dtype=torch.float32)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    vel_limits: dict[str, float],
    soft_ratio: float = 0.9,
  ) -> torch.Tensor:
    del vel_limits  # Resolved at construction.
    asset: Entity = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    excess = (joint_vel.abs() - self._limits * soft_ratio).clip(min=0.0)
    return torch.sum(excess, dim=1)


class joint_torques_target_l2:
  """Penalize actuator force deviation from a per-joint target torque (L2).

  Like :func:`mjlab.tasks.velocity.mdp.joint_torques_l2`, but regularizes toward
  a nominal (e.g. gravity-compensating) torque instead of zero. ``target`` maps
  actuator-name regexes to torques (Nm); it is resolved once, at construction,
  into the actuator order selected by ``asset_cfg`` so the reward is independent
  of the model's actuator ordering.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    actuator_ids = cfg.params["asset_cfg"].actuator_ids
    names = (
      list(asset.actuator_names)
      if isinstance(actuator_ids, slice)
      else [asset.actuator_names[i] for i in actuator_ids]
    )
    _, _, values = resolve_matching_names_values(cfg.params["target"], names)
    self._target = torch.tensor(values, device=env.device, dtype=torch.float32)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    target: dict[str, float],
  ) -> torch.Tensor:
    del target  # Resolved at construction.
    asset: Entity = env.scene[asset_cfg.name]
    force = asset.data.actuator_force[:, asset_cfg.actuator_ids]
    return torch.sum(torch.square(force - self._target), dim=1)


def joint_deviation_l1(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Penalize joint deviation from the default pose (L1)."""
  asset: Entity = env.scene[asset_cfg.name]
  default_joint_pos = asset.data.default_joint_pos
  assert default_joint_pos is not None
  angle = (
    asset.data.joint_pos[:, asset_cfg.joint_ids]
    - default_joint_pos[:, asset_cfg.joint_ids]
  )
  return torch.sum(torch.abs(angle), dim=1)


def stand_still_joint_deviation_l1(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.06,
  command_dim: int = 2,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize deviation from the default pose only for near-zero commands."""
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  is_standing = torch.norm(command[:, :command_dim], dim=1) < command_threshold
  return joint_deviation_l1(env, asset_cfg) * is_standing.float()


class foot_contact_shock:
  """Penalize vertical foot velocity and acceleration while a foot bears load.

  Port of ``sound_suppression_acc_per_foot`` from the working BigReddog parkour
  configuration (etk0286/parkour_quadruped_by_roboparty), the one term in that reward
  table with no equivalent here::

      sum_feet (v_z^2 + a_z^2) * in_contact

  ``EntityData`` exposes no linear acceleration, so the acceleration is finite-differenced
  across the policy step from the cached previous vertical site velocity -- the same
  pattern :class:`touchdown_foot_velocity` already uses for horizontal velocity. The first
  step after a reset therefore reports zero acceleration rather than a spurious spike.

  This is not the same thing as :class:`touchdown_impact` or
  :class:`touchdown_foot_velocity`, which fire only on the first contact frame. This one
  charges for the whole loaded phase, so it also penalizes a foot that is being driven
  into the ground it is already standing on.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    site_ids = cfg.params["asset_cfg"].site_ids
    self.previous_vertical_velocity = torch.zeros_like(
      asset.data.site_lin_vel_w[:, site_ids, 2]
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.previous_vertical_velocity[env_ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    found = sensor.data.found
    assert found is not None, f"Sensor '{sensor_name}' must include 'found'."
    velocity_z = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, 2]
    acceleration_z = (velocity_z - self.previous_vertical_velocity) / env.step_dt
    self.previous_vertical_velocity = velocity_z.clone()
    in_contact = (found > 0).float()
    cost = (torch.square(velocity_z) + torch.square(acceleration_z)) * in_contact
    return torch.sum(cost, dim=1)


def stair_height_gain(
  env: ManagerBasedRlEnv,
  stair_terrain_names: tuple[str, ...],
  step_height_levels: tuple[float, ...],
  height_sensor_name: str,
  num_steps: int = 1,
  num_steps_by_level: tuple[int, ...] = (),
  deadband: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward standing higher than the episode's starting ground, on stair terrain only.

  The one thing the working reference's reward set has no equivalent for, and the reason
  it needs none: there, the stairs are a pyramid filling the whole tile, so a position
  target drawn anywhere on it is *up*, and climbing falls out of velocity tracking. On a
  narrow linear course the target can be approached on the flat, so nothing in a purely
  command-driven set pays for height. Measured: 3449 iterations with terrain level,
  success ratio and goal-reached all exactly 0.000 while gait, tracking and falls were the
  best of any arm in this line of work.

  Scored **per foot** and averaged, not on the second-lowest foot. Aligning it exactly
  with the success test was the first attempt and it made the reward too sparse to
  follow: the second-lowest foot pays nothing at all for the first foot placed on a
  riser, so the only gradient appears once two feet are already up. Measured over 1035
  iterations, that stalled in a very specific place -- peak swing clearance reached
  28 mm against a 20 mm riser, so the feet cleared it, while the second-lowest foot
  plateaued at 12.6 mm against an 18 mm success threshold across four windows and
  ``stair_goal_reached`` never fired once. Front feet up, rear legs not following.

  Per-foot averaging pays a quarter for the first foot and keeps a gradient for each of
  the rest, so following through with the rear legs is what earns the remaining
  three quarters. It still reaches exactly one only when *all four* feet are up, which is
  a stricter condition than the success test rather than a looser one.

  ``deadband`` is what makes the value mean something at the small rungs. Without it the
  raw reward sat at 0.17 for an entire 7232-iteration run -- but the level-0 riser is
  0.02 m, so 0.17 of it is **3.4 mm**: ground unevenness, not a partial climb. Reading that
  as progress is what led to a wrong "the robot is starting to lift" conclusion. Below the
  deadband the reward is now exactly zero, and it still reaches one at a full climb.

  Off the named stair terrains this is identically zero, so the slope and flat columns are
  unaffected.
  """
  result = torch.zeros(env.num_envs, device=env.device)
  terrain = env.scene.terrain
  if terrain is None or terrain.cfg.terrain_generator is None:
    return result
  names = tuple(terrain.cfg.terrain_generator.sub_terrains)
  active = tuple(name for name in stair_terrain_names if name in names)
  if not active or not step_height_levels:
    return result
  type_ids = torch.tensor([names.index(name) for name in active], device=env.device)
  on_stairs = torch.isin(terrain.terrain_types, type_ids)

  levels = torch.tensor(step_height_levels, device=env.device)
  level_ids = terrain.terrain_levels.clamp(max=len(step_height_levels) - 1)
  heights = levels[level_ids]
  required = torch.full_like(heights, float(num_steps))
  if num_steps_by_level:
    if len(num_steps_by_level) != len(step_height_levels):
      raise ValueError("num_steps_by_level must match step_height_levels")
    required = torch.tensor(num_steps_by_level, device=env.device, dtype=heights.dtype)[
      level_ids
    ]
  target = required * heights

  height_sensor = env.scene[height_sensor_name]
  assert isinstance(height_sensor, TerrainHeightSensor), (
    f"stair_height_gain requires a TerrainHeightSensor, got "
    f"{type(height_sensor).__name__}"
  )
  if deadband < 0.0:
    raise ValueError("deadband must be non-negative")
  ground_z = height_sensor.data.frame_pos_w[..., 2] - height_sensor.data.heights
  gain = ground_z - env.scene.env_origins[:, None, 2]  # [B, F], per foot
  span = (target - deadband).clamp_min(1.0e-6)
  fraction = torch.clamp((gain - deadband) / span.unsqueeze(1), 0.0, 1.0)
  return fraction.mean(dim=1) * on_stairs.float()


def dont_wait(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.3,
  speed_thresholds: tuple[float, float, float] = (0.15, 0.0, -0.15),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Graded penalty for not moving forward under a forward command.

  RPO-Parkour ``mdp/rewards.py``: ``(cmd_x > 0.3) * ((v < 0.15) + (v < 0) + (v < -0.15))``,
  so the cost is 1 for merely slow, 2 for stopped, 3 for actually reversing. This repo's
  :func:`stall_penalty` is a single threshold, which gives the same cost to a robot
  creeping forward and one walking backwards.

  The reason to have it: the arm this was ported for collapsed into a standing-still
  optimum -- ``command_aligned_progress`` 0.246 -> 0.011 with the longest episodes of any
  run -- because surviving 20 s while stationary paid better than moving. A graded,
  unbounded-below term makes that optimum strictly worse the more completely the robot
  stops.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  # Signed along the commanded direction, not the raw x. Two reasons, both measured:
  # a reverse x command reads as "no command" under ``command[:, 0] > threshold`` and the
  # term goes silent exactly where the standing-still optimum it exists to close is easiest
  # to fall into; and ``UniformVelocityCommand``'s directional-terrain clamp is
  # ``|x|.clamp(lo, hi)``, which puts a point mass at exactly ``lo`` -- with the default
  # 0.3 threshold and a (0.3, 0.5) band, ``0.30 > 0.30`` is False for over a third of the
  # samples on those columns.
  commanded_x = command[:, 0]
  direction = torch.sign(commanded_x)
  # ``>=``, not ``>``. The directional clamp's band minimum and this threshold are both
  # 0.3 by default, so a strict comparison excuses the point mass sitting exactly on the
  # band edge -- over a third of the samples on those columns. A command *at* the
  # threshold is a command, and for a term whose job is to close a standing-still optimum
  # the knife edge should fall on the side of penalising.
  commanded = commanded_x.abs() >= command_threshold
  forward = asset.data.root_link_lin_vel_b[:, 0] * direction
  levels = sum((forward < threshold).float() for threshold in speed_thresholds)
  return levels * commanded.float()


def stand_still_combined(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.1,
  joint_pos_weight: float = 0.6,
  joint_vel_weight: float = 0.05,
  body_vel_weight: float = 0.35,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize pose *and* motion when no command is active.

  RPO-Parkour ``mdp/rewards.py`` ``stand_still``:
  ``0.6 * sum|q - q0| + 0.05 * sum|qdot| + 0.35 * (||v_xy|| + |w_z|)``, gated on
  ``||cmd_xy|| + |cmd_yaw| < 0.1``. :func:`stand_still_joint_deviation_l1` covers only
  the first of the three, so a policy could hold the default pose while still drifting or
  shivering and pay nothing for it.

  The command gate sums the linear norm and the absolute yaw rate, so a pure turn-in-place
  command counts as commanded motion, not standing.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  default_joint_pos = asset.data.default_joint_pos
  assert default_joint_pos is not None
  commanded = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  pos_error = torch.sum(
    torch.abs(
      asset.data.joint_pos[:, asset_cfg.joint_ids]
      - default_joint_pos[:, asset_cfg.joint_ids]
    ),
    dim=1,
  )
  vel_error = torch.sum(torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)
  body_vel = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1) + torch.abs(
    asset.data.root_link_ang_vel_b[:, 2]
  )
  cost = (
    joint_pos_weight * pos_error
    + joint_vel_weight * vel_error
    + body_vel_weight * body_vel
  )
  return torch.where(commanded > command_threshold, torch.zeros_like(cost), cost)


def motor_power_square(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize ``sum (torque * joint_velocity)^2``.

  RPO-Parkour ``motors_power_square``. That version divides each joint's power by its
  actuator stiffness before squaring; BigRedDog Plus has a uniform stiffness of 40.0
  (``big_reddog_plus_constants.py``), so the divisor is a constant and folds into the
  reward weight as ``1 / 40^2``. Callers on a robot with mixed gains must not use this
  function's weight to stand in for that normalization.

  Squared rather than absolute, unlike :func:`joint_power`, so a single joint dumping a
  lot of power costs more than the same total spread across twelve.
  """
  asset: Entity = env.scene[asset_cfg.name]
  power = (
    asset.data.actuator_force[:, asset_cfg.actuator_ids]
    * asset.data.joint_vel[:, asset_cfg.joint_ids]
  )
  return torch.sum(torch.square(power), dim=1)


def applied_torque_limit_excess(
  env: ManagerBasedRlEnv,
  torque_limit: float,
  limit_ratio: float = 0.8,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize applied torque above ``limit_ratio`` of the actuator limit.

  RPO-Parkour ``applied_torque_limits_by_ratio``, which reads per-joint effort limits off
  the articulation. mjlab does not expose those on ``EntityData``, so the limit is passed
  in -- the same approach :class:`joint_vel_limits` already takes for velocity limits.
  A scalar suffices here because BigRedDog Plus is uniform at 40.5 N*m; the hinge is
  therefore at ``0.8 * 40.5 = 32.4``.

  This is a *headroom* term, not a magnitude term: unlike ``joint_torques_l2`` it is
  exactly zero in normal operation and only bites where the actuator is about to
  saturate, which is where a sim policy silently stops being reproducible on hardware.
  """
  if torque_limit <= 0.0:
    raise ValueError("torque_limit must be positive")
  if not 0.0 < limit_ratio <= 1.0:
    raise ValueError("limit_ratio must be in (0, 1]")
  asset: Entity = env.scene[asset_cfg.name]
  torque = torch.abs(asset.data.actuator_force[:, asset_cfg.actuator_ids])
  excess = torch.relu(torque - limit_ratio * torque_limit)
  return torch.sum(torch.square(excess), dim=1)


def air_time_variance_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Penalize unequal air and contact durations across the feet."""
  sensor: ContactSensor = env.scene[sensor_name]
  last_air_time = sensor.data.last_air_time
  last_contact_time = sensor.data.last_contact_time
  assert last_air_time is not None and last_contact_time is not None, (
    "air_time_variance_penalty requires track_air_time=True"
  )
  return torch.var(torch.clamp(last_air_time, max=0.5), dim=1) + torch.var(
    torch.clamp(last_contact_time, max=0.5), dim=1
  )


def base_height_l2(
  env: ManagerBasedRlEnv,
  target_height: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize squared base-height error on flat terrain."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(asset.data.root_link_pos_w[:, 2] - target_height)


class joint_align:
  """Penalize misalignment between a pair of (e.g. left/right) joints.

  Resolves the joint indices once at construction. With ``opposite_sign=True``
  the joints are expected to mirror each other (penalizes ``|a + b|``),
  otherwise they are expected to match (penalizes ``|a - b|``).
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    self._idx_a = asset.find_joints(cfg.params["joint_a"])[0]
    self._idx_b = asset.find_joints(cfg.params["joint_b"])[0]

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    joint_a: str,
    joint_b: str,
    use: str = "pos",
    opposite_sign: bool = False,
  ) -> torch.Tensor:
    del joint_a, joint_b  # Resolved at construction.
    asset: Entity = env.scene[asset_cfg.name]
    if use == "pos":
      a = asset.data.joint_pos[:, self._idx_a]
      b = asset.data.joint_pos[:, self._idx_b]
    elif use == "vel":
      a = asset.data.joint_vel[:, self._idx_a]
      b = asset.data.joint_vel[:, self._idx_b]
    else:
      raise ValueError("`use` must be one of: 'pos', 'vel'.")
    if opposite_sign:
      return torch.sum(torch.abs(a + b), dim=1)
    return torch.sum(torch.abs(a - b), dim=1)


def track_base_height_exp(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str | None = None,
  target_height: float | None = None,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward tracking the (commanded or fixed) base height (exp kernel).

  Assumes flat terrain (height measured in world frame).
  """
  asset: Entity = env.scene[asset_cfg.name]
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    target = command[:, 0]
  elif target_height is not None:
    target = torch.tensor(target_height, device=env.device)
  else:
    raise ValueError("Either 'command_name' or 'target_height' must be provided.")
  error = torch.square(asset.data.root_link_pos_w[:, 2] - target)
  return torch.exp(-error / std**2)


def zero_cmd_lin_vel(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  cmd_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize forward velocity when the commanded x velocity is ~zero."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None, f"Command '{command_name}' not found."
  is_zero_cmd = torch.abs(cmd[:, 0]) < cmd_threshold
  lin_vel_sq = torch.square(asset.data.root_link_lin_vel_b[:, 0])
  return torch.where(is_zero_cmd, lin_vel_sq, torch.zeros_like(lin_vel_sq))


def zero_cmd_ang_vel(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  cmd_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize yaw velocity when the commanded angular velocity is ~zero."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None, f"Command '{command_name}' not found."
  is_zero_cmd = torch.abs(cmd[:, 2]) < cmd_threshold
  ang_vel_sq = torch.square(asset.data.root_link_ang_vel_b[:, 2])
  return torch.where(is_zero_cmd, ang_vel_sq, torch.zeros_like(ang_vel_sq))


def _action_term_slice(env: ManagerBasedRlEnv, action_name: str) -> slice:
  """Return the column slice of the named action term in the flat action vector."""
  offset = 0
  for name, dim in zip(
    env.action_manager.active_terms,
    env.action_manager.action_term_dim,
    strict=True,
  ):
    if name == action_name:
      return slice(offset, offset + dim)
    offset += dim
  raise KeyError(f"Action term '{action_name}' not found.")


def action_smoothness(
  env: ManagerBasedRlEnv,
  action_name: str,
  max_penalty: float = 200.0,
) -> torch.Tensor:
  """Second-order action smoothness penalty for a single action term.

  Penalizes ``||a_t - 2 a_{t-1} + a_{t-2}||^2`` over the named action term's
  columns (in the IsaacLab task this is applied to the leg joints).
  """
  sl = _action_term_slice(env, action_name)
  a_t = env.action_manager.action[:, sl]
  a_t1 = env.action_manager.prev_action[:, sl]
  a_t2 = env.action_manager.prev_prev_action[:, sl]
  diff2 = a_t - 2.0 * a_t1 + a_t2
  penalty = torch.sum(torch.square(diff2), dim=1)
  return torch.clamp(penalty, min=0.0, max=max_penalty)


def action_magnitude_excess(
  env: ManagerBasedRlEnv,
  action_name: str,
  free_limit: float,
  action_limit: float,
  max_penalty: float = 12.0,
) -> torch.Tensor:
  """Penalize raw policy actions only near a finite safety boundary.

  Actions within ``[-free_limit, free_limit]`` are free. The excess is normalized
  by the remaining range to ``action_limit`` and squared per dimension, so the
  maximum cost is independent of whether a 2x or 3x action limit is tested.
  """
  if free_limit < 0.0:
    raise ValueError("free_limit must be non-negative")
  if action_limit <= free_limit:
    raise ValueError("action_limit must be greater than free_limit")
  if max_penalty <= 0.0:
    raise ValueError("max_penalty must be positive")

  sl = _action_term_slice(env, action_name)
  action = env.action_manager.action[:, sl]
  excess = torch.clamp(torch.abs(action) - free_limit, min=0.0)
  normalized = excess / (action_limit - free_limit)
  cost = torch.sum(torch.square(normalized), dim=1)
  return torch.clamp(cost, max=max_penalty)


def feet_lateral_distance(
  env: ManagerBasedRlEnv,
  target_distance: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize the feet (wheels) getting laterally closer than a target width.

  Measures the base-frame lateral (y-axis) distance between the two wheel sites
  and penalizes the squared shortfall below ``target_distance`` -- nominally the
  body width (~0.35 m in the default pose). Only a *too-narrow* stance is
  penalized (legs splaying wider is free), so the legs can't cross while still
  being able to step out of phase fore-aft.

  ``asset_cfg.site_ids`` must select exactly the two wheel sites.
  """
  asset: Entity = env.scene[asset_cfg.name]
  site_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids]  # [B, 2, 3]
  diff_w = site_pos_w[:, 0] - site_pos_w[:, 1]  # [B, 3]
  diff_b = quat_apply_inverse(asset.data.root_link_quat_w, diff_w)  # [B, 3]
  lateral = diff_b[:, 1].abs()  # [B]
  shortfall = (target_distance - lateral).clip(min=0.0)  # [B]
  return torch.square(shortfall)


def no_flight(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Penalize the flight phase: all feet off the ground at the same time.

  Returns 1.0 for envs where no foot (wheel) is in contact, else 0.0. Use with a
  negative weight to forbid simultaneous lift-off and encourage an alternating
  stepping gait that keeps at least one foot grounded.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  found = sensor.data.found
  assert found is not None
  num_contacts = (found > 0).float().sum(dim=1)  # [B]
  return (num_contacts == 0).float()
