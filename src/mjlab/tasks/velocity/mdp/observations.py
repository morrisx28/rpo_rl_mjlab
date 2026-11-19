from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def cts_teacher_mask(
  env: ManagerBasedRlEnv, teacher_ratio: float = 0.75
) -> torch.Tensor:
  """Deterministically interleave CTS teacher and student environments.

  A rational stride avoids placing a contiguous teacher block on one terrain
  family. The paper uses a 3:1 split, which produces the repeating role pattern
  ``teacher, teacher, teacher, student``.
  """
  if not 0.0 < teacher_ratio < 1.0:
    raise ValueError("CTS teacher_ratio must be strictly between zero and one")
  ratio = Fraction(teacher_ratio).limit_denominator(64)
  env_ids = torch.arange(env.num_envs, device=env.device)
  is_teacher = env_ids.remainder(ratio.denominator) < ratio.numerator
  return is_teacher.unsqueeze(-1).float()


def foot_height(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Per-foot vertical clearance above terrain.

  Returns:
    Tensor of shape [B, F] where F is the number of frames (feet).
  """
  sensor = env.scene[sensor_name]
  assert isinstance(sensor, TerrainHeightSensor), (
    f"foot_height requires a TerrainHeightSensor, got {type(sensor).__name__}"
  )
  return sensor.data.heights


def body_external_force_b(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """External force on one body, expressed in that body's frame.

  HIM treats external dynamics as disturbances inferred from proprioceptive
  response.  The deployable actor therefore never receives this value, while
  an asymmetric critic may use the simulator's applied wrench during training.
  """
  asset: Entity = env.scene[asset_cfg.name]
  force_w = asset.data.body_external_force[:, asset_cfg.body_ids]
  quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids]
  if force_w.shape[1] != 1:
    raise ValueError(
      "body_external_force_b requires exactly one selected body, got "
      f"{force_w.shape[1]}"
    )
  return quat_apply_inverse(quat_w[:, 0], force_w[:, 0])


def foot_air_time(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  current_air_time = sensor_data.current_air_time
  assert current_air_time is not None
  return current_air_time


def foot_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.found is not None
  return (sensor_data.found > 0).float()


def foot_contact_forces(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.force is not None
  forces_flat = sensor_data.force.flatten(start_dim=1)  # [B, N*3]
  return torch.sign(forces_flat) * torch.log1p(torch.abs(forces_flat))


def joint_torques(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Realized actuator output torque, one value per actuated joint.

  Part of the privileged latent state a teacher policy sees. ``Entity.data``
  deliberately refuses to serve ``joint_torques`` because the name is ambiguous,
  so read the actuation-space output the same way ``joint_torques_l2`` does.
  """
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.actuator_force[:, asset_cfg.actuator_ids]


def joint_acc(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Joint accelerations, one value per joint.

  Reaches O(1e2-1e3) rad/s^2 at a 200 Hz physics step, so scale it down and clip
  it in the observation term rather than feeding the raw magnitude to a network.
  """
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.joint_acc[:, asset_cfg.joint_ids]


def foot_positions_b(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Foot-site positions in the root frame, flattened in configured order."""
  asset: Entity = env.scene[asset_cfg.name]
  foot_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids]
  relative_w = foot_pos_w - asset.data.root_link_pos_w.unsqueeze(1)
  root_quat_w = asset.data.root_link_quat_w.unsqueeze(1).expand(
    -1, relative_w.shape[1], -1
  )
  return quat_apply_inverse(root_quat_w, relative_w).flatten(start_dim=1)


def command_component(
  env: ManagerBasedRlEnv,
  command_name: str,
  index: int,
) -> torch.Tensor:
  """One command component as a two-dimensional observation tensor."""
  command = env.command_manager.get_command(command_name)
  assert command is not None
  if not 0 <= index < command.shape[1]:
    raise ValueError(f"command index {index} is outside width {command.shape[1]}")
  return command[:, index : index + 1]


def constant_scalar(env: ManagerBasedRlEnv, value: float = 0.0) -> torch.Tensor:
  """Return a scalar observation with the same value in every environment."""
  return torch.full((env.num_envs, 1), value, device=env.device)


def stair_step_height(
  env: ManagerBasedRlEnv,
  stair_terrain_names: tuple[str, ...],
  step_height_levels: tuple[float, ...],
) -> torch.Tensor:
  """Privileged current stair height; zero on every non-stair terrain."""
  heights = torch.zeros((env.num_envs, 1), device=env.device)
  terrain = env.scene.terrain
  if terrain is None or terrain.cfg.terrain_generator is None:
    return heights
  if not step_height_levels:
    raise ValueError("step_height_levels must not be empty")
  names = tuple(terrain.cfg.terrain_generator.sub_terrains)
  missing = sorted(set(stair_terrain_names) - set(names))
  if missing:
    raise ValueError(f"Unknown stair terrains {missing}; available: {names}")
  type_ids = torch.tensor(
    [names.index(name) for name in stair_terrain_names], device=env.device
  )
  mask = torch.isin(terrain.terrain_types, type_ids)
  levels = torch.tensor(step_height_levels, device=env.device)
  level_ids = terrain.terrain_levels.clamp(max=len(step_height_levels) - 1)
  heights[mask, 0] = levels[level_ids[mask]]
  return heights


def stair_amp_gate(
  env: ManagerBasedRlEnv,
  command_name: str,
  stair_terrain_names: tuple[str, ...],
  command_threshold: float = 0.2,
) -> torch.Tensor:
  """Training-only AMP gate for moving upward-stair environments."""
  terrain = env.scene.terrain
  gate = torch.zeros((env.num_envs, 1), device=env.device)
  if terrain is None or terrain.cfg.terrain_generator is None:
    return gate
  names = tuple(terrain.cfg.terrain_generator.sub_terrains)
  missing = sorted(set(stair_terrain_names) - set(names))
  if missing:
    raise ValueError(f"Unknown stair terrains {missing}; available: {names}")
  type_ids = torch.tensor(
    [names.index(name) for name in stair_terrain_names], device=env.device
  )
  command = env.command_manager.get_command(command_name)
  assert command is not None
  moving = torch.linalg.vector_norm(command[:, :2], dim=1) > command_threshold
  gate[:, 0] = (torch.isin(terrain.terrain_types, type_ids) & moving).float()
  return gate


def terrain_amp_gate(
  env: ManagerBasedRlEnv,
  command_name: str,
  terrain_names: tuple[str, ...],
  command_threshold: float = 0.2,
) -> torch.Tensor:
  """Enable a training-only motion prior on selected moving terrain families."""
  terrain = env.scene.terrain
  gate = torch.zeros((env.num_envs, 1), device=env.device)
  if terrain is None or terrain.cfg.terrain_generator is None:
    return gate
  available = tuple(terrain.cfg.terrain_generator.sub_terrains)
  missing = sorted(set(terrain_names) - set(available))
  if missing:
    raise ValueError(f"Unknown AMP terrains {missing}; available: {available}")
  type_ids = torch.tensor(
    [available.index(name) for name in terrain_names],
    device=env.device,
    dtype=terrain.terrain_types.dtype,
  )
  command = env.command_manager.get_command(command_name)
  assert command is not None
  moving = torch.linalg.vector_norm(command[:, :2], dim=1) > command_threshold
  gate[:, 0] = (torch.isin(terrain.terrain_types, type_ids) & moving).float()
  return gate
