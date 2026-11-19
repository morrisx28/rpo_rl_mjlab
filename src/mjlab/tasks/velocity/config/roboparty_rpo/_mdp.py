"""Roboparty RPO reward terms.

Ports of the RPO-Flat rewards in roboparty_train
(``robolab/tasks/direct/base/mdp/rewards.py``). Where the reference tests foot
contact as "peak net force over the contact history > 1 N", the same test is
applied to the mjlab contact sensor's ``force_history``. Terms marked as gated
are multiplied by ``clamp(-g_z, 0, 0.7) / 0.7``, which fades them out as the
robot tips over, exactly as the reference does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_CONTACT_FORCE_THRESHOLD = 1.0
_COMMAND_THRESHOLD = 0.01


def _upright(env: ManagerBasedRlEnv) -> torch.Tensor:
  asset: Entity = env.scene["robot"]
  return torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7


def _command_magnitude(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """``|cmd_xy| + |cmd_yaw|``, the reference's moving/standing test quantity."""
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  return torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])


def _in_contact(sensor: ContactSensor) -> torch.Tensor:
  """[B, N] peak net force over the sensor history above 1 N."""
  history = sensor.data.force_history
  assert history is not None, "RPO contact terms require history_length > 0"
  peak = torch.linalg.vector_norm(history, dim=-1).amax(dim=-1)
  return peak > _CONTACT_FORCE_THRESHOLD


##
# Reset.
##


def initialize_position_targets(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
) -> None:
  """Hold reset joint positions before the first command enters actuator delay.

  Run after the joint-state reset event. Entity.reset clears position targets
  to zero, but environment reset writes controls before the first policy action.
  Without this initialization the delay buffer retains a zero-angle command,
  rather than the standing pose, for the first few physics steps. Only reset
  rows are touched; other environments keep their policy targets.
  """
  env_ids = resolve_env_ids(env, env_ids)
  robot = env.scene["robot"]
  robot.set_joint_position_target(robot.data.joint_pos[env_ids], env_ids=env_ids)


##
# Velocity tracking and base motion.
##


def track_lin_vel_xy_yaw_frame_exp(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  vel_yaw = quat_apply_inverse(
    yaw_quat(asset.data.root_link_quat_w), asset.data.root_link_lin_vel_w
  )
  error = torch.sum(torch.square(command[:, :2] - vel_yaw[:, :2]), dim=1)
  return torch.exp(-error / std**2) * _upright(env)


def track_ang_vel_z_world_exp(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  error = torch.square(command[:, 2] - asset.data.root_link_ang_vel_w[:, 2])
  return torch.exp(-error / std**2) * _upright(env)


def lin_vel_z_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(asset.data.root_link_lin_vel_b[:, 2]) * _upright(env)


def ang_vel_xy_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  ang_vel = asset.data.root_link_ang_vel_b[:, :2]
  return torch.sum(torch.square(ang_vel), dim=1) * _upright(env)


def upward(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return -asset.data.projected_gravity_b[:, 2]


##
# Joints and actuators.
##


def energy(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Sum of absolute mechanical power ``|tau * qd|`` over the selected joints."""
  asset: Entity = env.scene[asset_cfg.name]
  tau = asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
  qd = asset.data.joint_vel[:, asset_cfg.joint_ids]
  return torch.sum(torch.abs(tau * qd), dim=1)


def stand_still(
  env: ManagerBasedRlEnv,
  command_name: str,
  pos_weight: float = 1.0,
  vel_weight: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize pose deviation and joint motion when commanded and actually still."""
  asset: Entity = env.scene[asset_cfg.name]
  default_joint_pos = asset.data.default_joint_pos
  assert default_joint_pos is not None
  joint_ids = asset_cfg.joint_ids
  pos_err = torch.abs(
    asset.data.joint_pos[:, joint_ids] - default_joint_pos[:, joint_ids]
  )
  penalty = pos_weight * pos_err.sum(dim=1)
  penalty += vel_weight * torch.abs(asset.data.joint_vel[:, joint_ids]).sum(dim=1)
  body_vel = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1) + torch.abs(
    asset.data.root_link_ang_vel_b[:, 2]
  )
  moving = (_command_magnitude(env, command_name) > _COMMAND_THRESHOLD) | (
    body_vel > 0.5
  )
  return torch.where(moving, 0.0, penalty) * _upright(env)


##
# Contacts.
##


def undesired_contacts(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Number of monitored bodies touching the ground."""
  sensor: ContactSensor = env.scene[sensor_name]
  return _in_contact(sensor).sum(dim=1).float()


def feet_air_time_positive_biped(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  threshold: float,
) -> torch.Tensor:
  """Reward the shorter phase time while in single stance, capped at ``threshold``."""
  sensor: ContactSensor = env.scene[sensor_name]
  air_time = sensor.data.current_air_time
  contact_time = sensor.data.current_contact_time
  assert air_time is not None and contact_time is not None
  contacts = _in_contact(sensor)
  in_mode_time = torch.where(contacts, contact_time, air_time)
  single_stance = contacts.int().sum(dim=1) == 1
  reward = torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0).amin(dim=1)
  reward = torch.clamp(reward, min=0.0, max=threshold)
  reward *= _command_magnitude(env, command_name) > _COMMAND_THRESHOLD
  return reward * _upright(env)


def feet_slide(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Horizontal speed of feet that are in contact. ``asset_cfg`` selects the foot
  bodies in the same order as the sensor primaries."""
  sensor: ContactSensor = env.scene[sensor_name]
  asset: Entity = env.scene[asset_cfg.name]
  body_vel = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :2]
  return torch.sum(body_vel.norm(dim=-1) * _in_contact(sensor), dim=1)


def body_force(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold: float = 500.0,
  max_reward: float = 400.0,
) -> torch.Tensor:
  """Total contact force magnitude above ``threshold``, capped at ``max_reward``."""
  sensor: ContactSensor = env.scene[sensor_name]
  force = sensor.data.force
  assert force is not None
  total = torch.linalg.vector_norm(force, dim=-1).sum(dim=1)
  return (total - threshold).clamp(min=0.0, max=max_reward)


def feet_stumble(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Any foot whose horizontal contact force exceeds 3x its vertical force."""
  sensor: ContactSensor = env.scene[sensor_name]
  force = sensor.data.force
  assert force is not None
  horizontal = torch.linalg.vector_norm(force[..., :2], dim=-1)
  return torch.any(horizontal > 3.0 * torch.abs(force[..., 2]), dim=1).float()


def feet_contact_without_cmd(
  env: ManagerBasedRlEnv, sensor_name: str, command_name: str
) -> torch.Tensor:
  """Reward both feet on the ground while the command is zero."""
  sensor: ContactSensor = env.scene[sensor_name]
  both = (_in_contact(sensor).sum(dim=1) == 2).float()
  both *= _command_magnitude(env, command_name) < _COMMAND_THRESHOLD
  return both * _upright(env)


def feet_height(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  height_sensor_name: str,
  command_name: str,
  threshold: float = 0.02,
  height_offset: float = 0.0,
) -> torch.Tensor:
  """Count swing feet in single stance whose clearance exceeds ``threshold``.

  ``height_offset`` is added to the sensor's per-foot clearance so the threshold
  keeps the reference's meaning (ankle origin height minus ``ankle_height``).
  """
  sensor: ContactSensor = env.scene[sensor_name]
  height_sensor: TerrainHeightSensor = env.scene[height_sensor_name]
  heights = height_sensor.data.heights + height_offset
  heights = torch.nan_to_num(heights.clamp(0.0, 1.0), nan=1.0, posinf=1.0, neginf=0.0)
  contacts = _in_contact(sensor)
  single_stance = contacts.sum(dim=1) == 1
  lifted = (heights > threshold).float()
  reward = torch.where(~contacts & single_stance.unsqueeze(-1), lifted, 0.0).sum(dim=1)
  reward *= _command_magnitude(env, command_name) > _COMMAND_THRESHOLD
  return reward * _upright(env)


##
# Body geometry.
##


def body_distance_y(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  min: float,
  max: float,
) -> torch.Tensor:
  """Reward lateral distance of two bodies (root frame) staying within [min, max]."""
  asset: Entity = env.scene[asset_cfg.name]
  body_ids = asset_cfg.body_ids
  assert isinstance(body_ids, list) and len(body_ids) == 2
  root_pos = asset.data.root_link_pos_w.unsqueeze(1)
  root_quat = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, 2, -1)
  pos_b = quat_apply_inverse(
    root_quat, asset.data.body_link_pos_w[:, body_ids] - root_pos
  )
  distance = torch.abs(pos_b[:, 0, 1] - pos_b[:, 1, 1])
  d_min = torch.clamp(distance - min, -0.5, 0.0)
  d_max = torch.clamp(distance - max, 0.0, 0.5)
  return (torch.exp(-torch.abs(d_min) * 100) + torch.exp(-torch.abs(d_max) * 100)) / 2


def body_orientation_l2(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """Squared xy components of gravity projected into each selected body's frame."""
  asset: Entity = env.scene[asset_cfg.name]
  quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids]
  gravity = torch.tensor((0.0, 0.0, -1.0), device=env.device).expand(
    quat.shape[0], quat.shape[1], 3
  )
  projected = quat_apply_inverse(quat, gravity)
  return torch.sum(torch.square(projected[..., :2]), dim=(1, 2))


##
# RPO-AMP terms (robolab/tasks/manager_based/amp/mdp).
##


def track_lin_vel_xy_body_exp(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Body-frame xy velocity tracking, upright gated (RPO-AMP's variant)."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  vel = asset.data.root_link_lin_vel_b[:, :2]
  error = torch.sum(torch.square(command[:, :2] - vel), dim=1)
  return torch.exp(-error / std**2) * _upright(env)


def track_ang_vel_z_body_exp(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Body-frame yaw-rate tracking, upright gated (RPO-AMP's variant)."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  error = torch.square(command[:, 2] - asset.data.root_link_ang_vel_b[:, 2])
  return torch.exp(-error / std**2) * _upright(env)


def joint_pos_abs(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Absolute joint positions (RPO-AMP's critic and discriminator use these)."""
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.joint_pos[:, asset_cfg.joint_ids]


def body_positions_b(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Selected body origins in the root frame, flattened in configured order."""
  asset: Entity = env.scene[asset_cfg.name]
  pos_w = asset.data.body_link_pos_w[:, asset_cfg.body_ids]
  rel_w = pos_w - asset.data.root_link_pos_w.unsqueeze(1)
  quat = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, rel_w.shape[1], -1)
  return quat_apply_inverse(quat, rel_w).flatten(1)


def feet_slide_root_frame(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Horizontal foot speed relative to the root, in the root frame, while in contact.

  ``asset_cfg`` selects the foot bodies in the sensor's primary order.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  asset: Entity = env.scene[asset_cfg.name]
  rel_vel = asset.data.body_link_lin_vel_w[
    :, asset_cfg.body_ids
  ] - asset.data.root_link_lin_vel_w.unsqueeze(1)
  quat = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, rel_vel.shape[1], -1)
  vel_b = quat_apply_inverse(quat, rel_vel)
  speed = torch.linalg.vector_norm(vel_b[..., :2], dim=-1)
  return torch.sum(speed * _in_contact(sensor), dim=1)


class sound_suppression:
  """Penalize vertical foot acceleration while a foot is loaded.

  RPO-AMP squares the foot's world z acceleration (clamped at 50) when in contact,
  only while the commanded planar speed is below ``speed_threshold``. mjlab exposes
  no body acceleration, so it is approximated by the change in foot z velocity over
  one policy step.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    body_ids, _ = asset.find_bodies(
      cfg.params["asset_cfg"].body_names, preserve_order=True
    )
    self._body_ids = torch.tensor(body_ids, device=env.device, dtype=torch.long)
    self._prev_vz = torch.zeros(env.num_envs, len(body_ids), device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._prev_vz[slice(None) if env_ids is None else env_ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    speed_threshold: float = 1.5,
    max_penalty: float = 50.0,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]
    vz = asset.data.body_link_lin_vel_w[:, self._body_ids, 2]
    acc_z = (vz - self._prev_vz) / env.step_dt
    self._prev_vz = vz.clone()
    force = sensor.data.force
    assert force is not None
    loaded = torch.abs(force[..., 2]) > _CONTACT_FORCE_THRESHOLD
    penalty = torch.clamp(torch.square(acc_z) * loaded, max=max_penalty).sum(dim=1)
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    return penalty * (torch.norm(command[:, :2], dim=1) < speed_threshold)


def yaw_stall_penalty(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.2,
  rate_threshold: float = 0.4,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Shortfall of the turn rate under a yaw command, the yaw twin of
  ``mdp.stall_penalty``.

  Returns ``min(|wz_cmd|, rate_threshold) - wz * sign(wz_cmd)``, clamped at zero,
  where ``|wz_cmd| > command_threshold``. Without it a small yaw command was
  answered by twisting the torso with both feet planted (0.04 of 0.5 rad/s).
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  yaw_cmd = command[:, 2]
  progress = asset.data.root_link_ang_vel_b[:, 2] * torch.sign(yaw_cmd)
  shortfall = (yaw_cmd.abs().clamp(max=rate_threshold) - progress).clamp(min=0.0)
  return torch.where(yaw_cmd.abs() > command_threshold, shortfall, 0.0)


##
# Motor load (sim2real power budget).
##


def actuator_copper_loss(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  torque_constant: float,
  phase_resistance: float,
) -> torch.Tensor:
  """Estimated motor copper loss in watts, ``1.5 * R * (tau / Kt)^2`` summed over
  the selected actuators.

  ``torque_constant`` is the output-side Nm per phase amp at the rated point
  (gear included), so ``tau / Kt`` is the phase-current amplitude.
  """
  asset: Entity = env.scene[asset_cfg.name]
  tau = asset.data.actuator_force[:, asset_cfg.actuator_ids]
  current = tau / torque_constant
  return torch.sum(1.5 * phase_resistance * torch.square(current), dim=1)


def actuator_torque_over_rated(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  rated_torque: float,
) -> torch.Tensor:
  """Squared torque above the motor's continuous (rated) torque, summed."""
  asset: Entity = env.scene[asset_cfg.name]
  tau = asset.data.actuator_force[:, asset_cfg.actuator_ids]
  excess = (tau.abs() - rated_torque).clamp(min=0.0)
  return torch.sum(torch.square(excess), dim=1)
