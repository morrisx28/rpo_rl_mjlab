from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.metrics_manager import MetricsTermCfg


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def mean_action_magnitude(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Mean absolute action magnitude after the training safety bound."""
  return torch.mean(torch.abs(env.action_manager.action), dim=-1)


def action_saturation(env: ManagerBasedRlEnv, threshold: float = 0.98) -> torch.Tensor:
  """Fraction of action dimensions at the policy-output boundary."""
  if threshold <= 0.0:
    raise ValueError("threshold must be positive")
  return torch.mean((torch.abs(env.action_manager.action) >= threshold).float(), dim=-1)


def mean_action_rate(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Mean absolute first difference of the policy actions."""
  action_rate = env.action_manager.action - env.action_manager.prev_action
  return torch.mean(torch.abs(action_rate), dim=-1)


def mean_action_acc(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Mean absolute action acceleration.

  Lower values indicate smoother actions.

  Returns:
    Per-environment scalar. Shape: ``(B,)``.
  """
  # Discrete second derivative: a_t - 2 * a_{t-1} + a_{t-2}.  (B, N)
  action_acc = (
    env.action_manager.action
    - 2 * env.action_manager.prev_action
    + env.action_manager.prev_prev_action
  )
  return torch.mean(torch.abs(action_acc), dim=-1)  # (B,)


def root_tilt_angle(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Root tilt from world up in radians."""
  asset: Entity = env.scene[asset_cfg.name]
  projected_gravity = quat_apply_inverse(
    asset.data.root_link_quat_w, asset.data.gravity_vec_w
  )
  return torch.acos(torch.clamp(-projected_gravity[:, 2], min=-1.0, max=1.0))


def root_roll_angle(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Absolute root roll angle in radians.

  Computing roll from projected gravity makes this metric insensitive to yaw
  and matches the orientation signal available to a deployed velocity policy.
  """
  asset: Entity = env.scene[asset_cfg.name]
  projected_gravity = quat_apply_inverse(
    asset.data.root_link_quat_w, asset.data.gravity_vec_w
  )
  return torch.abs(torch.atan2(projected_gravity[:, 1], -projected_gravity[:, 2]))


def root_pitch_angle(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Absolute root pitch angle in radians, independent of yaw."""
  asset: Entity = env.scene[asset_cfg.name]
  projected_gravity = quat_apply_inverse(
    asset.data.root_link_quat_w, asset.data.gravity_vec_w
  )
  horizontal = torch.linalg.vector_norm(projected_gravity[:, 1:3], dim=1)
  return torch.abs(torch.atan2(-projected_gravity[:, 0], horizontal))


def termination_indicator(
  env: ManagerBasedRlEnv,
  termination_name: str | None = None,
) -> torch.Tensor:
  """Return the current-step termination flag as a float diagnostic.

  With ``termination_name=None`` this reports any non-timeout termination.  A
  named term can be used to diagnose one failure mode without changing reward.
  """
  if termination_name is None:
    return env.reset_terminated.float()
  return env.termination_manager.get_term(termination_name).float()


def _active_command(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float,
) -> torch.Tensor:
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  return (
    torch.linalg.vector_norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  ) > command_threshold


def _ordered_foot_contacts(
  sensor: ContactSensor,
  foot_names: tuple[str, str, str, str] | None,
) -> torch.Tensor:
  """Return contacts in FL, FR, RL, RR order using actual sensor slots."""
  found = sensor.data.found
  assert found is not None
  if found.shape[1] != 4:
    raise ValueError("Support metrics require exactly four foot contacts")
  contact = found > 0
  if foot_names is None:
    return contact
  names = sensor.primary_names
  if len(foot_names) != 4 or len(set(foot_names)) != 4:
    raise ValueError(
      "foot_names must contain four distinct feet in FL, FR, RL, RR order"
    )
  if set(foot_names) != set(names):
    raise ValueError(f"foot_names {foot_names} do not match sensor primaries {names}")
  return contact[:, [names.index(name) for name in foot_names]]


def single_side_support(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.1,
  foot_names: tuple[str, str, str, str] | None = None,
) -> torch.Tensor:
  """Report active steps supported exclusively by the left or right feet.

  Supply ``foot_names`` in FL, FR, RL, RR order when sensor slots differ.
  Without it, the sensor must already use that order. This is diagnostic only;
  it does not impose a gait phase or prescribe a diagonal contact pattern.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  contact = _ordered_foot_contacts(sensor, foot_names)
  left_support = contact[:, 0] | contact[:, 2]
  right_support = contact[:, 1] | contact[:, 3]
  one_side_only = left_support ^ right_support
  active = _active_command(env, command_name, command_threshold)
  return (one_side_only & active).float()


def minimum_lateral_stance_width(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Return the narrower of the front and rear foot-pair widths.

  ``asset_cfg`` must select sites as FL, FR, RL, RR. Width is measured along
  the root's lateral axis, so yaw and world position do not affect the metric.
  """
  asset: Entity = env.scene[asset_cfg.name]
  site_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids]
  if site_pos_w.shape[1] != 4:
    raise ValueError(
      "minimum_lateral_stance_width requires four sites ordered FL, FR, RL, RR"
    )

  front_diff_b = quat_apply_inverse(
    asset.data.root_link_quat_w, site_pos_w[:, 0] - site_pos_w[:, 1]
  )
  rear_diff_b = quat_apply_inverse(
    asset.data.root_link_quat_w, site_pos_w[:, 2] - site_pos_w[:, 3]
  )
  return torch.minimum(torch.abs(front_diff_b[:, 1]), torch.abs(rear_diff_b[:, 1]))


def diagonal_support(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.1,
  foot_names: tuple[str, str, str, str] | None = None,
) -> torch.Tensor:
  """Report the fraction of active steps using diagonal two-foot support.

  Supply ``foot_names`` in FL, FR, RL, RR order when sensor slots differ.
  Without it, the sensor must already use that order. This is diagnostic only:
  it measures an ANYmal-like diagonal support pattern without rewarding it.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  contact = _ordered_foot_contacts(sensor, foot_names)
  front_left, front_right, rear_left, rear_right = contact.unbind(dim=1)
  diagonal = (
    (front_left == rear_right)
    & (front_right == rear_left)
    & (front_left != front_right)
  )
  active = _active_command(env, command_name, command_threshold)
  return (diagonal & active).float()


class peak_swing_height:
  """Report mean peak swing-foot clearance, settled at touchdown.

  Diagnostic only. This is the number the 0.10-0.15 m stair requirement is read off
  a run with, and it used to be a side effect of the ``feet_swing_height`` *reward*.
  That reward was removed because its cheapest gradient is not to lift: it is paid
  only at touchdown, so a foot that never leaves the ground pays nothing at all. The
  measurement is worth keeping, the shaping is not, so it lives here instead.

  ``Metrics/peak_height_mean`` is written with the same definition the reward used --
  the mean over feet that landed this step -- so the series stays comparable with
  every run recorded before the reward was dropped.
  """

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    height_sensor = env.scene[cfg.params["height_sensor_name"]]
    assert isinstance(height_sensor, TerrainHeightSensor), (
      f"peak_swing_height requires a TerrainHeightSensor, got "
      f"{type(height_sensor).__name__}"
    )
    self.peak_heights = torch.zeros(
      (env.num_envs, height_sensor.num_frames), device=env.device, dtype=torch.float32
    )
    self.step_dt = env.step_dt

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.peak_heights[env_ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    height_sensor_name: str,
    stair_terrain_names: tuple[str, ...] | None = None,
  ) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene[sensor_name]
    height_sensor: TerrainHeightSensor = env.scene[height_sensor_name]
    foot_heights = height_sensor.data.heights
    in_air = contact_sensor.data.found == 0
    self.peak_heights = torch.where(
      in_air, torch.maximum(self.peak_heights, foot_heights), self.peak_heights
    )
    first_contact = contact_sensor.compute_first_contact(dt=self.step_dt).float()

    num_landings = first_contact.sum()
    env.extras["log"]["Metrics/peak_height_mean"] = (
      self.peak_heights * first_contact
    ).sum() / torch.clamp(num_landings, min=1)

    # The mean above has no terrain mask, so on a mixed course it is dominated
    # by ordinary walking. Emit the stair-only mean alongside it when the task
    # names its staircases, which is what a riser-height target is read against.
    if stair_terrain_names:
      terrain = env.scene.terrain
      if terrain is None or terrain.cfg.terrain_generator is None:
        raise ValueError("stair-masked swing clearance requires generated terrain")
      available = tuple(terrain.cfg.terrain_generator.sub_terrains)
      missing = sorted(set(stair_terrain_names) - set(available))
      if missing:
        raise ValueError(f"Unknown stair terrain names {missing}; got {available}")
      type_ids = torch.tensor(
        [available.index(name) for name in stair_terrain_names],
        device=env.device,
        dtype=terrain.terrain_types.dtype,
      )
      stair_mask = torch.isin(terrain.terrain_types, type_ids).float().unsqueeze(1)
      stair_landings = (first_contact * stair_mask).sum()
      env.extras["log"]["Metrics/peak_height_stairs"] = (
        self.peak_heights * first_contact * stair_mask
      ).sum() / torch.clamp(stair_landings, min=1)

    # Per-env value for the metrics manager: the mean peak over feet landing this
    # step, and 0 on steps with no landing.
    per_env_landings = first_contact.sum(dim=1)
    value = (self.peak_heights * first_contact).sum(dim=1) / torch.clamp(
      per_env_landings, min=1
    )
    self.peak_heights = torch.where(
      first_contact.bool(), torch.zeros_like(self.peak_heights), self.peak_heights
    )
    return value


class command_aligned_progress_integral:
  """Accumulate command-aligned displacement and commanded distance per episode.

  Exists so a terrain curriculum can score an omnidirectional command. Comparing
  *net displacement from the env origin* against the command, as
  ``terrain_levels_command_ratio`` does, breaks in two ways once the command is
  not forward-only: a signed ``lin_vel_x`` resampled mid-episode sends a
  correctly-tracking robot back toward its origin, and a yaw command curls the
  path into an arc that does the same. Measured over the real command ranges, a
  *perfect* tracker earns a mean ratio of only 0.391 that way -- below the 0.55
  demote threshold -- and it earns less the more faithfully it obeys yaw.

  Integrating the command-aligned speed instead is invariant to both. For a
  perfect tracker ``dot(v, cmd_dir) == |cmd|`` at every step, so the ratio of the
  two integrals is exactly 1.0 by construction, whatever the command does.

  Both sums are stashed on the env for the curriculum to read, following the
  cross-manager convention already used for ``_stair_episode_start_root_pos_w``.
  ``ManagerBasedRlEnv._reset_idx`` runs ``curriculum_manager.compute`` before
  ``metrics_manager.reset``, so the curriculum sees the finished episode's sums
  before :meth:`reset` clears them.

  The reported metric is the instantaneous command-aligned speed, so the episode
  mean stays comparable with ``Metrics/command_aligned_progress``.
  """

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.progress_sum = torch.zeros(env.num_envs, device=env.device)
    self.target_sum = torch.zeros(env.num_envs, device=env.device)
    dynamic_env = cast(Any, env)
    dynamic_env._command_progress_sum = self.progress_sum
    dynamic_env._command_target_sum = self.target_sum

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.progress_sum[env_ids] = 0.0
    self.target_sum[env_ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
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

    self.progress_sum += progress * env.step_dt
    self.target_sum += command_speed * env.step_dt
    return progress
