"""Useful methods for MDP terminations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.nan_guard import NanGuard

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def time_out(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Terminate when the episode length exceeds its maximum."""
  return env.episode_length_buf >= env.max_episode_length


def bad_orientation(
  env: ManagerBasedRlEnv,
  limit_angle: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
):
  """Terminate when the asset's orientation exceeds the limit angle."""
  asset: Entity = env.scene[asset_cfg.name]
  projected_gravity = asset.data.projected_gravity_b
  return (
    torch.acos(torch.clamp(-projected_gravity[:, 2], -1.0, 1.0)).abs() > limit_angle
  )


def root_height_below_minimum(
  env: ManagerBasedRlEnv,
  minimum_height: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate when the asset's root height is below the minimum height."""
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_pos_w[:, 2] < minimum_height


def root_velocity_out_of_range(
  env: ManagerBasedRlEnv,
  max_lin_vel: float = float("inf"),
  max_ang_vel: float = float("inf"),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Terminate when the root's linear or angular speed exceeds a limit.

  A blow-up guard, not a behavioural constraint: a solver instability can launch
  the root at a speed no policy could command, and once airborne nothing damps it
  and no contact termination fires, so the env spins out for the rest of the
  episode feeding unbounded quadratic penalties into the return. Set the limits
  well above anything the task can reach.

  Note that this does not catch NaN velocities, since NaN comparisons are False;
  that is :func:`nan_detection`'s job.
  """
  asset: Entity = env.scene[asset_cfg.name]
  lin_vel = torch.norm(asset.data.root_link_lin_vel_w, dim=-1)
  ang_vel = torch.norm(asset.data.root_link_ang_vel_w, dim=-1)
  return (lin_vel > max_lin_vel) | (ang_vel > max_ang_vel)


def nan_detection(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Terminate environments that have NaN/Inf values in their physics state."""
  return NanGuard.detect_nans(env.sim.data)
