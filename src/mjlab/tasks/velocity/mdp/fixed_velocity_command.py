"""Fixed evaluation commands that cannot inherit training sampling profiles."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, cast

import torch

from .velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class FixedVelocityCommand(UniformVelocityCommand):
  def _resample_command(self, env_ids: torch.Tensor) -> None:
    cfg = cast(FixedVelocityCommandCfg, self.cfg)
    velocity = torch.tensor(cfg.velocity, device=self.device)
    self.vel_command_b[env_ids] = velocity
    self.vel_command_w[env_ids] = velocity
    self.is_standing_env[env_ids] = bool(torch.all(velocity == 0.0))
    for flag in (
      self.is_heading_env,
      self.is_world_env,
      self.is_forward_env,
      self.is_lateral_env,
      self.is_terrain_forward_env,
    ):
      flag[env_ids] = False

  def _update_command(self) -> None:
    # No heading, terrain alignment, joystick or categorical profile may change
    # the evaluation command after it has been sampled.
    pass


@dataclass(kw_only=True)
class FixedVelocityCommandCfg(UniformVelocityCommandCfg):
  velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)

  def build(self, env: ManagerBasedRlEnv) -> FixedVelocityCommand:
    return FixedVelocityCommand(self, env)


def fixed_velocity_command_cfg(
  source: UniformVelocityCommandCfg,
  velocity: tuple[float, float, float],
  duration: float,
) -> FixedVelocityCommandCfg:
  """Keep metric/visualization settings, discard every training sampler hook."""
  if duration <= 0.0 or not math.isfinite(duration):
    raise ValueError("Fixed evaluation duration must be finite and positive")
  if len(velocity) != 3 or not all(math.isfinite(value) for value in velocity):
    raise ValueError("Fixed velocity must contain three finite values")
  settings = {
    term.name: deepcopy(getattr(source, term.name))
    for term in fields(UniformVelocityCommandCfg)
  }
  settings.update(
    resampling_time_range=(duration, duration),
    rel_standing_envs=0.0,
    rel_heading_envs=0.0,
    rel_forward_envs=0.0,
    rel_lateral_envs=0.0,
    rel_world_envs=0.0,
    heading_command=False,
    heading_outward_cone=None,
    terrain_forward_names=(),
    terrain_reverse_prob=0.0,
    init_velocity_prob=0.0,
    ranges=UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(velocity[0], velocity[0]),
      lin_vel_y=(velocity[1], velocity[1]),
      ang_vel_z=(velocity[2], velocity[2]),
      heading=None,
    ),
  )
  return FixedVelocityCommandCfg(**settings, velocity=velocity)


def assert_fixed_velocity(
  command: torch.Tensor, expected: tuple[float, float, float]
) -> None:
  target = command.new_tensor(expected).expand_as(command)
  if not torch.allclose(command, target, rtol=0.0, atol=1.0e-6):
    error = float((command - target).abs().max().item())
    raise RuntimeError(f"Fixed evaluation command was overwritten (max error {error})")
