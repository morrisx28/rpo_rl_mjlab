"""Base-height command term."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class PineappleHeightCommand(CommandTerm):
  """Samples a target base height, with a configurable fraction of envs pinned
  to the default height."""

  cfg: PineappleHeightCommandCfg

  def __init__(self, cfg: PineappleHeightCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.height_command = torch.zeros(self.num_envs, 1, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self.height_command

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    r = torch.empty(len(env_ids), device=self.device)
    self.height_command[env_ids, 0] = r.uniform_(*self.cfg.ranges.height)
    if self.cfg.rel_default_height_envs > 0.0:
      is_default = (
        torch.empty(len(env_ids), device=self.device).uniform_(0.0, 1.0)
        <= self.cfg.rel_default_height_envs
      )
      self.height_command[env_ids[is_default], 0] = self.cfg.default_height

  def _update_command(self) -> None:
    pass

  def _update_metrics(self) -> None:
    pass


@dataclass(kw_only=True)
class PineappleHeightCommandCfg(CommandTermCfg):
  @dataclass
  class Ranges:
    height: tuple[float, float]

  ranges: Ranges
  default_height: float = 0.3
  rel_default_height_envs: float = 0.0

  def build(self, env: ManagerBasedRlEnv) -> PineappleHeightCommand:
    return PineappleHeightCommand(self, env)
