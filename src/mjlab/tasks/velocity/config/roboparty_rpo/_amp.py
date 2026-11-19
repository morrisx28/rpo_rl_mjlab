"""Plain PPO with mjlab's single adversarial motion prior.

mjlab ships AMP only on top of HIM and CTS. RPO-AMP trains a plain actor-critic, so
this composes the same cooperative ``_AMPPPO`` mixin with rsl-rl's ``PPO``, the way
``tests/test_amp.py`` does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from mjlab.rl import RslRlPpoAlgorithmCfg
from mjlab.rl.amp.algorithm import _AMPPPO
from mjlab.rl.config import RslRlAmpCfg, RslRlSymmetryCfg


class PPOAMP(_AMPPPO, PPO):
  """PPO whose task reward is blended with an AMP style reward."""

  @staticmethod
  def construct_algorithm(
    obs: TensorDict, env: VecEnv, cfg: dict, device: str
  ) -> PPOAMP:
    cfg["algorithm"]["amp_cfg"]["step_dt"] = float(cast(Any, env).unwrapped.step_dt)
    return PPO.construct_algorithm(obs, env, cfg, device)  # type: ignore[return-value]


@dataclass
class RslRlPpoAmpAlgorithmCfg(RslRlPpoAlgorithmCfg):
  """PPO with a training-only adversarial motion prior."""

  class_name: str = "mjlab.tasks.velocity.config.roboparty_rpo._amp:PPOAMP"
  amp_cfg: RslRlAmpCfg = field(default_factory=RslRlAmpCfg)
  symmetry_cfg: RslRlSymmetryCfg | None = None
  """rsl-rl's left-right symmetry augmentation / mirror loss; None disables it."""
