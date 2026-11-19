"""Legacy single-prior AMP adapters for HIM and CTS PPO."""

from __future__ import annotations

from typing import Any, cast

import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from mjlab.rl.amp.prior import AmpPrior
from mjlab.rl.amp.prior import _blend_task_style_rewards as _blend_task_style_rewards
from mjlab.rl.cts.algorithm import CTSPPO
from mjlab.rl.him.algorithm import HIMPPO


class _AMPPPO(AmpPrior):
  """Cooperative mixin preserving the single-prior training interface."""

  def __init__(self, *args: Any, amp_cfg: dict[str, Any], **kwargs: Any) -> None:
    super().__init__(*args, **kwargs)
    self.initialize_amp(amp_cfg)

  def process_env_step(
    self,
    obs: TensorDict,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    extras: dict[str, torch.Tensor],
  ) -> None:
    shaped_rewards = self.shape_rewards(obs, rewards, dones, extras)
    cast(Any, super()).process_env_step(obs, shaped_rewards, dones, extras)

  def update(self) -> dict[str, float]:
    losses = cast(dict[str, float], cast(Any, super()).update())
    losses.update(self.update_amp())
    return losses

  def save(self) -> dict:
    saved = cast(dict, cast(Any, super()).save())
    saved.update(self.amp_state_dict())
    return saved

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    loaded_iteration = cast(Any, super()).load(loaded_dict, load_cfg, strict)
    wants_amp = load_cfg is None or bool(
      load_cfg.get("amp", load_cfg.get("optimizer", False))
    )
    if wants_amp and "amp_discriminator_state_dict" in loaded_dict:
      self.load_amp_state_dict(
        loaded_dict,
        load_optimizer=load_cfg is None or bool(load_cfg.get("optimizer")),
        strict=strict,
      )
    return loaded_iteration

  def train_mode(self) -> None:
    cast(Any, super()).train_mode()
    self.amp_discriminator.train()

  def eval_mode(self) -> None:
    cast(Any, super()).eval_mode()
    self.amp_discriminator.eval()


class HIMAMPPPO(_AMPPPO, HIMPPO):
  """Keep HIM's blind estimator while adding a bounded conditional AMP reward."""

  @staticmethod
  def construct_algorithm(
    obs: TensorDict, env: VecEnv, cfg: dict, device: str
  ) -> HIMAMPPPO:
    cfg["algorithm"]["amp_cfg"]["step_dt"] = float(cast(Any, env).unwrapped.step_dt)
    return HIMPPO.construct_algorithm(obs, env, cfg, device)  # type: ignore[return-value]


class CTSAMPPPO(_AMPPPO, CTSPPO):
  """CTS PPO with the same training-only adversarial motion prior as HIM."""

  @staticmethod
  def construct_algorithm(
    obs: TensorDict, env: VecEnv, cfg: dict, device: str
  ) -> CTSAMPPPO:
    cfg["algorithm"]["amp_cfg"]["step_dt"] = float(cast(Any, env).unwrapped.step_dt)
    return CTSPPO.construct_algorithm(obs, env, cfg, device)  # type: ignore[return-value]
