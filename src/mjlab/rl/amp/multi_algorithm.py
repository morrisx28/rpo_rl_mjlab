"""Blind HIM PPO with independent, terrain-routed AMP discriminators."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, cast

import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from mjlab.rl.amp.dataset import AMP_CONDITION_DIM, AMP_FEATURE_DIM
from mjlab.rl.amp.prior import AmpPrior
from mjlab.rl.him.algorithm import HIMPPO


class HIMMultiAMPPPO(HIMPPO):
  """Add disjoint motion priors without making inference depend on AMP data."""

  def __init__(
    self,
    *args: Any,
    amp_priors: dict[str, dict[str, Any]],
    amp_observation_shapes: dict[str, tuple[int, ...]],
    **kwargs: Any,
  ) -> None:
    super().__init__(*args, **kwargs)
    if self.is_multi_gpu:
      raise ValueError("HIMMultiAMPPPO supports single-GPU training only")
    if not amp_priors or any(not name or "/" in name for name in amp_priors):
      raise ValueError("AMP requires nonempty prior names without '/' characters")
    groups = [cfg["observation_group"] for cfg in amp_priors.values()]
    if len(set(groups)) != len(groups):
      raise ValueError("Each AMP prior must have a distinct observation group")
    if any(cfg.get("task_style_lerp") is not None for cfg in amp_priors.values()):
      raise ValueError("Multiple AMP priors support additive style rewards only")
    self._amp_configs = deepcopy(amp_priors)
    self._amp_observation_shapes = dict(amp_observation_shapes)
    self.amp_priors: dict[str, AmpPrior] = {}
    self._pending_amp_load: tuple[dict, bool, bool] | None = None

  def _contract(self, name: str) -> dict:
    cfg = self._amp_configs[name]
    return {
      key: cfg.get(key)
      for key in (
        "observation_group",
        "history_length",
        "step_dt",
        "joint_order",
        "center_posture",
        "feature_indices",
        "hidden_dims",
        "activation",
      )
    }

  def _validate_checkpoint(self, state: dict) -> None:
    if state.get("version") != 1:
      raise ValueError("Unsupported multi-AMP checkpoint version")
    entries = state.get("priors", {})
    if set(entries) != set(self._amp_configs):
      raise ValueError("AMP checkpoint prior names differ from configuration")
    for name, entry in entries.items():
      if entry["contract"] != self._contract(name):
        raise ValueError(f"AMP checkpoint contract differs for prior {name!r}")

  def _ensure_amp(self) -> None:
    if not self.amp_priors:
      for name, cfg in self._amp_configs.items():
        group = cfg["observation_group"]
        expected = (cfg["history_length"], AMP_FEATURE_DIM + AMP_CONDITION_DIM + 1)
        if self._amp_observation_shapes.get(group) != expected:
          raise ValueError(
            f"AMP prior {name!r} requires training observation {group!r} "
            f"with shape [B, {expected[0]}, {expected[1]}]"
          )
      # Construct atomically outside inference_mode, even if invoked by a rollout.
      with torch.inference_mode(False):
        priors = {
          name: AmpPrior.create(cfg, self.device)
          for name, cfg in self._amp_configs.items()
        }
      self.amp_priors = priors
    if self._pending_amp_load is not None:
      state, load_optimizer, strict = self._pending_amp_load
      self._validate_checkpoint(state)
      for name, prior in self.amp_priors.items():
        prior.validate_amp_state(state["priors"][name]["state"])
      for name, prior in self.amp_priors.items():
        prior.load_amp_state_dict(
          state["priors"][name]["state"],
          load_optimizer=load_optimizer,
          strict=strict,
        )
      self._pending_amp_load = None

  def train_mode(self) -> None:
    self._ensure_amp()
    super().train_mode()
    for prior in self.amp_priors.values():
      prior.amp_discriminator.train()

  def eval_mode(self) -> None:
    super().eval_mode()
    for prior in self.amp_priors.values():
      prior.amp_discriminator.eval()

  def process_env_step(
    self,
    obs: TensorDict,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    extras: dict[str, torch.Tensor],
  ) -> None:
    self._ensure_amp()
    gates = []
    for name, prior in self.amp_priors.items():
      values = cast(torch.Tensor, obs[prior.amp_observation_group])
      expected = self._amp_observation_shapes[prior.amp_observation_group]
      if values.ndim != 3 or tuple(values.shape[1:]) != expected:
        raise ValueError(f"Invalid AMP observation shape for {name!r}: {values.shape}")
      gates.append(values[:, -1, -1] > 0.5)
    if bool((torch.stack(gates).sum(dim=0) > 1).any()):
      raise ValueError("AMP terrain gates overlap; each sample may use only one prior")
    shaped_rewards = rewards
    for name, prior in self.amp_priors.items():
      shaped_rewards = prior.shape_rewards(
        obs, shaped_rewards, dones, extras, log_prefix=f"AMP/{name}"
      )
    super().process_env_step(obs, shaped_rewards, dones, extras)

  def update(self) -> dict[str, float]:
    self._ensure_amp()
    losses = super().update()
    for name, prior in self.amp_priors.items():
      losses.update(
        {
          f"amp/{name}/{key.removeprefix('amp/')}": value
          for key, value in prior.update_amp().items()
        }
      )
    return losses

  def save(self) -> dict:
    saved = super().save()
    if self._pending_amp_load is not None:
      saved["multi_amp_state"] = self._pending_amp_load[0]
    elif self.amp_priors:
      saved["multi_amp_state"] = {
        "version": 1,
        "priors": {
          name: {"contract": self._contract(name), "state": prior.amp_state_dict()}
          for name, prior in self.amp_priors.items()
        },
      }
    return saved

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    wants_amp = load_cfg is None or bool(
      load_cfg.get("amp", load_cfg.get("optimizer", False))
    )
    if wants_amp:
      state = loaded_dict.get("multi_amp_state")
      if state is None:
        raise ValueError(
          "Checkpoint lacks multi-AMP state; use amp=False for warm start"
        )
      self._validate_checkpoint(state)
      self._pending_amp_load = (
        state,
        load_cfg is None or bool(load_cfg.get("optimizer")),
        strict,
      )
      if self.amp_priors:
        self._ensure_amp()
    return super().load(loaded_dict, load_cfg, strict)

  @staticmethod
  def construct_algorithm(
    obs: TensorDict, env: VecEnv, cfg: dict, device: str
  ) -> HIMMultiAMPPPO:
    for prior in cfg["algorithm"]["amp_priors"].values():
      prior["step_dt"] = float(cast(Any, env).unwrapped.step_dt)
    cfg["algorithm"]["amp_observation_shapes"] = {
      key: tuple(cast(torch.Tensor, obs[key]).shape[1:]) for key in obs.keys()
    }
    return cast(HIMMultiAMPPPO, HIMPPO.construct_algorithm(obs, env, cfg, device))
