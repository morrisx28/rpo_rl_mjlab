"""Shared training state for one conditional adversarial motion prior."""

from __future__ import annotations

import math
from typing import Any, cast

import torch
from tensordict import TensorDict

from mjlab.rl.amp.dataset import (
  AMP_CONDITION_DIM,
  AMP_FEATURE_DIM,
  AMP_POSTURE_SLICES,
  AmpMotionDataset,
)
from mjlab.rl.amp.discriminator import ConditionalAmpDiscriminator
from mjlab.rl.amp.replay import AmpReplayBuffer


def _blend_task_style_rewards(
  task_rewards: torch.Tensor,
  scaled_style_rewards: torch.Tensor,
  valid: torch.Tensor,
  task_style_lerp: float,
) -> torch.Tensor:
  """Blend valid AMP samples while preserving ungated task rewards exactly."""
  blended = (
    task_style_lerp * task_rewards + (1.0 - task_style_lerp) * scaled_style_rewards
  )
  return torch.where(valid.reshape_as(task_rewards), blended, task_rewards)


class AmpPrior:
  """PPO-independent reward, replay, discriminator and checkpoint state.

  initialize_amp also serves the legacy cooperative mixin, keeping its public
  amp_* attributes and checkpoint keys unchanged.
  """

  device: str

  @classmethod
  def create(cls, amp_cfg: dict[str, Any], device: str) -> AmpPrior:
    prior = cls()
    prior.device = device
    prior.initialize_amp(amp_cfg)
    return prior

  def initialize_amp(self, amp_cfg: dict[str, Any]) -> None:
    cfg = dict(amp_cfg)
    dataset_path = cfg.pop("dataset_path")
    self.amp_observation_group = cfg.pop("observation_group", "amp")
    self.amp_history_length = int(cfg.pop("history_length", 4))
    self.amp_weight = float(cfg.pop("weight", 0.3))
    self.amp_end_weight = float(cfg.pop("end_weight", self.amp_weight))
    self.amp_anneal_updates = int(cfg.pop("anneal_updates", 0))
    self.amp_step_dt = float(cfg.pop("step_dt"))
    replay_capacity = int(cfg.pop("replay_capacity", 100_000))
    self.amp_batch_size = int(cfg.pop("batch_size", 4096))
    self.amp_updates_per_iteration = int(cfg.pop("updates_per_iteration", 4))
    self.amp_warmup_iterations = int(cfg.pop("warmup_iterations", 10))
    learning_rate = float(cfg.pop("learning_rate", 1.0e-4))
    weight_decay = float(cfg.pop("weight_decay", 1.0e-4))
    trunk_weight_decay_cfg = cfg.pop("trunk_weight_decay", None)
    linear_weight_decay_cfg = cfg.pop("linear_weight_decay", None)
    trunk_weight_decay = (
      weight_decay if trunk_weight_decay_cfg is None else float(trunk_weight_decay_cfg)
    )
    linear_weight_decay = (
      weight_decay
      if linear_weight_decay_cfg is None
      else float(linear_weight_decay_cfg)
    )
    optimizer_name = str(cfg.pop("optimizer", "adamw")).lower()
    hidden_dims = tuple(int(width) for width in cfg.pop("hidden_dims", (512, 256)))
    activation = str(cfg.pop("activation", "elu"))
    self.amp_style_reward_scale = float(cfg.pop("style_reward_scale", 1.0))
    task_style_lerp = cfg.pop("task_style_lerp", None)
    self.amp_task_style_lerp = (
      None if task_style_lerp is None else float(task_style_lerp)
    )
    self.amp_gradient_penalty_scale = float(cfg.pop("gradient_penalty_scale", 5.0))
    self.amp_max_grad_norm = float(cfg.pop("max_grad_norm", 1.0))
    self.amp_center_posture = bool(cfg.pop("center_posture", False))
    feature_indices = cfg.pop("feature_indices", None)
    self.amp_feature_indices = (
      None if feature_indices is None else tuple(feature_indices)
    )
    joint_order = tuple(cfg.pop("joint_order"))
    if cfg:
      raise ValueError(f"Unknown AMP configuration keys: {sorted(cfg)}")
    if not 0.0 <= self.amp_weight <= 0.3 or not 0.0 <= self.amp_end_weight <= 0.3:
      raise ValueError("AMP reward weights must be in [0, 0.3]")
    if not math.isfinite(self.amp_step_dt) or self.amp_step_dt <= 0.0:
      raise ValueError("AMP step_dt must be positive")
    if self.amp_anneal_updates < 0 or self.amp_warmup_iterations < 0:
      raise ValueError("AMP iteration counts must be non-negative")
    if self.amp_batch_size <= 0 or self.amp_updates_per_iteration <= 0:
      raise ValueError("AMP batch size and updates per iteration must be positive")
    if self.amp_gradient_penalty_scale < 0.0 or self.amp_max_grad_norm <= 0.0:
      raise ValueError("AMP gradient settings are outside their valid ranges")
    if learning_rate <= 0.0 or trunk_weight_decay < 0.0 or linear_weight_decay < 0.0:
      raise ValueError("AMP optimizer settings are outside their valid ranges")
    if optimizer_name not in ("adam", "adamw"):
      raise ValueError(f"Unsupported AMP optimizer: {optimizer_name}")
    if self.amp_style_reward_scale < 0.0:
      raise ValueError("AMP style_reward_scale must be non-negative")
    if self.amp_task_style_lerp is not None and not (
      0.0 <= self.amp_task_style_lerp <= 1.0
    ):
      raise ValueError("AMP task_style_lerp must be in [0, 1]")

    self.amp_dataset = AmpMotionDataset(
      dataset_path,
      history_length=self.amp_history_length,
      expected_joint_order=joint_order,
      expected_policy_dt=self.amp_step_dt,
      device=self.device,
    )
    if self.amp_center_posture and self.amp_dataset.feature_dim != AMP_FEATURE_DIM:
      raise ValueError(
        "center_posture relies on the BigRedDog Plus column layout "
        f"({AMP_FEATURE_DIM} features); this dataset has "
        f"{self.amp_dataset.feature_dim}"
      )
    feature_dim = self.amp_dataset.feature_dim + AMP_CONDITION_DIM
    self.amp_discriminator = ConditionalAmpDiscriminator(
      feature_dim=feature_dim,
      history_length=self.amp_history_length,
      hidden_dims=hidden_dims,
      activation=activation,
      center_slices=AMP_POSTURE_SLICES if self.amp_center_posture else (),
      feature_indices=self.amp_feature_indices,
    ).to(self.device)
    optimizer_cls = torch.optim.Adam if optimizer_name == "adam" else torch.optim.AdamW
    self.amp_optimizer = optimizer_cls(
      self.amp_discriminator.optimizer_parameter_groups(
        trunk_weight_decay,
        linear_weight_decay,
      ),
      lr=learning_rate,
    )
    self.amp_replay = AmpReplayBuffer(
      replay_capacity,
      self.amp_history_length,
      feature_dim,
      self.device,
    )
    self.amp_update_count = 0
    self._amp_history_frames: torch.Tensor | None = None

  @property
  def current_amp_weight(self) -> float:
    if self.amp_anneal_updates <= 0:
      return self.amp_end_weight
    progress = min(self.amp_update_count / self.amp_anneal_updates, 1.0)
    return self.amp_weight + progress * (self.amp_end_weight - self.amp_weight)

  def shape_rewards(
    self,
    obs: TensorDict,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    extras: dict[str, torch.Tensor],
    *,
    log_prefix: str = "AMP",
  ) -> torch.Tensor:
    amp_obs = cast(torch.Tensor, obs[self.amp_observation_group])
    expected_width = self.amp_dataset.feature_dim + AMP_CONDITION_DIM + 1
    if amp_obs.ndim != 3 or amp_obs.shape[1:] != (
      self.amp_history_length,
      expected_width,
    ):
      raise ValueError(
        "AMP observation must have shape "
        f"[B, {self.amp_history_length}, {expected_width}], got {amp_obs.shape}"
      )
    histories = amp_obs[..., :-1].detach().clone()
    conditions = histories[:, -1, -AMP_CONDITION_DIM:].clone()
    # Commands can resample inside a history window. Canonicalize both classes
    # to the terminal condition so a command change cannot reveal the class.
    histories[..., -AMP_CONDITION_DIM:] = conditions[:, None, :]
    gate = amp_obs[:, -1, -1].detach().clamp(0.0, 1.0)
    done = dones.reshape(-1).bool()
    if self._amp_history_frames is None:
      # Count only frames seen by this algorithm; startup may have padded history.
      self._amp_history_frames = torch.zeros_like(done, dtype=torch.long)
    self._amp_history_frames.add_(1).clamp_(max=self.amp_history_length)
    # Auto-reset observations already contain the first frame of the new episode.
    self._amp_history_frames[done] = 1
    supported = self.amp_dataset.supports_conditions(conditions)
    valid = (
      (gate > 0.5)
      & ~done
      & (self._amp_history_frames >= self.amp_history_length)
      & supported
    )
    self.amp_replay.add(histories[valid])

    shaped_rewards = rewards
    style_flat = torch.zeros_like(gate)
    score_flat = torch.zeros_like(gate)
    if self.amp_update_count >= self.amp_warmup_iterations and torch.any(valid):
      valid_reward, valid_score = self.amp_discriminator.style_reward(histories[valid])
      style_flat[valid] = valid_reward
      score_flat[valid] = valid_score
      style_reward = style_flat.reshape_as(rewards)
      scaled_style_reward = (
        self.amp_step_dt * self.amp_style_reward_scale * style_reward
      )
      if self.amp_task_style_lerp is None:
        shaped_rewards = rewards + (
          self.amp_step_dt
          * self.current_amp_weight
          * gate.reshape_as(rewards)
          * style_reward
        )
      else:
        shaped_rewards = _blend_task_style_rewards(
          rewards,
          scaled_style_reward,
          valid,
          self.amp_task_style_lerp,
        )
    else:
      style_reward = style_flat.reshape_as(rewards)
      scaled_style_reward = torch.zeros_like(style_reward)
    score = score_flat.reshape_as(rewards)

    log = cast(dict[str, torch.Tensor], cast(Any, extras).setdefault("log", {}))
    log[f"{log_prefix}/style_reward"] = style_reward.mean()
    log[f"{log_prefix}/scaled_style_reward"] = scaled_style_reward.mean()
    log[f"{log_prefix}/discriminator_score"] = score.mean()
    log[f"{log_prefix}/gate_ratio"] = gate.mean()
    log[f"{log_prefix}/valid_ratio"] = valid.float().mean()
    log[f"{log_prefix}/unsupported_ratio"] = ((gate > 0.5) & ~supported).float().mean()
    log[f"{log_prefix}/reward_weight"] = torch.tensor(
      self.current_amp_weight, device=self.device
    )
    if self.amp_task_style_lerp is not None:
      log[f"{log_prefix}/task_style_lerp"] = torch.tensor(
        self.amp_task_style_lerp, device=self.device
      )
    return shaped_rewards

  def amp_state_dict(self) -> dict:
    saved_dict: dict = {}
    saved_dict["amp_discriminator_state_dict"] = self.amp_discriminator.state_dict()
    saved_dict["amp_optimizer_state_dict"] = self.amp_optimizer.state_dict()
    saved_dict["amp_update_count"] = self.amp_update_count
    saved_dict["amp_dataset_fingerprint"] = self.amp_dataset.fingerprint
    saved_dict["amp_center_posture"] = self.amp_center_posture
    saved_dict["amp_normalizer_version"] = 1
    if self.amp_feature_indices is not None:
      saved_dict["amp_feature_indices"] = self.amp_feature_indices
    return saved_dict

  def validate_amp_state(self, loaded_dict: dict) -> None:
    saved_indices = loaded_dict.get("amp_feature_indices")
    if saved_indices is not None:
      saved_indices = tuple(saved_indices)
    if saved_indices != self.amp_feature_indices:
      raise ValueError("AMP checkpoint feature_indices differ from configuration")
    fingerprint = loaded_dict.get("amp_dataset_fingerprint")
    if fingerprint != self.amp_dataset.fingerprint:
      raise ValueError(
        "AMP checkpoint dataset fingerprint differs from the configured dataset"
      )
    # Centering changes what the discriminator and its normalizer were trained on, without
    # changing any tensor shape, so a mismatch would load cleanly and silently mean
    # something else. Checkpoints written before this flag existed have no key and are
    # read as uncentered, which is what they were.
    if bool(loaded_dict.get("amp_center_posture", False)) != self.amp_center_posture:
      raise ValueError(
        "AMP checkpoint center_posture differs from the configured value "
        f"({self.amp_center_posture})"
      )
    if self.amp_center_posture and loaded_dict.get("amp_normalizer_version") != 1:
      raise ValueError(
        "AMP checkpoint uses uncentered normalization statistics; "
        "load with amp=False to retrain the discriminator"
      )

  def load_amp_state_dict(
    self, loaded_dict: dict, *, load_optimizer: bool, strict: bool
  ) -> None:
    self.validate_amp_state(loaded_dict)
    self.amp_discriminator.load_state_dict(
      loaded_dict["amp_discriminator_state_dict"], strict=strict
    )
    if load_optimizer and "amp_optimizer_state_dict" in loaded_dict:
      self.amp_optimizer.load_state_dict(loaded_dict["amp_optimizer_state_dict"])
    self.amp_update_count = int(loaded_dict.get("amp_update_count", 0))

  def _update_amp_discriminator(self) -> dict[str, float]:
    empty_metrics = {
      "amp/discriminator_loss": 0.0,
      "amp/agent_score": 0.0,
      "amp/demo_score": 0.0,
      "amp/gradient_penalty": 0.0,
    }
    if self.amp_replay.size < self.amp_batch_size:
      return empty_metrics
    totals = dict(empty_metrics)
    for _ in range(self.amp_updates_per_iteration):
      agent = self.amp_replay.sample(self.amp_batch_size)
      conditions = agent[:, -1, -AMP_CONDITION_DIM:]
      demo = self.amp_dataset.sample(conditions)
      self.amp_discriminator.update_normalizer(torch.cat((agent, demo), dim=0))
      loss, diagnostics = self.amp_discriminator.discriminator_loss(
        agent, demo, self.amp_gradient_penalty_scale
      )
      self.amp_optimizer.zero_grad()
      loss.backward()
      torch.nn.utils.clip_grad_norm_(
        self.amp_discriminator.parameters(), self.amp_max_grad_norm
      )
      self.amp_optimizer.step()
      totals["amp/discriminator_loss"] += float(loss.detach())
      totals["amp/agent_score"] += float(diagnostics["disc_agent_score"])
      totals["amp/demo_score"] += float(diagnostics["disc_demo_score"])
      totals["amp/gradient_penalty"] += float(diagnostics["disc_gradient_penalty"])
    return {
      key: value / self.amp_updates_per_iteration for key, value in totals.items()
    }

  def update_amp(self) -> dict[str, float]:
    metrics = self._update_amp_discriminator()
    self.amp_update_count += 1
    metrics["amp/reward_weight"] = self.current_amp_weight
    metrics["amp/replay_size"] = float(self.amp_replay.size)
    return metrics
