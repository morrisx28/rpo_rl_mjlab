"""PPO update for concurrent teacher-student locomotion training."""

from __future__ import annotations

from typing import Any, cast

import torch
import torch.nn as nn
from rsl_rl.algorithms.ppo import PPO
from rsl_rl.env import VecEnv
from rsl_rl.extensions import resolve_rnd_config, resolve_symmetry_config
from rsl_rl.models import MLPModel
from rsl_rl.storage.rollout_storage import RolloutStorage
from rsl_rl.utils import resolve_callable, resolve_obs_groups
from tensordict import TensorDict

from mjlab.rl.cts.model import CTSActorModel, CTSCriticModel


class CTSPPO(PPO):
  """Train teacher and student groups jointly with a shared PPO policy."""

  def __init__(
    self,
    actor: MLPModel,
    critic: MLPModel,
    storage: RolloutStorage,
    reconstruction_learning_rate: float = 1.0e-3,
    reconstruction_max_grad_norm: float = 10.0,
    num_reconstruction_epochs: int = 5,
    **kwargs: Any,
  ) -> None:
    if not isinstance(actor, CTSActorModel):
      raise TypeError(f"CTSPPO requires CTSActorModel, got {type(actor).__name__}")
    if not isinstance(critic, CTSCriticModel):
      raise TypeError(f"CTSPPO requires CTSCriticModel, got {type(critic).__name__}")
    if reconstruction_learning_rate <= 0.0:
      raise ValueError("CTS reconstruction learning rate must be positive")
    if reconstruction_max_grad_norm <= 0.0:
      raise ValueError("CTS reconstruction max grad norm must be positive")
    if num_reconstruction_epochs < 1:
      raise ValueError("CTS reconstruction epochs must be positive")
    super().__init__(actor, critic, storage, **kwargs)
    if self.rnd is not None:
      raise ValueError("CTSPPO does not support RND")
    if self.symmetry is not None and self.symmetry.use_mirror_loss:
      # The mirror loss would compare student actions computed from detached
      # contexts; only data augmentation is defined for the two-group update.
      raise ValueError("CTSPPO supports symmetry data augmentation, not mirror loss")
    self.reconstruction_max_grad_norm = reconstruction_max_grad_norm
    self.num_reconstruction_epochs = num_reconstruction_epochs
    self.reconstruction_optimizer = torch.optim.Adam(
      self.cts_actor.proprioceptive_encoder.parameters(),
      lr=reconstruction_learning_rate,
    )

  @property
  def cts_actor(self) -> CTSActorModel:
    return self._raw_actor  # type: ignore[return-value]

  def update(self) -> dict[str, float]:
    """Finish PPO first, then fit the student encoder to teacher contexts.

    Algorithm 1 in the CTS paper performs every PPO epoch before its
    reconstruction epochs. Student PPO samples still update the shared policy,
    while their encoder output remains detached in :class:`CTSActorModel`.
    """
    reconstruction_losses: list[float] = []
    diagnostics: dict[str, list[float]] = {}
    storage = self.storage

    # RolloutStorage.clear() only resets its cursor, but keep explicit flat
    # views so reconstruction does not rely on that implementation detail.
    if storage.observations is None or storage.returns is None:
      raise RuntimeError("CTS update requires a complete rollout")
    observations = cast(
      TensorDict, cast(TensorDict, storage.observations).flatten(0, 1)
    )
    returns = cast(torch.Tensor, storage.returns).flatten(0, 1)
    teacher_mask = self.cts_actor.teacher_mask(observations).squeeze(-1)
    student_indices = torch.nonzero(~teacher_mask, as_tuple=False).squeeze(-1)
    teacher_return = (
      returns[teacher_mask].mean().item() if bool(teacher_mask.any()) else None
    )
    student_return = (
      returns[~teacher_mask].mean().item() if bool((~teacher_mask).any()) else None
    )

    # Phase one: complete all PPO epochs for teacher and student samples.
    loss_dict = super().update()

    # Phase two: run the independent student reconstruction epochs.
    if student_indices.numel() > 0:
      mini_batch_size = max(1, student_indices.numel() // self.num_mini_batches)
      for _ in range(self.num_reconstruction_epochs):
        shuffled = student_indices[
          torch.randperm(student_indices.numel(), device=student_indices.device)
        ]
        for batch_indices in shuffled.split(mini_batch_size):
          batch = cast(TensorDict, observations[batch_indices])
          symmetry = getattr(self, "symmetry", None)
          if symmetry is not None and symmetry.use_data_augmentation:
            # The student encoder is fitted outside PPO, so it would otherwise
            # see only the unmirrored half of what the policy trains on.
            batch, _ = symmetry.data_augmentation_func(
              env=symmetry.env, obs=batch, actions=None
            )
          loss, batch_diagnostics = self.cts_actor.reconstruction_loss(
            cast(TensorDict, batch)
          )
          if loss is None:
            continue
          for name, value in batch_diagnostics.items():
            diagnostics.setdefault(name, []).append(value)
          self.reconstruction_optimizer.zero_grad()
          loss.backward()
          if self.is_multi_gpu:
            for parameter in self.cts_actor.proprioceptive_encoder.parameters():
              if parameter.grad is not None:
                torch.distributed.all_reduce(  # type: ignore[possibly-missing-attribute]
                  parameter.grad,
                  op=torch.distributed.ReduceOp.SUM,  # type: ignore[possibly-missing-attribute]
                )
                parameter.grad /= self.gpu_world_size
          nn.utils.clip_grad_norm_(
            self.cts_actor.proprioceptive_encoder.parameters(),
            self.reconstruction_max_grad_norm,
          )
          self.reconstruction_optimizer.step()
          reconstruction_losses.append(loss.item())

    loss_dict["cts/reconstruction"] = sum(reconstruction_losses) / max(
      len(reconstruction_losses), 1
    )
    for name, values in diagnostics.items():
      loss_dict[f"cts/{name}"] = sum(values) / len(values)
    loss_dict["cts/student_fraction"] = (~teacher_mask).float().mean().item()
    if teacher_return is not None:
      loss_dict["cts/teacher_return"] = teacher_return
    if student_return is not None:
      loss_dict["cts/student_return"] = student_return
    return loss_dict

  def save(self) -> dict:
    saved = super().save()
    saved["cts_reconstruction_optimizer_state_dict"] = (
      self.reconstruction_optimizer.state_dict()
    )
    return saved

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    loaded_iteration = super().load(loaded_dict, load_cfg, strict)
    wants_optimizer = load_cfg is None or load_cfg.get("optimizer")
    optimizer_state = loaded_dict.get("cts_reconstruction_optimizer_state_dict")
    if wants_optimizer and optimizer_state is not None:
      self.reconstruction_optimizer.load_state_dict(optimizer_state)
    return loaded_iteration

  @staticmethod
  def construct_algorithm(
    obs: TensorDict, env: VecEnv, cfg: dict, device: str
  ) -> CTSPPO:
    alg_class: type[CTSPPO] = resolve_callable(cfg["algorithm"].pop("class_name"))  # type: ignore[assignment]
    actor_class: type[MLPModel] = resolve_callable(cfg["actor"].pop("class_name"))  # type: ignore[assignment]
    critic_class: type[CTSCriticModel] = resolve_callable(
      cfg["critic"].pop("class_name")
    )  # type: ignore[assignment]

    cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], ["actor", "critic"])
    cfg["algorithm"] = resolve_rnd_config(cfg["algorithm"], obs, cfg["obs_groups"], env)
    cfg["algorithm"] = resolve_symmetry_config(cfg["algorithm"], env)

    actor = actor_class(
      obs, cfg["obs_groups"], "actor", env.num_actions, **cfg["actor"]
    ).to(device)
    if not isinstance(actor, CTSActorModel):
      raise TypeError("CTS actor config did not construct CTSActorModel")
    print(f"Actor Model: {actor}")
    # This generic rsl-rl option is consumed while constructing the models and
    # is not an argument of PPO.__init__. CTS currently has no CNN encoders.
    if cfg["algorithm"].pop("share_cnn_encoders", False):
      raise ValueError("CTS does not support shared CNN encoders")
    critic = critic_class(
      obs,
      cfg["obs_groups"],
      "critic",
      1,
      actor_model=actor,
      **cfg["critic"],
    ).to(device)
    print(f"Critic Model: {critic}")

    storage = RolloutStorage(
      "rl",
      env.num_envs,
      cfg["num_steps_per_env"],
      obs,
      [env.num_actions],
      device=device,
    )
    alg: CTSPPO = alg_class(
      actor,
      critic,
      storage,
      device=device,
      **cfg["algorithm"],
      multi_gpu_cfg=cfg["multi_gpu"],
    )
    alg.compile(cfg.get("torch_compile_mode"))
    return alg
