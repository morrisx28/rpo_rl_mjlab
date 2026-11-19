"""PPO with the HIM estimator trained alongside it.

Ported from ``him_isaaclab/rsl_rl/rsl_rl/algorithms/him_ppo.py``. Against rsl-rl 5.x
this reduces to four small overrides on top of ``PPO``:

* :meth:`HIMPPO.process_env_step` records actor and critic observations at
  ``t+1``. The estimator target uses actor-compatible noisy proprioception and
  privileged critic velocity.
* :meth:`HIMPPO.update` runs one estimator step per mini-batch. Rather than
  duplicating ``PPO.update``'s ~120 lines, it interposes a generator around the
  storage's mini-batch generator; the estimator step sits *after* the ``yield``, so
  it runs once PPO has finished with that mini-batch -- reproducing the fork's
  ordering exactly.
* :meth:`HIMPPO.construct_algorithm` swaps in :class:`HIMRolloutStorage`.
* :meth:`HIMPPO.save` / :meth:`HIMPPO.load` persist the estimator's own optimizer.
  The estimator *network* needs nothing special: as a submodule of the actor it
  rides along inside ``actor_state_dict``.
"""

from __future__ import annotations

from collections.abc import Generator
from typing import Any, cast

import torch
from rsl_rl.algorithms.ppo import PPO
from rsl_rl.env import VecEnv
from rsl_rl.extensions import resolve_rnd_config, resolve_symmetry_config
from rsl_rl.models import MLPModel
from rsl_rl.storage.rollout_storage import RolloutStorage
from rsl_rl.utils import resolve_callable, resolve_obs_groups
from tensordict import TensorDict

from mjlab.rl.him.model import HIMActorModel
from mjlab.rl.him.storage import HIMRolloutStorage


class HIMPPO(PPO):
  """PPO whose actor carries a HIM estimator trained on next-step critic obs."""

  def __init__(
    self,
    actor: MLPModel,
    critic: MLPModel,
    storage: RolloutStorage,
    estimator_follow_ppo_lr: bool = False,
    estimator_resume_learning_rate: float | None = None,
    **kwargs: Any,
  ) -> None:
    if not isinstance(actor, HIMActorModel):
      raise TypeError(
        f"HIMPPO requires a HIMActorModel actor, got {type(actor).__name__}. Set "
        'the actor cfg class_name to "mjlab.rl.him:HIMActorModel".'
      )
    if not isinstance(storage, HIMRolloutStorage):
      raise TypeError(
        f"HIMPPO requires HIMRolloutStorage, got {type(storage).__name__}. It is "
        "built by HIMPPO.construct_algorithm."
      )
    super().__init__(actor, critic, storage, **kwargs)
    self.estimator_follow_ppo_lr = estimator_follow_ppo_lr
    if (
      estimator_resume_learning_rate is not None and estimator_resume_learning_rate <= 0
    ):
      raise ValueError("estimator_resume_learning_rate must be positive")
    self.estimator_resume_learning_rate = estimator_resume_learning_rate

    if self.rnd is not None:
      raise ValueError("HIMPPO does not support RND. Set algorithm.rnd_cfg to None.")
    if self.symmetry is not None:
      raise ValueError("HIMPPO does not support symmetry augmentation.")

    # The transition needs a slot for the post-step critic observation.
    self.transition = HIMRolloutStorage.Transition()

    # Keep the estimator's own gradient all-reduce in step with PPO's.
    if self.is_multi_gpu:
      self.estimator.is_multi_gpu = True
      self.estimator.gpu_world_size = self.gpu_world_size

  # Properties.

  @property
  def him_actor(self) -> HIMActorModel:
    """The uncompiled actor, which owns the estimator."""
    return self._raw_actor  # type: ignore[return-value]

  @property
  def estimator(self):
    return self.him_actor.estimator

  # Overrides.

  def process_env_step(
    self,
    obs: TensorDict,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    extras: dict[str, torch.Tensor],
  ) -> None:
    # Store the raw post-step actor stack as well as the privileged critic vector.
    # The estimator normalizes/unpacks the actor stack at update time, using the
    # same normalizer as the policy. This avoids training its target encoder on a
    # clean critic copy while its source encoder receives noisy actor history.
    transition = cast(HIMRolloutStorage.Transition, self.transition)
    transition.next_actor_observations = self._actor_obs(obs).detach()
    transition.next_critic_observations = self._critic_obs(obs).detach()
    super().process_env_step(obs, rewards, dones, extras)

  def update(self) -> dict[str, float]:
    estimation_losses: list[float] = []
    swap_losses: list[float] = []
    diagnostics: dict[str, list[float]] = {}
    storage = self.storage
    base_generator = storage.mini_batch_generator

    def generator_with_estimator(
      num_mini_batches: int, num_epochs: int = 8
    ) -> Generator:
      for batch in base_generator(num_mini_batches, num_epochs):
        yield batch
        # Resumed only once PPO has consumed this mini-batch, so the estimator
        # trails the policy step exactly as in the reference implementation.
        est, swap = self._update_estimator(batch)
        estimation_losses.append(est)
        swap_losses.append(swap)
        for name, value in self.estimator.diagnostics.items():
          diagnostics.setdefault(name, []).append(value)

    storage.mini_batch_generator = generator_with_estimator  # type: ignore[method-assign]
    try:
      loss_dict = super().update()
    finally:
      del storage.mini_batch_generator  # Restore the bound method.

    num_updates = max(len(estimation_losses), 1)
    loss_dict["estimation"] = sum(estimation_losses) / num_updates
    loss_dict["swap"] = sum(swap_losses) / num_updates
    for name, values in diagnostics.items():
      loss_dict[f"him/{name}"] = sum(values) / len(values)
    return loss_dict

  def save(self) -> dict:
    saved_dict = super().save()
    saved_dict["estimator_optimizer_state_dict"] = self.estimator.optimizer.state_dict()
    return saved_dict

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    loaded_iteration = super().load(loaded_dict, load_cfg, strict)
    # The estimator's weights arrive with actor_state_dict; only its optimizer is
    # separate. Older checkpoints predate the key, so restoring it is best-effort.
    wants_optimizer = load_cfg is None or load_cfg.get("optimizer")
    if wants_optimizer and "estimator_optimizer_state_dict" in loaded_dict:
      self.estimator.optimizer.load_state_dict(
        loaded_dict["estimator_optimizer_state_dict"]
      )
    if self.estimator_resume_learning_rate is not None:
      self.estimator.learning_rate = self.estimator_resume_learning_rate
      for param_group in self.estimator.optimizer.param_groups:
        param_group["lr"] = self.estimator_resume_learning_rate
    return loaded_iteration

  @staticmethod
  def construct_algorithm(
    obs: TensorDict, env: VecEnv, cfg: dict, device: str
  ) -> HIMPPO:
    """Mirror of ``PPO.construct_algorithm`` that builds a :class:`HIMRolloutStorage`."""
    alg_class: type[HIMPPO] = resolve_callable(cfg["algorithm"].pop("class_name"))  # type: ignore[assignment]
    actor_class: type[MLPModel] = resolve_callable(cfg["actor"].pop("class_name"))  # type: ignore[assignment]
    critic_class: type[MLPModel] = resolve_callable(cfg["critic"].pop("class_name"))  # type: ignore[assignment]

    cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], ["actor", "critic"])
    # Both inject their None-valued keys, which OnPolicyRunner.learn indexes
    # unconditionally (`cfg["algorithm"]["rnd_cfg"]`).
    cfg["algorithm"] = resolve_rnd_config(cfg["algorithm"], obs, cfg["obs_groups"], env)
    cfg["algorithm"] = resolve_symmetry_config(cfg["algorithm"], env)

    actor: MLPModel = actor_class(
      obs, cfg["obs_groups"], "actor", env.num_actions, **cfg["actor"]
    ).to(device)
    print(f"Actor Model: {actor}")
    if cfg["algorithm"].pop("share_cnn_encoders", None):
      cfg["critic"]["cnns"] = actor.cnns
    critic: MLPModel = critic_class(
      obs, cfg["obs_groups"], "critic", 1, **cfg["critic"]
    ).to(device)
    print(f"Critic Model: {critic}")

    storage = HIMRolloutStorage(
      "rl",
      env.num_envs,
      cfg["num_steps_per_env"],
      obs,
      [env.num_actions],
      actor_obs_dim=actor.obs_dim,
      critic_obs_dim=critic.obs_dim,
      device=device,
    )

    alg: HIMPPO = alg_class(
      actor,
      critic,
      storage,
      device=device,
      **cfg["algorithm"],
      multi_gpu_cfg=cfg["multi_gpu"],
    )
    alg.compile(cfg.get("torch_compile_mode"))
    return alg

  # Private methods.

  def _critic_obs(self, obs: TensorDict) -> torch.Tensor:
    tensors = [cast(torch.Tensor, obs[group]) for group in self._raw_critic.obs_groups]
    return torch.cat(tensors, dim=-1)

  def _actor_obs(self, obs: TensorDict) -> torch.Tensor:
    tensors = [cast(torch.Tensor, obs[group]) for group in self._raw_actor.obs_groups]
    return torch.cat(tensors, dim=-1)

  def _update_estimator(self, batch: RolloutStorage.Batch) -> tuple[float, float]:
    """Run one estimator step on the non-terminal transitions of a mini-batch."""
    next_critic_obs = batch.next_critic_observations  # type: ignore[attr-defined]
    next_actor_obs = batch.next_actor_observations  # type: ignore[attr-defined]
    assert next_critic_obs is not None
    assert next_actor_obs is not None
    assert batch.dones is not None
    assert batch.observations is not None

    # A terminated env's post-step observation is its *post-reset* observation, so
    # those transitions carry no valid next-step target.
    not_done = (batch.dones == 0).squeeze(-1)
    history = self.him_actor.get_actor_obs_history(batch.observations)
    next_history = self.him_actor.get_actor_obs_history_from_flat(
      next_actor_obs, flatten=False
    )
    return self.estimator.update(
      history[not_done],
      next_critic_obs[not_done],
      next_history[not_done, -1, :],
      lr=self.learning_rate if self.estimator_follow_ppo_lr else None,
    )
