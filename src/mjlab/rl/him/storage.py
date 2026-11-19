"""Rollout storage carrying the next-step observations HIM needs.

The HIM estimator is supervised by ``critic_obs[t+1]``: the velocity head regresses
the next step's privileged base linear velocity, while the target network encodes the
actor-compatible noisy proprioception at that same next step.
``PPO.process_env_step(obs, ...)`` already receives both post-step observation groups,
so no extra environment call is needed -- this subclass just gives them somewhere to
live, aligned with the transition they belong to.

Storing it explicitly (rather than shift-indexing ``observations[t+1]``) keeps the
final transition of the rollout usable: at ``t = T-1`` the algorithm is handed the
bootstrap observation, which a shift-index would have no slot for.
"""

from __future__ import annotations

from collections.abc import Generator
from typing import Any, cast

import torch
from rsl_rl.storage.rollout_storage import RolloutStorage
from tensordict import TensorDict


class HIMRolloutStorage(RolloutStorage):
  """``RolloutStorage`` plus next actor and critic observation buffers."""

  class Transition(RolloutStorage.Transition):
    """Transition with the post-step critic observation attached."""

    def __init__(self) -> None:
      super().__init__()
      self.next_actor_observations: torch.Tensor | None = None
      self.next_critic_observations: torch.Tensor | None = None

  class Batch(RolloutStorage.Batch):
    """Mini-batch that also exposes ``next_critic_observations`` and ``dones``."""

    def __init__(
      self,
      *args: Any,
      next_actor_observations: torch.Tensor | None = None,
      next_critic_observations: torch.Tensor | None = None,
      **kwargs: Any,
    ) -> None:
      super().__init__(*args, **kwargs)
      self.next_actor_observations: torch.Tensor | None = next_actor_observations
      self.next_critic_observations: torch.Tensor | None = next_critic_observations

  def __init__(
    self,
    training_type: str,
    num_envs: int,
    num_transitions_per_env: int,
    obs: TensorDict,
    actions_shape: tuple[int, ...] | list[int],
    actor_obs_dim: int,
    critic_obs_dim: int,
    device: str = "cpu",
  ) -> None:
    super().__init__(
      training_type, num_envs, num_transitions_per_env, obs, actions_shape, device
    )
    self.actor_obs_dim = actor_obs_dim
    self.critic_obs_dim = critic_obs_dim
    self.next_actor_observations = torch.zeros(
      num_transitions_per_env, num_envs, actor_obs_dim, device=self.device
    )
    self.next_critic_observations = torch.zeros(
      num_transitions_per_env, num_envs, critic_obs_dim, device=self.device
    )

  def add_transition(self, transition: RolloutStorage.Transition) -> None:
    next_actor_obs = getattr(transition, "next_actor_observations", None)
    next_critic_obs = getattr(transition, "next_critic_observations", None)
    if next_actor_obs is None or next_critic_obs is None:
      raise ValueError(
        "HIMRolloutStorage requires transition.next_actor_observations and "
        "transition.next_critic_observations to be set before add_transition; "
        "HIMPPO.process_env_step is responsible for them."
      )
    # Base class advances self.step, so capture the index first.
    self.next_actor_observations[self.step].copy_(next_actor_obs)
    self.next_critic_observations[self.step].copy_(next_critic_obs)
    super().add_transition(transition)

  def mini_batch_generator(
    self, num_mini_batches: int, num_epochs: int = 8
  ) -> Generator[RolloutStorage.Batch, None, None]:
    """Yield shuffled batches with next-step actor/critic obs and dones.

    Mirrors ``RolloutStorage.mini_batch_generator``; the base implementation
    yields neither field, and the shuffle indices it draws internally cannot be
    recovered from outside, so the loop is reproduced rather than wrapped.
    """
    if self.training_type != "rl":
      raise ValueError(
        "This function is only available for reinforcement learning training."
      )
    batch_size = self.num_envs * self.num_transitions_per_env
    mini_batch_size = batch_size // num_mini_batches
    indices = torch.randperm(
      num_mini_batches * mini_batch_size, requires_grad=False, device=self.device
    )

    assert self.observations is not None
    observations = cast(TensorDict, self.observations.flatten(0, 1))
    actions = self.actions.flatten(0, 1)
    values = self.values.flatten(0, 1)
    returns = self.returns.flatten(0, 1)
    old_actions_log_prob = self.actions_log_prob.flatten(0, 1)
    advantages = self.advantages.flatten(0, 1)
    old_distribution_params = tuple(p.flatten(0, 1) for p in self.distribution_params)  # type: ignore[union-attr]
    next_actor_observations = self.next_actor_observations.flatten(0, 1)
    next_critic_observations = self.next_critic_observations.flatten(0, 1)
    dones = self.dones.flatten(0, 1)

    for _ in range(num_epochs):
      for i in range(num_mini_batches):
        batch_idx = indices[i * mini_batch_size : (i + 1) * mini_batch_size]
        yield HIMRolloutStorage.Batch(
          observations=observations[batch_idx],
          actions=actions[batch_idx],
          values=values[batch_idx],
          advantages=advantages[batch_idx],
          returns=returns[batch_idx],
          old_actions_log_prob=old_actions_log_prob[batch_idx],
          old_distribution_params=tuple(p[batch_idx] for p in old_distribution_params),
          dones=dones[batch_idx],
          next_actor_observations=next_actor_observations[batch_idx],
          next_critic_observations=next_critic_observations[batch_idx],
        )
