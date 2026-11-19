"""Tests for concurrent teacher-student policy routing and deployment."""

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
import torch
from rsl_rl.algorithms.ppo import PPO
from tensordict import TensorDict

from mjlab.rl.cts import CTSPPO, CTSActorModel, CTSCriticModel
from mjlab.tasks.velocity.mdp.observations import cts_teacher_mask

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _observations(batch_size: int = 8) -> TensorDict:
  role = torch.tensor([[1.0], [1.0], [1.0], [0.0]]).repeat(batch_size // 4, 1)
  return TensorDict(
    {
      "actor": torch.randn(batch_size, 270),
      "critic": torch.randn(batch_size, 239),
      "cts_role": role,
    },
    batch_size=[batch_size],
  )


def _actor(obs: TensorDict) -> CTSActorModel:
  return CTSActorModel(
    obs,
    {
      "actor": ["actor", "critic", "cts_role"],
      "critic": ["critic", "actor", "cts_role"],
    },
    "actor",
    12,
    obs_term_dims=(3, 3, 3, 12, 12, 12),
    history_length=6,
    latent_dim=32,
    privileged_hidden_dims=(32, 16),
    proprio_hidden_dims=(32, 16),
    hidden_dims=(32, 16),
    distribution_cfg={
      "class_name": "BetaDistribution",
      "action_range": (-1.0, 1.0),
    },
  )


def _has_gradient(module: torch.nn.Module) -> bool:
  return any(
    parameter.grad is not None and bool(torch.any(parameter.grad != 0.0))
    for parameter in module.parameters()
  )


def test_teacher_mask_reproduces_paper_three_to_one_interleaving() -> None:
  env = cast("ManagerBasedRlEnv", SimpleNamespace(num_envs=12, device="cpu"))
  mask = cts_teacher_mask(env, teacher_ratio=0.75).squeeze(-1)
  assert mask.tolist() == [1.0, 1.0, 1.0, 0.0] * 3
  with pytest.raises(ValueError, match="strictly between"):
    cts_teacher_mask(env, teacher_ratio=1.0)


def test_ppo_path_updates_teacher_and_shared_policy_but_not_student() -> None:
  obs = _observations()
  actor = _actor(obs)
  actor.train()
  actor(obs).sum().backward()
  assert _has_gradient(actor.privileged_encoder)
  assert not _has_gradient(actor.proprioceptive_encoder)
  assert _has_gradient(actor.mlp)


def test_reconstruction_updates_only_student_encoder() -> None:
  obs = _observations()
  actor = _actor(obs)
  loss, diagnostics = actor.reconstruction_loss(obs)
  assert loss is not None
  loss.backward()
  assert _has_gradient(actor.proprioceptive_encoder)
  assert not _has_gradient(actor.privileged_encoder)
  assert diagnostics["student_fraction"] == pytest.approx(0.25)
  assert -1.0 <= diagnostics["latent_cosine"] <= 1.0


def test_eval_and_export_are_student_only_and_keep_270_by_12_interface() -> None:
  obs = _observations()
  actor = _actor(obs)
  actor.eval()
  all_teacher = obs.clone()
  all_teacher["cts_role"] = torch.ones_like(all_teacher["cts_role"])
  all_student = obs.clone()
  all_student["cts_role"] = torch.zeros_like(all_student["cts_role"])

  teacher_labeled = actor(all_teacher)
  student_labeled = actor(all_student)
  exported = actor.as_onnx(False)(obs["actor"])
  assert torch.allclose(teacher_labeled, student_labeled)
  assert torch.allclose(student_labeled, exported)
  assert exported.shape == (8, 12)
  assert actor.as_onnx(False).input_size == 270

  actor.set_inference_encoder("teacher")
  teacher_output = actor(all_teacher)
  assert not torch.allclose(teacher_output, student_labeled)
  # Export ignores the diagnostic teacher selection.
  assert torch.allclose(exported, actor.as_onnx(False)(obs["actor"]))


def test_critic_conditions_on_detached_active_context() -> None:
  obs = _observations()
  actor = _actor(obs)
  critic = CTSCriticModel(
    obs,
    {
      "actor": ["actor", "critic", "cts_role"],
      "critic": ["critic", "actor", "cts_role"],
    },
    "critic",
    1,
    actor_model=actor,
    hidden_dims=(32, 16),
  )
  critic(obs).sum().backward()
  assert _has_gradient(critic.mlp)
  assert not _has_gradient(actor.privileged_encoder)
  assert not _has_gradient(actor.proprioceptive_encoder)


def test_cts_finishes_ppo_before_reconstruction_epochs(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  observations = _observations().reshape(2, 4)
  actor = _actor(observations.flatten(0, 1))
  algorithm = object.__new__(CTSPPO)
  algorithm._raw_actor = actor
  cast(Any, algorithm).storage = SimpleNamespace(
    observations=observations,
    returns=torch.randn(2, 4, 1),
  )
  algorithm.num_mini_batches = 2
  algorithm.num_reconstruction_epochs = 3
  algorithm.reconstruction_max_grad_norm = 10.0
  algorithm.is_multi_gpu = False
  algorithm.reconstruction_optimizer = torch.optim.Adam(
    actor.proprioceptive_encoder.parameters(), lr=1.0e-3
  )

  update_order: list[str] = []
  original_reconstruction = CTSActorModel.reconstruction_loss

  def fake_ppo_update(self: PPO) -> dict[str, float]:
    del self
    update_order.append("ppo")
    return {"value": 0.0, "surrogate": 0.0, "entropy": 0.0}

  def tracked_reconstruction(
    self: CTSActorModel, obs: TensorDict
  ) -> tuple[torch.Tensor | None, dict[str, float]]:
    update_order.append("reconstruction")
    return original_reconstruction(self, obs)

  monkeypatch.setattr(PPO, "update", fake_ppo_update)
  monkeypatch.setattr(CTSActorModel, "reconstruction_loss", tracked_reconstruction)
  losses = algorithm.update()

  assert update_order[0] == "ppo"
  assert update_order[1:] == ["reconstruction"] * 6
  assert losses["cts/student_fraction"] == pytest.approx(0.25)
