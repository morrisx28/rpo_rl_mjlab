"""Concurrent teacher-student policy models.

This module implements the architecture from Wang et al., *CTS: Concurrent
Teacher-Student Reinforcement Learning for Legged Locomotion*. During training,
teacher environments encode the privileged state while student environments
encode deployable proprioceptive history. Both groups share the policy head.
Only the student branch is retained by the export wrappers.
"""

from __future__ import annotations

import copy
import weakref
from collections.abc import Sequence
from typing import Any, Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import MLP, HiddenState
from tensordict import TensorDict

from mjlab.rl.him.model import term_major_to_time_major


class CTSActorModel(MLPModel):
  """Shared CTS policy with privileged-teacher and history-student encoders."""

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    obs_term_dims: Sequence[int],
    history_length: int,
    latent_dim: int = 32,
    privileged_hidden_dims: Sequence[int] = (512, 256),
    proprio_hidden_dims: Sequence[int] = (512, 256),
    actor_obs_group: str = "actor",
    privileged_obs_group: str = "critic",
    role_obs_group: str = "cts_role",
    **mlp_kwargs: Any,
  ) -> None:
    if not obs_term_dims:
      raise ValueError("CTS requires per-term actor observation dimensions")
    if history_length < 1:
      raise ValueError("CTS history_length must be positive")
    if latent_dim < 1:
      raise ValueError("CTS latent_dim must be positive")
    if mlp_kwargs.get("obs_normalization", False):
      raise ValueError(
        "CTS does not support the combined-group MLP normalizer; normalize the "
        "actor and privileged observation groups before the model instead."
      )

    self._obs_term_dims = [int(dim) for dim in obs_term_dims]
    self._one_step_dim = sum(self._obs_term_dims)
    self._history_length = int(history_length)
    self._latent_dim = int(latent_dim)
    self.actor_obs_group = actor_obs_group
    self.privileged_obs_group = privileged_obs_group
    self.role_obs_group = role_obs_group
    self._inference_encoder: Literal["student", "teacher"] = "student"

    expected_history = self._one_step_dim * self._history_length
    if obs[actor_obs_group].shape[-1] != expected_history:
      raise ValueError(
        f"CTS actor group has width {obs[actor_obs_group].shape[-1]}, expected "
        f"{expected_history} from {self._one_step_dim} x {self._history_length}."
      )
    if obs[role_obs_group].shape[-1] != 1:
      raise ValueError("CTS role observation must have width one")
    self._privileged_dim = int(obs[privileged_obs_group].shape[-1])

    super().__init__(obs, obs_groups, obs_set, output_dim, **mlp_kwargs)

    self.privileged_encoder = MLP(
      self._privileged_dim,
      self._latent_dim,
      list(privileged_hidden_dims),
      "elu",
    )
    self.proprioceptive_encoder = MLP(
      expected_history,
      self._latent_dim,
      list(proprio_hidden_dims),
      "elu",
    )

  @property
  def one_step_dim(self) -> int:
    return self._one_step_dim

  @property
  def history_length(self) -> int:
    return self._history_length

  @property
  def latent_dim(self) -> int:
    return self._latent_dim

  @property
  def obs_term_dims(self) -> list[int]:
    return list(self._obs_term_dims)

  @property
  def student_input_dim(self) -> int:
    return self._one_step_dim * self._history_length

  def _get_latent_dim(self) -> int:
    return self._one_step_dim + self._latent_dim

  def actor_history(self, obs: TensorDict) -> torch.Tensor:
    """Return actor history in oldest-to-newest, time-major order."""
    flat = cast(torch.Tensor, obs[self.actor_obs_group])
    return term_major_to_time_major(flat, self._obs_term_dims, self._history_length)

  def teacher_mask(self, obs: TensorDict) -> torch.Tensor:
    return cast(torch.Tensor, obs[self.role_obs_group]) > 0.5

  def encode_teacher(self, privileged_obs: torch.Tensor) -> torch.Tensor:
    return F.normalize(self.privileged_encoder(privileged_obs), p=2.0, dim=-1)

  def encode_student(self, flat_history: torch.Tensor) -> torch.Tensor:
    return F.normalize(self.proprioceptive_encoder(flat_history), p=2.0, dim=-1)

  def encode_context(
    self,
    obs: TensorDict,
    *,
    force_student: bool = False,
    force_teacher: bool = False,
    detach_student: bool = True,
  ) -> torch.Tensor:
    """Encode the CTS context with paper-consistent gradient routing."""
    if force_student and force_teacher:
      raise ValueError("CTS context cannot force both teacher and student")
    history = self.actor_history(obs)
    student = self.encode_student(history.flatten(1))
    if force_student:
      return student
    teacher = self.encode_teacher(cast(torch.Tensor, obs[self.privileged_obs_group]))
    if force_teacher:
      return teacher
    if detach_student:
      student = student.detach()
    return torch.where(self.teacher_mask(obs), teacher, student)

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
  ) -> torch.Tensor:
    del masks, hidden_state
    history = self.actor_history(obs)
    # Evaluation and deployment must never consume simulator-only privilege.
    context = self.encode_context(
      obs,
      force_student=not self.training and self._inference_encoder == "student",
      force_teacher=not self.training and self._inference_encoder == "teacher",
    )
    return torch.cat((history[:, -1, :], context), dim=-1)

  def set_inference_encoder(self, encoder: Literal["student", "teacher"]) -> None:
    """Select the eval-only branch; deployment/export always remains student."""
    if encoder not in ("student", "teacher"):
      raise ValueError(f"Unknown CTS inference encoder: {encoder}")
    self._inference_encoder = encoder

  def reconstruction_loss(
    self, obs: TensorDict
  ) -> tuple[torch.Tensor | None, dict[str, float]]:
    """Match student contexts to detached teacher contexts on student samples."""
    student_mask = ~self.teacher_mask(obs).squeeze(-1)
    student_fraction = student_mask.float().mean().item()
    if not bool(student_mask.any()):
      return None, {"student_fraction": student_fraction}

    history = self.actor_history(obs)[student_mask].flatten(1)
    privileged = cast(torch.Tensor, obs[self.privileged_obs_group])[student_mask]
    student = self.encode_student(history)
    with torch.no_grad():
      teacher = self.encode_teacher(privileged)
    loss = F.mse_loss(student, teacher)
    cosine = F.cosine_similarity(student.detach(), teacher, dim=-1).mean().item()
    return loss, {
      "student_fraction": student_fraction,
      "latent_cosine": cosine,
    }

  def as_jit(self) -> nn.Module:
    return _TorchCTSStudent(self)

  def as_onnx(self, verbose: bool) -> nn.Module:
    return _OnnxCTSStudent(self, verbose)


class CTSCriticModel(MLPModel):
  """Shared privileged CTS value function conditioned on the active context."""

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    actor_model: CTSActorModel,
    privileged_obs_group: str = "critic",
    **mlp_kwargs: Any,
  ) -> None:
    self._privileged_dim = int(obs[privileged_obs_group].shape[-1])
    self._latent_dim = actor_model.latent_dim
    self.privileged_obs_group = privileged_obs_group
    super().__init__(obs, obs_groups, obs_set, output_dim, **mlp_kwargs)
    # Avoid registering a duplicate encoder copy in critic.state_dict/optimizer.
    self.__dict__["_actor_ref"] = weakref.ref(actor_model)

  @property
  def cts_actor(self) -> CTSActorModel:
    actor = self.__dict__["_actor_ref"]()
    if actor is None:
      raise RuntimeError("CTS actor was released before its critic")
    return actor

  def _get_latent_dim(self) -> int:
    return self._privileged_dim + self._latent_dim

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
  ) -> torch.Tensor:
    del masks, hidden_state
    state = cast(torch.Tensor, obs[self.privileged_obs_group])
    with torch.no_grad():
      context = self.cts_actor.encode_context(
        obs, force_student=not self.cts_actor.training
      )
    return torch.cat((state, context), dim=-1)


class _CTSStudentExport(nn.Module):
  """Deployable student-only policy used for JIT and ONNX export."""

  def __init__(self, model: CTSActorModel) -> None:
    super().__init__()
    self.proprioceptive_encoder = copy.deepcopy(model.proprioceptive_encoder)
    self.mlp = copy.deepcopy(model.mlp)
    if model.distribution is not None:
      self.deterministic_output = model.distribution.as_deterministic_output_module()
    else:
      self.deterministic_output = nn.Identity()
    self.obs_term_dims = model.obs_term_dims
    self.history_length = model.history_length
    self.input_size = model.student_input_dim

  def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
    history = term_major_to_time_major(
      actor_obs, self.obs_term_dims, self.history_length
    )
    context = F.normalize(
      self.proprioceptive_encoder(history.flatten(1)), p=2.0, dim=-1
    )
    output = self.mlp(torch.cat((history[:, -1, :], context), dim=-1))
    return self.deterministic_output(output)


class _TorchCTSStudent(_CTSStudentExport):
  @torch.jit.export
  def reset(self) -> None:
    pass


class _OnnxCTSStudent(_CTSStudentExport):
  is_recurrent: bool = False

  def __init__(self, model: CTSActorModel, verbose: bool) -> None:
    super().__init__(model)
    self.verbose = verbose

  def get_dummy_inputs(self) -> tuple[torch.Tensor]:
    return (torch.zeros(1, self.input_size),)

  @property
  def input_names(self) -> list[str]:
    return ["obs"]

  @property
  def output_names(self) -> list[str]:
    return ["actions"]
