"""MLP model that reads its stacked observation history frame by frame.

mjlab flattens observation history term-major (each term's frames are adjacent).
RPO's reference policy is trained on whole frames stacked oldest to newest, so this
model reorders the history into that time-major layout before the MLP, the same
conversion BigRedDog-Plus's HIM actor performs with
:func:`mjlab.rl.him.model.term_major_to_time_major`. The environment and the
exported policy keep mjlab's term-major observation contract; only the network
input is time-major.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import HiddenState
from tensordict import TensorDict

from mjlab.rl.him.model import term_major_to_time_major


class TimeMajorMLPModel(MLPModel):
  """``MLPModel`` whose input is ``[frame_t-H+1, ..., frame_t]``.

  Args:
    obs_term_dims: Single-step width of each observation term, in concatenation
      order. Every term must carry the same ``history_length``.
    history_length: Number of stacked frames.
    mlp_kwargs: Forwarded to ``MLPModel``.
  """

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    obs_term_dims: Sequence[int],
    history_length: int,
    **mlp_kwargs: Any,
  ) -> None:
    if not obs_term_dims:
      raise ValueError("obs_term_dims is required to un-interleave the history.")
    self._obs_term_dims = [int(d) for d in obs_term_dims]
    self._history_length = int(history_length)
    super().__init__(obs, obs_groups, obs_set, output_dim, **mlp_kwargs)
    expected = sum(self._obs_term_dims) * self._history_length
    if self.obs_dim != expected:
      raise ValueError(
        f"{obs_set} observation width is {self.obs_dim}, but obs_term_dims "
        f"{self._obs_term_dims} x history_length {self._history_length} implies "
        f"{expected}."
      )

  @property
  def obs_term_dims(self) -> list[int]:
    return list(self._obs_term_dims)

  @property
  def history_length(self) -> int:
    return self._history_length

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
  ) -> torch.Tensor:
    latent = super().get_latent(obs, masks, hidden_state)
    return self.to_time_major(latent)

  def to_time_major(self, flat_obs: torch.Tensor) -> torch.Tensor:
    """Reorder a flat term-major history into a flat time-major one."""
    history = term_major_to_time_major(
      flat_obs, self._obs_term_dims, self._history_length
    )
    return history.flatten(1)

  def as_jit(self) -> nn.Module:
    return _TorchTimeMajorMLPModel(self)

  def as_onnx(self, verbose: bool) -> nn.Module:
    return _OnnxTimeMajorMLPModel(self, verbose)


class _TimeMajorExportMixin(nn.Module):
  """Export forward: takes mjlab's flat term-major observation, like training."""

  def __init__(self, model: TimeMajorMLPModel) -> None:
    super().__init__()
    self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
    self.mlp = copy.deepcopy(model.mlp)
    if model.distribution is not None:
      self.deterministic_output = model.distribution.as_deterministic_output_module()
    else:
      self.deterministic_output = nn.Identity()
    self.obs_term_dims = model.obs_term_dims
    self.history_length = model.history_length
    self.input_size = model.obs_dim

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = self.obs_normalizer(x)
    chunks: list[torch.Tensor] = []
    offset = 0
    for dim in self.obs_term_dims:
      width = self.history_length * dim
      chunks.append(x[:, offset : offset + width].reshape(-1, self.history_length, dim))
      offset += width
    history = torch.cat(chunks, dim=-1).flatten(1)
    return self.deterministic_output(self.mlp(history))


class _TorchTimeMajorMLPModel(_TimeMajorExportMixin):
  """TorchScript-exportable policy."""

  @torch.jit.export
  def reset(self) -> None:
    pass


class _OnnxTimeMajorMLPModel(_TimeMajorExportMixin):
  """ONNX-exportable policy."""

  is_recurrent: bool = False

  def __init__(self, model: TimeMajorMLPModel, verbose: bool) -> None:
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
