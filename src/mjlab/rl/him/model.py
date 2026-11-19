"""HIM actor model, expressed as an rsl-rl ``MLPModel`` subclass.

Ported from ``him_isaaclab/rsl_rl/rsl_rl/modules/him_actor_critic.py``, which was
written against rsl_rl 3.2's monolithic ``ActorCritic``. rsl-rl 5.x splits actor
and critic into separate models, which turns HIM into a small, local change: only
the *latent* fed to the policy MLP differs from a plain MLP model.

Two overrides do all the work:

* :meth:`HIMActorModel._get_latent_dim` -- the MLP consumes
  ``one_step_dim + 3 + latent_dim`` instead of the full observation width.
* :meth:`HIMActorModel.get_latent` -- normalize, reorder term-major history into
  time-major, run the estimator, and concatenate
  ``[newest one-step obs, estimated base lin vel, latent]``.

Everything else is inherited, and that inheritance is the point: the action
distribution lives in ``MLPModel`` (``self.distribution``), so HIM composes with
``BetaDistribution`` here. The 3.2 fork hardcoded a Gaussian with a scalar std
and raised on anything else.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any, Literal, cast

import torch
import torch.nn as nn
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import HiddenState
from tensordict import TensorDict

from mjlab.rl.him.estimator import VEL_DIM, HIMEstimator


def term_major_to_time_major(
  obs_flat: torch.Tensor, obs_term_dims: Sequence[int], history_length: int
) -> torch.Tensor:
  """Reorder a term-major flattened observation history into time-major.

  mjlab (like IsaacLab) concatenates observation terms **term-major**, flattening
  each term's history oldest->newest::

      [term0_t0 .. term0_t{H-1}, term1_t0 .. term1_t{H-1}, ...]

  See ``ObservationTermCfg.flatten_history_dim`` in
  ``mjlab/managers/observation_manager.py`` and ``CircularBuffer`` (index 0 is
  oldest, -1 is newest). HIM instead needs each timestep to hold the full
  one-step observation.

  Args:
    obs_flat: ``(N, sum(obs_term_dims) * history_length)`` term-major observation.
    obs_term_dims: Per-term single-step widths, in concatenation order.
    history_length: Number of stacked frames.

  Returns:
    ``(N, history_length, sum(obs_term_dims))``, ordered oldest->newest, so
    ``[:, -1, :]`` is the most recent observation.
  """
  num_envs = obs_flat.shape[0]
  chunks = []
  offset = 0
  for dim in obs_term_dims:
    # (N, H*d) term-major block -> (N, H, d)
    chunks.append(
      obs_flat[:, offset : offset + history_length * dim].reshape(
        num_envs, history_length, dim
      )
    )
    offset += history_length * dim
  # Join term features within each timestep.
  return torch.cat(chunks, dim=-1)


class HIMActorModel(MLPModel):
  """Actor whose MLP input is ``[newest obs, estimated base lin vel, latent]``.

  Args:
    obs: Observation TensorDict, used to resolve group widths.
    obs_groups: Mapping from observation set to observation group names.
    obs_set: Observation set for this model (``"actor"``).
    output_dim: Action dimension.
    obs_term_dims: Per-term single-step widths of the actor observation, in
      concatenation order. For BigRedDog-Plus this is ``(3, 3, 3, 12, 12, 12)``
      for ``[base_ang_vel, projected_gravity, command, joint_pos, joint_vel,
      actions]``.
    history_length: Number of stacked frames in the actor observation. Must
      satisfy ``actor_obs_dim == sum(obs_term_dims) * history_length``.
    estimator_target_base_lin_vel_start: Index of base linear velocity within the
      critic observation.
    estimator_target_next_obs_slices: ``(start, length)`` pairs selecting the next
      one-step observation out of the critic observation.
    estimator_target_next_actor_obs_slices: ``(start, length)`` pairs selecting
      proprioception from the noisy next actor frame. When present, these slices
      are concatenated with privileged base linear velocity to form the target.
    estimator_cfg: Extra keyword arguments forwarded to :class:`HIMEstimator`
      (``enc_hidden_dims``, ``num_prototype``, ``temperature``, ``learning_rate``,
      ``max_grad_norm``, ...).
    mlp_kwargs: Forwarded to ``MLPModel`` (``hidden_dims``, ``activation``,
      ``obs_normalization``, ``distribution_cfg``).

  .. note::
    The estimator's target vector is **not** the same term set as the policy
    observation. It is ``[base_ang_vel, gravity, joint_pos, joint_vel, actions,
    base_lin_vel]`` -- dropping ``command`` and appending ``base_lin_vel`` --
    matching upstream HIMLoco. It happens to also total 45 for BigRedDog-Plus
    because ``command`` and ``base_lin_vel`` are both 3-dim.
  """

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    obs_term_dims: Sequence[int],
    history_length: int,
    estimator_training_mode: Literal["hio", "ppo"] = "hio",
    estimator_target_base_lin_vel_start: int = 0,
    estimator_target_next_obs_slices: Sequence[tuple[int, int]] = (),
    estimator_target_next_actor_obs_slices: Sequence[tuple[int, int]] = (),
    estimator_target_privileged_obs_slices: Sequence[tuple[int, int]] = (),
    estimator_cfg: dict[str, Any] | None = None,
    **mlp_kwargs: Any,
  ) -> None:
    if not obs_term_dims:
      raise ValueError(
        "obs_term_dims is required: it is how the term-major observation history "
        "is un-interleaved into per-timestep observations."
      )
    # Plain (non-tensor, non-module) attributes may be set before
    # nn.Module.__init__; _get_latent_dim() is called from super().__init__() and
    # needs them.
    self._obs_term_dims = [int(d) for d in obs_term_dims]
    self._one_step_dim = sum(self._obs_term_dims)
    self._history_length = int(history_length)
    if estimator_training_mode not in ("hio", "ppo"):
      raise ValueError(f"Unknown estimator_training_mode: {estimator_training_mode}")
    self._estimator_training_mode: Literal["hio", "ppo"] = estimator_training_mode
    self._estimator_latent_dim = int(
      (estimator_cfg or {}).get("enc_hidden_dims", (128, 64, 16))[-1]
    )

    super().__init__(obs, obs_groups, obs_set, output_dim, **mlp_kwargs)

    expected = self._one_step_dim * self._history_length
    if self.obs_dim != expected:
      raise ValueError(
        f"Actor observation width is {self.obs_dim}, but obs_term_dims "
        f"{self._obs_term_dims} x history_length {self._history_length} implies "
        f"{expected}. Every actor term must be historized with the same "
        f"history_length; a non-historized extra term breaks the layout."
      )

    self.estimator = HIMEstimator(
      history_length=self._history_length,
      one_step_dim=self._one_step_dim,
      target_base_lin_vel_start=estimator_target_base_lin_vel_start,
      target_next_obs_slices=estimator_target_next_obs_slices,
      target_next_actor_obs_slices=estimator_target_next_actor_obs_slices,
      target_privileged_obs_slices=estimator_target_privileged_obs_slices,
      **(estimator_cfg or {}),
    )
    if self._estimator_training_mode == "ppo":
      # The paper's no-HIM baseline retains the source encoder and lets the
      # locomotion objective optimize it. The unused HIO teacher must not add
      # parameters to PPO's optimizer or receive accidental gradients.
      self.estimator.target.requires_grad_(False)
      self.estimator.proto.requires_grad_(False)

  # Properties.

  @property
  def one_step_dim(self) -> int:
    return self._one_step_dim

  @property
  def history_length(self) -> int:
    return self._history_length

  @property
  def obs_term_dims(self) -> list[int]:
    return list(self._obs_term_dims)

  @property
  def estimator_training_mode(self) -> Literal["hio", "ppo"]:
    return self._estimator_training_mode

  # Overrides.

  def _get_latent_dim(self) -> int:
    """The MLP sees one frame plus the estimator output, not the whole history."""
    return self._one_step_dim + VEL_DIM + self._estimator_latent_dim

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
  ) -> torch.Tensor:
    """Build ``[newest one-step obs, estimated base lin vel, latent]``."""
    del masks, hidden_state  # Feedforward model.
    history = self.get_actor_obs_history(obs, flatten=False)
    if self._estimator_training_mode == "ppo":
      vel, latent = self.estimator.encode(history.flatten(1))
    else:
      with torch.no_grad():
        # HIM uses an independent HIO optimizer; PPO must not change its encoder.
        vel, latent = self.estimator.encode(history.flatten(1))
    return torch.cat((history[:, -1, :], vel, latent), dim=-1)

  def as_jit(self) -> nn.Module:
    return _TorchHIMModel(self)

  def as_onnx(self, verbose: bool) -> nn.Module:
    return _OnnxHIMModel(self, verbose)

  # Helpers.

  def get_actor_obs_history(
    self, obs: TensorDict, flatten: bool = True
  ) -> torch.Tensor:
    """Normalized, time-major observation history.

    Args:
      obs: Observation TensorDict.
      flatten: If True return ``(N, H*one_step)``, else ``(N, H, one_step)``.
    """
    tensors = [cast(torch.Tensor, obs[group]) for group in self.obs_groups]
    return self.get_actor_obs_history_from_flat(
      torch.cat(tensors, dim=-1), flatten=flatten
    )

  def get_actor_obs_history_from_flat(
    self, flat_obs: torch.Tensor, flatten: bool = True
  ) -> torch.Tensor:
    """Normalize and unpack a flat actor observation into time-major history."""
    flat = self.obs_normalizer(flat_obs)
    history = term_major_to_time_major(flat, self._obs_term_dims, self._history_length)
    return history.flatten(1) if flatten else history


class _HIMExportMixin(nn.Module):
  """Shared forward for the JIT/ONNX export wrappers.

  The exported module takes the same flat, term-major observation vector the
  training environment produces, so the deployment contract (and the ONNX
  metadata describing it) is identical to a plain mjlab policy. Dropping the
  estimator here would export a silently broken policy, which is why
  ``MLPModel``'s default export wrappers cannot be reused.
  """

  def __init__(self, model: HIMActorModel) -> None:
    super().__init__()
    self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
    self.encoder = copy.deepcopy(model.estimator.encoder)
    self.mlp = copy.deepcopy(model.mlp)
    if model.distribution is not None:
      # Preserves e.g. Beta's affine map onto the action range.
      self.deterministic_output = model.distribution.as_deterministic_output_module()
    else:
      self.deterministic_output = nn.Identity()
    self.obs_term_dims = model.obs_term_dims
    self.history_length = model.history_length
    self.one_step_dim = model.one_step_dim
    self.latent_dim = model.estimator.latent_dim
    self.estimator_encoder_type = model.estimator.encoder_type
    self.input_size = model.obs_dim

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = self.obs_normalizer(x)
    history = term_major_to_time_major(x, self.obs_term_dims, self.history_length)
    parts = self.encoder(history.flatten(1))
    vel = parts[:, :VEL_DIM]
    latent = torch.nn.functional.normalize(parts[:, VEL_DIM:], dim=-1, p=2.0)
    out = self.mlp(torch.cat((history[:, -1, :], vel, latent), dim=-1))
    return self.deterministic_output(out)


class _TorchHIMModel(_HIMExportMixin):
  """TorchScript-exportable HIM policy."""

  @torch.jit.export
  def reset(self) -> None:
    pass


class _OnnxHIMModel(_HIMExportMixin):
  """ONNX-exportable HIM policy."""

  is_recurrent: bool = False

  def __init__(self, model: HIMActorModel, verbose: bool) -> None:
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
