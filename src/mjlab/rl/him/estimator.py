"""HIM observation-history encoder.

Ported from the HIM (Hybrid Internal Model) rsl_rl fork at
``/home/csl/him_isaaclab/rsl_rl/rsl_rl/modules/him_estimator.py``. Hyperparameters
are configurable, target contracts are validated eagerly, and the swapped
prediction loss performs the prototype inner product before its batch mean. The
reference implementation's all-element mean weakens that gradient by the number
of prototypes and caused BigRedDog Plus prototypes to collapse to rank one.

The estimator maps a flattened observation *history* to two things:

* ``vel`` (3): an estimate of the base linear velocity, supervised by the
  privileged critic observation of the *next* step.
* ``latent`` (16): an L2-normalized latent trained with a SwAV-style swapped
  prediction loss against a target network that sees the next one-step
  observation. This is the "internal model" half of HIM.

Both are consumed by the actor as extra inputs alongside the newest one-step
observation. The estimator owns its own optimizer: PPO's gradients never reach
it (see :meth:`mjlab.rl.him.model.HIMActorModel.get_latent`), so it is trained
purely by :meth:`HIMEstimator.update`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from rsl_rl.modules import MLP

VEL_DIM = 3
"""Width of the base-linear-velocity estimate produced by the encoder."""

HIMSourceEncoder = Literal["mlp", "gru"]
"""Deployable history encoder variants supported by :class:`HIMEstimator`."""


class GRUHistoryEncoder(nn.Module):
  """Encode a fixed observation history with a GRU and projection head.

  The public input remains the flattened ``(batch, history * one_step)`` tensor
  used by HIM storage and ONNX deployment. Internally, the tensor is restored to
  chronological order and the final GRU output summarizes the sequence. Hidden
  state is deliberately reset for every overlapping history window: this is the
  first, deployment-compatible recurrent ablation and does not add hidden-state
  inputs to the existing 270-dimensional policy interface.
  """

  def __init__(
    self,
    history_length: int,
    one_step_dim: int,
    output_dim: int,
    hidden_dim: int,
    num_layers: int,
    head_hidden_dims: Sequence[int],
    activation: str,
  ) -> None:
    super().__init__()
    self.history_length = history_length
    self.one_step_dim = one_step_dim
    self.gru = nn.GRU(
      input_size=one_step_dim,
      hidden_size=hidden_dim,
      num_layers=num_layers,
      batch_first=True,
    )
    self.head = MLP(hidden_dim, output_dim, list(head_hidden_dims), activation)

  def forward(self, obs_history: torch.Tensor) -> torch.Tensor:
    sequence = obs_history.reshape(-1, self.history_length, self.one_step_dim)
    outputs, _ = self.gru(sequence)
    return self.head(outputs[:, -1, :])


@torch.no_grad()
def sinkhorn(out: torch.Tensor, eps: float = 0.05, iters: int = 3) -> torch.Tensor:
  """Sinkhorn-Knopp normalization producing balanced soft cluster assignments.

  Args:
    out: Prototype scores of shape ``(batch, num_prototype)``.
    eps: Entropy regularization temperature.
    iters: Number of alternating row/column normalization sweeps.

  Returns:
    Assignment matrix of shape ``(batch, num_prototype)``.
  """
  scaled = out / eps
  scaled = scaled - scaled.max()
  q = torch.exp(scaled).T
  num_prototype, batch = q.shape[0], q.shape[1]
  tiny = torch.finfo(q.dtype).tiny
  q /= q.sum().clamp_min(tiny)
  for _ in range(iters):
    # Each prototype must carry total weight 1/K.
    q /= torch.sum(q, dim=1, keepdim=True).clamp_min(tiny)
    q /= num_prototype
    # Each sample must carry total weight 1/B.
    q /= torch.sum(q, dim=0, keepdim=True).clamp_min(tiny)
    q /= batch
  return (q * batch).T


def swapped_prediction_loss(
  q_s: torch.Tensor,
  q_t: torch.Tensor,
  log_p_s: torch.Tensor,
  log_p_t: torch.Tensor,
) -> torch.Tensor:
  """Return symmetric SwAV cross entropy, summed over prototypes per sample."""
  return -0.5 * ((q_s * log_p_t).sum(dim=-1) + (q_t * log_p_s).sum(dim=-1)).mean()


def _effective_rank(values: torch.Tensor) -> torch.Tensor:
  """Entropy effective rank from non-negative singular/eigen values."""
  probabilities = values.clamp_min(0.0)
  probabilities = probabilities / probabilities.sum().clamp_min(1.0e-12)
  entropy = -(probabilities * probabilities.clamp_min(1.0e-12).log()).sum()
  return entropy.exp()


def latent_decorrelation_loss(latent: torch.Tensor) -> torch.Tensor:
  """Penalize correlations between latent channels without fixing their scale."""
  if latent.shape[0] < 2:
    return latent.sum() * 0.0
  centered = latent - latent.mean(dim=0, keepdim=True)
  standardized = centered / centered.std(dim=0, unbiased=False).clamp_min(1.0e-4)
  correlation = standardized.T @ standardized / latent.shape[0]
  off_diagonal = (
    correlation.flatten()[:-1]
    .view(correlation.shape[0] - 1, correlation.shape[0] + 1)[:, 1:]
    .flatten()
  )
  return off_diagonal.square().mean()


def prototype_diversity_loss(prototypes: torch.Tensor) -> torch.Tensor:
  """Penalize cosine overlap between distinct unit-normalized prototypes."""
  normalized = F.normalize(prototypes, dim=-1)
  gram = normalized @ normalized.T
  off_diagonal = (
    gram.flatten()[:-1].view(gram.shape[0] - 1, gram.shape[0] + 1)[:, 1:].flatten()
  )
  return off_diagonal.square().mean()


class HIMEstimator(nn.Module):
  """Velocity + latent encoder over a flattened observation history.

  Args:
    history_length: Number of stacked one-step observations the encoder sees.
    one_step_dim: Width of a single-step observation.
    target_base_lin_vel_start: Index into the critic observation where the base
      linear velocity begins. The 3 values at ``[start:start+3]`` supervise the
      velocity head.
    target_next_obs_slices: ``(start, length)`` pairs selecting, from the critic
      observation, the "next one-step observation" the target network encodes.
      They must concatenate to exactly ``one_step_dim``. Note this is generally
      *not* the same term set as the policy observation -- see the note in
      :mod:`mjlab.rl.him.model`.
    target_next_actor_obs_slices: Optional slices selecting noisy proprioception
      from the next actor frame. They must total ``one_step_dim - 3``; privileged
      base linear velocity supplies the remaining three target values.
    target_privileged_obs_slices: Optional critic-only slices appended to the
      target encoder input. The source remains proprioception-only.
    enc_hidden_dims: Encoder hidden widths. The last entry is the latent width.
    encoder_type: ``"mlp"`` for the original flattened-history encoder or
      ``"gru"`` for a chronological fixed-window GRU encoder.
    gru_hidden_dim: GRU state width. Defaults to the first encoder hidden width.
    gru_num_layers: Number of stacked GRU layers.
    tar_hidden_dims: Target-network hidden widths.
    activation: Activation name understood by ``rsl_rl.modules.MLP``.
    learning_rate: Learning rate for the estimator's own optimizer.
    max_grad_norm: Gradient clipping for the estimator's own step.
    num_prototype: Number of SwAV prototypes.
    temperature: Softmax temperature for the swapped-prediction loss.
    velocity_loss_scale: Multiplier for supervised velocity regression.
    contrastive_loss_scale: Multiplier for swapped-prediction cross entropy.
    latent_decorrelation_loss_scale: Multiplier for the source/target latent
      channel decorrelation guard.
    prototype_diversity_loss_scale: Multiplier for prototype cosine diversity.
  """

  def __init__(
    self,
    history_length: int,
    one_step_dim: int,
    target_base_lin_vel_start: int,
    target_next_obs_slices: Sequence[tuple[int, int]],
    target_next_actor_obs_slices: Sequence[tuple[int, int]] = (),
    target_privileged_obs_slices: Sequence[tuple[int, int]] = (),
    enc_hidden_dims: Sequence[int] = (128, 64, 16),
    encoder_type: HIMSourceEncoder = "mlp",
    gru_hidden_dim: int | None = None,
    gru_num_layers: int = 1,
    tar_hidden_dims: Sequence[int] = (128, 64),
    activation: str = "elu",
    learning_rate: float = 1.0e-3,
    max_grad_norm: float = 10.0,
    num_prototype: int = 32,
    temperature: float = 3.0,
    velocity_loss_scale: float = 1.0,
    contrastive_loss_scale: float = 1.0,
    latent_decorrelation_loss_scale: float = 0.0,
    prototype_diversity_loss_scale: float = 0.0,
  ) -> None:
    super().__init__()

    if history_length < 1:
      raise ValueError(f"history_length must be >= 1, got {history_length}")
    if one_step_dim < 1:
      raise ValueError(f"one_step_dim must be >= 1, got {one_step_dim}")
    if encoder_type not in ("mlp", "gru"):
      raise ValueError(f"Unknown HIM source encoder: {encoder_type}")
    if len(enc_hidden_dims) < 1:
      raise ValueError("enc_hidden_dims must contain at least the latent width")
    if gru_hidden_dim is not None and gru_hidden_dim < 1:
      raise ValueError("gru_hidden_dim must be positive")
    if gru_num_layers < 1:
      raise ValueError("gru_num_layers must be at least 1")
    if not target_next_obs_slices:
      raise ValueError(
        "target_next_obs_slices is required: it tells the target network which "
        "slices of the critic observation form the next one-step observation."
      )

    target_dim = sum(length for _, length in target_next_obs_slices)
    if target_dim != one_step_dim:
      raise ValueError(
        f"target_next_obs_slices must concatenate to one_step_dim ({one_step_dim}), "
        f"got {target_dim} from {list(target_next_obs_slices)}."
      )

    actor_target_dim = sum(length for _, length in target_next_actor_obs_slices)
    if target_next_actor_obs_slices and actor_target_dim + VEL_DIM != one_step_dim:
      raise ValueError(
        "target_next_actor_obs_slices plus base linear velocity must concatenate "
        f"to one_step_dim ({one_step_dim}), got {actor_target_dim} + {VEL_DIM}."
      )
    if (
      velocity_loss_scale < 0.0
      or contrastive_loss_scale < 0.0
      or latent_decorrelation_loss_scale < 0.0
      or prototype_diversity_loss_scale < 0.0
    ):
      raise ValueError("HIM loss scales must be non-negative")

    self.history_length = history_length
    self.one_step_dim = one_step_dim
    self.latent_dim = int(enc_hidden_dims[-1])
    self.encoder_type = encoder_type
    self.max_grad_norm = max_grad_norm
    self.temperature = temperature
    self.velocity_loss_scale = velocity_loss_scale
    self.contrastive_loss_scale = contrastive_loss_scale
    self.latent_decorrelation_loss_scale = latent_decorrelation_loss_scale
    self.prototype_diversity_loss_scale = prototype_diversity_loss_scale
    self.target_base_lin_vel_start = int(target_base_lin_vel_start)
    self.target_next_obs_slices = [
      (int(start), int(length)) for start, length in target_next_obs_slices
    ]
    self.target_next_actor_obs_slices = [
      (int(start), int(length)) for start, length in target_next_actor_obs_slices
    ]
    self.target_privileged_obs_slices = [
      (int(start), int(length)) for start, length in target_privileged_obs_slices
    ]
    if any(
      start < 0 or length <= 0 for start, length in self.target_privileged_obs_slices
    ):
      raise ValueError(
        "target_privileged_obs_slices requires non-negative starts and positive lengths"
      )
    self.privileged_target_dim = sum(
      length for _, length in self.target_privileged_obs_slices
    )

    # Source encoder: full history -> (velocity, latent). Both variants expose the
    # same flattened input/output contract so training storage and export remain
    # backward compatible.
    if encoder_type == "mlp":
      self.encoder = MLP(
        history_length * one_step_dim,
        self.latent_dim + VEL_DIM,
        list(enc_hidden_dims[:-1]),
        activation,
      )
    else:
      recurrent_width = int(gru_hidden_dim or enc_hidden_dims[0])
      self.encoder = GRUHistoryEncoder(
        history_length=history_length,
        one_step_dim=one_step_dim,
        output_dim=self.latent_dim + VEL_DIM,
        hidden_dim=recurrent_width,
        num_layers=gru_num_layers,
        head_hidden_dims=enc_hidden_dims[1:-1],
        activation=activation,
      )
    # Target: next proprioceptive state plus optional privileged terrain -> latent.
    self.target = MLP(
      one_step_dim + self.privileged_target_dim,
      self.latent_dim,
      list(tar_hidden_dims),
      activation,
    )
    self.proto = nn.Embedding(num_prototype, self.latent_dim)

    self.learning_rate = learning_rate
    self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
    self._diagnostics: dict[str, float] = {}

    # Set by the algorithm when distributed training is enabled.
    self.is_multi_gpu = False
    self.gpu_world_size = 1

  @property
  def output_dim(self) -> int:
    """Total width the estimator contributes to the actor's latent."""
    return VEL_DIM + self.latent_dim

  @property
  def diagnostics(self) -> dict[str, float]:
    """Diagnostics from the latest non-empty estimator update."""
    return dict(self._diagnostics)

  def encode(self, obs_history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a flattened history into ``(velocity, normalized latent)``."""
    parts = self.encoder(obs_history)
    vel, latent = parts[..., :VEL_DIM], parts[..., VEL_DIM:]
    return vel, F.normalize(latent, dim=-1, p=2.0)

  def forward(self, obs_history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return self.encode(obs_history)

  def target_from_critic_obs(self, critic_obs: torch.Tensor) -> torch.Tensor:
    """Reassemble proprioception and optional terrain teacher information."""
    pieces = [
      critic_obs[:, start : start + length]
      for start, length in self.target_next_obs_slices
    ]
    pieces.extend(
      critic_obs[:, start : start + length]
      for start, length in self.target_privileged_obs_slices
    )
    return torch.cat(pieces, dim=-1)

  def base_lin_vel_from_critic_obs(self, critic_obs: torch.Tensor) -> torch.Tensor:
    """Slice the supervised base linear velocity out of a critic observation."""
    start = self.target_base_lin_vel_start
    return critic_obs[:, start : start + VEL_DIM]

  def target_from_successor_obs(
    self,
    next_critic_obs: torch.Tensor,
    next_actor_one_step_obs: torch.Tensor | None,
  ) -> torch.Tensor:
    """Build the HIO target from actor-compatible proprioception when available."""
    if not self.target_next_actor_obs_slices:
      return self.target_from_critic_obs(next_critic_obs)
    if next_actor_one_step_obs is None:
      raise ValueError(
        "next_actor_one_step_obs is required when "
        "target_next_actor_obs_slices is configured"
      )
    proprioception = torch.cat(
      [
        next_actor_one_step_obs[:, start : start + length]
        for start, length in self.target_next_actor_obs_slices
      ],
      dim=-1,
    )
    velocity = self.base_lin_vel_from_critic_obs(next_critic_obs)
    pieces = [proprioception, velocity]
    pieces.extend(
      next_critic_obs[:, start : start + length]
      for start, length in self.target_privileged_obs_slices
    )
    return torch.cat(pieces, dim=-1)

  def update(
    self,
    obs_history: torch.Tensor,
    next_critic_obs: torch.Tensor,
    next_actor_one_step_obs: torch.Tensor | None = None,
    lr: float | None = None,
  ) -> tuple[float, float]:
    """Take one estimator optimization step.

    Args:
      obs_history: Flattened, time-major observation history ``(batch, H*one_step)``.
      next_critic_obs: Critic observation of the *following* step ``(batch, critic_dim)``.
        Terminal transitions must already be filtered out by the caller, since a
        terminated env's post-step observation is its post-reset observation.
      next_actor_one_step_obs: Noisy actor-compatible observation at the following
        step, before history flattening. Used when actor target slices are configured.
      lr: If given, retarget the estimator's LR (used to track PPO's adaptive LR).

    Returns:
      ``(estimation_loss, swap_loss)`` as floats.
    """
    if lr is not None:
      self.learning_rate = lr
      for param_group in self.optimizer.param_groups:
        param_group["lr"] = lr

    if obs_history.shape[0] == 0:
      return self._empty_batch_step()

    vel = self.base_lin_vel_from_critic_obs(next_critic_obs).detach()
    next_obs = self.target_from_successor_obs(
      next_critic_obs.detach(),
      None if next_actor_one_step_obs is None else next_actor_one_step_obs.detach(),
    )

    parts = self.encoder(obs_history)
    pred_vel, z_s = parts[..., :VEL_DIM], parts[..., VEL_DIM:]
    z_s = F.normalize(z_s, dim=-1, p=2.0)
    z_t = F.normalize(self.target(next_obs), dim=-1, p=2.0)

    # Keep the prototypes on the unit sphere.
    with torch.no_grad():
      self.proto.weight.copy_(F.normalize(self.proto.weight.data, dim=-1, p=2.0))

    score_s = z_s @ self.proto.weight.T
    score_t = z_t @ self.proto.weight.T
    with torch.no_grad():
      q_s = sinkhorn(score_s)
      q_t = sinkhorn(score_t)
    log_p_s = F.log_softmax(score_s / self.temperature, dim=-1)
    log_p_t = F.log_softmax(score_t / self.temperature, dim=-1)

    swap_loss = swapped_prediction_loss(q_s, q_t, log_p_s, log_p_t)
    estimation_loss = F.mse_loss(pred_vel, vel)
    decorrelation_loss = 0.5 * (
      latent_decorrelation_loss(z_s) + latent_decorrelation_loss(z_t)
    )
    diversity_loss = prototype_diversity_loss(self.proto.weight)

    self.optimizer.zero_grad()
    total_loss = (
      self.velocity_loss_scale * estimation_loss
      + self.contrastive_loss_scale * swap_loss
      + self.latent_decorrelation_loss_scale * decorrelation_loss
      + self.prototype_diversity_loss_scale * diversity_loss
    )
    total_loss.backward()
    if self.is_multi_gpu:
      self.reduce_parameters()
    nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
    self.optimizer.step()

    self._update_diagnostics(
      z_s,
      q_s,
      estimation_loss,
      decorrelation_loss,
      diversity_loss,
    )

    return estimation_loss.item(), swap_loss.item()

  @torch.no_grad()
  def _update_diagnostics(
    self,
    source_latent: torch.Tensor,
    source_assignments: torch.Tensor,
    estimation_loss: torch.Tensor,
    decorrelation_loss: torch.Tensor,
    diversity_loss: torch.Tensor,
  ) -> None:
    prototypes = F.normalize(self.proto.weight, dim=-1)
    singular_values = torch.linalg.svdvals(prototypes)
    gram = prototypes @ prototypes.T
    off_diagonal = gram[~torch.eye(gram.shape[0], dtype=torch.bool, device=gram.device)]

    centered = source_latent - source_latent.mean(dim=0, keepdim=True)
    denominator = max(source_latent.shape[0] - 1, 1)
    covariance = centered.T @ centered / denominator
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0.0)
    latent_std = source_latent.std(dim=0, unbiased=False)
    hard_usage = source_assignments.argmax(dim=-1).unique().numel()
    assignment_entropy = (
      -(source_assignments * source_assignments.clamp_min(1.0e-12).log())
      .sum(dim=-1)
      .mean()
    )
    self._diagnostics = {
      "prototype_effective_rank": _effective_rank(singular_values).item(),
      "prototype_mean_abs_cosine": off_diagonal.abs().mean().item(),
      "prototype_max_abs_cosine": off_diagonal.abs().max().item(),
      "hard_assignment_usage": hard_usage / self.proto.num_embeddings,
      "assignment_entropy": assignment_entropy.item(),
      "latent_effective_rank": _effective_rank(eigenvalues).item(),
      "latent_std_min": latent_std.min().item(),
      "velocity_rmse": estimation_loss.sqrt().item(),
      "latent_decorrelation_loss": decorrelation_loss.item(),
      "prototype_diversity_loss": diversity_loss.item(),
      "learning_rate": self.learning_rate,
    }

  def _empty_batch_step(self) -> tuple[float, float]:
    """Handle a minibatch whose transitions were all terminal.

    Single GPU: nothing to learn from, skip. Distributed: this rank has no local
    data but others may, so it must still take part in the gradient all-reduce or
    the collectives desync and NCCL hangs. Zero local grads average into the
    other ranks' grads, keeping every rank bitwise in sync.
    """
    if not self.is_multi_gpu:
      return 0.0, 0.0
    losses = sum(p.sum() for p in self.parameters()) * 0.0
    self.optimizer.zero_grad()
    losses.backward()  # type: ignore[union-attr]
    self.reduce_parameters()
    nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
    self.optimizer.step()
    return 0.0, 0.0

  def reduce_parameters(self) -> None:
    """Average gradients across GPUs in place."""
    grads = [p.grad.view(-1) for p in self.parameters() if p.grad is not None]
    all_grads = torch.cat(grads)
    distributed = cast(Any, torch.distributed)
    distributed.all_reduce(all_grads, op=distributed.ReduceOp.SUM)
    all_grads /= self.gpu_world_size
    offset = 0
    for param in self.parameters():
      if param.grad is not None:
        numel = param.numel()
        param.grad.data.copy_(
          all_grads[offset : offset + numel].view_as(param.grad.data)
        )
        offset += numel
