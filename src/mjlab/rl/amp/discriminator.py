"""Conditional adversarial motion-prior discriminator."""

from __future__ import annotations

import torch
from torch import nn


class RunningMeanStd(nn.Module):
  """Numerically stable feature normalizer stored with the checkpoint."""

  def __init__(self, width: int, epsilon: float = 1.0e-4) -> None:
    super().__init__()
    self.mean: torch.Tensor
    self.var: torch.Tensor
    self.count: torch.Tensor
    self.register_buffer("mean", torch.zeros(width))
    self.register_buffer("var", torch.ones(width))
    self.register_buffer("count", torch.tensor(epsilon))

  @torch.no_grad()
  def update(self, values: torch.Tensor) -> None:
    values = values.reshape(-1, values.shape[-1])
    batch_mean = values.mean(dim=0)
    batch_var = values.var(dim=0, unbiased=False)
    batch_count = torch.tensor(values.shape[0], device=values.device)
    delta = batch_mean - self.mean
    total = self.count + batch_count
    new_mean = self.mean + delta * batch_count / total
    m_a = self.var * self.count
    m_b = batch_var * batch_count
    correction = torch.square(delta) * self.count * batch_count / total
    self.mean.copy_(new_mean)
    self.var.copy_((m_a + m_b + correction) / total)
    self.count.copy_(total)

  def forward(self, values: torch.Tensor) -> torch.Tensor:
    return torch.clamp((values - self.mean) / torch.sqrt(self.var + 1.0e-5), -5.0, 5.0)


class ConditionalAmpDiscriminator(nn.Module):
  """LSGAN discriminator over fixed-length, terrain-conditioned histories."""

  def __init__(
    self,
    feature_dim: int = 44,
    history_length: int = 4,
    hidden_dims: tuple[int, ...] = (512, 256),
    activation: str = "elu",
    center_slices: tuple[tuple[int, int], ...] = (),
    feature_indices: tuple[int, ...] | None = None,
  ) -> None:
    super().__init__()
    if not hidden_dims or any(width <= 0 for width in hidden_dims):
      raise ValueError("AMP hidden_dims must contain only positive widths")
    for start, stop in center_slices:
      if not 0 <= start < stop <= feature_dim:
        raise ValueError(
          f"center_slices entry ({start}, {stop}) is not a valid range within "
          f"feature_dim {feature_dim}"
        )
    activation_cls = {"elu": nn.ELU, "relu": nn.ReLU}.get(activation.lower())
    if activation_cls is None:
      raise ValueError(f"Unsupported AMP activation: {activation}")
    self.feature_dim = feature_dim
    if feature_indices is not None and (
      not feature_indices
      or len(set(feature_indices)) != len(feature_indices)
      or any(index < 0 or index >= feature_dim for index in feature_indices)
    ):
      raise ValueError("AMP feature_indices must be nonempty, unique and in range")
    self.feature_indices = feature_indices
    self.history_length = history_length
    self.center_slices = tuple(center_slices)
    self.hidden_dims = hidden_dims
    self.activation = activation.lower()
    selected_dim = feature_dim if feature_indices is None else len(feature_indices)
    dims = (selected_dim * history_length, *hidden_dims, 1)
    layers: list[nn.Module] = []
    for index, (input_dim, output_dim) in enumerate(
      zip(dims[:-1], dims[1:], strict=True)
    ):
      layers.append(nn.Linear(input_dim, output_dim))
      if index < len(dims) - 2:
        layers.append(activation_cls())
    self.network = nn.Sequential(*layers)
    self.normalizer = RunningMeanStd(selected_dim)

  def optimizer_parameter_groups(
    self,
    trunk_weight_decay: float,
    linear_weight_decay: float,
  ) -> list[dict[str, object]]:
    """Return RoboParty-compatible trunk/output optimizer groups."""
    output_layer = self.network[-1]
    assert isinstance(output_layer, nn.Linear)
    output_ids = {id(parameter) for parameter in output_layer.parameters()}
    trunk_parameters = [
      parameter for parameter in self.parameters() if id(parameter) not in output_ids
    ]
    return [
      {
        "name": "disc_trunk",
        "params": trunk_parameters,
        "weight_decay": trunk_weight_decay,
      },
      {
        "name": "disc_linear",
        "params": list(output_layer.parameters()),
        "weight_decay": linear_weight_decay,
      },
    ]

  def _center(self, histories: torch.Tensor) -> torch.Tensor:
    """Subtract each window's own mean over the configured absolute-pose blocks.

    Both the agent histories and the demo samples go through this one method, so the two
    classes cannot be transformed differently -- which is the whole point: a channel
    assembled differently for the two classes is a free separator, and that is what has
    defeated every previous attempt at making this prior work.

    Subtracting the mean is idempotent, so a caller that centers twice gets the same
    tensor; the gradient-penalty branch relies on that.
    """
    if not self.center_slices:
      return histories
    centered = histories.clone()
    for start, stop in self.center_slices:
      block = centered[..., start:stop]
      centered[..., start:stop] = block - block.mean(dim=1, keepdim=True)
    return centered

  def _prepare(self, histories: torch.Tensor) -> torch.Tensor:
    expected = (self.history_length, self.feature_dim)
    if histories.ndim != 3 or histories.shape[1:] != expected:
      raise ValueError(
        f"AMP histories must have shape [B, {expected}], got {histories.shape}"
      )
    centered = self._center(histories)
    if self.feature_indices is not None:
      centered = centered[..., self.feature_indices]
    return centered

  def _normalized_flat(self, histories: torch.Tensor) -> torch.Tensor:
    return self.normalizer(self._prepare(histories)).flatten(start_dim=1)

  @torch.no_grad()
  def update_normalizer(self, histories: torch.Tensor) -> None:
    """Fit statistics in the same feature space used by scoring and the loss."""
    self.normalizer.update(self._prepare(histories))

  def forward(self, histories: torch.Tensor) -> torch.Tensor:
    return self.network(self._normalized_flat(histories)).squeeze(-1)

  @torch.no_grad()
  def style_reward(self, histories: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    score = self(histories)
    reward = torch.clamp(1.0 - 0.25 * torch.square(score - 1.0), 0.0, 1.0)
    return reward, score

  def discriminator_loss(
    self,
    agent: torch.Tensor,
    demo: torch.Tensor,
    gradient_penalty_scale: float,
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    agent_score = self(agent)
    demo_score = self(demo)
    agent_loss = 0.5 * torch.square(agent_score + 1.0).mean()
    demo_loss = 0.5 * torch.square(demo_score - 1.0).mean()

    # Different kinematic channels use different physical units. Apply the
    # gradient penalty in normalized space so low-variance channels do not make
    # the penalty explode merely because their raw standard deviation is small.
    demo_for_grad = (
      self.normalizer(self._prepare(demo)).detach().clone().requires_grad_(True)
    )
    grad_score = self.network(demo_for_grad.flatten(start_dim=1)).squeeze(-1)
    gradient = torch.autograd.grad(
      grad_score,
      demo_for_grad,
      grad_outputs=torch.ones_like(grad_score),
      create_graph=True,
      only_inputs=True,
    )[0]
    gradient_penalty = torch.square(gradient.flatten(start_dim=1).norm(dim=1)).mean()
    loss = agent_loss + demo_loss + gradient_penalty_scale * gradient_penalty
    return loss, {
      "disc_agent_score": agent_score.mean().detach(),
      "disc_demo_score": demo_score.mean().detach(),
      "disc_gradient_penalty": gradient_penalty.detach(),
    }
