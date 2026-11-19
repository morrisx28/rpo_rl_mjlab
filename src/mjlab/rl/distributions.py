"""Mjlab policy distributions that are not provided by upstream rsl-rl."""

from __future__ import annotations

import math

import torch
from rsl_rl.modules.distribution import Distribution
from torch import nn
from torch.distributions import Beta, Normal


class _TailExpandedBetaMean(nn.Module):
  """Export-friendly mean transform for :class:`TailExpandedBetaDistribution`."""

  def __init__(
    self, center: float, inner_half_width: float, extension: float, power: int
  ) -> None:
    super().__init__()
    self.center = center
    self.inner_half_width = inner_half_width
    self.extension = extension
    self.power = power

  def forward(self, mlp_output: torch.Tensor) -> torch.Tensor:
    alpha_raw, beta_raw = torch.unbind(mlp_output, dim=-2)
    alpha = torch.nn.functional.softplus(alpha_raw) + 1.0
    beta = torch.nn.functional.softplus(beta_raw) + 1.0
    centered = 2.0 * alpha / (alpha + beta) - 1.0
    return (
      self.center
      + self.inner_half_width * centered
      + self.extension * (centered.pow(self.power))
    )


class TailExpandedBetaDistribution(Distribution):
  """Checkpoint-safe bounded Beta with extra action authority only near its tails.

  A linear support change from ``[-2, 2]`` to ``[-3, 3]`` multiplies every action from a
  resumed policy by 1.5. That invalidates a mature locomotion checkpoint before PPO can
  adapt. This bijective transform instead maps centered Beta coordinate ``z`` as::

      action = inner_half_width * z + extension * z**power

  With the default 2/3 ranges and power five, the derivative at the neutral action is the
  old ``[-2, 2]`` derivative, while ``z=+-1`` still reaches ``+-3``. Existing gait actions
  are nearly unchanged and PPO can deliberately move probability into the tails when a
  stair requires the additional joint offset. The exact inverse Jacobian is used for PPO
  log probabilities; KL remains the base-Beta KL because both policies use the same
  bijection.
  """

  def __init__(
    self,
    output_dim: int,
    action_range: tuple[float, float] = (-3.0, 3.0),
    inner_action_range: tuple[float, float] = (-2.0, 2.0),
    expansion_power: int = 5,
    concentration_multiplier: float = 1.0,
  ) -> None:
    super().__init__(output_dim)
    outer_low, outer_high = map(float, action_range)
    inner_low, inner_high = map(float, inner_action_range)
    if outer_low >= outer_high or inner_low >= inner_high:
      raise ValueError("Action ranges must satisfy low < high")
    outer_center = 0.5 * (outer_low + outer_high)
    inner_center = 0.5 * (inner_low + inner_high)
    if abs(outer_center - inner_center) > 1.0e-9:
      raise ValueError("Inner and outer action ranges must have the same center")
    outer_half_width = 0.5 * (outer_high - outer_low)
    inner_half_width = 0.5 * (inner_high - inner_low)
    if inner_half_width <= 0.0 or inner_half_width >= outer_half_width:
      raise ValueError("Inner action range must be strictly inside the outer range")
    if expansion_power < 3 or expansion_power % 2 == 0:
      raise ValueError("expansion_power must be an odd integer >= 3")

    self.action_range = (outer_low, outer_high)
    self.inner_action_range = (inner_low, inner_high)
    self.action_center = outer_center
    self.inner_half_width = inner_half_width
    self.extension = outer_half_width - inner_half_width
    self.expansion_power = expansion_power
    if not math.isfinite(concentration_multiplier) or concentration_multiplier < 1.0:
      raise ValueError("concentration_multiplier must be finite and >= 1")
    self.concentration_multiplier = float(concentration_multiplier)
    self._distribution: Beta | None = None
    self._alpha: torch.Tensor | None = None
    self._beta: torch.Tensor | None = None
    Beta.set_default_validate_args(False)

  def _transform(self, unit: torch.Tensor) -> torch.Tensor:
    centered = 2.0 * unit - 1.0
    return (
      self.action_center
      + self.inner_half_width * centered
      + self.extension * centered.pow(self.expansion_power)
    )

  def _inverse(self, outputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    outer_half_width = self.inner_half_width + self.extension
    target = (outputs - self.action_center).clamp(
      -outer_half_width + 1.0e-6, outer_half_width - 1.0e-6
    )
    centered = (target / outer_half_width).clamp(-1.0, 1.0)
    for _ in range(8):
      residual = (
        self.inner_half_width * centered
        + self.extension * centered.pow(self.expansion_power)
        - target
      )
      derivative = self.inner_half_width + (
        self.extension * self.expansion_power * centered.pow(self.expansion_power - 1)
      )
      centered = (centered - residual / derivative).clamp(-1.0, 1.0)
    unit = (0.5 * (centered + 1.0)).clamp(1.0e-6, 1.0 - 1.0e-6)
    jacobian = 2.0 * (
      self.inner_half_width
      + self.extension * self.expansion_power * centered.pow(self.expansion_power - 1)
    )
    return unit, jacobian

  def update(self, mlp_output: torch.Tensor) -> None:
    self._alpha, self._beta = self.concentrations(mlp_output)
    self._distribution = Beta(self._alpha, self._beta)

  def concentrations(self, mlp_output: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Effective sampling parameters shared by PPO and held-out KL probes."""
    return tuple(
      (torch.nn.functional.softplus(value) + 1.0) * self.concentration_multiplier
      for value in mlp_output.unbind(dim=-2)
    )

  def sample(self) -> torch.Tensor:
    assert self._distribution is not None
    return self._transform(self._distribution.sample())

  def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
    alpha_raw, beta_raw = torch.unbind(mlp_output, dim=-2)
    alpha = torch.nn.functional.softplus(alpha_raw) + 1.0
    beta = torch.nn.functional.softplus(beta_raw) + 1.0
    return self._transform(alpha / (alpha + beta))

  def as_deterministic_output_module(self) -> nn.Module:
    return _TailExpandedBetaMean(
      self.action_center,
      self.inner_half_width,
      self.extension,
      self.expansion_power,
    )

  @property
  def input_dim(self) -> list[int]:
    return [2, self.output_dim]

  @property
  def mean(self) -> torch.Tensor:
    assert self._alpha is not None and self._beta is not None
    return self._transform(self._alpha / (self._alpha + self._beta))

  @property
  def std(self) -> torch.Tensor:
    assert self._distribution is not None and self._alpha is not None
    assert self._beta is not None
    unit_mean = self._alpha / (self._alpha + self._beta)
    centered = 2.0 * unit_mean - 1.0
    derivative = 2.0 * (
      self.inner_half_width
      + self.extension * self.expansion_power * centered.pow(self.expansion_power - 1)
    )
    return self._distribution.stddev * derivative

  @property
  def entropy(self) -> torch.Tensor:
    assert self._distribution is not None
    # Deliberately keep the upstream Beta entropy convention so a resumed run retains its
    # previous entropy-regularization scale. PPO log probabilities still include the exact
    # transform Jacobian, and KL is exactly invariant under this shared bijection.
    return self._distribution.entropy().sum(dim=-1)

  @property
  def params(self) -> tuple[torch.Tensor, ...]:
    assert self._alpha is not None and self._beta is not None
    return self._alpha, self._beta

  def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
    assert self._distribution is not None
    unit, jacobian = self._inverse(outputs)
    return (self._distribution.log_prob(unit) - torch.log(jacobian)).sum(dim=-1)

  def kl_divergence(
    self,
    old_params: tuple[torch.Tensor, ...],
    new_params: tuple[torch.Tensor, ...],
  ) -> torch.Tensor:
    old_alpha, old_beta = old_params
    new_alpha, new_beta = new_params
    return torch.distributions.kl_divergence(
      Beta(old_alpha, old_beta), Beta(new_alpha, new_beta)
    ).sum(dim=-1)

  def init_mlp_weights(self, mlp: nn.Module) -> None:
    torch.nn.init.zeros_(mlp[-2].weight[self.output_dim :])  # type: ignore[index]
    torch.nn.init.zeros_(mlp[-2].bias[self.output_dim :])  # type: ignore[index]


class _TanhAffine(nn.Module):
  """Stateless deterministic output transform used by play and ONNX export."""

  def __init__(self, scale: float, bias: float) -> None:
    super().__init__()
    self.scale = scale
    self.bias = bias

  def forward(self, inputs: torch.Tensor) -> torch.Tensor:
    return self.bias + self.scale * torch.tanh(inputs)


class TanhGaussianDistribution(Distribution):
  """A Gaussian transformed to a finite interval with the exact log Jacobian."""

  def __init__(
    self,
    output_dim: int,
    init_std: float = 0.5,
    std_range: tuple[float, float] = (0.05, 1.0),
    action_range: tuple[float, float] = (-1.0, 1.0),
  ) -> None:
    super().__init__(output_dim)
    if init_std <= 0.0 or std_range[0] <= 0.0 or std_range[0] > std_range[1]:
      raise ValueError("Require positive init_std and 0 < std_min <= std_max")
    if action_range[0] >= action_range[1]:
      raise ValueError("action_range must satisfy low < high")
    self.action_low = float(action_range[0])
    self.action_high = float(action_range[1])
    self.action_scale = 0.5 * (self.action_high - self.action_low)
    self.action_bias = 0.5 * (self.action_high + self.action_low)
    self.log_std_param = nn.Parameter(
      torch.full((output_dim,), float(torch.log(torch.tensor(init_std))))
    )
    self.log_std_range = (
      float(torch.log(torch.tensor(std_range[0]))),
      float(torch.log(torch.tensor(std_range[1]))),
    )
    self._base: Normal | None = None
    self._base_mean: torch.Tensor | None = None
    self._std: torch.Tensor | None = None
    self._last_action: torch.Tensor | None = None
    Normal.set_default_validate_args(False)

  def update(self, mlp_output: torch.Tensor) -> None:
    self._base_mean = mlp_output
    log_std = self.log_std_param.clamp(*self.log_std_range)
    self._std = torch.exp(log_std).expand_as(mlp_output)
    self._base = Normal(self._base_mean, self._std)

  def sample(self) -> torch.Tensor:
    assert self._base is not None
    self._last_action = self.action_bias + self.action_scale * torch.tanh(
      self._base.sample()
    )
    return self._last_action

  def deterministic_output(self, mlp_output: torch.Tensor) -> torch.Tensor:
    return self.action_bias + self.action_scale * torch.tanh(mlp_output)

  def as_deterministic_output_module(self) -> nn.Module:
    return _TanhAffine(self.action_scale, self.action_bias)

  @property
  def input_dim(self) -> int:
    return self.output_dim

  @property
  def mean(self) -> torch.Tensor:
    assert self._base_mean is not None
    return self.deterministic_output(self._base_mean)

  @property
  def std(self) -> torch.Tensor:
    assert self._std is not None and self._base_mean is not None
    return (
      self.action_scale * (1.0 - torch.square(torch.tanh(self._base_mean))) * self._std
    )

  @property
  def entropy(self) -> torch.Tensor:
    if self._last_action is None:
      assert self._base is not None
      self._last_action = self.action_bias + self.action_scale * torch.tanh(
        self._base.sample()
      )
    return -self.log_prob(self._last_action)

  @property
  def params(self) -> tuple[torch.Tensor, ...]:
    assert self._base_mean is not None and self._std is not None
    return self._base_mean, self._std

  def log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
    assert self._base is not None
    normalized = ((outputs - self.action_bias) / self.action_scale).clamp(
      -1.0 + 1.0e-6, 1.0 - 1.0e-6
    )
    raw = torch.atanh(normalized)
    log_jacobian = math.log(self.action_scale) + torch.log1p(
      -torch.square(normalized) + 1.0e-6
    )
    return (self._base.log_prob(raw) - log_jacobian).sum(dim=-1)

  def kl_divergence(
    self,
    old_params: tuple[torch.Tensor, ...],
    new_params: tuple[torch.Tensor, ...],
  ) -> torch.Tensor:
    old_mean, old_std = old_params
    new_mean, new_std = new_params
    return torch.distributions.kl_divergence(
      Normal(old_mean, old_std), Normal(new_mean, new_std)
    ).sum(dim=-1)
