"""Tests for the motor-strength randomization term.

The property that matters is that the multiplier reaches the *realized torque*. A term that
writes a field nobody reads is the specific failure mode this implementation exists to
avoid: the obvious alternative, scaling the effort limit, only changes behaviour when the
clamp binds, so on a leg whose effort limit sits just above its stiffness it looks
configured and does nothing. So these tests assert torque ratios, never that a buffer was
written.
"""

from __future__ import annotations

import pytest
import torch

from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.pd_actuator import IdealPdActuator


def _params(kp: float, kd: float, limit: float, scale: float, n: int = 2):
  def full(v: float) -> torch.Tensor:
    return torch.full((n, 1), v)

  return {
    "stiffness": full(kp),
    "damping": full(kd),
    "force_limit": full(limit),
    "force_scale": full(scale),
  }


def _cmd(pos_err: float, n: int = 2) -> ActuatorCmd:
  return ActuatorCmd(
    position_target=torch.full((n, 1), pos_err),
    velocity_target=torch.zeros(n, 1),
    effort_target=torch.zeros(n, 1),
    pos=torch.zeros(n, 1),
    vel=torch.zeros(n, 1),
  )


def test_force_scale_multiplies_realized_torque() -> None:
  """The whole point: the factor shows up in the output, proportionally."""
  cmd = _cmd(0.1)
  baseline = IdealPdActuator.control_law(
    _params(kp=40.0, kd=1.0, limit=1000.0, scale=1.0), cmd
  )
  for scale in (0.8, 1.2):
    scaled = IdealPdActuator.control_law(
      _params(kp=40.0, kd=1.0, limit=1000.0, scale=scale), cmd
    )
    torch.testing.assert_close(scaled, baseline * scale)


def test_unity_scale_is_exactly_the_old_behaviour() -> None:
  """Default 1.0, so an actuator with no strength randomization is unchanged."""
  cmd = _cmd(0.1)
  got = IdealPdActuator.control_law(
    _params(kp=40.0, kd=1.0, limit=1000.0, scale=1.0), cmd
  )
  torch.testing.assert_close(got, torch.full((2, 1), 4.0))


def test_scale_is_applied_before_the_clamp() -> None:
  """Order matters: scaling after the clamp could not weaken a saturated actuator.

  A weak motor must saturate at the *same* limit but take longer to get there, so the
  multiplier belongs inside the clamp, not outside it.
  """
  cmd = _cmd(10.0)  # 400 N.m demanded, far above the limit
  strong = IdealPdActuator.control_law(
    _params(kp=40.0, kd=1.0, limit=40.5, scale=1.2), cmd
  )
  weak = IdealPdActuator.control_law(
    _params(kp=40.0, kd=1.0, limit=40.5, scale=0.8), cmd
  )
  # Both clamp to the same ceiling, which is why scaling the *limit* instead would be a
  # near-no-op on this actuator -- the motivation for a separate parameter.
  torch.testing.assert_close(strong, torch.full((2, 1), 40.5))
  torch.testing.assert_close(weak, torch.full((2, 1), 40.5))

  # Below saturation the two differ by exactly the ratio.
  small = _cmd(0.1)
  ratio = IdealPdActuator.control_law(
    _params(kp=40.0, kd=1.0, limit=40.5, scale=0.8), small
  ) / IdealPdActuator.control_law(
    _params(kp=40.0, kd=1.0, limit=40.5, scale=1.2), small
  )
  torch.testing.assert_close(ratio, torch.full((2, 1), 0.8 / 1.2))


def test_param_names_include_force_scale() -> None:
  """``compute`` gathers params by name, so an omission here silently drops the factor."""
  assert "force_scale" in IdealPdActuator.param_names


def test_rejects_a_non_positive_multiplier() -> None:
  """A zero or negative factor would kill or invert the actuator, not weaken it."""
  from mjlab.envs.mdp.dr.actuator import motor_strength

  class _Env:
    num_envs = 2
    device = "cpu"
    scene: dict = {}

  for bad in ((0.0, 1.2), (-0.2, 1.2), (1.2, 0.8)):
    with pytest.raises(ValueError, match="strength_range"):
      motor_strength(_Env(), None, strength_range=bad)  # type: ignore[arg-type]
