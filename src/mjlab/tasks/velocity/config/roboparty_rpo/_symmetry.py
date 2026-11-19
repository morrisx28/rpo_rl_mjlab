"""Left-right mirror of the RPO observations and actions for rsl-rl's symmetry extension.

Follows legged_lab's humanoid symmetry (``amp/mdp/symmetry/g1.py``): left and right
joints trade places and every joint whose axis lies in the sagittal plane's normal
direction keeps its sign, while the others negate. On rpo_csl the thigh yaw and roll
axes ((-0.5, 0, -0.87) and (0.87, 0, -0.5)), the ankle roll axis (x) and the torso
yaw axis (z) have no y component, so a reflection through the sagittal plane flips
their rotation; thigh pitch, knee and ankle pitch rotate about y and only swap sides.
The joint limits and the default pose are mirror images under exactly this map, so it
holds for absolute angles and for ``q - default`` alike.

Body-frame polar vectors (linear velocity, gravity, key-body positions) and
world-frame forces negate y; angular velocity, an axial vector, negates x and z. The
command maps to ``(vx, -vy, -wz)``. Groups are mirrored term by term and, for
flattened histories, frame by frame (mjlab stores each term's frames oldest first).
The ``amp`` group, un-flattened ``[B, H, F]``, is mirrored per frame as well.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import torch
from tensordict import TensorDict

from mjlab.asset_zoo.robots.roboparty_rpo import RPO_JOINT_NAMES

Mirror = Callable[[torch.Tensor], torch.Tensor]


def _joint_mirror() -> tuple[tuple[int, ...], tuple[float, ...]]:
  index, sign = [], []
  flipped = ("thigh_yaw", "thigh_roll", "ankle_roll", "torso")
  for name in RPO_JOINT_NAMES:
    if name.startswith("left_"):
      partner = "right_" + name.removeprefix("left_")
    elif name.startswith("right_"):
      partner = "left_" + name.removeprefix("right_")
    else:
      partner = name
    index.append(RPO_JOINT_NAMES.index(partner))
    sign.append(-1.0 if any(key in name for key in flipped) else 1.0)
  return tuple(index), tuple(sign)


JOINT_MIRROR, JOINT_SIGN = _joint_mirror()


def mirror_joints(x: torch.Tensor) -> torch.Tensor:
  """Joint-ordered values: positions (absolute or relative), velocities, actions."""
  return x[..., list(JOINT_MIRROR)] * x.new_tensor(JOINT_SIGN)


def _scaled(sign: tuple[float, ...]) -> Mirror:
  def mirror(x: torch.Tensor) -> torch.Tensor:
    return x * x.new_tensor(sign)

  return mirror


def _swap_pairs(width: int, y_sign: bool) -> Mirror:
  """Swap consecutive left/right entries (each ``width`` wide), optionally negating y."""

  def mirror(x: torch.Tensor) -> torch.Tensor:
    pairs = x.unflatten(-1, (-1, 2, width)).flip(-2)
    if y_sign:
      pairs = pairs * x.new_tensor((1.0, -1.0, 1.0))
    return pairs.flatten(-3)

  return mirror


def _identity(x: torch.Tensor) -> torch.Tensor:
  return x


_TERM_MIRRORS: dict[str, Mirror] = {
  "base_lin_vel": _scaled((1.0, -1.0, 1.0)),
  "base_ang_vel": _scaled((-1.0, 1.0, -1.0)),
  "projected_gravity": _scaled((1.0, -1.0, 1.0)),
  "command": _scaled((1.0, -1.0, -1.0)),
  "joint_pos": mirror_joints,
  "joint_vel": mirror_joints,
  "joint_acc": mirror_joints,
  "joint_torques": mirror_joints,
  "actions": mirror_joints,
  # Two feet, left then right.
  "foot_contact": _swap_pairs(1, y_sign=False),
  "foot_air_time": _swap_pairs(1, y_sign=False),
  "foot_height": _swap_pairs(1, y_sign=False),
  "foot_contact_forces": _swap_pairs(3, y_sign=True),
  # Left/right ankle_roll, then left/right knee.
  "key_body_pos_b": _swap_pairs(3, y_sign=True),
  "command_x": _identity,
  "step_height": _identity,
  "gate": _identity,
}

Plan = list[tuple[int, int, Mirror]]
_PLANS: dict[int, dict[str, Plan]] = {}


def _group_plan(env: Any, group: str) -> Plan:
  """``(frame width, frames, mirror)`` per term of ``group``, in concatenation order."""
  manager = env.observation_manager
  plan = []
  for name, dims in zip(
    manager.active_terms[group], manager.group_obs_term_dim[group], strict=True
  ):
    if name not in _TERM_MIRRORS:
      raise KeyError(f"no mirror defined for observation term {group}/{name}")
    cfg = manager.get_term_cfg(group, name)
    history = max(int(cfg.history_length), 1)
    if cfg.flatten_history_dim:
      frame_width = int(torch.Size(dims).numel()) // history
    else:
      frame_width = int(dims[-1])
    plan.append((frame_width, history, _TERM_MIRRORS[name]))
  return plan


def _plans(env: Any) -> dict[str, Plan]:
  base = getattr(env, "unwrapped", env)
  plans = _PLANS.get(id(base))
  if plans is None:
    plans = {
      group: _group_plan(base, group) for group in base.observation_manager.active_terms
    }
    _PLANS[id(base)] = plans
  return plans


def mirror_group(x: torch.Tensor, plan: Plan) -> torch.Tensor:
  """Mirror one observation group, term by term and frame by frame.

  ``x`` is ``[B, sum(width * frames)]`` for a flattened (term-major) history or
  ``[B, frames, sum(width)]`` for an un-flattened one.
  """
  parts = []
  start = 0
  if x.ndim == 3:
    for width, _, mirror in plan:
      parts.append(mirror(x[..., start : start + width]))
      start += width
  else:
    for width, history, mirror in plan:
      term = x[..., start : start + width * history]
      parts.append(mirror(term.unflatten(-1, (history, width))).flatten(-2))
      start += width * history
  if start != x.shape[-1]:
    raise ValueError(f"observation is {x.shape[-1]} wide, its terms {start}")
  return torch.cat(parts, dim=-1)


def mirror_observations(env: Any, obs: TensorDict) -> TensorDict:
  plans = _plans(env)
  return TensorDict(
    {
      key: mirror_group(cast(torch.Tensor, value), plans[key])
      for key, value in obs.items()
    },
    batch_size=obs.batch_size,
    device=obs.device,
  )


def mirror_rpo_obs_actions(
  env: Any,
  obs: TensorDict | None = None,
  actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
  """rsl-rl ``data_augmentation_func``: originals first, then their mirrors."""
  out_obs = None
  if obs is not None:
    mirrored = mirror_observations(env, obs)
    out_obs = cast(TensorDict, torch.cat([obs, mirrored], dim=0))  # type: ignore[list-item]
  out_actions = None
  if actions is not None:
    out_actions = torch.cat([actions, mirror_joints(actions)], dim=0)
  return out_obs, out_actions
