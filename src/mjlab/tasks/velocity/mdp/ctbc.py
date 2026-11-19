"""Contact-triggered blind climbing (CTBC) for wheeled bipedal robots.

Ports the control architecture of

  Li, Wang, Li, Han, Chu, Ye, Xie and Liao, *CTBC: Contact-Triggered Blind
  Climbing for Wheeled Bipedal Robots with Instruction Learning and
  Reinforcement Learning*, arXiv:2509.02986, 2025.
  https://arxiv.org/abs/2509.02986

Three pieces, all driven by one gait state machine:

1. A trigger that fires when a wheel carries a near-horizontal contact above a
   force threshold for several consecutive control frames -- i.e. the wheel is
   being blocked by an obstacle rather than rolling over it. The paper
   thresholds the horizontal force alone; see :meth:`_riser_contact_force` for
   why that does not transfer to this robot.
2. A feedforward leg-lifting trajectory injected on trigger, blended into the
   policy action and annealed to zero over training so the deployed policy runs
   unassisted.
3. Reward terms gated on that trigger, so the leg-lifting shaping only applies
   while climbing and flat ground stays pure rolling.

The state machine lives in the action term because ``ActionManager`` is the only
manager offering a once-per-policy-step, pre-physics hook, and the only one that
does *not* deep-copy its config -- every other manager would silently read a
frozen copy if the state were passed through ``params``. Consumers reach it by
name through :func:`get_gait_term`.

This module must not be named ``actions``: ``mjlab.tasks.velocity.mdp`` star-
imports ``mjlab.envs.mdp``, which binds that submodule name already.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor
from mjlab.utils.lab_api.math import quat_apply

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

# The gait state machine is owned by the action term registered under this name.
# It must stay "joint_pos": ``mjlab.rl.exporter_utils`` asserts that the term so
# named is a ``JointPositionAction``, and the ONNX export swallows the failure
# into a warning, so a rename would silently ship metadata-less policies.
DEFAULT_ACTION_NAME = "joint_pos"


##
# Action term: the gait state machine and the feedforward injector.
##


@dataclass(kw_only=True)
class ContactTriggeredGaitActionCfg(JointPositionActionCfg):
  """Joint position action with a contact-triggered feedforward lift.

  Behaves exactly like :class:`JointPositionActionCfg` when
  ``k_ff_anneal_steps`` is 0, which is also how it must be configured for play
  and deployment.
  """

  sensor_name: str = "feet_riser_contact"
  """Contact sensor for the feet. Must keep contacts unreduced (``reduce`` of
  ``"maxforce"`` or ``"none"``) and expose ``force``, ``normal`` and ``found``
  in the global frame: the trigger reads each contact's normal separately, so a
  ``"netforce"`` sensor -- which collapses them into one world-frame sum -- does
  not carry the signal."""

  swing_joint_names: tuple[tuple[str, str], ...] = (
    ("thigh_l_joint", "calf_l_joint"),
    ("thigh_r_joint", "calf_r_joint"),
  )
  """(hip-pitch, knee-pitch) joint pair per foot, ordered to match the contact
  sensor's primaries."""

  force_threshold: float = 20.0
  """tau: force on a near-horizontal contact, in newtons, above which a foot
  counts as blocked.

  Far less critical than in the paper's formulation, because the normal filter
  below already separates the two cases categorically; tau only skips grazing
  contacts."""

  horizontal_normal_max: float = 0.5
  """A contact counts as a riser if ``|n_z|`` is below this, i.e. its normal is
  within 30 degrees of horizontal.

  A wheel of radius R meeting a step of height h touches its edge with a normal
  of ``|n_z| = h/R`` at the moment of contact, so this admits steps up to half
  the wheel radius at first touch and more as the wheel rides up."""

  stable_frames: int = 3
  """Consecutive control frames above ``force_threshold`` required to arm the
  trigger. Suppresses the contact chatter of a rigid-body simulator."""

  swing_period_s: float = 0.6
  """T: duration of one feedforward lift."""

  amplitude_rad: float = 0.15
  """A of ``A*(1 - cos(2*pi*t/T))`` on the hip-pitch joint, in radians, so the
  peak deflection is 2A.

  For Pineapple V3, a peak of 0.30 rad on the thigh (with ``calf_ratio`` -2.0)
  raises the wheel center by 0.10 m from the default pose, matching the lift
  height the paper's trajectory was designed for."""

  calf_ratio: float = -2.0
  """Knee-pitch amplitude as a multiple of ``amplitude_rad``. The paper's 1:2
  ratio; the sign must be opposite or the leg extends instead of folding."""

  amplitude_signs: tuple[float, ...] | None = None
  """Per-foot multiplier on the lift amplitude, in ``swing_joint_names`` order.

  ``None``, the default, means all +1 and reproduces the paper's trajectory.

  Needed for robots whose legs are mirrored front to rear. ``lift`` is
  ``A*(1 - cos)``, so it is never negative, and one scalar amplitude therefore
  deflects every foot's pitch chain the same way -- which only lifts every foot
  if every leg is bent the same way. BigRedDog Plus has all four pitch joints on
  ``axis="0 1 0"`` but a default pose of (thigh, calf) = (+0.6, -1.0) front and
  (-0.6, +1.0) rear, so a uniform amplitude folds the front legs and *extends*
  the rear ones into the ground. With equal 0.21 m links the mirror is exact --
  ``dz/dlift`` is +0.200 front and -0.200 rear -- so ``(1, 1, -1, -1)`` is the
  whole correction."""

  stance_mirror_ratio: float = 0.0
  """Feedforward amplitude on the non-swinging feet, as a multiple of the
  swinging foot's.

  0.0 injects on the swing leg alone, which is the paper's trajectory. -1.0
  mirrors it: the swing leg folds while the stance leg extends, so the lift and
  the push happen together instead of the body height being left to the policy
  to supply. The mirror is not symmetric in Cartesian space -- the extending
  direction runs toward the singularity, so an equal joint deflection pushes the
  stance wheel down less than it lifts the swing wheel."""

  k_fb: float = 1.0
  """Weight on the policy action in the composite."""

  k_ff_initial: float = 1.0
  """k0: feedforward weight before annealing starts."""

  k_ff_constant: float | None = None
  """Optional non-annealed feedforward weight.

  ``None`` preserves the instruction-learning schedule below.  A finite value
  makes the contact-triggered lift a permanent part of the controller.  This is
  useful when a deliberately small policy residual scale cannot represent the
  required obstacle-clearance pose on its own.  Unlike an enormous hold time,
  the behavior is explicit and does not silently change after long deployment.
  """

  k_ff_hold_steps: int = 0
  """Steps to hold k_ff at k0 before decay begins, in ``common_step_counter``
  units. Set to 0 for the paper's schedule, which decays from step 0."""

  k_ff_anneal_steps: int = 0
  """Steps over which k_ff decays linearly to zero, in ``common_step_counter``
  units. 0 disables the feedforward entirely (k_ff == 0), which is the required
  setting for play and export."""

  gate_hold_s: float = 0.3
  """How long the reward gate stays open after the last stable contact.

  Without hysteresis the gated reward terms switch on and off at the control
  rate as contact chatters, which is very hard on the value function."""

  allow_retrigger_during_swing: bool = False
  """Whether a new trigger can preempt an in-progress swing."""

  gated_sub_terrains: tuple[str, ...] | None = None
  """Sub-terrain columns on which the trigger may fire, by name. ``None``, the
  default, allows every column.

  Requires a curriculum-mode terrain generator, where each sub-terrain owns one
  column and an environment keeps its column for the whole run. This is
  privileged information -- but it reaches only the reward gate, the critic's
  ``ctbc_gait_state``, and a feedforward that has annealed to zero long before
  deployment, so nothing the actor reads at run time depends on it."""

  def build(self, env: ManagerBasedRlEnv) -> ContactTriggeredGaitAction:
    return ContactTriggeredGaitAction(self, env)


def _sub_terrain_mask(env: ManagerBasedRlEnv, names: tuple[str, ...]) -> torch.Tensor:
  """[B] True where the environment's terrain column is one of ``names``."""
  terrain = env.scene.terrain
  generator = None if terrain is None else terrain.cfg.terrain_generator
  if terrain is None or generator is None:
    raise ValueError("gated_sub_terrains requires a generated terrain.")
  if not generator.curriculum:
    raise ValueError(
      "gated_sub_terrains requires a curriculum terrain generator: only there "
      "does each sub-terrain own exactly one column."
    )
  all_names = list(generator.sub_terrains)
  unknown = sorted(set(names) - set(all_names))
  if unknown:
    raise ValueError(
      f"gated_sub_terrains names {unknown} are not sub-terrains of the terrain "
      f"generator, which has {all_names}."
    )
  types = terrain.terrain_types
  columns = torch.tensor(
    [all_names.index(name) for name in names], device=types.device, dtype=types.dtype
  )
  return torch.isin(types, columns)


class ContactTriggeredGaitAction(JointPositionAction):
  """Joint position action that owns the CTBC gait state machine.

  All state is latched once per policy step in :meth:`process_actions`, before
  any physics has run, and read unchanged by the reward and observation terms
  later in the same step. That ordering is deliberate: the state machine
  declares which leg *should* be swinging this step, physics runs, and
  :func:`ctbc_feet_contact_number` then scores whether it actually was.
  """

  def __init__(
    self, cfg: ContactTriggeredGaitActionCfg, env: ManagerBasedRlEnv
  ) -> None:
    super().__init__(cfg=cfg, env=env)

    if cfg.stable_frames < 1:
      raise ValueError(f"stable_frames must be >= 1, got {cfg.stable_frames}")
    if cfg.swing_period_s <= 0.0:
      raise ValueError(f"swing_period_s must be > 0, got {cfg.swing_period_s}")
    if cfg.k_ff_constant is not None and (
      not math.isfinite(cfg.k_ff_constant) or cfg.k_ff_constant < 0.0
    ):
      raise ValueError("k_ff_constant must be finite and non-negative when provided")

    # Narrowed view of ``self.cfg``; the inherited attribute cannot be narrowed.
    self._cfg = cfg
    self._sensor: ContactSensor = env.scene[cfg.sensor_name]
    self._num_feet = len(cfg.swing_joint_names)
    self._step_dt = env.step_dt

    # Column indices of each foot's (hip-pitch, knee-pitch) pair.
    swing_cols = []
    for pair in cfg.swing_joint_names:
      if len(pair) != 2:
        raise ValueError(
          f"swing_joint_names entries must be (hip_pitch, knee_pitch) pairs, got {pair}"
        )
      swing_cols.append([self._target_names.index(name) for name in pair])
    self._swing_cols = torch.tensor(swing_cols, device=self.device, dtype=torch.long)

    # [1, F] so it broadcasts over the batch in ``_update_gait_state``.
    if cfg.amplitude_signs is None:
      self._amplitude_signs = torch.ones(1, self._num_feet, device=self.device)
    else:
      if len(cfg.amplitude_signs) != self._num_feet:
        raise ValueError(
          f"amplitude_signs has {len(cfg.amplitude_signs)} entries but "
          f"swing_joint_names describes {self._num_feet} feet."
        )
      self._amplitude_signs = torch.tensor(
        cfg.amplitude_signs, device=self.device, dtype=torch.float
      ).unsqueeze(0)

    B = self.num_envs
    # Zeroed on reset: arming always takes ``stable_frames`` genuine frames.
    self._force_window = torch.zeros(
      B, self._num_feet, cfg.stable_frames, device=self.device
    )
    self._swing_leg = torch.full((B,), -1, device=self.device, dtype=torch.long)
    self._swing_time = torch.zeros(B, device=self.device)
    self._gate_timer = torch.zeros(B, device=self.device)
    self._stance_mask = torch.ones(B, self._num_feet, device=self.device)
    self._ff_delta = torch.zeros(B, self.action_dim, device=self.device)
    self._policy_action = torch.zeros(B, self.action_dim, device=self.device)
    self._k_ff = 0.0

    # [B] envs whose column may trigger, or None for all. Fixed at import.
    self._terrain_mask: torch.Tensor | None = None
    if cfg.gated_sub_terrains is not None:
      self._terrain_mask = _sub_terrain_mask(env, cfg.gated_sub_terrains)

  # Read-only state, latched once per policy step.

  @property
  def swing_leg(self) -> torch.Tensor:
    """[B] index of the swinging foot, -1 when none."""
    return self._swing_leg

  @property
  def swing_phase(self) -> torch.Tensor:
    """[B] seconds into the current swing, 0 when idle."""
    return self._swing_time

  @property
  def stance_mask(self) -> torch.Tensor:
    """[B, F] 1.0 where the foot is expected to be on the ground."""
    return self._stance_mask

  @property
  def obstacle_contact(self) -> torch.Tensor:
    """[B] bool: a foot is (or recently was) blocked."""
    return self._gate_timer > 0.0

  @property
  def trigger_force(self) -> torch.Tensor:
    """[B, F] the force this step's trigger compared against the threshold."""
    return self._force_window[:, :, 0]

  @property
  def feedforward_joint_pos(self) -> torch.Tensor:
    """[B, A] absolute joint targets of the feedforward pose."""
    return self._offset + self._ff_delta

  @property
  def policy_action(self) -> torch.Tensor:
    """[B, A] this step's network output, before the feedforward blend."""
    return self._policy_action

  @property
  def k_ff(self) -> float:
    """Current feedforward weight."""
    return self._k_ff

  @property
  def num_feet(self) -> int:
    return self._num_feet

  @property
  def swing_period_s(self) -> float:
    """T: duration of one feedforward lift."""
    return self._cfg.swing_period_s

  def compute_k_ff(self) -> float:
    """Feedforward weight for the current training progress.

    Uses ``common_step_counter`` because no per-iteration hook reaches the env
    and the curriculum manager only runs at episode boundaries; that counter is
    persisted across checkpoints, so the schedule survives ``--agent.resume``.
    """
    if self._cfg.k_ff_constant is not None:
      return self._cfg.k_ff_constant
    if self._cfg.k_ff_anneal_steps <= 0:
      return 0.0
    step = float(self._env.common_step_counter)
    decayed = (step - self._cfg.k_ff_hold_steps) / self._cfg.k_ff_anneal_steps
    return self._cfg.k_ff_initial * min(max(1.0 - decayed, 0.0), 1.0)

  def _riser_contact_force(self) -> torch.Tensor:
    """[B, F] force on the strongest near-horizontal contact of each foot.

    A wheel rolling on flat ground has one contact and its normal is vertical,
    whatever horizontal force the legs happen to be pushing through it. Only a
    vertical face produces a horizontal normal, and the policy cannot
    manufacture one. Thresholding the horizontal *force* instead -- the paper's
    formulation -- cannot separate the two cases: the friction cone covers the
    force a real riser produces, so the gate becomes farmable on flat ground.
    """
    data = self._sensor.data
    force, normal, found = data.force, data.normal, data.found
    assert force is not None and normal is not None and found is not None, (
      f"Sensor '{self._cfg.sensor_name}' must include 'force', 'normal' and "
      f"'found' in its fields."
    )
    b, n = found.shape
    assert n % self._num_feet == 0, (
      f"Sensor '{self._cfg.sensor_name}' has {n} contact slots, not a multiple "
      f"of the {self._num_feet} feet swing_joint_names describes."
    )
    slots = n // self._num_feet  # primary-major, so foot f owns f*slots..(f+1)*slots
    shape = (b, self._num_feet, slots)
    is_riser = found.view(shape).bool() & (
      normal.view(*shape, 3)[..., 2].abs() < self._cfg.horizontal_normal_max
    )
    magnitude = torch.linalg.vector_norm(force.view(*shape, 3), dim=-1)
    return magnitude.where(is_riser, torch.zeros_like(magnitude)).amax(dim=2)

  def _update_gait_state(self) -> None:
    cfg = self._cfg
    f_riser = self._riser_contact_force()

    self._force_window = torch.roll(self._force_window, shifts=1, dims=2)
    self._force_window[:, :, 0] = f_riser
    stable = (self._force_window > cfg.force_threshold).all(dim=2)  # [B, F]
    if self._terrain_mask is not None:
      # Masked here, not at the gate, so a suppressed column gets no swing either.
      stable = stable & self._terrain_mask.unsqueeze(1)

    # Reward gate, with hysteresis so the gated terms don't chatter.
    blocked = stable.any(dim=1)
    self._gate_timer = torch.where(
      blocked,
      torch.full_like(self._gate_timer, cfg.gate_hold_s),
      (self._gate_timer - self._step_dt).clamp(min=0.0),
    )

    # Advance and expire an in-progress swing before considering a new trigger.
    active_before = self._swing_leg >= 0
    self._swing_time = self._swing_time + active_before.float() * self._step_dt

    expired = active_before & (self._swing_time >= cfg.swing_period_s)
    self._swing_leg = torch.where(expired, -1, self._swing_leg)
    self._swing_time = torch.where(
      expired, torch.zeros_like(self._swing_time), self._swing_time
    )

    # Lift the stably-blocked foot pushing back hardest: the paper's two rules.
    candidate_force = torch.where(stable, f_riser, torch.full_like(f_riser, -math.inf))
    lead = candidate_force.argmax(dim=1)
    can_trigger = stable.any(dim=1)
    if not cfg.allow_retrigger_during_swing:
      can_trigger = can_trigger & (self._swing_leg < 0)
    self._swing_leg = torch.where(can_trigger, lead, self._swing_leg)
    self._swing_time = torch.where(
      can_trigger, torch.zeros_like(self._swing_time), self._swing_time
    )

    active = self._swing_leg >= 0
    foot_index = torch.arange(self._num_feet, device=self.device)
    is_swing_foot = active.unsqueeze(1) & (self._swing_leg.unsqueeze(1) == foot_index)
    self._stance_mask = (~is_swing_foot).float()

    # Feedforward pose at the current phase, so a fresh trigger starts at zero.
    phase = 2.0 * math.pi * self._swing_time / cfg.swing_period_s
    lift = cfg.amplitude_rad * (1.0 - torch.cos(phase)) * active.float()  # [B]
    sign = torch.where(
      is_swing_foot,
      torch.ones_like(self._stance_mask),
      torch.full_like(self._stance_mask, cfg.stance_mirror_ratio),
    )
    # ``_amplitude_signs`` orients the fold per leg; see the cfg field.
    per_foot = lift.unsqueeze(1) * sign * self._amplitude_signs  # [B, F]
    self._ff_delta.zero_()
    self._ff_delta[:, self._swing_cols[:, 0]] = per_foot
    self._ff_delta[:, self._swing_cols[:, 1]] = cfg.calf_ratio * per_foot

  def process_actions(self, actions: torch.Tensor) -> None:
    self._policy_action[:] = actions
    self._update_gait_state()
    self._k_ff = self.compute_k_ff()
    # ``_raw_actions`` carries the blend; ``action_manager.action`` stays raw.
    composite = self._cfg.k_fb * actions + self._k_ff * (self._ff_delta / self._scale)
    super().process_actions(composite)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)
    self._force_window[env_ids] = 0.0
    self._swing_leg[env_ids] = -1
    self._swing_time[env_ids] = 0.0
    self._gate_timer[env_ids] = 0.0
    self._stance_mask[env_ids] = 1.0
    self._ff_delta[env_ids] = 0.0
    self._policy_action[env_ids] = 0.0


def get_gait_term(
  env: ManagerBasedRlEnv, action_name: str = DEFAULT_ACTION_NAME
) -> ContactTriggeredGaitAction:
  """Fetch the CTBC action term, the single owner of the gait state.

  Looked up by name at call time rather than injected through ``params``:
  every manager except ``ActionManager`` deep-copies its config, so an injected
  reference would be a frozen copy that never updates.
  """
  term = env.action_manager.get_term(action_name)
  if not isinstance(term, ContactTriggeredGaitAction):
    raise TypeError(
      f"Action term '{action_name}' is a {type(term).__name__}, expected a "
      "ContactTriggeredGaitAction. CTBC reward and observation terms require it."
    )
  return term


##
# Reward gating.
##


def gate_on_obstacle_contact(func, action_name: str = DEFAULT_ACTION_NAME):
  """Wrap a reward term so it only applies while a wheel is blocked.

  This is what decouples the two locomotion modes: the leg-lifting shaping is
  inert on flat ground, so the robot keeps a pure rolling gait there and only
  pays for gait quality once it is actually climbing.

  The gate closes as soon as the force does, even mid-swing: holding it open for
  the whole swing drops the requirement that the block still exist, which makes
  the gated terms farmable.

  Mirrors ``_capped`` in the terrain configs: class-based terms are subclassed
  (the manager instantiates them), plain functions are wrapped.
  """
  if inspect.isclass(func):

    class _Gated(func):
      def __call__(self, env, *args, **kwargs):
        value = super().__call__(env, *args, **kwargs)
        return value * get_gait_term(env, action_name).obstacle_contact.float()

    _Gated.__name__ = f"{func.__name__}_gated"
    return _Gated

  def wrapped(env, **kwargs):
    value = func(env, **kwargs)
    return value * get_gait_term(env, action_name).obstacle_contact.float()

  wrapped.__name__ = f"{getattr(func, '__name__', 'term')}_gated"
  return wrapped


##
# Rewards.
##


def ctbc_track_feedforward_pose(
  env: ManagerBasedRlEnv,
  action_name: str = DEFAULT_ACTION_NAME,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward tracking the feedforward lift pose.

  This is the half of instruction learning that survives annealing: the
  feedforward injection teaches the shape of the motion and then fades, but
  this term keeps rewarding it, so the policy has a reason to keep producing
  the lift on its own.

  ``exp(-2*e) - 0.2*e`` with ``e`` the L2 joint error: the exponential shapes
  the approach and the linear tail keeps a gradient once it has gone flat.
  """
  term = get_gait_term(env, action_name)
  asset: Entity = env.scene[asset_cfg.name]
  joint_pos = asset.data.joint_pos[:, term.target_ids]
  error = torch.linalg.vector_norm(joint_pos - term.feedforward_joint_pos, dim=-1)
  return torch.exp(-2.0 * error) - 0.2 * error


def ctbc_feet_air_time(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  max_air_time: float = 0.5,
  command_name: str | None = None,
  command_threshold: float = 0.1,
) -> torch.Tensor:
  """[B] the paper's ``sum_i min(t_air,i, 0.5) * 1[first contact,i]``.

  Settled at touchdown, not accrued while airborne. ``mdp.feet_air_time`` pays
  every step a foot is in a time window, so it rewards holding a foot up rather
  than completing a step.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  assert data.last_air_time is not None, (
    f"Sensor '{sensor_name}' must have track_air_time=True."
  )
  first_contact = sensor.compute_first_contact(env.step_dt)
  air_time = data.last_air_time.clamp(max=max_air_time)
  reward = (air_time * first_contact.float()).sum(dim=1)
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    command_magnitude = torch.linalg.vector_norm(command[:, :2], dim=1) + torch.abs(
      command[:, 2]
    )
    reward *= (command_magnitude > command_threshold).float()
  return reward


def ctbc_feet_contact_number(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  action_name: str = DEFAULT_ACTION_NAME,
  mismatch_weight: float = 1.3,
) -> torch.Tensor:
  """Reward feet whose contact state matches the gait state machine's intent.

  Scores the post-physics contact against the stance mask the state machine
  latched before physics ran, so it measures whether the commanded swing
  actually happened.
  """
  term = get_gait_term(env, action_name)
  sensor: ContactSensor = env.scene[sensor_name]
  found = sensor.data.found
  assert found is not None
  in_contact = (found > 0).float()
  match = 1.0 - torch.abs(in_contact - term.stance_mask)
  return (match - mismatch_weight * (1.0 - match)).sum(dim=1)


def ctbc_wheel_zero_velocity(
  env: ManagerBasedRlEnv,
  action_name: str = DEFAULT_ACTION_NAME,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward keeping the swinging leg's wheel still while it is in the air.

  A spinning wheel on a swinging leg does no useful work and lands badly.
  Returns 1.0 when no leg is swinging, so the term is inert off-trigger.

  ``asset_cfg.joint_ids`` must select the wheel joints in foot order.
  """
  term = get_gait_term(env, action_name)
  asset: Entity = env.scene[asset_cfg.name]
  wheel_vel = asset.data.joint_vel[:, asset_cfg.joint_ids]  # [B, F]
  swing_wheel_vel = wheel_vel * (1.0 - term.stance_mask)
  return torch.exp(-torch.square(swing_wheel_vel).sum(dim=1))


def ctbc_swing_foot_clearance(
  env: ManagerBasedRlEnv,
  height_range: tuple[float, float],
  height_sensor_name: str,
  action_name: str = DEFAULT_ACTION_NAME,
) -> torch.Tensor:
  """[B] the paper's ``sum_i 1[swing,i] * 1[hmin < h_i < hmax]``. A reward.

  Scores the swinging foot only, so it is inert off-trigger and needs no reward
  gate of its own. ``mdp.feet_clearance`` instead sums an error over *both*
  feet, which on a wheeled biped charges the rolling stance wheel for not being
  at swing height for as long as the gate is open -- a penalty on moving at all
  while climbing.

  ``height_range`` is in the height sensor's own frame. For this robot that
  frame is the wheel site at the wheel centre, so a resting wheel already reads
  one wheel radius; the caller has to offset the band by it.
  """
  term = get_gait_term(env, action_name)
  height_sensor = env.scene[height_sensor_name]
  assert isinstance(height_sensor, TerrainHeightSensor), (
    f"ctbc_swing_foot_clearance requires a TerrainHeightSensor, got "
    f"{type(height_sensor).__name__}"
  )
  low, high = height_range
  in_band = (height_sensor.data.heights > low) & (height_sensor.data.heights < high)
  return (in_band.float() * (1.0 - term.stance_mask)).sum(dim=1)


##
# Observations. Privileged: the real robot has no contact force sensor, so
# these must never enter the actor group.
##


def ctbc_gait_state(
  env: ManagerBasedRlEnv, action_name: str = DEFAULT_ACTION_NAME
) -> torch.Tensor:
  """[B, F + 2] per-foot swing flags, normalized swing phase, and the gate."""
  term = get_gait_term(env, action_name)
  swing = 1.0 - term.stance_mask
  phase = (term.swing_phase / term.swing_period_s).unsqueeze(1)
  gate = term.obstacle_contact.float().unsqueeze(1)
  return torch.cat([swing, phase, gate], dim=1)


def ctbc_trigger_force(
  env: ManagerBasedRlEnv, action_name: str = DEFAULT_ACTION_NAME
) -> torch.Tensor:
  """[B, F] the per-foot force the trigger thresholded this step, log1p'd.

  Read back off the state machine rather than recomputed from the sensor, so it
  is frame-aligned with the gate and cannot drift from it. Not derivable from
  ``foot_contact_forces``: that is the net force summed over a foot's contacts,
  and the trigger keeps only the near-horizontal one.
  """
  term = get_gait_term(env, action_name)
  return torch.log1p(term.trigger_force)


def ctbc_gate_fraction(
  env: ManagerBasedRlEnv, action_name: str = DEFAULT_ACTION_NAME
) -> torch.Tensor:
  """Per-environment CTBC reward-gate indicator."""
  return get_gait_term(env, action_name).obstacle_contact.float()


def ctbc_swing_fraction(
  env: ManagerBasedRlEnv, action_name: str = DEFAULT_ACTION_NAME
) -> torch.Tensor:
  """Per-environment indicator that one CTBC swing is active."""
  return (get_gait_term(env, action_name).swing_leg >= 0).float()


def ctbc_swing_leg_fraction(
  env: ManagerBasedRlEnv,
  leg_index: int,
  action_name: str = DEFAULT_ACTION_NAME,
) -> torch.Tensor:
  """Indicator that ``leg_index`` is the currently triggered swing leg."""
  term = get_gait_term(env, action_name)
  if not 0 <= leg_index < term.num_feet:
    raise ValueError(f"leg_index must be in [0, {term.num_feet}), got {leg_index}")
  return (term.swing_leg == leg_index).float()


def ctbc_clearance_in_band(
  env: ManagerBasedRlEnv,
  height_range: tuple[float, float],
  height_sensor_name: str,
  leg_index: int | None = None,
  action_name: str = DEFAULT_ACTION_NAME,
) -> torch.Tensor:
  """Indicator numerator for conditional CTBC swing-clearance success.

  Divide its logged mean by ``ctbc_swing_fraction`` (or the corresponding
  per-leg swing mean) to obtain the conditional in-band ratio.  Keeping the
  numerator and denominator separate avoids NaNs in episodes with no trigger.
  """
  term = get_gait_term(env, action_name)
  sensor = env.scene[height_sensor_name]
  assert isinstance(sensor, TerrainHeightSensor)
  low, high = height_range
  in_band = (sensor.data.heights > low) & (sensor.data.heights < high)
  swing = 1.0 - term.stance_mask
  if leg_index is not None:
    if not 0 <= leg_index < term.num_feet:
      raise ValueError(f"leg_index must be in [0, {term.num_feet}), got {leg_index}")
    return in_band[:, leg_index].float() * swing[:, leg_index]
  return (in_band.float() * swing).sum(dim=1)


def ctbc_terrain_occupancy(
  env: ManagerBasedRlEnv,
  terrain_name: str,
) -> torch.Tensor:
  """Indicator for a named curriculum terrain column."""
  return _sub_terrain_mask(env, (terrain_name,)).float()


def ctbc_gate_on_terrain(
  env: ManagerBasedRlEnv,
  terrain_name: str,
  action_name: str = DEFAULT_ACTION_NAME,
) -> torch.Tensor:
  """CTBC gate numerator restricted to one terrain column."""
  return ctbc_gate_fraction(env, action_name) * ctbc_terrain_occupancy(
    env, terrain_name
  )


def ctbc_swing_on_terrain(
  env: ManagerBasedRlEnv,
  terrain_name: str,
  action_name: str = DEFAULT_ACTION_NAME,
) -> torch.Tensor:
  """CTBC swing numerator restricted to one terrain column."""
  return ctbc_swing_fraction(env, action_name) * ctbc_terrain_occupancy(
    env, terrain_name
  )


def ctbc_termination_on_terrain(
  env: ManagerBasedRlEnv,
  terrain_name: str,
) -> torch.Tensor:
  """Non-timeout termination indicator restricted to one terrain column."""
  return env.reset_terminated.float() * ctbc_terrain_occupancy(env, terrain_name)


class ctbc_trigger_forward_displacement:
  """Last command-projected displacement measured after a CTBC trigger.

  One measurement can be pending per environment.  Retriggers during that
  interval are ignored, which makes the 0.5/1.0/2.0 second diagnostics
  comparable and prevents contact chatter from continually resetting them.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    self._delay_s = float(cfg.params["delay_s"])
    if self._delay_s <= 0.0:
      raise ValueError("delay_s must be positive")
    self._command_name = str(cfg.params["command_name"])
    self._action_name = str(cfg.params.get("action_name", DEFAULT_ACTION_NAME))
    self._asset_cfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
    self._success_threshold = cfg.params.get("success_threshold")
    self._elapsed = torch.full(
      (env.num_envs,), -1.0, device=env.device, dtype=torch.float
    )
    self._start_xy = torch.zeros(env.num_envs, 2, device=env.device)
    self._direction = torch.zeros(env.num_envs, 2, device=env.device)
    self._last_value = torch.zeros(env.num_envs, device=env.device)
    self._was_gated = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

  def __call__(self, env: ManagerBasedRlEnv, **_) -> torch.Tensor:
    term = get_gait_term(env, self._action_name)
    gated = term.obstacle_contact
    rising = gated & ~self._was_gated & (self._elapsed < 0.0)
    asset: Entity = env.scene[self._asset_cfg.name]
    command = env.command_manager.get_command(self._command_name)
    assert command is not None
    command_xy = command[:, :2]
    command_speed = torch.linalg.vector_norm(command_xy, dim=1, keepdim=True)
    direction_b = torch.cat(
      (command_xy / command_speed.clamp(min=1.0e-6), torch.zeros_like(command[:, :1])),
      dim=1,
    )
    direction = quat_apply(asset.data.root_link_quat_w, direction_b)[:, :2]
    self._start_xy[rising] = asset.data.root_link_pos_w[rising, :2]
    self._direction[rising] = direction[rising]
    self._elapsed[rising] = 0.0

    pending = self._elapsed >= 0.0
    self._elapsed[pending] += env.step_dt
    ready = pending & (self._elapsed >= self._delay_s)
    delta = asset.data.root_link_pos_w[:, :2] - self._start_xy
    projected = torch.sum(delta * self._direction, dim=1)
    if self._success_threshold is None:
      self._last_value[ready] = projected[ready]
    else:
      self._last_value[ready] = (
        projected[ready] >= float(self._success_threshold)
      ).float()
    self._elapsed[ready] = -1.0
    self._was_gated.copy_(gated)
    return self._last_value

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._elapsed[env_ids] = -1.0
    self._start_xy[env_ids] = 0.0
    self._direction[env_ids] = 0.0
    self._last_value[env_ids] = 0.0
    self._was_gated[env_ids] = False


##
# Curriculum.
##


def ctbc_ff_schedule(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice,
  action_name: str = DEFAULT_ACTION_NAME,
) -> dict[str, float]:
  """Logging-only curriculum term that surfaces k_ff on the training curves.

  The anneal itself is computed inside the action term: the curriculum manager
  only runs at episode boundaries, so routing it through here would stagger the
  weight across environments and leave it stale by up to a full episode.
  """
  del env_ids
  term = get_gait_term(env, action_name)
  return {
    "k_ff": term.k_ff,
    "gate_frac": term.obstacle_contact.float().mean().item(),
    "swing_frac": (term.swing_leg >= 0).float().mean().item(),
  }
