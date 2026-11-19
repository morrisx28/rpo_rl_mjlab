from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  wrap_to_pi,
)

if TYPE_CHECKING:
  import viser

  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


OUTWARD_MIN_DISTANCE = 1.0
"""Displacement from the env origin, in metres, below which no direction counts
as outward for ``heading_outward_cone``.

Above the 0.707 m corner of the +-0.5 m reset randomization, so a robot that has
only been jittered off its spawn is never re-aimed on that jitter alone."""


class UniformVelocityCommand(CommandTerm):
  cfg: UniformVelocityCommandCfg

  def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)

    if self.cfg.heading_command and self.cfg.ranges.heading is None:
      raise ValueError("heading_command=True but ranges.heading is set to None.")
    if self.cfg.ranges.heading and not self.cfg.heading_command:
      raise ValueError("ranges.heading is set but heading_command=False.")

    self.robot: Entity = env.scene[cfg.entity_name]

    self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
    self.vel_command_w = torch.zeros(self.num_envs, 3, device=self.device)
    self.heading_target = torch.zeros(self.num_envs, device=self.device)
    self.heading_error = torch.zeros(self.num_envs, device=self.device)
    self.is_heading_env = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self.is_standing_env = torch.zeros_like(self.is_heading_env)
    self.is_world_env = torch.zeros_like(self.is_heading_env)
    self.is_forward_env = torch.zeros_like(self.is_heading_env)
    self.is_lateral_env = torch.zeros_like(self.is_heading_env)
    self.is_terrain_forward_env = torch.zeros_like(self.is_heading_env)
    # +1 or -1 per env, applied to the directional-terrain x command. Frozen for the whole
    # episode: the clamp that uses it lives in ``_update_command`` and therefore runs every
    # control step, so deriving the sign from ``vel_command_b`` there would re-read a buffer
    # that the standing-zeroing, world-frame and joystick paths also write, and would flip
    # mid-episode.
    self.terrain_forward_sign = torch.ones(self.num_envs, device=self.device)
    self._terrain_forward_type_ids = torch.empty(
      0, dtype=torch.long, device=self.device
    )

    if self.cfg.terrain_forward_names:
      terrain = env.scene.terrain
      if terrain is None or terrain.cfg.terrain_generator is None:
        raise ValueError(
          "terrain_forward_names requires a generated curriculum terrain"
        )
      names = list(terrain.cfg.terrain_generator.sub_terrains)
      unknown = sorted(set(self.cfg.terrain_forward_names) - set(names))
      if unknown:
        raise ValueError(
          f"Unknown terrain_forward_names {unknown}; available terrains: {names}"
        )
      self._terrain_forward_type_ids = torch.tensor(
        [names.index(name) for name in self.cfg.terrain_forward_names],
        device=self.device,
      )
      self.is_terrain_forward_env = torch.isin(
        terrain.terrain_types, self._terrain_forward_type_ids
      )

    self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["tracking_exp_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["tracking_exp_vel_yaw"] = torch.zeros(
      self.num_envs, device=self.device
    )

    # Set by create_gui() when the viewer is active.
    self._joystick_enabled: viser.GuiCheckboxHandle | None = None
    self._joystick_sliders: list[viser.GuiSliderHandle] = []
    self._joystick_get_env_idx: Callable[[], int] | None = None

  @property
  def command(self) -> torch.Tensor:
    return self.vel_command_b

  def _update_metrics(self) -> None:
    max_command_time = self.cfg.resampling_time_range[1]
    max_command_step = max_command_time / self._env.step_dt
    self.metrics["error_vel_xy"] += (
      torch.norm(
        self.vel_command_b[:, :2] - self.robot.data.root_link_lin_vel_b[:, :2], dim=-1
      )
      / max_command_step
    )
    self.metrics["error_vel_yaw"] += (
      torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2])
      / max_command_step
    )
    # Bounded [0, 1] tracking *scores*, the episode mean of an exponential kernel, as
    # opposed to the unbounded error accumulators above. A curriculum that gates on
    # tracking quality needs a quantity whose thresholds mean the same thing on every
    # terrain and at every command magnitude; ``error_vel_xy`` does not, because a 0.3
    # error is good under a 0.8 command and terrible under a 0.1 one. Normalised by
    # ``max_episode_length`` rather than the resampling horizon so an episode cut short
    # by a fall scores low, which is the intent when this drives a penalty ramp.
    lin_vel_error = torch.sum(
      torch.square(
        self.vel_command_b[:, :2] - self.robot.data.root_link_lin_vel_b[:, :2]
      ),
      dim=1,
    )
    self.metrics["tracking_exp_vel_xy"] += (
      torch.exp(-lin_vel_error / self.cfg.lin_vel_metrics_std**2)
      / self._env.max_episode_length
    )
    ang_vel_error = torch.square(
      self.vel_command_b[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2]
    )
    self.metrics["tracking_exp_vel_yaw"] += (
      torch.exp(-ang_vel_error / self.cfg.ang_vel_metrics_std**2)
      / self._env.max_episode_length
    )

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    r = torch.empty(len(env_ids), device=self.device)
    self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
    self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
    self.vel_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)
    if self.cfg.heading_command:
      assert self.cfg.ranges.heading is not None
      self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
      if self.cfg.heading_outward_cone is not None:
        self._confine_heading_outward(env_ids, r)
      self.is_heading_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_heading_envs
    self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs

    # Only on the episode's first sample. ``CommandTerm.reset`` zeroes ``command_counter``
    # and then calls ``_resample`` before incrementing it, so a zero counter identifies that
    # sample exactly. Redrawing on every 10 s resample instead would give a 20 s episode two
    # signs, and a reverse-then-forward episode reads at reset as a forward episode that
    # started metres in the hole.
    if self.cfg.terrain_reverse_prob > 0.0:
      first = env_ids[self.command_counter[env_ids] == 0]
      if len(first) > 0:
        reverse = (
          torch.rand(len(first), device=self.device) < self.cfg.terrain_reverse_prob
        )
        self.terrain_forward_sign[first] = torch.where(
          reverse, -torch.ones_like(reverse, dtype=torch.float), 1.0
        )

    # Randomly assign world-frame envs.
    self.is_world_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_world_envs
    # Copy sampled velocities as world-frame reference for world envs.
    self.vel_command_w[env_ids] = self.vel_command_b[env_ids]

    # Forward-only envs: positive lin_vel_x, zero lateral and angular.
    self.is_forward_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_forward_envs
    fwd_ids = env_ids[self.is_forward_env[env_ids]]
    if len(fwd_ids) > 0:
      self.vel_command_b[fwd_ids, 0] = (
        self.vel_command_b[fwd_ids, 0].abs().clamp(min=0.3)
      )
      self.vel_command_b[fwd_ids, 1] = 0.0
      self.vel_command_b[fwd_ids, 2] = 0.0

    # Pure-lateral environments explicitly cover a command that a continuous
    # three-axis sampler reaches with probability zero (x=yaw=0). Keep them
    # disjoint from forward-only environments so both requested fractions retain
    # an unambiguous command contract.
    self.is_lateral_env[env_ids] = (
      r.uniform_(0.0, 1.0) <= self.cfg.rel_lateral_envs
    ) & ~self.is_forward_env[env_ids]
    lateral_ids = env_ids[self.is_lateral_env[env_ids]]
    if len(lateral_ids) > 0:
      lo, hi = self.cfg.lateral_command_speed_range
      sampled_y = self.vel_command_b[lateral_ids, 1]
      sign = torch.where(sampled_y < 0.0, -1.0, 1.0)
      self.vel_command_b[lateral_ids, 0] = 0.0
      self.vel_command_b[lateral_ids, 1] = sign * sampled_y.abs().clamp(min=lo, max=hi)
      self.vel_command_b[lateral_ids, 2] = 0.0

    init_vel_mask = r.uniform_(0.0, 1.0) < self.cfg.init_velocity_prob
    init_vel_env_ids = env_ids[init_vel_mask]
    if len(init_vel_env_ids) > 0:
      root_pos = self.robot.data.root_link_pos_w[init_vel_env_ids]
      root_quat = self.robot.data.root_link_quat_w[init_vel_env_ids]
      lin_vel_b = self.robot.data.root_link_lin_vel_b[init_vel_env_ids]
      lin_vel_b[:, :2] = self.vel_command_b[init_vel_env_ids, :2]
      root_lin_vel_w = quat_apply(root_quat, lin_vel_b)
      root_ang_vel_b = self.robot.data.root_link_ang_vel_b[init_vel_env_ids]
      root_ang_vel_b[:, 2] = self.vel_command_b[init_vel_env_ids, 2]
      root_state = torch.cat(
        [root_pos, root_quat, root_lin_vel_w, root_ang_vel_b], dim=-1
      )
      self.robot.write_root_state_to_sim(root_state, init_vel_env_ids)

  def _confine_heading_outward(self, env_ids: torch.Tensor, r: torch.Tensor) -> None:
    """Re-aim envs that have left their origin to a cone pointing away from it.

    Envs still within :data:`OUTWARD_MIN_DISTANCE` keep the heading already
    sampled: at the spawn no direction is outward yet, which is exactly the
    state of the first sample of an episode.
    """
    cone = self.cfg.heading_outward_cone
    assert cone is not None
    offset = (
      self.robot.data.root_link_pos_w[env_ids, :2]
      - self._env.scene.env_origins[env_ids, :2]
    )
    outward = torch.atan2(offset[:, 1], offset[:, 0])
    confined = wrap_to_pi(outward + r.uniform_(-cone, cone))
    left_origin = torch.norm(offset, dim=1) > OUTWARD_MIN_DISTANCE
    self.heading_target[env_ids] = torch.where(
      left_origin, confined, self.heading_target[env_ids]
    )

  def _update_command(self) -> None:
    if self._terrain_forward_type_ids.numel() > 0:
      terrain = self._env.scene.terrain
      assert terrain is not None
      self.is_terrain_forward_env = torch.isin(
        terrain.terrain_types, self._terrain_forward_type_ids
      )
    if self.cfg.heading_command:
      self.heading_error = wrap_to_pi(self.heading_target - self.robot.data.heading_w)
      heading_envs = self.is_heading_env
      if self.cfg.heading_on_terrain_forward_only:
        # ``is_terrain_forward_env`` is refreshed just above, so this reflects the
        # current terrain assignment rather than a stale one.
        heading_envs = heading_envs & self.is_terrain_forward_env
      env_ids = heading_envs.nonzero(as_tuple=False).flatten()
      self.vel_command_b[env_ids, 2] = torch.clip(
        self.cfg.heading_control_stiffness * self.heading_error[env_ids],
        min=self.cfg.ranges.ang_vel_z[0],
        max=self.cfg.ranges.ang_vel_z[1],
      )
    # World-frame envs: rotate world-frame linear vel into body frame.
    if self.is_world_env.any():
      w_ids = self.is_world_env.nonzero(as_tuple=False).flatten()
      heading = self.robot.data.heading_w[w_ids]
      cos_h = torch.cos(heading)
      sin_h = torch.sin(heading)
      vx_w = self.vel_command_w[w_ids, 0]
      vy_w = self.vel_command_w[w_ids, 1]
      self.vel_command_b[w_ids, 0] = cos_h * vx_w + sin_h * vy_w
      self.vel_command_b[w_ids, 1] = -sin_h * vx_w + cos_h * vy_w

    standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
    self.vel_command_b[standing_env_ids, :] = 0.0
    self.vel_command_w[standing_env_ids, :] = 0.0

    # Directional stairs only teach climbing when the command is feasible. Apply
    # after heading and standing logic, matching the successful reference task.
    # ``& ~is_standing_env`` because this block runs *after* the standing zeroing above, and
    # ``zeros.abs().clamp(min=lo)`` would otherwise resurrect a standing env to ``lo`` m/s.
    # Inert wherever ``rel_standing_envs`` is 0, live on the rough arm which sets 0.02.
    terrain_ids = (
      (self.is_terrain_forward_env & ~self.is_standing_env)
      .nonzero(as_tuple=False)
      .flatten()
    )
    if len(terrain_ids) > 0:
      lo, hi = self.cfg.terrain_forward_x_range
      # The range is a *magnitude* band; the sign comes from the per-episode buffer. So x
      # lands in [-hi, -lo] u [lo, hi] -- bidirectional, but never a near-zero dither, which
      # is the property this clamp exists for on a directional course.
      self.vel_command_b[terrain_ids, 0] = self.terrain_forward_sign[terrain_ids] * (
        self.vel_command_b[terrain_ids, 0].abs().clamp(min=lo, max=hi)
      )
      self.vel_command_b[terrain_ids, 1] = 0.0
      self.vel_command_b[terrain_ids, 2] = self.vel_command_b[terrain_ids, 2].clamp(
        min=-self.cfg.terrain_max_abs_yaw,
        max=self.cfg.terrain_max_abs_yaw,
      )

  # GUI.

  def create_gui(
    self,
    name: str,
    server: viser.ViserServer,
    get_env_idx: Callable[[], int],
    on_change: Callable[[], None] | None = None,
    request_action: Callable[[str, Any], None] | None = None,
  ) -> None:
    """Create velocity joystick sliders in the Viser viewer."""
    from viser import Icon

    ranges = self.cfg.ranges

    axes = [
      ("lin_vel_x", ranges.lin_vel_x[1]),
      ("lin_vel_y", ranges.lin_vel_y[1]),
      ("ang_vel_z", ranges.ang_vel_z[1]),
    ]
    sliders: list = []

    with server.gui.add_folder(name.capitalize()):
      enabled = server.gui.add_checkbox("Enable", initial_value=False)

      for label, max_val in axes:
        max_input = server.gui.add_slider(
          f"Max {label}",
          initial_value=max_val,
          step=0.1,
          min=0.1,
          max=10.0,
        )
        slider = server.gui.add_slider(
          label,
          min=-max_val,
          max=max_val,
          step=0.05,
          initial_value=0.0,
        )

        @max_input.on_update
        def _(_ev, _s=slider, _m=max_input) -> None:
          _s.min = -_m.value
          _s.max = _m.value

        sliders.append(slider)

      zero_btn = server.gui.add_button("Zero", icon=Icon.SQUARE_X)

      @zero_btn.on_click
      def _(_) -> None:
        for s in sliders:
          s.value = 0.0

    # Store GUI state for compute() override.
    self._joystick_enabled = enabled
    self._joystick_sliders = sliders
    self._joystick_get_env_idx = get_env_idx

  def compute(self, dt: float) -> None:
    super().compute(dt)
    if self._joystick_enabled is not None and self._joystick_enabled.value:
      assert self._joystick_get_env_idx is not None
      idx = self._joystick_get_env_idx()
      for i, s in enumerate(self._joystick_sliders):
        self.vel_command_b[idx, i] = s.value

  # Visualization.

  def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
    """Draw velocity command and actual velocity arrows."""
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return

    cmds = self.command.cpu().numpy()
    base_pos_ws = self.robot.data.root_link_pos_w.cpu().numpy()
    base_quat_w = self.robot.data.root_link_quat_w
    base_mat_ws = matrix_from_quat(base_quat_w).cpu().numpy()
    lin_vel_bs = self.robot.data.root_link_lin_vel_b.cpu().numpy()
    ang_vel_bs = self.robot.data.root_link_ang_vel_b.cpu().numpy()

    scale = self.cfg.viz.scale
    z_offset = self.cfg.viz.z_offset

    for batch in env_indices:
      base_pos_w = base_pos_ws[batch]
      base_mat_w = base_mat_ws[batch]
      cmd = cmds[batch]
      lin_vel_b = lin_vel_bs[batch]
      ang_vel_b = ang_vel_bs[batch]

      # Skip if robot appears uninitialized (at origin).
      if np.linalg.norm(base_pos_w) < 1e-6:
        continue

      # Helper to transform local to world coordinates.
      def local_to_world(
        vec: np.ndarray, pos: np.ndarray = base_pos_w, mat: np.ndarray = base_mat_w
      ) -> np.ndarray:
        return pos + mat @ vec

      # Command linear velocity arrow (blue).
      cmd_lin_from = local_to_world(np.array([0, 0, z_offset]) * scale)
      cmd_lin_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([cmd[0], cmd[1], 0])) * scale
      )
      visualizer.add_arrow(
        cmd_lin_from, cmd_lin_to, color=(0.2, 0.2, 0.6, 0.6), width=0.015
      )

      # Command angular velocity arrow (green).
      cmd_ang_from = cmd_lin_from
      cmd_ang_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([0, 0, cmd[2]])) * scale
      )
      visualizer.add_arrow(
        cmd_ang_from, cmd_ang_to, color=(0.2, 0.6, 0.2, 0.6), width=0.015
      )

      # Actual linear velocity arrow (cyan).
      act_lin_from = local_to_world(np.array([0, 0, z_offset]) * scale)
      act_lin_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([lin_vel_b[0], lin_vel_b[1], 0])) * scale
      )
      visualizer.add_arrow(
        act_lin_from, act_lin_to, color=(0.0, 0.6, 1.0, 0.7), width=0.015
      )

      # Actual angular velocity arrow (light green).
      act_ang_from = act_lin_from
      act_ang_to = local_to_world(
        (np.array([0, 0, z_offset]) + np.array([0, 0, ang_vel_b[2]])) * scale
      )
      visualizer.add_arrow(
        act_ang_from, act_ang_to, color=(0.0, 1.0, 0.4, 0.7), width=0.015
      )


@dataclass(kw_only=True)
class UniformVelocityCommandCfg(CommandTermCfg):
  entity_name: str
  heading_command: bool = False
  heading_control_stiffness: float = 1.0
  rel_standing_envs: float = 0.0
  rel_heading_envs: float = 1.0
  rel_world_envs: float = 0.0
  """Fraction of environments that use world-frame velocity commands.
  World-frame envs sample linear velocity in world frame and rotate to body
  frame each step, so the command direction stays fixed in the world."""
  rel_forward_envs: float = 0.0
  """Fraction of environments that receive forward-only commands (positive
  lin_vel_x, zero lin_vel_y and ang_vel_z). Increases training coverage for
  straight-line walking, which is important for stair climbing."""
  rel_lateral_envs: float = 0.0
  """Fraction of non-forward environments that receive pure lateral commands."""
  lateral_command_speed_range: tuple[float, float] = (0.3, 0.5)
  """Minimum and maximum lateral-speed magnitude for pure lateral commands."""
  init_velocity_prob: float = 0.0
  terrain_forward_names: tuple[str, ...] = ()
  """Generated sub-terrains that always receive feasible forward commands."""
  terrain_forward_x_range: tuple[float, float] = (0.3, 0.8)
  """Minimum and maximum positive x command on ``terrain_forward_names``."""
  terrain_max_abs_yaw: float = 0.5
  """Maximum absolute yaw-rate command on ``terrain_forward_names``."""
  terrain_reverse_prob: float = 0.0
  """Probability that an episode's ``terrain_forward_names`` command points backwards.

  0.0 keeps the historical forward-only behaviour. Above 0, the x command on those columns
  becomes ``+-|x|.clamp(*terrain_forward_x_range)`` with the sign drawn once per episode, so
  the robot can be driven in reverse while the heading hold keeps it facing along the
  course. Keep this well below 0.5 on a graded stair column: a reverse episode earns no
  ``stair_height_gain`` and full ``parkour_directional_progress`` for walking away from the
  riser, so it halves the climbing gradient there.
  """
  heading_on_terrain_forward_only: bool = False
  """Restrict the heading controller to ``terrain_forward_names`` environments.

  The heading controller overwrites the yaw command for every heading env, so a
  task that wants a heading *hold* on directional terrain (to stay inside a stair
  lane) and a free yaw-*rate* command elsewhere cannot have both while this is
  ``False``. Setting it ``True`` leaves the sampled ``ranges.ang_vel_z`` untouched
  off the named terrains. Has no effect unless ``heading_command`` is set.
  """
  lin_vel_metrics_std: float = 0.5
  """Kernel width of the ``tracking_exp_vel_xy`` metric, in m/s."""
  ang_vel_metrics_std: float = 0.5
  """Kernel width of the ``tracking_exp_vel_yaw`` metric, in rad/s."""
  heading_outward_cone: float | None = None
  """Half-angle, in radians, of the cone a resampled heading is confined to
  around the direction away from the env origin. ``None`` samples the heading
  uniformly from ``ranges.heading``.

  Directional terrain is taught by the direction it is driven: a stair pyramid
  climbs on the way out of the pit it spawns in and descends on the way back, so
  a mid-episode heading pointing home turns a climbing episode into a descending
  one on the column that exists to teach climbing. A cone still produces a real
  turn, unlike sampling once per episode, which leaves the robot aligned and the
  yaw command near zero for the rest of the episode.

  Inert below :data:`OUTWARD_MIN_DISTANCE`, which covers the first sample of an
  episode: the spawn sits at the centre of its patch, where every heading is
  already outward. ``math.pi / 3`` keeps at least half the commanded speed
  pointing outward."""

  @dataclass
  class Ranges:
    lin_vel_x: tuple[float, float]
    lin_vel_y: tuple[float, float]
    ang_vel_z: tuple[float, float]
    heading: tuple[float, float] | None = None

  ranges: Ranges

  @dataclass
  class VizCfg:
    z_offset: float = 0.2
    scale: float = 0.5

  viz: VizCfg = field(default_factory=VizCfg)

  def build(self, env: ManagerBasedRlEnv) -> UniformVelocityCommand:
    return UniformVelocityCommand(self, env)

  def __post_init__(self):
    if self.heading_command and self.ranges.heading is None:
      raise ValueError(
        "The velocity command has heading commands active (heading_command=True) but "
        "the `ranges.heading` parameter is set to None."
      )
    if self.heading_outward_cone is not None:
      if not self.heading_command:
        raise ValueError(
          "heading_outward_cone constrains the heading target, so it needs "
          "heading_command=True."
        )
      if not 0.0 < self.heading_outward_cone <= math.pi:
        raise ValueError(
          "heading_outward_cone must be a half-angle in (0, pi], got "
          f"{self.heading_outward_cone}."
        )
    lo, hi = self.terrain_forward_x_range
    if lo < 0.0 or hi < lo:
      raise ValueError(
        "terrain_forward_x_range must satisfy 0 <= min <= max, got "
        f"{self.terrain_forward_x_range}"
      )
    if self.terrain_max_abs_yaw < 0.0:
      raise ValueError("terrain_max_abs_yaw must be non-negative")
    if not 0.0 <= self.rel_lateral_envs <= 1.0:
      raise ValueError(
        f"rel_lateral_envs must be in [0, 1], got {self.rel_lateral_envs}"
      )
    lateral_lo, lateral_hi = self.lateral_command_speed_range
    if lateral_lo < 0.0 or lateral_hi < lateral_lo:
      raise ValueError(
        "lateral_command_speed_range must satisfy 0 <= min <= max, got "
        f"{self.lateral_command_speed_range}"
      )
    if not 0.0 <= self.terrain_reverse_prob <= 1.0:
      raise ValueError(
        f"terrain_reverse_prob must be in [0, 1], got {self.terrain_reverse_prob}"
      )
    if self.terrain_reverse_prob > 0.0 and self.heading_outward_cone is not None:
      # That path re-aims the heading target away from the env origin once the robot is far
      # enough out, which a reverse-driven robot triggers by definition; the yaw clamp on
      # the same columns would then spend seconds spinning it on a one-lane course.
      raise ValueError(
        "terrain_reverse_prob is incompatible with heading_outward_cone: a reversed "
        "robot ends up behind its origin and the outward heading target flips."
      )


class PineappleVelocityCommand(UniformVelocityCommand):
  """Velocity command with a coupled (diamond / L1) constraint.

  Enforces ``|v_x| / v_max + |w_z| / w_max <= 1`` so that large linear and
  angular velocities cannot be commanded simultaneously (the wheels would
  saturate). Violating samples are projected back onto the diamond boundary,
  preserving the direction.
  """

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    r = torch.empty(len(env_ids), device=self.device)
    self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
    self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
    self.vel_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)

    # Apply the coupled L1 constraint.
    min_vx, max_vx = self.cfg.ranges.lin_vel_x
    min_wz, max_wz = self.cfg.ranges.ang_vel_z
    limit_vx = max(abs(min_vx), abs(max_vx)) or 1.0
    limit_wz = max(abs(min_wz), abs(max_wz)) or 1.0

    vx = self.vel_command_b[env_ids, 0]
    wz = self.vel_command_b[env_ids, 2]
    ratio = vx.abs() / limit_vx + wz.abs() / limit_wz
    violation = ratio > 1.0
    if torch.any(violation):
      scaling = 1.0 / ratio[violation]
      bad = env_ids[violation]
      self.vel_command_b[bad, 0] *= scaling
      self.vel_command_b[bad, 2] *= scaling

    self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs
    # Mirror world-frame reference (unused when rel_world_envs == 0).
    self.vel_command_w[env_ids] = self.vel_command_b[env_ids]


@dataclass(kw_only=True)
class PineappleVelocityCommandCfg(UniformVelocityCommandCfg):
  def build(self, env: ManagerBasedRlEnv) -> PineappleVelocityCommand:
    return PineappleVelocityCommand(self, env)
