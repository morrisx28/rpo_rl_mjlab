from __future__ import annotations

import math
from typing import TYPE_CHECKING, TypedDict, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor

from .velocity_command import UniformVelocityCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.terrains.terrain_entity import TerrainEntity
  from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

_DEFAULT_SCENE_CFG = SceneEntityCfg("robot")


class _TrackingWindowState(TypedDict):
  min_completed_episodes: int
  reward_sum: float
  maximum_sum: float
  count: int
  last_score: float
  last_count: int


class _PerformanceRewardState(TypedDict):
  weight: float
  successful_windows: int
  window: _TrackingWindowState | None


def _env_id_tensor(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice
) -> torch.Tensor:
  if isinstance(env_ids, slice):
    return torch.arange(env.num_envs, device=env.device)[env_ids]
  return env_ids


def _normalized_tracking_score(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice,
  reward_name: str,
) -> torch.Tensor:
  ids = _env_id_tensor(env, env_ids)
  term_cfg = env.reward_manager.get_term_cfg(reward_name)
  denominator = env.max_episode_length_s * abs(term_cfg.weight)
  if denominator <= 0.0 or ids.numel() == 0:
    return torch.tensor(0.0, device=env.device)
  episode_sum = env.reward_manager._episode_sums[reward_name][ids]
  return episode_sum.mean() / denominator


class _CompletedEpisodeTrackingWindow:
  """Aggregate tracking over complete episodes across asynchronous resets."""

  def __init__(self, min_completed_episodes: int):
    if min_completed_episodes <= 0:
      raise ValueError("min_completed_episodes must be positive")
    self.min_completed_episodes = min_completed_episodes
    self.reward_sum = 0.0
    self.maximum_sum = 0.0
    self.count = 0
    self.last_score = 0.0
    self.last_count = 0

  def add(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice,
    reward_name: str,
  ) -> tuple[float, bool]:
    ids = _env_id_tensor(env, env_ids)
    completed = env.episode_length_buf[ids] > 0
    ids = ids[completed]
    if ids.numel() > 0:
      term_cfg = env.reward_manager.get_term_cfg(reward_name)
      elapsed = env.episode_length_buf[ids].float() * env.step_dt
      self.reward_sum += env.reward_manager._episode_sums[reward_name][ids].sum().item()
      self.maximum_sum += (elapsed * abs(term_cfg.weight)).sum().item()
      self.count += ids.numel()

    if self.count < self.min_completed_episodes:
      score = self.reward_sum / max(self.maximum_sum, 1.0e-12)
      return score, False

    self.last_score = self.reward_sum / max(self.maximum_sum, 1.0e-12)
    self.last_count = self.count
    self.reward_sum = 0.0
    self.maximum_sum = 0.0
    self.count = 0
    return self.last_score, True

  def state_dict(self) -> _TrackingWindowState:
    return {
      "min_completed_episodes": self.min_completed_episodes,
      "reward_sum": self.reward_sum,
      "maximum_sum": self.maximum_sum,
      "count": self.count,
      "last_score": self.last_score,
      "last_count": self.last_count,
    }

  def load_state_dict(self, state: _TrackingWindowState) -> None:
    self.min_completed_episodes = int(state["min_completed_episodes"])
    self.reward_sum = float(state["reward_sum"])
    self.maximum_sum = float(state["maximum_sum"])
    self.count = int(state["count"])
    self.last_score = float(state["last_score"])
    self.last_count = int(state["last_count"])


class command_levels_lin_vel:
  """Performance-gated expansion of the linear command range.

  The first call starts x/y at ``initial_ratio`` of their configured ranges. Once
  per episode-length window, tracking above ``tracking_ratio`` expands both ends by
  ``increment`` until the original range is restored.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    del cfg
    self._initialized = False
    self._last_window = 0
    self._final_x = (0.0, 0.0)
    self._final_y = (0.0, 0.0)
    self._window: _CompletedEpisodeTrackingWindow | None = None
    self._successful_windows = 0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice,
    command_name: str,
    reward_name: str,
    initial_ratio: float = 0.5,
    tracking_ratio: float = 0.8,
    increment: float = 0.1,
    min_completed_episodes: int = 256,
    consecutive_windows: int = 2,
  ) -> dict[str, torch.Tensor]:
    if not 0.0 < initial_ratio <= 1.0:
      raise ValueError("initial_ratio must be in (0, 1]")
    if not 0.0 <= tracking_ratio <= 1.0:
      raise ValueError("tracking_ratio must be in [0, 1]")
    if increment <= 0.0:
      raise ValueError("increment must be positive")
    if consecutive_windows <= 0:
      raise ValueError("consecutive_windows must be positive")
    command_term = env.command_manager.get_term(command_name)
    assert command_term is not None
    command_cfg = cast(UniformVelocityCommandCfg, command_term.cfg)

    if not self._initialized:
      self._final_x = command_cfg.ranges.lin_vel_x
      self._final_y = command_cfg.ranges.lin_vel_y
      command_cfg.ranges.lin_vel_x = (
        self._final_x[0] * initial_ratio,
        self._final_x[1] * initial_ratio,
      )
      command_cfg.ranges.lin_vel_y = (
        self._final_y[0] * initial_ratio,
        self._final_y[1] * initial_ratio,
      )
      self._initialized = True
      self._window = _CompletedEpisodeTrackingWindow(min_completed_episodes)

    assert self._window is not None
    score, window_complete = self._window.add(env, env_ids, reward_name)
    if window_complete:
      if score >= tracking_ratio:
        self._successful_windows += 1
      else:
        self._successful_windows = 0
      if self._successful_windows >= consecutive_windows:
        self._successful_windows = 0
        x_lo, x_hi = command_cfg.ranges.lin_vel_x
        y_lo, y_hi = command_cfg.ranges.lin_vel_y
        command_cfg.ranges.lin_vel_x = (
          max(self._final_x[0], x_lo - increment),
          min(self._final_x[1], x_hi + increment),
        )
        command_cfg.ranges.lin_vel_y = (
          max(self._final_y[0], y_lo - increment),
          min(self._final_y[1], y_hi + increment),
        )

    return {
      "lin_vel_x_min": torch.tensor(command_cfg.ranges.lin_vel_x[0]),
      "lin_vel_x_max": torch.tensor(command_cfg.ranges.lin_vel_x[1]),
      "lin_vel_y_min": torch.tensor(command_cfg.ranges.lin_vel_y[0]),
      "lin_vel_y_max": torch.tensor(command_cfg.ranges.lin_vel_y[1]),
      "tracking_score": torch.tensor(score),
      "completed_episodes": torch.tensor(self._window.last_count),
      "successful_windows": torch.tensor(self._successful_windows),
    }


class performance_reward_weight:
  """Move a penalty toward a target only while velocity tracking stays healthy."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    term_name = cfg.params["reward_name"]
    self._term_cfg = env.reward_manager.get_term_cfg(term_name)
    self._initial_weight = self._term_cfg.weight
    self._last_window = 0
    self._window: _CompletedEpisodeTrackingWindow | None = None
    self._successful_windows = 0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice,
    reward_name: str,
    target_weight: float,
    tracking_reward_name: str = "track_linear_velocity",
    tracking_ratio: float = 0.8,
    step_ratio: float = 0.1,
    min_completed_episodes: int = 256,
    consecutive_windows: int = 2,
  ) -> dict[str, torch.Tensor]:
    del reward_name
    if not 0.0 < step_ratio <= 1.0:
      raise ValueError("step_ratio must be in (0, 1]")
    if consecutive_windows <= 0:
      raise ValueError("consecutive_windows must be positive")
    if self._window is None:
      self._window = _CompletedEpisodeTrackingWindow(min_completed_episodes)
    score, window_complete = self._window.add(env, env_ids, tracking_reward_name)
    if window_complete:
      desired: float | None = None
      if score >= tracking_ratio:
        self._successful_windows += 1
        if self._successful_windows >= consecutive_windows:
          desired = target_weight
          self._successful_windows = 0
      elif score < 0.7 * tracking_ratio:
        self._successful_windows = 0
        desired = self._initial_weight
      else:
        self._successful_windows = 0
      if desired is not None:
        self._term_cfg.weight += (desired - self._term_cfg.weight) * step_ratio
    return {
      "weight": torch.tensor(self._term_cfg.weight),
      "tracking_score": torch.tensor(score),
      "completed_episodes": torch.tensor(self._window.last_count),
      "successful_windows": torch.tensor(self._successful_windows),
    }

  def state_dict(self) -> _PerformanceRewardState:
    return {
      "weight": float(self._term_cfg.weight),
      "successful_windows": self._successful_windows,
      "window": self._window.state_dict() if self._window is not None else None,
    }

  def load_state_dict(self, state: _PerformanceRewardState) -> None:
    self._term_cfg.weight = state["weight"]
    self._successful_windows = state["successful_windows"]
    window_state = state["window"]
    if window_state is not None:
      self._window = _CompletedEpisodeTrackingWindow(
        window_state["min_completed_episodes"]
      )
      self._window.load_state_dict(window_state)


class stair_success_terrain_levels:
  """Global, success-gated difficulty for a known linear stair course."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    del env
    self.level = int(cfg.params.get("initial_level", 0))
    self.successes = 0
    self.episodes = 0
    self.successful_windows = 0
    self.last_success_ratio = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice,
    command_name: str,
    stair_terrain_names: tuple[str, ...],
    graded_terrain_names: tuple[str, ...],
    step_height_levels: tuple[float, ...],
    num_steps: int,
    goal_distance: float,
    num_steps_by_level: tuple[int, ...] = (),
    goal_distances_by_level: tuple[float, ...] = (),
    height_sensor_name: str | None = None,
    success_termination_names: tuple[str, ...] = (),
    initial_level: int = 0,
    window_episodes: int = 256,
    promote_ratio: float = 0.7,
    demote_ratio: float = 0.4,
    consecutive_windows: int = 2,
    replay_lower_ratio: float = 0.2,
    height_tolerance: float = 0.002,
    asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
  ) -> dict[str, torch.Tensor]:
    del command_name, initial_level
    if len(step_height_levels) == 0:
      raise ValueError("step_height_levels must not be empty")
    if num_steps_by_level and len(num_steps_by_level) != len(step_height_levels):
      raise ValueError("num_steps_by_level must match step_height_levels")
    if goal_distances_by_level and len(goal_distances_by_level) != len(
      step_height_levels
    ):
      raise ValueError("goal_distances_by_level must match step_height_levels")
    if window_episodes <= 0 or consecutive_windows <= 0:
      raise ValueError("window sizes must be positive")
    if not 0.0 <= demote_ratio < promote_ratio <= 1.0:
      raise ValueError("require 0 <= demote_ratio < promote_ratio <= 1")
    if not 0.0 <= replay_lower_ratio < 1.0:
      raise ValueError("replay_lower_ratio must be in [0, 1)")

    ids = _env_id_tensor(env, env_ids)
    terrain = env.scene.terrain
    assert terrain is not None and terrain.cfg.terrain_generator is not None
    generator = terrain.cfg.terrain_generator
    if generator.num_rows != len(step_height_levels):
      raise ValueError(
        "terrain num_rows must equal the number of discrete stair height levels"
      )
    names = tuple(generator.sub_terrains)
    missing = sorted(
      (set(stair_terrain_names) | set(graded_terrain_names)) - set(names)
    )
    if missing:
      raise ValueError(f"Unknown stair terrains {missing}; available: {names}")
    stair_type_ids = torch.tensor(
      [names.index(name) for name in stair_terrain_names], device=env.device
    )
    graded_type_ids = torch.tensor(
      [names.index(name) for name in graded_terrain_names], device=env.device
    )
    completed = env.episode_length_buf[ids] > 0
    graded = torch.isin(terrain.terrain_types[ids], graded_type_ids)
    sample = completed & graded
    if sample.any():
      asset: Entity = env.scene[asset_cfg.name]
      sample_ids = ids[sample]
      episode_starts = getattr(env, "_stair_episode_start_root_pos_w", None)
      if episode_starts is None:
        raise RuntimeError(
          "stair curriculum needs reset_root_state_uniform_by_terrain to record "
          "episode start positions"
        )
      displacement = asset.data.root_link_pos_w[sample_ids] - episode_starts[sample_ids]
      sample_levels = terrain.terrain_levels[sample_ids]
      heights = torch.tensor(step_height_levels, device=env.device)[sample_levels]
      required_steps = torch.full_like(heights, num_steps)
      if num_steps_by_level:
        required_steps = torch.tensor(
          num_steps_by_level, device=env.device, dtype=heights.dtype
        )[sample_levels]
      required_goal = torch.full_like(heights, goal_distance)
      if goal_distances_by_level:
        required_goal = torch.tensor(
          goal_distances_by_level, device=env.device, dtype=heights.dtype
        )[sample_levels]
      reached_goal = displacement[:, 0] >= required_goal
      # Never let the tolerance make the test vacuous. The default used to be 0.03,
      # larger than the 0.01-0.02 m risers this curriculum starts on, so
      # ``target_height`` went negative and every episode counted as a climb; and it
      # disagreed with ``stair_acquisition_goal_reached``'s own 0.002 default, so the
      # promotion test and the success termination could reach opposite verdicts on
      # the same episode. Half a riser is the floor.
      target_height = torch.clamp_min(
        required_steps * heights - height_tolerance, 0.5 * heights
      )
      # Feet, not body -- see ``stair_acquisition_goal_reached``, which this promotion
      # test has to agree with. Reading the climb off ``displacement[:, 2]`` made the two
      # disagree and pinned the level at 0 for every run since the reward rebuild.
      if height_sensor_name is None:
        raise ValueError(
          "stair_success_terrain_levels needs height_sensor_name to measure the climb"
        )
      height_sensor = env.scene[height_sensor_name]
      assert isinstance(height_sensor, TerrainHeightSensor)
      ground_z = (
        height_sensor.data.frame_pos_w[sample_ids, :, 2]
        - height_sensor.data.heights[sample_ids]
      )
      support_z = torch.topk(ground_z, k=2, dim=1).values[:, 1]
      support_gain = support_z - env.scene.env_origins[sample_ids, 2]
      climbed = support_gain >= target_height
      survived = ~env.termination_manager.terminated[sample_ids]
      for term_name in env.termination_manager.active_terms:
        term_cfg = env.termination_manager.get_term_cfg(term_name)
        if (
          term_cfg.time_out
          and term_name != "time_out"
          and term_name not in success_termination_names
        ):
          survived &= ~env.termination_manager.get_term(term_name)[sample_ids]
      succeeded = reached_goal & climbed & survived
      self.successes += int(succeeded.sum().item())
      self.episodes += sample_ids.numel()

    if self.episodes >= window_episodes:
      self.last_success_ratio = self.successes / self.episodes
      if self.last_success_ratio >= promote_ratio:
        self.successful_windows += 1
        if self.successful_windows >= consecutive_windows:
          self.level = min(self.level + 1, len(step_height_levels) - 1)
          self.successful_windows = 0
      elif self.last_success_ratio < demote_ratio:
        self.level = max(self.level - 1, 0)
        self.successful_windows = 0
      else:
        self.successful_windows = 0
      self.successes = 0
      self.episodes = 0

    # Apply the global difficulty to every newly-reset environment. Stair
    # courses retain 20% lower-level replay after promotion.
    next_levels = torch.full_like(terrain.terrain_levels[ids], self.level)
    stair_mask = torch.isin(terrain.terrain_types[ids], stair_type_ids)
    if self.level > 0 and stair_mask.any() and replay_lower_ratio > 0.0:
      replay = (
        torch.rand(ids.numel(), device=env.device) < replay_lower_ratio
      ) & stair_mask
      next_levels[replay] = torch.randint(
        0, self.level, (int(replay.sum().item()),), device=env.device
      )
    terrain.terrain_levels[ids] = next_levels
    assert terrain.terrain_origins is not None and terrain.env_origins is not None
    terrain.env_origins[ids] = terrain.terrain_origins[
      next_levels, terrain.terrain_types[ids]
    ]

    result = _terrain_level_stats(terrain, generator)
    result.update(
      {
        "global_level": torch.tensor(self.level),
        "stair_height": torch.tensor(step_height_levels[self.level]),
        "required_risers": torch.tensor(
          num_steps_by_level[self.level] if num_steps_by_level else num_steps
        ),
        "success_ratio": torch.tensor(self.last_success_ratio),
        "window_episodes": torch.tensor(self.episodes),
        "successful_windows": torch.tensor(self.successful_windows),
      }
    )
    return result

  def state_dict(self) -> dict[str, int | float]:
    return {
      "level": self.level,
      "successes": self.successes,
      "episodes": self.episodes,
      "successful_windows": self.successful_windows,
      "last_success_ratio": self.last_success_ratio,
    }

  def load_state_dict(self, state: dict[str, int | float]) -> None:
    self.level = int(state["level"])
    self.successes = int(state["successes"])
    self.episodes = int(state["episodes"])
    self.successful_windows = int(state["successful_windows"])
    self.last_success_ratio = float(state["last_success_ratio"])


class VelocityStage(TypedDict):
  step: int
  lin_vel_x: tuple[float, float] | None
  lin_vel_y: tuple[float, float] | None
  ang_vel_z: tuple[float, float] | None


class PushStage(TypedDict):
  step: int
  interval_range_s: tuple[float, float]
  velocity_range: dict[str, tuple[float, float]]


class PaperDomainRandomizationStage(TypedDict):
  """One fixed stage of the HIM paper disturbance curriculum."""

  step: int
  body_mass_scale: tuple[float, float]
  link_mass_scale: tuple[float, float]
  payload_mass: tuple[float, float]
  com_offset: tuple[float, float]
  friction: tuple[float, float]
  restitution: tuple[float, float]
  motor_strength: tuple[float, float]
  pd_gain_scale: tuple[float, float]
  initial_joint_scale: tuple[float, float]
  delay_steps: tuple[int, int]
  external_force: tuple[float, float]


def paper_domain_randomization_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice,
  stages: list[PaperDomainRandomizationStage],
) -> dict[str, torch.Tensor]:
  """Advance reset-time disturbance ranges on a fixed iteration schedule.

  The curriculum manager runs before reset events, so an environment resetting
  at a stage boundary is immediately sampled from the new distribution. Model
  randomizers themselves read compile-time defaults, preventing mass and gain
  changes from accumulating over successive episodes.
  """
  # All ranges are global; reset events still sample each env independently.
  del env_ids
  if not stages:
    raise ValueError("domain randomization stages must not be empty")
  if stages[0]["step"] != 0:
    raise ValueError("the first domain randomization stage must start at step zero")
  if any(
    current["step"] >= following["step"]
    for current, following in zip(stages, stages[1:], strict=False)
  ):
    raise ValueError("domain randomization stage steps must be strictly increasing")

  stage_index = 0
  stage = stages[0]
  for index, candidate in enumerate(stages):
    if env.common_step_counter >= candidate["step"]:
      stage_index = index
      stage = candidate

  def event(name: str):
    return env.event_manager.get_term_cfg(name)

  event("foot_friction").params["ranges"] = stage["friction"]
  event("foot_restitution").params["restitution_range"] = stage["restitution"]
  event("base_mass_payload").params.update(
    mass_scale_range=stage["body_mass_scale"],
    payload_mass_range=stage["payload_mass"],
  )
  link_scale = stage["link_mass_scale"]
  event("randomize_link_mass").params["alpha_range"] = (
    0.5 * math.log(link_scale[0]),
    0.5 * math.log(link_scale[1]),
  )
  event("base_com").params["ranges"] = {axis: stage["com_offset"] for axis in range(3)}
  event("actuator_gains").params.update(
    kp_range=stage["pd_gain_scale"],
    kd_range=stage["pd_gain_scale"],
  )
  event("motor_strength").params["strength_range"] = stage["motor_strength"]
  event("reset_robot_joints").params["position_scale_range"] = stage[
    "initial_joint_scale"
  ]
  event("external_force").params["force_range"] = stage["external_force"]

  robot = env.scene["robot"]
  delay_min, delay_max = stage["delay_steps"]
  for actuator in robot.actuators:
    actuator.set_delay_range(delay_min, delay_max)

  return {
    "stage": torch.tensor(stage_index),
    "friction_max": torch.tensor(stage["friction"][1]),
    "force_max": torch.tensor(stage["external_force"][1]),
    "delay_max": torch.tensor(delay_max),
  }


def push_event_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice,
  event_name: str,
  stages: list[PushStage],
) -> dict[str, torch.Tensor]:
  """Increase push frequency and strength only after locomotion is learned."""
  del env_ids  # Global event configuration, not per-environment state.
  event_cfg = env.event_manager.get_term_cfg(event_name)
  for stage in stages:
    if env.common_step_counter >= stage["step"]:
      event_cfg.interval_range_s = stage["interval_range_s"]
      event_cfg.params["velocity_range"] = stage["velocity_range"]

  assert event_cfg.interval_range_s is not None
  velocity_range = cast(
    dict[str, tuple[float, float]], event_cfg.params["velocity_range"]
  )
  max_velocity = max(
    abs(bound) for bounds in velocity_range.values() for bound in bounds
  )
  return {
    "interval_min": torch.tensor(event_cfg.interval_range_s[0]),
    "max_velocity": torch.tensor(max_velocity),
  }


def terrain_levels_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
  hold_on_reverse_command: bool = False,
) -> dict[str, torch.Tensor]:
  """Promote on crossing half a sub-terrain, demote on covering less than half
  the commanded distance.

  ``hold_on_reverse_command`` freezes the level of envs whose commanded
  ``lin_vel_x`` is negative. On a directional terrain -- a stair column, where
  the spawn origin sits at the bottom of the pit and every heading climbs --
  reversing up the steps is a different skill from climbing them forwards, and
  it is measured against the same fixed distance. Grading the column on those
  episodes drags the level down to what the harder direction can reach.
  """
  asset: Entity = env.scene[asset_cfg.name]

  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  command = env.command_manager.get_command(command_name)
  assert command is not None

  # Compute the distance the robot walked.
  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2],
    dim=1,
  )

  # Robots that walked far enough progress to harder terrains.
  move_up = distance > terrain_generator.size[0] / 2

  # Robots that walked less than half of their required distance go to
  # simpler terrains.
  move_down = (
    distance < torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
  )
  move_down *= ~move_up

  # Neither direction, so a reverse episode does not move the level at all.
  if hold_on_reverse_command:
    forward = command[env_ids, 0] >= 0.0
    move_up &= forward
    move_down &= forward

  # On the initial reset (before any env step) the robot is still at its spawn
  # pose rather than a walked-to position, so ``distance`` is meaningless and
  # would spuriously promote every env from level 0 to 1, ignoring
  # ``max_init_terrain_level``. Freeze levels on that first reset.
  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)

  # Update terrain levels.
  terrain.update_env_origins(env_ids, move_up, move_down)

  return _terrain_level_stats(terrain, terrain_generator)


def terrain_levels_vel_bounded(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
  demote_fraction: float = 0.4,
) -> dict[str, torch.Tensor]:
  """Promote after half a tile and cap the commanded-distance demotion bar."""
  if not 0.0 < demote_fraction <= 0.5:
    raise ValueError("demote_fraction must be in (0, 0.5]")
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None
  generator = terrain.cfg.terrain_generator
  assert generator is not None
  command = env.command_manager.get_command(command_name)
  assert command is not None

  distance = torch.linalg.vector_norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2],
    dim=1,
  )
  tile_size = generator.size[0]
  move_up = distance > tile_size / 2.0
  required = (
    torch.linalg.vector_norm(command[env_ids, :2], dim=1)
    * env.max_episode_length_s
    * 0.5
  )
  move_down = distance < required.clamp(max=tile_size * demote_fraction)
  move_down &= ~move_up
  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)

  terrain.update_env_origins(env_ids, move_up, move_down)
  result = _terrain_level_stats(terrain, generator)
  result["move_up_frac"] = move_up.float().mean()
  result["move_down_frac"] = move_down.float().mean()
  result["distance"] = distance.mean()
  return result


def terrain_levels_command_ratio(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
  move_up_ratio: float = 0.4,
  move_down_ratio: float = 0.2,
  min_command_speed: float = 0.2,
  require_time_out: bool = True,
  promote_distance_cap: float | None = None,
  exclude_promote_terms: tuple[str, ...] = ("sim_blowup", "nan_state"),
  demote_on_fall_before_s: float | None = None,
  stair_terrain_names: tuple[str, ...] = (),
  ground_sensor_name: str | None = None,
  stair_promote_steps: float = 3.0,
  stair_demote_steps: float = 1.0,
  stair_min_step_height: float = 0.02,
) -> dict[str, torch.Tensor]:
  """Terrain-level curriculum driven by the achieved fraction of the command.

  :func:`terrain_levels_vel` compares net displacement against a fixed distance
  (half a sub-terrain) to promote and against ``|cmd| * full episode length`` to
  demote. This term instead normalizes displacement by what the command asked
  for over the time the robot survived::

      ratio = distance / (|cmd_xy| * elapsed_time)

  Three consequences:

  * **Slow commands can still promote.** Under a fixed threshold an env
    commanded below ``size / (2 * episode_length)`` can never promote however
    well it tracks.
  * **Short episodes are not punished twice.** A robot that falls at 5 s covers
    little ground by construction, and the fall is already penalized by the
    reward. ``require_time_out`` still withholds promotion from it.
  * **There is a hold band.** With ``move_down_ratio < move_up_ratio`` an env in
    between holds its level. A single threshold makes the level a random walk
    needing P(up) > 0.5 just to hold station.

  Envs commanded below ``min_command_speed`` neither promote nor demote.

  Three qualifications on the ratio:

  * ``promote_distance_cap`` bounds the promotion distance (default: half a
    sub-terrain, the threshold ``terrain_levels_vel`` uses). Nothing terminates
    on leaving a sub-terrain, so without it a fast command must be carried onto
    neighbouring patches and the graded level stops matching the ground.
  * ``exclude_promote_terms`` names terminations that must never promote. Blow-up
    guards are flagged ``time_out=True`` so the value function bootstraps through
    them, which also passes the ``require_time_out`` check, and a launched
    robot's large distance over a short ``elapsed`` reads as a promotion.
  * ``demote_on_fall_before_s`` demotes an env that fell before the given episode
    time. Off by default: at the ~40% fall rate measured while a flat-trained
    policy explores levels 3-4, demoting on every fall drives the net level drift
    to -0.29. Enable it if levels climb while the fall rate climbs with them.

  ``stair_terrain_names`` replaces the distance test with a height test on the
  named pyramid-stair columns, for rows whose riser is at least
  ``stair_min_step_height``. Displacement says nothing on a pyramid: the robot
  spawns on a flat platform, so with a 3 m platform a Pineapple V2 policy that
  stopped at the first riser still covered 1.5 m, which promoted it at slow
  commands and held its level at 0.5 m/s. Measured on fixed pits, it then
  cleared 3 cm risers 24% of the time while its curriculum level read ~6.6 cm.
  The height test counts risers traversed as ``|ground under the wheels - spawn
  platform height| / riser``, read from ``ground_sensor_name`` (a
  ``TerrainHeightSensor`` on the wheel / foot sites). It works for both the
  upright (descent) and inverted (ascent) pyramids. An env promotes at
  ``stair_promote_steps`` risers, under the same time-out and exclusion rules as
  the distance test, and demotes below ``stair_demote_steps`` whether it timed
  out or fell. Rows below ``stair_min_step_height`` (the near-flat first rows)
  keep the distance test.
  """
  asset: Entity = env.scene[asset_cfg.name]

  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  command = env.command_manager.get_command(command_name)
  assert command is not None

  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2],
    dim=1,
  )
  command_speed = torch.norm(command[env_ids, :2], dim=1)
  elapsed = env.episode_length_buf[env_ids].float() * env.step_dt
  target = command_speed * elapsed

  eligible = command_speed > min_command_speed

  cap = (
    promote_distance_cap
    if promote_distance_cap is not None
    else terrain_generator.size[0] / 2
  )
  promote_distance = (move_up_ratio * target).clamp(max=cap)

  move_up = (distance > promote_distance) & eligible
  if require_time_out:
    move_up &= env.termination_manager.time_outs[env_ids]
  for term_name in exclude_promote_terms:
    if term_name in env.termination_manager.active_terms:
      move_up &= ~env.termination_manager.get_term(term_name)[env_ids]

  move_down = (distance < move_down_ratio * target) & eligible
  if demote_on_fall_before_s is not None:
    fell = ~env.termination_manager.time_outs[env_ids]
    move_down |= fell & (elapsed < demote_on_fall_before_s) & eligible
  move_down &= ~move_up

  stair_steps = graded = None
  if stair_terrain_names:
    stair_steps, graded = _stair_steps_traversed(
      env, env_ids, stair_terrain_names, ground_sensor_name, stair_min_step_height
    )
    stair_up = (stair_steps >= stair_promote_steps) & eligible
    if require_time_out:
      stair_up &= env.termination_manager.time_outs[env_ids]
    for term_name in exclude_promote_terms:
      if term_name in env.termination_manager.active_terms:
        stair_up &= ~env.termination_manager.get_term(term_name)[env_ids]
    stair_down = (stair_steps < stair_demote_steps) & eligible & ~stair_up
    move_up = torch.where(graded, stair_up, move_up)
    move_down = torch.where(graded, stair_down, move_down)

  # Same initial-reset guard as ``terrain_levels_vel``: before any env step the
  # robot sits at its spawn pose, so ``distance`` measures the offset to the
  # env origin rather than anything walked. Here ``elapsed`` is also 0, which
  # makes ``target`` 0 and sends every eligible env up a level regardless of
  # ``max_init_terrain_level``.
  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)

  terrain.update_env_origins(env_ids, move_up, move_down)

  result = _terrain_level_stats(terrain, terrain_generator)
  if stair_steps is not None and graded is not None and graded.any():
    result["stair_steps_traversed"] = stair_steps[graded].mean()
  # The quantities the thresholds are tuned against, logged so they do not have
  # to be re-derived from a separate rollout.
  result["move_up_frac"] = move_up.float().mean()
  result["move_down_frac"] = move_down.float().mean()
  result["distance"] = distance.mean()
  if eligible.any():
    ratio = distance[eligible] / target[eligible].clamp(min=1e-3)
    result["achieved_ratio"] = ratio.mean()

  return result


def _stair_steps_traversed(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  stair_terrain_names: tuple[str, ...],
  ground_sensor_name: str | None,
  min_step_height: float,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Risers traversed since spawn, and which envs the height test applies to.

  Returns ``(steps, graded)`` for ``env_ids``: ``steps`` is the height of the
  ground under the sensor frames relative to the spawn platform, in risers of
  the env's own row; ``graded`` marks envs on one of ``stair_terrain_names``
  whose row has a riser of at least ``min_step_height``. Names absent from the
  generator are ignored, so evaluation configs with a reduced terrain set work.
  """
  if ground_sensor_name is None:
    raise ValueError("stair_terrain_names requires ground_sensor_name.")
  terrain = env.scene.terrain
  assert terrain is not None
  generator = terrain.cfg.terrain_generator
  assert generator is not None
  names = list(generator.sub_terrains)
  num_rows = generator.num_rows
  lower, upper = generator.difficulty_range
  rows = torch.arange(num_rows, device=env.device, dtype=torch.float32)
  difficulty = lower + (upper - lower) * rows / max(num_rows - 1, 1)
  # [num sub-terrains, num rows]; 0 where the height test does not apply.
  riser = torch.zeros(len(names), num_rows, device=env.device)
  for name in stair_terrain_names:
    if name not in names:
      continue
    low, high = generator.sub_terrains[name].step_height_range  # type: ignore[attr-defined]
    riser[names.index(name)] = low + (high - low) * difficulty
  types = terrain.terrain_types[env_ids]
  levels = terrain.terrain_levels[env_ids].clamp(0, num_rows - 1)
  if not generator.curriculum:
    # A tile's ``terrain_types`` is its grid column here, not its sub-terrain.
    none = torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
    return torch.zeros(len(env_ids), device=env.device), none
  step_height = riser[types.clamp(0, len(names) - 1), levels]
  graded = step_height >= min_step_height

  sensor = env.scene[ground_sensor_name]
  ground = (sensor.data.frame_pos_w[..., 2] - sensor.data.heights)[env_ids].mean(-1)
  rise = (ground - env.scene.env_origins[env_ids, 2]).abs()
  steps = torch.where(graded, rise / step_height.clamp(min=1e-6), 0.0)
  return steps, graded


def terrain_levels_command_progress(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  move_up_ratio: float = 0.8,
  move_down_ratio: float = 0.55,
  min_command_distance: float = 1.0,
  require_time_out: bool = True,
  exclude_promote_terms: tuple[str, ...] = ("sim_blowup", "nan_state"),
  demote_on_fall_before_s: float | None = None,
) -> dict[str, torch.Tensor]:
  """Terrain-level curriculum scored by tracked fraction of the commanded path.

  Use this instead of :func:`terrain_levels_command_ratio` whenever the command
  space is omnidirectional. That term scores::

      ratio = ||net displacement from env origin|| / (|cmd_xy| * elapsed)

  which silently breaks once the command is not forward-only. A signed
  ``lin_vel_x`` resampled mid-episode sends a correctly-tracking robot back
  toward its origin, and a yaw command curls the path into an arc that does the
  same. Monte-Carlo over the deployable command ranges (``lin_vel_x`` +-0.8,
  ``lin_vel_y`` +-0.5, ``ang_vel_z`` +-0.8, resampled every 10 s in a 20 s
  episode) gives a *perfect* tracker a mean ratio of 0.391 -- under the 0.55
  demote threshold, promoting only 7.6% of the time. Worse, the metric improves
  as yaw compliance drops, because ignoring the yaw command makes the path
  straighter: it pays the policy to disobey.

  This term ratios the two integrals the command actually asked for::

      ratio = integral(dot(v_xy_yawframe, cmd_dir) dt) / integral(|cmd_xy| dt)

  For a perfect tracker ``dot(v, cmd_dir) == |cmd|`` at every step, so the ratio
  is exactly 1.0 by construction -- independent of resampling, sign reversal and
  yaw-induced curvature. ``move_up_ratio``/``move_down_ratio`` therefore read
  directly as "tracked this fraction of the commanded distance".

  Both integrals are accumulated by the
  :class:`~mjlab.envs.mdp.metrics.command_aligned_progress_integral` metrics term,
  which must be registered in ``cfg.metrics``; this term raises if it is missing
  rather than silently scoring zero. ``min_command_distance`` replaces the other
  term's ``min_command_speed``: an env whose commanded path was shorter than this
  neither promotes nor demotes, which also covers standing and near-standing
  envs without needing a separate speed gate. ``promote_distance_cap`` has no
  analogue here -- the ratio is already normalized, so there is no unbounded
  distance to clamp.
  """
  if not 0.0 < move_down_ratio <= move_up_ratio:
    raise ValueError("require 0 < move_down_ratio <= move_up_ratio")
  if min_command_distance <= 0.0:
    raise ValueError("min_command_distance must be positive")

  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  progress_sum = getattr(env, "_command_progress_sum", None)
  target_sum = getattr(env, "_command_target_sum", None)
  if progress_sum is None or target_sum is None:
    raise RuntimeError(
      "terrain_levels_command_progress requires the "
      "'command_aligned_progress_integral' metrics term to be registered; "
      "without it the command-path integrals are never accumulated."
    )

  progress = progress_sum[env_ids]
  target = target_sum[env_ids]
  eligible = target > min_command_distance
  ratio = progress / target.clamp(min=1.0e-3)

  move_up = (ratio > move_up_ratio) & eligible
  if require_time_out:
    move_up &= env.termination_manager.time_outs[env_ids]
  for term_name in exclude_promote_terms:
    if term_name in env.termination_manager.active_terms:
      move_up &= ~env.termination_manager.get_term(term_name)[env_ids]

  move_down = (ratio < move_down_ratio) & eligible
  if demote_on_fall_before_s is not None:
    elapsed = env.episode_length_buf[env_ids].float() * env.step_dt
    fell = ~env.termination_manager.time_outs[env_ids]
    move_down |= fell & (elapsed < demote_on_fall_before_s) & eligible
  move_down &= ~move_up

  # Same initial-reset guard as the sibling terms: before any env step the
  # integrals are still zero, so every env would read as a total tracking
  # failure and demote regardless of ``max_init_terrain_level``.
  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)

  terrain.update_env_origins(env_ids, move_up, move_down)

  result = _terrain_level_stats(terrain, terrain_generator)
  # Logged under the same keys as ``terrain_levels_command_ratio`` so runs using
  # either term stay directly comparable.
  result["move_up_frac"] = move_up.float().mean()
  result["move_down_frac"] = move_down.float().mean()
  result["distance"] = progress.mean()
  if eligible.any():
    result["achieved_ratio"] = ratio[eligible].mean()
  result.update(
    _column_ratio_ema(env, terrain, terrain_generator, env_ids, ratio, eligible)
  )

  return result


def _column_ratio_ema(
  env: ManagerBasedRlEnv,
  terrain: TerrainEntity,
  terrain_generator: TerrainGeneratorCfg,
  env_ids: torch.Tensor,
  ratio: torch.Tensor,
  eligible: torch.Tensor,
  decay: float = 0.99,
) -> dict[str, torch.Tensor]:
  """Per-sub-terrain tracked-path ratio, exponentially smoothed.

  The overall ``achieved_ratio`` cannot say *where* tracking is failing, and the per-column
  terrain level cannot either -- on a wrapping curriculum every column sits at the same
  wrap equilibrium whether it is flat ground or a 0.15 m riser. So a run has no scalar that
  distinguishes "the stair column is failing" from "everything is fine", which is exactly
  the ambiguity that made several readings of this task guesswork.

  Smoothed because the raw per-iteration figure is unusable: only ~25-70 envs reset per
  iteration, split across five columns, so an instantaneous per-column mean is 5-20 samples.
  The EMA state lives on ``env``, the same place ``command_aligned_progress_integral`` keeps
  its integrals.
  """
  names = list(terrain_generator.sub_terrains.keys())
  terrain_origins = terrain.terrain_origins
  assert terrain_origins is not None
  if terrain_origins.shape[1] != len(names):
    return {}
  # Type-checked rather than ``or {}``: the attribute is created lazily on an env we do not
  # own, so anything could be there on the first call.
  state = getattr(env, "_terrain_column_ratio_ema", None)
  if not isinstance(state, dict):
    state = {}
  types = terrain.terrain_types[env_ids]
  out: dict[str, torch.Tensor] = {}
  for i, name in enumerate(names):
    mask = eligible & (types == i)
    if mask.any():
      sample = float(ratio[mask].mean())
      previous = state.get(name)
      state[name] = (
        sample if previous is None else decay * previous + (1.0 - decay) * sample
      )
    if name in state:
      out[f"{name}_ratio"] = torch.tensor(state[name], device=ratio.device)
  env._terrain_column_ratio_ema = state  # type: ignore[attr-defined]
  return out


def _terrain_level_stats(
  terrain: TerrainEntity, terrain_generator: TerrainGeneratorCfg
) -> dict[str, torch.Tensor]:
  """Mean/max terrain level overall and per sub-terrain type."""
  levels = terrain.terrain_levels.float()
  # In curriculum mode num_cols == num_terrains (one column per type),
  # so the column index directly maps to the sub-terrain name.
  sub_terrain_names = list(terrain_generator.sub_terrains.keys())
  terrain_origins = terrain.terrain_origins
  assert terrain_origins is not None
  num_rows, num_cols = terrain_origins.shape[:2]
  # The row count *is* ``TerrainEntity.max_terrain_level`` (terrain_entity.py sets it from
  # this same array's shape). Taken from here rather than the attribute so the function
  # depends on nothing it was not already given.
  top = num_rows - 1
  result: dict[str, torch.Tensor] = {
    "mean": torch.mean(levels),
    "max": torch.max(levels),
    # ``mean`` and ``max`` cannot tell a population spread across the rows from one stuck
    # partway up, and on a wrapping curriculum they are both nearly constant. When an env
    # promotes off the top, ``TerrainEntity.update_env_origins`` reassigns it to a uniformly
    # random level, so the steady state is ``pi_j ~ (j+1)`` with mean ``2*(rows-1)/3``
    # *independent of the promotion rate* -- for 7 rows that is 4.0 whether the policy
    # promotes on every episode or one in five. ``max`` is likewise saturated: with 25% of
    # envs at the top row, the chance none is there is about 1e-128 at 1024 envs.
    #
    # These two separate the cases. Under the wrap: std = sqrt(3) = 1.73, frac_at_max =
    # 0.25. For a population genuinely stuck at one level: both near zero.
    "std": (
      torch.std(levels) if levels.numel() > 1 else torch.zeros((), device=levels.device)
    ),
    "frac_at_max": (terrain.terrain_levels == top).float().mean(),
  }

  if num_cols == len(sub_terrain_names):
    types = terrain.terrain_types
    for i, name in enumerate(sub_terrain_names):
      mask = types == i
      if mask.any():
        result[name] = torch.mean(levels[mask])

  return result


def commands_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  velocity_stages: list[VelocityStage],
) -> dict[str, torch.Tensor]:
  del env_ids  # Unused.
  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None
  cfg = cast(UniformVelocityCommandCfg, command_term.cfg)
  for stage in velocity_stages:
    if env.common_step_counter >= stage["step"]:
      if "lin_vel_x" in stage and stage["lin_vel_x"] is not None:
        cfg.ranges.lin_vel_x = stage["lin_vel_x"]
      if "lin_vel_y" in stage and stage["lin_vel_y"] is not None:
        cfg.ranges.lin_vel_y = stage["lin_vel_y"]
      if "ang_vel_z" in stage and stage["ang_vel_z"] is not None:
        cfg.ranges.ang_vel_z = stage["ang_vel_z"]
  return {
    "lin_vel_x_min": torch.tensor(cfg.ranges.lin_vel_x[0]),
    "lin_vel_x_max": torch.tensor(cfg.ranges.lin_vel_x[1]),
    "lin_vel_y_min": torch.tensor(cfg.ranges.lin_vel_y[0]),
    "lin_vel_y_max": torch.tensor(cfg.ranges.lin_vel_y[1]),
    "ang_vel_z_min": torch.tensor(cfg.ranges.ang_vel_z[0]),
    "ang_vel_z_max": torch.tensor(cfg.ranges.ang_vel_z[1]),
  }
