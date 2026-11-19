"""Tests for reward and locomotion curricula."""

import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest
import torch

from mjlab.envs.mdp.curriculums import reward_curriculum, termination_curriculum
from mjlab.managers.curriculum_manager import CurriculumManager, CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor
from mjlab.tasks.velocity.mdp.curriculums import (
  PaperDomainRandomizationStage,
  PushStage,
  command_levels_lin_vel,
  paper_domain_randomization_curriculum,
  performance_reward_weight,
  push_event_curriculum,
  stair_success_terrain_levels,
)


def _height_sensor(frame_z: torch.Tensor, clearance: torch.Tensor):
  """Mocked foot height sensor: ground under each foot is ``frame_z - clearance``."""
  sensor = MagicMock(spec=TerrainHeightSensor)
  sensor.__class__ = TerrainHeightSensor  # pyright: ignore[reportAttributeAccessIssue]
  sensor.data.heights = clearance
  sensor.data.frame_pos_w = torch.stack(
    [torch.zeros_like(frame_z), torch.zeros_like(frame_z), frame_z], dim=-1
  )
  return sensor


def _reward_func(env):
  return torch.ones(env.num_envs)


def _termination_func(env):
  return torch.zeros(env.num_envs, dtype=torch.bool)


def _make_reward_cfg(
  weight: float = 1.0,
  params: dict | None = None,
) -> RewardTermCfg:
  return RewardTermCfg(
    func=_reward_func,
    weight=weight,
    params=params if params is not None else {"std": 0.5, "scale": 1.0},
  )


def _make_termination_cfg(
  params: dict | None = None,
) -> TerminationTermCfg:
  return TerminationTermCfg(
    func=_termination_func,
    params=params if params is not None else {"threshold": float("inf")},
  )


def _build_reward(env, reward_name, stages):
  params = {"reward_name": reward_name, "stages": stages}
  cfg = CurriculumTermCfg(func=reward_curriculum, params=params)
  instance = reward_curriculum(cfg, env)
  return instance(env, env_ids=torch.tensor([0, 1]), **params)


def _build_termination(env, termination_name, stages):
  params = {"termination_name": termination_name, "stages": stages}
  cfg = CurriculumTermCfg(func=termination_curriculum, params=params)
  instance = termination_curriculum(cfg, env)
  return instance(env, env_ids=torch.tensor([0, 1]), **params)


def _make_reward_env(step_counter, reward_cfg):
  env = Mock()
  env.common_step_counter = step_counter
  env.reward_manager.get_term_cfg.return_value = reward_cfg
  return env


def _make_termination_env(step_counter, term_cfg):
  env = Mock()
  env.common_step_counter = step_counter
  env.termination_manager.get_term_cfg.return_value = term_cfg
  return env


# Reward: weight


def test_reward_weight_unchanged_before_threshold():
  rc = _make_reward_cfg()
  env = _make_reward_env(0, rc)
  _build_reward(env, "r", [{"step": 100, "weight": 2.0}])
  assert rc.weight == pytest.approx(1.0)


def test_reward_weight_applied_at_threshold():
  rc = _make_reward_cfg()
  env = _make_reward_env(100, rc)
  _build_reward(env, "r", [{"step": 100, "weight": 2.0}])
  assert rc.weight == pytest.approx(2.0)


def test_reward_weight_later_stage_wins():
  rc = _make_reward_cfg()
  env = _make_reward_env(500, rc)
  _build_reward(
    env,
    "r",
    [
      {"step": 0, "weight": 0.5},
      {"step": 100, "weight": 1.5},
      {"step": 400, "weight": 3.0},
    ],
  )
  assert rc.weight == pytest.approx(3.0)


def test_reward_weight_partial_application():
  rc = _make_reward_cfg()
  env = _make_reward_env(150, rc)
  _build_reward(
    env,
    "r",
    [
      {"step": 100, "weight": 2.0},
      {"step": 200, "weight": 4.0},
    ],
  )
  assert rc.weight == pytest.approx(2.0)


def test_step_zero_applies_immediately():
  rc = _make_reward_cfg()
  env = _make_reward_env(0, rc)
  _build_reward(env, "r", [{"step": 0, "weight": 9.0}])
  assert rc.weight == pytest.approx(9.0)


def test_push_event_curriculum_applies_latest_stage():
  event_cfg = Mock()
  event_cfg.interval_range_s = (5.0, 10.0)
  event_cfg.params = {"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}}
  env = Mock()
  env.common_step_counter = 24_000
  env.event_manager.get_term_cfg.return_value = event_cfg
  stages: list[PushStage] = [
    {
      "step": 0,
      "interval_range_s": (5.0, 10.0),
      "velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)},
    },
    {
      "step": 24_000,
      "interval_range_s": (3.0, 6.0),
      "velocity_range": {"x": (-0.75, 0.75), "y": (-0.75, 0.75)},
    },
  ]

  state = push_event_curriculum(env, slice(None), "push_robot", stages)

  assert event_cfg.interval_range_s == (3.0, 6.0)
  assert event_cfg.params["velocity_range"] == {
    "x": (-0.75, 0.75),
    "y": (-0.75, 0.75),
  }
  assert state["interval_min"].item() == pytest.approx(3.0)
  assert state["max_velocity"].item() == pytest.approx(0.75)


def test_paper_domain_randomization_curriculum_switches_all_reset_ranges() -> None:
  names = (
    "foot_friction",
    "foot_restitution",
    "base_mass_payload",
    "randomize_link_mass",
    "base_com",
    "actuator_gains",
    "motor_strength",
    "reset_robot_joints",
    "external_force",
  )
  configs = {name: SimpleNamespace(params={}) for name in names}
  actuator = Mock()
  env = Mock()
  env.common_step_counter = 50_000
  env.event_manager.get_term_cfg.side_effect = configs.__getitem__
  env.scene = {"robot": SimpleNamespace(actuators=(actuator,))}
  stages: list[PaperDomainRandomizationStage] = [
    {
      "step": 0,
      "body_mass_scale": (0.95, 1.05),
      "link_mass_scale": (0.95, 1.05),
      "payload_mass": (-0.25, 0.5),
      "com_offset": (-0.02, 0.02),
      "friction": (0.6, 1.2),
      "restitution": (0.0, 0.2),
      "motor_strength": (0.95, 1.05),
      "pd_gain_scale": (0.95, 1.05),
      "initial_joint_scale": (0.9, 1.1),
      "delay_steps": (0, 1),
      "external_force": (-5.0, 5.0),
    },
    {
      "step": 50_000,
      "body_mass_scale": (0.9, 1.1),
      "link_mass_scale": (0.9, 1.1),
      "payload_mass": (-0.5, 1.5),
      "com_offset": (-0.05, 0.05),
      "friction": (0.4, 1.8),
      "restitution": (0.0, 0.5),
      "motor_strength": (0.9, 1.1),
      "pd_gain_scale": (0.9, 1.1),
      "initial_joint_scale": (0.75, 1.25),
      "delay_steps": (0, 2),
      "external_force": (-15.0, 15.0),
    },
  ]

  state = paper_domain_randomization_curriculum(env, slice(None), stages)

  assert configs["foot_friction"].params["ranges"] == (0.4, 1.8)
  assert configs["foot_restitution"].params["restitution_range"] == (0.0, 0.5)
  assert configs["base_mass_payload"].params == {
    "mass_scale_range": (0.9, 1.1),
    "payload_mass_range": (-0.5, 1.5),
  }
  alpha = configs["randomize_link_mass"].params["alpha_range"]
  assert tuple(math.exp(2.0 * value) for value in alpha) == pytest.approx((0.9, 1.1))
  assert configs["base_com"].params["ranges"] == {
    0: (-0.05, 0.05),
    1: (-0.05, 0.05),
    2: (-0.05, 0.05),
  }
  assert configs["actuator_gains"].params["kp_range"] == (0.9, 1.1)
  assert configs["actuator_gains"].params["kd_range"] == (0.9, 1.1)
  assert configs["motor_strength"].params["strength_range"] == (0.9, 1.1)
  assert configs["reset_robot_joints"].params["position_scale_range"] == (
    0.75,
    1.25,
  )
  assert configs["external_force"].params["force_range"] == (-15.0, 15.0)
  actuator.set_delay_range.assert_called_once_with(0, 2)
  assert state["stage"].item() == 1


def _make_tracking_curriculum_env() -> tuple[Mock, RewardTermCfg, RewardTermCfg]:
  tracking = _make_reward_cfg(weight=1.5)
  penalty = _make_reward_cfg(weight=-0.1)
  env = Mock()
  env.num_envs = 2
  env.device = "cpu"
  env.max_episode_length = 100
  env.max_episode_length_s = 20.0
  env.step_dt = 0.2
  env.episode_length_buf = torch.full((2,), 100, dtype=torch.long)
  env.common_step_counter = 0
  env.reward_manager.get_term_cfg.side_effect = lambda name: {
    "track": tracking,
    "penalty": penalty,
  }[name]
  env.reward_manager._episode_sums = {
    "track": torch.full((2,), 27.0),  # 90% of 20 s * weight 1.5.
    "penalty": torch.zeros(2),
  }
  return env, tracking, penalty


def test_performance_reward_weight_hardens_and_backs_off() -> None:
  env, _, penalty = _make_tracking_curriculum_env()
  params = {
    "reward_name": "penalty",
    "target_weight": -0.5,
    "tracking_reward_name": "track",
    "tracking_ratio": 0.8,
    "step_ratio": 0.1,
    "min_completed_episodes": 2,
    "consecutive_windows": 1,
  }
  cfg = CurriculumTermCfg(func=performance_reward_weight, params=params)
  term = performance_reward_weight(cfg, env)
  ids = torch.arange(2)

  env.common_step_counter = 100
  state = term(
    env,
    ids,
    reward_name="penalty",
    target_weight=-0.5,
    tracking_reward_name="track",
    tracking_ratio=0.8,
    step_ratio=0.1,
    min_completed_episodes=2,
    consecutive_windows=1,
  )
  assert penalty.weight == pytest.approx(-0.14)
  assert state["tracking_score"].item() == pytest.approx(0.9)

  env.reward_manager._episode_sums["track"].fill_(15.0)  # 50% < 56% rollback.
  env.common_step_counter = 200
  term(
    env,
    ids,
    reward_name="penalty",
    target_weight=-0.5,
    tracking_reward_name="track",
    tracking_ratio=0.8,
    step_ratio=0.1,
    min_completed_episodes=2,
    consecutive_windows=1,
  )
  assert penalty.weight == pytest.approx(-0.136)


def test_command_levels_start_half_range_then_expand_toward_full() -> None:
  env, _, _ = _make_tracking_curriculum_env()
  ranges = SimpleNamespace(lin_vel_x=(-1.0, 1.0), lin_vel_y=(-0.5, 0.5))
  command_term = SimpleNamespace(cfg=SimpleNamespace(ranges=ranges))
  env.command_manager.get_term.return_value = command_term
  params = {
    "command_name": "twist",
    "reward_name": "track",
    "initial_ratio": 0.5,
    "tracking_ratio": 0.8,
    "increment": 0.1,
    "min_completed_episodes": 2,
    "consecutive_windows": 1,
  }
  cfg = CurriculumTermCfg(func=command_levels_lin_vel, params=params)
  term = command_levels_lin_vel(cfg, env)
  ids = torch.arange(2)

  env.episode_length_buf.zero_()
  term(
    env,
    ids,
    command_name="twist",
    reward_name="track",
    initial_ratio=0.5,
    tracking_ratio=0.8,
    increment=0.1,
    min_completed_episodes=2,
    consecutive_windows=1,
  )
  assert ranges.lin_vel_x == pytest.approx((-0.5, 0.5))
  assert ranges.lin_vel_y == pytest.approx((-0.25, 0.25))

  env.common_step_counter = 100
  env.episode_length_buf.fill_(100)
  term(
    env,
    ids,
    command_name="twist",
    reward_name="track",
    initial_ratio=0.5,
    tracking_ratio=0.8,
    increment=0.1,
    min_completed_episodes=2,
    consecutive_windows=1,
  )
  assert ranges.lin_vel_x == pytest.approx((-0.6, 0.6))
  assert ranges.lin_vel_y == pytest.approx((-0.35, 0.35))


def test_command_curriculum_waits_for_complete_episode_aggregate() -> None:
  env, _, _ = _make_tracking_curriculum_env()
  ranges = SimpleNamespace(lin_vel_x=(-1.0, 1.0), lin_vel_y=(-0.5, 0.5))
  env.command_manager.get_term.return_value = SimpleNamespace(
    cfg=SimpleNamespace(ranges=ranges)
  )
  params = {
    "command_name": "twist",
    "reward_name": "track",
    "initial_ratio": 0.5,
    "tracking_ratio": 0.8,
    "increment": 0.1,
    "min_completed_episodes": 2,
    "consecutive_windows": 1,
  }
  cfg = CurriculumTermCfg(func=command_levels_lin_vel, params=params)
  term = command_levels_lin_vel(cfg, env)

  term(
    env,
    torch.tensor([0]),
    command_name="twist",
    reward_name="track",
    initial_ratio=0.5,
    tracking_ratio=0.8,
    increment=0.1,
    min_completed_episodes=2,
    consecutive_windows=1,
  )
  assert ranges.lin_vel_x == pytest.approx((-0.5, 0.5))
  term(
    env,
    torch.tensor([1]),
    command_name="twist",
    reward_name="track",
    initial_ratio=0.5,
    tracking_ratio=0.8,
    increment=0.1,
    min_completed_episodes=2,
    consecutive_windows=1,
  )
  assert ranges.lin_vel_x == pytest.approx((-0.6, 0.6))


def test_stair_success_uses_episode_displacement_not_absolute_root_height() -> None:
  """A normal 0.6 m spawn height must not count as climbing five risers."""
  generator = SimpleNamespace(
    num_rows=7,
    sub_terrains={"linear_stairs_up": SimpleNamespace()},
  )
  terrain = SimpleNamespace(
    cfg=SimpleNamespace(terrain_generator=generator),
    terrain_types=torch.zeros(2, dtype=torch.long),
    terrain_levels=torch.tensor([0, 4], dtype=torch.long),
    terrain_origins=torch.zeros(7, 1, 3),
    env_origins=torch.zeros(2, 3),
  )
  robot = SimpleNamespace(
    data=SimpleNamespace(
      root_link_pos_w=torch.tensor([[0.8, 0.0, 0.65], [2.3, 0.0, 1.06]])
    )
  )
  # Env 0's feet stand on its own level-0 riser (0.02 m); env 1's are still on the
  # spawn ground, so its 1.06 m root height must not read as five risers climbed.
  sensor = _height_sensor(
    frame_z=torch.tensor([[0.05, 0.05, 0.05, 0.05], [0.10, 0.10, 0.10, 0.10]]),
    clearance=torch.tensor([[0.03, 0.03, 0.03, 0.03], [0.10, 0.10, 0.10, 0.10]]),
  )
  scene = MagicMock()
  scene.terrain = terrain
  scene.env_origins = torch.zeros(2, 3)
  scene.__getitem__ = Mock(
    side_effect=lambda key: sensor if key == "foot_height_scan" else robot
  )
  termination_manager = Mock()
  termination_manager.terminated = torch.zeros(2, dtype=torch.bool)
  termination_manager.active_terms = ["time_out"]
  termination_manager.get_term_cfg.return_value = SimpleNamespace(time_out=True)
  env = Mock()
  env.num_envs = 2
  env.device = "cpu"
  env.scene = scene
  env.episode_length_buf = torch.full((2,), 100, dtype=torch.long)
  env.termination_manager = termination_manager
  env._stair_episode_start_root_pos_w = torch.tensor([[0.0, 0.0, 0.6], [0.0, 0.0, 0.6]])
  params = {
    "command_name": "twist",
    "stair_terrain_names": ("linear_stairs_up",),
    "graded_terrain_names": ("linear_stairs_up",),
    "step_height_levels": (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15),
    "height_sensor_name": "foot_height_scan",
    "num_steps": 5,
    "goal_distance": 2.2,
    "num_steps_by_level": (1, 1, 1, 1, 5, 5, 5),
    "goal_distances_by_level": (0.65, 0.65, 0.65, 0.65, 2.2, 2.2, 2.2),
    "initial_level": 4,
    "window_episodes": 2,
    "promote_ratio": 0.75,
    "demote_ratio": 0.4,
    "consecutive_windows": 1,
    "replay_lower_ratio": 0.0,
  }
  cfg = CurriculumTermCfg(func=stair_success_terrain_levels, params=params)
  term = stair_success_terrain_levels(cfg, env)

  state = term(
    env,
    torch.arange(2),
    command_name="twist",
    stair_terrain_names=("linear_stairs_up",),
    graded_terrain_names=("linear_stairs_up",),
    step_height_levels=(0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15),
    height_sensor_name="foot_height_scan",
    num_steps=5,
    goal_distance=2.2,
    num_steps_by_level=(1, 1, 1, 1, 5, 5, 5),
    goal_distances_by_level=(0.65, 0.65, 0.65, 0.65, 2.2, 2.2, 2.2),
    initial_level=4,
    window_episodes=2,
    promote_ratio=0.75,
    demote_ratio=0.4,
    consecutive_windows=1,
    replay_lower_ratio=0.0,
  )

  assert state["success_ratio"].item() == pytest.approx(0.5)
  assert state["global_level"].item() == 4


def test_curriculum_manager_round_trips_stateful_terms() -> None:
  class StatefulTerm:
    def __init__(self) -> None:
      self.level = 4

    def state_dict(self) -> dict[str, int]:
      return {"level": self.level}

    def load_state_dict(self, state: dict[str, int]) -> None:
      self.level = state["level"]

    def __call__(self, env, env_ids):
      del env, env_ids
      return {"level": torch.tensor(self.level)}

  term = StatefulTerm()
  manager = object.__new__(CurriculumManager)
  manager._term_names = ["stairs"]
  manager._term_cfgs = [CurriculumTermCfg(func=term)]
  state = manager.state_dict()
  term.level = 0

  manager.load_state_dict(state)

  assert term.level == 4


# Reward: params


def test_reward_params_updated():
  rc = _make_reward_cfg()
  env = _make_reward_env(200, rc)
  _build_reward(env, "r", [{"step": 100, "params": {"std": 0.2}}])
  assert rc.params["std"] == 0.2


def test_reward_params_unchanged_before_threshold():
  rc = _make_reward_cfg()
  env = _make_reward_env(0, rc)
  _build_reward(env, "r", [{"step": 100, "params": {"std": 0.2}}])
  assert rc.params["std"] == 0.5


def test_reward_multiple_params_updated():
  rc = _make_reward_cfg()
  env = _make_reward_env(200, rc)
  _build_reward(env, "r", [{"step": 100, "params": {"std": 0.2, "scale": 2.0}}])
  assert rc.params["std"] == 0.2
  assert rc.params["scale"] == 2.0


# Reward: combined weight + params


def test_reward_weight_and_params_in_same_stage():
  rc = _make_reward_cfg()
  env = _make_reward_env(200, rc)
  _build_reward(env, "r", [{"step": 100, "weight": 5.0, "params": {"std": 0.1}}])
  assert rc.weight == pytest.approx(5.0)
  assert rc.params["std"] == 0.1


# Termination: params


def test_termination_params_updated():
  tc = _make_termination_cfg()
  env = _make_termination_env(200, tc)
  _build_termination(env, "energy", [{"step": 100, "params": {"threshold": 500.0}}])
  assert tc.params["threshold"] == 500.0


def test_termination_params_unchanged_before_threshold():
  tc = _make_termination_cfg()
  env = _make_termination_env(0, tc)
  _build_termination(env, "energy", [{"step": 100, "params": {"threshold": 500.0}}])
  assert tc.params["threshold"] == float("inf")


def test_termination_later_stage_wins():
  tc = _make_termination_cfg()
  env = _make_termination_env(500, tc)
  _build_termination(
    env,
    "energy",
    [
      {"step": 0, "params": {"threshold": 1000.0}},
      {"step": 100, "params": {"threshold": 700.0}},
      {"step": 400, "params": {"threshold": 400.0}},
    ],
  )
  assert tc.params["threshold"] == 400.0


# Validation: shared engine


def test_unknown_reward_param_raises():
  rc = _make_reward_cfg()
  env = _make_reward_env(0, rc)
  params = {"reward_name": "r", "stages": [{"step": 0, "params": {"stdd": 0.2}}]}
  cfg = CurriculumTermCfg(func=reward_curriculum, params=params)
  with pytest.raises(KeyError, match="unknown param"):
    reward_curriculum(cfg, env)


def test_unknown_termination_param_raises():
  tc = _make_termination_cfg()
  env = _make_termination_env(0, tc)
  params = {
    "termination_name": "energy",
    "stages": [{"step": 0, "params": {"thresholddd": 1.0}}],
  }
  cfg = CurriculumTermCfg(func=termination_curriculum, params=params)
  with pytest.raises(KeyError, match="unknown param"):
    termination_curriculum(cfg, env)


def test_unsorted_stages_raise():
  rc = _make_reward_cfg()
  env = _make_reward_env(0, rc)
  params = {
    "reward_name": "r",
    "stages": [
      {"step": 200, "weight": 1.0},
      {"step": 100, "weight": 2.0},
    ],
  }
  cfg = CurriculumTermCfg(func=reward_curriculum, params=params)
  with pytest.raises(ValueError, match="nondecreasing"):
    reward_curriculum(cfg, env)


def test_duplicate_steps_allowed():
  rc = _make_reward_cfg()
  env = _make_reward_env(200, rc)
  _build_reward(
    env,
    "r",
    [
      {"step": 100, "weight": 2.0},
      {"step": 100, "params": {"std": 0.1}},
    ],
  )
  assert rc.weight == pytest.approx(2.0)
  assert rc.params["std"] == 0.1


# Logging keys


def test_reward_logs_only_staged_keys():
  rc = _make_reward_cfg()
  env = _make_reward_env(200, rc)
  result = _build_reward(
    env, "r", [{"step": 100, "weight": 5.0, "params": {"std": 0.2}}]
  )
  assert result["weight"].item() == pytest.approx(5.0)
  assert result["std"].item() == pytest.approx(0.2)
  assert "scale" not in result  # Not in any stage.


def test_reward_omits_weight_when_not_staged():
  rc = _make_reward_cfg()
  env = _make_reward_env(200, rc)
  result = _build_reward(env, "r", [{"step": 100, "params": {"std": 0.2}}])
  assert "weight" not in result
  assert "std" in result


def test_termination_log_keys():
  tc = _make_termination_cfg()
  env = _make_termination_env(200, tc)
  result = _build_termination(
    env, "energy", [{"step": 100, "params": {"threshold": 500.0}}]
  )
  assert "threshold" in result
  assert result["threshold"].item() == pytest.approx(500.0)
  assert "weight" not in result  # No weight for termination.


def _stair_env(root_z: float, foot_ground_z: float, start_z: float, root_x: float):
  """Two-env stair stub with an explicit spawn-clearance start height."""
  generator = SimpleNamespace(
    num_rows=2, sub_terrains={"linear_stairs_up": SimpleNamespace()}
  )
  terrain = SimpleNamespace(
    cfg=SimpleNamespace(terrain_generator=generator),
    terrain_types=torch.zeros(2, dtype=torch.long),
    terrain_levels=torch.zeros(2, dtype=torch.long),
    terrain_origins=torch.zeros(2, 1, 3),
    env_origins=torch.zeros(2, 3),
  )
  robot = SimpleNamespace(
    data=SimpleNamespace(
      root_link_pos_w=torch.tensor([[root_x, 0.0, root_z]]).repeat(2, 1)
    )
  )
  sensor = _height_sensor(
    frame_z=torch.full((2, 4), foot_ground_z + 0.02),
    clearance=torch.full((2, 4), 0.02),
  )
  scene = MagicMock()
  scene.terrain = terrain
  scene.env_origins = torch.zeros(2, 3)
  scene.__getitem__ = Mock(
    side_effect=lambda key: sensor if key == "foot_height_scan" else robot
  )
  termination_manager = Mock()
  termination_manager.terminated = torch.zeros(2, dtype=torch.bool)
  termination_manager.active_terms = ["time_out"]
  termination_manager.get_term_cfg.return_value = SimpleNamespace(time_out=True)
  env = Mock()
  env.num_envs = 2
  env.device = "cpu"
  env.scene = scene
  env.episode_length_buf = torch.full((2,), 100, dtype=torch.long)
  env.termination_manager = termination_manager
  env._stair_episode_start_root_pos_w = torch.tensor([[0.0, 0.0, start_z]]).repeat(2, 1)
  return env


@pytest.mark.parametrize("start_z", [0.60, 0.43, 0.38])
def test_stair_promotion_is_independent_of_the_spawn_clearance(start_z: float) -> None:
  """Feet on the riser must promote whatever drop clearance the spawn recorded.

  The regression: ``reset_directional_terrain_pose`` records the *commanded* spawn pose,
  0.05--0.15 m above standing height, and the promotion test read the climb off
  ``root_z - start_z``. Measured on a trained checkpoint, that displacement sat near
  -0.20 m against a +0.008 m requirement, so ``stair_goal_reached`` fired exactly zero
  times and the terrain level stayed pinned at 0 for every run after the reward rebuild
  deleted the terms that used to settle the baseline as a side effect. The three values
  here are the measured spawn height, a 10-step settled baseline and a 25-step one --
  none of which may change the verdict now that the climb is read off the feet.
  """
  env = _stair_env(root_z=0.40, foot_ground_z=0.02, start_z=start_z, root_x=1.2)
  params: dict[str, Any] = {
    "command_name": "twist",
    "stair_terrain_names": ("linear_stairs_up",),
    "graded_terrain_names": ("linear_stairs_up",),
    "step_height_levels": (0.02, 0.04),
    "height_sensor_name": "foot_height_scan",
    "num_steps": 1,
    "goal_distance": 1.0,
    "height_tolerance": 0.002,
    "num_steps_by_level": (1, 1),
    "goal_distances_by_level": (1.0, 1.0),
    "initial_level": 0,
    "window_episodes": 2,
    "promote_ratio": 0.75,
    "demote_ratio": 0.4,
    "consecutive_windows": 1,
    "replay_lower_ratio": 0.0,
  }
  cfg = CurriculumTermCfg(func=stair_success_terrain_levels, params=params)
  term = stair_success_terrain_levels(cfg, env)
  state = term(env, torch.arange(2), **params)
  assert state["success_ratio"].item() == pytest.approx(1.0)
  assert state["global_level"].item() == 1


def test_stair_promotion_still_requires_two_feet_up() -> None:
  """Reaching the goal distance on the flat approach must not promote."""
  env = _stair_env(root_z=0.40, foot_ground_z=0.0, start_z=0.60, root_x=1.2)
  params: dict[str, Any] = {
    "command_name": "twist",
    "stair_terrain_names": ("linear_stairs_up",),
    "graded_terrain_names": ("linear_stairs_up",),
    "step_height_levels": (0.02, 0.04),
    "height_sensor_name": "foot_height_scan",
    "num_steps": 1,
    "goal_distance": 1.0,
    "height_tolerance": 0.002,
    "num_steps_by_level": (1, 1),
    "goal_distances_by_level": (1.0, 1.0),
    "initial_level": 0,
    "window_episodes": 2,
    "promote_ratio": 0.75,
    "demote_ratio": 0.4,
    "consecutive_windows": 1,
    "replay_lower_ratio": 0.0,
  }
  cfg = CurriculumTermCfg(func=stair_success_terrain_levels, params=params)
  term = stair_success_terrain_levels(cfg, env)
  state = term(env, torch.arange(2), **params)
  assert state["success_ratio"].item() == pytest.approx(0.0)
  assert state["global_level"].item() == 0


def test_stair_promotion_requires_a_height_sensor() -> None:
  """The climb cannot be measured without one, and must not silently fall back."""
  env = _stair_env(root_z=0.40, foot_ground_z=0.02, start_z=0.60, root_x=1.2)
  params: dict[str, Any] = {
    "command_name": "twist",
    "stair_terrain_names": ("linear_stairs_up",),
    "graded_terrain_names": ("linear_stairs_up",),
    "step_height_levels": (0.02, 0.04),
    "num_steps": 1,
    "goal_distance": 1.0,
    "height_tolerance": 0.002,
    "initial_level": 0,
    "window_episodes": 2,
    "promote_ratio": 0.75,
    "demote_ratio": 0.4,
    "consecutive_windows": 1,
    "replay_lower_ratio": 0.0,
  }
  cfg = CurriculumTermCfg(func=stair_success_terrain_levels, params=params)
  term = stair_success_terrain_levels(cfg, env)
  with pytest.raises(ValueError, match="height_sensor_name"):
    term(env, torch.arange(2), **params)
