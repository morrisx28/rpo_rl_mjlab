"""Tests for velocity task reward functions."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, PropertyMock

import pytest
import torch

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import RayCastData, RayCastSensor
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor
from mjlab.tasks.velocity.mdp.ctbc import ctbc_feet_air_time
from mjlab.tasks.velocity.mdp.rewards import (
  _stair_height_per_env,
  action_magnitude_excess,
  air_time_variance_penalty,
  applied_torque_limit_excess,
  bounded_lateral_deviation,
  clearance_band_score,
  command_orthogonal_velocity_l2,
  crossed_stair_levels,
  diagonal_gait_reward,
  directional_velocity_shortfall,
  dont_wait,
  excessive_contact_force,
  feet_air_time_at_touchdown,
  feet_clearance_body,
  feet_lateral_distance,
  feet_on_edge,
  feet_regulation,
  feet_stumble,
  motor_power_square,
  no_flight,
  parkour_directional_progress,
  root_tilt_barrier,
  settle_stair_start_height,
  stair_height_gain,
  stair_waypoint_velocity_progress,
  stand_still_combined,
  terrain_height_spread,
  touchdown_foot_velocity,
  touchdown_impact,
  touchdown_tangential_impact,
  track_angular_velocity,
  track_angular_velocity_yaw,
  track_linear_velocity,
  track_linear_velocity_xy,
  track_linear_velocity_xy_yaw_frame,
  upright,
)
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz


def _identity_quat(B: int) -> torch.Tensor:
  """(w, x, y, z) = (1, 0, 0, 0)."""
  q = torch.zeros(B, 4)
  q[:, 0] = 1.0
  return q


def _quat_from_roll(roll_rad: float, B: int = 1) -> torch.Tensor:
  roll = torch.full((B,), roll_rad)
  zero = torch.zeros(B)
  return quat_from_euler_xyz(roll, zero, zero)


def _quat_from_pitch(pitch_rad: float, B: int = 1) -> torch.Tensor:
  pitch = torch.full((B,), pitch_rad)
  zero = torch.zeros(B)
  return quat_from_euler_xyz(zero, pitch, zero)


def test_directional_velocity_shortfall_is_bounded_and_directional() -> None:
  env = MagicMock()
  env.command_manager.get_command.return_value = torch.tensor([[0.3, 0.0, 0.0]])
  robot = MagicMock()
  robot.data.root_link_quat_w = _identity_quat(1)
  robot.data.root_link_lin_vel_w = torch.tensor([[0.0, 0.0, 0.0]])
  env.scene.__getitem__.return_value = robot
  env.extras = {"log": {}}

  stopped = directional_velocity_shortfall(env, command_name="twist")
  assert stopped.item() == pytest.approx(1.0)
  robot.data.root_link_lin_vel_w = torch.tensor([[0.18, 0.0, 0.0]])
  assert directional_velocity_shortfall(env, command_name="twist").item() == 0.0
  robot.data.root_link_lin_vel_w = torch.tensor([[0.0, 0.3, 0.0]])
  assert directional_velocity_shortfall(env, command_name="twist").item() == 1.0


def test_command_orthogonal_velocity_is_command_relative_gated_and_bounded() -> None:
  env = MagicMock()
  env.command_manager.get_command.return_value = torch.tensor(
    [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.1, 0.0, 0.0]]
  )
  robot = MagicMock()
  robot.data.root_link_quat_w = _identity_quat(3)
  robot.data.root_link_lin_vel_w = torch.tensor(
    [[0.5, 0.25, 0.0], [0.25, 0.5, 0.0], [0.0, 10.0, 0.0]]
  )
  env.scene.__getitem__.return_value = robot
  env.extras = {"log": {}}

  cost = command_orthogonal_velocity_l2(
    env,
    command_name="twist",
    command_threshold=0.2,
    velocity_scale=0.5,
  )

  assert cost.tolist() == pytest.approx([0.25, 0.25, 0.0])
  assert env.extras["log"]["Metrics/command_orthogonal_velocity"].item() == (
    pytest.approx(0.25)
  )
  robot.data.root_link_lin_vel_w[0, 1] = 10.0
  assert command_orthogonal_velocity_l2(env, command_name="twist", velocity_scale=0.5)[
    0
  ].item() == pytest.approx(1.0)


def test_clamped_air_time_can_be_gated_off_for_standing_commands() -> None:
  env = MagicMock()
  env.step_dt = 0.02
  sensor = MagicMock()
  sensor.data.last_air_time = torch.tensor(
    [[0.20, 0.40, 0.10, 0.30], [0.20, 0.40, 0.10, 0.30]]
  )
  sensor.compute_first_contact.return_value = torch.tensor(
    [[True, True, False, False], [True, True, False, False]]
  )
  env.scene.__getitem__.return_value = sensor
  env.command_manager.get_command.return_value = torch.tensor(
    [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]]
  )

  reward = ctbc_feet_air_time(
    env,
    sensor_name="feet_ground_contact",
    max_air_time=0.35,
    command_name="twist",
    command_threshold=0.1,
  )

  assert reward.tolist() == pytest.approx([0.0, 0.55])


def test_parkour_directional_progress_is_zero_at_rest_and_bounded() -> None:
  env = MagicMock()
  env.command_manager.get_command.return_value = torch.tensor([[0.5, 0.0, 0.0]])
  robot = MagicMock()
  robot.data.root_link_quat_w = _identity_quat(1)
  robot.data.root_link_lin_vel_w = torch.tensor([[0.0, 0.0, 0.0]])
  env.scene.__getitem__.return_value = robot

  assert parkour_directional_progress(env, command_name="twist").item() == 0.0
  robot.data.root_link_lin_vel_w = torch.tensor([[0.25, 0.0, 0.0]])
  assert parkour_directional_progress(env, command_name="twist").item() == 0.5
  robot.data.root_link_lin_vel_w = torch.tensor([[2.0, 0.0, 0.0]])
  assert parkour_directional_progress(env, command_name="twist").item() == 1.0
  robot.data.root_link_lin_vel_w = torch.tensor([[-2.0, 0.0, 0.0]])
  assert parkour_directional_progress(env, command_name="twist").item() == -1.0


def test_stair_waypoint_progress_rejects_bypass_and_lateral_drift() -> None:
  starts = torch.zeros(3, 3)
  pos = torch.tensor([[0.50, 0.0, 0.0], [0.80, 0.0, 0.0], [0.50, 0.30, 0.0]])
  vel = torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
  progress = stair_waypoint_velocity_progress(
    pos,
    vel,
    starts,
    torch.zeros(3, dtype=torch.long),
    torch.full((3,), 0.5),
    approach_length=0.65,
    step_width=0.30,
    num_steps=5,
  )
  assert progress[0].item() == pytest.approx(1.0)
  assert progress[1].item() == pytest.approx(-1.0)
  assert 0.0 < progress[2].item() < 1.0


def test_stair_waypoint_moves_to_landing_after_final_riser() -> None:
  starts = torch.zeros(2, 3)
  pos = torch.tensor([[2.00, 0.0, 0.50], [2.25, 0.0, 0.50]])
  vel = torch.tensor([[0.3, 0.0, 0.0], [0.3, 0.0, 0.0]])

  progress = stair_waypoint_velocity_progress(
    pos,
    vel,
    starts,
    torch.full((2,), 5, dtype=torch.long),
    torch.full((2,), 0.3),
    approach_length=0.65,
    step_width=0.30,
    num_steps=5,
    landing_distance=2.20,
  )

  assert progress.tolist() == pytest.approx([1.0, -1.0])


def test_stair_waypoint_rejects_landing_on_final_tread() -> None:
  with pytest.raises(ValueError, match="beyond the final tread centre"):
    stair_waypoint_velocity_progress(
      torch.zeros(1, 3),
      torch.zeros(1, 3),
      torch.zeros(1, 3),
      torch.full((1,), 5, dtype=torch.long),
      torch.full((1,), 0.3),
      approach_length=0.65,
      step_width=0.30,
      num_steps=5,
      landing_distance=1.85,
    )


def test_stair_start_height_uses_early_settled_root_height() -> None:
  env = MagicMock()
  env.episode_length_buf = torch.tensor([0, 10, 11])
  starts = torch.tensor([[0.0, 0.0, 1.0]]).repeat(3, 1)

  settle_stair_start_height(env, starts, torch.tensor([0.8, 0.9, 0.7]))

  assert starts[:, 2].tolist() == pytest.approx([0.8, 0.9, 1.0])


def test_bounded_lateral_deviation_has_free_band_and_cap() -> None:
  cost = bounded_lateral_deviation(
    torch.tensor([0.0, 0.15, 0.30, 0.45, 1.0]), free_width=0.15, scale=0.30
  )
  assert cost.tolist() == pytest.approx([0.0, 0.0, 0.25, 1.0, 1.0])


def test_crossed_stair_levels_requires_forward_and_vertical_progress() -> None:
  forward = torch.tensor([0.49, 0.51, 0.81, 1.11, 2.10])
  rise = torch.tensor([0.20, 0.09, 0.19, 0.21, 1.0])
  levels = crossed_stair_levels(
    forward,
    rise,
    torch.full((5,), 0.10),
    approach_length=0.50,
    step_width=0.30,
    num_steps=5,
    height_tolerance=0.005,
  )
  assert levels.tolist() == [0, 0, 1, 2, 5]


def test_crossed_stair_levels_supports_per_foot_inputs_and_is_bounded() -> None:
  levels = crossed_stair_levels(
    torch.tensor([[0.51, 0.81, 1.11, 3.0]]),
    torch.tensor([[0.11, 0.21, 0.19, 2.0]]),
    torch.tensor([0.10]),
    approach_length=0.50,
    step_width=0.30,
    num_steps=5,
    height_tolerance=0.0,
  )
  assert levels.tolist() == [[1, 2, 1, 5]]


def test_stair_height_is_zero_when_fixed_evaluation_has_no_stairs() -> None:
  env = MagicMock()
  env.num_envs = 2
  env.device = "cpu"
  terrain = MagicMock()
  terrain.cfg.terrain_generator.sub_terrains = {"flat": MagicMock()}
  terrain.terrain_types = torch.zeros(2, dtype=torch.long)
  terrain.terrain_levels = torch.zeros(2, dtype=torch.long)
  env.scene.terrain = terrain

  heights = _stair_height_per_env(
    env,
    stair_terrain_names=("linear_stairs_up",),
    step_height_levels=(0.02, 0.04),
  )

  assert torch.equal(heights, torch.zeros(2))


def test_clearance_band_is_flat_inside_smooth_outside_and_bounded() -> None:
  value = torch.tensor([0.04, 0.06, 0.08, 0.10, 0.12])
  lower = torch.tensor([0.06])
  upper = torch.tensor([0.10])
  score = clearance_band_score(value, lower, upper, falloff=0.03)
  assert torch.all((score >= 0.0) & (score <= 1.0))
  assert torch.allclose(score[1:4], torch.ones(3))
  assert score[0] < 1.0 and score[-1] < 1.0
  assert score[0] == pytest.approx(score[-1].item())


def _rpo_env(
  *,
  command=None,
  lin_vel_b=None,
  ang_vel_b=None,
  joint_pos=None,
  default_joint_pos=None,
  joint_vel=None,
  actuator_force=None,
  projected_gravity_b=None,
):
  """Minimal stub for the RPO-Parkour reward ports."""
  asset = MagicMock()
  data = asset.data
  data.root_link_lin_vel_b = lin_vel_b
  data.root_link_ang_vel_b = ang_vel_b
  data.joint_pos = joint_pos
  data.default_joint_pos = default_joint_pos
  data.joint_vel = joint_vel
  data.actuator_force = actuator_force
  data.projected_gravity_b = projected_gravity_b
  env = MagicMock()
  env.device = "cpu"
  env.scene.__getitem__ = MagicMock(return_value=asset)
  env.command_manager.get_command.return_value = command
  return env


def test_dont_wait_grades_the_penalty_by_how_completely_the_robot_stopped() -> None:
  """RPO-Parkour ``dont_wait``: 1 for slow, 2 for stopped, 3 for reversing.

  ``stall_penalty`` in this repo is a single threshold, so a robot creeping forward and
  one walking backwards cost the same. The arm this was ported for settled into standing
  still for whole episodes, which a graded term makes strictly worse the more completely
  the robot stops.
  """
  # Commanded 0.5 m/s forward in every env; actual forward speed varies.
  command = torch.tensor([[0.5, 0.0, 0.0]] * 5)
  lin_vel = torch.tensor(
    [
      [0.4, 0.0, 0.0],
      [0.10, 0.0, 0.0],
      [0.0, 0.0, 0.0],
      [-0.05, 0.0, 0.0],
      [-0.5, 0.0, 0.0],
    ]
  )
  env = _rpo_env(command=command, lin_vel_b=lin_vel)

  cost = dont_wait(env, command_name="twist")

  # 0.4 clears every threshold; 0.10 is below 0.15 only; 0.0 is below 0.15 and 0.0 is
  # not strictly below 0.0, so it scores 1; -0.05 is below 0.15 and 0.0; -0.5 all three.
  torch.testing.assert_close(cost, torch.tensor([0.0, 1.0, 1.0, 2.0, 3.0]))


def test_dont_wait_is_inert_below_the_command_threshold() -> None:
  """No forward command, no obligation to move."""
  command = torch.tensor([[0.29, 0.0, 0.0], [0.31, 0.0, 0.0]])
  lin_vel = torch.tensor([[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
  env = _rpo_env(command=command, lin_vel_b=lin_vel)

  cost = dont_wait(env, command_name="twist")

  torch.testing.assert_close(cost, torch.tensor([0.0, 3.0]))


def test_stand_still_combined_charges_pose_joint_speed_and_body_speed() -> None:
  """RPO's ``stand_still`` weights all three; the repo's version covers only the pose."""
  # Env 0: standing command, deviating in all three ways. Env 1: same state, commanded.
  command = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
  env = _rpo_env(
    command=command,
    joint_pos=torch.tensor([[0.2, -0.1], [0.2, -0.1]]),
    default_joint_pos=torch.tensor([[0.0, 0.0], [0.0, 0.0]]),
    joint_vel=torch.tensor([[1.0, -3.0], [1.0, -3.0]]),
    lin_vel_b=torch.tensor([[0.3, 0.4, 0.0], [0.3, 0.4, 0.0]]),
    ang_vel_b=torch.tensor([[0.0, 0.0, -2.0], [0.0, 0.0, -2.0]]),
  )

  cost = stand_still_combined(
    env, command_name="twist", asset_cfg=SceneEntityCfg("robot")
  )

  expected = 0.6 * 0.3 + 0.05 * 4.0 + 0.35 * (0.5 + 2.0)
  torch.testing.assert_close(cost, torch.tensor([expected, 0.0]))
  # Each part must actually contribute, or a regression could silently drop one.
  assert expected > 0.6 * 0.3


def test_stand_still_combined_counts_a_turn_command_as_commanded_motion() -> None:
  """A pure turn-in-place command is motion, not standing."""
  command = torch.tensor([[0.0, 0.0, 0.5]])
  env = _rpo_env(
    command=command,
    joint_pos=torch.tensor([[1.0]]),
    default_joint_pos=torch.tensor([[0.0]]),
    joint_vel=torch.tensor([[0.0]]),
    lin_vel_b=torch.tensor([[0.0, 0.0, 0.0]]),
    ang_vel_b=torch.tensor([[0.0, 0.0, 0.5]]),
  )

  cost = stand_still_combined(
    env, command_name="twist", asset_cfg=SceneEntityCfg("robot")
  )

  torch.testing.assert_close(cost, torch.tensor([0.0]))


def test_motor_power_square_is_quadratic_in_torque_and_speed() -> None:
  """Squared, unlike :func:`joint_power`, so one hot joint costs more than twelve warm."""
  env = _rpo_env(
    actuator_force=torch.tensor([[2.0, 0.0], [1.0, 1.0]]),
    joint_vel=torch.tensor([[3.0, 5.0], [1.0, 1.0]]),
  )

  cost = motor_power_square(env, asset_cfg=SceneEntityCfg("robot"))

  # Env 0: (2*3)^2 + (0*5)^2 = 36. Env 1: 1 + 1 = 2. Same total |power| of 6 vs 2 is not
  # the point -- the concentration is.
  torch.testing.assert_close(cost, torch.tensor([36.0, 2.0]))


def test_applied_torque_limit_excess_is_zero_until_the_hinge() -> None:
  """A headroom term: exactly zero in normal operation, quadratic past 80% of the limit.

  BigRedDog Plus has a uniform 40.5 N*m effort limit, so the hinge is at 32.4.
  """
  env = _rpo_env(actuator_force=torch.tensor([[32.4, -32.4], [34.4, -37.4]]))

  cost = applied_torque_limit_excess(
    env, torque_limit=40.5, limit_ratio=0.8, asset_cfg=SceneEntityCfg("robot")
  )

  torch.testing.assert_close(cost, torch.tensor([0.0, 2.0**2 + 5.0**2]))


def test_applied_torque_limit_excess_rejects_invalid_limits() -> None:
  env = _rpo_env(actuator_force=torch.tensor([[1.0]]))
  with pytest.raises(ValueError, match="torque_limit must be positive"):
    applied_torque_limit_excess(env, torque_limit=0.0)
  with pytest.raises(ValueError, match="limit_ratio must be in"):
    applied_torque_limit_excess(env, torque_limit=40.5, limit_ratio=1.5)


def test_upright_gate_is_opt_in_and_scales_the_tracking_reward() -> None:
  """Default ``False`` must reproduce today's value bit-for-bit.

  The gate exists because RPO multiplies both tracking rewards by
  ``clamp(-g_z, 0, 1)``. It is deliberately left off on the terrain tasks, whose
  yaw-frame tracking variants exist to *remove* exactly this kind of attitude discount,
  but the plain variants offer it.
  """
  command = torch.tensor([[0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
  lin_vel = torch.tensor([[0.5, 0.0, 0.0]] * 3)
  # Level, 60 degrees over, and fully on its side.
  gravity = torch.tensor([[0.0, 0.0, -1.0], [0.0, -0.866, -0.5], [0.0, -1.0, 0.0]])
  env = _rpo_env(command=command, lin_vel_b=lin_vel, projected_gravity_b=gravity)

  ungated = track_linear_velocity(env, std=0.5, command_name="twist")
  gated = track_linear_velocity(env, std=0.5, command_name="twist", upright_gate=True)

  torch.testing.assert_close(ungated, torch.ones(3))
  torch.testing.assert_close(gated, torch.tensor([1.0, 0.5, 0.0]))


def _height_gain_env(terrain_types, ground_z, origin_z=0.0, levels=None):
  """Env stub: ``ground_z`` is [B, F] terrain height under each foot, in world z."""
  ground_z = torch.tensor(ground_z)
  n = ground_z.shape[0]
  sensor = MagicMock(spec=TerrainHeightSensor)
  sensor.__class__ = TerrainHeightSensor  # pyright: ignore[reportAttributeAccessIssue]
  # The reward reads frame_pos_w[..., 2] - heights, so any pair with that difference works.
  sensor.data.heights = torch.zeros_like(ground_z)
  sensor.data.frame_pos_w = torch.stack(
    [torch.zeros_like(ground_z), torch.zeros_like(ground_z), ground_z], dim=-1
  )
  env = MagicMock()
  env.num_envs = n
  env.device = "cpu"
  env.scene.env_origins = torch.tensor([[0.0, 0.0, origin_z]]).repeat(n, 1)
  env.scene.__getitem__ = MagicMock(return_value=sensor)
  env.scene.terrain = SimpleNamespace(
    terrain_types=torch.tensor(terrain_types),
    terrain_levels=torch.zeros(n, dtype=torch.long)
    if levels is None
    else torch.tensor(levels),
    cfg=SimpleNamespace(
      terrain_generator=SimpleNamespace(
        sub_terrains={n_: object() for n_ in ("flat", "linear_stairs_up")}
      )
    ),
  )
  return env


_HEIGHT_GAIN_PARAMS: dict[str, Any] = {
  "stair_terrain_names": ("linear_stairs_up",),
  "step_height_levels": (0.10,),
  "height_sensor_name": "scan",
  "num_steps": 1,
  # Tests below reason in exact fractions, so the deadband is switched off except in the
  # test that pins it.
  "deadband": 0.0,
}


def test_stair_height_gain_pays_each_foot_so_the_rear_legs_have_a_gradient() -> None:
  """Per-foot credit, not the second-lowest foot.

  Scoring the second-lowest foot aligned the reward exactly with the success test but
  made it too sparse to follow: the first foot placed on a riser earned nothing, so a
  gradient only appeared once two feet were already up. Measured over 1035 iterations
  that stalled precisely there -- peak swing clearance 28 mm against a 20 mm riser, so
  the feet cleared it, while the second-lowest foot plateaued at 12.6 mm against an
  18 mm threshold for four windows and ``stair_goal_reached`` never fired.
  """
  # Four feet each: all up, three up, one up, and flat.
  env = _height_gain_env(
    [1, 1, 1, 1],
    [
      [0.10, 0.10, 0.10, 0.10],
      [0.10, 0.10, 0.10, 0.00],
      [0.10, 0.00, 0.00, 0.00],
      [0.00, 0.00, 0.00, 0.00],
    ],
  )

  reward = stair_height_gain(env, **_HEIGHT_GAIN_PARAMS)

  # A quarter per foot: the first foot up already earns, and each further foot adds the
  # same again, so following through with the rear legs is what earns the rest.
  torch.testing.assert_close(reward, torch.tensor([1.0, 0.75, 0.25, 0.0]))
  # Saturation now needs all four feet, which is stricter than the success test, not
  # looser -- the reward can never claim a climb the success test would reject.
  assert reward[0] == pytest.approx(1.0)
  assert reward[1] < 1.0


def test_stair_height_gain_is_proportional_part_way_up() -> None:
  """A partial climb must carry a gradient, or there is nothing to follow."""
  env = _height_gain_env([1, 1, 1], [[0.025] * 4, [0.05] * 4, [0.075] * 4])

  reward = stair_height_gain(env, **_HEIGHT_GAIN_PARAMS)

  torch.testing.assert_close(reward, torch.tensor([0.25, 0.5, 0.75]))


def test_stair_height_gain_is_exactly_zero_off_the_stair_columns() -> None:
  """A slope reaches the same heights without being a climb, so it must not pay."""
  # Both envs are equally high; only the second is on a stair column.
  env = _height_gain_env([0, 1], [[0.10] * 4, [0.10] * 4])

  reward = stair_height_gain(env, **_HEIGHT_GAIN_PARAMS)

  torch.testing.assert_close(reward, torch.tensor([0.0, 1.0]))


def test_stair_height_gain_measures_against_the_env_origin_not_world_zero() -> None:
  """Tiles sit at different world heights, so the datum has to be the tile's own."""
  env = _height_gain_env([1, 1], [[0.60] * 4, [0.55] * 4], origin_z=0.5)

  reward = stair_height_gain(env, **_HEIGHT_GAIN_PARAMS)

  # 0.10 above a 0.5 m origin saturates; 0.05 above is half way.
  torch.testing.assert_close(reward, torch.tensor([1.0, 0.5]))


def test_stair_height_gain_deadband_reads_ground_noise_as_zero() -> None:
  """Without a deadband, ground unevenness looks like a partial climb.

  Measured over a full 7232-iteration run: the raw reward sat at 0.17 the whole time,
  which on the 0.02 m level-0 riser is 3.4 mm -- terrain noise, not lifting. It led to a
  wrong "the robot is starting to lift" reading, so the term now has to be exactly zero
  there while still reaching one at a full climb.
  """
  params: dict[str, Any] = {
    **_HEIGHT_GAIN_PARAMS,
    "step_height_levels": (0.02,),
    "deadband": 0.01,
  }
  # 3.4 mm of noise, half way, and a complete climb.
  env = _height_gain_env([1, 1, 1], [[0.0034] * 4, [0.015] * 4, [0.02] * 4])

  reward = stair_height_gain(env, **params)

  assert reward[0] == pytest.approx(0.0)
  assert 0.0 < reward[1] < 1.0
  assert reward[2] == pytest.approx(1.0)
  # Without the deadband the same noise would have read as 17% of the way up.
  noisy = stair_height_gain(env, **(params | {"deadband": 0.0}))
  assert noisy[0] == pytest.approx(0.17, abs=0.01)


def test_stair_height_gain_scales_the_target_with_the_terrain_level() -> None:
  """A 0.15 m level must not be satisfied by the 0.02 m level's climb."""
  params: dict[str, Any] = {**_HEIGHT_GAIN_PARAMS, "step_height_levels": (0.02, 0.15)}
  env = _height_gain_env([1, 1], [[0.02] * 4, [0.02] * 4], levels=[0, 1])

  reward = stair_height_gain(env, **params)

  # Same 0.02 m gain: complete at level 0, only 2/15 of the way at level 1.
  torch.testing.assert_close(
    reward, torch.tensor([1.0, 0.02 / 0.15]), atol=1e-6, rtol=1e-5
  )


def test_stair_height_gain_is_inert_without_a_terrain_generator() -> None:
  env = _height_gain_env([1], [[0.10] * 4])
  env.scene.terrain = None
  torch.testing.assert_close(
    stair_height_gain(env, **_HEIGHT_GAIN_PARAMS), torch.tensor([0.0])
  )


def test_clearance_band_accepts_a_per_element_falloff() -> None:
  """A single scalar falloff makes this reward numerically dead on the tall risers.

  Measured over four full 8000-iteration runs the achieved swing clearance plateaus at
  39-45 mm while the band's lower edge is max(0.06, stair_height + 0.02). At the 0.10 m
  riser that is a 75 mm deficit -- 2.5 fixed falloffs -- so the score and its gradient
  are both ~0.002 and the policy could not feel the term at all. A tolerance that
  scales with the band's own position restores the signal without touching flat ground.
  """
  clearance = torch.full((4,), 0.045)
  stair = torch.tensor([0.0, 0.06, 0.10, 0.15])
  lower = torch.maximum(torch.full_like(stair, 0.06), stair + 0.02)
  upper = torch.maximum(torch.full_like(stair, 0.10), stair + 0.06)

  fixed = clearance_band_score(clearance, lower, upper, falloff=0.03)
  scaled = clearance_band_score(
    clearance, lower, upper, falloff=torch.clamp(0.5 * lower, min=0.03)
  )

  # The measured status quo: only flat ground pays, and the 0.10 m riser and up pay
  # nothing at all.
  assert fixed[0] == pytest.approx(0.7788, abs=1e-4)
  assert fixed[2] == pytest.approx(0.0019, abs=1e-4)
  assert fixed[3] < 1e-6
  # Ratio 0.5 leaves flat and the first rung untouched, because 0.5 * 0.06 == 0.03.
  assert scaled[0] == pytest.approx(fixed[0].item(), abs=1e-6)
  # And makes the tall risers live.
  assert scaled[2] == pytest.approx(0.2096, abs=1e-4)
  assert scaled[3] == pytest.approx(0.1153, abs=1e-3)
  assert torch.all(scaled >= fixed)
  assert torch.all((scaled >= 0.0) & (scaled <= 1.0))


def test_clearance_band_rejects_a_non_positive_falloff_tensor() -> None:
  value = torch.tensor([0.04])
  lower = torch.tensor([0.06])
  upper = torch.tensor([0.10])
  with pytest.raises(ValueError, match="falloff must be positive"):
    clearance_band_score(value, lower, upper, falloff=torch.tensor([0.0]))


def test_feet_regulation_terrain_gate_zeroes_the_stair_columns() -> None:
  """The -1.0 weight raised swing clearance to the best of any arm (44.6 mm) and gave
  the best velocity tracking, but collapsed the stairs: a foot has to be carried
  horizontally onto a riser and the last millimetres of that placement are exactly
  where this penalty is largest. Confine it to open ground.
  """
  env = _feet_regulation_env(
    heights=[[0.0], [0.0], [0.0]],
    speeds_xy=[[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]],
  )
  env.scene.terrain = SimpleNamespace(
    terrain_types=torch.tensor([0, 1, 2]),
    cfg=SimpleNamespace(
      terrain_generator=SimpleNamespace(
        sub_terrains={
          name: object() for name in ("flat", "hf_pyramid_slope", "linear_stairs_up")
        }
      )
    ),
  )
  params: dict[str, Any] = dict(
    height_sensor_name="height",
    base_height_target=0.33,
    asset_cfg=SceneEntityCfg("robot", site_names=("foot",)),
  )

  ungated = feet_regulation(env, **params)
  gated = feet_regulation(env, terrain_names=("flat", "hf_pyramid_slope"), **params)

  # All three feet are skimming at the same speed, so the raw penalty is identical.
  torch.testing.assert_close(ungated, torch.ones(3))
  # The gate keeps open ground and drops the stair column to exactly zero.
  torch.testing.assert_close(gated, torch.tensor([1.0, 1.0, 0.0]))


def test_feet_regulation_terrain_gate_is_inert_without_a_generator() -> None:
  """A non-generator scene must be a no-op, not a crash."""
  env = _feet_regulation_env(heights=[[0.0]], speeds_xy=[[[1.0, 0.0, 0.0]]])
  env.scene.terrain = None

  cost = feet_regulation(
    env,
    height_sensor_name="height",
    base_height_target=0.33,
    terrain_names=("flat",),
    asset_cfg=SceneEntityCfg("robot", site_names=("foot",)),
  )

  torch.testing.assert_close(cost, torch.tensor([0.0]))


def _make_env_and_reward(
  terrain_sensor_names: tuple[str, ...] | None = None,
  body_quat_w: torch.Tensor | None = None,
  terrain_hit_z: float = 0.0,
  terrain_slope_x: float = 0.0,
):
  """Build mocked env + upright reward instance.

  Args:
    terrain_sensor_names: If set, enables terrain-aware mode.
    body_quat_w: [B, 4] root orientation. Defaults to identity.
    terrain_hit_z: Z value for flat terrain hits.
    terrain_slope_x: Slope in X (z = terrain_slope_x * x).
  """
  B = 1 if body_quat_w is None else body_quat_w.shape[0]
  if body_quat_w is None:
    body_quat_w = _identity_quat(B)

  # Mock asset data. Use explicit asset_cfg with no body_names so
  # body_ids stays None and the reward uses root_link_quat_w.
  asset = MagicMock()
  asset.data.root_link_quat_w = body_quat_w
  asset.data.root_link_pos_w = torch.zeros(B, 3)
  asset.data.gravity_vec_w = torch.tensor([0.0, 0.0, -1.0]).expand(B, 3)
  asset_cfg = SceneEntityCfg("robot", body_names=None, body_ids=[])

  # Mock terrain sensor if needed.
  sensors: dict = {"robot": asset}
  if terrain_sensor_names is not None:
    N = 100
    torch.manual_seed(0)
    hit_pos = torch.zeros(B, N, 3)
    hit_pos[:, :, 0] = torch.randn(B, N)
    hit_pos[:, :, 1] = torch.randn(B, N)
    hit_pos[:, :, 2] = terrain_hit_z + terrain_slope_x * hit_pos[:, :, 0]

    raycast_sensor = MagicMock(spec=RayCastSensor)
    raycast_data = RayCastData(
      distances=torch.ones(B, N),
      normals_w=torch.zeros(B, N, 3),
      hit_pos_w=hit_pos,
      pos_w=torch.zeros(B, 3),
      quat_w=torch.zeros(B, 4),
      frame_pos_w=torch.zeros(B, 1, 3),
      frame_quat_w=torch.zeros(B, 1, 4),
    )
    type(raycast_sensor).data = PropertyMock(return_value=raycast_data)
    for name in terrain_sensor_names:
      sensors[name] = raycast_sensor

  env = MagicMock()
  env.scene.__getitem__ = MagicMock(side_effect=lambda n: sensors[n])

  params: dict = {"std": 1.0, "asset_cfg": asset_cfg}
  if terrain_sensor_names is not None:
    params["terrain_sensor_names"] = terrain_sensor_names
  cfg = MagicMock(spec=RewardTermCfg)
  cfg.params = params

  reward_fn = upright(cfg, env)
  return env, reward_fn, params


def test_world_up_identity_gives_max_reward():
  """Perfectly upright robot on flat ground → reward ≈ 1."""
  env, reward, params = _make_env_and_reward()
  r = reward(env, std=params["std"], asset_cfg=params["asset_cfg"])
  assert r.shape == (1,)
  assert r.item() > 0.99


def test_world_up_tilted_gives_lower_reward():
  """30° roll → reward significantly below 1."""
  quat = _quat_from_roll(math.radians(30))
  env, reward, params = _make_env_and_reward(body_quat_w=quat)
  r = reward(env, std=params["std"], asset_cfg=params["asset_cfg"])
  assert r.item() < 0.8


def test_terrain_aware_aligned_with_slope():
  """Robot pitched to match a slope → terrain-aware reward ≈ 1."""
  slope = 0.5  # z = 0.5 * x
  tilt = math.atan(slope)  # Pitch to match slope in XZ plane.
  quat = _quat_from_pitch(-tilt)
  env, reward, params = _make_env_and_reward(
    terrain_sensor_names=("terrain_scan",),
    body_quat_w=quat,
    terrain_slope_x=slope,
  )
  r = reward(
    env,
    std=params["std"],
    asset_cfg=params["asset_cfg"],
    terrain_sensor_names=params["terrain_sensor_names"],
  )
  # Should be close to 1 since robot matches terrain.
  assert r.item() > 0.9


def test_terrain_aware_upright_on_slope_penalized():
  """Robot staying vertical on a slope → terrain-aware reward < 1."""
  slope = 0.5
  quat = _identity_quat(1)  # Robot is world-vertical, not matching slope.
  env, reward, params = _make_env_and_reward(
    terrain_sensor_names=("terrain_scan",),
    body_quat_w=quat,
    terrain_slope_x=slope,
  )
  r = reward(
    env,
    std=params["std"],
    asset_cfg=params["asset_cfg"],
    terrain_sensor_names=params["terrain_sensor_names"],
  )
  # Should be penalized since robot doesn't match terrain.
  assert r.item() < 0.95


def test_terrain_aware_flat_ground_matches_world_up():
  """On flat terrain, terrain-aware and world-up should give same reward."""
  quat = _quat_from_roll(math.radians(15))
  env_t, reward_t, params_t = _make_env_and_reward(
    terrain_sensor_names=("terrain_scan",),
    body_quat_w=quat,
  )
  env_w, reward_w, params_w = _make_env_and_reward(body_quat_w=quat)

  r_terrain = reward_t(
    env_t,
    std=params_t["std"],
    asset_cfg=params_t["asset_cfg"],
    terrain_sensor_names=params_t["terrain_sensor_names"],
  )
  r_world = reward_w(env_w, std=params_w["std"], asset_cfg=params_w["asset_cfg"])

  torch.testing.assert_close(r_terrain, r_world, atol=0.02, rtol=0.02)


def test_batch_consistency():
  """Multiple envs with different orientations get independent rewards."""
  B = 4
  quats = torch.zeros(B, 4)
  quats[:, 0] = 1.0  # All identity.
  # Tilt env 2 by 45°.
  quats[2] = _quat_from_roll(math.radians(45))[0]

  env, reward, params = _make_env_and_reward(body_quat_w=quats)
  r = reward(env, std=params["std"], asset_cfg=params["asset_cfg"])

  assert r.shape == (B,)
  # Env 0, 1, 3 should be ~1, env 2 should be lower.
  assert r[0].item() > 0.99
  assert r[1].item() > 0.99
  assert r[2].item() < 0.7
  assert r[3].item() > 0.99


def test_feet_air_time_at_touchdown_rewards_long_steps_and_penalizes_chatter():
  sensor = MagicMock()
  sensor.data.last_air_time = torch.tensor(
    [
      [0.7, 0.2, 0.8, 0.1],
      [0.7, 0.2, 0.8, 0.1],
      [0.1, 0.2, 0.3, 0.4],
    ]
  )
  sensor.compute_first_contact.return_value = torch.tensor(
    [
      [True, False, True, False],
      [True, False, True, False],
      [True, False, False, False],
    ]
  )

  env = MagicMock()
  env.step_dt = 0.02
  env.extras = {"log": {}}
  env.scene.__getitem__ = MagicMock(return_value=sensor)
  env.command_manager.get_command.return_value = torch.tensor(
    [
      [0.5, 0.0, 0.0],
      [0.0, 0.0, 0.0],
      [0.0, 0.0, 0.5],
    ]
  )

  reward = feet_air_time_at_touchdown(
    env,
    sensor_name="feet_ground_contact",
    threshold=0.5,
    command_name="twist",
    command_threshold=0.1,
  )

  torch.testing.assert_close(reward, torch.tensor([0.5, 0.0, -0.4]))
  assert env.extras["log"]["Metrics/touchdown_air_time_mean"].item() == pytest.approx(
    0.62
  )


def test_feet_lateral_distance_only_penalizes_narrow_stance() -> None:
  asset = MagicMock()
  asset.data.site_pos_w = torch.tensor(
    [
      [[0.1, 0.11, 0.0], [0.1, -0.11, 0.0]],
      [[0.1, 0.06, 0.0], [0.1, -0.06, 0.0]],
    ]
  )
  asset.data.root_link_quat_w = _identity_quat(2)
  env = MagicMock()
  env.scene.__getitem__ = MagicMock(return_value=asset)
  asset_cfg = SceneEntityCfg("robot", site_ids=[0, 1])

  cost = feet_lateral_distance(env, target_distance=0.18, asset_cfg=asset_cfg)

  torch.testing.assert_close(cost, torch.tensor([0.0, 0.0036]))


def test_no_flight_and_air_time_variance_are_bounded_by_contact_state() -> None:
  sensor = MagicMock()
  sensor.data.found = torch.tensor(
    [
      [0, 0, 0, 0],
      [1, 0, 0, 0],
    ]
  )
  sensor.data.last_air_time = torch.tensor(
    [
      [0.8, 0.8, 0.8, 0.8],
      [0.0, 0.5, 0.0, 0.5],
    ]
  )
  sensor.data.last_contact_time = torch.tensor(
    [
      [0.0, 0.0, 0.0, 0.0],
      [0.5, 0.0, 0.5, 0.0],
    ]
  )
  env = MagicMock()
  env.scene.__getitem__ = MagicMock(return_value=sensor)

  torch.testing.assert_close(no_flight(env, "feet"), torch.tensor([1.0, 0.0]))
  variance = air_time_variance_penalty(env, "feet")
  assert variance[0].item() == pytest.approx(0.0)
  assert 0.0 < variance[1].item() <= 0.5


def _contact_reward_env(
  force_history: torch.Tensor,
  first_contact: torch.Tensor,
):
  sensor = MagicMock()
  sensor.data.force_history = force_history
  sensor.data.force = force_history[:, :, 0]
  sensor.compute_first_contact.return_value = first_contact

  env = MagicMock()
  env.step_dt = 0.02
  env.extras = {"log": {}}
  env.scene.__getitem__ = MagicMock(return_value=sensor)
  return env


def test_touchdown_impact_uses_history_threshold_and_contact_gate():
  forces = torch.zeros(2, 2, 4, 3)
  forces[0, 0, 2, 2] = 160.0  # Peak is between policy observations.
  forces[0, 1, 1, 2] = 400.0  # Not a new contact, so it must be ignored.
  forces[1, 0, :, 2] = 79.0  # Below the free-force threshold.
  first_contact = torch.tensor([[True, False], [True, False]])
  env = _contact_reward_env(forces, first_contact)

  cost = touchdown_impact(
    env,
    sensor_name="feet",
    force_threshold=80.0,
    force_scale=80.0,
    max_penalty=25.0,
  )

  torch.testing.assert_close(cost, torch.tensor([1.0, 0.0]))
  assert env.extras["log"]["Metrics/peak_landing_force_mean"].item() == pytest.approx(
    119.5
  )


def test_touchdown_impact_is_bounded():
  forces = torch.zeros(1, 4, 4, 3)
  forces[..., 2] = 10_000.0
  env = _contact_reward_env(forces, torch.ones(1, 4, dtype=torch.bool))

  cost = touchdown_impact(env, sensor_name="feet", max_penalty=25.0)

  torch.testing.assert_close(cost, torch.tensor([25.0]))


def test_touchdown_tangential_impact_uses_ratio_and_is_bounded():
  forces = torch.zeros(2, 2, 4, 3)
  forces[0, 0, 3] = torch.tensor([80.0, 0.0, 100.0])
  forces[0, 1, 2] = torch.tensor([40.0, 0.0, 100.0])
  forces[1, 0, :, 0] = 10_000.0
  forces[1, 0, :, 2] = 0.0
  first_contact = torch.tensor([[True, True], [True, False]])
  env = _contact_reward_env(forces, first_contact)

  cost = touchdown_tangential_impact(
    env,
    sensor_name="feet",
    max_horizontal_ratio=0.4,
    force_scale=40.0,
    max_penalty=25.0,
  )

  # First foot: ((80 - 0.4 * 100) / 40)^2 = 1; second is at the free ratio.
  torch.testing.assert_close(cost, torch.tensor([1.0, 25.0]))
  assert env.extras["log"][
    "Metrics/peak_touchdown_tangential_force_mean"
  ].item() == pytest.approx((80.0 + 40.0 + 10_000.0) / 3.0)


def test_touchdown_foot_velocity_uses_previous_step_and_contact_gate():
  asset = MagicMock()
  asset.data.site_lin_vel_w = torch.tensor([[[0.8, 0.0, 0.0], [0.1, 0.0, 0.0]]])
  sensor = MagicMock()
  sensor.compute_first_contact.return_value = torch.tensor([[False, False]])
  env = MagicMock()
  env.step_dt = 0.02
  env.extras = {"log": {}}
  env.scene.__getitem__ = lambda _, name: {"robot": asset, "feet": sensor}[name]
  asset_cfg = SceneEntityCfg("robot", site_ids=[0, 1])
  cfg = RewardTermCfg(
    func=touchdown_foot_velocity,
    weight=-0.2,
    params={"asset_cfg": asset_cfg},
  )
  reward = touchdown_foot_velocity(cfg=cfg, env=env)

  # Prime the cache while both feet are in swing.
  torch.testing.assert_close(
    reward(env, sensor_name="feet", asset_cfg=asset_cfg), torch.tensor([0.0])
  )
  # Contact has stopped both sites, but the cached pre-contact speed remains.
  asset.data.site_lin_vel_w = torch.zeros(1, 2, 3)
  sensor.compute_first_contact.return_value = torch.tensor([[True, False]])
  cost = reward(
    env,
    sensor_name="feet",
    speed_threshold=0.2,
    speed_scale=0.5,
    asset_cfg=asset_cfg,
  )

  torch.testing.assert_close(cost, torch.tensor([1.44]))
  assert env.extras["log"][
    "Metrics/touchdown_foot_xy_speed_mean"
  ].item() == pytest.approx(0.8)


def test_touchdown_foot_velocity_threshold_bound_and_reset():
  asset = MagicMock()
  asset.data.site_lin_vel_w = torch.full((2, 4, 3), 100.0)
  sensor = MagicMock()
  sensor.compute_first_contact.return_value = torch.ones(2, 4, dtype=torch.bool)
  env = MagicMock()
  env.step_dt = 0.02
  env.extras = {"log": {}}
  env.scene.__getitem__ = lambda _, name: {"robot": asset, "feet": sensor}[name]
  asset_cfg = SceneEntityCfg("robot", site_ids=[0, 1, 2, 3])
  cfg = RewardTermCfg(
    func=touchdown_foot_velocity,
    weight=-0.2,
    params={"asset_cfg": asset_cfg},
  )
  reward = touchdown_foot_velocity(cfg=cfg, env=env)
  reward.previous_foot_velocity.fill_(100.0)

  cost = reward(env, sensor_name="feet", asset_cfg=asset_cfg, max_penalty=25.0)
  torch.testing.assert_close(cost, torch.full((2,), 25.0))

  reward.reset(env_ids=torch.tensor([1]))
  torch.testing.assert_close(
    reward.previous_foot_velocity[1], torch.zeros_like(reward.previous_foot_velocity[1])
  )


def test_root_tilt_barrier_has_free_margin_and_is_bounded():
  asset = MagicMock()
  # Upright, 30 degrees, and 90 degrees of tilt.
  asset.data.projected_gravity_b = torch.tensor(
    [[0.0, 0.0, -1.0], [0.5, 0.0, -math.sqrt(0.75)], [1.0, 0.0, 0.0]]
  )
  env = MagicMock()
  env.scene.__getitem__ = MagicMock(return_value=asset)

  cost = root_tilt_barrier(
    env,
    free_angle=math.radians(15.0),
    angle_scale=math.radians(15.0),
    max_penalty=9.0,
  )

  torch.testing.assert_close(cost, torch.tensor([0.0, 1.0, 9.0]), atol=1e-5, rtol=0)


def test_action_magnitude_excess_has_free_band_and_is_bounded() -> None:
  env = MagicMock()
  env.action_manager.active_terms = ("joint_pos",)
  env.action_manager.action_term_dim = (3,)
  env.action_manager.action = torch.tensor(
    [[-1.5, 0.0, 1.5], [-2.0, 1.75, 1.5], [100.0, 100.0, 100.0]]
  )

  cost = action_magnitude_excess(
    env,
    action_name="joint_pos",
    free_limit=1.5,
    action_limit=2.0,
    max_penalty=3.0,
  )

  torch.testing.assert_close(cost, torch.tensor([0.0, 1.25, 3.0]))
  with pytest.raises(ValueError, match="greater than free_limit"):
    action_magnitude_excess(
      env, action_name="joint_pos", free_limit=2.0, action_limit=2.0
    )


def _tracking_env(
  lin_vel_b: torch.Tensor, ang_vel_b: torch.Tensor, command: torch.Tensor
) -> MagicMock:
  """Mocked env exposing only what the four tracking rewards read."""
  env = MagicMock()
  asset = MagicMock()
  asset.data.root_link_lin_vel_b = lin_vel_b
  asset.data.root_link_ang_vel_b = ang_vel_b
  env.scene.__getitem__ = MagicMock(return_value=asset)
  env.command_manager.get_command.return_value = command
  return env


def test_off_axis_body_motion_does_not_discount_the_reference_trackers() -> None:
  """The whole claim behind ``*_xy`` / ``*_yaw``, in one test.

  mjlab's shared trackers fold vertical velocity into the linear exponential and
  roll/pitch rate into the angular one; the HIM reference that climbs stairs does
  neither. Climbing a riser requires exactly that motion, and since tracking carries
  ~99% of the positive reward budget the off-axis terms suppress it multiplicatively --
  measured at a 0.063 factor on the angular term in a live 2048-env run.
  """
  std = 0.5  # std**2 = 0.25, the reference's tracking_sigma.

  # A robot tracking its command perfectly in the commanded axes, while also moving
  # vertically at 0.3 m/s and pitching at 0.8 rad/s -- i.e. climbing a step.
  command = torch.tensor([[0.5, 0.0, 0.0]])
  lin_vel_b = torch.tensor([[0.5, 0.0, 0.3]])
  ang_vel_b = torch.tensor([[0.0, 0.8, 0.0]])
  env = _tracking_env(lin_vel_b, ang_vel_b, command)
  # The reference forms see a perfectly tracked command and pay full value.
  assert track_linear_velocity_xy(
    env, std=std, command_name="twist"
  ).item() == pytest.approx(1.0)
  assert track_angular_velocity_yaw(
    env, std=std, command_name="twist"
  ).item() == pytest.approx(1.0)

  # The shared forms discount the same behaviour, the angular one severely.
  shared_lin = track_linear_velocity(env, std=std, command_name="twist").item()
  shared_ang = track_angular_velocity(env, std=std, command_name="twist").item()
  assert shared_lin == pytest.approx(math.exp(-(0.3**2) / 0.25))  # 0.698
  assert shared_ang == pytest.approx(math.exp(-(0.8**2) / 0.25))  # 0.077
  assert shared_ang < 0.1, (
    "pure body pitch must be what throttles the shared angular tracker; this is the "
    "0.063 factor measured on the rough task"
  )

  # On-axis error must still be tracked identically -- the variants drop off-axis
  # terms only, they do not weaken the command-following signal.
  env_err = _tracking_env(
    torch.tensor([[0.2, 0.0, 0.0]]),
    torch.tensor([[0.0, 0.0, 0.4]]),
    torch.tensor([[0.5, 0.0, 0.0]]),
  )
  assert track_linear_velocity_xy(
    env_err, std=std, command_name="twist"
  ).item() == pytest.approx(math.exp(-(0.3**2) / 0.25))
  assert track_angular_velocity_yaw(
    env_err, std=std, command_name="twist"
  ).item() == pytest.approx(math.exp(-(0.4**2) / 0.25))


def _edge_sensor(heights: torch.Tensor, max_distance: float = 1.0) -> MagicMock:
  """Mocked TerrainHeightSensor with reduction="none" -> heights [B, F, N]."""
  sensor = MagicMock()
  # Assign __class__ rather than passing spec=: the production code needs both an
  # isinstance check to pass AND access to `cfg.max_distance`, and a spec'd mock
  # rejects `cfg` because it is a class annotation rather than an attribute.
  sensor.__class__ = TerrainHeightSensor  # pyright: ignore[reportAttributeAccessIssue]
  sensor.data.heights = heights
  sensor.cfg.max_distance = max_distance
  return sensor


def test_terrain_height_spread_reads_step_height_and_ignores_missed_rays() -> None:
  """The edge detector must measure terrain variation, not raycast misses.

  A ring ray that misses is reported as ``max_distance`` by ``TerrainHeightSensor``,
  so a naive max-minus-min would read ~1 m of spread for any foot near a drop-off --
  precisely where this term is used.
  """
  # Foot 0: flat ground.  Foot 1: straddling a 0.12 m step.
  # Foot 2: flat, but one ray missed.  Foot 3: only one valid ray.
  heights = torch.tensor(
    [
      [
        [0.02, 0.02, 0.02, 0.02],
        [0.02, 0.02, 0.14, 0.14],
        [0.02, 0.02, 0.02, 1.00],
        [0.03, 1.00, 1.00, 1.00],
      ]
    ]
  )
  spread = terrain_height_spread(_edge_sensor(heights), max_distance=1.0)
  torch.testing.assert_close(spread, torch.tensor([[0.0, 0.12, 0.0, 0.0]]))


def test_terrain_height_spread_rejects_a_reduced_sensor() -> None:
  """A sensor built without reduction="none" gives [B, F] and cannot work."""
  with pytest.raises(ValueError, match='reduction="none"'):
    terrain_height_spread(_edge_sensor(torch.zeros(2, 4)), max_distance=1.0)


def test_feet_on_edge_only_charges_loaded_feet_over_the_threshold() -> None:
  contact = MagicMock()
  #                     flat   step   step   flat
  contact.data.found = torch.tensor([[1, 1, 0, 1]])
  heights = torch.tensor(
    [
      [
        [0.02, 0.02, 0.02, 0.02],  # flat, in contact      -> no charge
        [0.02, 0.02, 0.14, 0.14],  # on a step, in contact -> CHARGED
        [0.02, 0.02, 0.14, 0.14],  # on a step, AIRBORNE   -> no charge
        [0.02, 0.02, 0.06, 0.06],  # 0.04 < threshold      -> no charge
      ]
    ]
  )
  height_sensor = _edge_sensor(heights)
  env = MagicMock()
  env.extras = {"log": {}}
  env.scene.terrain = None
  env.scene.__getitem__ = MagicMock(
    side_effect=lambda name: contact if "ground_contact" in name else height_sensor
  )
  term = feet_on_edge(
    RewardTermCfg(func=feet_on_edge, weight=-0.25, params={"height_sensor_name": "s"}),
    env,
  )
  cost = term(
    env,
    sensor_name="feet_ground_contact",
    height_sensor_name="foot_edge_scan",
    edge_threshold=0.06,
  )
  torch.testing.assert_close(cost, torch.tensor([1.0]))
  assert env.extras["log"]["Metrics/foot_on_edge_frac"].item() == pytest.approx(0.25)


def test_foot_clearance_body_uses_bounded_tanh_speed_and_command_gate() -> None:
  asset = MagicMock()
  asset.data.root_link_pos_w = torch.zeros(2, 3)
  asset.data.root_link_lin_vel_w = torch.zeros(2, 3)
  asset.data.root_link_quat_w = _identity_quat(2)
  asset.data.site_pos_w = torch.tensor(
    [
      [[0.0, 0.0, -0.27], [0.0, 0.0, -0.27]],
      [[0.0, 0.0, -0.27], [0.0, 0.0, -0.27]],
    ]
  )
  asset.data.site_lin_vel_w = torch.tensor(
    [
      [[10.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
      [[10.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
    ]
  )
  env = MagicMock()
  env.extras = {"log": {}}
  env.scene.__getitem__ = MagicMock(return_value=asset)
  env.command_manager.get_command.return_value = torch.tensor(
    [[0.3, 0.0, 0.0], [0.0, 0.0, 0.0]]
  )
  asset_cfg = SceneEntityCfg("robot", site_ids=[0, 1])

  reward = feet_clearance_body(
    env,
    target_height=-0.17,
    speed_tanh_mult=2.0,
    command_name="twist",
    command_threshold=0.1,
    asset_cfg=asset_cfg,
  )

  assert reward[0].item() == pytest.approx(0.02, rel=1.0e-4)
  assert reward[1].item() == 0.0


def test_excessive_contact_force_uses_substep_peak_and_free_threshold() -> None:
  sensor = MagicMock()
  sensor.data.force = torch.zeros(2, 2, 3)
  sensor.data.force_history = torch.tensor(
    [
      [
        [[0.0, 0.0, 80.0], [0.0, 0.0, 120.0]],
        [[0.0, 0.0, 99.0], [0.0, 0.0, 100.0]],
      ],
      [
        [[0.0, 0.0, 10.0], [0.0, 0.0, 50.0]],
        [[0.0, 0.0, 60.0], [0.0, 0.0, 70.0]],
      ],
    ]
  )
  env = MagicMock()
  env.extras = {"log": {}}
  env.scene.__getitem__ = MagicMock(return_value=sensor)

  reward = excessive_contact_force(
    env, sensor_name="feet_ground_contact", force_threshold=100.0
  )

  torch.testing.assert_close(reward, torch.tensor([400.0, 0.0]))


def test_feet_stumble_uses_peak_horizontal_to_vertical_ratio() -> None:
  sensor = MagicMock()
  sensor.data.force = torch.zeros(2, 1, 3)
  sensor.data.force_history = torch.tensor(
    [
      [[[50.0, 0.0, 10.0], [0.0, 0.0, 20.0]]],
      [[[30.0, 0.0, 10.0], [0.0, 0.0, 20.0]]],
    ]
  )
  asset = MagicMock()
  asset.data.projected_gravity_b = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
  env = MagicMock()
  env.extras = {"log": {}}
  env.scene.__getitem__ = MagicMock(
    side_effect=lambda name: sensor if name == "contact" else asset
  )

  reward = feet_stumble(
    env,
    sensor_name="contact",
    horizontal_vertical_ratio=4.0,
    asset_cfg=SceneEntityCfg("robot"),
  )

  torch.testing.assert_close(reward, torch.tensor([1.0, 0.0]))


def test_diagonal_gait_pairing_and_standing_gate() -> None:
  sensor = MagicMock()
  sensor.primary_names = ["FL", "FR", "RL", "RR"]
  sensor.cfg.name = "feet"
  # Env 0 is a perfect FL/RR versus FR/RL trot. Env 1 has the same timing but
  # is standing still, so gait shaping must be disabled.
  sensor.data.current_air_time = torch.tensor(
    [[0.0, 0.1, 0.1, 0.0], [0.0, 0.1, 0.1, 0.0]]
  )
  sensor.data.current_contact_time = torch.tensor(
    [[0.1, 0.0, 0.0, 0.1], [0.1, 0.0, 0.0, 0.1]]
  )
  asset = MagicMock()
  asset.data.root_link_lin_vel_b = torch.tensor([[0.6, 0.0, 0.0], [0.0, 0.0, 0.0]])
  asset.data.projected_gravity_b = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
  env = MagicMock()
  env.scene.__getitem__ = MagicMock(
    side_effect=lambda name: sensor if name == "feet" else asset
  )
  env.command_manager.get_command.return_value = torch.zeros(2, 3)
  params = {
    "sensor_name": "feet",
    "synced_feet_pairs": (("FL", "RR"), ("FR", "RL")),
    "std": math.sqrt(0.5),
    "max_err": 0.2,
    "command_name": "twist",
    "command_threshold": 0.1,
    "velocity_threshold": 0.5,
    "asset_cfg": SceneEntityCfg("robot"),
  }
  cfg = RewardTermCfg(func=diagonal_gait_reward, weight=0.3, params=params)
  term = diagonal_gait_reward(cfg, env)

  reward = term(
    env,
    sensor_name="feet",
    synced_feet_pairs=(("FL", "RR"), ("FR", "RL")),
    std=math.sqrt(0.5),
    max_err=0.2,
    command_name="twist",
    command_threshold=0.1,
    velocity_threshold=0.5,
    asset_cfg=SceneEntityCfg("robot"),
  )

  assert 0.0 < reward[0].item() <= 1.0
  assert reward[1].item() == 0.0


def test_yaw_frame_tracking_does_not_charge_a_pitched_robot_for_climbing() -> None:
  """Body-frame tracking measures velocity along a PITCHED axis; yaw-frame does not.

  Even after dropping the v_z term, comparing the command against
  ``root_link_lin_vel_b`` charges a climbing robot: at pitch t the body-frame x
  component is ``v_horiz*cos(t) - v_vert*sin(t)``. The reference swaps in the
  yaw-frame form for exactly this reason.
  """
  std = 0.5  # std**2 = 0.25, the reference's tracking_sigma.
  pitch = math.radians(20.0)

  # Climbing a stair: pitched 20 deg nose-up, moving at the commanded 0.5 m/s
  # horizontally while also rising at 0.2 m/s.
  v_horiz, v_vert = 0.5, 0.2
  command = torch.tensor([[v_horiz, 0.0, 0.0]])
  world_vel = torch.tensor([[v_horiz, 0.0, v_vert]])
  quat_w = _quat_from_pitch(pitch)
  body_vel = quat_apply_inverse(quat_w, world_vel)

  env = MagicMock()
  asset = MagicMock()
  asset.data.root_link_lin_vel_b = body_vel
  asset.data.root_link_lin_vel_w = world_vel
  asset.data.root_link_quat_w = quat_w
  env.scene.__getitem__ = MagicMock(return_value=asset)
  env.command_manager.get_command.return_value = command

  # The yaw frame strips pitch, so the horizontal command is tracked exactly.
  assert track_linear_velocity_xy_yaw_frame(
    env, std=std, command_name="twist"
  ).item() == pytest.approx(1.0, abs=1e-6)

  # The body frame sees v_horiz*cos(t) - v_vert*sin(t) instead, and charges for the
  # difference -- about 4% of the dominant reward at this pitch.
  expected_body_x = v_horiz * math.cos(pitch) - v_vert * math.sin(pitch)
  body_score = track_linear_velocity_xy(env, std=std, command_name="twist").item()
  assert body_score == pytest.approx(
    math.exp(-((v_horiz - expected_body_x) ** 2) / 0.25), abs=1e-5
  )
  assert 0.93 < body_score < 0.97, body_score

  # On level ground the two forms must agree exactly -- this changes climbing only.
  level_env = MagicMock()
  level_asset = MagicMock()
  flat_vel = torch.tensor([[v_horiz, 0.0, 0.0]])
  level_asset.data.root_link_lin_vel_b = flat_vel
  level_asset.data.root_link_lin_vel_w = flat_vel
  level_asset.data.root_link_quat_w = _identity_quat(1)
  level_env.scene.__getitem__ = MagicMock(return_value=level_asset)
  level_env.command_manager.get_command.return_value = command
  yaw_frame_score = track_linear_velocity_xy_yaw_frame(
    level_env, std=std, command_name="twist"
  ).item()
  body_frame_score = track_linear_velocity_xy(
    level_env, std=std, command_name="twist"
  ).item()
  assert yaw_frame_score == pytest.approx(body_frame_score)


def _trot_gate_env(terrain_types, sub_terrain_names):
  """Four envs, all in an identical perfect trot, spread across terrain columns.

  Identical gait means any per-env difference in the reward can only come from
  the terrain gate, which is what these tests are pinning.
  """
  sensor = MagicMock()
  sensor.primary_names = ["FL", "FR", "RL", "RR"]
  sensor.cfg.name = "feet"
  n = len(terrain_types)
  sensor.data.current_air_time = torch.tensor([[0.0, 0.1, 0.1, 0.0]] * n)
  sensor.data.current_contact_time = torch.tensor([[0.1, 0.0, 0.0, 0.1]] * n)
  asset = MagicMock()
  asset.data.root_link_lin_vel_b = torch.tensor([[0.6, 0.0, 0.0]] * n)
  asset.data.projected_gravity_b = torch.tensor([[0.0, 0.0, -1.0]] * n)
  env = MagicMock()
  env.num_envs = n
  env.device = "cpu"
  env.scene.__getitem__ = MagicMock(
    side_effect=lambda name: sensor if name == "feet" else asset
  )
  env.command_manager.get_command.return_value = torch.zeros(n, 3)
  if sub_terrain_names is None:
    env.scene.terrain = None
  else:
    env.scene.terrain = SimpleNamespace(
      terrain_types=torch.tensor(terrain_types),
      cfg=SimpleNamespace(
        terrain_generator=SimpleNamespace(
          sub_terrains={name: object() for name in sub_terrain_names}
        )
      ),
    )
  return env


_TROT_PARAMS: dict[str, Any] = {
  "sensor_name": "feet",
  "synced_feet_pairs": (("FL", "RR"), ("FR", "RL")),
  "std": math.sqrt(0.5),
  "max_err": 0.2,
  "command_name": "twist",
  "command_threshold": 0.1,
  "velocity_threshold": 0.5,
  "asset_cfg": SceneEntityCfg("robot"),
}


def _call_trot(env, **overrides):
  cfg = RewardTermCfg(func=diagonal_gait_reward, weight=0.3, params=dict(_TROT_PARAMS))
  term = diagonal_gait_reward(cfg, env)
  return term(env, **{**_TROT_PARAMS, **overrides})


def test_diagonal_gait_terrain_gate_zeroes_only_the_excluded_columns() -> None:
  """Envs 0/1 are on gated columns, envs 2/3 on stairs, gait identical."""
  names = ("flat", "hf_pyramid_slope", "linear_stairs_up", "linear_stairs_down")
  env = _trot_gate_env([0, 1, 2, 3], names)

  gated = _call_trot(env, terrain_names=("flat", "hf_pyramid_slope"))
  ungated = _call_trot(env, terrain_names=None)

  # Included columns keep the full ungated value...
  torch.testing.assert_close(gated[:2], ungated[:2])
  assert torch.all(gated[:2] > 0.0)
  # ...and excluded columns are exactly zero. An inverted or ignored mask fails.
  assert torch.all(gated[2:] == 0.0)
  assert torch.all(ungated[2:] > 0.0)


def test_diagonal_gait_without_a_terrain_gate_is_unchanged() -> None:
  """Pins the ungated path so the rough task's profile-c arm cannot drift."""
  names = ("flat", "linear_stairs_up")
  env = _trot_gate_env([0, 0, 1, 1], names)

  default = _call_trot(env)
  explicit_none = _call_trot(env, terrain_names=None)

  torch.testing.assert_close(default, explicit_none)
  assert torch.all(default > 0.0)


def test_diagonal_gait_gate_is_inactive_when_it_cannot_be_resolved() -> None:
  """Fixed-terrain evaluation swaps in a single sub-terrain; must not raise."""
  # Stairs-only evaluation: none of the gated names exist.
  env = _trot_gate_env([0, 0], ("linear_stairs_up",))
  reward = _call_trot(env, terrain_names=("flat", "hf_pyramid_slope"))
  assert torch.all(reward == 0.0)

  # Flat-only evaluation: the gate resolves and stays active everywhere.
  env = _trot_gate_env([0, 0], ("flat",))
  reward = _call_trot(env, terrain_names=("flat", "hf_pyramid_slope"))
  assert torch.all(reward > 0.0)

  # No terrain at all (non-generator scene) must be inactive, not a crash.
  env = _trot_gate_env([0, 0], None)
  reward = _call_trot(env, terrain_names=("flat",))
  assert torch.all(reward == 0.0)


def _feet_regulation_env(heights, speeds_xy):
  """Env stub: `heights` is [B, F] above terrain, `speeds_xy` is [B, F, 2]."""
  heights = torch.tensor(heights)
  asset = MagicMock()
  asset.data.site_lin_vel_w = torch.tensor(speeds_xy)
  sensor = MagicMock(spec=TerrainHeightSensor)
  sensor.__class__ = TerrainHeightSensor  # pyright: ignore[reportAttributeAccessIssue]
  sensor.data.heights = heights
  env = MagicMock()
  env.device = "cpu"
  env.scene.__getitem__ = MagicMock(
    side_effect=lambda name: sensor if name == "height" else asset
  )
  return env


def test_feet_regulation_penalises_skimming_far_more_than_a_lifted_foot() -> None:
  """CTS paper eq. (9): ||v_xy||^2 * exp(-p_z / (0.025 * h_des)).

  The point of the term is that the same horizontal speed is cheap when the foot is clear
  and expensive when it is skimming, so the cheap way to move a foot forward is to lift
  it. At the 0.33 m base target the decay scale is 8.25 mm.
  """
  # Same 1 m/s forward speed at three heights: on the ground, 15 mm (the measured
  # skimming gait), and 50 mm (properly cleared).
  env = _feet_regulation_env(
    heights=[[0.0], [0.015], [0.050]],
    speeds_xy=[[[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]],
  )

  cost = feet_regulation(
    env,
    height_sensor_name="height",
    base_height_target=0.33,
    asset_cfg=SceneEntityCfg("robot", site_names=("foot",)),
  )

  scale = 0.025 * 0.33
  expected = torch.tensor(
    [math.exp(0.0), math.exp(-0.015 / scale), math.exp(-0.050 / scale)]
  )
  torch.testing.assert_close(cost, expected, atol=1e-6, rtol=1e-5)
  # Strictly decreasing in height, and a cleared foot costs almost nothing.
  assert cost[0] > cost[1] > cost[2]
  assert cost[2] / cost[0] < 0.01


def test_feet_regulation_is_quadratic_in_speed_and_sums_over_feet() -> None:
  env = _feet_regulation_env(
    heights=[[0.0, 0.0]],
    speeds_xy=[[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]],
  )

  cost = feet_regulation(
    env,
    height_sensor_name="height",
    base_height_target=0.33,
    asset_cfg=SceneEntityCfg("robot", site_names=("a", "b")),
  )

  # On the ground the proximity factor is 1, so this is 1^2 + 2^2.
  torch.testing.assert_close(cost, torch.tensor([5.0]))


def test_feet_regulation_ignores_vertical_speed() -> None:
  """Vertical takeoff must be free, or the term would fight the lift it exists to buy."""
  env = _feet_regulation_env(heights=[[0.0]], speeds_xy=[[[0.0, 0.0, 5.0]]])

  cost = feet_regulation(
    env,
    height_sensor_name="height",
    base_height_target=0.33,
    asset_cfg=SceneEntityCfg("robot", site_names=("foot",)),
  )

  torch.testing.assert_close(cost, torch.tensor([0.0]))


def test_feet_regulation_rejects_invalid_scales() -> None:
  env = _feet_regulation_env(heights=[[0.0]], speeds_xy=[[[1.0, 0.0, 0.0]]])
  cfg = SceneEntityCfg("robot", site_names=("foot",))
  with pytest.raises(ValueError):
    feet_regulation(
      env, height_sensor_name="height", base_height_target=0.0, asset_cfg=cfg
    )
  with pytest.raises(ValueError):
    feet_regulation(
      env,
      height_sensor_name="height",
      base_height_target=0.33,
      decay_fraction=0.0,
      asset_cfg=cfg,
    )


def test_dont_wait_fires_exactly_at_the_clamp_band_minimum() -> None:
  """The commanded speed is compared by magnitude, so the band's lower edge counts.

  ``UniformVelocityCommand``'s directional-terrain clamp is ``|x|.clamp(lo, hi)``, which
  puts a point mass at exactly ``lo``. With ``lo == command_threshold == 0.3``, a raw
  ``command[:, 0] > threshold`` test is False there -- so the term went silent for over a
  third of the samples on precisely the columns it matters on.
  """
  command = torch.tensor([[0.30, 0.0, 0.0], [0.50, 0.0, 0.0]])
  lin_vel = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
  env = _rpo_env(command=command, lin_vel_b=lin_vel)

  cost = dont_wait(env, command_name="twist", command_threshold=0.3)

  # Stopped under a 0.30 command is penalised, not excused.
  torch.testing.assert_close(cost, torch.tensor([1.0, 1.0]))


def test_dont_wait_grades_reverse_commands_along_the_commanded_direction() -> None:
  """A reverse command must still oblige the robot to move -- backwards.

  Read off the raw ``command[:, 0]``, a negative command reads as "no command" and the
  term goes silent exactly where the standing-still optimum it exists to close is easiest
  to fall into.
  """
  # Commanded -0.5 m/s (reverse) in every env; actual forward speed varies.
  command = torch.tensor([[-0.5, 0.0, 0.0]] * 5)
  lin_vel = torch.tensor(
    [
      [-0.4, 0.0, 0.0],  # tracking the reverse command: no cost
      [-0.10, 0.0, 0.0],  # creeping backwards
      [0.0, 0.0, 0.0],  # stopped
      [0.05, 0.0, 0.0],  # drifting the wrong way
      [0.5, 0.0, 0.0],  # fully reversed relative to the command
    ]
  )
  env = _rpo_env(command=command, lin_vel_b=lin_vel)

  cost = dont_wait(env, command_name="twist")

  # Mirror image of the forward case, which is the point.
  torch.testing.assert_close(cost, torch.tensor([0.0, 1.0, 1.0, 2.0, 3.0]))
