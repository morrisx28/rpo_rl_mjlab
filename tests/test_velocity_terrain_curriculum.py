"""Tests for the velocity terrain-level curriculum."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from mjlab.envs.mdp.metrics import command_aligned_progress_integral
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp.curriculums import (
  terrain_levels_command_progress,
  terrain_levels_command_ratio,
  terrain_levels_vel,
)


class _FakeTerrain:
  """Minimal terrain stub implementing the real level-update arithmetic."""

  def __init__(self, num_envs: int, size: float = 8.0):
    self.terrain_levels = torch.zeros(num_envs, dtype=torch.long)
    self.terrain_types = torch.zeros(num_envs, dtype=torch.long)
    self.max_terrain_level = 10
    # [num_rows, num_cols, 3]. One column, enough rows for promotion.
    self.terrain_origins = torch.zeros(self.max_terrain_level, 1, 3)
    self.env_origins = torch.zeros(num_envs, 3)
    self.cfg = SimpleNamespace(
      terrain_generator=SimpleNamespace(size=(size, size), sub_terrains={})
    )

  def update_env_origins(self, env_ids, move_up, move_down):
    # Mirror TerrainEntity.update_env_origins exactly, including the cap-wrap
    # branch and the env_origins write, so the fake can't pass vacuously.
    self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
    self.terrain_levels[env_ids] = torch.where(
      self.terrain_levels[env_ids] >= self.max_terrain_level,
      torch.randint_like(self.terrain_levels[env_ids], self.max_terrain_level),
      torch.clip(self.terrain_levels[env_ids], 0),
    )
    self.env_origins[env_ids] = self.terrain_origins[
      self.terrain_levels[env_ids], self.terrain_types[env_ids]
    ]


def _make_env(terrain: _FakeTerrain, common_step_counter: int, walked: float):
  num_envs = terrain.terrain_levels.shape[0]
  # Robot has "walked" `walked` meters in x from its origin.
  asset = Mock()
  asset.data.root_link_pos_w = torch.tensor([[walked, 0.0, 0.0]] * num_envs)

  env = Mock()
  env.common_step_counter = common_step_counter
  env.max_episode_length_s = 20.0
  env.scene.__getitem__ = Mock(return_value=asset)
  env.scene.terrain = terrain
  env.scene.env_origins = torch.zeros(num_envs, 3)
  # Zero command so move_down stays inactive; isolates move_up behavior.
  env.command_manager.get_command = Mock(return_value=torch.zeros(num_envs, 2))
  return env


def test_first_reset_does_not_promote_levels():
  """On the initial reset the far spawn/origin gap must not bump levels."""
  terrain = _FakeTerrain(num_envs=4, size=8.0)
  # walked >> size/2 (=4.0), which would normally trigger move_up.
  env = _make_env(terrain, common_step_counter=0, walked=100.0)

  terrain_levels_vel(
    env, torch.arange(4), command_name="twist", asset_cfg=SceneEntityCfg("robot")
  )

  assert torch.all(terrain.terrain_levels == 0)


def test_subsequent_reset_promotes_on_long_walk():
  """After stepping, a long walk still promotes the level as before."""
  terrain = _FakeTerrain(num_envs=4, size=8.0)
  env = _make_env(terrain, common_step_counter=1, walked=100.0)

  terrain_levels_vel(
    env, torch.arange(4), command_name="twist", asset_cfg=SceneEntityCfg("robot")
  )

  assert torch.all(terrain.terrain_levels == 1)


def _perfect_tracker_path(segments, dt=0.02):
  """Integrate the path a policy that tracks ``cmd`` exactly would follow.

  ``segments`` is a list of ``(seconds, vx, vy, yaw_rate)`` in the body frame.
  Returns the net xy displacement, the elapsed time, the command-aligned path
  integral and the commanded-distance integral -- i.e. everything the two
  curriculum terms read, for the same trajectory.
  """
  import math

  x = y = yaw = 0.0
  elapsed = 0.0
  progress_sum = 0.0
  target_sum = 0.0
  for seconds, vx, vy, yaw_rate in segments:
    for _ in range(int(round(seconds / dt))):
      x += (math.cos(yaw) * vx - math.sin(yaw) * vy) * dt
      y += (math.sin(yaw) * vx + math.cos(yaw) * vy) * dt
      yaw += yaw_rate * dt
      speed = math.hypot(vx, vy)
      # A perfect tracker's body velocity IS the command, so the command-aligned
      # component equals the commanded speed.
      progress_sum += speed * dt
      target_sum += speed * dt
      elapsed += dt
  return math.hypot(x, y), elapsed, progress_sum, target_sum, segments[-1]


def _make_progress_env(terrain, progress_sum, target_sum, num_envs=4):
  env = Mock()
  env.common_step_counter = 1
  env.step_dt = 0.02
  env.scene.terrain = terrain
  env.episode_length_buf = torch.full((num_envs,), 1000, dtype=torch.long)
  env.termination_manager.time_outs = torch.ones(num_envs, dtype=torch.bool)
  env.termination_manager.active_terms = []
  env._command_progress_sum = torch.full((num_envs,), float(progress_sum))
  env._command_target_sum = torch.full((num_envs,), float(target_sum))
  return env


def _make_displacement_env(terrain, distance, elapsed, final_cmd, num_envs=4):
  asset = Mock()
  asset.data.root_link_pos_w = torch.tensor([[distance, 0.0, 0.0]] * num_envs)
  env = Mock()
  env.common_step_counter = 1
  env.step_dt = 0.02
  env.scene.__getitem__ = Mock(return_value=asset)
  env.scene.terrain = terrain
  env.scene.env_origins = torch.zeros(num_envs, 3)
  env.episode_length_buf = torch.full(
    (num_envs,), int(round(elapsed / 0.02)), dtype=torch.long
  )
  env.termination_manager.time_outs = torch.ones(num_envs, dtype=torch.bool)
  env.termination_manager.active_terms = []
  _, vx, vy, _ = final_cmd
  env.command_manager.get_command = Mock(
    return_value=torch.tensor([[vx, vy]] * num_envs)
  )
  return env


def _ratio_from_stats(stats):
  return float(stats["achieved_ratio"])


# (name, segments) -- the two omnidirectional cases the displacement metric
# cannot score: a mid-episode reversal, and a sustained yaw command.
_OMNI_CASES = (
  ("mid-episode reversal", [(10.0, 0.8, 0.0, 0.0), (10.0, -0.8, 0.0, 0.0)]),
  ("sustained yaw", [(20.0, 0.5, 0.0, 0.6)]),
)


@pytest.mark.parametrize("name,segments", _OMNI_CASES)
def test_command_progress_scores_a_perfect_tracker_at_one(name, segments):
  """The whole point of the term: a perfect tracker is 1.0 for any command."""
  _, _, progress_sum, target_sum, _ = _perfect_tracker_path(segments)
  terrain = _FakeTerrain(num_envs=4, size=8.0)
  env = _make_progress_env(terrain, progress_sum, target_sum)

  stats = terrain_levels_command_progress(env, torch.arange(4))

  assert _ratio_from_stats(stats) == pytest.approx(1.0, abs=1e-6), name
  # 1.0 > move_up_ratio 0.8, so the tracker is rewarded rather than demoted.
  assert torch.all(terrain.terrain_levels == 1), name


@pytest.mark.parametrize("name,segments", _OMNI_CASES)
def test_displacement_curriculum_demotes_the_same_perfect_tracker(name, segments):
  """Documents the defect the new term fixes, so it cannot silently return."""
  distance, elapsed, _, _, final_cmd = _perfect_tracker_path(segments)
  terrain = _FakeTerrain(num_envs=4, size=8.0)
  env = _make_displacement_env(terrain, distance, elapsed, final_cmd)

  stats = terrain_levels_command_ratio(
    env,
    torch.arange(4),
    command_name="twist",
    asset_cfg=SceneEntityCfg("robot"),
    move_up_ratio=0.8,
    move_down_ratio=0.55,
  )

  # The identical flawless trajectory scores under the demote threshold.
  assert _ratio_from_stats(stats) < 0.55, name
  assert torch.all(terrain.terrain_levels == 0), name


def test_command_progress_demotes_a_policy_that_tracks_half_the_command():
  terrain = _FakeTerrain(num_envs=4, size=8.0)
  env = _make_progress_env(terrain, progress_sum=4.0, target_sum=10.0)

  stats = terrain_levels_command_progress(env, torch.arange(4))

  assert _ratio_from_stats(stats) == pytest.approx(0.4)
  assert torch.all(terrain.terrain_levels == 0)


def test_command_progress_ignores_envs_with_a_short_commanded_path():
  """A near-standing env must neither promote nor demote."""
  terrain = _FakeTerrain(num_envs=4, size=8.0)
  env = _make_progress_env(terrain, progress_sum=0.0, target_sum=0.2)

  terrain_levels_command_progress(env, torch.arange(4), min_command_distance=1.0)

  assert torch.all(terrain.terrain_levels == 0)


def test_command_progress_does_not_move_levels_on_the_first_reset():
  terrain = _FakeTerrain(num_envs=4, size=8.0)
  env = _make_progress_env(terrain, progress_sum=100.0, target_sum=100.0)
  env.common_step_counter = 0

  terrain_levels_command_progress(env, torch.arange(4))

  assert torch.all(terrain.terrain_levels == 0)


def test_command_progress_refuses_to_run_without_its_accumulator():
  """Silently scoring zero would demote every env forever."""
  terrain = _FakeTerrain(num_envs=4, size=8.0)
  env = _make_progress_env(terrain, 10.0, 10.0)
  del env._command_progress_sum

  with pytest.raises(RuntimeError, match="command_aligned_progress_integral"):
    terrain_levels_command_progress(env, torch.arange(4))


def _make_accumulator_env(num_envs=3):
  """Env stub for the metrics accumulator: identity yaw, controllable velocity."""
  asset = Mock()
  asset.data.root_link_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * num_envs)
  asset.data.root_link_lin_vel_w = torch.zeros(num_envs, 3)
  env = Mock()
  env.num_envs = num_envs
  env.device = "cpu"
  env.step_dt = 0.1
  env.scene.__getitem__ = Mock(return_value=asset)
  env.command_manager.get_command = Mock(return_value=torch.zeros(num_envs, 3))
  return env, asset


def test_accumulator_integrates_the_command_aligned_speed():
  env, asset = _make_accumulator_env()
  term = command_aligned_progress_integral(Mock(), env)

  # Command 0.5 m/s forward, tracked exactly, for 10 steps of 0.1 s = 1.0 m.
  env.command_manager.get_command = Mock(
    return_value=torch.tensor([[0.5, 0.0, 0.0]] * 3)
  )
  asset.data.root_link_lin_vel_w = torch.tensor([[0.5, 0.0, 0.0]] * 3)
  for _ in range(10):
    term(env, command_name="twist")

  assert torch.allclose(term.progress_sum, torch.full((3,), 0.5), atol=1e-6)
  assert torch.allclose(term.target_sum, torch.full((3,), 0.5), atol=1e-6)
  # A perfect tracker's ratio is 1.0 -- the property the curriculum relies on.
  assert torch.allclose(term.progress_sum / term.target_sum, torch.ones(3))


def test_accumulator_counts_reverse_progress_against_the_policy():
  """Walking opposite the command must not read as progress."""
  env, asset = _make_accumulator_env()
  term = command_aligned_progress_integral(Mock(), env)
  env.command_manager.get_command = Mock(
    return_value=torch.tensor([[0.5, 0.0, 0.0]] * 3)
  )
  asset.data.root_link_lin_vel_w = torch.tensor([[-0.5, 0.0, 0.0]] * 3)
  for _ in range(10):
    term(env, command_name="twist")

  assert torch.all(term.progress_sum < 0)
  assert torch.all(term.target_sum > 0)


def test_accumulator_resets_only_the_given_envs():
  env, asset = _make_accumulator_env()
  term = command_aligned_progress_integral(Mock(), env)
  env.command_manager.get_command = Mock(
    return_value=torch.tensor([[0.5, 0.0, 0.0]] * 3)
  )
  asset.data.root_link_lin_vel_w = torch.tensor([[0.5, 0.0, 0.0]] * 3)
  for _ in range(10):
    term(env, command_name="twist")

  term.reset(torch.tensor([1]))

  assert term.progress_sum[1] == 0.0 and term.target_sum[1] == 0.0
  assert term.progress_sum[0] > 0.0 and term.progress_sum[2] > 0.0


def test_accumulator_is_visible_to_the_curriculum_on_the_env():
  """The curriculum reads these off the env, so the stash must alias the buffers."""
  env, _ = _make_accumulator_env()
  term = command_aligned_progress_integral(Mock(), env)

  assert env._command_progress_sum is term.progress_sum
  assert env._command_target_sum is term.target_sum


def test_command_progress_demotes_a_fall_inside_the_window() -> None:
  """A fall must cost a level, or the curriculum has no grip on falling at all.

  Both command-path integrals stop at the fall, so a robot that tracked well for a few
  seconds and then fell still scores ``ratio`` ~1.0 -- above ``move_down_ratio``, so the
  ordinary demotion branch never fires. And ``move_up &= time_outs`` blocks promotion. So
  without ``demote_on_fall_before_s`` a fall is curriculum-neutral: an env that falls on
  every attempt sits at its level indefinitely, neither promoted nor demoted.
  """
  _, _, progress_sum, target_sum, _ = _perfect_tracker_path([(5.0, 0.8, 0.0, 0.0)])
  terrain = _FakeTerrain(num_envs=4, size=8.0)
  terrain.terrain_levels[:] = 5
  env = _make_progress_env(terrain, progress_sum, target_sum)
  # Fell at 5 s: not a time-out, and well inside a 15 s window.
  env.episode_length_buf = torch.full((4,), int(5.0 / 0.02), dtype=torch.long)
  env.termination_manager.time_outs = torch.zeros(4, dtype=torch.bool)

  stats = terrain_levels_command_progress(
    env, torch.arange(4), demote_on_fall_before_s=15.0
  )

  assert _ratio_from_stats(stats) == pytest.approx(1.0, abs=1e-6), (
    "the integrals stop at the fall, so the ratio alone cannot detect it"
  )
  assert torch.all(terrain.terrain_levels == 4)
  assert float(stats["move_down_frac"]) == pytest.approx(1.0)


def test_command_progress_leaves_a_late_fall_alone() -> None:
  """Falling near the end of an episode is not evidence the terrain is too hard."""
  _, _, progress_sum, target_sum, _ = _perfect_tracker_path([(18.0, 0.8, 0.0, 0.0)])
  terrain = _FakeTerrain(num_envs=4, size=8.0)
  terrain.terrain_levels[:] = 5
  env = _make_progress_env(terrain, progress_sum, target_sum)
  env.episode_length_buf = torch.full((4,), int(18.0 / 0.02), dtype=torch.long)
  env.termination_manager.time_outs = torch.zeros(4, dtype=torch.bool)

  terrain_levels_command_progress(env, torch.arange(4), demote_on_fall_before_s=15.0)

  assert torch.all(terrain.terrain_levels == 5), "18 s is outside the 15 s window"


def test_command_progress_without_the_window_cannot_see_a_fall() -> None:
  """Pins the default, which is what made the omission silent."""
  _, _, progress_sum, target_sum, _ = _perfect_tracker_path([(5.0, 0.8, 0.0, 0.0)])
  terrain = _FakeTerrain(num_envs=4, size=8.0)
  terrain.terrain_levels[:] = 5
  env = _make_progress_env(terrain, progress_sum, target_sum)
  env.episode_length_buf = torch.full((4,), int(5.0 / 0.02), dtype=torch.long)
  env.termination_manager.time_outs = torch.zeros(4, dtype=torch.bool)

  stats = terrain_levels_command_progress(env, torch.arange(4))

  assert torch.all(terrain.terrain_levels == 5)
  assert float(stats["move_up_frac"]) == pytest.approx(0.0)
  assert float(stats["move_down_frac"]) == pytest.approx(0.0)


def test_level_stats_separate_a_spread_population_from_a_stuck_one() -> None:
  """``mean`` and ``max`` cannot; ``std`` and ``frac_at_max`` can.

  Under the wrap the steady state is ``pi_j ~ (j+1)`` over R rows, whose mean is
  ``2*(R-1)/3`` *independent of the promotion rate* -- so a mean of 4.0 over 7 rows says
  nothing about whether the policy is capable. Both populations below have the same mean.
  """
  rows = 7
  spread = torch.tensor([j for j in range(rows) for _ in range(j + 1)])  # triangular
  stuck = torch.full((spread.numel(),), 4, dtype=torch.long)
  assert spread.float().mean() == pytest.approx(4.0)
  assert stuck.float().mean() == pytest.approx(4.0)

  out = {}
  for name, levels in (("spread", spread), ("stuck", stuck)):
    terrain = _FakeTerrain(num_envs=levels.numel())
    terrain.max_terrain_level = rows
    terrain.terrain_origins = torch.zeros(rows, 1, 3)
    terrain.terrain_levels = levels.clone()
    env = _make_progress_env(terrain, 1.0, 1.0, num_envs=levels.numel())
    out[name] = terrain_levels_command_progress(env, torch.arange(levels.numel()))

  # Identical means, and max is saturated in both -- neither scalar discriminates.
  assert float(out["spread"]["mean"]) == pytest.approx(
    float(out["stuck"]["mean"]), abs=1.0
  )
  # std: sqrt(3) under the wrap, 0 when stuck.
  assert float(out["spread"]["std"]) == pytest.approx(3.0**0.5, abs=0.05)
  assert float(out["stuck"]["std"]) == pytest.approx(0.0)
  # frac_at_max: 7/28 = 0.25 under the wrap, 0 when stuck below the top.
  assert float(out["spread"]["frac_at_max"]) == pytest.approx(0.25, abs=0.01)
  assert float(out["stuck"]["frac_at_max"]) == pytest.approx(0.0)
  for stats in out.values():
    for key in ("std", "frac_at_max"):
      assert stats[key].ndim == 0, (
        f"{key} must be 0-dim; CurriculumManager calls .item()"
      )


def test_per_column_ratio_isolates_a_failing_sub_terrain() -> None:
  """The scalar the run was missing: *where* tracking is failing.

  Neither the global ``achieved_ratio`` nor the per-column terrain level can say. Under the
  wrap every column sits at the same equilibrium level whether it is flat ground or a
  0.15 m riser, so a failing stair column is invisible in the existing logs -- which is
  what made several readings of this task guesswork.
  """
  names = ("flat", "linear_stairs_up")
  n = 200
  terrain = _FakeTerrain(num_envs=n)
  terrain.terrain_origins = torch.zeros(terrain.max_terrain_level, len(names), 3)
  # Half on flat, half on the stair column.
  terrain.terrain_types = torch.cat(
    [torch.zeros(n // 2, dtype=torch.long), torch.ones(n // 2, dtype=torch.long)]
  )
  terrain.cfg = SimpleNamespace(
    terrain_generator=SimpleNamespace(
      size=(8.0, 8.0), sub_terrains={name: SimpleNamespace() for name in names}
    )
  )
  env = _make_progress_env(terrain, 1.0, 1.0, num_envs=n)
  # flat tracks perfectly, the stair column tracks a third of its commanded path.
  progress = torch.cat([torch.ones(n // 2), torch.full((n // 2,), 0.3)])
  env._command_progress_sum = progress * 5.0
  env._command_target_sum = torch.full((n,), 5.0)

  ids = torch.arange(n)
  # The EMA starts at the first sample, so one call already separates the columns.
  stats = terrain_levels_command_progress(env, ids)

  assert "flat_ratio" in stats and "linear_stairs_up_ratio" in stats
  assert float(stats["flat_ratio"]) == pytest.approx(1.0, abs=1e-5)
  assert float(stats["linear_stairs_up_ratio"]) == pytest.approx(0.3, abs=1e-5)
  # The global figure averages the two and hides the failure.
  assert float(stats["achieved_ratio"]) == pytest.approx(0.65, abs=1e-5)
  for key in ("flat_ratio", "linear_stairs_up_ratio"):
    assert stats[key].ndim == 0, f"{key} must be 0-dim; CurriculumManager calls .item()"

  # Second call: the EMA smooths rather than jumping, since the raw per-iteration figure is
  # only ~5-20 samples per column in a real run.
  env._command_progress_sum = torch.full((n,), 5.0)
  again = terrain_levels_command_progress(env, ids)
  assert 0.3 < float(again["linear_stairs_up_ratio"]) < 0.32


def _stair_env(row: int, walked: float, ground_rise: float, cmd: float = 0.3):
  """One env on a 10-row pit column (risers 0-0.15 m) after a full time-out.

  ``walked`` is the horizontal distance from the spawn platform centre, and
  ``ground_rise`` the height of the ground under both wheels relative to it.
  """
  terrain = _FakeTerrain(num_envs=1, size=8.0)
  terrain.terrain_origins = torch.zeros(10, 2, 3)
  terrain.terrain_levels[:] = row
  terrain.terrain_types[:] = 1
  terrain.cfg = SimpleNamespace(
    terrain_generator=SimpleNamespace(
      size=(8.0, 8.0),
      num_rows=10,
      difficulty_range=(0.0, 1.0),
      curriculum=True,
      sub_terrains={
        "flat": SimpleNamespace(),
        "pit": SimpleNamespace(step_height_range=(0.0, 0.15)),
      },
    )
  )
  asset = Mock()
  asset.data.root_link_pos_w = torch.tensor([[walked, 0.0, 0.3 + ground_rise]])
  sensor = Mock()
  # Wheel frames 0.077 m above the ground under them.
  sensor.data.frame_pos_w = torch.tensor([[[0.0, 0.0, ground_rise + 0.077]] * 2])
  sensor.data.heights = torch.tensor([[0.077, 0.077]])

  env = Mock()
  env.device = "cpu"
  env.common_step_counter = 1000
  env.step_dt = 0.02
  env.episode_length_buf = torch.tensor([1000])
  env.scene.__getitem__ = Mock(
    side_effect=lambda name: sensor if name == "foot_height_scan" else asset
  )
  env.scene.terrain = terrain
  env.scene.env_origins = torch.zeros(1, 3)
  env.command_manager.get_command = Mock(return_value=torch.tensor([[cmd, 0.0]]))
  env.termination_manager.time_outs = torch.tensor([True])
  env.termination_manager.active_terms = []
  return env, terrain


def _stair_curriculum(env):
  return terrain_levels_command_ratio(
    env,
    torch.arange(1),
    command_name="twist",
    asset_cfg=SceneEntityCfg("robot"),
    move_up_ratio=0.2,
    move_down_ratio=0.1,
    stair_terrain_names=("pit",),
    ground_sensor_name="foot_height_scan",
  )


def test_stair_curriculum_demotes_a_policy_stopped_at_the_first_riser():
  """1.5 m on the spawn platform passes the distance test but climbs nothing."""
  env, terrain = _stair_env(row=6, walked=1.5, ground_rise=0.0)
  stats = _stair_curriculum(env)
  assert int(terrain.terrain_levels[0]) == 5
  assert float(stats["stair_steps_traversed"]) == pytest.approx(0.0)


@pytest.mark.parametrize("rise", [0.35, -0.35])  # ascent pit / descent pyramid
def test_stair_curriculum_promotes_after_three_risers(rise):
  env, terrain = _stair_env(row=6, walked=0.5, ground_rise=rise)
  stats = _stair_curriculum(env)
  # Row 6 risers are 0.10 m: 0.35 m is 3.5 risers, past the 3-riser bar.
  assert int(terrain.terrain_levels[0]) == 7
  assert float(stats["stair_steps_traversed"]) == pytest.approx(3.5)


def test_stair_curriculum_keeps_the_distance_test_on_near_flat_rows():
  """Row 0 has no risers, so the distance test still decides (1.5 m > 1.2 m)."""
  env, terrain = _stair_env(row=0, walked=1.5, ground_rise=0.0)
  _stair_curriculum(env)
  assert int(terrain.terrain_levels[0]) == 1
