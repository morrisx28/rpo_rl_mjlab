"""Tests for the Roboparty RPO AMP task and its motion dataset."""

import importlib.util
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from mjlab.asset_zoo.robots.roboparty_rpo import RPO_JOINT_NAMES
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl.amp import AmpMotionDataset
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.velocity.config.roboparty_rpo.env_cfgs_amp import (
  RPO_AMP_HISTORY_LENGTH,
  roboparty_rpo_amp_env_cfg,
)
from mjlab.tasks.velocity.config.roboparty_rpo.rl_cfg_amp import (
  RPO_AMP_ACTOR_TERM_DIMS,
  RPO_AMP_CRITIC_TERM_DIMS,
  RPO_AMP_DATASET,
  roboparty_rpo_amp_ppo_runner_cfg,
)

TASK_ID = "Mjlab-Velocity-Flat-Roboparty-RPO-AMP"
FEATURE_DIM = 41
CONVERTER = (
  Path(__file__).resolve().parents[1]
  / "scripts"
  / "benchmarks"
  / "convert_rpo_amp_motions.py"
)


def _converter():
  spec = importlib.util.spec_from_file_location("convert_rpo_amp", CONVERTER)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def test_dataset_matches_task_contract() -> None:
  dataset = AmpMotionDataset(
    RPO_AMP_DATASET,
    history_length=RPO_AMP_HISTORY_LENGTH,
    expected_joint_order=RPO_JOINT_NAMES,
    expected_policy_dt=0.02,
  )
  assert dataset.feature_dim == FEATURE_DIM
  assert dataset.num_windows > 0
  # Unconditional prior: every demo frame carries zero conditions.
  assert torch.all(dataset.condition_min == 0) and torch.all(dataset.condition_max == 0)


def test_runner_cfg_matches_observation_widths() -> None:
  env_cfg = roboparty_rpo_amp_env_cfg()
  runner = roboparty_rpo_amp_ppo_runner_cfg()
  assert len(RPO_AMP_ACTOR_TERM_DIMS) == len(env_cfg.observations["actor"].terms)
  assert len(RPO_AMP_CRITIC_TERM_DIMS) == len(env_cfg.observations["critic"].terms)
  amp_cfg = runner.algorithm.amp_cfg  # type: ignore[attr-defined]
  assert amp_cfg.history_length == env_cfg.observations["amp"].history_length
  assert amp_cfg.task_style_lerp == 0.6


def test_play_keeps_observation_structure() -> None:
  train = roboparty_rpo_amp_env_cfg()
  play = roboparty_rpo_amp_env_cfg(play=True)
  assert set(train.observations) == set(play.observations)
  assert not play.observations["actor"].enable_corruption
  assert "push_robot" not in play.events


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_env_amp_features_match_converter_kinematics() -> None:
  """The live key-body block must equal the converter's FK for the same joints."""
  cfg = load_env_cfg(TASK_ID)
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  try:
    obs, _ = env.reset()
    for _ in range(5):
      obs, *_ = env.step(torch.zeros(2, 13, device="cuda:0"))
    amp = cast(torch.Tensor, obs["amp"])
    assert amp.shape == (2, RPO_AMP_HISTORY_LENGTH, FEATURE_DIM + 3)
    joint_pos = env.scene["robot"].data.joint_pos.cpu().numpy()
    live = amp[:, -1, 29:41].cpu().numpy()
    expected = _converter().KeyBodyKinematics()(joint_pos)
    np.testing.assert_allclose(live, expected, atol=1e-4)
    np.testing.assert_allclose(amp[:, -1, 3:16].cpu().numpy(), joint_pos, atol=1e-5)
  finally:
    env.close()


def test_joint_mirror_matches_robot_geometry() -> None:
  """Mirroring joint angles must mirror the key bodies (FK) and the joint limits."""
  from mjlab.tasks.velocity.config.roboparty_rpo._symmetry import (
    _TERM_MIRRORS,
    mirror_joints,
  )

  kinematics = _converter().KeyBodyKinematics()
  q = torch.tensor(
    np.random.default_rng(0).uniform(
      kinematics.joint_range[:, 0] * 0.8, kinematics.joint_range[:, 1] * 0.8, (64, 13)
    ),
    dtype=torch.float32,
  )
  mirrored_q = mirror_joints(q)
  torch.testing.assert_close(mirror_joints(mirrored_q), q)
  key_bodies = torch.tensor(kinematics(q.numpy()), dtype=torch.float32)
  expected = _TERM_MIRRORS["key_body_pos_b"](key_bodies)
  actual = torch.tensor(kinematics(mirrored_q.numpy()), dtype=torch.float32)
  torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)
  limits = torch.tensor(kinematics.joint_range, dtype=torch.float32)
  mirrored_limits = torch.sort(mirror_joints(limits.T).T, dim=1).values
  torch.testing.assert_close(mirrored_limits, limits)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_mirror_augmentation_round_trips_every_group() -> None:
  from mjlab.tasks.velocity.config.roboparty_rpo._symmetry import (
    mirror_observations,
    mirror_rpo_obs_actions,
  )

  cfg = load_env_cfg(TASK_ID)
  cfg.scene.num_envs = 4
  env = ManagerBasedRlEnv(cfg, device="cuda:0")
  try:
    raw, _ = env.reset()
    for _ in range(5):
      raw, *_ = env.step(torch.randn(4, 13, device="cuda:0"))
    obs = TensorDict(dict(raw), batch_size=[4])
    actions = torch.randn(4, 13, device="cuda:0")
    out_obs, out_actions = mirror_rpo_obs_actions(env, obs, actions)
    assert out_obs is not None and out_actions is not None
    assert out_obs.batch_size[0] == 8 and out_actions.shape == (8, 13)
    twice = mirror_observations(env, mirror_observations(env, obs))
    for key in obs.keys():
      torch.testing.assert_close(twice[key], obs[key])
  finally:
    env.close()
