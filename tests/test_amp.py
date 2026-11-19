"""Tests for BigRedDog Plus conditional AMP training support."""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from tensordict import TensorDict
from torch import nn

from mjlab.rl.amp import (
  AMP_FEATURE_DIM,
  AMP_POSTURE_SLICES,
  AmpMotionDataset,
  AmpReplayBuffer,
  ConditionalAmpDiscriminator,
  save_amp_motion_dataset,
)
from mjlab.rl.amp.algorithm import _AMPPPO, _blend_task_style_rewards
from mjlab.rl.config import RslRlAmpCfg
from mjlab.tasks.velocity import mdp
from mjlab.utils.buffers.circular_buffer import CircularBuffer

JOINT_NAMES = tuple(f"joint_{i}" for i in range(12))


def _dataset(path) -> None:
  features = np.concatenate(
    (np.ones((6, AMP_FEATURE_DIM)), 2.0 * np.ones((6, AMP_FEATURE_DIM)))
  )
  save_amp_motion_dataset(
    path,
    features=features,
    command_x=np.asarray([0.3] * 6 + [0.5] * 6),
    step_height=np.asarray([0.10] * 6 + [0.15] * 6),
    episode_id=np.asarray([0] * 6 + [1] * 6),
    joint_order=JOINT_NAMES,
    policy_dt=0.02,
    model_fingerprint="test",
  )


def test_amp_dataset_samples_condition_matched_histories(tmp_path) -> None:
  path = tmp_path / "motion.npz"
  _dataset(path)
  dataset = AmpMotionDataset(path, history_length=4, expected_joint_order=JOINT_NAMES)
  samples = dataset.sample(torch.tensor([[0.3, 0.10], [0.5, 0.15]]))
  assert samples.shape == (2, 4, 44)
  assert torch.all(samples[0, :, :AMP_FEATURE_DIM] == 1.0)
  assert torch.all(samples[1, :, :AMP_FEATURE_DIM] == 2.0)
  assert samples[0, -1, -2:].tolist() == pytest.approx([0.3, 0.10])
  assert samples[1, -1, -2:].tolist() == pytest.approx([0.5, 0.15])


def test_amp_dataset_rejects_joint_order_mismatch(tmp_path) -> None:
  path = tmp_path / "motion.npz"
  _dataset(path)
  with pytest.raises(ValueError, match="joint order mismatch"):
    AmpMotionDataset(path, expected_joint_order=tuple(reversed(JOINT_NAMES)))


def test_amp_dataset_keeps_requested_continuous_conditions(tmp_path) -> None:
  path = tmp_path / "motion.npz"
  _dataset(path)
  dataset = AmpMotionDataset(path)
  conditions = torch.tensor([[0.35, 0.11], [0.45, 0.14]])
  samples = dataset.sample(conditions)
  torch.testing.assert_close(samples[..., -2:], conditions[:, None].expand(-1, 4, -1))
  assert torch.all(samples[0, :, :AMP_FEATURE_DIM] == 1.0)
  assert torch.all(samples[1, :, :AMP_FEATURE_DIM] == 2.0)


def test_amp_dataset_rejects_unsupported_conditions(tmp_path) -> None:
  path = tmp_path / "motion.npz"
  _dataset(path)
  dataset = AmpMotionDataset(path)
  conditions = torch.tensor(
    [[0.4, 0.12], [-0.3, 0.12], [0.4, 0.2], [float("nan"), 0.1]]
  )
  assert dataset.supports_conditions(conditions).tolist() == [True, False, False, False]
  with pytest.raises(ValueError, match="outside the dataset"):
    dataset.sample(conditions)


@pytest.mark.parametrize("policy_dt", [None, 0.0, -0.02, float("nan"), 0.01])
def test_amp_dataset_rejects_missing_invalid_or_mismatched_timing(tmp_path, policy_dt):
  path = tmp_path / "motion.npz"
  _dataset(path)
  with np.load(path) as archive:
    data = {key: archive[key] for key in archive.files if key != "policy_dt"}
  if policy_dt is not None:
    data["policy_dt"] = np.asarray(policy_dt)
  np.savez_compressed(path, **data)
  with pytest.raises(ValueError, match="policy_dt"):
    AmpMotionDataset(path, expected_policy_dt=0.02)


class _RewardSink:
  """Minimal PPO boundary for exercising the real AMP mixin on CPU."""

  def __init__(self) -> None:
    self.device = "cpu"
    self.rewards = torch.empty(0)

  def process_env_step(self, obs, rewards, dones, extras) -> None:
    self.rewards = rewards.clone()

  def save(self) -> dict:
    return {}

  def load(self, loaded_dict, load_cfg, strict) -> bool:
    return True


class _AmpHarness(_AMPPPO, _RewardSink):
  pass


@pytest.fixture
def amp_algorithm_factory(tmp_path):
  path = tmp_path / "motion.npz"
  _dataset(path)

  def make(**overrides):
    cfg = asdict(
      RslRlAmpCfg(
        dataset_path=str(path),
        joint_order=JOINT_NAMES,
        hidden_dims=(16,),
        replay_capacity=32,
        batch_size=4,
        updates_per_iteration=1,
        warmup_iterations=0,
      )
    )
    cfg["step_dt"] = 0.02
    cfg.update(overrides)
    return _AmpHarness(amp_cfg=cfg)

  return make


def test_amp_algorithm_checks_environment_timestep(amp_algorithm_factory):
  with pytest.raises(ValueError, match="policy_dt mismatch"):
    amp_algorithm_factory(step_dt=0.01)


def test_amp_update_fits_centered_statistics(amp_algorithm_factory):
  algorithm = amp_algorithm_factory(center_posture=True)
  generator = torch.Generator().manual_seed(42)
  agent = 5.0 + 0.1 * torch.randn(4, 4, 44, generator=generator)
  agent[..., -2:] = torch.tensor([0.4, 0.12])
  algorithm.amp_replay.add(agent)
  metrics = algorithm._update_amp_discriminator()
  assert np.isfinite(metrics["amp/discriminator_loss"])
  for start, stop in AMP_POSTURE_SLICES:
    mean = algorithm.amp_discriminator.normalizer.mean[start:stop]
    torch.testing.assert_close(mean, torch.zeros_like(mean), atol=1e-6, rtol=0)


def test_amp_waits_for_complete_histories_and_matches_conditions(amp_algorithm_factory):
  algorithm = amp_algorithm_factory(task_style_lerp=0.5)
  # A deterministic style score makes it clear which rows receive shaped rewards.
  for parameter in algorithm.amp_discriminator.parameters():
    parameter.data.zero_()
  history = CircularBuffer(4, 2, "cpu")
  frame = torch.zeros(2, 45)
  frame[:, -3:] = torch.tensor([0.4, 0.12, 1.0])
  task_rewards = torch.ones(2)

  def step(dones):
    history.append(frame)
    obs = TensorDict({"amp": history.buffer}, batch_size=[2])
    original = obs.clone()
    algorithm.process_env_step(obs, task_rewards, torch.tensor(dones), {})
    torch.testing.assert_close(obs["amp"], original["amp"])

  # Backfilled startup windows must not affect rewards or enter replay.
  for _ in range(3):
    step([0, 0])
    assert algorithm.amp_replay.size == 0
    torch.testing.assert_close(algorithm.rewards, task_rewards)
  # A command resample remains visible in the environment, but not as a class cue.
  frame[:, -3] = 0.45
  step([0, 0])
  assert algorithm.amp_replay.size == 2
  assert torch.all(algorithm.rewards < task_rewards)
  agent = algorithm.amp_replay.data[:2]
  demo = algorithm.amp_dataset.sample(agent[:, -1, -2:])
  torch.testing.assert_close(agent[..., -2:], demo[..., -2:])

  # Reset only row zero; row one now requests an unsupported command.
  history.reset([0])
  frame[1, -3] = 0.9
  step([1, 0])
  for _ in range(2):
    step([0, 0])
    assert algorithm.amp_replay.size == 2
    torch.testing.assert_close(algorithm.rewards, task_rewards)
  step([0, 0])
  assert algorithm.amp_replay.size == 3
  assert algorithm.rewards[0] < 1.0
  assert algorithm.rewards[1] == 1.0


def test_centered_checkpoint_requires_correct_normalizer_version(amp_algorithm_factory):
  algorithm = amp_algorithm_factory(center_posture=True)
  checkpoint = algorithm.save()
  assert algorithm.load(checkpoint, None, strict=True)
  del checkpoint["amp_normalizer_version"]
  with pytest.raises(ValueError, match="uncentered normalization statistics"):
    algorithm.load(checkpoint, None, strict=True)
  assert algorithm.load(checkpoint, {"actor": True}, strict=True)
  assert algorithm.load(checkpoint, {"optimizer": True, "amp": False}, strict=True)


def test_amp_discriminator_reward_and_loss_are_bounded() -> None:
  discriminator = ConditionalAmpDiscriminator(hidden_dims=(16, 8))
  agent = torch.randn(8, 4, 44)
  demo = torch.randn(8, 4, 44)
  discriminator.update_normalizer(torch.cat((agent, demo)))
  reward, score = discriminator.style_reward(agent)
  assert reward.shape == score.shape == (8,)
  assert torch.all((reward >= 0.0) & (reward <= 1.0))
  loss, diagnostics = discriminator.discriminator_loss(agent, demo, 5.0)
  assert torch.isfinite(loss)
  assert diagnostics["disc_gradient_penalty"] >= 0.0


def test_roboparty_discriminator_shape_activation_and_optimizer_groups() -> None:
  discriminator = ConditionalAmpDiscriminator(
    history_length=3,
    hidden_dims=(1024, 512),
    activation="relu",
  )
  linears = [layer for layer in discriminator.network if isinstance(layer, nn.Linear)]
  assert [(layer.in_features, layer.out_features) for layer in linears] == [
    (44 * 3, 1024),
    (1024, 512),
    (512, 1),
  ]
  assert sum(isinstance(layer, nn.ReLU) for layer in discriminator.network) == 2
  groups = discriminator.optimizer_parameter_groups(1.0e-4, 1.0e-2)
  assert [group["name"] for group in groups] == ["disc_trunk", "disc_linear"]
  assert [group["weight_decay"] for group in groups] == pytest.approx([1.0e-4, 1.0e-2])


def test_roboparty_reward_lerp_preserves_ungated_samples() -> None:
  task = torch.tensor([[0.2], [0.4]])
  style = torch.tensor([[0.04], [0.02]])
  result = _blend_task_style_rewards(
    task,
    style,
    torch.tensor([True, False]),
    task_style_lerp=0.3,
  )
  assert result[:, 0].tolist() == pytest.approx([0.3 * 0.2 + 0.7 * 0.04, 0.4])


def test_actor_only_load_ignores_training_only_discriminator_shape() -> None:
  class _BaseAlgorithm:
    def load(self, loaded_dict, load_cfg, strict) -> bool:
      del loaded_dict, load_cfg, strict
      return False

  class _TestAlgorithm(_AMPPPO, _BaseAlgorithm):
    pass

  algorithm = object.__new__(_TestAlgorithm)
  loaded = {
    "amp_discriminator_state_dict": {
      "network.0.weight": torch.empty(512, 4 * 44),
    }
  }
  assert algorithm.load(loaded, {"actor": True}, strict=True) is False


def test_amp_replay_wraps_without_growing() -> None:
  replay = AmpReplayBuffer(5, 4, 44, "cpu")
  replay.add(torch.randn(3, 4, 44))
  replay.add(torch.randn(4, 4, 44))
  assert replay.size == replay.capacity == 5
  assert replay.sample(7).shape == (7, 4, 44)


def test_terrain_amp_gate_selects_moving_flat_and_slopes() -> None:
  terrain_cfg = SimpleNamespace(
    terrain_generator=SimpleNamespace(
      sub_terrains={
        "flat": object(),
        "hf_pyramid_slope_inv": object(),
        "hf_pyramid_slope": object(),
      }
    )
  )
  terrain = SimpleNamespace(
    cfg=terrain_cfg,
    terrain_types=torch.tensor([0, 1, 2]),
  )
  command = torch.tensor([[0.4, 0.0, 0.0], [0.1, 0.0, 0.0], [0.5, 0.0, 0.0]])
  env = SimpleNamespace(
    num_envs=3,
    device="cpu",
    scene=SimpleNamespace(terrain=terrain),
    command_manager=SimpleNamespace(get_command=lambda _: command),
  )
  gate = mdp.terrain_amp_gate(
    cast(Any, env),
    "twist",
    ("flat", "hf_pyramid_slope_inv", "hf_pyramid_slope"),
  )
  assert gate[:, 0].tolist() == [1.0, 0.0, 1.0]
  assert mdp.constant_scalar(cast(Any, env), 0.25).shape == (3, 1)
