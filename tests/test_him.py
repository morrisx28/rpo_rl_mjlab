"""Tests for the HIM port (:mod:`mjlab.rl.him`).

The layout contracts are what a HIM integration gets wrong silently: a mis-ordered
history or a mis-indexed estimator target still trains, just on garbage. These pin
them down without needing a simulator.
"""

import math
from typing import Any, cast

import pytest
import torch
from tensordict import TensorDict

from mjlab.rl.him import HIMActorModel, HIMEstimator, term_major_to_time_major
from mjlab.rl.him.estimator import (
  GRUHistoryEncoder,
  latent_decorrelation_loss,
  prototype_diversity_loss,
  swapped_prediction_loss,
)

# BigRedDog-Plus actor layout: base_ang_vel, projected_gravity, command,
# joint_pos, joint_vel, actions.
OBS_TERM_DIMS = (3, 3, 3, 12, 12, 12)
ONE_STEP = sum(OBS_TERM_DIMS)  # 45
HISTORY = 5
ACTOR_DIM = ONE_STEP * HISTORY  # 225
CRITIC_DIM = 48
# HIM target order: [base_ang, gravity, joint_pos, joint_vel, actions, base_lin].
TARGET_SLICES = ((3, 6), (12, 36), (0, 3))
ACTOR_TARGET_SLICES = ((0, 6), (9, 36))


def test_swapped_prediction_loss_sums_prototypes_before_batch_mean():
  """Uniform K-way cross entropy is log(K), not log(K)/K."""
  batch, prototypes = 8, 16
  assignments = torch.full((batch, prototypes), 1.0 / prototypes)
  log_predictions = torch.full((batch, prototypes), -math.log(prototypes))
  loss = swapped_prediction_loss(
    assignments, assignments, log_predictions, log_predictions
  )
  assert loss == pytest.approx(torch.log(torch.tensor(16.0)).item())


def test_collapse_guards_distinguish_collapsed_and_orthogonal_features():
  collapsed = torch.randn(64, 1).repeat(1, 4)
  independent = torch.eye(4).repeat(16, 1)
  assert latent_decorrelation_loss(collapsed) == pytest.approx(1.0)
  assert latent_decorrelation_loss(independent) < 0.12

  duplicate_prototypes = torch.ones(4, 4)
  orthogonal_prototypes = torch.eye(4)
  assert prototype_diversity_loss(duplicate_prototypes) == pytest.approx(1.0)
  assert prototype_diversity_loss(orthogonal_prototypes) == pytest.approx(0.0)


def _term_major_obs(batch: int = 2) -> torch.Tensor:
  """Build a term-major history whose every element encodes (term, frame, i).

  Value ``t*1000 + f*10 + i`` for term index ``t``, frame ``f`` (0 = oldest) and
  within-term index ``i``, so any reordering error is visible.
  """
  obs = torch.zeros(batch, ACTOR_DIM)
  offset = 0
  for term_idx, dim in enumerate(OBS_TERM_DIMS):
    for frame in range(HISTORY):
      for i in range(dim):
        obs[:, offset] = term_idx * 1000 + frame * 10 + i
        offset += 1
  return obs


class TestTermMajorToTimeMajor:
  def test_shape_and_ordering(self):
    history = term_major_to_time_major(_term_major_obs(), OBS_TERM_DIMS, HISTORY)
    assert history.shape == (2, HISTORY, ONE_STEP)

    # Every frame must hold each term's slice, in term order.
    for frame in range(HISTORY):
      offset = 0
      for term_idx, dim in enumerate(OBS_TERM_DIMS):
        expected = torch.tensor(
          [term_idx * 1000 + frame * 10 + i for i in range(dim)], dtype=torch.float32
        )
        actual = history[0, frame, offset : offset + dim]
        assert torch.equal(actual, expected), (
          f"term {term_idx}, frame {frame}: {actual} != {expected}"
        )
        offset += dim

  def test_newest_frame_is_last(self):
    """mjlab's CircularBuffer is oldest-first, so ``[:, -1]`` is the current obs."""
    history = term_major_to_time_major(_term_major_obs(), OBS_TERM_DIMS, HISTORY)
    newest = history[0, -1]
    offset = 0
    for term_idx, dim in enumerate(OBS_TERM_DIMS):
      assert newest[offset] == term_idx * 1000 + (HISTORY - 1) * 10
      offset += dim
    assert history[0, 0, 0] == 0.0  # oldest frame of term 0

  def test_single_term_is_a_plain_reshape(self):
    flat = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 12)
    history = term_major_to_time_major(flat, (3,), 4)
    assert torch.equal(history, flat.reshape(2, 4, 3))

  def test_roundtrip_recovers_term_major(self):
    obs = _term_major_obs()
    history = term_major_to_time_major(obs, OBS_TERM_DIMS, HISTORY)
    # Invert: split per term along the feature axis, flatten each (H, d) block.
    chunks, offset = [], 0
    for dim in OBS_TERM_DIMS:
      chunks.append(history[:, :, offset : offset + dim].reshape(obs.shape[0], -1))
      offset += dim
    assert torch.equal(torch.cat(chunks, dim=-1), obs)


class TestEstimatorTargetContract:
  def _estimator(self, **kwargs) -> HIMEstimator:
    return HIMEstimator(
      history_length=HISTORY,
      one_step_dim=ONE_STEP,
      target_base_lin_vel_start=0,
      target_next_obs_slices=TARGET_SLICES,
      **kwargs,
    )

  def test_slices_must_sum_to_one_step(self):
    with pytest.raises(ValueError, match="must concatenate to one_step_dim"):
      HIMEstimator(
        history_length=HISTORY,
        one_step_dim=ONE_STEP,
        target_base_lin_vel_start=0,
        target_next_obs_slices=((3, 6), (12, 36)),  # 42 != 45
      )

  def test_slices_are_required(self):
    with pytest.raises(ValueError, match="target_next_obs_slices is required"):
      HIMEstimator(
        history_length=HISTORY,
        one_step_dim=ONE_STEP,
        target_base_lin_vel_start=0,
        target_next_obs_slices=(),
      )

  def test_target_reassembles_him_ordering(self):
    """Critic is [base_lin, base_ang, grav, cmd, qpos, qvel, act]; target drops cmd."""
    critic = torch.zeros(1, CRITIC_DIM)
    critic[0, 0:3] = 1.0  # base_lin_vel
    critic[0, 3:6] = 2.0  # base_ang_vel
    critic[0, 6:9] = 3.0  # projected_gravity
    critic[0, 9:12] = 4.0  # command  <- must NOT appear in the target
    critic[0, 12:24] = 5.0  # joint_pos
    critic[0, 24:36] = 6.0  # joint_vel
    critic[0, 36:48] = 7.0  # actions

    est = self._estimator()
    target = est.target_from_critic_obs(critic)
    assert target.shape == (1, ONE_STEP)
    expected = torch.cat(
      [
        torch.full((1, 3), 2.0),  # base_ang_vel
        torch.full((1, 3), 3.0),  # projected_gravity
        torch.full((1, 12), 5.0),  # joint_pos
        torch.full((1, 12), 6.0),  # joint_vel
        torch.full((1, 12), 7.0),  # actions
        torch.full((1, 3), 1.0),  # base_lin_vel
      ],
      dim=-1,
    )
    assert torch.equal(target, expected)
    assert not (target == 4.0).any(), "command leaked into the estimator target"

    assert torch.equal(
      est.base_lin_vel_from_critic_obs(critic), torch.full((1, 3), 1.0)
    )

  def test_actor_successor_target_preserves_noise_and_drops_command(self):
    est = self._estimator(target_next_actor_obs_slices=ACTOR_TARGET_SLICES)
    critic = torch.zeros(1, CRITIC_DIM)
    critic[:, :3] = torch.tensor([[1.0, 2.0, 3.0]])
    actor = torch.zeros(1, ONE_STEP)
    actor[:, 0:3] = 4.0  # noisy base angular velocity
    actor[:, 3:6] = 5.0  # noisy gravity
    actor[:, 6:9] = 99.0  # command must be dropped
    actor[:, 9:21] = 6.0
    actor[:, 21:33] = 7.0
    actor[:, 33:45] = 8.0

    target = est.target_from_successor_obs(critic, actor)
    assert target.shape == (1, ONE_STEP)
    assert torch.equal(target[:, :6], actor[:, :6])
    assert torch.equal(target[:, 6:42], actor[:, 9:45])
    assert torch.equal(target[:, 42:45], critic[:, :3])
    assert not (target == 99.0).any()

  def test_actor_successor_target_requires_actor_observation(self):
    est = self._estimator(target_next_actor_obs_slices=ACTOR_TARGET_SLICES)
    with pytest.raises(ValueError, match="next_actor_one_step_obs is required"):
      est.target_from_successor_obs(torch.zeros(1, CRITIC_DIM), None)

  def test_actor_target_slices_must_leave_room_for_velocity(self):
    with pytest.raises(ValueError, match="plus base linear velocity"):
      self._estimator(target_next_actor_obs_slices=((0, 6),))

  def test_appending_height_scan_does_not_shift_indices(self):
    """The rough task appends height_scan last, which must not move the slices."""
    est = self._estimator()
    critic = torch.randn(4, CRITIC_DIM)
    with_scan = torch.cat([critic, torch.randn(4, 187)], dim=-1)
    assert torch.equal(
      est.target_from_critic_obs(critic), est.target_from_critic_obs(with_scan)
    )

  def test_privileged_terrain_is_appended_only_to_target(self):
    estimator = self._estimator(
      target_next_actor_obs_slices=ACTOR_TARGET_SLICES,
      target_privileged_obs_slices=((CRITIC_DIM, 7),),
    )
    critic = torch.zeros(2, CRITIC_DIM + 7)
    critic[:, :3] = 1.0
    critic[:, CRITIC_DIM:] = torch.arange(7, dtype=torch.float32)
    actor = torch.randn(2, ONE_STEP)

    target = estimator.target_from_successor_obs(critic, actor)

    assert target.shape == (2, ONE_STEP + 7)
    assert torch.equal(target[:, -7:], critic[:, CRITIC_DIM:])
    assert estimator.encode(torch.randn(2, ACTOR_DIM))[1].shape == (2, 16)

  def test_privileged_terrain_slices_are_validated(self):
    with pytest.raises(ValueError, match="non-negative starts"):
      self._estimator(target_privileged_obs_slices=((-1, 4),))

  def test_encode_shapes_and_normalized_latent(self):
    est = self._estimator()
    vel, latent = est.encode(torch.randn(8, ACTOR_DIM))
    assert vel.shape == (8, 3)
    assert latent.shape == (8, 16)
    assert torch.allclose(latent.norm(dim=-1), torch.ones(8), atol=1e-5)

  def test_gru_encoder_preserves_flat_history_contract(self):
    est = self._estimator(encoder_type="gru", gru_hidden_dim=32, gru_num_layers=1)
    assert isinstance(est.encoder, GRUHistoryEncoder)
    assert est.encoder_type == "gru"
    vel, latent = est.encode(torch.randn(8, ACTOR_DIM))
    assert vel.shape == (8, 3)
    assert latent.shape == (8, 16)
    assert torch.allclose(latent.norm(dim=-1), torch.ones(8), atol=1e-5)

  def test_gru_encoder_reads_history_in_temporal_order(self):
    est = self._estimator(encoder_type="gru", gru_hidden_dim=32)
    sequence = torch.randn(8, HISTORY, ONE_STEP)
    forward = est.encoder(sequence.flatten(1))
    backward = est.encoder(sequence.flip(1).flatten(1))
    assert not torch.allclose(forward, backward)

  def test_invalid_encoder_type_is_rejected(self):
    with pytest.raises(ValueError, match="Unknown HIM source encoder"):
      self._estimator(encoder_type="transformer")

  def test_update_reduces_velocity_error(self):
    est = self._estimator()
    history = torch.randn(64, ACTOR_DIM)
    critic = torch.randn(64, CRITIC_DIM)
    first, _ = est.update(history, critic, lr=1e-3)
    last = first
    for _ in range(40):
      last, _ = est.update(history, critic, lr=1e-3)
    assert last < first, f"estimation loss did not decrease: {first} -> {last}"

  def test_update_uses_independent_lr_and_reports_collapse_diagnostics(self):
    est = self._estimator(
      learning_rate=3.0e-4,
      num_prototype=16,
      target_next_actor_obs_slices=ACTOR_TARGET_SLICES,
    )
    history = torch.randn(128, ACTOR_DIM)
    critic = torch.randn(128, CRITIC_DIM)
    next_actor = torch.randn(128, ONE_STEP)
    _, swap = est.update(history, critic, next_actor)

    assert est.learning_rate == pytest.approx(3.0e-4)
    assert est.optimizer.param_groups[0]["lr"] == pytest.approx(3.0e-4)
    assert swap > 1.0, "correct K-way contrastive loss must not be divided by K"
    assert set(est.diagnostics) == {
      "prototype_effective_rank",
      "prototype_mean_abs_cosine",
      "prototype_max_abs_cosine",
      "hard_assignment_usage",
      "assignment_entropy",
      "latent_effective_rank",
      "latent_std_min",
      "velocity_rmse",
      "latent_decorrelation_loss",
      "prototype_diversity_loss",
      "learning_rate",
    }
    assert est.diagnostics["prototype_effective_rank"] > 1.0
    assert est.diagnostics["latent_effective_rank"] > 1.0

  def test_empty_batch_is_a_noop_on_single_gpu(self):
    est = self._estimator()
    assert est.update(torch.zeros(0, ACTOR_DIM), torch.zeros(0, CRITIC_DIM)) == (
      0.0,
      0.0,
    )

  def test_estimator_cfg_is_plumbed(self):
    est = self._estimator(
      enc_hidden_dims=(64, 32, 8), num_prototype=16, temperature=1.5
    )
    assert est.latent_dim == 8
    assert est.proto.num_embeddings == 16
    assert est.temperature == 1.5
    _, latent = est.encode(torch.randn(2, ACTOR_DIM))
    assert latent.shape == (2, 8)


def _obs(batch: int = 4) -> TensorDict:
  return TensorDict(
    {"actor": _term_major_obs(batch), "critic": torch.randn(batch, CRITIC_DIM)},
    batch_size=[batch],
  )


class TestHIMActorModel:
  def _model(self, **kwargs) -> HIMActorModel:
    defaults: dict[str, Any] = dict(
      obs_term_dims=OBS_TERM_DIMS,
      history_length=HISTORY,
      estimator_target_base_lin_vel_start=0,
      estimator_target_next_obs_slices=TARGET_SLICES,
      hidden_dims=(64, 32),
      activation="elu",
    )
    defaults.update(kwargs)
    return HIMActorModel(
      _obs(), {"actor": ["actor"], "critic": ["critic"]}, "actor", 12, **defaults
    )

  def test_latent_dim_is_one_frame_plus_estimator_output(self):
    model = self._model()
    assert model.obs_dim == ACTOR_DIM
    assert model.one_step_dim == ONE_STEP
    # 45 + 3 (velocity) + 16 (latent) = 64, NOT the 225-wide observation.
    assert model._get_latent_dim() == ONE_STEP + 3 + 16
    assert model.mlp[0].in_features == ONE_STEP + 3 + 16

  def test_get_latent_composition(self):
    model = self._model()
    obs = _obs()
    latent = model.get_latent(obs)
    assert latent.shape == (4, ONE_STEP + 3 + 16)
    # The first one_step_dim entries are the newest frame verbatim (no normalizer).
    history = term_major_to_time_major(
      cast(torch.Tensor, obs["actor"]), OBS_TERM_DIMS, HISTORY
    )
    assert torch.equal(latent[:, :ONE_STEP], history[:, -1, :])
    assert torch.allclose(
      latent[:, ONE_STEP + 3 :].norm(dim=-1), torch.ones(4), atol=1e-5
    )

  def test_estimator_receives_no_ppo_gradient(self):
    """Backprop through the policy must stop at the estimator's no_grad boundary."""
    model = self._model()
    model(_obs(), stochastic_output=False).sum().backward()
    # The policy MLP does get gradients...
    assert any(
      p.grad is not None and torch.count_nonzero(p.grad) > 0
      for p in model.mlp.parameters()
    )
    # ...the estimator does not; it is trained only by HIMEstimator.update().
    for param in model.estimator.parameters():
      assert param.grad is None or torch.count_nonzero(param.grad) == 0

  def test_paper_baseline_trains_only_source_encoder_with_ppo(self):
    model = self._model(estimator_training_mode="ppo")
    model(_obs(), stochastic_output=False).sum().backward()

    assert model.estimator_training_mode == "ppo"
    assert any(
      param.grad is not None and torch.count_nonzero(param.grad) > 0
      for param in model.estimator.encoder.parameters()
    )
    assert all(not param.requires_grad for param in model.estimator.target.parameters())
    assert all(not param.requires_grad for param in model.estimator.proto.parameters())

  def test_unknown_estimator_training_mode_is_rejected(self):
    with pytest.raises(ValueError, match="estimator_training_mode"):
      self._model(estimator_training_mode="unknown")

  def test_mismatched_history_length_is_rejected(self):
    with pytest.raises(ValueError, match="implies"):
      self._model(history_length=6)  # 45 * 6 = 270 != 225

  def test_obs_term_dims_required(self):
    with pytest.raises(ValueError, match="obs_term_dims is required"):
      self._model(obs_term_dims=())

  def test_beta_distribution_composes(self):
    """The whole reason for porting rather than vendoring the 3.2 fork."""
    from rsl_rl.modules.distribution import BetaDistribution

    model = self._model(
      distribution_cfg={"class_name": "BetaDistribution", "action_range": (-1.0, 1.0)}
    )
    assert isinstance(model.distribution, BetaDistribution)
    actions = model(_obs(), stochastic_output=True)
    assert actions.shape == (4, 12)
    assert torch.all(actions >= -1.0) and torch.all(actions <= 1.0)

  def test_onnx_export_matches_eager(self):
    """A dropped encoder or wrong reorder in as_onnx() is otherwise silent."""
    model = self._model(
      distribution_cfg={"class_name": "BetaDistribution", "action_range": (-1.0, 1.0)},
      obs_normalization=True,
    )
    model.eval()
    obs = _obs(3)
    with torch.no_grad():
      eager = model(obs, stochastic_output=False)
      exported = model.as_onnx(verbose=False)(obs["actor"])
    assert torch.allclose(eager, exported, atol=1e-6)

  def test_gru_onnx_export_matches_eager(self):
    model = self._model(
      estimator_cfg={"encoder_type": "gru", "gru_hidden_dim": 32},
      distribution_cfg={"class_name": "BetaDistribution", "action_range": (-1.0, 1.0)},
    )
    model.eval()
    obs = _obs(3)
    export_model = model.as_onnx(verbose=False)
    with torch.no_grad():
      eager = model(obs, stochastic_output=False)
      exported = export_model(obs["actor"])
    assert export_model.estimator_encoder_type == "gru"
    assert torch.allclose(eager, exported, atol=1e-6)

  def test_jit_export_matches_eager(self):
    model = self._model(
      distribution_cfg={"class_name": "BetaDistribution", "action_range": (-1.0, 1.0)}
    )
    model.eval()
    obs = _obs(3)
    actor_obs = cast(torch.Tensor, obs["actor"])
    with torch.no_grad():
      eager = model(obs, stochastic_output=False)
      scripted = cast(Any, torch.jit.trace(model.as_jit(), actor_obs))
      assert torch.allclose(eager, scripted(actor_obs), atol=1e-6)
