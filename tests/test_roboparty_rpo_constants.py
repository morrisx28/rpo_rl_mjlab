"""Tests for the Roboparty RPO robot and velocity task configuration."""

import mujoco
import pytest
import torch
from tensordict import TensorDict

from mjlab.actuator import IdealPdActuatorCfg
from mjlab.asset_zoo.robots.roboparty_rpo import rpo_constants
from mjlab.entity import Entity
from mjlab.tasks.velocity.config.roboparty_rpo._model import TimeMajorMLPModel
from mjlab.tasks.velocity.config.roboparty_rpo.env_cfgs import (
  roboparty_rpo_gravel_env_cfg,
)
from mjlab.tasks.velocity.config.roboparty_rpo.rl_cfg import (
  roboparty_rpo_ppo_runner_cfg,
)


@pytest.fixture(scope="module")
def rpo_entity() -> Entity:
  return Entity(rpo_constants.get_rpo_robot_cfg())


@pytest.fixture(scope="module")
def rpo_model(rpo_entity: Entity) -> mujoco.MjModel:
  return rpo_entity.spec.compile()


def test_entity_structure(rpo_entity: Entity) -> None:
  assert rpo_entity.joint_names == rpo_constants.RPO_JOINT_NAMES
  assert rpo_entity.actuator_names == rpo_constants.RPO_JOINT_NAMES
  assert rpo_entity.num_actuators == 13
  assert not rpo_entity.is_fixed_base


def test_actuator_gains_match_reference() -> None:
  expected = (
    (rpo_constants.RPO_ACTUATOR_HIP, (100.0, 3.3, 120.0)),
    (rpo_constants.RPO_ACTUATOR_KNEE_TORSO, (150.0, 5.0, 120.0)),
    (rpo_constants.RPO_ACTUATOR_ANKLE, (40.0, 2.0, 27.0)),
  )
  for actuator, (kp, kd, effort) in expected:
    assert isinstance(actuator, IdealPdActuatorCfg)
    assert (actuator.stiffness, actuator.damping, actuator.effort_limit) == (
      kp,
      kd,
      effort,
    )
    assert actuator.armature == 0.01
    assert (actuator.delay_min_lag, actuator.delay_max_lag) == (0, 2)


def test_canonical_sensors_and_sites(rpo_model: mujoco.MjModel) -> None:
  sensors = {rpo_model.sensor(i).name for i in range(rpo_model.nsensor)}
  assert {"imu_ang_vel", "imu_lin_vel", "root_angmom"} <= sensors
  for name in rpo_constants.RPO_FOOT_SITE_NAMES:
    rpo_model.site(name)
  for name in rpo_constants.RPO_FOOT_GEOM_NAMES:
    assert rpo_model.geom(name).condim == 3


def test_default_pose_feet_on_ground(rpo_model: mujoco.MjModel) -> None:
  data = mujoco.MjData(rpo_model)
  data.qpos[:3] = rpo_constants.INIT_STATE.pos
  data.qpos[3] = 1.0
  joint_pos = rpo_constants.INIT_STATE.joint_pos
  assert joint_pos is not None
  for joint_name in rpo_constants.RPO_JOINT_NAMES:
    for expr, value in joint_pos.items():
      if expr != ".*" and joint_name.endswith(expr.removeprefix(".*")):
        data.qpos[rpo_model.joint(joint_name).qposadr[0]] = value
  mujoco.mj_forward(rpo_model, data)
  for site in rpo_constants.RPO_FOOT_SITE_NAMES:
    assert 0.0 < data.site(site).xpos[2] < 0.01


def test_task_matches_rpo_flat_settings() -> None:
  cfg = roboparty_rpo_gravel_env_cfg()
  assert cfg.decimation == 4
  assert cfg.sim.mujoco.timestep == 0.005
  for group in ("actor", "critic"):
    assert cfg.observations[group].history_length == 10
  assert "base_lin_vel" not in cfg.observations["actor"].terms
  assert cfg.rewards["termination_penalty"].weight == -200.0
  assert "fell_over" not in cfg.terminations
  assert cfg.curriculum == {}
  assert cfg.scene.terrain is not None
  generator = cfg.scene.terrain.terrain_generator
  assert generator is not None and not generator.curriculum


def test_play_config_disables_training_noise() -> None:
  cfg = roboparty_rpo_gravel_env_cfg(play=True)
  assert not cfg.observations["actor"].enable_corruption
  assert "push_robot" not in cfg.events


def test_runner_cfg() -> None:
  cfg = roboparty_rpo_ppo_runner_cfg()
  assert cfg.experiment_name == "rpo_flat"
  assert cfg.algorithm.entropy_coef == 0.005
  assert cfg.max_iterations == 9001


def _time_major_model() -> TimeMajorMLPModel:
  # Two terms (widths 2 and 1) over three frames: 9 inputs.
  obs = TensorDict({"actor": torch.zeros(1, 9)}, batch_size=[1])
  return TimeMajorMLPModel(
    obs,
    {"actor": ["actor"]},
    "actor",
    output_dim=4,
    obs_term_dims=(2, 1),
    history_length=3,
    hidden_dims=(8,),
  )


def test_time_major_model_orders_whole_frames_oldest_first() -> None:
  model = _time_major_model()
  # Term-major: A_t0(a0,a1) A_t1 A_t2 | B_t0 B_t1 B_t2.
  term_major = torch.tensor([[0.0, 1.0, 10.0, 11.0, 20.0, 21.0, 2.0, 12.0, 22.0]])
  latent = model.get_latent(TensorDict({"actor": term_major}, batch_size=[1]))
  frames = [[0.0, 1.0, 2.0], [10.0, 11.0, 12.0], [20.0, 21.0, 22.0]]
  assert latent.tolist() == [sum(frames, [])]


def test_time_major_export_matches_training_forward() -> None:
  model = _time_major_model().eval()
  term_major = torch.randn(5, 9)
  expected = model.mlp(model.get_latent(TensorDict({"actor": term_major}, [5])))
  for exported in (model.as_jit(), model.as_onnx(verbose=False)):
    torch.testing.assert_close(exported(term_major), expected)


def test_runner_term_dims_match_observation_widths() -> None:
  env_cfg = roboparty_rpo_gravel_env_cfg()
  runner_cfg = roboparty_rpo_ppo_runner_cfg()
  assert len(runner_cfg.actor.obs_term_dims) == len(  # type: ignore[attr-defined]
    env_cfg.observations["actor"].terms
  )
  assert len(runner_cfg.critic.obs_term_dims) == len(  # type: ignore[attr-defined]
    env_cfg.observations["critic"].terms
  )
