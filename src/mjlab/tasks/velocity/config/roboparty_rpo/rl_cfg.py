"""RL configuration for the Roboparty RPO velocity task.

PPO hyperparameters follow roboparty_train's ``RPOFlatAgentCfg``. Observation
normalization is enabled: the reference declares it but, as a bare type
annotation, never actually switches it on, and the critic here mixes O(1) terms
with joint accelerations, torques and contact forces.

Both networks read their 10-frame history time-major (whole frames, oldest to
newest), matching RPO's frame-stacked policy input, via ``TimeMajorMLPModel``.
"""

from dataclasses import dataclass
from typing import Tuple

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)
from mjlab.tasks.velocity.config.roboparty_rpo.env_cfgs import RPO_HISTORY_LENGTH

RPO_ACTOR_TERM_DIMS = (3, 3, 3, 13, 13, 13)
"""Single-step widths of the actor terms, in concatenation order:
``base_ang_vel, projected_gravity, command, joint_pos, joint_vel, actions``.
Sums to 48 (RPO's 78 minus its 10 arm joints x 3)."""

RPO_CRITIC_TERM_DIMS = RPO_ACTOR_TERM_DIMS + (3, 2, 6, 2, 2, 13, 13)
"""The actor terms followed by ``base_lin_vel, foot_contact, foot_contact_forces,
foot_air_time, foot_height, joint_acc, joint_torques``. Sums to 89."""


@dataclass
class RslRlTimeMajorModelCfg(RslRlModelCfg):
  """Config for :class:`TimeMajorMLPModel`."""

  class_name: str = "mjlab.tasks.velocity.config.roboparty_rpo._model:TimeMajorMLPModel"
  obs_term_dims: Tuple[int, ...] = ()
  """Single-step width of each observation term, in concatenation order."""
  history_length: int = RPO_HISTORY_LENGTH
  """Stacked frames; must match the observation group's ``history_length``."""


def roboparty_rpo_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlTimeMajorModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
      obs_term_dims=RPO_ACTOR_TERM_DIMS,
    ),
    critic=RslRlTimeMajorModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      obs_term_dims=RPO_CRITIC_TERM_DIMS,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.005,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="rpo_flat",
    wandb_project="rpo_flat",
    save_interval=500,
    num_steps_per_env=24,
    max_iterations=9001,
    clip_actions=100.0,
  )
