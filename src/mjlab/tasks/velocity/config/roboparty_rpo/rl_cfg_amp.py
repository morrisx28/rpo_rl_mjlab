"""RL configuration for the Roboparty RPO AMP velocity task.

PPO and discriminator settings follow roboparty_train's ``RPO-AMP`` agent
(``rpo_amp_agent_cfg.py``): LSGAN with a demo-side gradient penalty of 10, a
[1024, 512] ELU discriminator trained with Adam (L2 1e-3 trunk / 1e-1 head), and the
style reward blended as RPO-AMP's ``0.6 * task + 0.4 * dt * 1.5 * style``. A run at
``0.5`` / 2.0 learned to stand still under commands it found hard, so the RPO-AMP
weighting is kept and the env adds a stall penalty instead. The replay and
update schedule mirror its buffer of 24-step rollouts split into 4 mini-batches over
5 epochs, at mjlab's 4096 envs.

Left-right symmetry follows RPO-AMP (and legged_lab's humanoids): every mini-batch is
augmented with its mirror image and a mirror loss (0.2) ties the policy to its own
mirrored response. The v5 policy side-stepped left at 0.28 m/s with 0.81 / 0.19 stance
duty while right was symmetric and on target; see ``_symmetry.py``.
"""

from pathlib import Path

from mjlab import MJLAB_SRC_PATH
from mjlab.asset_zoo.robots.roboparty_rpo import RPO_JOINT_NAMES
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.rl.config import RslRlAmpCfg, RslRlSymmetryCfg
from mjlab.tasks.velocity.config.roboparty_rpo._amp import RslRlPpoAmpAlgorithmCfg
from mjlab.tasks.velocity.config.roboparty_rpo.env_cfgs_amp import (
  RPO_AMP_HISTORY_LENGTH,
)
from mjlab.tasks.velocity.config.roboparty_rpo.rl_cfg import RslRlTimeMajorModelCfg

RPO_AMP_DATASET: Path = MJLAB_SRC_PATH.parents[1] / "data" / "rpo_csl_amp_v2.npz"
"""Built by ``scripts/benchmarks/convert_rpo_amp_motions.py``."""

RPO_AMP_ACTOR_TERM_DIMS = (3, 3, 3, 13, 13, 13)
"""``base_ang_vel, projected_gravity, command, joint_pos, joint_vel, actions``."""

RPO_AMP_CRITIC_TERM_DIMS = (3, 3, 3, 3, 13, 13, 13)
"""``base_lin_vel, base_ang_vel, projected_gravity, command, joint_pos, joint_vel,
actions``."""

_ROLLOUT_STEPS = 24
_NUM_ENVS = 4096
_MINI_BATCHES = 4
_EPOCHS = 5


def roboparty_rpo_amp_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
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
      obs_term_dims=RPO_AMP_ACTOR_TERM_DIMS,
      history_length=RPO_AMP_HISTORY_LENGTH,
    ),
    critic=RslRlTimeMajorModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      obs_term_dims=RPO_AMP_CRITIC_TERM_DIMS,
      history_length=RPO_AMP_HISTORY_LENGTH,
    ),
    algorithm=RslRlPpoAmpAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=_EPOCHS,
      num_mini_batches=_MINI_BATCHES,
      learning_rate=1.0e-4,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
      amp_cfg=RslRlAmpCfg(
        dataset_path=str(RPO_AMP_DATASET),
        joint_order=RPO_JOINT_NAMES,
        observation_group="amp",
        history_length=RPO_AMP_HISTORY_LENGTH,
        replay_capacity=500_000,
        batch_size=_NUM_ENVS * _ROLLOUT_STEPS // _MINI_BATCHES,
        updates_per_iteration=_MINI_BATCHES * _EPOCHS,
        warmup_iterations=0,
        learning_rate=1.0e-4,
        trunk_weight_decay=1.0e-3,
        linear_weight_decay=1.0e-1,
        optimizer="adam",
        hidden_dims=(1024, 512),
        activation="elu",
        style_reward_scale=1.5,
        task_style_lerp=0.6,
        gradient_penalty_scale=10.0,
        max_grad_norm=1.0,
        center_posture=False,
      ),
      symmetry_cfg=RslRlSymmetryCfg(
        data_augmentation_func=(
          "mjlab.tasks.velocity.config.roboparty_rpo._symmetry:mirror_rpo_obs_actions"
        ),
        use_data_augmentation=True,
        use_mirror_loss=True,
        mirror_loss_coeff=0.2,
      ),
    ),
    experiment_name="rpo_amp",
    wandb_project="rpo_amp",
    save_interval=500,
    num_steps_per_env=_ROLLOUT_STEPS,
    max_iterations=5000,
    clip_actions=100.0,
  )
