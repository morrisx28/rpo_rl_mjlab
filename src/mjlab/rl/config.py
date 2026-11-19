"""RSL-RL configuration."""

from dataclasses import dataclass, field
from typing import Any, Literal, Tuple


@dataclass
class RslRlModelCfg:
  """Config for a single neural network model (Actor or Critic)."""

  hidden_dims: Tuple[int, ...] = (128, 128, 128)
  """The hidden dimensions of the network."""
  activation: str = "elu"
  """The activation function."""
  obs_normalization: bool = False
  """Whether to normalize the observations. Default is False."""
  cnn_cfg: dict[str, Any] | None = None
  """CNN encoder config. When set, class_name should be "CNNModel".

  Passed to ``rsl_rl.modules.CNN``. Common keys: output_channels,
  kernel_size, stride, padding, activation, global_pool, max_pool.
  """
  distribution_cfg: dict[str, Any] | None = None
  """Distribution config dict passed to rsl_rl. Example::

    {"class_name": "GaussianDistribution",
     "init_std": 1.0, "std_type": "scalar"}

  ``None`` means deterministic output (use for critic).
  """
  rnn_type: str | None = None
  """RNN type ("lstm" or "gru"). When set, class_name should be "RNNModel"."""
  rnn_hidden_dim: int = 256
  """Hidden state dimension for the RNN."""
  rnn_num_layers: int = 1
  """Number of stacked RNN layers."""
  class_name: str = "MLPModel"
  """Model class name resolved by RSL-RL (MLPModel, CNNModel, or RNNModel)."""


@dataclass
class RslRlPpoAlgorithmCfg:
  """Config for the PPO algorithm."""

  num_learning_epochs: int = 5
  """The number of learning epochs per update."""
  num_mini_batches: int = 4
  """The number of mini-batches per update.
  mini batch size = num_envs * num_steps / num_mini_batches
  """
  learning_rate: float = 1e-3
  """The learning rate."""
  schedule: Literal["adaptive", "fixed"] = "adaptive"
  """The learning rate schedule."""
  gamma: float = 0.99
  """The discount factor."""
  lam: float = 0.95
  """The lambda parameter for Generalized Advantage Estimation (GAE)."""
  entropy_coef: float = 0.005
  """The coefficient for the entropy loss."""
  desired_kl: float = 0.01
  """The desired KL divergence between the new and old policies."""
  max_grad_norm: float = 1.0
  """The maximum gradient norm for the policy."""
  value_loss_coef: float = 1.0
  """The coefficient for the value loss."""
  use_clipped_value_loss: bool = True
  """Whether to use clipped value loss."""
  clip_param: float = 0.2
  """The clipping parameter for the policy."""
  normalize_advantage_per_mini_batch: bool = False
  """Whether to normalize the advantage per mini-batch. Default is False. If True, the
  advantage is normalized over the mini-batches only. Otherwise, the advantage is
  normalized over the entire collected trajectories.
  """
  optimizer: Literal["adam", "adamw", "sgd", "rmsprop"] = "adam"
  """The optimizer to use."""
  share_cnn_encoders: bool = False
  """Share CNN encoders between actor and critic."""
  class_name: str = "PPO"
  """Algorithm class name resolved by RSL-RL."""


@dataclass
class RslRlBaseRunnerCfg:
  seed: int = 42
  """The seed for the experiment. Default is 42."""
  num_steps_per_env: int = 24
  """The number of steps per environment update."""
  max_iterations: int = 300
  """The maximum number of iterations."""
  obs_groups: dict[str, tuple[str, ...]] = field(
    default_factory=lambda: {"actor": ("actor",), "critic": ("critic",)},
  )
  save_interval: int = 50
  """The number of iterations between saves."""
  experiment_name: str = "exp1"
  """Directory name used to group runs under ``{log_root}/{experiment_name}/``.
  The log root defaults to ``logs/rsl_rl`` and can be overridden with
  ``--log-root`` on the CLI."""
  run_name: str = ""
  """Optional label appended to the timestamped run directory
  (e.g. ``2025-01-27_14-30-00_{run_name}``). Also becomes the
  display name for the run in wandb."""
  logger: Literal["wandb", "tensorboard"] = "wandb"
  """The logger to use. Default is wandb."""
  wandb_project: str = "mjlab"
  """The wandb project name."""
  wandb_tags: Tuple[str, ...] = ()
  """Tags for the wandb run. Default is empty tuple."""
  resume: bool = False
  """Whether to resume the experiment. Default is False."""
  load_run: str = ".*"
  """The run directory to load. Default is ".*" which means all runs. If regex
  expression, the latest (alphabetical order) matching run will be loaded.
  """
  load_checkpoint: str = "model_.*.pt"
  """The checkpoint file to load. Default is "model_.*.pt" (all). If regex expression,
  the latest (alphabetical order) matching file will be loaded.
  """
  restore_env_state_on_resume: bool = True
  """Restore curriculum and environment counters from a checkpoint.

  Disable this for controlled fine-tunes that reuse the policy and optimizer but
  intentionally start a different curriculum from its configured initial state.
  """
  clip_actions: float | None = None
  """The clipping range for action values. If None (default), no clipping is applied."""
  upload_model: bool = True
  """Whether to upload model files (.pt, .onnx) to W&B on save. Set to
  False to keep metric logging but avoid storage usage. Default is True."""


@dataclass
class RslRlOnPolicyRunnerCfg(RslRlBaseRunnerCfg):
  class_name: str = "OnPolicyRunner"
  """The runner class name. Default is OnPolicyRunner."""
  actor: RslRlModelCfg = field(
    default_factory=lambda: RslRlModelCfg(
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      }
    )
  )
  """The actor configuration."""
  critic: RslRlModelCfg = field(default_factory=RslRlModelCfg)
  """The critic configuration."""
  algorithm: RslRlPpoAlgorithmCfg = field(default_factory=RslRlPpoAlgorithmCfg)
  """The algorithm configuration."""


@dataclass
class RslRlHimModelCfg(RslRlModelCfg):
  """Config for a HIM actor (see :mod:`mjlab.rl.him`).

  The actor observation must be a stacked history: every term in the actor group
  needs the same ``history_length`` with ``flatten_history_dim=True``, so that
  ``actor_obs_dim == sum(obs_term_dims) * history_length``.
  """

  class_name: str = "mjlab.rl.him:HIMActorModel"
  """Resolved by RSL-RL's ``resolve_callable`` (``module:Class`` form)."""
  obs_term_dims: Tuple[int, ...] = ()
  """Single-step width of each actor observation term, in concatenation order.

  Required. mjlab flattens history term-major, so these are what allow the
  history to be un-interleaved into per-timestep observations.
  """
  history_length: int = 5
  """Number of stacked frames in the actor observation."""
  estimator_training_mode: Literal["hio", "ppo"] = "hio"
  """How the deployable source encoder is trained.

  ``"hio"`` is the HIM policy: PPO gradients stop at the encoder and the
  estimator's successor-state objective owns its optimizer. ``"ppo"`` is the
  paper's matched no-HIM baseline: the same source encoder and policy interface
  remain in place, but PPO trains the encoder end-to-end and the target/prototype
  modules are frozen.
  """
  estimator_target_base_lin_vel_start: int = 0
  """Index of base linear velocity within the critic observation."""
  estimator_target_next_obs_slices: Tuple[Tuple[int, int], ...] = ()
  """``(start, length)`` pairs selecting the next one-step observation out of the
  critic observation. Must concatenate to ``sum(obs_term_dims)``.

  Note this is generally *not* the same term set as the actor observation: HIM's
  target order is ``[base_ang_vel, gravity, joint_pos, joint_vel, actions,
  base_lin_vel]``, dropping the command and appending base linear velocity.
  """
  estimator_target_next_actor_obs_slices: Tuple[Tuple[int, int], ...] = ()
  """Slices selecting proprioception from the noisy next actor frame.

  When configured, these must total ``sum(obs_term_dims) - 3``. HIM appends the
  next critic observation's privileged three-value base linear velocity, keeping
  source and target proprioception in the same noisy observation domain.
  """
  estimator_target_privileged_obs_slices: Tuple[Tuple[int, int], ...] = ()
  """Additional critic-only features used by the contrastive target encoder.

  These slices never change the actor observation or estimator source input.
  They can therefore supervise a deployable proprioceptive latent with a
  training-only terrain scan and per-foot terrain heights.
  """
  estimator_cfg: dict[str, Any] | None = None
  """Extra kwargs for ``HIMEstimator`` (network sizes, prototypes, temperature,
  independent learning rate, gradient clipping, and loss scales)."""


@dataclass
class RslRlHimPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
  """Config for PPO with the HIM estimator (see :mod:`mjlab.rl.him`)."""

  class_name: str = "mjlab.rl.him:HIMPPO"
  estimator_follow_ppo_lr: bool = False
  """Whether the HIM estimator should inherit PPO's adaptive learning rate."""
  estimator_resume_learning_rate: float | None = None
  """Optional independent estimator LR override applied after loading a checkpoint."""


@dataclass
class RslRlHimTransitionModelCfg(RslRlHimModelCfg):
  """Deployable blind HIM actor used by the Flat--stairs transition task."""

  class_name: str = "mjlab.rl.him_transition:HIMTransitionActorModel"


@dataclass
class RslRlHimTransitionPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
  """Decoupled PPO/HIO with Flat and slope joint-target anchors."""

  class_name: str = "mjlab.rl.him_transition:HIMTransitionPPO"
  phase: Literal["critic_warmup", "mixed_train"] = "critic_warmup"
  actor_learning_rate: float = 2.5e-5
  critic_learning_rate: float = 1.0e-4
  estimator_learning_rate: float = 3.0e-4
  num_hio_epochs: int = 5
  freeze_him: bool = False
  """Keep HIM weights/state fixed and collect read-only response diagnostics."""
  flat_mask_obs_group: str = "flat_training_mask"
  flat_teacher_checkpoint: str = ""
  flat_teacher_hidden_dims: Tuple[int, ...] = (512, 256, 128)
  flat_anchor_weight: float = 0.5
  flat_anchor_beta: float = 0.1
  flat_yaw_anchor_weight: float | None = None
  """Optional Flat pure-yaw anchor weight; None preserves uniform weighting."""
  slope_mask_obs_group: str = "slope_training_mask"
  slope_teacher_checkpoint: str = ""
  slope_anchor_weight: float = 0.25
  slope_anchor_beta: float = 0.1
  slope_anchor_deadband: float = 0.05
  desired_kl: float = 0.0
  """Unused. This algorithm requires ``schedule="fixed"``, so rsl-rl's
  adaptive-learning-rate path never runs. ``max_iteration_kl`` is the trust
  region that is actually enforced.
  """
  max_iteration_kl: float = 0.01
  gradient_diagnostics: bool = True
  gradient_conflict_window: int = 100
  pcgrad_enabled: bool = False
  cagrad_enabled: bool = False
  cagrad_conflict_aversion: float = 0.4
  cagrad_dual_steps: int = 32
  cagrad_dual_learning_rate: float = 0.25
  joint_names: Tuple[str, ...] = ()
  student_default_joint_pos: Tuple[float, ...] = ()
  flat_default_joint_pos: Tuple[float, ...] = ()
  action_scale: Tuple[float, ...] = (0.25,) * 12
  critic_ready_explained_variance: float = 0.6
  critic_ready_window: int = 5
  dr_bridge_duration: int = 500
  smoothness_ramp_duration: int = 250


@dataclass
class RslRlCtsActorModelCfg(RslRlModelCfg):
  """CTS shared actor with privileged and deployable history encoders."""

  class_name: str = "mjlab.rl.cts:CTSActorModel"
  obs_term_dims: Tuple[int, ...] = ()
  history_length: int = 6
  latent_dim: int = 32
  privileged_hidden_dims: Tuple[int, ...] = (512, 256)
  proprio_hidden_dims: Tuple[int, ...] = (512, 256)
  actor_obs_group: str = "actor"
  privileged_obs_group: str = "critic"
  role_obs_group: str = "cts_role"


@dataclass
class RslRlCtsCriticModelCfg(RslRlModelCfg):
  """CTS critic consuming privileged state and the active encoder context."""

  class_name: str = "mjlab.rl.cts:CTSCriticModel"
  privileged_obs_group: str = "critic"


@dataclass
class RslRlCtsPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
  """Modified PPO used by the concurrent teacher-student paper."""

  class_name: str = "mjlab.rl.cts:CTSPPO"
  reconstruction_learning_rate: float = 1.0e-3
  reconstruction_max_grad_norm: float = 10.0
  num_reconstruction_epochs: int = 5


@dataclass
class RslRlRoboGaugeActorModelCfg(RslRlCtsActorModelCfg):
  """CTS actor whose deployable encoder is a latent-level mixture of experts.

  ``proprio_hidden_dims`` is inherited and reused as the *per-expert* hidden
  widths, so ``num_experts=1`` reproduces :class:`RslRlCtsActorModelCfg` exactly
  and gives the MoE arms a free control.
  """

  class_name: str = "mjlab.rl.robogauge:RoboGaugeActorModel"
  num_experts: int = 4
  """Number of expert encoders. The paper does not state its K."""
  gate_hidden_dims: Tuple[int, ...] = (128,)
  load_balancing_coef: float = 0.01
  """Weight on Equation 3. Lives on the model because the loss lives where the
  gate lives: CTS trains the student encoder through its own optimizer."""


@dataclass
class RslRlRoboGaugePpoAlgorithmCfg(RslRlCtsPpoAlgorithmCfg):
  """CTS PPO for the RoboGauge mixture-of-experts student."""

  class_name: str = "mjlab.rl.robogauge:RoboGaugePPO"


@dataclass
class RslRlSymmetryCfg:
  """rsl_rl's symmetry extension (Mittal et al., ICRA 2024).

  rsl_rl adds the environment itself when it builds the algorithm.
  """

  data_augmentation_func: str
  """``module:function`` returning the originals followed by their mirrors."""
  use_data_augmentation: bool = True
  use_mirror_loss: bool = False
  mirror_loss_coeff: float = 0.0


@dataclass
class RslRlWtwPpoAlgorithmCfg(RslRlRoboGaugePpoAlgorithmCfg):
  """RoboGauge CTS PPO that also exports the Walk These Ways gait clock."""

  class_name: str = "mjlab.rl.wtw:WTWPPO"
  gait_duty: float = 0.5
  """Stance duty the task's gait command trains at, stamped into the export."""
  symmetry_cfg: RslRlSymmetryCfg | None = None
  """Left-right mirror augmentation; None trains without it (wtw_v1-v8yaw)."""
  symmetrized_export: str | None = None
  """``module:function(env, module)`` wrapping the ONNX export, e.g. to average
  the policy with its mirror image. Needs ``symmetry_cfg`` for the mirror."""


@dataclass
class RslRlCtsLgePpoAlgorithmCfg(RslRlCtsPpoAlgorithmCfg):
  """CTS PPO with LeggedGym-Ex's per-group optimisation structure.

  Identical rollout, models and reconstruction phase to
  :class:`RslRlCtsPpoAlgorithmCfg`; only the PPO update differs -- per-group
  advantage normalisation, a teacher-only adaptive KL, three independent
  mini-batch streams, and ``teacher_surrogate + student_surrogate`` in place of a
  pooled surrogate mean.

  The teacher ratio is *not* configured here: it lives on the environment's
  ``cts_teacher_mask`` observation term, and the role group name is taken from the
  constructed actor.
  """

  class_name: str = "mjlab.rl.cts_lge:CTSLgePPO"
  log_group_diagnostics: bool = True
  """Emit per-group return and pre-normalisation advantage statistics."""
  surrogate_weighting: Literal["sample_mean", "group_mean"] = "sample_mean"
  """How the teacher and student surrogates combine.

  ``sample_mean`` weights every sample equally -- the size-weighted average of
  the two group means is exactly the mean over their union -- while keeping
  per-group advantage normalisation, teacher-only KL and the split mini-batch
  streams intact. This is the default because ``group_mean`` measurably breaks
  stair acquisition on BigRedDog Plus; see :class:`mjlab.rl.cts_lge.CTSLgePPO`.

  ``group_mean`` is LeggedGym-Ex's own ``teacher.mean() + student.mean()``, which
  weights each *group* equally and so triples every student sample's gradient at
  ``teacher_ratio=0.75``. Kept for reproducing the source and the first study.
  """


@dataclass
class RslRlCtsHimActorModelCfg(RslRlCtsActorModelCfg):
  """CTS actor augmented by an independently optimized HIM response context."""

  class_name: str = "mjlab.rl.cts_him:CTSHIMActorModel"
  estimator_target_base_lin_vel_start: int = 0
  estimator_target_next_obs_slices: Tuple[Tuple[int, int], ...] = ()
  estimator_target_next_actor_obs_slices: Tuple[Tuple[int, int], ...] = ()
  estimator_target_privileged_obs_slices: Tuple[Tuple[int, int], ...] = ()
  estimator_cfg: dict[str, Any] | None = None
  initial_him_context_gate: float = 0.0


@dataclass
class RslRlCtsHimPpoAlgorithmCfg(RslRlCtsPpoAlgorithmCfg):
  """Three-phase PPO, CTS reconstruction, and HIO algorithm settings."""

  class_name: str = "mjlab.rl.cts_him:CTSHIMPPO"
  num_hio_epochs: int = 5
  him_gate_warmup_updates: int = 250
  him_gate_ramp_updates: int = 500
  him_gate_deadline_updates: int = 1000
  him_gate_readiness_window: int = 5
  him_gate_max_velocity_rmse: float = 0.2
  him_gate_min_latent_effective_rank: float = 4.0
  him_gate_min_prototype_effective_rank: float = 8.0
  him_gate_min_prototype_usage: float = 0.5
  abort_on_him_gate_deadline: bool = True


@dataclass
class RslRlMultiExpertHimModelCfg(RslRlModelCfg):
  """Blind six-frame student distilled from Flat and stair experts."""

  class_name: str = "mjlab.rl.multi_expert:MultiExpertHIMActorModel"
  obs_term_dims: Tuple[int, ...] = ()
  history_length: int = 6
  skill_dim: int = 32
  skill_hidden_dims: Tuple[int, ...] = (512, 256)
  actor_obs_group: str = "actor"
  estimator_target_base_lin_vel_start: int = 0
  estimator_target_next_obs_slices: Tuple[Tuple[int, int], ...] = ()
  estimator_target_next_actor_obs_slices: Tuple[Tuple[int, int], ...] = ()
  estimator_target_privileged_obs_slices: Tuple[Tuple[int, int], ...] = ()
  estimator_cfg: dict[str, Any] | None = None
  him_context_scale: float = 1.0


@dataclass
class RslRlMultiExpertHimPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
  """Disjoint actor, critic, and HIO optimization used after DAgger."""

  class_name: str = "mjlab.rl.multi_expert:MultiExpertHIMPPO"
  phase: Literal["critic_warmup", "rl_finetune"] = "critic_warmup"
  actor_learning_rate: float = 5.0e-5
  critic_learning_rate: float = 1.0e-4
  estimator_learning_rate: float = 3.0e-4
  num_hio_epochs: int = 5


@dataclass
class RslRlDreamWaQModelCfg(RslRlHimModelCfg):
  """Config for a DreamWaQ actor with a beta-VAE CENet."""

  class_name: str = "mjlab.rl.dreamwaq:DreamWaQActorModel"


@dataclass
class RslRlDreamWaQPpoAlgorithmCfg(RslRlHimPpoAlgorithmCfg):
  """PPO with DreamWaQ CENet and optional reward-CV AdaBoot."""

  class_name: str = "mjlab.rl.dreamwaq:DreamWaQPPO"
  ada_boot: bool = False
  boot_window: int = 1024
  boot_min_episodes: int = 64


@dataclass
class RslRlAmpCfg:
  """Conditional AMP settings used only during training."""

  dataset_path: str = ""
  joint_order: Tuple[str, ...] = ()
  observation_group: str = "amp"
  history_length: int = 4
  weight: float = 0.3
  end_weight: float = 0.05
  anneal_updates: int = 800
  replay_capacity: int = 100_000
  batch_size: int = 4096
  updates_per_iteration: int = 4
  warmup_iterations: int = 10
  learning_rate: float = 1.0e-4
  weight_decay: float = 1.0e-4
  trunk_weight_decay: float | None = None
  """Optional discriminator trunk decay; falls back to ``weight_decay``."""
  linear_weight_decay: float | None = None
  """Optional output-layer decay; falls back to ``weight_decay``."""
  optimizer: Literal["adam", "adamw"] = "adamw"
  hidden_dims: Tuple[int, ...] = (512, 256)
  activation: Literal["elu", "relu"] = "elu"
  style_reward_scale: float = 1.0
  """Scale applied to the timestep-normalized LSGAN style reward."""
  task_style_lerp: float | None = None
  """When set, blend task/style rewards instead of using legacy additive AMP."""
  gradient_penalty_scale: float = 5.0
  max_grad_norm: float = 1.0
  center_posture: bool = False
  """Subtract each window's own mean from the absolute-pose feature blocks.

  Off by default. Turn it on when the demonstrations and the policy stand differently
  enough that the discriminator can separate them on posture alone and never has to look
  at the gait -- see ``AMP_POSTURE_SLICES`` and
  ``reports/big_reddog_plus_amp_diagnosis.md``. It removes absolute body tilt with the
  rest of the pose, so it is wrong for an arm whose demonstrations carry terrain
  information in ``projected_gravity``.
  """


@dataclass
class RslRlHimAmpPpoAlgorithmCfg(RslRlHimPpoAlgorithmCfg):
  """HIM PPO with a stair-conditioned adversarial motion prior."""

  class_name: str = "mjlab.rl.amp:HIMAMPPPO"
  amp_cfg: RslRlAmpCfg = field(default_factory=RslRlAmpCfg)


@dataclass
class RslRlSelectedAmpCfg(RslRlAmpCfg):
  """A prior with optional feature selection before discriminator normalization."""

  feature_indices: Tuple[int, ...] | None = None


@dataclass
class RslRlHimMultiAmpPpoAlgorithmCfg(RslRlHimPpoAlgorithmCfg):
  """HIM with independent, mutually exclusive terrain motion priors."""

  class_name: str = "mjlab.rl.amp:HIMMultiAMPPPO"
  amp_priors: dict[str, RslRlSelectedAmpCfg] = field(default_factory=dict)


@dataclass
class RslRlCtsAmpPpoAlgorithmCfg(RslRlCtsPpoAlgorithmCfg):
  """CTS PPO with a training-only adversarial motion prior."""

  class_name: str = "mjlab.rl.amp:CTSAMPPPO"
  amp_cfg: RslRlAmpCfg = field(default_factory=RslRlAmpCfg)


@dataclass
class RslRlAmpLgeCfg:
  """LeggedGym-Ex transition-pair AMP. Defaults reproduce its k1_amp recipe.

  The discriminator scores one ``(s, s')`` transition, and the style reward
  *replaces* part of the task reward via ``task_reward_lerp`` rather than being
  added to it. For the additive, window-based prior see :class:`RslRlAmpCfg`.
  """

  dataset_path: str = ""
  joint_order: Tuple[str, ...] = ()
  observation_group: str = "amp_pair"
  pair_length: int = 2
  """Fixed by the formulation; validated to be 2."""

  hidden_dims: Tuple[int, ...] = (1024, 512)
  activation: Literal["elu", "relu"] = "relu"

  learning_rate: float = 1.0e-4
  optimizer: Literal["adam", "adamw"] = "adam"
  """LeggedGym-Ex uses Adam with coupled L2. With 0.1 decay on the output head the
  difference from decoupled AdamW is large, so this defaults to ``adam`` where the
  window prior defaults to ``adamw``."""
  trunk_weight_decay: float = 1.0e-3
  linear_weight_decay: float = 1.0e-1
  gradient_penalty_scale: float = 10.0
  """LeggedGym-Ex hard-codes ``lambda_ = 10``."""
  max_grad_norm: float = 1.0

  replay_capacity: int = 500_000
  """Transition pairs. Memory is ``capacity * 2 * 44 * 4`` bytes, so 500k is 176 MB.
  LeggedGym-Ex sizes this as ``num_envs * num_steps * 10``, which at a 2048 x 100
  mjlab rollout would be 2.05M pairs and 721 MB."""

  match_ppo_minibatches: bool = True
  """Derive ``updates_per_iteration`` and ``batch_size`` from the PPO schedule,
  reproducing LeggedGym-Ex's one discriminator step per PPO mini-batch."""
  batch_size: int = 4096
  """Used only when ``match_ppo_minibatches`` is False."""
  updates_per_iteration: int = 20
  """Used only when ``match_ppo_minibatches`` is False."""
  warmup_iterations: int = 0

  style_reward_scale: float = 1.0
  task_reward_lerp: float = 0.5
  """``lerp * task + (1 - lerp) * step_dt * scale * style`` on gated samples.
  0 is pure style and 1 is pure task; there is no negative sentinel."""
  task_reward_lerp_end: float | None = None
  """Optional annealing target (an mjlab addition). ``None`` keeps it constant."""
  lerp_anneal_updates: int = 0


@dataclass
class RslRlHimLgeAmpPpoAlgorithmCfg(RslRlHimPpoAlgorithmCfg):
  """HIM PPO with the transition-pair motion prior."""

  class_name: str = "mjlab.rl.amp_lge:HimLgeAmpPPO"
  amp_cfg: RslRlAmpLgeCfg = field(default_factory=RslRlAmpLgeCfg)
