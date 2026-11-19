from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import roboparty_rpo_gravel_env_cfg
from .env_cfgs_amp import roboparty_rpo_amp_env_cfg
from .rl_cfg import roboparty_rpo_ppo_runner_cfg
from .rl_cfg_amp import roboparty_rpo_amp_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Velocity-Gravel-Roboparty-RPO",
  env_cfg=roboparty_rpo_gravel_env_cfg(),
  play_env_cfg=roboparty_rpo_gravel_env_cfg(play=True),
  rl_cfg=roboparty_rpo_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Roboparty-RPO-AMP",
  env_cfg=roboparty_rpo_amp_env_cfg(),
  play_env_cfg=roboparty_rpo_amp_env_cfg(play=True),
  rl_cfg=roboparty_rpo_amp_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
