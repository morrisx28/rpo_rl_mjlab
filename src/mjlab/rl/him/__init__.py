"""HIM (Hybrid Internal Model) for mjlab, ported onto rsl-rl 5.x.

HIM trains a proprioception-history encoder to estimate base linear velocity and a
contrastive latent, and feeds both to the actor alongside the newest observation.
That lets a policy traverse terrain *blind*, with no height scan in the actor.

Select it from a task's RL config by fully-qualified name::

    actor = RslRlHimModelCfg(...)          # class_name "mjlab.rl.him:HIMActorModel"
    algorithm = RslRlHimPpoAlgorithmCfg()  # class_name "mjlab.rl.him:HIMPPO"

Reference: Long et al., "Hybrid Internal Model: Learning Agile Legged Locomotion
with Simulated Robot Response" (2024). Ported from the fork at
``/home/csl/him_isaaclab/rsl_rl``.
"""

from mjlab.rl.him.algorithm import HIMPPO as HIMPPO
from mjlab.rl.him.estimator import HIMEstimator as HIMEstimator
from mjlab.rl.him.model import HIMActorModel as HIMActorModel
from mjlab.rl.him.model import term_major_to_time_major as term_major_to_time_major
from mjlab.rl.him.storage import HIMRolloutStorage as HIMRolloutStorage
