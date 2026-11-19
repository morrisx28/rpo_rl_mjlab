"""Shared episode-start baseline for the stair terms.

``reset_directional_terrain_pose`` records the *commanded* spawn pose, which sits
0.05--0.15 m above the robot's own standing height so it drops onto the tile instead of
being interpenetrated with it. Every term that measures a climb as ``root_z - start_z``
therefore has to replace that clearance with the post-contact root height first, or the
displacement reads permanently negative.

This lives in its own module because it used to be a private helper in ``rewards.py`` and
the correction only happened as a side effect of a reward term being registered. When the
reward set was rebuilt on the reference's table, the four terms that called it were among
the fifteen deleted -- so nothing settled the baseline any more and
``stair_acquisition_goal_reached`` became unsatisfiable. Measured on a trained checkpoint,
1200 steps x 76 stair envs: episode-start root z 0.5998 m above the tile ground against a
live standing 0.3972 m, so ``displacement[:, 2]`` sat near -0.20 m against a +0.008 m
requirement and the goal fired exactly zero times, pinning the terrain curriculum at level
0 for every run since the rebuild. The consumers now call this themselves.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def settle_stair_start_height(
  env: ManagerBasedRlEnv,
  starts: torch.Tensor,
  root_z: torch.Tensor,
  settling_steps: int = 10,
) -> None:
  """Replace the reset clearance z with the post-contact root-height baseline."""
  settling = env.episode_length_buf <= settling_steps
  starts[settling, 2] = torch.minimum(starts[settling, 2], root_z[settling])
