"""Forward kinematics for the AMP feature vector's foot block.

The AMP discriminator compares a demo window against a live rollout window channel by
channel, so every channel has to be *built* the same way for both classes. The live
``foot_positions_b`` observation is the forward kinematics of the joint angles the same
observation group reports; a demo whose foot block comes from anywhere else -- an imported
``key_body_pos`` recorded on a different robot, say -- satisfies a constraint the agent does
not, and the discriminator learns that instead of the gait. Both the converter and the
repair script build the demo foot block through this helper so they cannot drift apart.
"""

from __future__ import annotations

import mujoco
import numpy as np


class FootKinematics:
  """Base-frame foot-site positions, matching ``mdp.observations.foot_positions_b``.

  That observation is ``quat_apply_inverse(root_link_quat_w, site_pos_w - root_link_pos_w)``
  with ``preserve_order=True``; the rotation-matrix form used here is the same transform.
  """

  def __init__(
    self,
    xml_path: str,
    *,
    joint_names: tuple[str, ...],
    site_names: tuple[str, ...],
    base_body_name: str = "base_link",
  ) -> None:
    self._model = mujoco.MjModel.from_xml_path(xml_path)
    self._data = mujoco.MjData(self._model)
    self._qpos_adr = [
      self._model.jnt_qposadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, name)]
      for name in joint_names
    ]
    self._site_ids = [self._id(mujoco.mjtObj.mjOBJ_SITE, name) for name in site_names]
    self._base_id = self._id(mujoco.mjtObj.mjOBJ_BODY, base_body_name)

  def _id(self, obj_type: mujoco.mjtObj, name: str) -> int:
    # A missing name returns -1, and indexing with -1 silently reads the *last* entry
    # rather than failing -- that is how a foot-site typo once produced a plausible but
    # entirely wrong residual. Fail on it instead.
    identifier = mujoco.mj_name2id(self._model, obj_type, name)
    if identifier < 0:
      raise KeyError(f"{name!r} is not a {obj_type} in this model")
    return identifier

  def __call__(self, joint_angles: np.ndarray) -> np.ndarray:
    """Map ``[T, n_joints]`` joint angles to a ``[T, 3 * n_sites]`` flattened foot block."""
    angles = np.atleast_2d(np.asarray(joint_angles, dtype=np.float64))
    out = np.empty((angles.shape[0], 3 * len(self._site_ids)), dtype=np.float64)
    for frame in range(angles.shape[0]):
      mujoco.mj_resetData(self._model, self._data)
      for address, angle in zip(self._qpos_adr, angles[frame], strict=True):
        self._data.qpos[address] = angle
      mujoco.mj_forward(self._model, self._data)
      base_pos = self._data.xpos[self._base_id]
      base_rot = self._data.xmat[self._base_id].reshape(3, 3)
      out[frame] = np.concatenate(
        [
          base_rot.T @ (self._data.site_xpos[site] - base_pos)
          for site in self._site_ids
        ]
      )
    return out
