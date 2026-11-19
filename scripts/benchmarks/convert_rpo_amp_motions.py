"""Convert roboparty RPO-AMP reference clips into the AMP NPZ interchange format.

The clips are roboparty_train's ``robolab/data/motions/rpo_lab/*.pkl`` (plain pickle,
or joblib for the ``run_start``/``run_stop`` files), recorded on the 23-DoF RPO:

  fps           scalar (120 or 50)
  root_pos      [T, 3]      world frame
  root_rot      [T, 4]      world frame, wxyz
  dof_pos       [T, 23]     Isaac Lab (breadth-first) joint order, arms included
  key_body_pos  [T, 6, 3]   world frame, includes the elbow links rpo_csl lacks

The output follows roboparty's RPO-AMP discriminator observation without the arms:
per frame ``base_ang_vel_b(3) | joint_pos(13) | joint_vel(13) | key_body_pos_b(12)``,
41 values, with joint positions absolute and the key bodies (left/right ankle_roll and
knee links) in the root frame. The key bodies are recomputed by forward kinematics on
the rpo_csl MJCF rather than taken from the clip, so the demonstrations obey the same
kinematics the policy is scored with. ``command_x`` and ``step_height`` are zero: the
reference prior is unconditional.

Clips are sampled by weight in roboparty (a clip is drawn by weight, then a random
time in it). ``AmpMotionDataset`` samples windows uniformly over frames, so each clip
is repeated, as separate episodes, in proportion to weight / duration.

Clip sets (``--clip-set``):

* ``v1``: RPO-AMP's own eight clips and weights (``data/rpo_csl_amp_v1.npz``).
* ``v2``: walking-focused. RPO-AMP's clips with the fast run down-weighted, plus slow
  walks, walking and in-place turns and backward walks from the same retarget set
  (``data/rpo_csl_amp_v2.npz``). Clips with joint-velocity spikes (B5, C3, C17) are
  left out.

Example:

  uv run python scripts/benchmarks/convert_rpo_amp_motions.py \\
    --motion-dir /home/csl/isaaclab_parkour/roboparty_train/robolab/data/motions/rpo_lab \\
    --clip-set v2 --output data/rpo_csl_amp_v2.npz
"""

from __future__ import annotations

import argparse
import hashlib
import pickle
from pathlib import Path

import joblib
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from mjlab.asset_zoo.robots.roboparty_rpo.rpo_constants import (
  RPO_JOINT_NAMES,
  RPO_XML,
)
from mjlab.rl.amp import save_amp_motion_dataset

# RPO-AMP's clips and sampling weights (rpo_amp_env_cfg.py ``motion_data_weights``).
_RPO_AMP_WEIGHTS = {
  "127_06": 16.0,
  "A1-_Stand_stageii": 6.5,
  "run_start_180_R_001__A345_M": 4.0,
  "run_start_180_R_001__A345": 4.0,
  "move_l": 4.5,
  "move_r": 5.0,
  "run_stop_180_R_001__A345_M": 3.0,
  "run_stop_180_R_001__A345": 3.0,
}
CLIP_SETS = {
  "v1": _RPO_AMP_WEIGHTS,
  "v2": {
    **_RPO_AMP_WEIGHTS,
    "127_06": 6.0,  # 3.3 m/s run, above the 2.5 m/s command limit.
    "36_11": 8.0,  # Slow walk (~0.35 m/s) with gentle turns.
    "36_01": 3.0,  # Walk (~0.8 m/s).
    "B9_-__Walk_turn_left_90_stageii": 3.0,
    "B13_-__Walk_turn_right_90_stageii": 3.0,
    "B15_-__Walk_turn_around_stageii": 2.0,
    "turn_l": 4.0,  # In-place turn, ~+1 rad/s.
    "turn_r": 4.0,  # In-place turn, ~-1.3 rad/s.
    "move_back": 4.0,  # Slow backward walk (~-0.36 m/s).
    "B4_-_Stand_to_Walk_backwards_stageii": 2.0,
  },
}
# Isaac Lab column of each RPO_JOINT_NAMES entry in the clips' 23-wide dof_pos
# (roboparty ``retarget/config/rpo.yaml`` lab_dof_names).
CLIP_JOINT_INDEX = (0, 3, 7, 11, 15, 19, 1, 4, 8, 12, 16, 20, 2)
KEY_BODY_NAMES = (
  "left_ankle_roll_link",
  "right_ankle_roll_link",
  "left_knee_link",
  "right_knee_link",
)
FEATURE_DIM = 3 + 13 + 13 + 3 * len(KEY_BODY_NAMES)


def _load_clip(path: Path) -> dict:
  try:
    with path.open("rb") as handle:
      return pickle.load(handle)
  except Exception:
    return joblib.load(path)


def _resample(values: np.ndarray, source_dt: float, target_times: np.ndarray):
  source_times = np.arange(values.shape[0]) * source_dt
  flat = values.reshape(values.shape[0], -1)
  out = np.stack(
    [np.interp(target_times, source_times, flat[:, i]) for i in range(flat.shape[1])],
    axis=1,
  )
  return out.reshape(len(target_times), *values.shape[1:])


class KeyBodyKinematics:
  """Root-frame key body positions of rpo_csl for given joint angles."""

  def __init__(self) -> None:
    self.model = mujoco.MjModel.from_xml_path(str(RPO_XML))
    self.data = mujoco.MjData(self.model)
    self.qpos_adr = np.array(
      [self.model.joint(name).qposadr[0] for name in RPO_JOINT_NAMES]
    )
    self.body_ids = np.array([self.model.body(name).id for name in KEY_BODY_NAMES])
    self.base_id = self.model.body("base_link").id
    self.joint_range = np.array(
      [self.model.joint(name).range for name in RPO_JOINT_NAMES]
    )

  def __call__(self, joint_pos: np.ndarray) -> np.ndarray:
    out = np.empty((joint_pos.shape[0], 3 * len(KEY_BODY_NAMES)))
    for t, q in enumerate(joint_pos):
      self.data.qpos[:] = 0.0
      self.data.qpos[3] = 1.0  # Base at the origin with identity orientation.
      self.data.qpos[self.qpos_adr] = q
      mujoco.mj_kinematics(self.model, self.data)
      base = self.data.xpos[self.base_id]
      out[t] = (self.data.xpos[self.body_ids] - base).reshape(-1)
    return out


def clip_features(
  clip: dict, policy_dt: float, kinematics: KeyBodyKinematics
) -> tuple[np.ndarray, float]:
  """Return ``(features[T, 41], clipped_fraction)`` for one clip."""
  source_dt = 1.0 / float(np.asarray(clip["fps"]).item())
  frames = np.asarray(clip["root_rot"]).shape[0]
  duration = (frames - 1) * source_dt
  count = int(np.floor(duration / policy_dt + 1e-9)) + 1
  target_times = np.minimum(np.arange(count) * policy_dt, duration)

  quat_wxyz = np.asarray(clip["root_rot"], np.float64)
  rotations = Slerp(
    np.arange(frames) * source_dt, Rotation.from_quat(quat_wxyz[:, [1, 2, 3, 0]])
  )(target_times)
  joint_pos = _resample(
    np.asarray(clip["dof_pos"], np.float64)[:, CLIP_JOINT_INDEX],
    source_dt,
    target_times,
  )
  low, high = kinematics.joint_range[:, 0], kinematics.joint_range[:, 1]
  clipped = float(np.mean((joint_pos < low) | (joint_pos > high)))
  joint_pos = np.clip(joint_pos, low, high)

  matrices = rotations.as_matrix()
  if (matrices[:, 2, 2]).mean() < 0.9:
    raise RuntimeError("clip is not upright on average; check the quaternion order")
  relative = np.matmul(matrices[:-1].transpose(0, 2, 1), matrices[1:])
  ang_vel_b = Rotation.from_matrix(relative).as_rotvec() / policy_dt
  ang_vel_b = np.vstack((ang_vel_b, ang_vel_b[-1:]))
  joint_vel = np.gradient(joint_pos, policy_dt, axis=0)
  key_body_b = kinematics(joint_pos)

  features = np.concatenate((ang_vel_b, joint_pos, joint_vel, key_body_b), axis=1)
  assert features.shape[1] == FEATURE_DIM
  return features.astype(np.float32), clipped


def convert(motion_dir: Path, output: Path, policy_dt: float, clip_set: str) -> None:
  weights = CLIP_SETS[clip_set]
  kinematics = KeyBodyKinematics()
  clips = {}
  for name in weights:
    clip = _load_clip(motion_dir / f"{name}.pkl")
    if np.asarray(clip["dof_pos"]).shape[1] != 23:
      raise ValueError(f"{name} does not carry the 23-DoF RPO joint layout")
    clips[name] = clip_features(clip, policy_dt, kinematics)

  # Repeat each clip in proportion to weight / length so its frame share matches
  # roboparty's weighted clip sampling.
  density = {n: weights[n] / clips[n][0].shape[0] for n in weights}
  smallest = min(density.values())
  all_features, all_episode = [], []
  episode = 0
  for name, (features, clipped) in clips.items():
    repeats = max(1, round(density[name] / smallest))
    for _ in range(repeats):
      all_features.append(features)
      all_episode.append(np.full(features.shape[0], episode, dtype=np.int64))
      episode += 1
    print(
      f"  {name:30s} {features.shape[0]:5d} frames x {repeats:2d}  "
      f"out-of-limit {100 * clipped:.2f}%"
    )

  features = np.concatenate(all_features)
  total = features.shape[0]
  for name, (clip_features_, _) in clips.items():
    share = sum(f.shape[0] for f in all_features if f is clip_features_) / total
    target = weights[name] / sum(weights.values())
    print(f"  {name:30s} frame share {100 * share:5.1f}%  (weight {100 * target:.1f}%)")
  if not np.isfinite(features).all():
    raise RuntimeError("assembled features contain non-finite values")
  save_amp_motion_dataset(
    output,
    features=features,
    command_x=np.zeros(total, dtype=np.float32),
    step_height=np.zeros(total, dtype=np.float32),
    episode_id=np.concatenate(all_episode),
    joint_order=RPO_JOINT_NAMES,
    policy_dt=policy_dt,
    model_fingerprint=hashlib.sha256(RPO_XML.read_bytes()).hexdigest(),
  )
  print(f"wrote {total} frames, {episode} episodes, {FEATURE_DIM} features -> {output}")


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Convert RPO-AMP clips into the AMP NPZ format."
  )
  parser.add_argument("--motion-dir", type=Path, required=True)
  parser.add_argument("--output", type=Path, default=Path("data/rpo_csl_amp_v1.npz"))
  parser.add_argument("--policy-dt", type=float, default=0.02)
  parser.add_argument("--clip-set", choices=sorted(CLIP_SETS), default="v1")
  args = parser.parse_args()
  convert(args.motion_dir, args.output, args.policy_dt, args.clip_set)


if __name__ == "__main__":
  main()
