"""Offline motion dataset used by the conditional AMP discriminator."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

AMP_FEATURE_DIM = 42
"""Feature width of the BigRedDog Plus layout below. Other robots' datasets may use
their own width; :attr:`AmpMotionDataset.feature_dim` reports the loaded one."""
AMP_CONDITION_DIM = 2
# Column layout, which this module owns:
#   base_ang_vel(3) | projected_gravity(3) | joint_pos - default(12)
#   | 0.05 * joint_vel(12) | foot_positions_b(12) | command_x, step_height(2)
# The three blocks below are the absolute-pose ones. They are what a discriminator
# separates on when the demonstrations and the policy stand differently: measured against
# the mature policy, 12 of 44 channels score above 0.9 AUC on raw value while every one of
# the 44 scores 0.50-0.68 on within-window change -- the classes differ in where the legs
# are, not in how they move (reports/big_reddog_plus_amp_diagnosis.md). Subtracting each
# window's own mean over these blocks leaves the motion and removes the offset.
#
# base_ang_vel and joint_vel are excluded on purpose: they are already rates near zero
# mean, and centering base_ang_vel would delete the mean turn rate, which *is* gait. The
# two condition channels are excluded because they are deliberately constant within a
# window -- centering them would zero them and destroy the conditioning.
AMP_POSTURE_SLICES = ((3, 6), (6, 18), (30, 42))


class AmpMotionDataset:
  """Load validated BigRedDog Plus motion frames and sample matched windows.

  Files contain frame-major kinematic features plus an episode id. Sampling is
  conditioned on ``(command_x, step_height)`` so the discriminator cannot satisfy a
  15 cm stair request with an easier low-clearance demonstration.
  """

  def __init__(
    self,
    path: str | Path,
    *,
    history_length: int = 4,
    expected_joint_order: tuple[str, ...] | None = None,
    expected_policy_dt: float | None = None,
    device: str | torch.device = "cpu",
  ) -> None:
    self.path = Path(path)
    if not self.path.is_file():
      raise FileNotFoundError(f"AMP motion dataset not found: {self.path}")
    if history_length <= 0:
      raise ValueError("history_length must be positive")
    self.history_length = history_length
    self.device = torch.device(device)
    with np.load(self.path, allow_pickle=False) as data:
      required = {"features", "command_x", "step_height", "episode_id", "policy_dt"}
      missing = required - set(data.files)
      if missing:
        raise ValueError(f"AMP dataset is missing keys: {sorted(missing)}")
      features = np.asarray(data["features"], dtype=np.float32)
      command_x = np.asarray(data["command_x"], dtype=np.float32).reshape(-1)
      step_height = np.asarray(data["step_height"], dtype=np.float32).reshape(-1)
      episode_id = np.asarray(data["episode_id"], dtype=np.int64).reshape(-1)
      policy_dt = np.asarray(data["policy_dt"])
      joint_order = (
        tuple(str(value) for value in data["joint_order"].tolist())
        if "joint_order" in data.files
        else None
      )

    if policy_dt.size != 1 or not np.isfinite(policy_dt).all():
      raise ValueError("AMP policy_dt must be a finite positive scalar")
    self.policy_dt = float(policy_dt.item())
    if self.policy_dt <= 0.0:
      raise ValueError("AMP policy_dt must be a finite positive scalar")
    if expected_policy_dt is not None and (
      not np.isfinite(expected_policy_dt)
      or expected_policy_dt <= 0.0
      or not np.isclose(self.policy_dt, expected_policy_dt, rtol=1e-6, atol=1e-9)
    ):
      raise ValueError(
        f"AMP policy_dt mismatch: dataset {self.policy_dt}, "
        f"environment {expected_policy_dt}; resample the motion dataset"
      )

    if features.ndim != 2 or features.shape[1] == 0:
      raise ValueError(f"features must have shape [N, F], got {features.shape}")
    self.feature_dim = int(features.shape[1])
    count = features.shape[0]
    if not all(
      array.shape[0] == count for array in (command_x, step_height, episode_id)
    ):
      raise ValueError("AMP dataset arrays must have the same frame count")
    if not np.isfinite(features).all() or not np.isfinite(command_x).all():
      raise ValueError("AMP dataset contains non-finite values")
    if not np.isfinite(step_height).all() or np.any(step_height < 0.0):
      raise ValueError("AMP step heights must be finite and non-negative")
    if expected_joint_order is not None and joint_order != expected_joint_order:
      raise ValueError(
        f"AMP joint order mismatch: expected {expected_joint_order}, got {joint_order}"
      )

    valid_end: list[int] = []
    for end in range(history_length - 1, count):
      start = end - history_length + 1
      if np.all(episode_id[start : end + 1] == episode_id[end]):
        valid_end.append(end)
    if not valid_end:
      raise ValueError("AMP dataset has no complete history windows")

    self.features = torch.from_numpy(features).to(self.device)
    self.command_x = torch.from_numpy(command_x).to(self.device)
    self.step_height = torch.from_numpy(step_height).to(self.device)
    self.episode_id = torch.from_numpy(episode_id).to(self.device)
    self.valid_end = torch.tensor(valid_end, device=self.device, dtype=torch.long)
    self.joint_order = joint_order
    self.fingerprint = hashlib.sha256(self.path.read_bytes()).hexdigest()

    bucket_values = torch.stack(
      (self.command_x[self.valid_end], self.step_height[self.valid_end]), dim=1
    )
    self.condition_min = bucket_values.amin(dim=0)
    self.condition_max = bucket_values.amax(dim=0)
    rounded = torch.round(bucket_values * 1000.0) / 1000.0
    self._bucket_keys = torch.unique(rounded, dim=0)
    self._bucket_indices: list[torch.Tensor] = []
    for key in self._bucket_keys:
      mask = torch.all(torch.isclose(rounded, key.unsqueeze(0), atol=5.0e-4), dim=1)
      self._bucket_indices.append(self.valid_end[mask])

  @property
  def num_windows(self) -> int:
    return int(self.valid_end.numel())

  def supports_conditions(self, conditions: torch.Tensor) -> torch.Tensor:
    """Allow nearest-demo matching inside the recorded speed/height bounds only.

    This permits interpolation between recorded conditions, not extrapolation.
    It does not guarantee that every interior speed/height pair was recorded.
    """
    if conditions.ndim != 2 or conditions.shape[1] != AMP_CONDITION_DIM:
      raise ValueError(f"conditions must have shape [B, 2], got {conditions.shape}")
    conditions = conditions.to(self.device)
    return (
      torch.isfinite(conditions)
      & (conditions >= self.condition_min - 1e-6)
      & (conditions <= self.condition_max + 1e-6)
    ).all(dim=1)

  def sample(self, conditions: torch.Tensor) -> torch.Tensor:
    """Sample nearest demo kinematics labelled with the requested conditions.

    Requests outside the recorded condition bounds raise rather than silently
    labelling an unsupported motion. Training gates them with supports_conditions.
    """
    if not bool(self.supports_conditions(conditions).all()):
      raise ValueError("AMP conditions are outside the dataset speed/height bounds")
    conditions = conditions.to(self.device)
    # Normalize distances so speed and height contribute comparably.
    scale = torch.tensor((0.5, 0.15), device=self.device)
    distances = torch.sum(
      torch.square((conditions[:, None, :] - self._bucket_keys[None, :, :]) / scale),
      dim=2,
    )
    bucket_ids = torch.argmin(distances, dim=1)
    ends = torch.empty(conditions.shape[0], device=self.device, dtype=torch.long)
    for bucket_id in torch.unique(bucket_ids).tolist():
      rows = torch.nonzero(bucket_ids == bucket_id, as_tuple=False).squeeze(-1)
      choices = self._bucket_indices[bucket_id]
      random_ids = torch.randint(choices.numel(), (rows.numel(),), device=self.device)
      ends[rows] = choices[random_ids]

    offsets = torch.arange(
      1 - self.history_length, 1, device=self.device, dtype=torch.long
    )
    frame_ids = ends[:, None] + offsets[None, :]
    features = self.features[frame_ids]
    # Both classes receive the terminal policy condition throughout the window.
    # Demo bucket values would reveal the class when policy commands are continuous.
    labels = conditions[:, None, :].expand(-1, self.history_length, -1)
    return torch.cat((features, labels), dim=-1)


def save_amp_motion_dataset(
  path: str | Path,
  *,
  features: np.ndarray,
  command_x: np.ndarray,
  step_height: np.ndarray,
  episode_id: np.ndarray,
  joint_order: tuple[str, ...],
  policy_dt: float,
  model_fingerprint: str,
) -> None:
  """Write the stable NPZ interchange format used by :class:`AmpMotionDataset`."""
  output = Path(path)
  output.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    output,
    features=np.asarray(features, dtype=np.float32),
    command_x=np.asarray(command_x, dtype=np.float32),
    step_height=np.asarray(step_height, dtype=np.float32),
    episode_id=np.asarray(episode_id, dtype=np.int64),
    joint_order=np.asarray(joint_order),
    policy_dt=np.asarray(policy_dt, dtype=np.float32),
    model_fingerprint=np.asarray(model_fingerprint),
    format_version=np.asarray(1, dtype=np.int64),
  )
