"""Deployable core of the sim2sim harness: ONNX policy, observations, control.

This is the one piece of the MuJoCo evaluation path that must stay free of
training-side dependencies. It imports nothing from mjlab, torch or the
simulator stack, so it can be copied onto the robot as a single file and so
RoboGauge's evaluation workers can start without paying a torch import -- with
``--jobs 16`` that import would otherwise be paid once per worker process.

``scripts/sim2sim/mujoco_rl.py`` re-exports every public name defined here and
remains the interactive entry point; this module holds no viewer, plotting or
teleop code. ``tests/robogauge/test_native_core_purity.py`` enforces the import
restriction, so keep new dependencies out.
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

# src/mjlab/robogauge/native/core.py -> repository root. This module is used
# from a source checkout; only config-relative paths depend on it.
REPO_ROOT = Path(__file__).resolve().parents[4]


def _resolve_path(path: str) -> str:
  """Resolve a config path: absolute as-is, otherwise relative to the repo root."""
  p = Path(path)
  return str(p if p.is_absolute() else (REPO_ROOT / p))


def _parse_csv_floats(value: str) -> np.ndarray:
  return np.array([float(x) for x in value.split(",") if x != ""], dtype=np.float32)


def _parse_csv_ints(value: str, *, field_name: str) -> tuple[int, ...]:
  """Parse integer-valued exporter metadata, including strings like ``6.000``."""
  result = []
  try:
    for item in value.split(","):
      if not item:
        continue
      number = float(item)
      if not math.isfinite(number) or not number.is_integer():
        raise ValueError
      result.append(int(number))
  except ValueError as exc:
    raise ValueError(f"Invalid {field_name} metadata: {value!r}") from exc
  return tuple(result)


def _parse_metadata_int(value: str, *, field_name: str) -> int:
  values = _parse_csv_ints(value, field_name=field_name)
  if len(values) != 1:
    raise ValueError(
      f"Invalid {field_name} metadata: expected one integer, got {value!r}"
    )
  return values[0]


class OnnxPolicy:
  """Thin onnxruntime wrapper exposing an mjlab-exported policy and its metadata."""

  def __init__(self, onnx_path: str, *, num_threads: int | None = None):
    """``num_threads`` caps onnxruntime's thread pools; None keeps its default.

    The default sizes each pool to the machine, which is right for one
    interactive process and wrong for a pool of evaluation workers: fourteen of
    them on sixteen cores oversubscribed the CPU (load ~39), and one thread each
    ran an episode 20 percent faster (9.8 s to 7.8 s) with identical output.
    """
    self.path = onnx_path
    options = ort.SessionOptions()  # ty: ignore[possibly-missing-attribute]
    if num_threads is not None:
      options.intra_op_num_threads = num_threads
      options.inter_op_num_threads = num_threads
    self.session = ort.InferenceSession(
      onnx_path, sess_options=options, providers=["CPUExecutionProvider"]
    )
    self.input_name = self.session.get_inputs()[0].name
    self.output_name = self.session.get_outputs()[0].name
    self.input_dim = int(self.session.get_inputs()[0].shape[-1])
    self.output_dim = int(self.session.get_outputs()[0].shape[-1])
    self.metadata = self.session.get_modelmeta().custom_metadata_map
    self.state_inputs = self.session.get_inputs()[1:]
    self.state_outputs = (
      [output.name for output in self.session.get_outputs()[1:]]
      if self.state_inputs
      else []
    )
    if len(self.state_inputs) != len(self.state_outputs):
      raise ValueError("Policy recurrent input/output state counts must agree")
    self.reset()

  def reset(self):
    self.recurrent_state = {
      item.name: np.zeros(
        [d if isinstance(d, int) else 1 for d in item.shape], dtype=np.float32
      )
      for item in self.state_inputs
    }

  def __call__(self, obs: np.ndarray) -> np.ndarray:
    obs = np.asarray(obs, dtype=np.float32).reshape(1, -1)
    results = self.session.run(
      [self.output_name, *self.state_outputs],
      {self.input_name: obs, **self.recurrent_state},
    )
    action = results[0]
    for item, value in zip(self.state_inputs, results[1:], strict=True):
      if not isinstance(value, np.ndarray):
        raise TypeError("Recurrent policy states must be dense tensors")
      self.recurrent_state[item.name] = np.asarray(value, dtype=np.float32)
    return np.asarray(action, dtype=np.float32).squeeze(0)


@dataclass
class RobotMap:
  """Joint ordering, PD gains and action scales for the MuJoCo model.

  Joint order, default angles and the leg action scale come from the ONNX
  metadata; PD gains and the wheel action scale come from the YAML config. All
  per-joint arrays are in MuJoCo joint order (== actuator order for this model),
  so they index ``data.sensordata`` and ``data.ctrl`` directly. Legs are the
  position-controlled joints (``kp > 0``), wheels the velocity-controlled ones
  (``kp == 0``); the index arrays follow the mjlab action-term order (legs then
  wheels), which is ascending joint order within each group.
  """

  joint_names: list[str]
  leg_joint_idx: np.ndarray  # mjlab action order, indices into joint order
  wheel_joint_idx: np.ndarray  # mjlab action order, indices into joint order
  default_angles: np.ndarray  # joint order
  kps: np.ndarray  # joint order
  kds: np.ndarray  # joint order
  leg_action_scale: np.ndarray  # per-leg, aligned with leg_joint_idx
  wheel_action_scale: float
  wheel_vel_limit: float  # rad/s, mirrors the training action term's clip
  action_clip: float | None  # Raw policy-output limit used by the training wrapper.

  @property
  def num_joints(self) -> int:
    return len(self.joint_names)

  @property
  def num_actions(self) -> int:
    return len(self.leg_joint_idx) + len(self.wheel_joint_idx)

  @classmethod
  def build(
    cls,
    model: mujoco.MjModel,
    metadata: dict[str, str],
    kps: np.ndarray,
    kds: np.ndarray,
    wheel_action_scale: float,
    wheel_vel_limit: float,
    position_action_scale: np.ndarray | None = None,
    action_clip: float | None = None,
  ) -> "RobotMap":
    # MuJoCo joint order, skipping the free joint of the floating base.
    mj_joint_names = [
      mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
      for i in range(model.njnt)
      if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE
    ]

    # Cross-check joint order against the exported policy.
    meta_names = metadata["joint_names"].split(",")
    if meta_names != mj_joint_names:
      raise ValueError(
        "Joint order mismatch between ONNX metadata and MuJoCo model:\n"
        f"  onnx:   {meta_names}\n  mujoco: {mj_joint_names}"
      )
    n = len(mj_joint_names)
    if kps.size != n or kds.size != n:
      raise ValueError(
        f"kps/kds must have {n} entries (one per joint), got {kps.size}/{kds.size}"
      )
    default = _parse_csv_floats(metadata["default_joint_pos"])

    # Legs are position controlled (kp > 0), wheels velocity controlled (kp == 0).
    leg_joint_idx = np.flatnonzero(kps > 0.0)
    wheel_joint_idx = np.flatnonzero(kps == 0.0)

    # New exports carry the exact per-joint training scale. YAML is only a fallback
    # for legacy policies without this metadata, so a stale deployment config cannot
    # silently replace the scale used to train a new policy.
    metadata_action_scale = metadata.get("action_scale")
    if metadata_action_scale is not None:
      leg_scale = _parse_csv_floats(metadata_action_scale)
    elif position_action_scale is not None:
      leg_scale = position_action_scale.astype(np.float32)
    else:
      raise ValueError(
        "Policy has no action_scale metadata and the YAML has no "
        "position_action_scale fallback"
      )
    if leg_scale.size == 1:
      leg_scale = np.full(leg_joint_idx.size, leg_scale.item(), dtype=np.float32)
    elif leg_scale.size != leg_joint_idx.size:
      raise ValueError(
        f"action_scale has {leg_scale.size} entries, expected {leg_joint_idx.size}"
      )

    metadata_action_clip = metadata.get("action_clip")
    resolved_action_clip = (
      float(metadata_action_clip) if metadata_action_clip is not None else action_clip
    )
    if resolved_action_clip is not None and resolved_action_clip <= 0.0:
      raise ValueError("action_clip must be positive")

    return cls(
      joint_names=mj_joint_names,
      leg_joint_idx=leg_joint_idx,
      wheel_joint_idx=wheel_joint_idx,
      default_angles=default,
      kps=kps.astype(np.float32),
      kds=kds.astype(np.float32),
      leg_action_scale=leg_scale,
      wheel_action_scale=float(wheel_action_scale),
      wheel_vel_limit=float(wheel_vel_limit),
      action_clip=resolved_action_clip,
    )


@dataclass
class SimConfig:
  """Simulation, gain, observation-scale and teleop settings read from the YAML.

  Joint order and default angles come from the ONNX metadata. The position
  action scale comes from metadata, with YAML used only for legacy policies.
  """

  policy_path: str
  xml_path: str
  simulation_duration: float
  simulation_dt: float
  control_decimation: int
  actuator_mode: Literal["torque_pd", "builtin_position"]
  base_body_name: str
  # MuJoCo options that must match the training environment.
  integrator: Literal["euler", "implicitfast"]
  solver_iterations: int
  ls_iterations: int
  ccd_iterations: int
  impratio: float
  cone: Literal["pyramidal", "elliptic"]
  # PD gains in joint order; kp == 0 marks a velocity-controlled wheel joint.
  kps: np.ndarray
  kds: np.ndarray
  position_action_scale: np.ndarray | None
  # Fallback for legacy ONNX exports without action_clip metadata.
  action_clip: float | None
  # Wheel velocity action scale (the ONNX only exports the leg action scale).
  vel_action_scale: float
  # Wheel velocity limit in rad/s, mirroring the training action term's clip.
  wheel_vel_limit: float
  # Observation scales (part of the mjlab env cfg, not exported in the ONNX).
  lin_vel_scale: float
  ang_vel_scale: float
  dof_pos_scale: float
  dof_vel_scale: float
  cmd_scale: np.ndarray
  height_scale: float
  height_scan_scale: float
  obs_buffer_size: int
  # Teleop / command limits.
  cmd_init: np.ndarray
  lin_vel_x_range: np.ndarray  # [min, max] forward/backward command limit.
  lin_vel_y_range: np.ndarray  # [min, max] lateral command limit.
  ang_vel_z_range: np.ndarray  # [min, max] yaw command limit.
  cmd_height_init: float
  min_height: float
  max_height: float
  height_step: float
  diamond_command_constraint: bool
  terrain_scan: dict | None = None
  # Per-geom contact overrides mirroring the training CollisionCfg. The scene
  # XML is the raw articulation, so without this the harness silently runs a
  # different contact model than training. None keeps the XML's values.
  contact_overrides: list[dict] | None = None
  # Generated-terrain settings; None keeps the scene XML's flat ground.
  terrain: dict | None = None
  # Optional strict contract for task-specific policies. Legacy configs omit it.
  policy_contract: dict | None = None
  # Walk These Ways gait profiles; required by, and only by, gait-commanded
  # policies. See gait_behavior.
  gait: dict | None = None
  # Start every joint at the policy's own default angle (ONNX metadata) instead
  # of the scene keyframe's. For scenes shared by policies trained with different
  # default poses, e.g. Pineapple V2's flat (hip +-0.1) and terrain (hip +-0.3).
  init_pose_from_policy: bool = False

  @classmethod
  def from_dict(cls, config: dict) -> "SimConfig":
    return cls(
      policy_path=_resolve_path(config["policy_path"]),
      xml_path=_resolve_path(config["xml_path"]),
      simulation_duration=config["simulation_duration"],
      simulation_dt=config["simulation_dt"],
      control_decimation=config["control_decimation"],
      actuator_mode=config.get("actuator_mode", "torque_pd"),
      base_body_name=config.get("base_body_name", "base_link"),
      integrator=config.get("mujoco", {}).get("integrator", "implicitfast"),
      solver_iterations=config.get("mujoco", {}).get("iterations", 10),
      ls_iterations=config.get("mujoco", {}).get("ls_iterations", 20),
      ccd_iterations=config.get("mujoco", {}).get("ccd_iterations", 50),
      impratio=config.get("mujoco", {}).get("impratio", 1.0),
      cone=config.get("mujoco", {}).get("cone", "pyramidal"),
      kps=np.array(config["kps"], dtype=np.float32),
      kds=np.array(config["kds"], dtype=np.float32),
      position_action_scale=(
        np.array(config["position_action_scale"], dtype=np.float32)
        if "position_action_scale" in config
        else None
      ),
      action_clip=config.get("action_clip"),
      vel_action_scale=config.get("vel_action_scale", 5.0),
      wheel_vel_limit=config.get("wheel_vel_limit", 25.13),
      lin_vel_scale=config.get("lin_vel_scale", 1.0),
      ang_vel_scale=config["ang_vel_scale"],
      dof_pos_scale=config.get("dof_pos_scale", 1.0),
      dof_vel_scale=config["dof_vel_scale"],
      cmd_scale=np.array(config["cmd_scale"], dtype=np.float32),
      height_scale=config.get("height_scale", 1.0),
      height_scan_scale=config.get("height_scan_scale", 1.0),
      obs_buffer_size=config.get("obs_buffer_size", 1),
      cmd_init=np.array(config["cmd_init"], dtype=np.float32),
      lin_vel_x_range=np.array(config["lin_vel_x_range"], dtype=np.float32),
      lin_vel_y_range=np.array(config["lin_vel_y_range"], dtype=np.float32),
      ang_vel_z_range=np.array(config["ang_vel_z_range"], dtype=np.float32),
      cmd_height_init=config.get("cmd_height_init", 0.3),
      min_height=config.get("min_height", 0.2),
      max_height=config.get("max_height", 0.35),
      height_step=config.get("height_step", 0.005),
      diamond_command_constraint=config.get("diamond_command_constraint", True),
      terrain_scan=config.get("terrain_scan"),
      contact_overrides=config.get("contact_overrides"),
      terrain=config.get("terrain"),
      policy_contract=config.get("policy_contract"),
      gait=config.get("gait"),
      init_pose_from_policy=config.get("init_pose_from_policy", False),
    )


def load_config(config_file: str) -> SimConfig:
  with open(config_file, "r") as f:
    return SimConfig.from_dict(yaml.load(f, Loader=yaml.FullLoader))


def parse_bool(value: str | bool) -> bool:
  if isinstance(value, bool):
    return value
  normalized = value.lower()
  if normalized in ("true", "1", "yes", "y", "on"):
    return True
  if normalized in ("false", "0", "no", "n", "off"):
    return False
  raise argparse.ArgumentTypeError("Expected true or false.")


def quat_rotate_inverse(q, v):
  """Rotate a vector by the inverse of a (w, x, y, z) quaternion."""
  q_w = q[..., 0]
  q_vec = q[..., 1:]
  a = v * np.expand_dims(2.0 * np.square(q_w) - 1.0, axis=-1)
  b = np.cross(q_vec, v) * np.expand_dims(q_w, axis=-1) * 2.0
  c = q_vec * np.expand_dims(np.sum(q_vec * v, axis=-1), axis=-1) * 2.0
  return a - b + c


def projected_gravity_b(quaternion: np.ndarray) -> np.ndarray:
  """Gravity direction in the base frame, matching mjlab's ``projected_gravity_b``."""
  gravity_w = np.array([0.0, 0.0, -1.0], dtype=np.float32)
  return quat_rotate_inverse(np.asarray(quaternion, dtype=np.float32), gravity_w)


def apply_diamond_constraint(cmd, max_lin, max_ang):
  """Apply the L1 velocity limit ``|v_x|/v_max + |w_z|/w_max <= 1``."""
  limit_vx = max_lin if max_lin >= 1e-6 else 1.0
  limit_wz = max_ang if max_ang >= 1e-6 else 1.0
  ratio = abs(cmd[0]) / limit_vx + abs(cmd[2]) / limit_wz
  if ratio > 1.0:
    cmd *= 1.0 / ratio
  return cmd


def policy_command(config: SimConfig, command: np.ndarray) -> np.ndarray:
  """Return the velocity command exactly as this task presents it to the actor."""
  cmd = np.asarray(command, dtype=np.float32).copy()
  if not config.diamond_command_constraint:
    return cmd
  limit_vx = float(max(abs(config.lin_vel_x_range[0]), abs(config.lin_vel_x_range[1])))
  limit_wz = float(max(abs(config.ang_vel_z_range[0]), abs(config.ang_vel_z_range[1])))
  return apply_diamond_constraint(cmd, limit_vx, limit_wz)


def pd_control(target_q, q, kp, target_dq, dq, kd):
  """Torque from position and velocity targets."""
  return (target_q - q) * kp + (target_dq - dq) * kd


def _joint_sensor_values(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  joint_names: list[str],
  sensor_type: mujoco.mjtSensor,
) -> np.ndarray:
  """Read one scalar sensor of ``sensor_type`` attached to every joint."""
  values = []
  for name in joint_names:
    joint_id = model.joint(name).id
    sensor_ids = np.flatnonzero(
      (model.sensor_type == sensor_type) & (model.sensor_objid == joint_id)
    )
    if sensor_ids.size != 1:
      raise ValueError(
        f"expected one {sensor_type.name} sensor for joint {name}, "
        f"found {sensor_ids.size}"
      )
    sensor_adr = model.sensor_adr[sensor_ids.item()]
    values.append(data.sensordata[sensor_adr])
  return np.asarray(values, dtype=np.float32)


def apply_policy_init_pose(
  model: mujoco.MjModel, data: mujoco.MjData, robot: RobotMap
) -> None:
  """Set every policy joint's position to the policy's default angle."""
  for name, angle in zip(robot.joint_names, robot.default_angles, strict=True):
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    data.qpos[model.jnt_qposadr[joint_id]] = angle
    data.qvel[model.jnt_dofadr[joint_id]] = 0.0


def read_sensors(model: mujoco.MjModel, data: mujoco.MjData, robot: RobotMap):
  """Read policy sensors by meaning instead of relying on XML section order."""
  qpos = _joint_sensor_values(
    model, data, robot.joint_names, mujoco.mjtSensor.mjSENS_JOINTPOS
  )
  qvel = _joint_sensor_values(
    model, data, robot.joint_names, mujoco.mjtSensor.mjSENS_JOINTVEL
  )
  imu_quat = data.sensor("imu_quat").data
  ang_vel_b = data.sensor("imu_gyro").data
  # Go1's policy observes the IMU-local velocimeter directly. Older sim2sim
  # scenes expose a world-frame ``framelinvel`` instead, so rotate that fallback
  # into the body frame.
  if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_lin_vel") >= 0:
    lin_vel_b = data.sensor("imu_lin_vel").data
  else:
    lin_vel_i = data.sensor("frame_lin_vel").data
    lin_vel_b = quat_rotate_inverse(imu_quat, lin_vel_i)
  return qpos, qvel, imu_quat, ang_vel_b, lin_vel_b


def _yaw_rotation(frame_mat: np.ndarray) -> np.ndarray:
  """Extract the yaw-only frame used by mjlab's ``RayCastSensor``."""
  x_proj = np.array([frame_mat[0, 0], frame_mat[1, 0], 0.0])
  x_norm = np.linalg.norm(x_proj)
  if x_norm < 0.1:
    y_proj = np.array([frame_mat[0, 1], frame_mat[1, 1], 0.0])
    y_proj /= max(np.linalg.norm(y_proj), 1e-6)
    x_proj = np.array([y_proj[1], -y_proj[0], 0.0])
  else:
    x_proj /= max(x_norm, 1e-6)
  return np.array(
    [
      [x_proj[0], -x_proj[1], 0.0],
      [x_proj[1], x_proj[0], 0.0],
      [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
  )


def read_height_scan(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  terrain_scan: dict | None,
) -> np.ndarray:
  """Reproduce the velocity task's yaw-aligned vertical terrain grid scan."""
  if terrain_scan is None:
    return np.empty(0, dtype=np.float32)

  size_x, size_y = terrain_scan["size"]
  resolution = float(terrain_scan["resolution"])
  x = np.arange(
    -size_x / 2,
    size_x / 2 + resolution * 0.5,
    resolution,
    dtype=np.float32,
  )
  y = np.arange(
    -size_y / 2,
    size_y / 2 + resolution * 0.5,
    resolution,
    dtype=np.float32,
  )
  grid_x, grid_y = np.meshgrid(x, y, indexing="xy")
  offsets = np.column_stack(
    (grid_x.flatten(), grid_y.flatten(), np.zeros(grid_x.size, dtype=np.float32))
  )

  body_id = model.body(terrain_scan["frame_body"]).id
  frame_pos = np.asarray(data.xpos[body_id], dtype=np.float64)
  frame_mat = np.asarray(data.xmat[body_id], dtype=np.float64).reshape(3, 3)
  origins = frame_pos + offsets @ _yaw_rotation(frame_mat).T
  direction = np.array([0.0, 0.0, -1.0], dtype=np.float64)
  geomgroup = np.zeros(6, dtype=np.uint8)
  for group in terrain_scan.get("include_geom_groups", [0]):
    geomgroup[int(group)] = 1
  max_distance = float(terrain_scan["max_distance"])
  geom_id = np.empty(1, dtype=np.int32)
  distances = np.empty(origins.shape[0], dtype=np.float32)
  for i, origin in enumerate(origins):
    distance = mujoco.mj_ray(
      model,
      data,
      origin,
      direction,
      geomgroup,
      True,
      body_id if terrain_scan.get("exclude_parent_body", True) else -1,
      geom_id,
    )
    distances[i] = distance if 0.0 <= distance <= max_distance else max_distance
  return distances


def read_height_scan_probe(terrain_scan: dict | None) -> np.ndarray:
  """Return a zero scan with the configured grid's exact flattened width."""
  if terrain_scan is None:
    return np.empty(0, dtype=np.float32)
  size_x, size_y = terrain_scan["size"]
  resolution = float(terrain_scan["resolution"])
  num_x = len(
    np.arange(
      -size_x / 2,
      size_x / 2 + resolution * 0.5,
      resolution,
      dtype=np.float32,
    )
  )
  num_y = len(
    np.arange(
      -size_y / 2,
      size_y / 2 + resolution * 0.5,
      resolution,
      dtype=np.float32,
    )
  )
  return np.zeros(num_x * num_y, dtype=np.float32)


# ---------------------------------------------------------------------------
# Gait clock (Walk These Ways). The single definition of the phase formula; the
# training command term reimplements it in torch and a test pins the two equal.
# ---------------------------------------------------------------------------

GAIT_FOOT_ORDER = ("FL", "FR", "RL", "RR")
GAIT_KAPPA = 0.07
"""Width of the normal CDF that smooths the stance/swing boundary (go1_gym's
``kappa_gait_probs``)."""
GAIT_PHASE_FORMULA = "go1_gym_v1"
"""Identifies the foot-offset mapping below, so a policy trained on one mapping
cannot be driven with another."""
GAIT_BEHAVIOR_NAMES = (
  "theta1",
  "theta2",
  "theta3",
  "frequency",
  "swing_height",
  "body_height",
)
GAIT_COMMAND_OFFSET = (0.0, 0.0, 0.0, 2.5, 0.12, 0.32)
GAIT_COMMAND_SCALE = (1.0, 1.0, 1.0, 1.0 / 1.5, 1.0 / 0.08, 1.0 / 0.04)
"""The policy sees ``(behavior - offset) * scale`` per dimension, which puts each
trained range near [-1, 1]. Normalising here rather than through a YAML scale
keeps the per-dimension constants in one place on both sides."""

GAIT_STAND_THRESHOLD = 0.06
"""Below this twist-command norm the clock stands still. Same norm and threshold
as the training gait rewards' moving gate and ``stand_still_joint_deviation``.
A policy trained with the frozen clock exports it as ``gait_stand_threshold``;
one trained without (WTW v1-v6) does not, and its clock always runs."""

GAIT_DUTY_DEFAULT = 0.5
"""Stance share of each foot's cycle. A policy trained with another exports it as
``gait_duty``; one that does not (WTW v1-v7) trained at this default."""

GAITS: dict[str, tuple[float, float, float]] = {
  "trot": (0.5, 0.0, 0.0),
  "pronk": (0.0, 0.0, 0.0),
  "bound": (0.0, 0.5, 0.0),
  "pace": (0.0, 0.0, 0.5),
}


def gait_foot_phases(phase: float, theta: tuple[float, float, float]) -> np.ndarray:
  """Per-foot timing in [0, 1), feet in ``GAIT_FOOT_ORDER``.

  go1_gym's mapping, not the one printed in the Walk These Ways paper's body
  text: that one makes "bound" (0, 0.5, 0) pair the diagonal feet, which is a
  trot, and "pace" pair the front feet, which is a bound.
  """
  t1, t2, t3 = theta
  offsets = np.array([t1 + t2 + t3, t2, t3, t1], dtype=np.float64)
  return np.mod(phase + offsets, 1.0)


def gait_duty_remap(foot_phases: np.ndarray, duty: float) -> np.ndarray:
  """Stretch stance to ``duty`` of the cycle (go1_gym's ``durations``).

  The contact schedule, swing profile and clock all treat [0, 0.5) as stance. This
  maps a foot's timing so stance takes ``duty`` of the cycle instead: [0, duty)
  onto [0, 0.5) and [duty, 1) onto [0.5, 1). ``duty = 0.5`` is the identity.
  """
  if not 0.0 < duty < 1.0:
    raise ValueError(f"gait duty must be in (0, 1), got {duty}")
  p = np.asarray(foot_phases, dtype=np.float64)
  return np.where(p < duty, p * (0.5 / duty), 0.5 + (p - duty) * (0.5 / (1.0 - duty)))


def _normal_cdf(x: float, sigma: float) -> float:
  return 0.5 * (1.0 + math.erf(x / (sigma * math.sqrt(2.0))))


def gait_desired_contact(
  foot_phases: np.ndarray, kappa: float = GAIT_KAPPA
) -> np.ndarray:
  """Smoothed stance indicator per foot: stance is the first half of the cycle."""
  out = np.empty(len(foot_phases), dtype=np.float64)
  for i, p in enumerate(foot_phases):
    p = float(p)
    out[i] = _normal_cdf(p, kappa) * (1.0 - _normal_cdf(p - 0.5, kappa)) + _normal_cdf(
      p - 1.0, kappa
    ) * (1.0 - _normal_cdf(p - 1.5, kappa))
  return out


def gait_clock_observation(foot_phases: np.ndarray) -> np.ndarray:
  """sin and cos of each foot's phase: sin alone reads the same at t and 0.5 - t."""
  angle = 2.0 * math.pi * np.asarray(foot_phases, dtype=np.float64)
  return np.concatenate([np.sin(angle), np.cos(angle)]).astype(np.float32)


def gait_command_observation(behavior: np.ndarray) -> np.ndarray:
  """The normalised behavior vector the policy observes."""
  b = np.asarray(behavior, dtype=np.float64)
  return ((b - np.array(GAIT_COMMAND_OFFSET)) * np.array(GAIT_COMMAND_SCALE)).astype(
    np.float32
  )


@dataclass
class GaitClock:
  """Native-side phase clock, advanced once per control step.

  Use: build the observation from the current phase, run the policy, step the
  physics, then ``advance(control_dt)`` -- the order the training environment
  produces (rewards, then the command update, then observations).
  """

  behavior: np.ndarray
  phase: float = 0.0
  stand_threshold: float | None = None
  """Freeze the clock while the twist command is below this; None never freezes.
  Set it from the policy with ``gait_stand_threshold(metadata)``."""
  duty: float = GAIT_DUTY_DEFAULT
  """Stance share of the cycle; set it from the policy with ``gait_duty(metadata)``."""

  def __post_init__(self) -> None:
    self.behavior = np.asarray(self.behavior, dtype=np.float64).reshape(-1)
    if self.behavior.shape != (len(GAIT_BEHAVIOR_NAMES),):
      raise ValueError(
        f"gait behavior needs {len(GAIT_BEHAVIOR_NAMES)} values "
        f"{GAIT_BEHAVIOR_NAMES}, got {self.behavior.shape}"
      )

  @property
  def theta(self) -> tuple[float, float, float]:
    return float(self.behavior[0]), float(self.behavior[1]), float(self.behavior[2])

  @property
  def frequency(self) -> float:
    return float(self.behavior[3])

  def foot_phases(self) -> np.ndarray:
    return gait_duty_remap(gait_foot_phases(self.phase, self.theta), self.duty)

  def command_observation(self) -> np.ndarray:
    return gait_command_observation(self.behavior)

  def clock_observation(self) -> np.ndarray:
    return gait_clock_observation(self.foot_phases())

  def advance(self, dt: float, command: np.ndarray | None = None) -> None:
    """Advance by one control step; ``command`` is the twist the policy just saw.

    A standing command freezes the clock where it is, so a standing robot sees
    a constant gait observation instead of one cycling at the step frequency,
    which the policy otherwise follows with joint jitter at that frequency.
    """
    if self.stand_threshold is not None and command is not None:
      if float(np.linalg.norm(np.asarray(command, dtype=np.float64)[:3])) < (
        self.stand_threshold
      ):
        return
    self.phase = float(math.fmod(self.phase + self.frequency * dt, 1.0))


def gait_duty(metadata: dict[str, str]) -> float:
  """The policy's stance duty, or the 0.5 every policy before WTW v8 trained at."""
  raw = metadata.get("gait_duty")
  return float(raw) if raw else GAIT_DUTY_DEFAULT


def gait_stand_threshold(metadata: dict[str, str]) -> float | None:
  """The policy's stand-freeze threshold, or None if it trained without one."""
  raw = metadata.get("gait_stand_threshold")
  return float(raw) if raw else None


def gait_behavior(config: SimConfig, terrain: str | None = None) -> np.ndarray:
  """The behavior vector the YAML's ``gait`` block assigns to ``terrain``.

  ``gait.profiles`` maps terrain names to profiles, with ``default`` used for
  any terrain not named. A profile gives ``gait`` (a name from ``GAITS``) or an
  explicit ``theta`` triple, plus ``frequency``, ``swing_height`` and
  ``body_height``::

    gait:
      profiles:
        default: {gait: trot, frequency: 3.0, swing_height: 0.12, body_height: 0.32}
        flat: {gait: trot, frequency: 2.5, swing_height: 0.06, body_height: 0.32}
  """
  if config.gait is None:
    raise ValueError("this policy is gait-commanded; the config needs a gait block")
  profiles = config.gait.get("profiles") or {}
  profile = profiles.get(terrain) if terrain is not None else None
  if profile is None:
    profile = profiles.get("default")
  if profile is None:
    raise ValueError(f"gait.profiles has neither {terrain!r} nor 'default'")
  if ("gait" in profile) == ("theta" in profile):
    raise ValueError("a gait profile needs exactly one of 'gait' and 'theta'")
  if "gait" in profile:
    if profile["gait"] not in GAITS:
      raise ValueError(f"unknown gait {profile['gait']!r}; have {sorted(GAITS)}")
    theta = GAITS[profile["gait"]]
  else:
    theta = tuple(float(v) for v in profile["theta"])
    if len(theta) != 3:
      raise ValueError("gait theta needs three values")
  return np.array(
    [
      *theta,
      float(profile["frequency"]),
      float(profile["swing_height"]),
      float(profile["body_height"]),
    ],
    dtype=np.float64,
  )


def validate_gait_contract(policy: OnnxPolicy, config: SimConfig) -> None:
  """Reject a gait policy whose clock definition is not this harness's.

  A different foot order or phase mapping still produces a valid-looking
  observation, so the policy would walk some other gait with nothing raising.
  """
  if config.gait is None:
    raise ValueError("this policy is gait-commanded; the config needs a gait block")
  expected = {
    "gait_foot_order": ",".join(GAIT_FOOT_ORDER),
    "gait_kappa": repr(GAIT_KAPPA),
    "gait_phase_formula": GAIT_PHASE_FORMULA,
    "gait_behavior_names": ",".join(GAIT_BEHAVIOR_NAMES),
  }
  for name, value in expected.items():
    actual = policy.metadata.get(name)
    if actual != value:
      raise ValueError(f"policy metadata {name!r} is {actual!r}; harness has {value!r}")
  declared = config.gait.get("phase_formula")
  if declared is not None and declared != GAIT_PHASE_FORMULA:
    raise ValueError(
      f"config gait.phase_formula {declared!r} is not {GAIT_PHASE_FORMULA!r}"
    )


def _raw_observation_terms(
  qpos,
  qvel,
  robot: RobotMap,
  lin_vel_b,
  ang_vel_b,
  gravity_b,
  cmd_vel,
  cmd_height,
  height_scan,
  action,
  *,
  gait_command: np.ndarray | None = None,
  gait_clock: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
  """Every observation term this harness can produce, unscaled, by mjlab name.

  ``actions`` and the ``actions_leg`` / ``actions_wheel`` pair are the same
  vector cut two ways; which one a policy wants comes from its metadata. The
  gait terms are present only when given, so a gait policy driven without a
  clock fails on the missing name instead of reading zeros.
  """
  n_legs = len(robot.leg_joint_idx)
  gait_terms = {}
  if gait_command is not None:
    gait_terms["gait_command"] = gait_command
  if gait_clock is not None:
    gait_terms["gait_clock"] = gait_clock
  return {
    **gait_terms,
    "base_lin_vel": lin_vel_b,
    "base_ang_vel": ang_vel_b,
    "projected_gravity": gravity_b,
    "command": cmd_vel,
    "velocity_commands": cmd_vel,
    "height_commands": cmd_height,
    "height_scan": height_scan,
    "joint_pos": qpos[robot.leg_joint_idx] - robot.default_angles[robot.leg_joint_idx],
    "joint_vel": qvel,
    "actions": action,
    "actions_leg": action[:n_legs],
    "actions_wheel": action[n_legs:],
  }


# The SimConfig field holding each term's observation scale, or None for the
# unscaled terms. Kept in YAML so policies exported before
# ``observation_terms_scale`` was added remain deployable.
_TERM_SCALE_FIELD: dict[str, str | None] = {
  "base_lin_vel": "lin_vel_scale",
  "base_ang_vel": "ang_vel_scale",
  "projected_gravity": None,
  "command": "cmd_scale",
  "velocity_commands": "cmd_scale",
  "height_commands": "height_scale",
  "height_scan": "height_scan_scale",
  "joint_pos": "dof_pos_scale",
  "joint_vel": "dof_vel_scale",
  "actions": None,
  "actions_leg": None,
  "actions_wheel": None,
  # Normalised inside the term on both sides; see gait_command_observation.
  "gait_command": None,
  "gait_clock": None,
}

GAIT_TERM_NAMES = ("gait_command", "gait_clock")


@dataclass
class ObsLayout:
  """Observation terms in the order the policy expects, from its ONNX metadata.

  The order is the policy's, not the harness's. mjlab flattens history per term
  and then concatenates terms, so where the term boundaries fall decides where
  every past frame lands. The CTBC config splits the last action into
  ``actions_leg`` (6) and ``actions_wheel`` (2); every other Pineapple config
  keeps a single 8-wide ``actions``. Both come to the same total width, so a
  hardcoded order scrambles the action history with nothing raising.
  """

  names: tuple[str, ...]
  scales: tuple[np.ndarray | float, ...]
  sizes: tuple[int, ...]
  history_length: int

  @property
  def one_step_size(self) -> int:
    return sum(self.sizes)

  @property
  def uses_gait(self) -> bool:
    return any(name in GAIT_TERM_NAMES for name in self.names)

  @classmethod
  def build(cls, policy: OnnxPolicy, config: SimConfig, robot: RobotMap) -> "ObsLayout":
    names_csv = policy.metadata.get("observation_names")
    if not names_csv:
      raise ValueError(
        f"{policy.path} carries no 'observation_names' metadata, so the term "
        "order cannot be recovered. Re-export it with a current mjlab."
      )
    names = tuple(n for n in names_csv.split(",") if n)
    unknown = [n for n in names if n not in _TERM_SCALE_FIELD]
    if unknown:
      raise ValueError(
        f"policy observation terms {unknown} are not built by this harness; "
        f"it knows {sorted(_TERM_SCALE_FIELD)}"
      )

    zeros = np.zeros(robot.num_joints, dtype=np.float32)
    probe = _raw_observation_terms(
      zeros,
      zeros,
      robot,
      np.zeros(3, dtype=np.float32),
      np.zeros(3, dtype=np.float32),
      np.zeros(3, dtype=np.float32),
      np.zeros(3, dtype=np.float32),
      np.zeros(1, dtype=np.float32),
      read_height_scan_probe(config.terrain_scan),
      np.zeros(robot.num_actions, dtype=np.float32),
      gait_command=np.zeros(len(GAIT_BEHAVIOR_NAMES), dtype=np.float32),
      gait_clock=np.zeros(2 * len(GAIT_FOOT_ORDER), dtype=np.float32),
    )
    sizes = tuple(int(probe[n].size) for n in names)
    scales = tuple(
      1.0 if (f := _TERM_SCALE_FIELD[n]) is None else getattr(config, f) for n in names
    )
    history_csv = policy.metadata.get("observation_terms_history_length")
    actor_history_csv = policy.metadata.get("actor_history_length")
    actor_history_length = (
      _parse_metadata_int(actor_history_csv, field_name="actor_history_length")
      if actor_history_csv
      else None
    )
    history_length = config.obs_buffer_size
    if history_csv:
      term_history = _parse_csv_ints(
        history_csv, field_name="observation_terms_history_length"
      )
      if len(term_history) != len(names):
        raise ValueError(
          "observation_terms_history_length has "
          f"{len(term_history)} entries for {len(names)} observation terms"
        )
      if len(set(term_history)) != 1:
        raise ValueError(
          f"sim2sim requires one shared observation history length, got {term_history}"
        )
      history_length = term_history[0]
      if history_length < 1:
        raise ValueError("observation history length must be positive")
    elif actor_history_length is not None:
      history_length = actor_history_length
    if actor_history_length is not None and actor_history_length != history_length:
      raise ValueError(
        "actor_history_length metadata disagrees with per-term history: "
        f"{actor_history_length} != {history_length}"
      )
    if history_length < 1:
      raise ValueError("observation history length must be positive")
    layout = cls(names, scales, sizes, history_length)

    width = layout.one_step_size * layout.history_length
    if width != policy.input_dim:
      widths = ", ".join(f"{n}={s}" for n, s in zip(names, sizes, strict=True))
      raise ValueError(
        f"assembled observation is {width} wide "
        f"({layout.one_step_size} x {layout.history_length} frames) but "
        f"{policy.path} wants {policy.input_dim}. Terms: {widths}."
      )
    return layout

  def terms(
    self,
    qpos,
    qvel,
    robot: RobotMap,
    lin_vel_b,
    ang_vel_b,
    gravity_b,
    cmd_vel,
    cmd_height,
    height_scan,
    action,
    *,
    gait_clock: GaitClock | None = None,
  ) -> list[np.ndarray]:
    """Scaled per-step observation terms, in policy order.

    ``gait_clock`` is required exactly when the policy observes the gait.
    """
    if self.uses_gait and gait_clock is None:
      raise ValueError(
        "this policy observes the Walk These Ways gait command; pass a GaitClock"
      )
    raw = _raw_observation_terms(
      qpos,
      qvel,
      robot,
      lin_vel_b,
      ang_vel_b,
      gravity_b,
      cmd_vel,
      cmd_height,
      height_scan,
      action,
      gait_command=None if gait_clock is None else gait_clock.command_observation(),
      gait_clock=None if gait_clock is None else gait_clock.clock_observation(),
    )
    return [
      (raw[name] * scale).astype(np.float32)
      for name, scale in zip(self.names, self.scales, strict=True)
    ]


def validate_policy_contract(
  policy: OnnxPolicy,
  config: SimConfig,
  robot: RobotMap,
  layout: ObsLayout,
) -> None:
  """Validate an optional task-specific ONNX deployment contract.

  Legacy YAMLs omit ``policy_contract`` and retain their existing fallback
  behavior. New adaptation policies use a strict contract so ``--latest`` cannot
  silently load a graph with the same 270x12 shape but a different encoder.
  """
  if layout.uses_gait:
    validate_gait_contract(policy, config)
  contract = config.policy_contract
  if contract is None:
    return

  scalar_expectations = {
    "input_dim": policy.input_dim,
    "output_dim": policy.output_dim,
    "history_length": layout.history_length,
  }
  for name, actual in scalar_expectations.items():
    expected = contract.get(name)
    if expected is not None and int(expected) != actual:
      raise ValueError(f"Policy contract requires {name}={int(expected)}, got {actual}")

  metadata_input_dim = policy.metadata.get("actor_observation_dim")
  if metadata_input_dim is not None:
    declared_input_dim = _parse_metadata_int(
      metadata_input_dim, field_name="actor_observation_dim"
    )
    if declared_input_dim != policy.input_dim:
      raise ValueError(
        "actor_observation_dim metadata disagrees with the ONNX input: "
        f"{declared_input_dim} != {policy.input_dim}"
      )

  required_metadata = tuple(contract.get("required_metadata", ()))
  missing = [name for name in required_metadata if name not in policy.metadata]
  if missing:
    raise ValueError(
      f"Policy is missing required ONNX metadata {missing}; re-export it with "
      "the task's current runner"
    )

  for name, expected in contract.get("metadata", {}).items():
    actual = policy.metadata.get(name)
    if actual != str(expected):
      raise ValueError(
        f"Policy metadata {name!r} must be {str(expected)!r}, got {actual!r}"
      )

  expected_clip = contract.get("action_clip")
  if expected_clip is not None and (
    robot.action_clip is None or not np.isclose(robot.action_clip, float(expected_clip))
  ):
    raise ValueError(
      f"Policy contract requires action_clip={float(expected_clip)}, "
      f"got {robot.action_clip}"
    )

  expected_scale = contract.get("position_action_scale")
  if expected_scale is not None:
    scale = np.asarray(expected_scale, dtype=np.float32).reshape(-1)
    if scale.size == 1:
      scale = np.full(robot.leg_joint_idx.size, scale.item(), dtype=np.float32)
    if scale.shape != robot.leg_action_scale.shape or not np.allclose(
      robot.leg_action_scale, scale
    ):
      raise ValueError(
        "Policy contract position_action_scale does not match ONNX metadata: "
        f"expected {scale.tolist()}, got {robot.leg_action_scale.tolist()}"
      )


def update_observation_history(obs_history_buffer, obs_list, buffer_size: int):
  """Roll the per-term history buffer and flatten it the way mjlab does.

  mjlab flattens each term's history with ``reshape(num_envs, -1)``, i.e.
  ``[step0_dims, step1_dims, ...]`` per term, then concatenates terms. The
  ``(buffer_size, one_step)`` buffer split column-wise and flattened row-major
  reproduces exactly that layout.

  Pass ``None`` on the first call, with ``buffer_size`` frames: mjlab's
  ``CircularBuffer`` backfills the whole history with the first frame after a
  reset, so the policy never sees a zero-padded past. Starting from zeros
  instead feeds it an impossible state -- gravity (0, 0, 0), no joint deviation
  -- for the first ``buffer_size`` steps.
  """
  current_obs = np.concatenate(obs_list).astype(np.float32)
  if obs_history_buffer is None:
    obs_history_buffer = np.tile(current_obs, (buffer_size, 1))
  else:
    obs_history_buffer = np.roll(obs_history_buffer, shift=-1, axis=0)
    obs_history_buffer[-1] = current_obs

  split_points = np.cumsum([obs.size for obs in obs_list])[:-1]
  feature_groups = np.split(obs_history_buffer, split_points, axis=1)
  obs_vector = np.concatenate([group.flatten() for group in feature_groups])
  return obs_history_buffer, np.clip(obs_vector, -100.0, 100.0)


def apply_policy_action(action, target_dof_pos, target_dof_vel, robot: RobotMap):
  """Map policy actions (legs then wheels) onto MuJoCo joint targets."""
  n_legs = len(robot.leg_joint_idx)
  for i, jidx in enumerate(robot.leg_joint_idx):
    target_dof_pos[jidx] = (
      robot.default_angles[jidx] + action[i] * robot.leg_action_scale[i]
    )
  for j, jidx in enumerate(robot.wheel_joint_idx):
    # Clipped like the training JointVelocityActionCfg, which the ONNX omits.
    target_dof_vel[jidx] = np.clip(
      action[n_legs + j] * robot.wheel_action_scale,
      -robot.wheel_vel_limit,
      robot.wheel_vel_limit,
    )


def clip_policy_action(action: np.ndarray, robot: RobotMap) -> np.ndarray:
  """Apply the raw-action limit used by training before history and control."""
  action = np.asarray(action, dtype=np.float32)
  if robot.action_clip is None:
    return action
  return np.clip(action, -robot.action_clip, robot.action_clip)


def configure_model(model: mujoco.MjModel, config: SimConfig) -> None:
  """Apply the MuJoCo options used by the corresponding mjlab environment."""
  integrators = {
    "euler": mujoco.mjtIntegrator.mjINT_EULER,
    "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
  }
  cones = {
    "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL,
    "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC,
  }
  model.opt.timestep = config.simulation_dt
  model.opt.integrator = integrators[config.integrator]
  model.opt.iterations = config.solver_iterations
  model.opt.ls_iterations = config.ls_iterations
  model.opt.ccd_iterations = config.ccd_iterations
  model.opt.impratio = config.impratio
  model.opt.cone = cones[config.cone]
  apply_contact_overrides(model, config.contact_overrides)


def apply_contact_overrides(
  model: mujoco.MjModel, overrides: list[dict] | None
) -> None:
  """Reapply the training ``CollisionCfg`` to geoms matched by regex.

  mjlab rewrites contact parameters on the compiled model, so a scene that only
  includes the raw articulation XML runs a *different* contact model than the
  policy was trained against -- different ``condim``, ``priority`` and friction.
  Without ``priority`` in particular, MuJoCo falls back to combining the two
  geoms' friction elementwise-max, so a foot coefficient below the floor's is
  silently discarded.
  """
  if not overrides:
    return
  for override in overrides:
    pattern = re.compile(override["geom_names_expr"])
    matched = 0
    for i in range(model.ngeom):
      name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
      if not pattern.match(name):
        continue
      matched += 1
      if "condim" in override:
        model.geom_condim[i] = int(override["condim"])
      if "priority" in override:
        model.geom_priority[i] = int(override["priority"])
      if "friction" in override:
        model.geom_friction[i] = np.asarray(override["friction"], dtype=np.float64)
      if "solref" in override:
        model.geom_solref[i] = np.asarray(override["solref"], dtype=np.float64)
      if "contype" in override:
        model.geom_contype[i] = int(override["contype"])
      if "conaffinity" in override:
        model.geom_conaffinity[i] = int(override["conaffinity"])
    if matched == 0:
      raise SystemExit(
        f"contact_overrides pattern {override['geom_names_expr']!r} matched no geom"
      )


def apply_control(
  config: SimConfig,
  data: mujoco.MjData,
  robot: RobotMap,
  target_dof_pos: np.ndarray,
  target_dof_vel: np.ndarray,
  qpos: np.ndarray,
  qvel: np.ndarray,
) -> np.ndarray:
  """Write one physics-step control and return the requested joint effort."""
  if config.actuator_mode == "builtin_position":
    data.ctrl[:] = target_dof_pos
    return np.asarray(data.actuator_force, dtype=np.float32).copy()
  tau = pd_control(
    target_dof_pos,
    qpos,
    robot.kps,
    target_dof_vel,
    qvel,
    robot.kds,
  )
  data.ctrl[:] = tau
  return tau
