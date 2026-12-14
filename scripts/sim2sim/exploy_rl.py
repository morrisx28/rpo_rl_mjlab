"""Sim-to-sim playback of an exploy-exported policy in vanilla MuJoCo.

``scripts/sim2real/exploy_export.py`` traces the whole mjlab control step into
one ONNX graph: observation terms and their history, normalization, the actor,
and action processing. Its inputs are raw robot state (joint positions and
velocities, base orientation, the IMU gyro, the twist command). Its outputs are
joint targets, and its metadata carries the PD gains, joint order and control
rates. State carried between steps (last actions, observation history) is a
``memory.<name>.in`` / ``memory.<name>.out`` pair. The runtime copies each
output back to its input after every inference.

This script is that runtime for the scenes of :mod:`mujoco_rl`. It fills the
inputs from ``MjData``, carries the memory and applies the PD law. It builds no
observations and reads no action scale, default pose or history length. The
C++ runtime on the robot (pineapple_exploy, branch ``rpo``) does the same.

``--reference`` also runs the mjlab ONNX of the same checkpoint through
mujoco_rl's hand-written observation pipeline, on the same states. The script
then reports how far the two disagree in observation, action and joint target.
After each step the reference takes exploy's last action, so every step is
compared from the same starting point. Otherwise a 1e-6 rounding gap compounds
through the last-action feedback into an unrelated trajectory.

    uv run scripts/sim2sim/exploy_rl.py --robot rpo-csl-amp \\
      --policy policy.onnx --reference latest --command 0.5,0,0 --headless
"""

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort
import yaml
from headless_teleop import HeadlessTeleop
from mujoco_rl import (
  CONFIG_DIR,
  ROBOT_CONFIG,
  ObsLayout,
  OnnxPolicy,
  RobotMap,
  SimConfig,
  _parse_csv_floats,
  apply_policy_action,
  build_model,
  clip_policy_action,
  find_latest_policy,
  make_teleop,
  policy_command,
  projected_gravity_b,
  read_height_scan,
  read_sensors,
  update_observation_history,
)

_DTYPES = {
  "tensor(float)": np.float32,
  "tensor(double)": np.float64,
  "tensor(int64)": np.int64,
  "tensor(int32)": np.int32,
  "tensor(bool)": np.bool_,
}
# RPO training terminates once the base tilts past 60 degrees.
_UPRIGHT_Z = float(np.cos(np.radians(60.0)))


def _json(value: str) -> Any:
  try:
    return json.loads(value)
  except json.JSONDecodeError:
    return value


class ExployPolicy:
  """An exploy ONNX graph plus the memory it carries between inferences."""

  def __init__(self, path: str):
    self.path = path
    self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    meta = self.session.get_modelmeta().custom_metadata_map
    self.metadata: dict[str, Any] = {k: _json(v) for k, v in meta.items()}
    self.inputs = {
      i.name: (tuple(i.shape), _DTYPES[i.type]) for i in self.session.get_inputs()
    }
    self.output_names = [o.name for o in self.session.get_outputs()]
    self.memory = [
      name.removesuffix(".in")
      for name in self.inputs
      if name.startswith("memory.") and name.endswith(".in")
    ]
    unpaired = [m for m in self.memory if f"{m}.out" not in self.output_names]
    if unpaired:
      raise ValueError(f"{path}: memory inputs without an output: {unpaired}")
    self.state_inputs = [n for n in self.inputs if not n.startswith("memory.")]
    self.sim_dt = float(self.metadata["sim_dt"])
    self.decimation = int(self.metadata["decimation"])
    self.joint_names: list[str] = list(self.metadata["obj.robot.joints"]["joint_names"])
    # Every action term writes the entity's full target arrays, so the groups
    # are identical and any one of them drives every joint.
    groups = sorted(k for k in self.metadata if k.startswith("output.joint_targets."))
    if not groups:
      raise ValueError(f"{path} has no joint target outputs; is it an exploy export?")
    self.target_group = groups[0]
    targets = self.metadata[self.target_group]
    if list(targets["names"]) != self.joint_names:
      raise ValueError("joint target order differs from obj.robot.joints")
    self.stiffness = np.array(targets["stiffness"], dtype=np.float32)
    self.damping = np.array(targets["damping"], dtype=np.float32)
    self.memory_state: dict[str, np.ndarray] = {}
    self.reset()

  def reset(self) -> None:
    """Start every memory at its reset value: zero unless the export says so."""
    for name in self.memory:
      shape, dtype = self.inputs[f"{name}.in"]
      value = np.zeros(shape, dtype=dtype)
      meta = self.metadata.get(name)
      if isinstance(meta, dict) and "reset_value" in meta:
        value[...] = np.asarray(meta["reset_value"], dtype=dtype).reshape(shape)
      self.memory_state[name] = value

  def __call__(self, state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    feeds = {}
    for name in self.state_inputs:
      shape, dtype = self.inputs[name]
      feeds[name] = np.asarray(state[name], dtype=dtype).reshape(shape)
    for name, value in self.memory_state.items():
      feeds[f"{name}.in"] = value
    values = cast(list[np.ndarray], self.session.run(self.output_names, feeds))
    results = dict(zip(self.output_names, values, strict=True))
    for name in self.memory:
      self.memory_state[name] = results[f"{name}.out"]
    return {k: v[0] if v.ndim else v for k, v in results.items()}

  def targets(self, outputs: dict[str, np.ndarray]) -> tuple[np.ndarray, ...]:
    """Position, velocity and effort targets in ``joint_names`` order."""
    group = self.target_group
    return tuple(outputs[f"{group}.{k}"] for k in ("pos", "vel", "effort"))


@dataclass
class Command:
  twist: np.ndarray
  height: float = 0.0


_COMMANDS: dict[str, Callable[[Command], np.ndarray]] = {
  "se2_velocity.twist": lambda c: c.twist,
  "base_height": lambda c: np.array([c.height], dtype=np.float32),
  # pineapple_exploy's exporter names scalar commands as the exploy C++
  # runtime expects them.
  "float.base_height": lambda c: np.array([c.height], dtype=np.float32),
}


def body_velocity_b(
  model: mujoco.MjModel, data: mujoco.MjData, body: int
) -> tuple[np.ndarray, np.ndarray]:
  """Angular and COM linear velocity in the body's link frame, as mjlab's
  ``root_com_{ang,lin}_vel_b``."""
  vel = np.zeros(6)
  mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, vel, 0)
  rot = data.xmat[body].reshape(3, 3)
  return rot.T @ vel[:3], rot.T @ vel[3:]


class MujocoInputs:
  """Fill exploy's raw state inputs from ``MjData``.

  Names follow exploy: ``cmd.<term>``, ``obj.<entity>.<body>.<quantity>``,
  ``obj.<entity>.joints.{pos,vel}`` and ``sensor.{imu,builtin}.<name>``.
  Builtin sensors are looked up by their mjlab name with and without the entity
  prefix (``robot_imu_ang_vel`` or ``imu_ang_vel``); the sim2sim scene names
  the gyro ``imu_gyro``, which RPO's ``imu_ang_vel`` falls back to.
  """

  def __init__(self, model: mujoco.MjModel, policy: ExployPolicy):
    self.model = model
    self.joint_names = policy.joint_names
    self.getters = {}
    missing = []
    for name in policy.state_inputs:
      try:
        self.getters[name] = self._getter(name)
      except KeyError as e:
        missing.append(f"{name}: {e.args[0]}")
    if missing:
      raise ValueError("no MuJoCo source for exploy inputs:\n  " + "\n  ".join(missing))

  def __call__(self, data: mujoco.MjData, command: Command) -> dict[str, np.ndarray]:
    return {name: get(data, command) for name, get in self.getters.items()}

  def _id(self, obj: mujoco.mjtObj, entity: str, name: str) -> int:
    for candidate in (name, f"{entity}/{name}"):
      index = mujoco.mj_name2id(self.model, obj, candidate)
      if index >= 0:
        return index
    raise KeyError(f"the scene has no {obj.name[6:].lower()} named {name!r}")

  def _getter(self, name: str):
    kind, _, rest = name.partition(".")
    if kind == "cmd":
      if rest not in _COMMANDS:
        raise KeyError(f"unknown command; this runner knows {sorted(_COMMANDS)}")
      command = _COMMANDS[rest]
      return lambda data, cmd: command(cmd)
    if kind == "obj":
      return self._entity_getter(*rest.split(".", 2))
    if kind == "sensor":
      sensor_kind, sensor, *fields = rest.split(".")
      if sensor_kind in ("imu", "builtin"):
        return self._builtin_sensor_getter(sensor)
      raise KeyError(f"{sensor_kind} sensor field {fields} is not supported")
    raise KeyError("unknown input kind")

  def _entity_getter(self, entity: str, part: str, quantity: str):
    model = self.model
    if part == "joints":
      ids = [self._id(mujoco.mjtObj.mjOBJ_JOINT, entity, n) for n in self.joint_names]
      if quantity == "pos":
        adr = model.jnt_qposadr[ids]
        return lambda data, cmd: data.qpos[adr]
      adr = model.jnt_dofadr[ids]
      return lambda data, cmd: data.qvel[adr]
    body = self._id(mujoco.mjtObj.mjOBJ_BODY, entity, part)
    if quantity == "w_Q_b":
      return lambda data, cmd: data.xquat[body]
    if quantity == "pos_b_rt_w_in_w":
      return lambda data, cmd: data.xpos[body]
    if quantity == "ang_vel_b_rt_w_in_b":
      return lambda data, cmd: body_velocity_b(model, data, body)[0]
    if quantity == "lin_vel_b_rt_w_in_b":
      return lambda data, cmd: body_velocity_b(model, data, body)[1]
    raise KeyError(f"unknown body quantity {quantity!r}")

  def _builtin_sensor_getter(self, sensor: str):
    entity, _, short = sensor.partition("_")
    candidates = [sensor, short, f"{entity}/{short}"]
    if short.endswith("_ang_vel"):
      # The sim2sim scene names the gyro ``imu_gyro``.
      candidates.append(short.removesuffix("_ang_vel") + "_gyro")
    for candidate in candidates:
      index = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, candidate)
      if index >= 0:
        adr = self.model.sensor_adr[index]
        dim = self.model.sensor_dim[index]
        return lambda data, cmd: data.sensordata[adr : adr + dim]
    raise KeyError(f"the scene has no sensor named any of {candidates}")


class JointTargetController:
  """exploy's joint-target law on the scene's actuators.

  Motors get ``kp (q* - q) + kd (qd* - qd) + tau*`` with the policy's training
  gains. Position servos get ``q*`` and keep their MJCF gains.
  """

  def __init__(self, model: mujoco.MjModel, policy: ExployPolicy):
    self.policy = policy
    index = {name: i for i, name in enumerate(policy.joint_names)}
    joint_ids = [model.joint(n).id for n in policy.joint_names]
    self.qpos_adr = model.jnt_qposadr[joint_ids]
    self.dof_adr = model.jnt_dofadr[joint_ids]
    self.motor_act, self.motor_idx, self.servo_act, self.servo_idx = [], [], [], []
    for act in range(model.nu):
      joint = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[act, 0]
      )
      if joint not in index:
        raise ValueError(
          f"actuator {model.actuator(act).name} drives {joint}, which the "
          "policy does not control"
        )
      if model.actuator_biastype[act] == mujoco.mjtBias.mjBIAS_AFFINE:
        self.servo_act.append(act)
        self.servo_idx.append(index[joint])
      else:
        self.motor_act.append(act)
        self.motor_idx.append(index[joint])

  def apply(self, data: mujoco.MjData, targets: tuple[np.ndarray, ...]) -> None:
    pos, vel, effort = targets
    q = data.qpos[self.qpos_adr]
    qd = data.qvel[self.dof_adr]
    # The scene's motor ctrlrange applies the training effort limits.
    tau = self.policy.stiffness * (pos - q) + self.policy.damping * (vel - qd) + effort
    data.ctrl[self.motor_act] = tau[self.motor_idx]
    data.ctrl[self.servo_act] = pos[self.servo_idx]


##
# Reference: the mjlab ONNX through mujoco_rl's observation pipeline.
##


@dataclass
class ReferenceStep:
  obs: np.ndarray
  action: np.ndarray
  joint_names: list[str]
  pos: np.ndarray  # Position targets of position-controlled joints.
  pos_mask: np.ndarray
  vel: np.ndarray


class VelocityReference:
  def __init__(self, path: str, config: SimConfig, model: mujoco.MjModel):
    self.policy = OnnxPolicy(path)
    self.config = config
    self.model = model
    self.robot = RobotMap.build(
      model=model,
      metadata=self.policy.metadata,
      kps=config.kps,
      kds=config.kds,
      wheel_action_scale=config.vel_action_scale,
      wheel_vel_limit=config.wheel_vel_limit,
      position_action_scale=config.position_action_scale,
      action_clip=config.action_clip,
    )
    self.layout = ObsLayout.build(self.policy, config, self.robot)
    self.reset()

  def reset(self) -> None:
    self.history = None
    self.action = np.zeros(self.robot.num_actions, dtype=np.float32)

  def step(self, data: mujoco.MjData, command: Command) -> ReferenceStep:
    robot = self.robot
    qpos, qvel, quat, ang_vel_b, lin_vel_b = read_sensors(self.model, data, robot)
    terms = self.layout.terms(
      qpos,
      qvel,
      robot,
      lin_vel_b,
      ang_vel_b,
      projected_gravity_b(quat),
      command.twist,
      np.array([command.height], dtype=np.float32),
      read_height_scan(self.model, data, self.config.terrain_scan),
      self.action,
    )
    self.history, obs = update_observation_history(
      self.history, terms, self.config.obs_buffer_size
    )
    raw = self.policy(obs)
    self.action = clip_policy_action(raw, robot)
    pos = robot.default_angles.copy()
    vel = np.zeros(robot.num_joints, dtype=np.float32)
    apply_policy_action(self.action, pos, vel, robot)
    return ReferenceStep(obs, raw, robot.joint_names, pos, robot.kps > 0, vel)

  def sync(self, policy: ExployPolicy, out: dict[str, np.ndarray]) -> None:
    self.action = clip_policy_action(out["actions"], self.robot)


@dataclass
class Agreement:
  """Largest exploy-vs-reference gaps, and the first step that exceeded ``tol``."""

  tol: float = 1e-4
  steps: int = 0
  obs: float = 0.0
  action: float = 0.0
  pos: float = 0.0
  vel: float = 0.0
  first_divergence: str | None = None

  def update(self, policy: ExployPolicy, out: dict, ref: ReferenceStep) -> None:
    index = [policy.joint_names.index(n) for n in ref.joint_names]
    pos, vel, _ = policy.targets(out)
    gaps = {
      "obs": np.abs(out["obs"] - ref.obs),
      "action": np.abs(out["actions"] - ref.action),
      "pos": np.abs(pos[index] - ref.pos)[ref.pos_mask],
      "vel": np.abs(vel[index] - ref.vel),
    }
    for key, gap in gaps.items():
      worst = float(gap.max(initial=0.0))
      setattr(self, key, max(getattr(self, key), worst))
      if worst > self.tol and self.first_divergence is None:
        self.first_divergence = (
          f"policy step {self.steps}: {key}[{int(gap.argmax())}] off by {worst:.2e}"
        )
    self.steps += 1

  def report(self) -> str:
    verdict = "AGREE" if self.first_divergence is None else "DIVERGE"
    lines = [
      f"exploy vs mjlab ONNX over {self.steps} policy steps: {verdict}",
      f"  max |obs| {self.obs:.2e}  |action| {self.action:.2e}  "
      f"|pos target| {self.pos:.2e}  |vel target| {self.vel:.2e}",
    ]
    if self.first_divergence:
      lines.append(f"  first gap above {self.tol:g}: {self.first_divergence}")
    return "\n".join(lines)


##
# Simulation.
##


@dataclass
class Scene:
  model: mujoco.MjModel
  base_body: str
  reset: Callable[[mujoco.MjData], None]
  yaml_gains: dict[str, tuple[float, float]] | None


def velocity_scene(config: SimConfig) -> Scene:
  model, spawn = build_model(config)

  def reset(data: mujoco.MjData) -> None:
    mujoco.mj_resetDataKeyframe(model, data, 0)
    if spawn is not None:
      data.qpos[:3] = spawn
    mujoco.mj_forward(model, data)

  joints = [
    model.joint(i).name
    for i in range(model.njnt)
    if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE
  ]
  gains = {
    n: (float(p), float(d))
    for n, p, d in zip(joints, config.kps, config.kds, strict=True)
  }
  return Scene(model, config.base_body_name, reset, gains)


def check_gains(policy: ExployPolicy, scene: Scene) -> None:
  """Point out YAML gains that differ from the ones the policy trained with."""
  if scene.yaml_gains is None:
    return
  differ = []
  for i, name in enumerate(policy.joint_names):
    kp, kd = scene.yaml_gains.get(name, (np.nan, np.nan))
    if not np.isclose(kp, policy.stiffness[i]) or not np.isclose(kd, policy.damping[i]):
      differ.append(
        f"{name} {kp:g}/{kd:g} -> {policy.stiffness[i]:g}/{policy.damping[i]:g}"
      )
  if differ:
    print(
      f"  note: YAML kp/kd differ from training for {len(differ)} joints; using "
      f"the policy's: {', '.join(differ)}"
    )


@dataclass
class Trace:
  lin_vel_b: list[np.ndarray] = field(default_factory=list)
  yaw_rate: list[float] = field(default_factory=list)
  up_z: list[float] = field(default_factory=list)
  command: list[np.ndarray] = field(default_factory=list)


def run(
  scene: Scene,
  policy: ExployPolicy,
  inputs: MujocoInputs,
  command_source: Callable[[], Command],
  duration: float,
  reference=None,
  viewer: bool = False,
  key_callback=None,
) -> tuple[Trace, Agreement | None]:
  model = scene.model
  data = mujoco.MjData(model)
  controller = JointTargetController(model, policy)
  base = model.body(scene.base_body).id
  agreement = None if reference is None else Agreement()
  trace = Trace()

  scene.reset(data)
  policy.reset()
  if reference is not None:
    reference.reset()

  def infer():
    command = command_source()
    out = policy(inputs(data, command))
    if reference is not None and agreement is not None:
      agreement.update(policy, out, reference.step(data, command))
      reference.sync(policy, out)
    return policy.targets(out), command

  # Play mode infers from the reset state before any physics step.
  targets, command = infer()
  handle = (
    mujoco.viewer.launch_passive(model, data, key_callback=key_callback)
    if viewer
    else None
  )
  try:
    for counter in range(1, int(round(duration / policy.sim_dt)) + 1):
      if handle is not None and not handle.is_running():
        break
      start = time.time()
      controller.apply(data, targets)
      mujoco.mj_step(model, data)
      # mj_step leaves sensors and poses at their pre-integration values.
      mujoco.mj_forward(model, data)
      if counter % policy.decimation == 0:
        targets, command = infer()
        ang, lin = body_velocity_b(model, data, base)
        trace.lin_vel_b.append(lin)
        trace.yaw_rate.append(float(ang[2]))
        trace.up_z.append(float(data.xmat[base][8]))
        trace.command.append(np.concatenate([command.twist, [command.height]]))
      if handle is not None:
        handle.cam.lookat[:] = data.xipos[base]
        handle.sync()
        remaining = model.opt.timestep - (time.time() - start)
        if remaining > 0:
          time.sleep(remaining)
  finally:
    if handle is not None:
      handle.close()
  return trace, agreement


def summarize(trace: Trace) -> str:
  if not trace.up_z:
    return "no policy steps ran"
  lin = np.array(trace.lin_vel_b)
  yaw = np.array(trace.yaw_rate)
  cmd = np.array(trace.command)
  settled = slice(len(lin) // 5, None)
  min_up = min(trace.up_z)
  return (
    f"command {np.round(cmd[-1, :3], 3).tolist()}: mean base velocity "
    f"x {lin[settled, 0].mean():+.3f} y {lin[settled, 1].mean():+.3f} m/s, "
    f"yaw {yaw[settled].mean():+.3f} rad/s over {len(lin)} policy steps; "
    f"min base up z {min_up:.2f}" + (" (FELL)" if min_up < _UPRIGHT_Z else "")
  )


@dataclass
class Setup:
  """The scene, commands and reference a run uses."""

  scene: Scene
  policy_path: str  # The YAML's mjlab ONNX, for --reference config.
  decimation: int
  duration: float
  make_reference: Callable[[str], VelocityReference]
  command_source: Callable[[], Command]
  teleop: HeadlessTeleop | None = None


def velocity_setup(raw: dict, args: argparse.Namespace) -> Setup:
  config = SimConfig.from_dict(raw)
  scene = velocity_scene(config)
  height = config.cmd_height_init if args.height is None else args.height
  setup = Setup(
    scene,
    config.policy_path,
    config.control_decimation,
    config.simulation_duration,
    lambda path: VelocityReference(path, config, scene.model),
    lambda: Command(np.zeros(3, dtype=np.float32), height),
  )
  if args.command is not None:
    fixed = policy_command(config, _parse_csv_floats(args.command))
    setup.command_source = lambda: Command(fixed, height)
  else:
    teleop = make_teleop(config)
    setup.teleop = teleop
    setup.command_source = lambda: Command(
      policy_command(config, np.asarray(teleop.get_command(), dtype=np.float32)),
      float(teleop.get_height_command()),
    )
  return setup


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Run an exploy-exported policy in vanilla MuJoCo."
  )
  parser.add_argument("--robot", choices=sorted(ROBOT_CONFIG), required=True)
  parser.add_argument("--config", default=None, help="overrides --robot's YAML")
  parser.add_argument("--policy", required=True, help="exploy-exported ONNX")
  parser.add_argument(
    "--reference",
    default=None,
    help="mjlab ONNX of the same checkpoint to compare against step by step; "
    "'latest' takes the newest one for --robot, 'config' the YAML's policy_path.",
  )
  parser.add_argument(
    "--command",
    default=None,
    help="fixed 'vx,vy,yaw' command instead of keyboard teleop. Write negative "
    "values as --command=-0.3,0,0.",
  )
  parser.add_argument("--height", type=float, default=None, help="base_height command")
  parser.add_argument("--duration", type=float, default=None, help="seconds")
  parser.add_argument("--headless", action="store_true", help="no viewer")
  args = parser.parse_args()
  if args.headless and args.command is None:
    raise SystemExit("--headless needs --command; teleop reads the terminal.")

  config_path = args.config or str(CONFIG_DIR / ROBOT_CONFIG[args.robot])
  with open(config_path) as f:
    raw = yaml.safe_load(f)
  setup = velocity_setup(raw, args)
  scene = setup.scene

  try:
    policy = ExployPolicy(args.policy)
    print(f"exploy policy: {args.policy}")
    print(
      f"  {len(policy.joint_names)} joints, {len(policy.state_inputs)} state "
      f"inputs, {len(policy.memory)} memories, sim_dt {policy.sim_dt:g} s x "
      f"{policy.decimation}"
    )
    if not np.isclose(scene.model.opt.timestep, policy.sim_dt):
      print(f"  note: YAML timestep {scene.model.opt.timestep:g} s; using the policy's")
      scene.model.opt.timestep = policy.sim_dt
    if setup.decimation != policy.decimation:
      print(f"  note: YAML decimation {setup.decimation}; using the policy's")
    check_gains(policy, scene)
    inputs = MujocoInputs(scene.model, policy)
    seeded = [m for m in policy.memory if isinstance(policy.metadata.get(m), dict)]
    if seeded:
      print(f"  memories seeded from reset_value: {seeded}")

    reference = None
    if args.reference is not None:
      path = args.reference
      if path == "latest":
        path = find_latest_policy(args.robot)
      elif path == "config":
        path = setup.policy_path
      print(f"reference mjlab ONNX: {path}")
      reference = setup.make_reference(path)

    trace, agreement = run(
      scene,
      policy,
      inputs,
      setup.command_source,
      setup.duration if args.duration is None else args.duration,
      reference,
      viewer=not args.headless,
    )
  finally:
    if setup.teleop is not None:
      setup.teleop.close()
  print(summarize(trace))
  if agreement is not None:
    print(agreement.report())


if __name__ == "__main__":
  main()
