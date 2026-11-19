"""Sim-to-sim playback of an mjlab-trained policy in vanilla MuJoCo.

This is a self-contained port of the original IsaacLab ``sim2sim/mujoco_rl.py``
harness, adapted to mjlab's inference format. It depends only on the robot model
(the MJCF), the policy (an ONNX file and its embedded metadata), and this
harness's own YAML config.

The reusable core -- ONNX loading, joint mapping, observation assembly, PD
control and contact overrides -- lives in :mod:`mjlab.robogauge.native.core`,
which RoboGauge's evaluation workers also use, and which keeps the
no-training-code property this harness was built around. Every name it defines
is re-exported below, so importers of this module are unaffected. The optional
generated-terrain scene still lives behind a lazy import of ``terrain_scene``.

* The policy is an ONNX file exported by mjlab (input ``obs`` -> output
  ``actions``), with observation normalization baked in. We run it with
  onnxruntime instead of ``torch.jit``.
* Joint order, default joint angles and the leg action scale are read from the
  metadata embedded in the ONNX (and cross-checked against the MJCF joint order).
  This removes the hand-maintained ``policy_index_map`` from the old config.
* PD gains (kp/kd) and the wheel action scale live in the YAML config. Software
  PD robots use them in this runner; robots trained with MuJoCo native position
  actuators, such as Go1, send position targets to matching MJCF actuators.
  Position-controlled joints and wheels are told apart by their configured
  stiffness: wheels have ``kp == 0``.

The observation is assembled term by term in the order the policy's own
``observation_names`` metadata gives, with a per-term flattened history (see
:class:`ObsLayout`). Observation scales remain in YAML for compatibility with
older exports that did not carry them in the ONNX metadata.
"""

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
import numpy as np
from headless_teleop import HeadlessTeleop

# Re-exported so existing importers of this module keep working unchanged.
from mjlab.robogauge.native.core import (  # noqa: F401
  GAIT_BEHAVIOR_NAMES,
  GAIT_COMMAND_OFFSET,
  GAIT_COMMAND_SCALE,
  GAIT_DUTY_DEFAULT,
  GAIT_FOOT_ORDER,
  GAIT_KAPPA,
  GAIT_PHASE_FORMULA,
  GAIT_STAND_THRESHOLD,
  GAIT_TERM_NAMES,
  GAITS,
  REPO_ROOT,
  GaitClock,
  ObsLayout,
  OnnxPolicy,
  RobotMap,
  SimConfig,
  _parse_csv_floats,
  _parse_csv_ints,
  _parse_metadata_int,
  _raw_observation_terms,
  _resolve_path,
  apply_contact_overrides,
  apply_control,
  apply_diamond_constraint,
  apply_policy_action,
  apply_policy_init_pose,
  clip_policy_action,
  configure_model,
  gait_behavior,
  gait_clock_observation,
  gait_command_observation,
  gait_desired_contact,
  gait_duty,
  gait_duty_remap,
  gait_foot_phases,
  gait_stand_threshold,
  load_config,
  parse_bool,
  pd_control,
  policy_command,
  projected_gravity_b,
  quat_rotate_inverse,
  read_height_scan,
  read_height_scan_probe,
  read_sensors,
  update_observation_history,
  validate_gait_contract,
  validate_policy_contract,
)

CONFIG_DIR = Path(__file__).resolve().parent / "config"
LOG_DIR = Path(__file__).resolve().parent / "logs"
# Training-run logs (where mjlab writes the exported ONNX policies).
LOG_ROOT = REPO_ROOT / "logs" / "rsl_rl"

# Per-robot sim2sim config file and the training experiment_name whose logs hold
# the exported policies (used by --robot / --latest).
ROBOT_CONFIG = {
  "rpo-csl": "rpo_csl.yaml",
  "rpo-csl-amp": "rpo_csl_amp.yaml",
}
ROBOT_EXPERIMENT = {
  "rpo-csl": "rpo_flat",
  "rpo-csl-amp": "rpo_amp",
}

# Experiments can contain several runs. Restrict ``--latest`` to run directories or
# policy filenames containing these substrings when a selector needs it.
ROBOT_RUN_FILTER: dict[str, str] = {}
ROBOT_POLICY_FILTER: dict[str, str] = {}


def find_latest_policy(robot: str) -> str:
  """Return the most recently modified ONNX policy for ``robot``'s experiment."""
  exp_dir = LOG_ROOT / ROBOT_EXPERIMENT[robot]
  onnx_files = list(exp_dir.glob("*/*.onnx"))
  if run_filter := ROBOT_RUN_FILTER.get(robot):
    onnx_files = [path for path in onnx_files if run_filter in path.parent.name]
  if policy_filter := ROBOT_POLICY_FILTER.get(robot):
    onnx_files = [path for path in onnx_files if policy_filter in path.name]
  onnx_files.sort(key=lambda p: p.stat().st_mtime)
  if not onnx_files:
    filters = []
    if run_filter := ROBOT_RUN_FILTER.get(robot):
      filters.append(f"run directory containing {run_filter!r}")
    if policy_filter := ROBOT_POLICY_FILTER.get(robot):
      filters.append(f"filename containing {policy_filter!r}")
    filter_hint = f" ({' and '.join(filters)})" if filters else ""
    raise FileNotFoundError(f"no .onnx policy found under {exp_dir}{filter_hint}")
  return str(onnx_files[-1])


@dataclass
class HistoryBuffers:
  lin_vel: list[np.ndarray] = field(default_factory=list)
  ang_vel: list[np.ndarray] = field(default_factory=list)
  gravity_b: list[np.ndarray] = field(default_factory=list)
  joint_pos: list[np.ndarray] = field(default_factory=list)
  joint_vel: list[np.ndarray] = field(default_factory=list)
  action: list[np.ndarray] = field(default_factory=list)
  time: list[float] = field(default_factory=list)
  cmd: list[np.ndarray] = field(default_factory=list)
  tau: list[np.ndarray] = field(default_factory=list)


def make_teleop(config: SimConfig) -> HeadlessTeleop:
  return HeadlessTeleop(
    config_init=config.cmd_init,
    lin_x_range=config.lin_vel_x_range,
    lin_y_range=config.lin_vel_y_range,
    ang_z_range=config.ang_vel_z_range,
    height_init=config.cmd_height_init,
    height_step=config.height_step,
    min_height=config.min_height,
    max_height=config.max_height,
  )


def record_step(
  buffers: HistoryBuffers,
  lin_vel_b,
  ang_vel_b,
  gravity_b,
  qpos,
  qvel,
  action,
  cmd_vel,
  tau,
  counter,
  config: SimConfig,
):
  buffers.lin_vel.append(lin_vel_b.copy())
  buffers.ang_vel.append(ang_vel_b.copy())
  buffers.gravity_b.append(gravity_b.copy())
  buffers.joint_pos.append(qpos.copy())
  buffers.joint_vel.append(qvel.copy())
  buffers.action.append(action.copy())
  buffers.time.append(counter * config.simulation_dt)
  buffers.cmd.append(cmd_vel.copy())
  buffers.tau.append(tau.copy())


def build_model(config: SimConfig) -> tuple[mujoco.MjModel, np.ndarray | None]:
  """Compile the scene, swapping the ground plane for terrain when configured.

  Returns the model and the base spawn position, or ``None`` to keep the one
  baked into the scene's keyframe.
  """
  if config.terrain is None:
    model = mujoco.MjModel.from_xml_path(config.xml_path)
    configure_model(model, config)
    return model, None

  # Local import: the flat-ground path must not depend on mjlab (see module
  # docstring), and terrain_scene does.
  import terrain_scene

  model, origins = terrain_scene.build_terrain_model(config.xml_path, config.terrain)
  configure_model(model, config)
  spawn = config.terrain["spawn"]
  difficulty = terrain_scene.terrain_difficulty(config.terrain)
  level = config.terrain.get("level")
  level_str = "" if level is None else f" (level {level})"
  print(
    f"Terrain: difficulty={difficulty:.3f}{level_str}, spawn={spawn}, "
    f"patches={list(origins)}"
  )
  return model, terrain_scene.spawn_position(
    origins, spawn, float(model.key_qpos[0][2])
  )


def run_simulation(
  config: SimConfig,
  policy: OnnxPolicy,
  robot: RobotMap,
  teleop: HeadlessTeleop,
  model: mujoco.MjModel,
  spawn_pos: np.ndarray | None = None,
) -> HistoryBuffers:
  n = robot.num_joints
  target_dof_pos = robot.default_angles.copy()
  target_dof_vel = np.zeros(n, dtype=np.float32)
  action = np.zeros(robot.num_actions, dtype=np.float32)

  layout = ObsLayout.build(policy, config, robot)
  control_dt = config.simulation_dt * config.control_decimation
  # Gait-commanded policies get the YAML profile for the spawn terrain, from
  # phase 0, advanced once per policy call exactly as the evaluator does.
  gait_clock = None
  if layout.uses_gait:
    spawn_terrain = (config.terrain or {}).get("spawn")
    gait_clock = GaitClock(
      gait_behavior(config, spawn_terrain),
      stand_threshold=gait_stand_threshold(policy.metadata),
      duty=gait_duty(policy.metadata),
    )
    print(
      f"  gait behavior={dict(zip(GAIT_BEHAVIOR_NAMES, gait_clock.behavior, strict=True))}"
    )
    if gait_clock.stand_threshold is None:
      print(
        "  gait clock always runs: this policy was trained without stand freeze "
        "(WTW v1-v6), so it steps or jitters in place on a zero command"
      )
    else:
      print(
        f"  gait clock freezes while |command| < {gait_clock.stand_threshold}; "
        f"stance duty {gait_clock.duty}"
      )
  clock_frozen: bool | None = None

  def report_clock(cmd: np.ndarray) -> None:
    """Print each switch between a running and a frozen clock, with the command
    that caused it: a stick that never quite centres keeps the clock running."""
    nonlocal clock_frozen
    if gait_clock is None or gait_clock.stand_threshold is None:
      return
    frozen = bool(np.linalg.norm(cmd[:3]) < gait_clock.stand_threshold)
    if frozen != clock_frozen:
      state = "frozen (standing)" if frozen else "running (stepping)"
      print(f"[gait] clock {state}; command = {np.round(cmd[:3], 3).tolist()}")
      clock_frozen = frozen

  # None until the first observation, which backfills the whole history.
  obs_history_buffer = None
  buffers = HistoryBuffers()

  data = mujoco.MjData(model)
  # Not hard-coded to 1: the terrain scene adds bodies of its own.
  base_body_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_BODY, config.base_body_name
  )
  counter = 0

  with mujoco.viewer.launch_passive(model, data) as viewer:
    mujoco.mj_resetDataKeyframe(model, data, 0)
    if config.init_pose_from_policy:
      apply_policy_init_pose(model, data, robot)
    policy.reset()
    if spawn_pos is not None:
      data.qpos[:3] = spawn_pos
    mujoco.mj_forward(model, data)
    viewer.sync()

    # Match play mode: infer from the reset observation before advancing any
    # physics. This also backfills the complete observation history from reset.
    qpos, qvel, imu_quat, ang_vel_b, lin_vel_b = read_sensors(model, data, robot)
    cmd_vel = policy_command(config, np.array(teleop.get_command(), dtype=np.float32))
    cmd_height = np.array([teleop.get_height_command()], dtype=np.float32)
    gravity_b = projected_gravity_b(imu_quat)
    height_scan = read_height_scan(model, data, config.terrain_scan)
    obs_list = layout.terms(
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
      gait_clock=gait_clock,
    )
    obs_history_buffer, obs_vector = update_observation_history(
      obs_history_buffer, obs_list, layout.history_length
    )
    action = clip_policy_action(policy(obs_vector), robot)
    apply_policy_action(action, target_dof_pos, target_dof_vel, robot)
    if gait_clock is not None:
      report_clock(cmd_vel)
      gait_clock.advance(control_dt, cmd_vel)

    while (
      viewer.is_running()
      and counter * config.simulation_dt < config.simulation_duration
    ):
      step_start = time.time()

      qpos, qvel, _, _, _ = read_sensors(model, data, robot)
      tau = apply_control(
        config,
        data,
        robot,
        target_dof_pos,
        target_dof_vel,
        qpos,
        qvel,
      )

      mujoco.mj_step(model, data)
      # mj_step leaves sensors and body/site poses at their pre-integration
      # values. Refresh them before either PD feedback or actor observations.
      mujoco.mj_forward(model, data)
      viewer.cam.lookat[:] = data.xipos[base_body_id]
      counter += 1

      qpos, qvel, imu_quat, ang_vel_b, lin_vel_b = read_sensors(model, data, robot)
      if config.actuator_mode == "builtin_position":
        tau = np.asarray(data.actuator_force, dtype=np.float32).copy()

      cmd_vel = policy_command(config, np.array(teleop.get_command(), dtype=np.float32))
      cmd_height = np.array([teleop.get_height_command()], dtype=np.float32)

      gravity_b = projected_gravity_b(imu_quat)
      record_step(
        buffers,
        lin_vel_b,
        ang_vel_b,
        gravity_b,
        qpos,
        qvel,
        action,
        cmd_vel,
        tau,
        counter,
        config,
      )

      if counter % config.control_decimation == 0:
        height_scan = read_height_scan(model, data, config.terrain_scan)
        obs_list = layout.terms(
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
          gait_clock=gait_clock,
        )
        obs_history_buffer, obs_vector = update_observation_history(
          obs_history_buffer, obs_list, layout.history_length
        )
        action = clip_policy_action(policy(obs_vector), robot)
        apply_policy_action(action, target_dof_pos, target_dof_vel, robot)
        if gait_clock is not None:
          report_clock(cmd_vel)
          gait_clock.advance(control_dt, cmd_vel)

      viewer.sync()

      time_until_next_step = model.opt.timestep - (time.time() - step_start)
      if time_until_next_step > 0:
        time.sleep(time_until_next_step)

  return buffers


def plot_history(buffers: HistoryBuffers, robot: RobotMap):
  fig_hist = plt.figure(figsize=(16, 10))

  plt.subplot(2, 2, 1)
  for i in range(3):
    plt.plot(
      buffers.time, [s[i] for s in buffers.lin_vel], label=f"Linear Velocity {i}"
    )
  plt.plot(
    buffers.time,
    [s[0] for s in buffers.cmd],
    label="Command Velocity x",
    linestyle="--",
  )
  plt.title("History Linear Velocity", fontsize=10, pad=10)
  plt.legend()
  plt.grid()

  plt.subplot(2, 2, 2)
  for i in range(3):
    plt.plot(
      buffers.time, [s[i] for s in buffers.ang_vel], label=f"Angular Velocity {i}"
    )
  plt.plot(
    buffers.time,
    [s[2] for s in buffers.cmd],
    label="Command Velocity yaw",
    linestyle="--",
  )
  plt.title("History Angular Velocity", fontsize=10, pad=10)
  plt.legend()
  plt.grid()

  plt.subplot(2, 2, 3)
  primary_joint_idx = (
    robot.wheel_joint_idx if robot.wheel_joint_idx.size else robot.leg_joint_idx[::3]
  )
  for i in primary_joint_idx:
    name = robot.joint_names[i]
    plt.plot(buffers.time, [s[i] for s in buffers.tau], label=f"{name} torque")
    plt.plot(buffers.time, [s[i] for s in buffers.joint_vel], label=f"{name} vel")
  plt.title("History Joint Torque / Velocity", fontsize=10, pad=10)
  plt.legend()
  plt.grid()

  plt.subplot(2, 2, 4)
  for i in robot.leg_joint_idx[1::3]:
    name = robot.joint_names[i]
    plt.plot(buffers.time, [s[i] for s in buffers.tau], label=f"{name} torque")
    plt.plot(buffers.time, [s[i] for s in buffers.joint_pos], label=f"{name} pos")
  plt.title("History Position-Controlled Joints", fontsize=10, pad=10)
  plt.legend()
  plt.grid()

  plt.tight_layout()
  LOG_DIR.mkdir(parents=True, exist_ok=True)
  plt.savefig(LOG_DIR / "history_data.png", dpi=300)
  plt.show()
  plt.close(fig_hist)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument(
    "--robot",
    type=str,
    choices=sorted(ROBOT_CONFIG),
    default="rpo-csl-amp",
    help="which robot/task to run; selects the default config file and, with "
    "--latest, the training experiment to pull the newest policy from.",
  )
  parser.add_argument(
    "--config",
    type=str,
    default=None,
    help="path to the yaml config file (overrides --robot's default config).",
  )
  parser.add_argument(
    "--policy",
    type=str,
    default=None,
    help="path to the .onnx to drive (overrides the config's policy_path).",
  )
  parser.add_argument(
    "--gait",
    type=str,
    default=None,
    help="gait-commanded policies only: GAIT,FREQ_HZ,SWING_M,BODY_M, e.g. "
    "trot,2.5,0.06,0.33, used on every terrain instead of the config's profiles.",
  )
  parser.add_argument(
    "--latest",
    action="store_true",
    help="ignore the config's policy_path and load the most recent trained "
    "policy for --robot (newest .onnx under logs/rsl_rl/<experiment>/).",
  )
  parser.add_argument(
    "--plot",
    type=parse_bool,
    default=True,
    help="plot history at the end (true/false)",
  )
  parser.add_argument(
    "--difficulty",
    type=float,
    default=None,
    help="terrain difficulty in [0, 1] (overrides the config's terrain.difficulty).",
  )
  parser.add_argument(
    "--level",
    type=float,
    default=None,
    help="terrain level in [0, terrain.num_levels - 1] (overrides terrain.level); "
    "the training curriculum's units, converted to a difficulty.",
  )
  parser.add_argument(
    "--spawn",
    type=str,
    default=None,
    help="name of the terrain patch to spawn on (overrides terrain.spawn).",
  )
  parser.add_argument(
    "--terrain-seed",
    type=int,
    default=None,
    help="seed the terrain generator to reproduce a layout (default: random).",
  )
  args = parser.parse_args()

  config_path = args.config or str(CONFIG_DIR / ROBOT_CONFIG[args.robot])
  config = load_config(config_path)
  if args.difficulty is not None and args.level is not None:
    raise SystemExit("--difficulty and --level are two ways to say the same thing.")
  terrain_overrides = {
    "difficulty": args.difficulty,
    "level": args.level,
    "spawn": args.spawn,
    "seed": args.terrain_seed,
  }
  terrain_overrides = {k: v for k, v in terrain_overrides.items() if v is not None}
  if terrain_overrides:
    if config.terrain is None:
      raise SystemExit(
        f"{sorted(terrain_overrides)} need a config with a 'terrain' block; "
        f"{config_path} has none."
      )
    # ``level`` wins when both are set, so the flag has to displace the other.
    if args.difficulty is not None:
      config.terrain.pop("level", None)
    elif args.level is not None:
      config.terrain.pop("difficulty", None)
    config.terrain.update(terrain_overrides)
  if args.policy is not None and args.latest:
    raise SystemExit("--policy and --latest both choose the policy; pass one.")
  if args.policy is not None:
    config.policy_path = _resolve_path(args.policy)
  if args.gait is not None:
    name, frequency, swing, body = args.gait.split(",")
    config.gait = {
      **(config.gait or {}),
      "profiles": {
        "default": {
          "gait": name,
          "frequency": float(frequency),
          "swing_height": float(swing),
          "body_height": float(body),
        }
      },
    }
  if args.latest:
    config.policy_path = find_latest_policy(args.robot)
    print(f"--latest: using newest {args.robot} policy")
  policy = OnnxPolicy(config.policy_path)
  model, spawn_pos = build_model(config)
  robot = RobotMap.build(
    model=model,
    metadata=policy.metadata,
    kps=config.kps,
    kds=config.kds,
    wheel_action_scale=config.vel_action_scale,
    wheel_vel_limit=config.wheel_vel_limit,
    position_action_scale=config.position_action_scale,
    action_clip=config.action_clip,
  )
  layout = ObsLayout.build(policy, config, robot)
  validate_policy_contract(policy, config, robot, layout)
  print(f"Loaded policy: {config.policy_path}")
  print(f"  legs={[robot.joint_names[i] for i in robot.leg_joint_idx]}")
  print(f"  wheels={[robot.joint_names[i] for i in robot.wheel_joint_idx]}")
  print(f"  obs terms={list(layout.names)}")
  if architecture := policy.metadata.get("policy_architecture"):
    print(f"  policy architecture={architecture}")
  teleop = make_teleop(config)
  print("Headless teleop initialized (no GUI window).")

  try:
    buffers = run_simulation(config, policy, robot, teleop, model, spawn_pos)
    if args.plot:
      plot_history(buffers, robot)
  finally:
    teleop.close()


if __name__ == "__main__":
  main()
