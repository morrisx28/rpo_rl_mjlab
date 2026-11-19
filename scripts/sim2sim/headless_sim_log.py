"""Headless sim2sim run that logs per-step joint, IMU and command data.

This drives the exact same obs/action pipeline as ``mujoco_rl.py`` (it imports
those functions, so the observation is byte-for-byte the sim2sim one) but without
a viewer, and dumps a ``.npz`` under ``scripts/sim2sim/logs/``.

Commands can be a constant (``--vx/--vy/--yaw/--height``) or replayed step by
step from a recorded log (``--replay <log.npz>``).

Usage::

    uv run python scripts/sim2sim/headless_sim_log.py \
        --config scripts/sim2sim/config/rpo_csl_amp.yaml --vx 0.5 --duration 10
"""

import argparse
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from mujoco_rl import (
  CONFIG_DIR,
  ROBOT_CONFIG,
  GaitClock,
  ObsLayout,
  OnnxPolicy,
  RobotMap,
  _resolve_path,
  apply_control,
  apply_policy_action,
  apply_policy_init_pose,
  build_model,
  clip_policy_action,
  gait_behavior,
  gait_duty,
  gait_stand_threshold,
  load_config,
  policy_command,
  projected_gravity_b,
  read_height_scan,
  read_sensors,
  update_observation_history,
  validate_policy_contract,
)

LOG_DIR = Path(__file__).resolve().parent / "logs"


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--config", default=str(CONFIG_DIR / ROBOT_CONFIG["rpo-csl-amp"]))
  parser.add_argument("--policy", default=None, help="override policy_path")
  parser.add_argument("--replay", default=None, help="deploy_log.npz to replay cmds")
  parser.add_argument("--duration", type=float, default=None, help="seconds")
  parser.add_argument("--vx", type=float, default=0.0)
  parser.add_argument("--vy", type=float, default=0.0)
  parser.add_argument("--yaw", type=float, default=0.0)
  parser.add_argument("--height", type=float, default=0.3)
  args = parser.parse_args()

  config = load_config(args.config)
  if args.policy:
    config.policy_path = _resolve_path(args.policy)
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

  # Command source: replayed real commands, or a constant.
  replay_cmd = np.empty((0, 3), dtype=np.float32)
  replay_height = np.empty((0,), dtype=np.float32)
  const_cmd = np.array([args.vx, args.vy, args.yaw], dtype=np.float32)
  if args.replay:
    rd = np.load(args.replay)
    replay_cmd = rd["cmd_vel"].astype(np.float32)
    replay_height = rd["cmd_height"].astype(np.float32).reshape(-1)
    n_policy_steps = replay_cmd.shape[0]
    print(f"Replaying {n_policy_steps} commands from {Path(args.replay).name}")
  else:
    duration = args.duration if args.duration else config.simulation_duration
    n_policy_steps = int(duration / (config.simulation_dt * config.control_decimation))

  n = robot.num_joints
  target_dof_pos = robot.default_angles.copy()
  target_dof_vel = np.zeros(n, dtype=np.float32)
  action = np.zeros(robot.num_actions, dtype=np.float32)
  # None until the first observation, which backfills the whole history.
  obs_history_buffer = None
  control_dt = config.simulation_dt * config.control_decimation
  gait_clock = (
    GaitClock(
      gait_behavior(config, (config.terrain or {}).get("spawn")),
      stand_threshold=gait_stand_threshold(policy.metadata),
      duty=gait_duty(policy.metadata),
    )
    if layout.uses_gait
    else None
  )

  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  if config.init_pose_from_policy:
    apply_policy_init_pose(model, data, robot)
  if spawn_pos is not None:
    data.qpos[:3] = spawn_pos
  mujoco.mj_forward(model, data)

  def command_at(index: int) -> tuple[np.ndarray, np.ndarray]:
    if args.replay:
      replay_index = min(index, replay_cmd.shape[0] - 1)
      command = replay_cmd[replay_index].copy()
      height = np.array([replay_height[replay_index]], dtype=np.float32)
    else:
      command = const_cmd.copy()
      height = np.array([args.height], dtype=np.float32)
    return policy_command(config, command), height

  # Play mode runs the policy once on the reset observation before stepping.
  qpos, qvel, imu_quat, ang_vel_b, lin_vel_b = read_sensors(model, data, robot)
  cmd_vel, cmd_height = command_at(0)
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
    gait_clock.advance(control_dt, cmd_vel)

  records = []
  counter = 0
  policy_step = 0
  while policy_step < n_policy_steps:
    qpos, qvel, _, _, _ = read_sensors(model, data, robot)
    apply_control(
      config,
      data,
      robot,
      target_dof_pos,
      target_dof_vel,
      qpos,
      qvel,
    )
    mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    counter += 1

    if counter % config.control_decimation != 0:
      continue

    qpos, qvel, imu_quat, ang_vel_b, lin_vel_b = read_sensors(model, data, robot)
    cmd_vel, cmd_height = command_at(policy_step)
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
      gait_clock.advance(control_dt, cmd_vel)

    records.append(
      {
        "t": np.array(counter * config.simulation_dt, dtype=np.float32),
        "qpos": qpos.copy(),
        "qvel": qvel.copy(),
        "ang_vel": ang_vel_b.copy().astype(np.float32),
        "gravity_b": gravity_b.copy(),
        "cmd_vel": cmd_vel.copy(),
        "cmd_height": cmd_height.copy(),
        "action": action.copy(),
        "target_dof_pos": target_dof_pos.copy(),
        "target_dof_vel": target_dof_vel.copy(),
      }
    )
    policy_step += 1

  keys = records[0].keys()
  out: dict[str, Any] = {k: np.stack([r[k] for r in records]) for k in keys}
  out["joint_names"] = np.array(robot.joint_names)
  LOG_DIR.mkdir(parents=True, exist_ok=True)
  tag = "replay" if args.replay else f"vx{args.vx}"
  out_path = LOG_DIR / f"sim_log_{tag}.npz"
  np.savez(out_path, **out)
  print(f"Saved {len(records)} steps to {out_path}")


if __name__ == "__main__":
  main()
