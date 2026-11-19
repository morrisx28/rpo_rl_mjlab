"""Tests for sim2sim policy-action clipping compatibility."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np


def _load_mujoco_rl(monkeypatch):
  sim2sim_dir = Path(__file__).resolve().parents[1] / "scripts" / "sim2sim"
  monkeypatch.syspath_prepend(str(sim2sim_dir))
  return importlib.import_module("mujoco_rl")


def _one_joint_model() -> mujoco.MjModel:
  return mujoco.MjModel.from_xml_string(
    """
    <mujoco>
      <worldbody>
        <body>
          <joint name="joint" type="hinge"/>
          <geom type="sphere" size="0.05" mass="1"/>
        </body>
      </worldbody>
      <actuator><motor name="joint" joint="joint"/></actuator>
    </mujoco>
    """
  )


def _three_joint_model() -> mujoco.MjModel:
  return mujoco.MjModel.from_xml_string(
    """
    <mujoco>
      <worldbody>
        <body>
          <joint name="hip" type="hinge"/>
          <joint name="thigh" type="hinge"/>
          <joint name="calf" type="hinge"/>
          <geom type="sphere" size="0.05" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <motor name="hip" joint="hip"/>
        <motor name="thigh" joint="thigh"/>
        <motor name="calf" joint="calf"/>
      </actuator>
    </mujoco>
    """
  )


def test_robot_map_prefers_onnx_action_clip_metadata(monkeypatch):
  mujoco_rl = _load_mujoco_rl(monkeypatch)
  robot = mujoco_rl.RobotMap.build(
    model=_one_joint_model(),
    metadata={
      "joint_names": "joint",
      "default_joint_pos": "0.0",
      "action_scale": "0.25",
      "action_clip": "0.5",
    },
    kps=np.array([40.0], dtype=np.float32),
    kds=np.array([1.0], dtype=np.float32),
    wheel_action_scale=5.0,
    wheel_vel_limit=25.0,
    action_clip=1.0,
  )

  clipped = mujoco_rl.clip_policy_action(np.array([-2.0, 0.2, 3.0]), robot)

  np.testing.assert_allclose(clipped, np.array([-0.5, 0.2, 0.5]))


def test_robot_map_uses_config_fallback_for_legacy_onnx(monkeypatch):
  mujoco_rl = _load_mujoco_rl(monkeypatch)
  robot = mujoco_rl.RobotMap.build(
    model=_one_joint_model(),
    metadata={
      "joint_names": "joint",
      "default_joint_pos": "0.0",
      "action_scale": "0.25",
    },
    kps=np.array([40.0], dtype=np.float32),
    kds=np.array([1.0], dtype=np.float32),
    wheel_action_scale=5.0,
    wheel_vel_limit=25.0,
    action_clip=1.0,
  )

  clipped = mujoco_rl.clip_policy_action(np.array([-2.0, 0.2, 3.0]), robot)

  np.testing.assert_allclose(clipped, np.array([-1.0, 0.2, 1.0]))


def test_robot_map_prefers_per_joint_scale_metadata(monkeypatch):
  mujoco_rl = _load_mujoco_rl(monkeypatch)
  robot = mujoco_rl.RobotMap.build(
    model=_three_joint_model(),
    metadata={
      "joint_names": "hip,thigh,calf",
      "default_joint_pos": "0.0,0.6,-1.0",
      "action_scale": "0.25,0.70,0.90",
    },
    kps=np.full(3, 40.0, dtype=np.float32),
    kds=np.full(3, 1.0, dtype=np.float32),
    wheel_action_scale=5.0,
    wheel_vel_limit=25.0,
    position_action_scale=np.full(3, 0.5, dtype=np.float32),
  )

  np.testing.assert_allclose(robot.leg_action_scale, [0.25, 0.70, 0.90])


def test_robot_map_uses_yaml_scale_for_legacy_onnx(monkeypatch):
  mujoco_rl = _load_mujoco_rl(monkeypatch)
  robot = mujoco_rl.RobotMap.build(
    model=_three_joint_model(),
    metadata={
      "joint_names": "hip,thigh,calf",
      "default_joint_pos": "0.0,0.6,-1.0",
    },
    kps=np.full(3, 40.0, dtype=np.float32),
    kds=np.full(3, 1.0, dtype=np.float32),
    wheel_action_scale=5.0,
    wheel_vel_limit=25.0,
    position_action_scale=np.array([0.2, 0.4, 0.6], dtype=np.float32),
  )

  np.testing.assert_allclose(robot.leg_action_scale, [0.2, 0.4, 0.6])


def _rough_robot_stub() -> SimpleNamespace:
  return SimpleNamespace(
    num_joints=12,
    num_actions=12,
    leg_joint_idx=np.arange(12),
    default_angles=np.zeros(12, dtype=np.float32),
  )
