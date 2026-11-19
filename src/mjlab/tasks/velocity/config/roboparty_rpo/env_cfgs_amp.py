"""Roboparty RPO velocity task with an adversarial motion prior.

A port of roboparty_train's ``RPO-AMP`` (``robolab/tasks/manager_based/amp``) to the
13-DoF rpo_csl: flat ground, a wide forward command range, a slim task reward and a
discriminator over three-frame windows of ``base_ang_vel, joint_pos, joint_vel,
key_body_pos_b``. Arm joints, arm rewards and the elbow key bodies are dropped.

The robot, actuators and contact sensors are shared with the gravel task; every
observation, reward, event and termination dict is rebuilt here.
"""

import math

from mjlab.asset_zoo.robots.roboparty_rpo import (
  RPO_FOOT_BODY_NAMES,
  RPO_FOOT_GEOM_NAMES,
  RPO_JOINT_NAMES,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.config.roboparty_rpo import _mdp as rpo_mdp
from mjlab.tasks.velocity.config.roboparty_rpo.env_cfgs import (
  BASE_BODY_NAME,
  LEG_LINK_BODY_NAMES,
  TORSO_BODY_NAME,
  roboparty_rpo_gravel_env_cfg,
)
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.utils.spec_config import CollisionCfg

RPO_AMP_HISTORY_LENGTH = 3
"""Policy and critic frames, and the discriminator window (RPO-AMP ``AMP_NUM_STEPS``)."""

RPO_AMP_KEY_BODY_NAMES = (
  "left_ankle_roll_link",
  "right_ankle_roll_link",
  "left_knee_link",
  "right_knee_link",
)
"""RPO-AMP's key bodies without the elbow links; must match the motion dataset."""

RPO_ANKLE_ACTUATORS = [
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
]
# DAMIAO DM-J4340P-2EC at 48 V: 9 Nm / 2.5 A rated (output-side Kt 3.6 Nm/A),
# 27 Nm / 8 A peak, 0.88 ohm phase resistance, 40:1.
J4340P_TORQUE_CONSTANT = 9.0 / 2.5
J4340P_PHASE_RESISTANCE = 0.88
J4340P_RATED_TORQUE = 9.0
RPO_LEG_ACTUATORS = [
  name for name in RPO_JOINT_NAMES if name not in RPO_ANKLE_ACTUATORS
]
# DAMIAO DM-J10010L-2EC (hips, knees, torso): 40 Nm / 23.5 A rated, 0.11 ohm.
J10010L_TORQUE_CONSTANT = 40.0 / 23.5
J10010L_PHASE_RESISTANCE = 0.11

_FOOT = r"^(left|right)_foot_collision$"
_LEFT_LEG = r"^left_(thigh_pitch_link|knee_link|foot)_collision$"
_RIGHT_LEG = r"^right_(thigh_pitch_link|knee_link|foot)_collision$"

RPO_AMP_COLLISION_CFG = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype={_LEFT_LEG: 2, _RIGHT_LEG: 4, ".*_collision": 0},
  conaffinity={_LEFT_LEG: 5, _RIGHT_LEG: 3, ".*_collision": 1},
  condim={_FOOT: 3, ".*_collision": 1},
  priority={_FOOT: 1},
  friction={_FOOT: (1.0,)},
)
"""Terrain contacts as in ``RPO_COLLISION_CFG``, plus left-leg vs right-leg contact.

The gravel task trains without self-collision, which let the first AMP policy run
with its feet on one line (0.8 cm apart at 2 m/s) and its legs passing through each
other. Left thigh/knee/foot geoms (contype 2, conaffinity 5) and right ones (contype
4, conaffinity 3) now collide with each other and the terrain but not within a leg;
hips, base and torso still touch only the terrain.
"""


def roboparty_rpo_amp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the Roboparty RPO AMP velocity task on flat ground."""
  cfg = roboparty_rpo_gravel_env_cfg(play=play)

  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.scene.entities["robot"].collisions = (RPO_AMP_COLLISION_CFG,)

  # Contacts: feet and the undesired-contact set come from the gravel task; the
  # termination set is RPO-AMP's (thighs and base, no torso).
  illegal_contact = ContactSensorCfg(
    name="illegal_contact",
    primary=ContactMatch(
      mode="body",
      pattern=(BASE_BODY_NAME, r".*_thigh_(yaw|roll|pitch)_link"),
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = tuple(
    s
    for s in cfg.scene.sensors or ()
    if s.name in ("feet_ground_contact", "body_contact", "foot_height_scan")
  ) + (
    illegal_contact,
    ContactSensorCfg(
      name="leg_collision",
      primary=ContactMatch(
        mode="subtree", pattern="left_thigh_pitch_link", entity="robot"
      ),
      secondary=ContactMatch(
        mode="subtree", pattern="right_thigh_pitch_link", entity="robot"
      ),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
      history_length=4,
    ),
  )

  cfg.commands["twist"] = UniformVelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=(10.0, 10.0),
    rel_standing_envs=0.02,
    # RPO-AMP drives every env by heading, whose yaw-rate command decays to zero once
    # the heading is reached, so sustained in-place turning is rare in training and
    # the v3 policy shuffled at 0.71 of a 1 rad/s turn. Half the envs now receive a
    # constant yaw-rate command, which is also what the teleop sends.
    rel_heading_envs=0.5,
    rel_forward_envs=0.0,
    heading_command=True,
    heading_control_stiffness=0.5,
    debug_vis=True,
    ranges=UniformVelocityCommandCfg.Ranges(
      # RPO-AMP trains up to 2.5 m/s. Capped at 1.0 m/s: with the motor-load
      # terms the policy cannot afford running power (v9 stalled at ~0.45 m/s for
      # 1.5-2.5 m/s commands), and the deployment target is walking.
      lin_vel_x=(-0.5, 1.0),
      lin_vel_y=(-0.5, 0.5),
      ang_vel_z=(-1.5, 1.5),
      heading=(-math.pi, math.pi),
    ),
  )

  ##
  # Observations.
  ##

  joint_cfg = SceneEntityCfg("robot", joint_names=RPO_JOINT_NAMES, preserve_order=True)
  key_bodies = SceneEntityCfg(
    "robot", body_names=RPO_AMP_KEY_BODY_NAMES, preserve_order=True
  )
  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      noise=Unoise(n_min=-0.35, n_max=0.35),
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity,
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "command": ObservationTermCfg(
      func=mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      params={"asset_cfg": joint_cfg},
      noise=Unoise(n_min=-0.03, n_max=0.03),
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      params={"asset_cfg": joint_cfg},
      noise=Unoise(n_min=-1.75, n_max=1.75),
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }
  critic_terms = {
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_vel"},
    ),
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
    ),
    "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
    "command": ObservationTermCfg(
      func=mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "joint_pos": ObservationTermCfg(
      func=rpo_mdp.joint_pos_abs, params={"asset_cfg": joint_cfg}
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel, params={"asset_cfg": joint_cfg}
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }
  # Discriminator features, in the motion dataset's column order, followed by the
  # two (unused, zero) conditions and the always-on gate mjlab's prior expects.
  amp_terms = {
    "base_ang_vel": ObservationTermCfg(func=envs_mdp.base_ang_vel),
    "joint_pos": ObservationTermCfg(
      func=rpo_mdp.joint_pos_abs, params={"asset_cfg": joint_cfg}
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel, params={"asset_cfg": joint_cfg}
    ),
    "key_body_pos_b": ObservationTermCfg(
      func=rpo_mdp.body_positions_b, params={"asset_cfg": key_bodies}
    ),
    "command_x": ObservationTermCfg(func=mdp.constant_scalar, params={"value": 0.0}),
    "step_height": ObservationTermCfg(func=mdp.constant_scalar, params={"value": 0.0}),
    "gate": ObservationTermCfg(func=mdp.constant_scalar, params={"value": 1.0}),
  }
  cfg.observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      enable_corruption=True,
      history_length=RPO_AMP_HISTORY_LENGTH,
      flatten_history_dim=True,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      enable_corruption=False,
      history_length=RPO_AMP_HISTORY_LENGTH,
      flatten_history_dim=True,
    ),
    # Training-only (never in the policy's obs_groups); kept in play mode so the
    # train/play observation structure stays identical.
    "amp": ObservationGroupCfg(
      terms=amp_terms,
      enable_corruption=False,
      history_length=RPO_AMP_HISTORY_LENGTH,
      flatten_history_dim=False,
      nan_policy="error",
    ),
  }

  ##
  # Events.
  ##

  push_velocity = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-1.0, 1.0)}
  reset_velocity = {
    axis: (-0.2, 0.2) for axis in ("x", "y", "z", "roll", "pitch", "yaw")
  }
  cfg.events = {
    "foot_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=RPO_FOOT_GEOM_NAMES),
        "operation": "abs",
        "axes": [0],
        "ranges": (0.3, 1.2),
        "shared_random": False,
      },
    ),
    "link_mass": EventTermCfg(
      mode="startup",
      func=dr.pseudo_inertia,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=LEG_LINK_BODY_NAMES),
        "alpha_range": (0.5 * math.log(0.8), 0.5 * math.log(1.2)),
      },
    ),
    "base_mass": EventTermCfg(
      mode="startup",
      func=dr.body_mass,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(BASE_BODY_NAME,)),
        "operation": "add",
        "ranges": (-3.0, 3.0),
      },
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", body_names=(BASE_BODY_NAME, TORSO_BODY_NAME)
        ),
        "operation": "add",
        "ranges": {0: (-0.03, 0.03), 1: (-0.03, 0.03), 2: (-0.03, 0.03)},
      },
    ),
    "actuator_gains": EventTermCfg(
      mode="startup",
      func=dr.pd_gains,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "kp_range": (0.8, 1.2),
        "kd_range": (0.8, 1.2),
        "operation": "scale",
      },
    ),
    "joint_armature": EventTermCfg(
      mode="startup",
      func=dr.joint_armature,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=RPO_JOINT_NAMES),
        "operation": "scale",
        "ranges": (0.8, 1.2),
      },
    ),
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
          "z": (0.02, 0.04),
          "yaw": (-3.14, 3.14),
        },
        "velocity_range": reset_velocity,
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_scale,
      mode="reset",
      params={
        "position_scale_range": (0.8, 1.2),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    "initialize_position_targets": EventTermCfg(
      func=rpo_mdp.initialize_position_targets,
      mode="reset",
    ),
    "push_robot": EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(5.0, 10.0),
      params={"velocity_range": push_velocity},
    ),
  }

  ##
  # Rewards.
  ##

  foot_bodies = SceneEntityCfg(
    "robot", body_names=RPO_FOOT_BODY_NAMES, preserve_order=True
  )
  actuator_cfg = SceneEntityCfg(
    "robot", actuator_names=list(RPO_JOINT_NAMES), preserve_order=True
  )
  cfg.rewards = {
    "track_lin_vel_xy_exp": RewardTermCfg(
      func=rpo_mdp.track_lin_vel_xy_body_exp,
      weight=1.25,
      params={"std": 0.5, "command_name": "twist"},
    ),
    # RPO-AMP uses 1.25; raised with the yaw-rate commands above.
    "track_ang_vel_z_exp": RewardTermCfg(
      func=rpo_mdp.track_ang_vel_z_body_exp,
      weight=2.0,
      params={"std": 0.5, "command_name": "twist"},
    ),
    "alive": RewardTermCfg(func=envs_mdp.is_alive, weight=0.15),
    "ang_vel_xy_l2": RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.1),
    "flat_orientation_l2": RewardTermCfg(
      func=envs_mdp.flat_orientation_l2, weight=-1.2
    ),
    "joint_vel_l2": RewardTermCfg(
      func=envs_mdp.joint_vel_l2, weight=-2e-4, params={"asset_cfg": joint_cfg}
    ),
    "joint_acc_l2": RewardTermCfg(
      func=envs_mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": joint_cfg}
    ),
    "action_rate_l2": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=-0.01),
    "joint_pos_limits": RewardTermCfg(func=envs_mdp.joint_pos_limits, weight=-1.0),
    "joint_energy": RewardTermCfg(
      func=rpo_mdp.energy, weight=-1e-4, params={"asset_cfg": joint_cfg}
    ),
    "joint_torques_l2": RewardTermCfg(
      func=envs_mdp.joint_torques_l2, weight=-1e-5, params={"asset_cfg": actuator_cfg}
    ),
    "feet_slide": RewardTermCfg(
      func=rpo_mdp.feet_slide_root_frame,
      weight=-0.1,
      params={"sensor_name": "feet_ground_contact", "asset_cfg": foot_bodies},
    ),
    "sound_suppression": RewardTermCfg(
      func=rpo_mdp.sound_suppression,
      weight=-5e-5,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "asset_cfg": foot_bodies,
      },
    ),
    # RPO-AMP uses 0.05; raised so the stance width holds at running speed.
    "feet_distance_y": RewardTermCfg(
      func=rpo_mdp.body_distance_y,
      weight=0.5,
      params={"asset_cfg": foot_bodies, "min": 0.14, "max": 0.50},
    ),
    "undesired_contacts": RewardTermCfg(
      func=rpo_mdp.undesired_contacts,
      weight=-10.0,
      params={"sensor_name": "body_contact"},
    ),
    # Not in RPO-AMP (taken from RPO-Flat). The v4 policy shuffled whenever it moved
    # slowly or in place: 77-94% double support and 1.4-2.2 cm foot clearance while
    # turning, ~2 cm at 0.5 m/s and sideways. Both terms are gated by a nonzero
    # command (yaw included), so standing is untouched; feet_height only counts a
    # threshold, so it does not push the already high running swing any higher.
    # Weight 1.0 / cap 0.4 s (v5) turned slow motion into a march: 11-14 cm swing,
    # 0.7-1.5 Hz cadence and twice the turning power, since a longer flight paid more.
    "feet_air_time": RewardTermCfg(
      func=rpo_mdp.feet_air_time_positive_biped,
      weight=0.5,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "threshold": 0.25,
      },
    ),
    # Upper bound to feet_height's 4 cm floor: penalizes each landing's peak swing
    # height away from 8 cm (squared, relative), whatever the speed.
    "feet_swing_height": RewardTermCfg(
      func=mdp.feet_swing_height,
      weight=-0.5,
      params={
        "sensor_name": "feet_ground_contact",
        "height_sensor_name": "foot_height_scan",
        "target_height": 0.08,
        "command_name": "twist",
        "command_threshold": 0.05,
      },
    ),
    "feet_height": RewardTermCfg(
      func=rpo_mdp.feet_height,
      weight=0.5,
      params={
        "sensor_name": "feet_ground_contact",
        "height_sensor_name": "foot_height_scan",
        "command_name": "twist",
        "threshold": 0.04,
      },
    ),
    # Not in RPO-AMP. The v2 run (style lerp 0.5, scale 2.0) learned to stand still
    # under lateral, backward and from-rest 2 m/s commands, collecting the standing
    # demos' style reward instead; this makes that optimum strictly worse.
    "stall": RewardTermCfg(
      func=mdp.stall_penalty,
      weight=-3.0,
      params={
        "command_name": "twist",
        "command_threshold": 0.15,
        "speed_threshold": 0.3,
      },
    ),
    # The v6 policy answered a 0.5 rad/s yaw command by twisting the torso 13 deg
    # with both feet planted. RPO-Flat's torso deviation term (RPO-AMP has none) and
    # a yaw twin of the stall penalty close that option.
    "yaw_stall": RewardTermCfg(
      func=rpo_mdp.yaw_stall_penalty,
      weight=-2.0,
      params={
        "command_name": "twist",
        "command_threshold": 0.2,
        "rate_threshold": 0.4,
      },
    ),
    "joint_deviation_torso": RewardTermCfg(
      func=mdp.joint_deviation_l1,
      weight=-1.0,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=("torso_joint",))},
    ),
    # Ankle motor load. At 0.5 m/s the v7 policy ran the ankle-pitch DM-J4340P at
    # ~15 Nm RMS (1.8x its 2.5 A rated current, ~26 W copper loss each) and spent
    # ~19% of the time at the 27 Nm peak. Penalize the estimated copper loss and the
    # torque above the continuous rating; hips and knees (DM-J10010L) run at
    # 2-42% of rated and can take the load.
    # Halved from -0.01 (v8), which drove the ankles almost passive (2 Nm RMS):
    # the policy then fell walking backwards at 0.5 m/s and crouched to load the
    # knees instead. With leg_copper_loss below every watt now costs the same.
    "ankle_copper_loss": RewardTermCfg(
      func=rpo_mdp.actuator_copper_loss,
      weight=-0.005,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", actuator_names=RPO_ANKLE_ACTUATORS, preserve_order=True
        ),
        "torque_constant": J4340P_TORQUE_CONSTANT,
        "phase_resistance": J4340P_PHASE_RESISTANCE,
      },
    ),
    "leg_copper_loss": RewardTermCfg(
      func=rpo_mdp.actuator_copper_loss,
      weight=-0.005,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", actuator_names=RPO_LEG_ACTUATORS, preserve_order=True
        ),
        "torque_constant": J10010L_TORQUE_CONSTANT,
        "phase_resistance": J10010L_PHASE_RESISTANCE,
      },
    ),
    # v8 crouched (0.715 m at 0.5 m/s, 0.60 m at 2 m/s) to carry the load on bent
    # knees; hold the base near a walking height instead.
    "base_height": RewardTermCfg(
      func=mdp.base_height_l2,
      weight=-20.0,
      params={"target_height": 0.72},
    ),
    "ankle_torque_over_rated": RewardTermCfg(
      func=rpo_mdp.actuator_torque_over_rated,
      weight=-0.01,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", actuator_names=RPO_ANKLE_ACTUATORS, preserve_order=True
        ),
        "rated_torque": J4340P_RATED_TORQUE,
      },
    ),
    "leg_collision": RewardTermCfg(
      func=mdp.self_collision_cost,
      weight=-1.0,
      params={"sensor_name": "leg_collision", "force_threshold": 1.0},
    ),
  }

  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "illegal_contact": TerminationTermCfg(
      func=mdp.illegal_contact,
      params={"sensor_name": "illegal_contact", "force_threshold": 1.0},
    ),
    "base_height": TerminationTermCfg(
      func=envs_mdp.root_height_below_minimum, params={"minimum_height": 0.2}
    ),
    "bad_orientation": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": math.radians(60.0)}
    ),
  }
  cfg.curriculum = {}
  cfg.metrics["leg_copper_loss_w"] = MetricsTermCfg(
    func=rpo_mdp.actuator_copper_loss,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot", actuator_names=RPO_LEG_ACTUATORS, preserve_order=True
      ),
      "torque_constant": J10010L_TORQUE_CONSTANT,
      "phase_resistance": J10010L_PHASE_RESISTANCE,
    },
  )
  cfg.metrics["ankle_copper_loss_w"] = MetricsTermCfg(
    func=rpo_mdp.actuator_copper_loss,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot", actuator_names=RPO_ANKLE_ACTUATORS, preserve_order=True
      ),
      "torque_constant": J4340P_TORQUE_CONSTANT,
      "phase_resistance": J4340P_PHASE_RESISTANCE,
    },
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)

  return cfg
