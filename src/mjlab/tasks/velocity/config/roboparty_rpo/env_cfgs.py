"""Roboparty RPO velocity environment configuration.

A port of roboparty_train's ``RPO-Flat`` task (``robolab/tasks/direct/base``):
GRAVEL terrain, heading commands, 10-frame proprioceptive history, the RPO reward
set and its domain randomization. Arm terms are dropped since this model has no
arms. Every robot-specific dict is rebuilt here, so nothing from the shared base
config leaks in and nothing here affects other tasks.
"""

import copy
import math

from mjlab.asset_zoo.robots.roboparty_rpo import (
  RPO_ACTION_SCALE,
  RPO_FOOT_BODY_NAMES,
  RPO_FOOT_GEOM_NAMES,
  RPO_FOOT_SITE_NAMES,
  RPO_JOINT_NAMES,
  get_rpo_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  GridPatternCfg,
  ObjRef,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.config.roboparty_rpo import _mdp as rpo_mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.config import GRAVEL_TERRAINS_CFG
from mjlab.utils.noise import UniformNoiseCfg as Unoise

BASE_BODY_NAME = "base_link"
TORSO_BODY_NAME = "torso_link"
KNEE_BODY_NAMES = ("left_knee_link", "right_knee_link")
LEG_LINK_BODY_NAMES = (r"left_.*_link", r"right_.*_link")

# The reference reads its foot scanners from the ankle-roll origin, 0.045 m above
# the sole, minus ``ankle_height`` = 0.04. The foot sites sit on the sole, so the
# same clearance is the site clearance plus 0.005 m.
FOOT_HEIGHT_OFFSET = 0.045 - 0.04

RPO_HISTORY_LENGTH = 10
"""Stacked frames for the actor and critic, as in RPO's ``frame_stack``.

The policy reorders this history time-major (see ``_model.py``); the network
widths in ``rl_cfg.py`` rely on every term in a group sharing this length.
"""

# Push and reset root velocity ranges shared by RPO's reset and interval events.
ROOT_VELOCITY_RANGE = {
  "x": (-0.5, 0.5),
  "y": (-0.5, 0.5),
  "z": (-0.2, 0.2),
  "roll": (-0.52, 0.52),
  "pitch": (-0.52, 0.52),
  "yaw": (-0.78, 0.78),
}


def roboparty_rpo_gravel_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the Roboparty RPO velocity task on RPO-Flat's gravel terrain."""
  cfg = make_velocity_env_cfg()

  # Collision geoms are boxes and capsules, so the small G1-flat CCD budget is
  # enough; the rough-terrain 500 iterations sizes an EPA buffer that does not
  # fit in GPU memory at 4096 envs.
  cfg.sim.nconmax = 70
  cfg.sim.njmax = 500
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64

  cfg.scene.entities = {"robot": get_rpo_robot_cfg()}
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=copy.deepcopy(GRAVEL_TERRAINS_CFG),
    max_init_terrain_level=5,
  )

  ##
  # Sensors.
  ##

  foot_height_scan = TerrainHeightSensorCfg(
    name="foot_height_scan",
    frame=tuple(
      ObjRef(type="site", name=name, entity="robot") for name in RPO_FOOT_SITE_NAMES
    ),
    pattern=GridPatternCfg(size=(0.12, 0.04), resolution=0.01),
    ray_alignment="yaw",
    max_distance=1.0,
    exclude_parent_body=True,
    include_geom_groups=(0,),
    reduction="mean",
  )
  feet_ground_contact = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="body", pattern=RPO_FOOT_BODY_NAMES, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
    history_length=4,
  )
  # Every collidable body except the feet (RPO: ``(?!.*ankle_roll.*).*``).
  body_contact = ContactSensorCfg(
    name="body_contact",
    primary=ContactMatch(
      mode="body",
      pattern=(
        BASE_BODY_NAME,
        TORSO_BODY_NAME,
        r".*_thigh_(yaw|roll|pitch)_link",
        r".*_knee_link",
      ),
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    history_length=4,
  )
  illegal_contact = ContactSensorCfg(
    name="illegal_contact",
    primary=ContactMatch(
      mode="body",
      pattern=(TORSO_BODY_NAME, r".*_thigh_(yaw|roll)_link"),
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (
    foot_height_scan,
    feet_ground_contact,
    body_contact,
    illegal_contact,
  )

  ##
  # Commands.
  ##

  cfg.commands["twist"] = UniformVelocityCommandCfg(
    entity_name="robot",
    resampling_time_range=(10.0, 10.0),
    rel_standing_envs=0.2,
    rel_heading_envs=1.0,
    rel_forward_envs=0.0,
    heading_command=True,
    heading_control_stiffness=0.5,
    debug_vis=True,
    ranges=UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(-0.6, 1.0),
      lin_vel_y=(-0.5, 0.5),
      ang_vel_z=(-1.57, 1.57),
      heading=(-math.pi, math.pi),
    ),
  )
  cfg.commands["twist"].viz.z_offset = 1.0

  ##
  # Actions.
  ##

  cfg.actions["joint_pos"] = JointPositionActionCfg(
    entity_name="robot",
    actuator_names=RPO_JOINT_NAMES,
    scale=RPO_ACTION_SCALE,
    use_default_offset=True,
    preserve_order=True,
  )

  ##
  # Observations.
  ##

  joint_cfg = SceneEntityCfg("robot", joint_names=RPO_JOINT_NAMES, preserve_order=True)
  actuator_cfg = SceneEntityCfg(
    "robot", actuator_names=list(RPO_JOINT_NAMES), preserve_order=True
  )

  # Per-frame actor layout follows RPO: ang_vel, gravity, command, joint_pos,
  # joint_vel, last_action (48 wide), stacked over 10 frames.
  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      noise=Unoise(n_min=-0.2, n_max=0.2),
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
    **{
      name: ObservationTermCfg(func=term.func, params=dict(term.params))
      for name, term in actor_terms.items()
    },
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_vel"},
    ),
    "foot_contact": ObservationTermCfg(
      func=mdp.foot_contact,
      params={"sensor_name": "feet_ground_contact"},
    ),
    "foot_contact_forces": ObservationTermCfg(
      func=mdp.foot_contact_forces,
      params={"sensor_name": "feet_ground_contact"},
    ),
    "foot_air_time": ObservationTermCfg(
      func=mdp.foot_air_time,
      params={"sensor_name": "feet_ground_contact"},
    ),
    "foot_height": ObservationTermCfg(
      func=mdp.foot_height,
      params={"sensor_name": "foot_height_scan"},
      clip=(0.0, 1.0),
    ),
    "joint_acc": ObservationTermCfg(
      func=mdp.joint_acc,
      params={"asset_cfg": joint_cfg},
      clip=(-100.0, 100.0),
    ),
    "joint_torques": ObservationTermCfg(
      func=mdp.joint_torques,
      params={"asset_cfg": actuator_cfg},
      clip=(-100.0, 100.0),
    ),
  }
  for group, terms in (("actor", actor_terms), ("critic", critic_terms)):
    cfg.observations[group].terms = terms
    cfg.observations[group].history_length = RPO_HISTORY_LENGTH
    cfg.observations[group].flatten_history_dim = True

  ##
  # Events.
  ##

  cfg.events = {
    # Startup randomization.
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
        "alpha_range": (0.5 * math.log(0.9), 0.5 * math.log(1.1)),
      },
    ),
    "base_mass": EventTermCfg(
      mode="startup",
      func=dr.body_mass,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", body_names=(BASE_BODY_NAME, TORSO_BODY_NAME)
        ),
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
        "ranges": {0: (-0.025, 0.025), 1: (-0.025, 0.025), 2: (-0.05, 0.05)},
      },
    ),
    "actuator_gains": EventTermCfg(
      mode="startup",
      func=dr.pd_gains,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "kp_range": (0.9, 1.1),
        "kd_range": (0.9, 1.1),
        "operation": "scale",
      },
    ),
    "joint_armature": EventTermCfg(
      mode="startup",
      func=dr.joint_armature,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=RPO_JOINT_NAMES),
        "operation": "scale",
        "ranges": (0.5, 1.5),
      },
    ),
    # Reset.
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
          "z": (0.02, 0.06),
          "yaw": (-3.14, 3.14),
        },
        "velocity_range": dict(ROOT_VELOCITY_RANGE),
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_scale,
      mode="reset",
      params={
        "position_scale_range": (0.5, 1.5),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    # Must follow the joint reset: seed the delayed PD targets with the reset pose.
    "initialize_position_targets": EventTermCfg(
      func=rpo_mdp.initialize_position_targets,
      mode="reset",
    ),
    # Interval.
    "push_robot": EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(10.0, 15.0),
      params={"velocity_range": dict(ROOT_VELOCITY_RANGE)},
    ),
  }

  ##
  # Rewards.
  ##

  foot_bodies = SceneEntityCfg(
    "robot", body_names=RPO_FOOT_BODY_NAMES, preserve_order=True
  )
  cfg.rewards = {
    "track_lin_vel_xy_exp": RewardTermCfg(
      func=rpo_mdp.track_lin_vel_xy_yaw_frame_exp,
      weight=1.0,
      params={"std": 0.5, "command_name": "twist"},
    ),
    "track_ang_vel_z_exp": RewardTermCfg(
      func=rpo_mdp.track_ang_vel_z_world_exp,
      weight=1.0,
      params={"std": 0.5, "command_name": "twist"},
    ),
    "lin_vel_z_l2": RewardTermCfg(func=rpo_mdp.lin_vel_z_l2, weight=-0.2),
    "ang_vel_xy_l2": RewardTermCfg(func=rpo_mdp.ang_vel_xy_l2, weight=-0.1),
    "energy": RewardTermCfg(
      func=rpo_mdp.energy, weight=-1e-4, params={"asset_cfg": joint_cfg}
    ),
    "joint_torques_l2": RewardTermCfg(
      func=envs_mdp.joint_torques_l2, weight=-1e-5, params={"asset_cfg": actuator_cfg}
    ),
    "joint_vel_l2": RewardTermCfg(
      func=envs_mdp.joint_vel_l2, weight=-2e-4, params={"asset_cfg": joint_cfg}
    ),
    "dof_acc_l2": RewardTermCfg(
      func=envs_mdp.joint_acc_l2, weight=-2.5e-7, params={"asset_cfg": joint_cfg}
    ),
    "action_rate_l2": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=-2e-2),
    "action_smoothness_l2": RewardTermCfg(func=envs_mdp.action_acc_l2, weight=-2e-2),
    "undesired_contacts": RewardTermCfg(
      func=rpo_mdp.undesired_contacts,
      weight=-1.0,
      params={"sensor_name": "body_contact"},
    ),
    "flat_orientation_l2": RewardTermCfg(
      func=envs_mdp.flat_orientation_l2, weight=-1.0
    ),
    "termination_penalty": RewardTermCfg(func=envs_mdp.is_terminated, weight=-200.0),
    "feet_air_time": RewardTermCfg(
      func=rpo_mdp.feet_air_time_positive_biped,
      weight=0.25,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "threshold": 0.4,
      },
    ),
    "feet_slide": RewardTermCfg(
      func=rpo_mdp.feet_slide,
      weight=-0.3,
      params={"sensor_name": "feet_ground_contact", "asset_cfg": foot_bodies},
    ),
    "feet_force": RewardTermCfg(
      func=rpo_mdp.body_force,
      weight=-3e-3,
      params={
        "sensor_name": "feet_ground_contact",
        "threshold": 500.0,
        "max_reward": 400.0,
      },
    ),
    "feet_distance": RewardTermCfg(
      func=rpo_mdp.body_distance_y,
      weight=0.1,
      params={"asset_cfg": foot_bodies, "min": 0.16, "max": 0.50},
    ),
    "knee_distance": RewardTermCfg(
      func=rpo_mdp.body_distance_y,
      weight=0.1,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", body_names=KNEE_BODY_NAMES, preserve_order=True
        ),
        "min": 0.18,
        "max": 0.35,
      },
    ),
    "feet_stumble": RewardTermCfg(
      func=rpo_mdp.feet_stumble,
      weight=-1.0,
      params={"sensor_name": "feet_ground_contact"},
    ),
    "feet_orientation_l2": RewardTermCfg(
      func=rpo_mdp.body_orientation_l2,
      weight=-0.1,
      params={"asset_cfg": foot_bodies},
    ),
    "dof_pos_limits": RewardTermCfg(func=envs_mdp.joint_pos_limits, weight=-1.0),
    "joint_deviation_hip": RewardTermCfg(
      func=mdp.joint_deviation_l1,
      weight=-0.03,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=(r".*_thigh_yaw_joint", r".*_thigh_roll_joint")
        )
      },
    ),
    "joint_deviation_torso": RewardTermCfg(
      func=mdp.joint_deviation_l1,
      weight=-1.0,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=("torso_joint",))},
    ),
    "joint_deviation_legs": RewardTermCfg(
      func=mdp.joint_deviation_l1,
      weight=-0.01,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot",
          joint_names=(
            r".*_thigh_pitch_joint",
            r".*_knee_joint",
            r".*_ankle_pitch_joint",
            r".*_ankle_roll_joint",
          ),
        )
      },
    ),
    "feet_contact_without_cmd": RewardTermCfg(
      func=rpo_mdp.feet_contact_without_cmd,
      weight=0.1,
      params={"sensor_name": "feet_ground_contact", "command_name": "twist"},
    ),
    "upward": RewardTermCfg(func=rpo_mdp.upward, weight=0.4),
    "stand_still": RewardTermCfg(
      func=rpo_mdp.stand_still,
      weight=-0.2,
      params={
        "command_name": "twist",
        "pos_weight": 1.0,
        "vel_weight": 0.04,
        "asset_cfg": joint_cfg,
      },
    ),
    "feet_height": RewardTermCfg(
      func=rpo_mdp.feet_height,
      weight=0.2,
      params={
        "sensor_name": "feet_ground_contact",
        "height_sensor_name": "foot_height_scan",
        "command_name": "twist",
        "threshold": 0.02,
        "height_offset": FOOT_HEIGHT_OFFSET,
      },
    ),
  }

  ##
  # Terminations and curriculum.
  ##

  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "illegal_contact": TerminationTermCfg(
      func=mdp.illegal_contact,
      params={"sensor_name": "illegal_contact", "force_threshold": 1.0},
    ),
    "out_of_terrain_bounds": TerminationTermCfg(
      func=mdp.out_of_terrain_bounds,
      time_out=True,
    ),
  }
  cfg.curriculum = {}

  cfg.viewer.body_name = BASE_BODY_NAME

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )
    assert cfg.scene.terrain.terrain_generator is not None
    cfg.scene.terrain.terrain_generator.num_cols = 5
    cfg.scene.terrain.terrain_generator.num_rows = 5
    cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg
