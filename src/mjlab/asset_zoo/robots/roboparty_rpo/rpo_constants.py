"""Roboparty RPO (13-DoF legs + torso yaw) constants.

Actuator gains, limits, delay and default pose follow ``RPO_CFG`` in
roboparty_train (``robolab/assets/robots/roboparty.py``), with the arm joints
removed since this model has none.
"""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import IdealPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

RPO_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "roboparty_rpo" / "xmls" / "rpo.xml"
)
assert RPO_XML.exists()


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(RPO_XML))


# MJCF (depth-first) joint order, also used for the policy action/observation order.
RPO_JOINT_NAMES = (
  "left_thigh_yaw_joint",
  "left_thigh_roll_joint",
  "left_thigh_pitch_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_thigh_yaw_joint",
  "right_thigh_roll_joint",
  "right_thigh_pitch_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "torso_joint",
)
RPO_FOOT_SITE_NAMES = ("left_foot", "right_foot")
RPO_FOOT_GEOM_NAMES = ("left_foot_collision", "right_foot_collision")
RPO_FOOT_BODY_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")

##
# Actuator config.
##


# roboparty_train uses DelayedPDActuatorCfg with a 0-2 physics-step delay. The
# sampled lag is held for an episode-scale period instead of every step.
def _delayed_pd(
  target_names_expr: tuple[str, ...],
  stiffness: float,
  damping: float,
  effort_limit: float,
) -> IdealPdActuatorCfg:
  return IdealPdActuatorCfg(
    target_names_expr=target_names_expr,
    stiffness=stiffness,
    damping=damping,
    effort_limit=effort_limit,
    armature=0.01,
    delay_min_lag=0,
    delay_max_lag=2,
    delay_update_period=100_000,
    delay_per_env_phase=False,
  )


RPO_ACTUATOR_HIP = _delayed_pd((r".*_thigh_(yaw|roll|pitch)_joint",), 100.0, 3.3, 120.0)
RPO_ACTUATOR_KNEE_TORSO = _delayed_pd(
  (".*_knee_joint", "torso_joint"), 150.0, 5.0, 120.0
)
RPO_ACTUATOR_ANKLE = _delayed_pd((r".*_ankle_(pitch|roll)_joint",), 40.0, 2.0, 27.0)

RPO_ACTION_SCALE = 0.25

##
# Keyframe config.
##

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.75),
  joint_pos={
    ".*_thigh_pitch_joint": -0.1,
    ".*_knee_joint": 0.3,
    ".*_ankle_pitch_joint": -0.2,
    ".*": 0.0,
  },
  joint_vel={".*": 0.0},
)

##
# Collision config.
##

_FOOT_REGEX = r"^(left|right)_foot_collision$"

# Robot geoms collide with the terrain only (no self-collision), as in the
# collision-primitive layout of the MJCF. Feet get condim=3 and priority.
RPO_COLLISION_CFG = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=0,
  conaffinity=1,
  condim={_FOOT_REGEX: 3, ".*_collision": 1},
  priority={_FOOT_REGEX: 1},
  friction={_FOOT_REGEX: (1.0,)},
)

##
# Final config.
##

RPO_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(RPO_ACTUATOR_HIP, RPO_ACTUATOR_KNEE_TORSO, RPO_ACTUATOR_ANKLE),
  soft_joint_pos_limit_factor=0.9,
)


def get_rpo_robot_cfg() -> EntityCfg:
  """Return a fresh Roboparty RPO robot configuration."""
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(RPO_COLLISION_CFG,),
    spec_fn=get_spec,
    articulation=RPO_ARTICULATION,
    sort_actuators=True,
  )


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity import Entity

  robot = Entity(get_rpo_robot_cfg())
  viewer.launch(robot.spec.compile())
