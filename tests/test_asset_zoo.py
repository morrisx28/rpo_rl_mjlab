import mujoco

from mjlab.asset_zoo.robots import get_rpo_robot_cfg
from mjlab.entity import Entity


def test_rpo_robot_compiles() -> None:
  """The Roboparty RPO robot compiles without errors."""
  assert isinstance(Entity(get_rpo_robot_cfg()).compile(), mujoco.MjModel)
