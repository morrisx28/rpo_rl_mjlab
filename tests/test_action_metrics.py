from types import SimpleNamespace
from typing import Any

import pytest
import torch

from mjlab.envs.mdp.metrics import (
  action_saturation,
  diagonal_support,
  mean_action_magnitude,
  minimum_lateral_stance_width,
  root_pitch_angle,
  root_roll_angle,
  single_side_support,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz


def _env_with_actions(actions: torch.Tensor) -> Any:
  return SimpleNamespace(action_manager=SimpleNamespace(action=actions))


def _mock_env(**kwargs: Any) -> Any:
  return SimpleNamespace(**kwargs)


def test_action_magnitude_and_saturation() -> None:
  env = _env_with_actions(
    torch.tensor(
      [
        [0.0, -0.5, 0.99, -1.0],
        [0.1, 0.2, 0.3, 0.4],
      ]
    )
  )

  assert torch.allclose(mean_action_magnitude(env), torch.tensor([0.6225, 0.25]))
  assert torch.allclose(action_saturation(env), torch.tensor([0.5, 0.0]))


@pytest.mark.parametrize("threshold", [0.0, -0.1])
def test_action_saturation_rejects_invalid_threshold(threshold: float) -> None:
  env = _env_with_actions(torch.zeros(1, 2))
  with pytest.raises(ValueError, match="threshold"):
    action_saturation(env, threshold=threshold)


def test_action_saturation_supports_expanded_policy_bounds() -> None:
  env = _env_with_actions(torch.tensor([[1.9, 2.0, -2.1, 0.0]]))
  torch.testing.assert_close(
    action_saturation(env, threshold=1.96), torch.tensor([0.5])
  )


def test_root_roll_angle_ignores_pitch_and_yaw() -> None:
  roll = torch.tensor([0.0, 0.2, -0.3])
  pitch = torch.tensor([0.4, -0.2, 0.1])
  yaw = torch.tensor([1.0, -0.5, 0.8])
  asset = SimpleNamespace(
    data=SimpleNamespace(
      root_link_quat_w=quat_from_euler_xyz(roll, pitch, yaw),
      gravity_vec_w=torch.tensor([0.0, 0.0, -1.0]).expand(3, 3),
    )
  )
  env = _mock_env(scene={"robot": asset})

  torch.testing.assert_close(root_roll_angle(env), torch.abs(roll))


def test_root_pitch_angle_ignores_roll_and_yaw() -> None:
  roll = torch.tensor([0.0, 0.2, -0.3])
  pitch = torch.tensor([0.4, -0.2, 0.1])
  yaw = torch.tensor([1.0, -0.5, 0.8])
  asset = SimpleNamespace(
    data=SimpleNamespace(
      root_link_quat_w=quat_from_euler_xyz(roll, pitch, yaw),
      gravity_vec_w=torch.tensor([0.0, 0.0, -1.0]).expand(3, 3),
    )
  )
  env = _mock_env(scene={"robot": asset})

  torch.testing.assert_close(root_pitch_angle(env), torch.abs(pitch))


def test_single_side_support_is_command_gated() -> None:
  sensor = SimpleNamespace(
    data=SimpleNamespace(
      found=torch.tensor(
        [
          [1, 0, 1, 0],
          [1, 0, 0, 1],
          [1, 0, 1, 0],
        ]
      )
    )
  )
  commands = torch.tensor(
    [
      [0.5, 0.0, 0.0],
      [0.5, 0.0, 0.0],
      [0.0, 0.0, 0.0],
    ]
  )
  env = _mock_env(
    scene={"feet": sensor},
    command_manager=SimpleNamespace(get_command=lambda _: commands),
  )

  result = single_side_support(env, "feet", "twist")

  torch.testing.assert_close(result, torch.tensor([1.0, 0.0, 0.0]))


@pytest.mark.parametrize("order", [("FL", "FR", "RL", "RR"), ("FR", "FL", "RL", "RR")])
def test_support_metrics_resolve_named_feet(order: tuple[str, ...]) -> None:
  # Trot pair A/B, pace left/right, one foot, all feet, flight, uncommanded trot.
  supports = [
    {"FL", "RR"},
    {"FR", "RL"},
    {"FL", "RL"},
    {"FR", "RR"},
    {"FL"},
    set(order),
    set(),
    {"FL", "RR"},
  ]
  sensor = SimpleNamespace(
    primary_names=list(order),
    data=SimpleNamespace(
      found=torch.tensor([[int(n in s) for n in order] for s in supports])
    ),
  )
  commands = torch.zeros(len(supports), 3)
  commands[:-1, 0] = 0.5
  env = _mock_env(
    scene={"feet": sensor},
    command_manager=SimpleNamespace(get_command=lambda _: commands),
  )
  names = ("FL", "FR", "RL", "RR")
  torch.testing.assert_close(
    diagonal_support(env, "feet", "twist", foot_names=names),
    torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
  )
  torch.testing.assert_close(
    single_side_support(env, "feet", "twist", foot_names=names),
    torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
  )
  with pytest.raises(ValueError, match="do not match"):
    diagonal_support(env, "feet", "twist", foot_names=("FL", "FR", "RL", "missing"))


def test_lateral_stance_width_uses_narrower_foot_pair() -> None:
  site_pos_w = torch.tensor(
    [
      [[0.2, 0.1, 0.0], [0.2, -0.1, 0.0], [-0.2, 0.09, 0.0], [-0.2, -0.09, 0.0]],
      [[0.2, 0.05, 0.0], [0.2, -0.05, 0.0], [-0.2, 0.12, 0.0], [-0.2, -0.12, 0.0]],
    ]
  )
  asset = SimpleNamespace(
    data=SimpleNamespace(
      site_pos_w=site_pos_w,
      root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(2, 4),
    )
  )
  env = _mock_env(scene={"robot": asset})
  asset_cfg = SceneEntityCfg("robot", site_ids=[0, 1, 2, 3])

  width = minimum_lateral_stance_width(env, asset_cfg)

  torch.testing.assert_close(width, torch.tensor([0.18, 0.10]))


@pytest.mark.parametrize(
  ("metric", "error"),
  [
    ("support", "exactly four"),
    ("stance", "four sites"),
  ],
)
def test_lateral_metrics_require_four_feet(metric: str, error: str) -> None:
  if metric == "support":
    sensor = SimpleNamespace(data=SimpleNamespace(found=torch.ones(1, 3)))
    env = _mock_env(
      scene={"feet": sensor},
      command_manager=SimpleNamespace(
        get_command=lambda _: torch.tensor([[0.5, 0.0, 0.0]])
      ),
    )
    with pytest.raises(ValueError, match=error):
      single_side_support(env, "feet", "twist")
  else:
    asset = SimpleNamespace(
      data=SimpleNamespace(
        site_pos_w=torch.zeros(1, 3, 3),
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
      )
    )
    env = _mock_env(scene={"robot": asset})
    with pytest.raises(ValueError, match=error):
      minimum_lateral_stance_width(env, SceneEntityCfg("robot", site_ids=[0, 1, 2]))
