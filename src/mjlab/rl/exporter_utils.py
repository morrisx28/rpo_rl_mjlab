"""Shared utilities for ONNX policy export across RL tasks."""

import onnx
import torch
from rsl_rl.modules.distribution import BetaDistribution, GaussianDistribution

from mjlab.actuator import IdealPdActuator
from mjlab.actuator.actuator import TransmissionType
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionAction
from mjlab.rl.cts import CTSActorModel
from mjlab.rl.distributions import TailExpandedBetaDistribution

MetadataValue = list | str | float | int

# Policy attributes which describe the deployable graph rather than the training-only
# branches.  Adaptation models can expose any of these as properties without teaching
# the task runner about each concrete policy class.
_DEPLOYMENT_METADATA_FIELDS = (
  "adaptation_method",
  "policy_architecture",
  "actor_history_length",
  "actor_observation_dim",
  "action_distribution",
)


def list_to_csv_str(
  arr, *, decimals: int = 3, delimiter: str = ",", sub_delimiter: str = ";"
) -> str:
  """Convert list to CSV string with specified decimal precision.

  Elements that are themselves sequences (e.g. a per-dimension scale or a
  [min, max] clip range) are joined with `sub_delimiter` instead of being
  `str()`-formatted, which would otherwise embed a second, ambiguous set of
  commas inside the top-level comma-delimited string.
  """
  fmt = f"{{:.{decimals}f}}"

  def format_scalar(x) -> str:
    return fmt.format(x) if isinstance(x, (int, float)) else str(x)

  def format_entry(x) -> str:
    if isinstance(x, (list, tuple)):
      return sub_delimiter.join(format_scalar(v) for v in x)
    return format_scalar(x)

  return delimiter.join(format_entry(x) for x in arr)


def get_base_metadata(
  env: ManagerBasedRlEnv,
  run_path: str,
  action_clip: float | None = None,
) -> dict[str, MetadataValue]:
  """Get base metadata common to all RL policy exports.

  Args:
    env: The RL environment.
    run_path: W&B run path or other identifier.

  Returns:
    Dictionary of metadata fields that are common across all tasks.
  """
  robot: Entity = env.scene["robot"]
  joint_action = env.action_manager.get_term("joint_pos")
  assert isinstance(joint_action, JointPositionAction)
  # Build mapping from joint name to actuator ID for natural joint order.
  # Each spec actuator controls exactly one joint (via its target field).
  joint_name_to_ctrl_id = {}
  for actuator in robot.spec.actuators:
    joint_name = actuator.target.split("/")[-1]
    joint_name_to_ctrl_id[joint_name] = actuator.id
  # Get actuator IDs in natural joint order (same order as robot.joint_names).
  ctrl_ids_natural = [
    joint_name_to_ctrl_id[jname]
    for jname in robot.joint_names  # global joint order
    if jname in joint_name_to_ctrl_id  # skip non-actuated joints
  ]
  joint_stiffness = env.sim.mj_model.actuator_gainprm[ctrl_ids_natural, 0]
  joint_damping = -env.sim.mj_model.actuator_biasprm[ctrl_ids_natural, 2]
  # Software PD uses torque motors whose XML gain/bias are 1/0, not kp/kd.
  # Export the nominal control law, never the current per-environment DR sample.
  actuated_joint_names = [
    name for name in robot.joint_names if name in joint_name_to_ctrl_id
  ]
  joint_metadata_indices = {
    name: index for index, name in enumerate(actuated_joint_names)
  }
  for actuator in robot.actuators:
    if not isinstance(actuator, IdealPdActuator):
      continue
    if actuator.transmission_type != TransmissionType.JOINT:
      continue
    assert actuator.default_stiffness is not None
    assert actuator.default_damping is not None
    stiffness = actuator.default_stiffness[0].detach().cpu().tolist()
    damping = actuator.default_damping[0].detach().cpu().tolist()
    for target, kp, kd in zip(actuator.target_names, stiffness, damping, strict=True):
      index = joint_metadata_indices.get(target)
      if index is not None:
        joint_stiffness[index] = kp
        joint_damping[index] = kd
  observation_term_scale: list = []
  observation_term_flatten_history_dim: list = []
  observation_term_history_length: list = []
  observation_term_clip: list = []
  observation_names = env.observation_manager.active_terms["actor"]

  for active_term in observation_names:
    cfg = env.observation_manager.get_term_cfg("actor", active_term)

    if cfg.scale is None:
      observation_term_scale.append(1.0)
    else:
      raw_scale = cfg.scale
      scale = (
        raw_scale.cpu().tolist() if isinstance(raw_scale, torch.Tensor) else raw_scale
      )
      observation_term_scale.append(scale)

    raw_clip = cfg.clip
    if raw_clip is None:
      observation_term_clip.append([float("-inf"), float("inf")])
    else:
      observation_term_clip.append(list(raw_clip))

    observation_term_flatten_history_dim.append(cfg.flatten_history_dim)
    observation_term_history_length.append(cfg.history_length)

  metadata: dict[str, MetadataValue] = {
    "run_path": run_path,
    "joint_names": list(robot.joint_names),
    "joint_stiffness": joint_stiffness.tolist(),
    "joint_damping": joint_damping.tolist(),
    "default_joint_pos": robot.data.default_joint_pos[0].cpu().tolist(),
    "command_names": list(env.command_manager.active_terms),
    "observation_names": observation_names,
    "observation_terms_scale": observation_term_scale,
    "observation_terms_flatten_history_dim": observation_term_flatten_history_dim,
    "observation_terms_history_length": observation_term_history_length,
    "observation_terms_clip": observation_term_clip,
    "action_scale": joint_action._scale[0].cpu().tolist()
    if isinstance(joint_action._scale, torch.Tensor)
    else joint_action._scale,
  }
  if action_clip is not None:
    metadata["action_clip"] = action_clip
  return metadata


def get_policy_metadata(policy: object) -> dict[str, MetadataValue]:
  """Describe policy-specific pieces retained by the deployable ONNX graph.

  New policy families expose deployment metadata as read-only attributes.  Keeping
  the discovery here lets both automatic checkpoint export and the named-checkpoint
  utility produce the same metadata without importing every policy implementation.
  The explicit CTS fallback preserves metadata for older ``CTSActorModel`` objects,
  which predate that attribute contract.
  """
  metadata: dict[str, MetadataValue] = {}
  estimator = getattr(policy, "estimator", None)
  if estimator is not None and hasattr(estimator, "encoder_type"):
    metadata["him_estimator_encoder"] = str(estimator.encoder_type)

  if isinstance(policy, CTSActorModel):
    metadata["adaptation_method"] = "cts_student"
    metadata["cts_latent_dim"] = policy.latent_dim

  distribution = getattr(policy, "distribution", None)
  if isinstance(distribution, TailExpandedBetaDistribution):
    metadata["action_distribution"] = "tail_expanded_beta"
    metadata["action_distribution_range"] = list(distribution.action_range)
    metadata["action_distribution_inner_range"] = list(distribution.inner_action_range)
    metadata["action_distribution_expansion_power"] = distribution.expansion_power
  elif isinstance(distribution, BetaDistribution):
    action_range = getattr(distribution, "action_range", None)
    if (
      not isinstance(action_range, tuple)
      or len(action_range) != 2
      or not all(isinstance(value, (int, float)) for value in action_range)
    ):
      raise TypeError("Beta policy must expose a numeric two-value action_range")
    metadata["action_distribution"] = "beta"
    metadata["action_distribution_range"] = list(action_range)
  elif isinstance(distribution, GaussianDistribution):
    metadata["action_distribution"] = "gaussian"

  for field_name in _DEPLOYMENT_METADATA_FIELDS:
    value = getattr(policy, field_name, None)
    if value is not None:
      if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise TypeError(
          f"Policy metadata attribute {field_name!r} must be str/int/float, "
          f"got {type(value).__name__}"
        )
      metadata[field_name] = value
  return metadata


def attach_metadata_to_onnx(onnx_path: str, metadata: dict[str, MetadataValue]) -> None:
  """Attach metadata to an ONNX model file.

  Args:
    onnx_path: Path to the ONNX model file.
    metadata: Dictionary of metadata key-value pairs to attach.
  """
  model = onnx.load(onnx_path)

  for k, v in metadata.items():
    entry = onnx.StringStringEntryProto()
    entry.key = k
    entry.value = list_to_csv_str(v) if isinstance(v, list) else str(v)
    model.metadata_props.append(entry)

  onnx.save(model, onnx_path)
