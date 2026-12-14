"""Export an mjlab velocity policy to a self-contained ONNX graph with exploy.

The exported graph contains observation computation, the actor, and action
processing, and is validated step-by-step against the simulated environment.
It is what the exploy C++ runtime of pineapple_exploy (branch ``rpo``) runs on
the robot, and what ``scripts/sim2sim/exploy_rl.py`` runs in vanilla MuJoCo.

exploy is not a dependency of mjlab. pineapple_exploy's ``export/setup_env.sh``
builds a separate environment from this repository's lock plus exploy:

  MJLAB=$PWD /path/to/pineapple_exploy/export/setup_env.sh
  /path/to/pineapple_exploy/export/.venv/bin/python \\
    scripts/sim2real/exploy_export.py \\
    --task Mjlab-Velocity-Flat-Roboparty-RPO-AMP \\
    --checkpoint logs/rsl_rl/rpo_amp/<run>/model_<n>.pt --output-dir onnx

pineapple_exploy's ``export/pineapple_exploy_export/exporter.py`` is a copy of
this module; keep the two identical.

exploy targets mjlab 1.2. Compared to its reference script, this one also
supports:

* Observation history (``history_length > 0``). mjlab's ``CircularBuffer``
  keeps its write pointer as a Python int and backfills with
  ``torch.where(out=...)``, neither of which survives ONNX tracing. During
  export each buffer is swapped for a shift-register buffer whose full state
  lives in two tensors that are exposed as exploy ``Memory`` components.
* Biased joint positions (``joint_pos_rel(biased=True)``). exploy forwards
  ``joint_pos_biased`` to the simulator data, which bakes it into the graph as
  a constant. On hardware the encoder reading already carries any bias, so the
  traced joint position input is used instead.
* Sensors. exploy's raycaster support reads fields mjlab no longer has. Every
  raycast, terrain-height and contact sensor instead has its data frozen into
  traceable tensors during export, one graph input per field (as
  ``sensor.<kind>.<name>.<field>``); fields no observation reads are pruned.
  Every builtin sensor becomes an input, not only those named ``imu``. RPO's
  gyro ``robot/imu_ang_vel`` becomes
  ``sensor.imu.robot_imu_ang_vel.ang_vel_b_rt_w_in_b``.
* Commands other than ``UniformVelocityCommand``. One-dimensional ones become
  ``cmd.float.<name>``, which the exploy C++ runtime reads through
  ``CommandInterface::floatValue``; others stay ``cmd.<name>``.
* Training command ranges. The play configuration may pin the velocity
  command, so the ranges in the metadata come from the training configuration.
* ``MLPModel`` subclasses whose ``forward`` stays ``MLPModel``'s, such as RPO's
  ``TimeMajorMLPModel``: its time-major reorder is traced with the actor.
* Distillation runners (``Distillation``): the student is exported, and the
  teacher, which export never runs, is replaced by a stub so its ONNX files
  need not exist.
* ``deploy.*`` metadata for the runtime: exact default joint positions, the
  joints each action term drives, task and checkpoint. An export without a
  checkpoint (a randomly initialized actor) records an empty checkpoint, which
  the runtime refuses on the robot.
* Action term state. Terms list the tensors they carry between steps in an
  ``export_memory`` attribute; each becomes a ``Memory`` component.
"""

# exploy lives in a separate environment, not in mjlab's dependencies.
# pyright: reportMissingImports=false

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import re
from collections.abc import Callable
from dataclasses import asdict

import onnx
import torch
from exploy.exporter.core.actor import ExportableActor, add_actor_memory
from exploy.exporter.core.components import Input, Memory, Output
from exploy.exporter.core.context_manager import ContextManager, Group
from exploy.exporter.core.evaluator import evaluate
from exploy.exporter.core.exporter import export_environment_as_onnx
from exploy.exporter.core.session_wrapper import SessionWrapper
from exploy.exporter.frameworks.mjlab import inputs, memory, outputs
from exploy.exporter.frameworks.mjlab.actor import RslRlV5Actor, make_exportable_actor
from exploy.exporter.frameworks.mjlab.entity_data import EntityDataSource
from exploy.exporter.frameworks.mjlab.env import MjlabExportableEnvironment
from rsl_rl.algorithms import PPO, Distillation
from rsl_rl.models import MLPModel, RNNModel
from torch import nn

from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions.actions import BaseAction
from mjlab.managers.action_manager import ActionManager
from mjlab.managers.command_manager import CommandManager, NullCommandManager
from mjlab.managers.observation_manager import ObservationManager
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.sensor import (
  BuiltinSensor,
  ContactSensor,
  RayCastSensor,
  Sensor,
  TerrainHeightSensor,
)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.velocity.mdp import UniformVelocityCommand
from mjlab.utils.buffers import CircularBuffer


def _sanitize(name: str) -> str:
  return re.sub(r"[^a-zA-Z0-9_]", "_", name)


##
# Observation history.
##


class ExportableHistoryBuffer:
  """Trace-friendly stand-in for ``CircularBuffer``.

  History is stored chronologically (oldest first) with shape
  ``(batch, max_len, ...)`` and shifted on every append, so the graph needs no
  write pointer. ``num_pushes`` (saturating at ``max_len``) reproduces
  ``CircularBuffer``'s backfill on the first append after a reset. Both tensors
  are updated in place so exploy can expose them as graph memory; an all-zero
  memory is therefore equivalent to a freshly reset buffer.
  """

  def __init__(self, source: CircularBuffer) -> None:
    self._max_len = source.max_length
    self.history = source.buffer.clone()
    self.num_pushes = source.current_length.to(self.history.dtype)

  @property
  def is_initialized(self) -> bool:
    return True

  @property
  def buffer(self) -> torch.Tensor:
    return self.history

  def append(self, data: torch.Tensor) -> None:
    frame = data.unsqueeze(1)
    shifted = torch.cat((self.history[:, 1:], frame), dim=1)
    first = (self.num_pushes == 0).view(-1, *([1] * (self.history.ndim - 1)))
    # Slice assignment rather than copy_, which the ONNX exporter rejects.
    self.history[:] = torch.where(first, frame.expand_as(self.history), shifted)
    self.num_pushes[:] = (self.num_pushes + 1).clamp(max=self._max_len)

  def reset(self, batch_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if batch_ids is None else batch_ids
    self.history[ids] = 0.0
    self.num_pushes[ids] = 0.0


def install_history_buffers(
  obs_manager: ObservationManager,
) -> dict[str, dict[str, ExportableHistoryBuffer]]:
  """Replace every observation history buffer with an exportable one."""
  installed: dict[str, dict[str, ExportableHistoryBuffer]] = {}
  for group, buffers in obs_manager._group_obs_term_history_buffer.items():
    for term, buf in buffers.items():
      assert isinstance(buf, CircularBuffer)
      new_buf = ExportableHistoryBuffer(buf)
      buffers[term] = new_buf  # type: ignore[assignment]
      installed.setdefault(group, {})[term] = new_buf
  return installed


def add_history_memory(
  buffers: dict[str, ExportableHistoryBuffer], context_manager: ContextManager
) -> None:
  for term, buf in buffers.items():
    context_manager.add_component(
      Memory(name=f"obs_history.{term}", get_from_env_cb=lambda b=buf: b.history)
    )
    context_manager.add_component(
      Memory(
        name=f"obs_history.{term}.num_pushes",
        get_from_env_cb=lambda b=buf: b.num_pushes,
      )
    )


##
# Sensors.
##


def _sensor_kind(sensor: Sensor) -> str:
  if isinstance(sensor, TerrainHeightSensor):
    return "terrain_height"
  if isinstance(sensor, RayCastSensor):
    return "ray_caster"
  if isinstance(sensor, ContactSensor):
    return "contact"
  return _sanitize(type(sensor).__name__).lower()


def _sensor_metadata(sensor: Sensor) -> dict:
  if not isinstance(sensor, RayCastSensor):
    return {}
  cfg = sensor.cfg
  frames = cfg.frame if isinstance(cfg.frame, tuple) else (cfg.frame,)
  return {
    "pattern_type": type(cfg.pattern).__name__,
    "pattern": asdict(cfg.pattern),
    "frames": [asdict(frame) for frame in frames],
    "ray_alignment": cfg.ray_alignment,
    "max_distance": cfg.max_distance,
    "num_frames": sensor.num_frames,
    "num_rays_per_frame": sensor.num_rays_per_frame,
  }


def freeze_sensor_data(sensors: dict[str, Sensor]) -> Callable[[], None]:
  """Serve each non-builtin sensor's data from cloned, traceable tensors.

  mjlab rebuilds sensor data from simulator buffers on demand; during export
  the clones stand in for them so they can become graph inputs. Returns a
  function that restores live data.
  """
  frozen: list[Sensor] = []
  for sensor in sensors.values():
    if isinstance(sensor, BuiltinSensor):
      continue
    data = sensor.data
    if not dataclasses.is_dataclass(data) or isinstance(data, type):
      continue
    clones = {
      f.name: v.clone()
      for f in dataclasses.fields(data)
      if isinstance(v := getattr(data, f.name), torch.Tensor)
    }
    snapshot = dataclasses.replace(data, **clones)
    # An instance attribute shadows the method that the ``data`` property calls.
    sensor._compute_data = lambda s=snapshot: s  # type: ignore[method-assign]
    sensor._invalidate_cache()
    frozen.append(sensor)

  def restore() -> None:
    for sensor in frozen:
      del sensor._compute_data
      sensor._invalidate_cache()

  return restore


def add_sensor_inputs(sensors: dict[str, Sensor], ctx: ContextManager) -> None:
  for name, sensor in sensors.items():
    if isinstance(sensor, BuiltinSensor):
      add_builtin_sensor_input(name, sensor, ctx)
      continue
    data = sensor.data
    if not dataclasses.is_dataclass(data) or isinstance(data, type):
      continue
    items: list[Input | Output] = [
      Input(name=f.name, get_from_env_cb=lambda s=sensor, k=f.name: getattr(s.data, k))
      for f in dataclasses.fields(data)
      if isinstance(getattr(data, f.name), torch.Tensor)
    ]
    ctx.add_group(
      Group(
        name=f"sensor.{_sensor_kind(sensor)}.{_sanitize(name)}",
        metadata=_sensor_metadata(sensor),
        items=items,
      )
    )


def add_builtin_sensor_input(
  name: str, sensor: BuiltinSensor, ctx: ContextManager
) -> None:
  """Builtin sensors are identified by name; IMU channels use exploy's naming."""
  lowered = name.lower()
  input_name = f"sensor.builtin.{_sanitize(lowered)}"
  if "imu" in lowered and "ang_vel" in lowered:
    input_name = f"sensor.imu.{_sanitize(lowered)}.ang_vel_b_rt_w_in_b"
  elif "imu" in lowered and "lin_vel" in lowered:
    input_name = f"sensor.imu.{_sanitize(lowered)}.lin_vel_b_rt_w_in_b"
  ctx.add_component(Input(name=input_name, get_from_env_cb=lambda s=sensor: s.data))


##
# Commands and action state.
##


def _command_range(term_cfg) -> list[float] | None:
  """The single ``(low, high)`` field of a command's ``ranges``, if it has one."""
  ranges = getattr(term_cfg, "ranges", None)
  if ranges is None or not dataclasses.is_dataclass(ranges):
    return None
  values = [getattr(ranges, f.name) for f in dataclasses.fields(ranges)]
  values = [v for v in values if isinstance(v, tuple) and len(v) == 2]
  return [float(values[0][0]), float(values[0][1])] if len(values) == 1 else None


def add_other_commands(
  command_manager: CommandManager | NullCommandManager,
  ctx: ContextManager,
  train_commands: dict,
) -> None:
  """Commands exploy does not know about.

  One-dimensional commands become ``cmd.float.<name>`` with the training
  ``range``, the form the exploy C++ runtime matches; the rest stay raw
  ``cmd.<name>`` tensors.
  """
  if isinstance(command_manager, NullCommandManager):
    return
  for name in command_manager.active_terms:
    term = command_manager.get_term(name)
    if isinstance(term, UniformVelocityCommand):
      continue  # Handled by exploy's add_commands.
    metadata: dict = {"type": type(term).__name__}
    input_name = f"cmd.{name}"
    if term.command.shape[-1] == 1:
      input_name = f"cmd.float.{name}"
      command_range = _command_range(train_commands.get(name))
      if command_range is not None:
        metadata["range"] = command_range
    ctx.add_component(
      Input(
        name=input_name,
        get_from_env_cb=lambda t=term: t.command,
        metadata=metadata,
      )
    )


def set_velocity_ranges(
  command_manager: CommandManager | NullCommandManager,
  ctx: ContextManager,
  train_commands: dict,
) -> None:
  """Replace the play-mode velocity ranges exploy records with training ones."""
  if isinstance(command_manager, NullCommandManager):
    return
  for name in command_manager.active_terms:
    if not isinstance(command_manager.get_term(name), UniformVelocityCommand):
      continue
    component = ctx.get_component_by_name(f"cmd.se2_velocity.{name}")
    ranges = getattr(train_commands.get(name), "ranges", None)
    if component is None or ranges is None:
      continue
    component._metadata = {
      "ranges": {
        key: [float(v) for v in getattr(ranges, key)]
        for key in ("lin_vel_x", "lin_vel_y", "ang_vel_z")
      }
    }


def add_action_term_memory(action_manager: ActionManager, ctx: ContextManager) -> None:
  """Per-term state: raw actions (read by ``last_action(action_name=...)``)
  plus whatever the term lists in ``export_memory``."""
  for name in action_manager.active_terms:
    term = action_manager.get_term(name)
    attrs = ("_raw_actions",) if isinstance(term, BaseAction) else ()
    for attr in (*attrs, *getattr(term, "export_memory", ())):
      memory.add_term_memory(action_manager, ctx, name, attr)


def record_memory_reset_values(ctx: ContextManager) -> None:
  """Store each nonzero post-reset memory value in that memory's metadata.

  exploy runtimes start every memory at zero. That is the reset state of the
  observation history and the last actions, but not of all action-term state:
  Open Duck's motor targets reset to the home pose. Runtimes seed such memories
  from ``{"reset_value": ...}`` (one environment, no batch dimension).
  """
  for mem in ctx.get_memory_components():
    # Empty at reset; the env's own reset has already pushed one frame.
    if mem.name.startswith("memory.obs_history."):
      continue
    value = mem.output.value
    if torch.count_nonzero(value):
      # Memory only takes metadata in its constructor.
      mem._metadata = {"reset_value": value[0].tolist()}


def deploy_metadata(env: ManagerBasedRlEnv, task: str, checkpoint) -> dict[str, str]:
  """What a deployment needs beyond exploy's own metadata."""
  robot = env.scene["robot"]
  default = robot.data.default_joint_pos[0].tolist()
  terms = {}
  for name in env.action_manager.active_terms:
    term = env.action_manager.get_term(name)
    if isinstance(term, BaseAction):
      terms[name] = list(term.target_names)
  values = {
    "deploy.default_joint_pos": {
      "names": list(robot.joint_names),
      "values": default,
    },
    "deploy.action_terms": terms,
    "deploy.task": task,
    "deploy.checkpoint": "" if checkpoint is None else str(checkpoint),
  }
  return {key: json.dumps(value) for key, value in values.items()}


def add_onnx_metadata(path: pathlib.Path, metadata: dict[str, str]) -> None:
  model = onnx.load(str(path))
  existing = {p.key: p for p in model.metadata_props}
  for key, value in metadata.items():
    prop = existing.get(key) or model.metadata_props.add()
    prop.key = key
    prop.value = value
  onnx.save(model, str(path))


##
# Policy model.
##


class ExportTeacherStub(nn.Module):
  """Stands in for a distillation teacher during export.

  Building the real teacher may need files (e.g. the Pineapple standup
  distillation's teacher ONNX) that export never uses: only the student is
  exported, with weights from the checkpoint.
  """

  is_recurrent: bool = False

  def __init__(self, obs, obs_groups, obs_set, output_dim: int, **kwargs) -> None:
    del obs, obs_groups, obs_set, kwargs
    super().__init__()
    self.output_dim = output_dim

  def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
    del masks, hidden_state, stochastic_output
    batch = next(iter(obs.values())).shape[0]
    return torch.zeros(batch, self.output_dim)

  def update_normalization(self, obs) -> None:
    pass

  def reset(self, dones=None, hidden_state=None) -> None:
    pass

  def get_hidden_state(self):
    return None

  def detach_hidden_state(self, dones=None) -> None:
    pass


def stub_distillation_teacher(agent_cfg) -> None:
  """Point a distillation config at the teacher stub; skip student warm starts."""
  teacher = getattr(agent_cfg, "teacher", None)
  if teacher is None:
    return
  teacher.class_name = f"{__name__}:ExportTeacherStub"
  student = getattr(agent_cfg, "student", None)
  if student is not None and hasattr(student, "init_onnx"):
    student.init_onnx = None


def policy_model(alg) -> MLPModel | RNNModel:
  if isinstance(alg, PPO):
    return alg.actor
  if isinstance(alg, Distillation):
    return alg.student
  raise TypeError(
    f"Only PPO and Distillation runners are supported, got {type(alg).__name__}."
  )


def make_actor(env, model: MLPModel | RNNModel, device: str) -> ExportableActor:
  """exploy's actor wrapper, also for subclasses of ``MLPModel``.

  exploy accepts exactly ``MLPModel`` or ``RNNModel``. Subclasses that only
  change construction, such as the distillation student's warm start, export
  the same way.
  """
  if type(model) in (MLPModel, RNNModel) or not isinstance(model, MLPModel):
    return make_exportable_actor(env, model, device=device)
  if isinstance(model, RNNModel):
    raise ValueError(f"Unsupported recurrent model type: {type(model).__name__}")
  actor = RslRlV5Actor(model).to(device).eval()
  # As exploy's make_exportable_actor does; a non-recurrent actor has no state.
  add_actor_memory(
    context_manager=env.context_manager(),
    get_hidden_states_func=actor.get_state,  # pyright: ignore[reportArgumentType]
  )
  return actor


def _joint_pos_biased(self: EntityDataSource) -> torch.Tensor:
  return self.joint_pos


##
# Export.
##


def export(
  task: str,
  checkpoint: pathlib.Path | None,
  output_dir: pathlib.Path,
  filename: str,
  num_episodes: int,
  max_episode_steps: int,
  atol: float = 1.0e-4,
  rtol: float = 1.0e-4,
) -> bool:
  device = "cpu"
  biased = property(_joint_pos_biased)
  EntityDataSource.joint_pos_biased = biased  # type: ignore[method-assign]

  env_cfg = load_env_cfg(task, play=True)
  train_commands = dict(load_env_cfg(task, play=False).commands)
  env_cfg.scene.num_envs = 1
  env_cfg.events.pop("encoder_bias", None)
  base_env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
  base_env.reset()

  agent_cfg = load_rl_cfg(task)
  stub_distillation_teacher(agent_cfg)
  env = RslRlVecEnvWrapper(base_env, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
  runner = runner_cls(env, asdict(agent_cfg), log_dir=None, device=device)
  if checkpoint is not None:
    runner.load(
      str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device
    )
  model = policy_model(runner.alg)

  history = install_history_buffers(base_env.observation_manager)
  exportable_env = MjlabExportableEnvironment(base_env)
  # Undo exploy's raycaster proxies: in mjlab >= 1.3 ``sensor._data`` is the
  # simulator state, not ray data. freeze_sensor_data takes their place.
  sensors = base_env.scene.sensors
  for sensor_name, original in exportable_env._raycaster_data_list:
    sensors[sensor_name]._data = original  # pyright: ignore[reportAttributeAccessIssue]
  exportable_env._raycaster_data_list.clear()
  restore_sensors = freeze_sensor_data(sensors)
  actor = make_actor(exportable_env, model, device=device)

  ctx = exportable_env.context_manager()
  entities = base_env.scene.entities
  inputs.add_commands(base_env.command_manager, ctx)
  add_other_commands(base_env.command_manager, ctx, train_commands)
  set_velocity_ranges(base_env.command_manager, ctx, train_commands)
  inputs.add_base_com_vel(entities, ctx)
  inputs.add_body_pos_and_quat(entities, ctx)
  inputs.add_body_vel(entities, ctx)
  inputs.add_joint_pos_and_vel(entities, ctx)
  add_sensor_inputs(sensors, ctx)
  memory.add_memory(base_env, ctx)
  add_action_term_memory(base_env.action_manager, ctx)
  add_history_memory(history.get("actor", {}), ctx)
  outputs.add_outputs(base_env.action_manager, ctx)
  record_memory_reset_values(ctx)

  output_dir.mkdir(parents=True, exist_ok=True)
  export_environment_as_onnx(
    env=exportable_env, actor=actor, path=str(output_dir), filename=filename
  )
  exportable_env.cleanup()
  restore_sensors()
  add_onnx_metadata(output_dir / filename, deploy_metadata(base_env, task, checkpoint))

  session = SessionWrapper(
    onnx_folder=output_dir, onnx_file_name=filename, actor=actor, optimize=True
  )
  with torch.inference_mode():
    ok, _ = evaluate(
      env=exportable_env,
      context_manager=exportable_env.context_manager(),
      session_wrapper=session,
      num_episodes=num_episodes,
      max_episode_steps=max_episode_steps,
      verbose=True,
      pause_on_failure=False,
      atol=atol,
      rtol=rtol,
    )
  env.close()
  return ok


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Export an mjlab velocity policy to ONNX with exploy."
  )
  parser.add_argument("--task", required=True)
  parser.add_argument(
    "--checkpoint",
    type=pathlib.Path,
    default=None,
    help="rsl_rl checkpoint; a randomly initialized actor is exported if omitted.",
  )
  parser.add_argument("--output-dir", type=pathlib.Path, default=pathlib.Path("onnx"))
  parser.add_argument("--filename", default="policy.onnx")
  parser.add_argument("--num-episodes", type=int, default=2)
  parser.add_argument("--max-episode-steps", type=int, default=200)
  # exploy's defaults (1e-5) flag float32 rounding on large or near-zero targets.
  parser.add_argument("--atol", type=float, default=1.0e-4)
  parser.add_argument("--rtol", type=float, default=1.0e-4)
  args = parser.parse_args()

  ok = export(
    task=args.task,
    checkpoint=args.checkpoint,
    output_dir=args.output_dir,
    filename=args.filename,
    num_episodes=args.num_episodes,
    max_episode_steps=args.max_episode_steps,
    atol=args.atol,
    rtol=args.rtol,
  )
  if not ok:
    raise SystemExit("ONNX validation failed: graph and environment disagree.")
  print(f"Export validated: {args.output_dir / args.filename}")


if __name__ == "__main__":
  main()
