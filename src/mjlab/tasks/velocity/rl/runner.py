from collections.abc import Callable
from typing import cast

import wandb

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  MetadataValue,
  attach_metadata_to_onnx,
  get_base_metadata,
  get_policy_metadata,
)
from mjlab.rl.runner import MjlabOnPolicyRunner


class VelocityOnPolicyRunner(MjlabOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def save(self, path: str, infos=None):
    super().save(path, infos)
    self.export_policy_with_metadata(path)

  def export_policy_with_metadata(self, path: str) -> None:
    """Export the deployable ONNX beside a checkpoint and stamp its metadata.

    Split out of :meth:`save` so runners that persist checkpoints differently
    (including teacher-distillation runners) can reuse the export without
    inheriting this class's save semantics. Failures are warnings: a broken
    export must not end a training run.
    """
    policy_dir, filename, onnx_path = self._get_export_paths(path)
    try:
      self.export_policy_to_onnx(str(policy_dir), filename)
      run_name: str = (
        wandb.run.name
        if self.logger.logger_type in ("wandb", "WandbLogWriter") and wandb.run
        else "local"
      )  # type: ignore[assignment]
      metadata = get_base_metadata(
        self.env.unwrapped,
        run_name,
        self.env.clip_actions,
      )
      algorithm = getattr(self, "alg", None)
      policy = algorithm.get_policy() if algorithm is not None else None
      if policy is not None:
        metadata.update(get_policy_metadata(policy))
      algorithm_metadata = getattr(algorithm, "get_deployment_metadata", None)
      if callable(algorithm_metadata):
        metadata.update(
          cast(Callable[[], dict[str, MetadataValue]], algorithm_metadata)()
        )
      attach_metadata_to_onnx(str(onnx_path), metadata)
      if (
        self.logger.logger_type in ("wandb", "WandbLogWriter")
        and self.cfg["upload_model"]
      ):
        wandb.save(str(onnx_path), base_path=str(policy_dir))
    except Exception as e:
      print(f"[WARN] ONNX export failed (training continues): {e}")
