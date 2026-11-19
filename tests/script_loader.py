"""Load a ``scripts/benchmarks`` module by file path for tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def load_benchmark_script(name: str, filename: str):
  path = Path(__file__).resolve().parents[1] / "scripts/benchmarks" / filename
  spec = importlib.util.spec_from_file_location(name, path)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  sys.modules[name] = module
  spec.loader.exec_module(module)
  return module
