"""Scoped Warp collision capacities, without changing collision geometry.

Warp exposes no per-model option for these buffers. Clone the heightfield kernel
builder and EPA allocator with larger arrays, preserving contact selection. No
site-packages files or global Warp constants are modified. Both overrides share
one lock because the EPA allocator calls the heightfield kernel builder.
"""

from contextlib import contextmanager
from functools import lru_cache
from inspect import unwrap
from threading import RLock
from types import FunctionType
from typing import cast

import warp as wp
from mujoco_warp._src import collision_convex, collision_driver
from mujoco_warp._src.warp_util import event_scope

_ORIGINAL = collision_convex.ccd_hfield_kernel_builder
_ORIGINAL_NARROWPHASE = collision_driver.convex_narrowphase
_LOCK = RLock()


@lru_cache
def _builder(capacity: int):
  original = cast(FunctionType, unwrap(_ORIGINAL))
  namespace = dict(original.__globals__)
  if int(namespace["MJ_MAXCONPAIR"]) != 50:
    raise RuntimeError("Warp heightfield buffer changed; review compatibility shim")
  namespace.update(
    MJ_MAXCONPAIR=capacity,
    vec_maxconpair=wp.types.vector(length=capacity, dtype=float),
    mat_maxconpair=wp.types.matrix(shape=(capacity, 3), dtype=float),
  )
  clone = FunctionType(
    original.__code__,
    namespace,
    original.__name__,
    original.__defaults__,
    original.__closure__,
  )
  # Upstream cache keys omit globals/capacity; use an independent cache.
  return lru_cache(maxsize=None)(clone)


@lru_cache
def _narrowphase(capacity: int, hfield_builder):
  """Resize only EPA's runtime edge array; leave GJK/EPA kernels unchanged."""
  original = cast(FunctionType, unwrap(_ORIGINAL_NARROWPHASE))
  namespace = dict(original.__globals__)
  if int(namespace["MJ_MAX_EPAHORIZON"]) != 24:
    raise RuntimeError("Warp EPA horizon changed; review compatibility shim")
  namespace.update(
    MJ_MAX_EPAHORIZON=capacity,
    ccd_hfield_kernel_builder=hfield_builder,
  )
  clone = FunctionType(
    original.__code__,
    namespace,
    original.__name__,
    original.__defaults__,
    original.__closure__,
  )
  return event_scope(clone)


@contextmanager
def hfield_candidate_capacity(
  capacity: int | None, *, epa_horizon_capacity: int | None = None
):
  """Scope both collision capacities under one lock, including graph capture.

  The EPA allocator must capture the selected heightfield builder. Restore both
  bindings even on errors, so other simulations retain their own capacities.
  """
  if capacity is not None and capacity < 50:
    raise ValueError("Heightfield candidate capacity must be at least 50")
  if epa_horizon_capacity is not None and epa_horizon_capacity < 24:
    raise ValueError("EPA horizon capacity must be at least 24")
  with _LOCK:
    previous = collision_convex.ccd_hfield_kernel_builder
    previous_narrowphase = collision_driver.convex_narrowphase
    try:
      collision_convex.ccd_hfield_kernel_builder = (
        _ORIGINAL if capacity is None else _builder(capacity)
      )
      collision_driver.convex_narrowphase = (
        _ORIGINAL_NARROWPHASE
        if epa_horizon_capacity is None
        else _narrowphase(
          epa_horizon_capacity, collision_convex.ccd_hfield_kernel_builder
        )
      )
      yield
    finally:
      collision_convex.ccd_hfield_kernel_builder = previous
      collision_driver.convex_narrowphase = previous_narrowphase
