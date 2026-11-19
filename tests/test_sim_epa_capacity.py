"""EPA horizon sizing is independent of contact/CCD slot counts."""

import mujoco
import pytest
import torch
from conftest import get_test_device
from mujoco_warp._src import collision_convex, collision_driver

from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.sim.hfield_capacity import hfield_candidate_capacity


def test_epa_capacity_requires_overflow_checks():
  with pytest.raises(ValueError, match="check_overflow"):
    SimulationCfg(epa_horizon_capacity=128)
  with pytest.raises(ValueError, match=">=24"):
    SimulationCfg(epa_horizon_capacity=23, check_overflow=True)
  cfg = SimulationCfg(
    epa_horizon_capacity=128,
    hfield_candidate_capacity=256,
    check_overflow=True,
    nccdmax=32,
    mujoco=MujocoCfg(ccd_iterations=500),
  )
  assert cfg.epa_horizon_capacity == 128
  assert cfg.hfield_candidate_capacity == 256
  assert cfg.check_overflow
  assert cfg.nccdmax == 32
  assert cfg.mujoco.ccd_iterations == 500


def test_epa_scope_restores_nested_capacities_and_heightfield_on_error():
  original = collision_driver.convex_narrowphase
  hfield_original = collision_convex.ccd_hfield_kernel_builder
  with pytest.raises(RuntimeError, match="injected"):
    with hfield_candidate_capacity(256, epa_horizon_capacity=128):
      outer = collision_driver.convex_narrowphase
      namespace = outer.__wrapped__.__globals__
      assert namespace["MJ_MAX_EPAHORIZON"] == 128
      assert namespace["ccd_hfield_kernel_builder"] is (
        collision_convex.ccd_hfield_kernel_builder
      )
      with hfield_candidate_capacity(None):
        assert collision_driver.convex_narrowphase is original
        assert collision_convex.ccd_hfield_kernel_builder is hfield_original
      assert collision_driver.convex_narrowphase is outer
      with pytest.raises(ValueError, match="at least 24"):
        with hfield_candidate_capacity(512, epa_horizon_capacity=23):
          pytest.fail("invalid capacity entered the context")
      assert collision_driver.convex_narrowphase is outer
      raise RuntimeError("injected")
  assert collision_driver.convex_narrowphase is original
  assert collision_convex.ccd_hfield_kernel_builder is hfield_original
  assert collision_convex.MJ_MAX_EPAHORIZON == 24


@pytest.mark.parametrize("capture", (False, True))
def test_real_cylinder_box_epa_overflow_and_capacity_parity(capture):
  # Deterministic deep contact at a box edge, found with seed-42 pose sampling.
  # The robot's cylindrical limb colliders can meet terrain edges this way.
  xml = """<mujoco><worldbody><geom type="box" size="1 1 .1"/>
    <body><freejoint/><geom type="cylinder" size=".038 .03" mass="1"/></body>
    </worldbody></mujoco>"""
  qpos = [
    0.6732304096221924,
    -1.0056935548782349,
    0.10789909958839417,
    -0.2138548493385315,
    0.5560673475265503,
    -0.22657892107963562,
    0.7705305814743042,
  ]
  reference_model = mujoco.MjModel.from_xml_string(xml)
  reference_model.opt.ccd_iterations = 500
  reference = mujoco.MjData(reference_model)
  reference.qpos[:] = qpos
  mujoco.mj_forward(reference_model, reference)
  assert reference.ncon > 0
  reference_depth = reference.contact.dist[: reference.ncon].min()
  outputs = []
  for capacity in (None, 128, 256):
    sim = Simulation(
      num_envs=1,
      model=mujoco.MjModel.from_xml_string(xml),
      cfg=SimulationCfg(
        nconmax=8,
        nccdmax=8,
        check_overflow=True,
        epa_horizon_capacity=capacity,
        mujoco=MujocoCfg(ccd_iterations=500),
      ),
      device=get_test_device(),
    )
    if not capture:
      sim.use_cuda_graph = False
    sim.data.qpos[:] = torch.tensor(qpos, device=sim.device)
    if capacity is None:
      with pytest.raises(RuntimeError, match="flags=.*256"):
        sim.forward()
      continue
    sim.forward()
    ncon = int(sim.wp_data.nacon.numpy()[0])
    assert ncon > 0
    assert sim.wp_data.contact.dist.numpy()[:ncon].min() == pytest.approx(
      reference_depth, abs=1e-6
    )
    for _ in range(5):
      sim.step()
    assert torch.isfinite(sim.data.qpos).all()
    outputs.append((sim.data.qpos.clone(), sim.data.qvel.clone()))
  for a, b in zip(outputs[0], outputs[1], strict=True):
    torch.testing.assert_close(a, b, atol=0, rtol=0)
