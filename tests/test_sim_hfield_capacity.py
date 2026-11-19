"""Dense terrain contact must not truncate the candidate manifold."""

import mujoco
import pytest
import torch
from conftest import get_test_device
from mujoco_warp._src import collision_convex

from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.sim.hfield_capacity import hfield_candidate_capacity


def test_hfield_scope_restores_backend_after_error():
  original = collision_convex.ccd_hfield_kernel_builder
  with pytest.raises(RuntimeError, match="injected"):
    with hfield_candidate_capacity(256):
      assert collision_convex.ccd_hfield_kernel_builder is not original
      raise RuntimeError("injected")
  assert collision_convex.ccd_hfield_kernel_builder is original
  with pytest.raises(ValueError):
    SimulationCfg(hfield_candidate_capacity=256)


@pytest.mark.parametrize("epa_capacity", (None, 128))
def test_hfield_dense_contact_overflow_and_capacity_parity(epa_capacity):
  xml = """<mujoco><asset>
    <hfield name="ground" nrow="51" ncol="51" size="1 1 .1 .1"/>
    </asset><worldbody><geom type="hfield" hfield="ground"/>
    <body pos="0 0 .04"><freejoint/>
    <geom type="box" size=".16 .16 .05" mass="1"/>
    </body></worldbody></mujoco>"""
  outputs = []
  for capacity in (None, 256, 512):
    sim = Simulation(
      num_envs=1,
      model=mujoco.MjModel.from_xml_string(xml),
      cfg=SimulationCfg(
        nconmax=128,
        nccdmax=32,
        check_overflow=True,
        hfield_candidate_capacity=capacity,
        epa_horizon_capacity=epa_capacity,
        mujoco=MujocoCfg(ccd_iterations=500),
      ),
      device=get_test_device(),
    )
    if capacity is None:
      with pytest.raises(RuntimeError, match="flags=.*32"):
        sim.forward()
    else:
      sim.forward()
      for _ in range(3):
        sim.step()
      outputs.append(sim.data.qpos.clone())
  torch.testing.assert_close(outputs[0], outputs[1])
