"""CCD scratch capacity does not alter solver options or contact capacity."""

import mujoco
import pytest
import torch
import warp as wp
from conftest import get_test_device

from mjlab.sim import MujocoCfg, Simulation, SimulationCfg


def test_explicit_ccd_capacity_requires_fail_closed_checks():
  with pytest.raises(ValueError, match="check_overflow"):
    SimulationCfg(nccdmax=16)
  with pytest.raises(ValueError, match="exceed"):
    SimulationCfg(nconmax=8, nccdmax=16, check_overflow=True)


def test_ccd_capacity_preserves_dynamics_and_detects_overflow():
  xml = """<mujoco><asset><mesh name="floor" vertex="
    -.4 -.4 -.05  .4 -.4 -.05  .4 .4 -.05  -.4 .4 -.05
    -.4 -.4 .05   .4 -.4 .05   .4 .4 .05   -.4 .4 .05"/></asset>
    <worldbody><geom type="mesh" mesh="floor"/>
    <body pos="0 0 .12"><freejoint/>
    <geom type="box" size=".1 .1 .1" mass="1"/></body>
    </worldbody></mujoco>"""
  simulations = [
    Simulation(
      num_envs=2,
      model=mujoco.MjModel.from_xml_string(xml),
      cfg=SimulationCfg(
        nconmax=128,
        nccdmax=capacity,
        check_overflow=True,
        mujoco=MujocoCfg(ccd_iterations=500),
      ),
      device=get_test_device(),
    )
    for capacity in (32, 128)
  ]
  for sim, capacity in zip(simulations, (32, 128), strict=True):
    assert sim.wp_data.naccdmax == capacity * 2
    assert sim.wp_data.naconmax == 256
    assert sim.mj_model.opt.ccd_iterations == 500
    for _ in range(30):
      sim.step()
  torch.testing.assert_close(simulations[0].data.qpos, simulations[1].data.qpos)
  wp.to_torch(simulations[0].wp_data.overflow).fill_(1)
  with pytest.raises(RuntimeError, match="refusing truncated physics"):
    simulations[0]._check_capacity_overflow()
