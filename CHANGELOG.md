# Changelog

## Unreleased

## 0.1.0

Initial RPO-only repository, cut from the `pineapple_rl_mjlab` fork of mjlab 1.5.3.

### Added

**Robot:** the Roboparty RPO biped (`rpo_csl`, 13 DoF: legs and torso yaw).
- Delayed ideal-PD actuators with RPO's gains.
- Box and capsule collision primitives, foot sites, and a sim2sim scene.

**Task `Mjlab-Velocity-Gravel-Roboparty-RPO`:** a port of roboparty_train's `RPO-Flat`.
- `GRAVEL_TERRAINS_CFG`: 70% flat, 30% low random bumps.
- 10-frame history read time-major through `TimeMajorMLPModel`.
- RPO's reward set and domain randomization.

**Task `Mjlab-Velocity-Flat-Roboparty-RPO-AMP`:** a port of roboparty_train's `RPO-AMP`.
- A plain-PPO `PPOAMP` and a 3-frame LSGAN discriminator over base angular velocity,
  joint state and leg key-body positions, trained on `data/rpo_csl_amp_v2.npz`.
- Left-right symmetry: mirror augmentation plus a 0.2 mirror loss.
- Left-leg vs right-leg collision.
- Gait terms: stall and yaw-stall penalties, stepping and swing-height terms, and a
  torso deviation penalty.
- DAMIAO motor-load terms: copper loss for the DM-J4340P ankles and the DM-J10010L
  hips, knees and torso, plus a penalty on ankle torque above its rating.
- A 0.72 m base-height target.
- Forward commands -0.5 to 1.0 m/s.

**Scripts:**
- `scripts/benchmarks/convert_rpo_amp_motions.py` builds the AMP datasets from
  roboparty retargeted clips (`--clip-set v1|v2`).
- The sim2sim harness has the `rpo-csl` and `rpo-csl-amp` selectors.

### Changed
- `AmpMotionDataset` reads the feature width from the dataset instead of requiring
  42 columns.
- `train` and `play` no longer handle motion-tracking tasks.
