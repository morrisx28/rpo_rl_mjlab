# rpo_rl_mjlab

Locomotion training for the **Roboparty RPO** biped (the 13-DoF `rpo_csl` model: two
6-DoF legs plus torso yaw) on [mjlab](https://github.com/mujocolab/mjlab)
(MuJoCo-Warp). This repository is the RPO-only cut of the `pineapple_rl_mjlab` fork:
the other robots, tasks and RL variants were removed, and the Python package is still
named `mjlab` so that checkpoints trained in the fork load unchanged.

## Setup

```sh
uv sync --extra cu128 --group dev   # GPU (CUDA 12.8); use --extra cpu without a GPU
uv run list-envs                    # the two RPO tasks below
```

Always run commands through `uv run`.

## Tasks

| Task id | What it trains | Experiment (`logs/rsl_rl/<name>`) |
|---|---|---|
| `Mjlab-Velocity-Gravel-Roboparty-RPO` | Port of roboparty_train's `RPO-Flat`: 70% flat / 30% low random bumps, 10-frame history, RPO's reward set and domain randomization. Forward commands up to 1.0 m/s. | `rpo_flat` |
| `Mjlab-Velocity-Flat-Roboparty-RPO-AMP` | Port of roboparty_train's `RPO-AMP` with an adversarial motion prior (3-frame LSGAN discriminator), left-right symmetry, and DAMIAO motor-load terms. Forward commands -0.5 to 1.0 m/s. | `rpo_amp` |

Both tasks run the policy at 50 Hz (0.005 s physics step x 4) with delayed ideal-PD
actuators that match RPO's gains (hips 100/3.3, knee and torso 150/5, ankles 40/2).
Actor and critic read their history frame by frame through `TimeMajorMLPModel`
(`tasks/velocity/config/roboparty_rpo/_model.py`); the exported ONNX keeps mjlab's
term-major input.

## Train, resume, play

```sh
uv run train Mjlab-Velocity-Flat-Roboparty-RPO-AMP \
  --env.scene.num-envs 4096 --agent.logger tensorboard --agent.upload-model False

# Resume (or fine-tune) from an existing run.
uv run train Mjlab-Velocity-Flat-Roboparty-RPO-AMP --env.scene.num-envs 4096 \
  --agent.resume True --agent.load-run 2026-11-14_16-41-16_v10_1mps \
  --agent.load-checkpoint model_8999.pt --agent.max-iterations 2000 \
  --agent.logger tensorboard --agent.upload-model False

uv run play Mjlab-Velocity-Flat-Roboparty-RPO-AMP \
  --checkpoint-file logs/rsl_rl/rpo_amp/2026-11-14_16-41-16_v10_1mps/model_8999.pt
```

Use `--agent zero` or `--agent random` with `play` to check an environment without a
policy.

## Included runs

These runs are kept locally under `logs/rsl_rl/`, which git does not track.

| Run | Task | Notes |
|---|---|---|
| `rpo_amp/2026-11-14_16-41-16_v10_1mps` | AMP | Current AMP policy (v10), fine-tuned from v8. Forward commands capped at 1.0 m/s, with the motor-load terms. |
| `rpo_flat/2026-10-20_10-45-46` | Gravel | 9000 iterations. |

## sim2sim (plain MuJoCo)

```sh
uv run scripts/sim2sim/mujoco_rl.py --robot rpo-csl-amp --latest   # AMP policy
uv run scripts/sim2sim/mujoco_rl.py --robot rpo-csl --latest       # Gravel policy
uv run python scripts/sim2sim/headless_sim_log.py \
  --config scripts/sim2sim/config/rpo_csl_amp.yaml --vx 0.5 --duration 10
```

The scene `src/mjlab/asset_zoo/robots/roboparty_rpo/xmls/sim2sim/scene.xml` includes
the training `rpo.xml` and adds the torque motors, joint sensors and a keyframe. See
`scripts/sim2sim/README.md`.

## Deploy (exploy)

`scripts/sim2real/exploy_export.py` exports a policy with
[exploy](https://github.com/rai-opensource/exploy) as one ONNX graph that holds the
whole control step:
- observation terms and their history;
- normalization;
- the actor;
- action processing.

Its metadata carries the joint order, PD gains, control rate, command ranges and
default pose. The C++ runtime in
`pineapple_exploy` (branch `rpo`) runs that graph on the Raspberry Pi 5 over the same
unitree_sdk2 DDS link as `pineapple_hardware_interface`.

exploy is not a dependency of this repository. pineapple_exploy builds a separate
environment from this repository's lock:

```sh
MJLAB=$PWD /path/to/pineapple_exploy/export/setup_env.sh   # once: export/.venv-rpo
/path/to/pineapple_exploy/export/.venv-rpo/bin/python scripts/sim2real/exploy_export.py \
  --task Mjlab-Velocity-Flat-Roboparty-RPO-AMP \
  --checkpoint logs/rsl_rl/rpo_amp/<run>/model_<n>.pt --output-dir onnx
uv run scripts/sim2sim/exploy_rl.py --robot rpo-csl-amp --policy onnx/policy.onnx
```

The export fails unless exploy's `evaluate` finds that the graph and the mjlab
environment agree step by step. pineapple_exploy's `export/export_policy.py` wraps
the same exporter (`exporter.py` is a copy of `exploy_export.py`). It also checks
the policy in sim2sim and writes the golden data the C++ replay test needs. Use it
for policies headed to the robot.

## AMP motion dataset

`data/rpo_csl_amp_v2.npz` (used by the AMP task) and `data/rpo_csl_amp_v1.npz` are
built from roboparty_train's retargeted clips (`robolab/data/motions/rpo_lab`):

```sh
uv run python scripts/benchmarks/convert_rpo_amp_motions.py \
  --motion-dir /path/to/roboparty_train/robolab/data/motions/rpo_lab \
  --clip-set v2 --output data/rpo_csl_amp_v2.npz
```

The converter does four things:
- maps the 23-DoF Isaac Lab joint order onto the 13 rpo_csl joints;
- resamples the clips to the 0.02 s policy step;
- recomputes the knee and ankle key-body positions with MuJoCo forward kinematics on
  `rpo.xml`;
- repeats clips so that each one's share of frames matches its roboparty sampling
  weight.

## Motor load (DAMIAO, 48 V)

The AMP task penalizes estimated motor copper loss. It assumes these motors:
- **Hips, knees and torso:** DM-J10010L (40 Nm / 23.5 A rated, 120 Nm peak, 0.11 Ω).
- **Ankles:** DM-J4340P (9 Nm / 2.5 A rated, 27 Nm peak, 0.88 Ω).

The v10 policy's load in sim2sim, walking forward at about 0.44 m/s:
- every motor stays within its rated current;
- the ankle-pitch motor runs at about 22% of rated;
- total copper loss is about 32 W;
- the 48 V bus draws about 0.7-1.1 A on average.

The ankle-pitch motor runs about 1.8x its rated current without the motor-load terms
(v7).

## Layout

```
src/mjlab/asset_zoo/robots/roboparty_rpo/      robot constants, MJCF, meshes, sim2sim scene
src/mjlab/tasks/velocity/config/roboparty_rpo/ task configs, rewards (_mdp), model,
                                               AMP algorithm (_amp), symmetry
src/mjlab/rl/amp/                              adversarial motion prior
scripts/sim2sim/                               MuJoCo sim2sim harness and configs,
                                               exploy_rl.py for exploy exports
scripts/sim2real/exploy_export.py              exploy ONNX export
scripts/benchmarks/convert_rpo_amp_motions.py  AMP dataset builder
data/                                          AMP motion datasets
```

## Development

```sh
make check   # ruff format + lint, ty + pyright
make test    # pytest
```

License: Apache-2.0 (inherited from mjlab).
