# sim2sim

Sim-to-sim playback of an mjlab-trained RPO policy in plain MuJoCo. The harness:
1. loads the ONNX policy that mjlab exports during training (input `obs`, output
   `actions`, with observation normalization baked in);
2. rebuilds the actor observation exactly as the mjlab env does;
3. drives the robot with a software PD controller in a MuJoCo viewer.

The reusable core (ONNX loading, joint mapping, observation assembly, PD control and
contact overrides) lives in `mjlab.robogauge.native.core`.

## What comes from where

- **ONNX metadata:** joint order, default joint angles, action scale, action clip,
  observation term names and history length.
- **YAML (`config/*.yaml`):** PD gains, MuJoCo solver options, contact overrides that
  restore the training collision setup, observation scales, and keyboard teleop
  limits.

## Configs

| Selector | Config | Task | Experiment |
|---|---|---|---|
| `rpo-csl` | `config/rpo_csl.yaml` | `Mjlab-Velocity-Gravel-Roboparty-RPO` | `rpo_flat` |
| `rpo-csl-amp` | `config/rpo_csl_amp.yaml` | `Mjlab-Velocity-Flat-Roboparty-RPO-AMP` | `rpo_amp` |

Both configs use the scene `src/mjlab/asset_zoo/robots/roboparty_rpo/xmls/sim2sim/scene.xml`.
It includes the training `rpo.xml` and adds:
- torque motors limited to 120 Nm on the hips, knees and torso, and 27 Nm on the ankles;
- joint position and velocity sensors;
- IMU sensors;
- a home keyframe.

`rpo_csl_amp.yaml` also enables left-leg vs right-leg collision, as in training.

## Usage

```sh
uv run scripts/sim2sim/mujoco_rl.py --robot rpo-csl-amp --latest
uv run scripts/sim2sim/mujoco_rl.py --robot rpo-csl --latest
uv run scripts/sim2sim/mujoco_rl.py --config scripts/sim2sim/config/rpo_csl_amp.yaml \
  --policy logs/rsl_rl/rpo_amp/<run>/<run>.onnx
```

With `--latest`, the harness loads the newest `.onnx` under
`logs/rsl_rl/<experiment>/`. Without it, it uses the config's `policy_path`.

Keyboard teleop:
- `W`/`S`: forward and backward
- `A`/`D`: yaw
- `SPACE`: stop

Pass `--plot false` to skip the end-of-run history plot.

Headless logging, with a constant command or a replayed one:

```sh
uv run python scripts/sim2sim/headless_sim_log.py \
  --config scripts/sim2sim/config/rpo_csl_amp.yaml --vx 0.5 --duration 10
```

## exploy policies

`exploy_rl.py` runs an ONNX from `scripts/sim2real/exploy_export.py` in the same
scene. That graph holds the whole control step (observations and their history,
normalization, the actor and action processing), so the runner builds no
observations. It feeds raw state and copies each `memory.*` output back to its
input:
- joint positions and velocities;
- base orientation;
- the IMU gyro;
- the twist command.

It then applies the joint targets with the gains, joint order and `sim_dt` ×
decimation from the ONNX metadata. The YAML only supplies the scene, MuJoCo
options, contact overrides and teleop ranges. The C++ runtime on the robot
(pineapple_exploy, branch `rpo`) does the same.

```sh
uv run scripts/sim2sim/exploy_rl.py --robot rpo-csl-amp \
  --policy policy.onnx --reference latest --command 0.5,0,0 --headless
```

`--reference` runs the mjlab ONNX of the same checkpoint through `mujoco_rl.py`'s
observation pipeline on the same states. After each step it takes exploy's last
action, then prints the largest observation, action and target gaps. Without
`--command`, the keyboard drives the robot.

If the YAML's `kps`/`kds` differ from the policy's training gains, the runner says
so and uses the training gains.
