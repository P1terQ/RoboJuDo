# RoboJuDo

RoboJuDo is a Python deployment framework for humanoid robot policies. It separates controllers, environments, policies, and pipelines so the same task can be tested in MuJoCo and deployed to Unitree hardware.

This repository is maintained for the following task families:

- Unitree G1 LocoMimic
- Unitree G1 AMP Parkour
- Unitree H2 LocoMimic

The default command is the H2 simulation task:

```bash
python scripts/run_pipeline.py
```

## Repository layout

```text
robojudo/                 Framework code and task configuration
scripts/                  Command-line entry points
assets/                   Robot XML, meshes, motions, and bundled policies
packages/                 Optional SDK submodules
third_party/              Optional third-party submodules and patches
docs/                     Setup and policy notes
tests/                    Import and regression tests
```

The public task configuration files are under `robojudo/config/g1` and `robojudo/config/h2`.

## Installation

RoboJuDo requires Python 3.11.

```bash
git clone --recurse-submodules <company-repository>
cd RoboJuDo
conda create -n robojudo python=3.11 -y
conda activate robojudo
pip install -e .
```

If the repository was cloned without submodules, fetch them explicitly:

```bash
git submodule update --init --recursive
```

The repository currently declares these submodules:

- `packages/unitree_cpp`
- `packages/zed_proxy`
- `third_party/phc`
- `third_party/mujoco_viewer`

`submodule_install.py` installs selected Python/C++ modules from already cloned submodules. It does not clone Git submodules.

```bash
python submodule_install.py
python submodule_install.py unitree_cpp
```

For real Unitree robots, install the official `unitree_sdk2`/`unitree_sdk2py` first, then install `packages/unitree_cpp` as described in [docs/unitree_setup.md](docs/unitree_setup.md).

## Supported tasks

### G1 LocoMimic

```bash
python scripts/run_pipeline.py -c g1_locomimic
python scripts/run_pipeline.py -c g1_locomimic_beyondmimic
python scripts/run_pipeline.py -c g1_locomimic_asap
python scripts/run_pipeline.py -c g1_locomimic_beyondmimic_real
python scripts/run_pipeline.py -c g1_locomimic_asap_real
python scripts/run_pipeline.py -c g1_locomimic_whole_body_tracking
python scripts/run_pipeline.py -c g1_locomimic_whole_body_tracking_real
```

The G1 LocoMimic configurations switch between a locomotion policy and motion policies. Keyboard mappings are defined by the selected config. The common mappings are `[` for mimic, `]` for locomotion, `;` for the next motion, and `'` for the previous motion.

### G1 AMP Parkour

```bash
python scripts/run_pipeline.py -c g1_amp_parkour
python scripts/run_pipeline.py -c g1_amp_parkour_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_hybrid_teacher_encoder_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_hybrid_native_amp_shoe_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_hybrid_native_amp_alignterrain_shoe_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_hybrid_native_amp_no_shoe_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_hybrid_native_amp_no_shoe_sim2real_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_hybrid_newteachers_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_hybrid_blindscale_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_shoe_edge_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_aligned_blind_shoe_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_aligned_blind_shoe_native_scale_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_aligned_blind_shoe_standstill_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_no_shoe_edge_curriculum_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_no_shoe_stair_contact_edge_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_aligned_blind_terrain
python scripts/run_pipeline.py -c g1_amp_parkour_stumblevolume_tuneslope
python scripts/run_pipeline.py -c g1_amp_parkour_stumblevolume_tuneslope_no_shoe
python scripts/run_pipeline.py -c g1_amp_parkour_real
```

### G1 Blind AMP Rough

MuJoCo simulations support optional [domain randomization](docs/mujoco_domain_randomization.md)
with `--domain-rand` (disabled by default); use `--domain-rand-seed 42` to reproduce its samples.

```bash
python scripts/run_pipeline.py -c g1_blind_amp_rough_no_shoe
python scripts/run_pipeline.py -c g1_blind_amp_rough_shoe
```

This October 6 `model_42500.pt` uses native MuJoCo joint order, pelvis IMU/gravity,
four time-major observation frames, and an external checkpoint normalizer via
`InstinctBlindAmpPolicy`. It uses the no-shoe model on a flat scene. The policy's
standing pose is restored on startup and manual reset (`I`).
`g1_blind_amp_rough_shoe` uses the same checkpoint and settings with the shoe
model on the same flat scene, including shoe collision geometry and friction.
The gamepad controls forward/backward `[-1.5, 3] m/s`, lateral `[-1, 1] m/s`, and
yaw `[-1.571, 1.571] rad/s`, with a `0.1` stick deadband. WASD/QE override the
gamepad while held; releasing them restores analog input. Connect Logitech
F310/F710 controllers in XInput/X mode before startup.

The simulation task uses the MuJoCo renderer depth path. `g1_amp_parkour_terrain` adds depth randomization and the bundled stair/platform/gap/slope course. Validate the exact policy and depth source in simulation before using the real-robot configuration.

`g1_amp_parkour_hybrid_teacher_encoder_terrain` uses the same course with the
Hybrid Student TeacherEncoder policy from run `2026-10-28_15-22-32_10-28-tunecurriculum`,
checkpoint `model_50000.pt`. Its actor, depth encoder, and fixed observation
normalizer are bundled under `assets/models/g1/instinct_parkour/`.
`g1_amp_parkour_no_shoe_stair_contact_edge_terrain` loads the no-shoe
`2026-11-20_11-25-52_11-20-noshoe-stair-contact-edge/model_26000.pt` MoE
checkpoint. Its domain randomization is enabled by default for friction, robot
mass and COM, PD gains, action delay, and joint observation noise. Use
`--no-domain-rand` to disable it or `--domain-rand-seed 43` to make the random
samples reproducible.
The `hybrid_newteachers` variant loads November 1 `model_38000.pt`; the
`hybrid_blindscale` variant loads November 1 `model_42000.pt`. Each uses its
training action scales. Both use depth input and inherit the same simulation controls.
`g1_amp_parkour_shoe_edge_terrain` loads November 4 shoe edge-curriculum
`model_28000.pt`, with its MoE actor, normalizer and shoe foot collision geometry.
Its gamepad range is forward `[0, 1] m/s`, no lateral motion, yaw `[-1, 1] rad/s`.
Keyboard presets remain available; reverse/lateral keyboard commands are outside this run's training distribution.
Training stair treads are 27-33 cm, so the 28 cm test staircase is within its training width range.
`g1_amp_parkour_hybrid_native_amp_shoe_terrain` loads
`2026-11-11_21-50-24_native-amp42500-depth28000/model_36000.pt` on the shoe terrain
model. Its actor combines four unscaled pelvis AMP frames with CNN depth features.
The matching checkpoint normalizer is sliced to these runtime inputs during export.
Gamepad ranges after the command curriculum are vx `[-0.6, 1.8]`, vy `[-0.5, 0.5]` m/s,
and yaw `[-1.2, 1.2]` rad/s. It inherits manual reset, push/fall controls and Renderer depth.
`g1_amp_parkour_hybrid_native_amp_alignterrain_shoe_terrain` loads
`2026-11-12_11-06-22_native-amp-alignterrain/model_28000.pt` with its own normalizer.
`g1_amp_parkour_hybrid_native_amp_no_shoe_terrain` loads the November 24
`2026-11-24_18-27-25_noshoe-blind42500-depth26000/model_28000.pt` checkpoint
on the no-shoe terrain model. Its default randomization matches the training
task's robot material range, sampling friction from `0.3` to `1.6`; mass,
COM, PD gains, action delay, and joint observation noise randomization remain
disabled. Use `--no-domain-rand` for the nominal model or
`--domain-rand-seed 43` to reproduce the friction sample.
Both tasks use the post-curriculum gamepad ranges vx `[-0.6, 1.8]`, vy `[-0.5, 0.5]` m/s,
and yaw `[-1.2, 1.2]` rad/s. Both tasks keep keyboard W at `0.8 m/s`.
`g1_amp_parkour_hybrid_native_amp_no_shoe_sim2real_terrain` loads
`2026-11-26_21-15-03_11-26-dorand/model_14000.pt`, trained with deployment-oriented
randomization. It uses the no-shoe model and enables friction `0.3-1.6`, torso COM
offset X/Y `±0.025 m`, encoder bias `±0.015 rad`, base angular velocity noise `±0.2`,
projected-gravity noise `±0.05`, joint-position noise `±0.01 rad`, joint-velocity noise
`±0.5 rad/s`, and action delay of `0-2` control steps. Mass and PD-gain randomization
are disabled. Use `--no-domain-rand` for a nominal comparison or
`--domain-rand-seed 43` for repeatable samples.
`g1_amp_parkour_aligned_blind_shoe_standstill_terrain` loads
`2026-11-11_10-47-51_shoe-blind-standstill-resume25k/model_37500.pt`, with its own
normalizer and the same shoe model, native action scales, and controls as the November 9 task.
`g1_amp_parkour_aligned_blind_shoe_native_scale_terrain` loads November 9
`2026-11-09_12-11-00_11-9-shoe-blind-native-scale/model_25000.pt` with its native
action scales and observation normalizer. It uses the shoe model without depth input,
manual reset, and the same gamepad command ranges as the November 4 blind task.
`g1_amp_parkour_aligned_blind_shoe_terrain` loads November 4 aligned blind shoe
`model_50000.pt`. It uses the shoe geometry without depth rendering. Its gamepad
ranges are vx `[-1.5, 3]`, vy `[-1, 1]` m/s and yaw `[-1.571, 1.571]` rad/s.
Connect a Logitech F310/F710 in XInput (X) mode before starting this simulation task.
Left stick controls forward/reverse `[-0.6, 1.8] m/s` and lateral `[-0.5, 0.5] m/s`;
right stick controls yaw `[-1.2, 1.2] rad/s`. Axes have a 0.1 deadband and continuous scaling outside it.
These are the current student's rough command curriculum limits after iteration 20000.
`algorithm.command_curriculum_final_ranges` in `params/agent.yaml` overrides the initial ranges in `env.yaml`.
Obstacle training uses forward speeds of `0.45-0.8 m/s`.
Buttons: A shuts down, B resets, X pushes, Y triggers a random fall.
Keyboard movement takes priority while held; W remains `0.8 m/s`.
To export another compatible checkpoint, run the following in the InstinctMJ Python environment:

```bash
python scripts/export_instinct_hybrid_parkour.py <run>/model_10000.pt --output-dir assets/models/g1/instinct_parkour/<policy_name>
```

### H2 LocoMimic

```bash
python scripts/run_pipeline.py -c h2_locomimic
python scripts/run_pipeline.py -c h2_amp_loco
python scripts/run_pipeline.py -c h2_locomimic_real
python scripts/run_pipeline.py -c h2_locomimic_real_upper_locked
```

H2 uses `UnitreeCppEnv` for real-robot operation. The LocoMimic controller maps `A` to shutdown, `Select` to locomotion, `Start` to mimic, `R1` to the next motion, and `L1` to the previous motion. Change `net_if` in the H2 real configuration to match the onboard Ethernet interface.

Read [docs/unitree_setup.md](docs/unitree_setup.md) before connecting a real robot. Check the emergency stop, DDS communication, low-state stream, default pose, and support position before starting a policy.

## Configuration model

Each task is a registered configuration class composed from:

- an environment (`MujocoEnv` or `UnitreeCppEnv`)
- one or more controllers (`KeyboardCtrl`, `JoystickCtrl`, or `UnitreeCtrl`)
- a policy adapter and its bundled model
- a pipeline (`RlPipeline` or `RlLocoMimicPipeline`)

Assets are resolved relative to the repository through `robojudo.config.global_path`. External training repositories are only needed by export utilities and are passed explicitly as command-line arguments.

## Development

```bash
pip install -e ".[dev]"
python -m unittest discover tests
pre-commit run --all-files
```

Run the focused configuration import checks before hardware testing. Real-robot configurations should be imported and inspected without starting the controller until the network interface and safety controls have been verified.

## License

This project is licensed under [CC BY 4.0](LICENSE). See the license file for the complete terms.
