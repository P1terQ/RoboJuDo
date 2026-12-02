# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

RoboJuDo is a **plug-and-play deploy framework for humanoid robots** (Unitree G1 and H2). It decouples **Controller**, **Environment**, and **Policy** into independently composable modules, making it easy to deploy policies on both simulation (MuJoCo) and real robots. Python 3.11+, Pydantic-based config system.

Part of the FRoM-W1 project. License: CC BY-NC 4.0.

## Quick Commands

```bash
# Install (after creating conda env with python=3.11)
pip install -e .

# Install optional submodules (edit submodule_cfg.yaml first to enable)
python submodule_install.py

# Lint/format
ruff check --fix --extend-ignore F841,E501 .
ruff format .

# Run sim2sim (default H2 LocoMimic config)
python scripts/run_pipeline.py

# Run with a named config (see robojudo/config/g1/g1_cfg.py for available configs)
python scripts/run_pipeline.py -c g1_locomimic_beyondmimic
python scripts/run_pipeline.py -c g1_locomimic_asap
python scripts/run_pipeline.py -c g1_amp_parkour
python scripts/run_pipeline.py -c h2_locomimic

# Sim2Real: update env_type and net_if in config, then
python scripts/run_pipeline.py -c g1_real
```

## Core Architecture

### Three-Layer Modular Design

Every module type follows the same pattern: **abstract base class → Pydantic config class → Registry for dynamic loading**.

```
Pipeline
  ├── Environment  (MuJoCo sim, real robot via Unitree SDK2/C++ bindings)
  ├── Controller[] (Joystick, Keyboard, Unitree remote, motion sources)
  └── Policy       (ONNX or TorchScript model that maps obs → action)
```

The main loop in `RlPipeline.step()`:
1. `env.update()` — read sensors / step simulation
2. `env.get_data()` → `Box` with dof_pos, dof_vel, base_quat, etc.
3. `ctrl_manager.get_ctrl_data(env_data)` — collect user/motion input
4. `policy.get_observation(env_data, ctrl_data)` — build observation vector
5. `policy.get_pd_target(obs)` → PD target positions
6. `env.step(pd_target)` — apply action

### Registry / Dynamic Import Pattern

Each module category uses a `Registry` for lazy imports:

```python
# In robojudo/policy/__init__.py:
policy_registry = Registry(package="robojudo.policy", base_class=Policy)
policy_registry.add("UnitreePolicy", ".unitree_policy")  # maps name → module path

# At runtime:
policy_class = getattr(robojudo.policy, "UnitreePolicy")  # triggers import
```

This means **registering a new module requires two changes**: (1) add the `registry.add()` line in `__init__.py`, (2) the module file must call `@policy_registry.register` on its class, or the name won't resolve at runtime.

Same applies to controllers (`ctrl_registry`), environments (`env_registry`), pipelines (`pipeline_registry`), and configs (`cfg_registry`).

### Config System

All configs extend `Config` (a thin `pydantic.BaseModel` wrapper). Configs use **inheritance** for sim2sim→sim2real:

```python
# g1_cfg.py
class g1(RlPipelineCfg):
    robot: str = "g1"
    env: G1MujocoEnvCfg = G1MujocoEnvCfg()
    ctrl: list = [JoystickCtrlCfg()]
    policy: G1UnitreeWoGaitPolicyCfg = G1UnitreeWoGaitPolicyCfg()

class g1_real(g1):
    env: G1RealEnvCfg = G1RealEnvCfg(env_type="UnitreeCppEnv", ...)
    ctrl: list = [UnitreeCtrlCfg()]
    do_safety_check: bool = True
```

Robot-specific configs live under `robojudo/config/{robot}/` with subdirectories for `ctrl/`, `env/`, `policy/`, `pipeline/`. Config classes are registered via `@cfg_registry.register` and discovered by importing the robot's config package (e.g., `import robojudo.config.g1` in `config/__init__.py`).

Config names are passed via `-c` CLI flag to `ConfigManager`, which looks them up in `cfg_registry`.

### DoFAdapter — Joint Name Remapping

Policies may expect different joint orderings than the environment provides. `DoFAdapter` (`robojudo/tools/dof.py`) handles this via name-based index matching:

```python
adapter = DoFAdapter(env_joint_names, policy_joint_names)
adapted_pos = adapter.fit(env_dof_pos)  # reorders to policy order
```

`RlPipeline.PolicyWrapper` wraps every policy with obs/action adapters so each policy sees its expected joint order. When adding a new policy, its `obs_dof` and `action_dof` configs must define the joint names it expects.

### Pipeline Types

Three pipeline configs, each with a corresponding pipeline class:

| PipelineCfg | Pipeline Class | Use Case |
|---|---|---|
| `RlPipelineCfg` | `RlPipeline` | Single policy deployment |
| `RlMultiPolicyPipelineCfg` | `RlMultiPolicyPipeline` | Switch between policies at runtime (no interpolation) |
| `RlLocoMimicPipelineCfg` | `RlLocoMimicPipeline` | Locomotion + motion mimic with smooth interpolation on switch |

### Controller Hierarchy

- `Controller` — standalone input source (joystick, keyboard, Unitree remote)
- `ControllerHook` — wraps/modifies prior controller output (used for motion sources that inject reference poses into ctrl_data)

Controllers emit trigger commands (e.g., `[POLICY_SWITCH]`, `[MOTION_RESET]`, `[SHUTDOWN]`, `[MOTION_FADE_IN]`) which the pipeline interprets to change behavior.

## Module Locations

- `robojudo/config/{robot}/` — Config files organized by robot (g1, h1, etc.)
- `robojudo/policy/` — Policy classes + `policy_cfgs.py` with all policy config types
- `robojudo/controller/` — Controller classes + `ctrl_cfgs.py`
- `robojudo/environment/` — Environment classes (MujocoEnv, UnitreeEnv, UnitreeCppEnv, DummyEnv)
- `robojudo/pipeline/` — Pipeline classes + `pipeline_cfgs.py`
- `robojudo/tools/` — Utilities: DoFAdapter, kinematics, retargeting, ZED odometry
- `robojudo/utils/` — General utilities: rotation, progress bars, logging
- `assets/models/{robot}/` — ONNX/TorchScript policy files
- `assets/motions/{robot}/` — Motion data files (npz, pt, pkl)
- `assets/robots/{robot}/` — MuJoCo XML scene files
- `third_party/` — Vendored dependencies (mujoco_viewer, PHC motion library)
- `scripts/` — Entry points: `run_pipeline.py`, `run_tracker_pipeline.py`, export/view utilities

## Adding a New Policy

1. Create policy class in `robojudo/policy/` extending `Policy`, decorate with `@policy_registry.register`
2. Create policy config in `robojudo/policy/policy_cfgs.py` extending `PolicyCfg`
3. Create robot-specific config in `robojudo/config/{robot}/policy/` with DoF definitions
4. Add `policy_registry.add("MyPolicy", ".my_policy")` in `robojudo/policy/__init__.py`
5. Import the robot-specific config in `robojudo/config/{robot}/g1_cfg.py`
6. Create a pipeline config class and register with `@cfg_registry.register`

## Optional Submodules

Controlled by `submodule_cfg.yaml`:
- **mujoco_viewer** — MuJoCo visualization (default enabled, needed for sim)
- **unitree_cpp** — C++ PyBind11 bindings for Unitree SDK2 (for real robot, lower latency than Python SDK)
- **phc** — PHC motion library (required by H2H, KungfuBot2, MotionTwistCtrl)
- **zed_proxy** — ZED camera odometry service

## Key Dependencies

- `torch` (CPU version recommended for deployment), `onnxruntime`, `mujoco`
- `pydantic` — all config classes
- `pygame`, `pynput` — joystick/keyboard input
- `python-box` — `Box` dict wrapper for env_data/ctrl_data access
- `zmq`, `msgpack`, `msgpack-numpy` — inter-process communication

## Linting & Formatting

Uses **ruff** (not black/isort/flake8 directly). Config in `pyproject.toml`:

```bash
ruff check --fix --extend-ignore F841,E501 .
ruff format .
```

Line length: 120. Pre-commit hooks run ruff-check and ruff-format.
