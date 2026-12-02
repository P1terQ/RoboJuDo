# Unitree setup

The G1 and H2 real-robot configurations in this repository use `UnitreeCppEnv`, which is backed by the official Unitree C++ SDK and the `packages/unitree_cpp` Python binding. The older `UnitreeEnv`/`unitree_sdk2py` path is not part of the supported company task set.

## SDK installation

Install the dependencies in this order:

1. Install the official [`unitree_sdk2`](https://github.com/unitreerobotics/unitree_sdk2) C++ SDK and make sure its headers and libraries are available in the environment.
2. Clone all Git submodules if needed:

   ```bash
   git submodule update --init --recursive
   ```

3. Install the bundled `unitree_cpp` package:

   ```bash
   python submodule_install.py unitree_cpp
   ```

4. Verify the Python environment:

   ```bash
   python -c "from robojudo.environment import UnitreeCppEnv; print(UnitreeCppEnv)"
   ```

If this import fails, check the official `unitree_sdk2` installation before debugging `unitree_cpp`.

## Network interface

Find the Ethernet interface connected to the robot with `ip link` or `ifconfig`. The interface is often `eth0` on an onboard PC, but it can also be a USB Ethernet name such as `enx...`.

Set the interface in the selected real-robot configuration. Do not assume that the interface name from another machine is valid:

```python
unitree=H2UnitreeCfg(
    net_if="eth0",
)
```

The G1 configurations use the corresponding `G1UnitreeCfg`. The interface must be set before starting the pipeline.

## Safety and communication checks

Before enabling a policy:

- keep the physical emergency stop within reach and test that it enters damping safely;
- put the robot in a clear area and use a support person for the first test;
- verify the robot is powered, the correct DDS domain/network is selected, and no other controller is publishing commands;
- verify that the low-state stream is available before enabling motion;
- confirm the default joint pose and the robot's initial stance match the selected config;
- keep the robot supported during the preparation/ramp phase;
- start with zero velocity commands and stop immediately if the torso, waist, or feet move unexpectedly.

Do not run a real-robot configuration solely to test whether the SDK import works. Use the import check above first.

## H2 real robot

H2 uses `UnitreeCppEnv` through `h2_real_env_cfg.py`. After setting `net_if`, run:

```bash
python scripts/run_pipeline.py -c h2_locomimic_real
```

For the upper-body locked test configuration:

```bash
python scripts/run_pipeline.py -c h2_locomimic_real_upper_locked
```

The H2 LocoMimic controller uses these buttons:

| Button | Action |
|---|---|
| `A` | Shutdown and enter the configured safe state |
| `Select` | Select the locomotion policy |
| `Start` | Select the mimic policy |
| `R1` | Select the next mimic motion |
| `L1` | Select the previous mimic motion |

The H2 AMP locomotion configuration is also available for simulation and hardware validation:

```bash
python scripts/run_pipeline.py -c h2_amp_loco
python scripts/run_pipeline.py -c h2_amp_loco_real
```

## G1 real robot

Use the G1 LocoMimic or Parkour real configuration only after validating the corresponding simulation task:

```bash
python scripts/run_pipeline.py -c g1_locomimic_beyondmimic_real
python scripts/run_pipeline.py -c g1_locomimic_asap_real
python scripts/run_pipeline.py -c g1_locomimic_whole_body_tracking_real
python scripts/run_pipeline.py -c g1_amp_parkour_real
```

The default G1 hardware interface in the configs is `eth0`; change it to the actual interface on the target machine. Parkour additionally requires a verified depth source and matching camera geometry.
