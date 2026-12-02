# MuJoCo Domain Randomization

Physics and joint observation randomization is disabled by default. Enable it at launch:

```bash
python scripts/run_pipeline.py -c g1_amp_parkour_stumblevolume_tuneslope --domain-rand
python scripts/run_pipeline.py -c g1_amp_parkour_stumblevolume_tuneslope_no_shoe --domain-rand
```

Use `--no-domain-rand` to explicitly disable it. `--domain-rand-seed 42` fixes the
physics and joint noise random streams; it does not seed camera noise or manual pushes.
These options are accepted only for `MujocoEnv`, including other G1/H2 simulation tasks.

| Parameter | Default randomized range | Sampling |
|---|---|---|
| Foot sliding friction | 0.3 to 1.6, shared by both feet | Reset |
| Robot body mass and inertia | Independent 0.9 to 1.1 scale per body | Reset |
| Torso center of mass | +/-0.02 m on each axis | Reset |
| Joint Kp and Kd | Independent 0.9 to 1.1 scales per joint | Reset |
| PD target delay | 0 to 2 control steps (0 to 40 ms at 50 Hz) | Reset |
| Joint position observation noise | Uniform +/-0.01 rad | Observation read |
| Joint velocity observation noise | Uniform +/-1 rad/s | Observation read |

Friction follows the November 7 run's material randomization interval. The other
ranges are deployment test settings, not an exact reproduction of training randomization.
Mass scaling includes inertia scaling. COM offsets apply to the configured `torso_name`.
Ground friction and torsion/rolling friction remain at their XML values; foot contact
priority ensures the sampled sliding friction wins over the ground.

Parameters are sampled on reset, reborn, and policy initial-state assignment.
Sampling always starts from the original XML parameters, avoiding accumulated changes.
The sampled friction, mass scale, COM offset and delay are printed in the log.
The delay buffer is cleared on reset and initially holds the current joint pose.

Joint noise affects the data returned to the policy, including its observation history.
The PD loop uses the true simulated joint positions and velocities.
Existing depth noise is controlled separately by `MujocoDepthCtrlCfg` and is unaffected
by `--no-domain-rand`.

All ranges and individual category switches can be adjusted in
`cfg.env.domain_rand` (`MujocoDomainRandCfg` in `robojudo/environment/env_cfgs.py`).
