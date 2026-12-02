"""Targeted standing, stopping and heading-feedback evaluation for the shoe export."""

import json
import os

from evaluate_g1_parkour_weights import ROOT, make_config, rollout

WEIGHT = "2026-11-04_23-24-19_11-4-shoe-2733-standstill"
OUTPUT = ROOT / "artifacts/shoe_edge_28000_eval"


def main():
    available_cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {available_cpus[min(4, len(available_cpus) - 1)]})
    import numpy as np

    from robojudo.controller.ctrl_cfgs import MujocoDepthCtrlCfg
    from robojudo.controller.mujoco_depth_ctrl import MujocoDepthCtrl
    from robojudo.environment import MujocoEnv
    from robojudo.pipeline.rl_pipeline import PolicyWrapper

    results = []
    for terrain in (True, False):
        cfg, _, _ = make_config(WEIGHT)
        if not terrain:
            cfg.env.xml = str(ROOT / "assets/robots/g1/g1_29dof_torsobase_popsicle_ground_parkour_scene_shoe.xml")
        env = MujocoEnv(cfg.env)
        policy = PolicyWrapper(cfg.policy, cfg.env.dof, "cpu")
        env.update_dof_cfg(override_cfg=policy.cfg_action_dof)
        depth = MujocoDepthCtrl(MujocoDepthCtrlCfg(visualize_depth=False), env=env)
        try:
            for seed in (20261102, 20261103, 20261104):
                if terrain:
                    result = rollout(env, policy, depth, seed, "course", goal=14.0, heading_hold=True)
                    result["heading_hold"] = True
                else:
                    np.random.seed(seed)
                    env.reborn()
                    env.set_state(**policy.get_init_state())
                    policy.reset()
                    depth.reset()
                    trace, raw_actions = [], []
                    for step in range(round(16.0 / env.control_dt)):
                        t = step * env.control_dt
                        command = np.array([0.8 if 4 <= t < 8 else 0.0, 0, 0], dtype=np.float32)
                        ctrl = depth.get_data()
                        assert "depth_history" in ctrl
                        ctrl["parkour_command_override"] = command
                        obs, _ = policy.get_observation(env.get_data(), ctrl)
                        target = policy.get_pd_target(obs)
                        raw_actions.append(policy.policy.last_action.copy())
                        env.step(target)
                        policy.post_step_callback()
                        trace.append([t, *env.data.qpos[:3], *env.base_lin_vel[:2], *env._base_rpy])
                    trace = np.asarray(trace)
                    np.savetxt(
                        OUTPUT / f"stand_stop_{seed}.csv",
                        trace,
                        delimiter=",",
                        header="t,x,y,z,vx,vy,roll,pitch,yaw",
                        comments="",
                    )
                    result = {"scenario": "stand_stop", "seed": seed, "windows": {}}
                    delta = np.mean(np.diff(np.asarray(raw_actions), axis=0) ** 2, axis=1)
                    for label, start, end in (("initial_stand", 1, 4), ("forward", 5, 8), ("after_stop", 12, 16)):
                        rows = trace[(trace[:, 0] >= start) & (trace[:, 0] < end)]
                        result["windows"][label] = {
                            "mean_vx_vy": rows[:, 4:6].mean(axis=0).tolist(),
                            "rms_linear_speed": float(np.sqrt(np.mean(np.sum(rows[:, 4:6] ** 2, axis=1)))),
                            "displacement_xy": (rows[-1, 1:3] - rows[0, 1:3]).tolist(),
                            "mean_abs_pitch_deg": float(np.rad2deg(np.mean(np.abs(rows[:, 7])))),
                            "action_delta_squared": float(
                                delta[round(start / env.control_dt) : round(end / env.control_dt) - 1].mean()
                            ),
                        }
                    stopped = np.linalg.norm(trace[:, 4:6], axis=1) < 0.1
                    latency = None
                    streak = 0
                    for i in range(round(8 / env.control_dt), len(trace)):
                        streak = streak + 1 if stopped[i] else 0
                        if streak >= round(1 / env.control_dt):
                            latency = float(trace[i - streak + 1, 0] - 8)
                            break
                    result["stop_latency_s"] = latency
                    result["fell"] = bool(np.any(trace[:, 3] < 0.45) or np.any(abs(trace[:, 6:8]) > 1.25))
                results.append(result)
                (OUTPUT / "targeted_results.json").write_text(json.dumps(results, indent=2) + "\n")
                print(result, flush=True)
        finally:
            depth.post_step_callback(["[SHUTDOWN]"])
            env.shutdown()


if __name__ == "__main__":
    main()
