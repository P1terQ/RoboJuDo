"""Controlled deployment comparison of full-velocity and curriculum exports."""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from evaluate_g1_parkour_weights import ROOT, make_config, rollout

OUTPUT = ROOT / "artifacts/fullvel_vs_curriculum"
CURRENT = "2026-10-28_15-22-32_10-28-tunecurriculum"
EXPORTS = {
    "fullvel_22000": OUTPUT / "exports/fullvel_22000",
    "curriculum_22000": OUTPUT / "exports/curriculum_22000",
    "curriculum_50000": ROOT / "assets/models/g1/instinct_parkour" / CURRENT,
}
COMMANDS = (
    [0, 0, 0],
    [0.8, 0, 0],
    [1.8, 0, 0],
    [3, 0, 0],
    [-0.6, 0, 0],
    [-1.5, 0, 0],
    [0, 0.5, 0],
    [0, 1, 0],
    [0, 0, 1.2],
    [0, 0, 1.5707963268],
)


def tracking(env, policy, depth, command, seed):
    import numpy as np

    np.random.seed(seed)
    env.reborn()
    state = policy.get_init_state()
    state["root_pos"] = state["root_pos"].copy()
    state["root_pos"][1] = np.random.uniform(-0.03, 0.03)
    env.set_state(**state)
    policy.reset()
    depth.reset()
    errors, velocities, actions, rates = [], [], [], []
    previous_raw = previous_target = None
    fell = False
    for step in range(round(8 / env.control_dt)):
        t = step * env.control_dt
        ctrl = depth.get_data()
        if "depth_history" not in ctrl:
            raise RuntimeError("Missing rendered depth")
        ctrl["parkour_command_override"] = np.asarray(command if t >= 2 else [0, 0, 0], dtype=np.float32)
        obs, _ = policy.get_observation(env.get_data(), ctrl)
        target = policy.get_pd_target(obs)
        raw = policy.policy.last_action.copy()
        env.step(target)
        policy.post_step_callback()
        fallen = env.data.qpos[2] < 0.45 or max(abs(env._base_rpy[:2])) > 1.25
        fell |= fallen
        if t >= 4:
            velocity = np.r_[env.base_lin_vel[:2], env.base_ang_vel[2]]
            velocities.append(velocity)
            errors.append(np.square(velocity - command))
            if previous_raw is not None:
                actions.append(float(np.mean(np.square(raw - previous_raw))))
                rates.append(float(np.mean(np.abs(target - previous_target)) / env.control_dt))
        previous_raw, previous_target = raw, target
    return {
        "scenario": "fixed_command",
        "seed": seed,
        "command": command,
        "success": not bool(fell),
        "velocity_mean": np.mean(velocities, axis=0).tolist(),
        "velocity_rmse": np.sqrt(np.mean(errors, axis=0)).tolist(),
        "action_delta_squared": float(np.mean(actions)),
        "target_rate_rad_s": float(np.mean(rates)),
    }


def worker(job):
    name, seed, terrain, cpu = job
    os.sched_setaffinity(0, {cpu})
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from robojudo.controller.ctrl_cfgs import MujocoDepthCtrlCfg
    from robojudo.controller.mujoco_depth_ctrl import MujocoDepthCtrl
    from robojudo.environment import MujocoEnv
    from robojudo.pipeline.rl_pipeline import PolicyWrapper

    cfg, _, _ = make_config(CURRENT)
    cfg.policy.policy_dir_override = str(EXPORTS[name])
    if not terrain:
        cfg.env.xml = str(ROOT / "assets/robots/g1/g1_29dof_torsobase_popsicle_ground_parkour_scene.xml")
    policy = PolicyWrapper(cfg.policy, cfg.env.dof, "cpu")
    env = MujocoEnv(cfg.env)
    env.update_dof_cfg(override_cfg=policy.cfg_action_dof)
    depth = MujocoDepthCtrl(MujocoDepthCtrlCfg(visualize_depth=False), env=env)
    results = []
    try:
        if terrain:
            for hold in (False, True):
                result = rollout(env, policy, depth, seed, "course", goal=14.0, heading_hold=hold)
                result["heading_hold"] = hold
                results.append(result)
        else:
            for command in COMMANDS:
                results.append(tracking(env, policy, depth, command, seed))
            for scenario in ("push", "fall"):
                results.append(rollout(env, policy, depth, seed, scenario))
    finally:
        depth.post_step_callback(["[SHUTDOWN]"])
        env.shutdown()
    for result in results:
        result["weight"] = name
    path = OUTPUT / f"{name}_{seed}_{'course' if terrain else 'flat'}.json"
    path.write_text(json.dumps(results, indent=2) + "\n")
    return str(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize()
        return
    cpus = sorted(os.sched_getaffinity(0))
    jobs = [
        (name, seed, terrain)
        for name in EXPORTS
        for seed in (20261102, 20261103, 20261104)
        for terrain in (False, True)
    ]
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as pool:
        futures = [
            pool.submit(worker, (*job, cpus[i % len(cpus)]))
            for i, job in enumerate(jobs)
            if not (OUTPUT / f"{job[0]}_{job[1]}_{'course' if job[2] else 'flat'}.json").exists()
        ]
        for future in as_completed(futures):
            print("Completed", future.result(), flush=True)
    summarize()


def summarize():
    import numpy as np

    episodes = []
    for path in sorted(OUTPUT.glob("*_2026*.json")):
        episodes.extend(json.loads(path.read_text()))
    (OUTPUT / "results.json").write_text(json.dumps(episodes, indent=2) + "\n")
    provenance = {
        name: {
            "metadata": json.loads((directory / "metadata.json").read_text()),
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir() if p.is_file()},
        }
        for name, directory in EXPORTS.items()
    }
    (OUTPUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    rows = []
    for name in EXPORTS:
        for command in COMMANDS:
            trials = [
                e
                for e in episodes
                if e["weight"] == name and e["scenario"] == "fixed_command" and e["command"] == command
            ]
            if not trials:
                continue
            velocity = np.mean([e["velocity_mean"] for e in trials], axis=0)
            rmse = np.sqrt(np.mean(np.square([e["velocity_rmse"] for e in trials]), axis=0))
            rows.append(
                {
                    "weight": name,
                    "command": str(command),
                    "survived": sum(e["success"] for e in trials),
                    "trials": len(trials),
                    "vx": velocity[0],
                    "vy": velocity[1],
                    "yaw": velocity[2],
                    "vx_rmse": rmse[0],
                    "vy_rmse": rmse[1],
                    "yaw_rmse": rmse[2],
                    "action_delta_squared": np.mean([e["action_delta_squared"] for e in trials]),
                    "target_rate_rad_s": np.mean([e["target_rate_rad_s"] for e in trials]),
                }
            )
    with (OUTPUT / "tracking.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# FullVel versus curriculum",
        "",
        "## Training contracts",
        "",
        "| Run | Rough vx (m/s) | Rough vy (m/s) | Rough yaw (rad/s) | Schedule |",
        "|---|---|---|---|---|",
        "| 10/26 fullVel | [-1.5, 3] | [-1, 1] | [-1.571, 1.571] | Full range from iteration 0 |",
        "| 10/28 initial | [-0.3, 1.2] | [-0.25, 0.25] | [-1, 1] | Through iteration 10000 |",
        "| 10/28 final | [-0.6, 1.8] | [-0.5, 0.5] | [-1.2, 1.2] | Linear expansion 10000-20000; fixed thereafter |",
        "",
        "Both saved configs initialize the student from aligned-blind model_35000, with resume=false.",
        "The depth and blind teachers are identical. This is not a continuation of the fullVel run.",
        "Curriculum progress depends on iteration count, not success. Historical motivation is not recorded.",
        "",
        "## Controlled simulation",
        "",
        "Same RoboJuDo hybrid adapter, PD/action scales, body model and Renderer-depth pipeline; own normalizers.",
        "Three seeds per export. Fixed commands: 2 s standing, then 6 s command; average/error over final 4 s.",
        "No reset during each trial, including falls. Each new trial starts from a fresh pose/history.",
        "Fixed-command trials use an infinite flat plane, not rough terrain. Only positive lateral/yaw sampled.",
        "Survival means no fall threshold crossing, not successful velocity tracking.",
        "",
        "| Export | Command vx/vy/yaw | Survived | Actual vx/vy/yaw | RMSE vx/vy/yaw | Action delta squared |",
        "|---|---|---|---|---|---|",
    ]
    training = json.loads((OUTPUT / "training_metrics.json").read_text())
    full, curriculum = (training[key] for key in sorted(training))
    metrics = (
        "Episode/Metrics/base_velocity/error_vel_xy",
        "Episode/Metrics/base_velocity/error_vel_yaw",
        "Episode_Termination/bad_orientation",
        "Episode_Termination/root_height",
        "Episode_Metrics/recovery_upright_fraction",
        "Train/mean_episode_length",
    )
    training_lines = [
        "",
        "## Training window means",
        "",
        "| Metric | FullVel 20-22k | Curriculum 20-22k | Curriculum 48-50k |",
        "|---|---|---|---|",
    ]
    for key in metrics:
        training_lines.append(
            f"| {key} | {full[key]['matched']['mean']:.5f} | "
            f"{curriculum[key]['matched']['mean']:.5f} | "
            f"{curriculum[key]['final']['mean']:.5f} |"
        )
    training_lines += [
        "",
        "Different command distributions and attained terrain levels confound direct training comparisons.",
    ]
    for row in rows:
        lines.append(
            f"| {row['weight']} | {row['command']} | {row['survived']}/{row['trials']} | "
            f"{row['vx']:.3f}/{row['vy']:.3f}/{row['yaw']:.3f} | "
            f"{row['vx_rmse']:.3f}/{row['vy_rmse']:.3f}/{row['yaw_rmse']:.3f} | "
            f"{row['action_delta_squared']:.4f} |"
        )
    lines += ["", "## Course and recovery", "", "| Export | Scenario | Success |", "|---|---|---|"]
    for name in EXPORTS:
        for scenario, hold in (("course", False), ("course", True), ("push", None), ("fall", None)):
            trials = [
                e
                for e in episodes
                if e["weight"] == name and e["scenario"] == scenario and (hold is None or e["heading_hold"] == hold)
            ]
            lines.append(
                f"| {name} | {scenario}{' heading hold' if hold else ''} | "
                f"{sum(e['success'] for e in trials)}/{len(trials)} |"
            )
    lines += [
        "",
        "Course vx=0.8; heading-hold uses clip(-1.5*yaw-0.4*y,-1,1). Same difficulty-0.6 course.",
        "Push=120-200 N for 0.15-0.25 s at t=2; tilt/drop uses runtime random_fall at t=2.",
        "Recovery requires torso height>0.65 m and abs roll/pitch<0.6 rad for 1 s and upright at end.",
        "Tilt/drop recovery is not a comprehensive prone/supine get-up test.",
        "",
        "## Limits",
        "",
        "Three seeds and one course do not establish broad superiority. "
        "Flat tracking does not validate rough tracking.",
        "22k comparisons control iteration count but not random training exposure; no causal ablation is claimed.",
        "Training tracking errors use different command distributions and cannot establish a matched-speed advantage.",
        "The training recovery_upright_fraction is not isolated recovery success probability.",
        "Raw training windows: training_metrics.json; trials: results.json; contracts/hashes: provenance.json.",
        "",
        "```bash",
        "MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\",
        "python scripts/compare_parkour_curriculum.py",
        "```",
        "",
    ]
    lines += training_lines
    (OUTPUT / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
