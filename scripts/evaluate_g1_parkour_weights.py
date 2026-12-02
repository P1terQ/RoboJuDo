"""Evaluate bundled G1 parkour exports with the RoboJuDo runtime adapter."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "assets/models/g1/instinct_parkour"
OBSTACLES = (
    ("stairs_up", 0.0, 0.0, 3.35),
    ("stairs_down", 3.30, 0.474, 4.80),
    ("platform_up", 4.70, 0.0, 6.50),
    ("platform_down", 6.50, 0.29, 7.70),
    ("gap", 7.70, 0.0, 9.70),
    ("slope_up", 9.50, 0.0, 11.80),
    ("slope_down", 11.80, 0.302, 13.60),
    # Ten risers up/down; 28 cm is OOD for older 30-35 cm runs, in-range for the shoe run.
    ("stairs_ood_10up_10down_14cm_x_28cm", 14.80, 0.0, 22.20),
)


def summarize(output):
    """Write transparent rankings; preserve all raw trial data alongside them."""
    results = json.loads((output / "results.json").read_text())
    rows = []
    for name, result in results.items():
        if result.get("error"):
            continue
        groups = {
            s: [e for e in result["episodes"] if e["scenario"] == s]
            for s in ("course", "obstacles", "tracking", "push", "fall")
        }
        if any(not episodes for episodes in groups.values()):
            continue

        rates = {s: float(np.mean([e["success"] for e in episodes])) for s, episodes in groups.items()}

        errors = np.sqrt(np.mean([np.square(e["velocity_rmse"]) for e in groups["tracking"]], axis=0))
        action = float(np.mean([e["action_delta_squared"] for e in groups["tracking"]]))
        linear = float(np.linalg.norm(errors[:2]))
        score = 100 * (
            0.25 * rates["course"]
            + 0.25 * rates["obstacles"]
            + 0.10 * rates["push"]
            + 0.10 * rates["fall"]
            + rates["tracking"]
            * (0.10 * np.exp(-linear / 0.25) + 0.10 * np.exp(-errors[2] / 0.5) + 0.10 * np.exp(-action / 0.10))
        )
        rows.append(
            {
                "weight": name,
                "score": round(float(score), 3),
                "course_success": rates["course"],
                "obstacle_success": rates["obstacles"],
                "push_stability": rates["push"],
                "tilt_recovery": rates["fall"],
                "tracking_survival": rates["tracking"],
                "vx_rmse": float(errors[0]),
                "vy_rmse": float(errors[1]),
                "yaw_rmse": float(errors[2]),
                "action_delta_squared": action,
                "target_rate_rad_s": float(np.mean([e["target_rate_rad_s"] for e in groups["tracking"]])),
                "episodes": len(result["episodes"]),
                "course_trials": len(groups["course"]),
                "obstacle_trials": len(groups["obstacles"]),
                "push_trials": len(groups["push"]),
                "tilt_trials": len(groups["fall"]),
                "tracking_trials": len(groups["tracking"]),
            }
        )
    rows.sort(key=lambda row: row["score"], reverse=True)
    if not rows:
        raise ValueError("No complete results to summarize")
    with (output / "ranking.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# G1 Parkour Sim2Sim Benchmark",
        "",
        "Measured in the bundled RoboJuDo MuJoCo scenes only. Percentages include trial counts in parentheses.",
        "",
        "| Weight | Score | Full course | Obstacles | Push stability | Tilt recovery | "
        "VX/VY/yaw RMSE | Action delta squared |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['weight']} | {row['score']:.1f} | "
            f"{row['course_success']:.0%} ({row['course_trials']}) | "
            f"{row['obstacle_success']:.0%} ({row['obstacle_trials']}) | "
            f"{row['push_stability']:.0%} ({row['push_trials']}) | "
            f"{row['tilt_recovery']:.0%} ({row['tilt_trials']}) | "
            f"{row['vx_rmse']:.3f}/{row['vy_rmse']:.3f}/{row['yaw_rmse']:.3f} | "
            f"{row['action_delta_squared']:.4f} |"
        )
    lines += [
        "",
        "## Protocol",
        "",
        f"- {len(rows)} bundled exports, using their runtime normalizer/joint-order/action-scale contracts.",
        "- Torso-base model with each task's shoe/no-shoe foot geometry; shared PD loop and Renderer depth path.",
        "- Course command: vx=0.8 m/s. Complete course and isolated obstacle starts are separate metrics.",
        "- Seeds vary lateral spawn, depth noise and disturbance direction/strength. See per-model trial counts.",
        "- Tracking: stop, +0.8, stop, -0.3, lateral +/-0.25 m/s, forward 0.5 plus yaw +/-0.5 rad/s, stop.",
        "  Each command lasts 2 s; RMSE excludes the first 0.5 s of each segment.",
        "- Push: 120-200 N for 0.15-0.25 s at t=2 s; stand command. Stability includes resisting without falling.",
        "- Tilt recovery: runtime P-key root tilt (roll 1.15-1.45 rad), height 0.35-0.55 m at t=2 s.",
        "  This tests recovery from a forced tilt/drop, not guaranteed settled prone/supine get-up.",
        "- Recovery: relative torso height >0.65 m, abs(roll/pitch)<0.60 rad continuously for 1 s, upright at end.",
        "- Action rate: mean squared raw network-action change per 50 Hz step, lower is smoother.",
        "  Also report PD target change in rad/s since different families have different action scales.",
        "- No automatic resets during a trial; fresh simulation/policy/depth state between trials.",
        "",
        "## Composite Score",
        "",
        "Score = 25*course_success + 25*obstacle_success + 10*push_stability + 10*tilt_recovery",
        "+ tracking_survival * [10*exp(-linear_RMSE/0.25) + 10*exp(-yaw_RMSE/0.5)",
        "+ 10*exp(-action_delta_squared/0.10)]. Linear RMSE = sqrt(vx_RMSE^2 + vy_RMSE^2).",
        "These are declared engineering weights, not a universal measure of policy quality.",
        "",
        "## Limits",
        "",
        "Three seeds give coarse success estimates, not statistically decisive differences.",
        "The fixed difficulty-0.6 course is one layout. Isolated starts omit preceding obstacle history.",
        "Only three push/tilt directions are sampled. Tilt success does not establish recovery from all falls.",
        "All families share the deployed RoboJuDo model; this measures deployment combinations, not training rewards.",
        "Do not use action smoothness alone to select a policy: a fallen robot can have low action changes.",
        "Source checkpoints may be from different iterations; the metadata and SHA256 values are in results.json.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\",
        "python scripts/evaluate_g1_parkour_weights.py --episodes 3 --workers 8",
        "```",
        "Use --resume to skip saved trials, or --summarize --output <directory> to regenerate this report.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    return rows


def make_config(name):
    from robojudo.config.g1.g1_custom_cfg import g1_amp_parkour_hybrid_teacher_encoder_terrain
    from robojudo.config.g1.policy.g1_instinct_parkour_policy_cfg import (
        G1InstinctParkourPolicyCfg,
        G1OfficialParkourPolicyCfg,
    )

    cfg = g1_amp_parkour_hybrid_teacher_encoder_terrain()
    metadata_path = MODEL_ROOT / name / "metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    if name == "official":
        cfg.policy = G1OfficialParkourPolicyCfg()
        contract = "official/raw/official-joint-order"
    elif name == "2026-11-04_23-24-19_11-4-shoe-2733-standstill":
        from robojudo.config.g1.g1_custom_cfg import g1_amp_parkour_shoe_edge_terrain

        cfg = g1_amp_parkour_shoe_edge_terrain()
        contract = "shoe-moe/normalized/mj-order"
    elif name == "2026-11-04_11-30-02_11-4-shoe-blind-action-scale":
        from robojudo.config.g1.g1_custom_cfg import g1_amp_parkour_aligned_blind_shoe_terrain

        cfg = g1_amp_parkour_aligned_blind_shoe_terrain()
        contract = "shoe-blind/normalized/mj-order"
    elif name == "2026-10-28_14-05-59_10-28-no-step-stair-curriculum":
        from robojudo.config.g1.g1_custom_cfg import g1_amp_parkour_no_shoe_edge_curriculum_terrain

        cfg = g1_amp_parkour_no_shoe_edge_curriculum_terrain()
        contract = "shoe-moe/normalized/mj-order"
    elif name == "2026-10-09_19-15-44_10-9-aligned_blind":
        from robojudo.config.g1.g1_custom_cfg import g1_amp_parkour_aligned_blind_terrain

        cfg = g1_amp_parkour_aligned_blind_terrain()
        contract = "no-shoe-blind/normalized/mj-order"
    elif name == "2026-11-07_15-30-29_11-7-stumblevolume-tuneslope":
        from robojudo.config.g1.g1_custom_cfg import g1_amp_parkour_stumblevolume_tuneslope

        cfg = g1_amp_parkour_stumblevolume_tuneslope()
        contract = "no-shoe-moe/normalized/mj-order"
    elif "Hybrid" in metadata.get("task_id", ""):
        cfg.policy.policy_name = name
        if name == "2026-11-01_15-14-12_11-1-hybrid-newteachers":
            cfg.policy.action_scales = G1InstinctParkourPolicyCfg().action_scales
        contract = "aligned-hybrid/normalized/mj-order"
    else:
        cfg.policy = G1InstinctParkourPolicyCfg(policy_name=name)
        contract = "legacy/normalized/mj-order"
    cfg.env.headless = True
    cfg.env.visualize_extras = False
    return cfg, contract, metadata


def rollout(
    env,
    policy,
    depth,
    seed,
    scenario,
    spawn=(0.0, 0.0),
    goal=None,
    lane_limit=1.3,
    heading_hold=False,
    trace_path=None,
):
    import mujoco

    np.random.seed(seed)
    state = policy.get_init_state()
    state["root_pos"] = state["root_pos"].copy()
    state["root_pos"][0], state["root_pos"][1] = spawn[0], np.random.uniform(-0.03, 0.03)
    state["root_pos"][2] += spawn[1]
    env.reborn()
    env.set_state(**state)
    policy.reset()
    depth.reset()
    dt = env.control_dt
    duration = 32.0 if scenario == "course" else (20.0 if scenario == "obstacles" else 18.0)
    steps = int(round(duration / dt))
    prev_action = prev_target = None
    action_sq, action_abs, target_rate, error_sq, pitch, positions = [], [], [], [], [], []
    tracking_segments, recovery_streak = {}, 0
    recovery_time = None
    disturbed = fell = False
    fell_after_disturbance = False
    perturbation = None
    first_lane_exit = None
    trace = []
    for step in range(steps):
        t = step * dt
        if scenario == "tracking":
            commands = (
                [0, 0, 0],
                [0.8, 0, 0],
                [0, 0, 0],
                [-0.3, 0, 0],
                [0, 0.25, 0],
                [0, -0.25, 0],
                [0.5, 0, 0.5],
                [0.5, 0, -0.5],
                [0, 0, 0],
            )
            command_index = min(int(t / 2), len(commands) - 1)
            command = np.asarray(commands[command_index], dtype=np.float32)
        elif scenario in ("push", "fall"):
            command = np.zeros(3, dtype=np.float32)
        else:
            command = np.asarray([0.8, 0, 0], dtype=np.float32)
            if heading_hold:
                command[2] = np.clip(-1.5 * env._base_rpy[2] - 0.4 * env.data.qpos[1], -1.0, 1.0)
        if scenario in ("push", "fall") and step == round(2.0 / dt):
            if scenario == "push":
                rng = np.random.default_rng(seed + 991)
                angle, force, duration = rng.uniform(-np.pi, np.pi), rng.uniform(120, 200), rng.uniform(0.15, 0.25)
                env._push_force[:] = [force * np.cos(angle), force * np.sin(angle), 0]
                env._push_steps = int(np.ceil(duration / env.sim_dt))
                perturbation = {"force_N": env._push_force.tolist(), "duration_s": duration}
            else:
                np.random.seed(seed + 991)
                env.random_fall()
                perturbation = {"root_pose": env.data.qpos[:7].tolist()}
            disturbed = True
        ctrl = depth.get_data()
        if "depth_history" not in ctrl:
            raise RuntimeError("Depth renderer unavailable; refusing to score fallback depth")
        ctrl["parkour_command_override"] = command
        obs, _ = policy.get_observation(env.get_data(), ctrl)
        target = policy.get_pd_target(obs)
        raw = policy.policy.last_action.copy()
        if prev_action is not None:
            action_sq.append(float(np.mean(np.square(raw - prev_action))))
            action_abs.append(float(np.mean(np.abs(raw - prev_action))))
            target_rate.append(float(np.mean(np.abs(target - prev_target)) / dt))
        prev_action, prev_target = raw, target
        env.step(target)
        policy.post_step_callback()
        rpy = np.asarray(env._base_rpy)
        # Group 0 contains terrain only. Relative height prevents normal stair
        # descent being counted as a fall just because world Z decreases.
        hit = np.zeros(1, dtype=np.int32)
        origin = env.data.qpos[:3].copy()
        origin[2] += 2.0
        distance = mujoco.mj_ray(
            env.model,
            env.data,
            origin,
            np.array([0.0, 0.0, -1.0]),
            np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
            1,
            -1,
            hit,
        )
        ground = origin[2] - distance if distance >= 0 else 0.0
        height = env.data.qpos[2] - ground
        upright = bool(height > 0.65 and np.max(np.abs(rpy[:2])) < 0.60)
        fallen_now = bool(np.max(np.abs(rpy[:2])) > 1.25 or height < 0.45)
        if first_lane_exit is None and abs(env.data.qpos[1]) > 1.3:
            first_lane_exit = {
                "time_s": (step + 1) * dt,
                "position": env.data.qpos[:3].tolist(),
                "rpy_deg": np.rad2deg(rpy).tolist(),
                "height": float(height),
            }
        if trace_path is not None:
            trace.append(
                [(step + 1) * dt, *env.data.qpos[:3], *rpy, height, *env.base_lin_vel, *command, int(fallen_now)]
            )
        fell |= fallen_now
        fell_after_disturbance |= disturbed and fallen_now
        pitch.append(float(abs(rpy[1])))
        positions.append(env.data.qpos[:3].copy())
        if t >= 0.5 and (scenario != "tracking" or t % 2 >= 0.5):
            velocity = np.r_[env.base_lin_vel[:2], env.base_ang_vel[2]]
            error = np.square(velocity - command)
            error_sq.append(error)
            if scenario == "tracking":
                tracking_segments.setdefault(str(command_index), []).append(error)
        if disturbed and t >= 2.25:
            recovery_streak = recovery_streak + 1 if upright else 0
            if recovery_streak >= round(1.0 / dt) and recovery_time is None:
                recovery_time = t - 2.0
        if not np.all(np.isfinite(env.data.qpos)):
            raise RuntimeError("Non-finite simulation state")
        if scenario in ("course", "obstacles") and (fallen_now or abs(env.data.qpos[1]) > lane_limit):
            break
        if goal is not None and env.data.qpos[0] >= goal:
            break
    pos = env.data.qpos[:3]
    success = (
        (disturbed and recovery_time is not None and upright)
        if scenario in ("push", "fall")
        else (pos[0] >= goal and not fallen_now and abs(pos[1]) < lane_limit if goal is not None else not fell)
    )
    if trace_path is not None:
        with Path(trace_path).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "time_s",
                    "x",
                    "y",
                    "z",
                    "roll",
                    "pitch",
                    "yaw",
                    "relative_height",
                    "vx_body",
                    "vy_body",
                    "vz_body",
                    "cmd_vx",
                    "cmd_vy",
                    "cmd_yaw",
                    "fall_flag",
                ]
            )
            writer.writerows(trace)
    return {
        "scenario": scenario,
        "seed": seed,
        "success": bool(success),
        "failure_reason": None
        if success
        else ("fall_threshold" if fallen_now else "lane_exit" if abs(pos[1]) > lane_limit else "timeout"),
        "first_lane_exit": first_lane_exit,
        "max_abs_y": float(np.max(np.abs(np.asarray(positions)[:, 1]))),
        "final_rpy_deg": np.rad2deg(env._base_rpy).tolist(),
        "fell": bool(fell),
        "disturbance_applied": disturbed,
        "perturbation": perturbation,
        "recovery_time_s": recovery_time,
        "fell_after_disturbance": bool(fell_after_disturbance),
        "final_position": pos.tolist(),
        "max_x": float(np.max(np.asarray(positions)[:, 0])),
        "duration_s": (step + 1) * dt,
        "velocity_rmse": np.sqrt(np.mean(error_sq, axis=0)).tolist() if error_sq else None,
        "tracking_segments_rmse": {k: np.sqrt(np.mean(v, axis=0)).tolist() for k, v in tracking_segments.items()},
        "mean_abs_pitch_deg": float(np.rad2deg(np.mean(pitch))),
        "action_delta_squared": float(np.mean(action_sq)) if action_sq else None,
        "action_delta_abs": float(np.mean(action_abs)) if action_abs else None,
        "target_rate_rad_s": float(np.mean(target_rate)) if target_rate else None,
    }


def evaluate_model(job):
    name, episodes, seed, scenarios, cpu, output_dir, resume = job
    os.sched_setaffinity(0, {cpu})
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    from robojudo.controller.ctrl_cfgs import MujocoDepthCtrlCfg
    from robojudo.controller.mujoco_depth_ctrl import MujocoDepthCtrl
    from robojudo.environment import MujocoEnv
    from robojudo.pipeline.rl_pipeline import PolicyWrapper

    cfg, contract, metadata = make_config(name)
    result = {"name": name, "contract": contract, "metadata": metadata, "episodes": []}
    existing_file = Path(output_dir, f"{name}.json")
    if resume and existing_file.exists():
        result = json.loads(existing_file.read_text())
        result.pop("error", None)
    completed = {(e["seed"], e["scenario"], e["obstacle"]) for e in result["episodes"]}
    result["artifact_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((MODEL_ROOT / name).iterdir()) if p.is_file()
    }
    env_cfg = cfg.env.model_copy(deep=True)
    policy = PolicyWrapper(cfg.policy, env_cfg.dof, "cpu")
    try:
        for terrain in (True, False):
            active = [s for s in scenarios if (s in ("course", "obstacles")) == terrain]
            if not active:
                continue
            if not terrain:
                suffix = "_shoe" if contract.startswith("shoe-") else ""
                env_cfg.xml = str(
                    ROOT / f"assets/robots/g1/g1_29dof_torsobase_popsicle_ground_parkour_scene{suffix}.xml"
                )
            env = MujocoEnv(env_cfg)
            env.update_dof_cfg(override_cfg=policy.cfg_action_dof)
            depth = MujocoDepthCtrl(MujocoDepthCtrlCfg(visualize_depth=False), env=env)
            try:
                for i in range(episodes):
                    for scenario in active:
                        cases = OBSTACLES if scenario == "obstacles" else [(scenario, 0, 0, 14.0 if terrain else None)]
                        for label, x, z, goal in cases:
                            if (seed + i, scenario, label) in completed:
                                continue
                            episode = rollout(env, policy, depth, seed + i, scenario, (x, z), goal)
                            episode["obstacle"] = label
                            result["episodes"].append(episode)
                            Path(output_dir, f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
                            print(
                                f"{name}: {label} success={episode['success']} x={episode['final_position'][0]:.2f}",
                                flush=True,
                            )
            finally:
                depth.post_step_callback(["[SHUTDOWN]"])
                env.shutdown()
    except Exception:
        result["error"] = traceback.format_exc()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--weights", nargs="+")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["course", "obstacles", "tracking", "push", "fall"],
        choices=["course", "obstacles", "tracking", "push", "fall"],
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/g1_parkour_eval")
    parser.add_argument("--summarize", action="store_true", help="Summarize existing results without simulation")
    parser.add_argument("--resume", action="store_true", help="Reuse completed trials from per-model JSON files")
    args = parser.parse_args()
    if args.summarize:
        for row in summarize(args.output):
            print(row)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    names = args.weights or sorted(p.name for p in MODEL_ROOT.iterdir() if (p / "actor.onnx").is_file())
    cpus = sorted(os.sched_getaffinity(0))
    jobs = [
        (n, args.episodes, args.seed, args.scenarios, cpus[i % len(cpus)], str(args.output), args.resume)
        for i, n in enumerate(names)
    ]
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        pending = {pool.submit(evaluate_model, job): job[0] for job in jobs}
        for future in as_completed(pending):
            name = pending[future]
            try:
                results[name] = future.result()
            except Exception:
                results[name] = {"error": traceback.format_exc()}
            Path(args.output, "results.json").write_text(json.dumps(results, indent=2) + "\n")
            print(f"Completed {name} ({len(results)}/{len(names)})", flush=True)
    Path(args.output, "protocol.json").write_text(
        json.dumps(
            {
                "episodes_per_scenario": args.episodes,
                "seed": args.seed,
                "scenarios": args.scenarios,
                "obstacles": OBSTACLES,
                "depth": "runtime MuJoCo Renderer, default noise std=0.02; seeded",
                "recovery": "upright >0.65m, abs(roll/pitch)<0.6 for 1s after disturbance",
                "action_rate": "mean squared raw network-action delta; target rate is rad/s",
            },
            indent=2,
        )
        + "\n"
    )
    if set(args.scenarios) == {"course", "obstacles", "tracking", "push", "fall"}:
        summarize(args.output)


if __name__ == "__main__":
    main()
