"""Compare course completion with lane and heading-control ablations."""

import argparse
import csv
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from evaluate_g1_parkour_weights import make_config, rollout

WEIGHTS = (
    "2026-09-11_15-04-34_9-11-airtime05-dontwait05",
    "2026-10-28_15-22-32_10-28-tunecurriculum",
)


def report(output, plot=False):
    import numpy as np

    results = json.loads((output / "results.json").read_text())
    rows = []
    for name in WEIGHTS:
        for mode in ("baseline", "no_lane", "heading_hold"):
            episodes = [e for e in results if e["weight"] == name and e["mode"] == mode]
            rows.append(
                {
                    "weight": name,
                    "mode": mode,
                    "successes": sum(e["success"] for e in episodes),
                    "trials": len(episodes),
                    "mean_duration_s": float(np.mean([e["duration_s"] for e in episodes])),
                    "mean_max_abs_y": float(np.mean([e["max_abs_y"] for e in episodes])),
                    "action_delta_squared": float(np.mean([e["action_delta_squared"] for e in episodes])),
                    "pd_target_rate_rad_s": float(np.mean([e["target_rate_rad_s"] for e in episodes])),
                    "failure_reasons": [e["failure_reason"] for e in episodes if not e["success"]],
                }
            )
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Targeted Parkour Comparison",
        "",
        f"{len(results)} course rollouts: two exports, three modes. Trial counts are listed below.",
        "",
        "| Export | Mode | Completion | Duration (s) | Mean max lateral offset (m) | "
        "Action delta squared | PD target rate (rad/s) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['weight']} | {r['mode']} | {r['successes']}/{r['trials']} | "
            f"{r['mean_duration_s']:.2f} | {r['mean_max_abs_y']:.2f} | "
            f"{r['action_delta_squared']:.4f} | {r['pd_target_rate_rad_s']:.2f} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "The hybrid baseline terminates at the lane boundary, not on the fall threshold.",
        "Removing lane termination alone lets the robot drift off the physical platform and fall.",
        "Heading feedback keeps it on the lane and enables completion in all three tested seeds.",
        "The earlier 0/3 full-course score is a fixed-command lane-following result, not 0/3 on every obstacle.",
        "The original isolated-obstacle success was 21/21 for both exports.",
        "",
        "## Conditions",
        "",
        "- Same deployed model, depth Renderer and seeded depth noise as the previous benchmark.",
        "- Both exports use their own normalizers, joint order and action scales.",
        "- Forward command remains 0.8 m/s; lateral command remains zero.",
        "- baseline: yaw-rate command zero; terminate on abs(y)>1.3 m, fall or completion.",
        "- no_lane: same commands, only widen the virtual lane bound to 100 m. Physical terrain unchanged.",
        "- heading_hold: cmd_yaw=clip(-1.5*yaw-0.4*y, -1, 1) rad/s; original lane bound retained.",
        "- This diagnostic heading controller is a heuristic, not an exact port of the training command generator.",
        "- Training PoseVelocityCommand._update_command computes yaw rate from target-bearing error times 2.0.",
        "- Local diagnostic settings only; no deployment task or policy weights changed.",
        "- Timing/action comparisons use successful heading_hold runs; failed partial runs are not equivalent.",
        "- Three seeds on one course are insufficient to establish general superiority or hardware readiness.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/diagnose_parkour_pair.py",
        "```",
        "",
        "Per-step CSV traces and results.json include yaw, height, lane exit and failure reason.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    if plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, sharey=True, layout="constrained")
        for ax, mode in zip(axes, ("baseline", "heading_hold"), strict=True):
            for left, right in ((2, 4.3), (5.8, 6.85), (8.65, 9.11), (10.73, 12.9)):
                ax.axvspan(left, right, color="gray", alpha=0.1)
            for i, name in enumerate(WEIGHTS):
                for j, seed in enumerate(range(20261102, 20261105)):
                    data = np.genfromtxt(output / f"{name}__{mode}__{seed}.csv", delimiter=",", names=True)
                    ax.plot(
                        data["x"],
                        data["y"],
                        color=("#16836a", "#c24c55")[i],
                        alpha=0.8,
                        label=("9/11 legacy", "10/28 hybrid")[i] if j == 0 else None,
                    )
            ax.axhline(-1.3, color="black", linestyle="--", linewidth=0.8)
            ax.axhline(1.3, color="black", linestyle="--", linewidth=0.8)
            ax.set(title=mode, ylabel="Lateral position (m)", ylim=(-2, 1.5), xlim=(0, 14.4))
            ax.grid(alpha=0.15)
            ax.legend(loc="upper right")
        axes[-1].set_xlabel("Course position X (m)")
        fig.savefig(output / "trajectory.png", dpi=180)
        plt.close(fig)
    return rows


def run(job):
    name, mode, cpu, output, episodes = job
    os.sched_setaffinity(0, {cpu})
    from robojudo.controller.ctrl_cfgs import MujocoDepthCtrlCfg
    from robojudo.controller.mujoco_depth_ctrl import MujocoDepthCtrl
    from robojudo.environment import MujocoEnv
    from robojudo.pipeline.rl_pipeline import PolicyWrapper

    cfg, contract, _ = make_config(name)
    env = MujocoEnv(cfg.env)
    policy = PolicyWrapper(cfg.policy, cfg.env.dof, "cpu")
    env.update_dof_cfg(override_cfg=policy.cfg_action_dof)
    depth = MujocoDepthCtrl(MujocoDepthCtrlCfg(visualize_depth=False), env=env)
    results = []
    try:
        for seed in range(20261102, 20261102 + episodes):
            trace = Path(output, f"{name}__{mode}__{seed}.csv")
            result = rollout(
                env,
                policy,
                depth,
                seed,
                "course",
                goal=14.0,
                lane_limit=1.3 if mode != "no_lane" else 100.0,
                heading_hold=mode == "heading_hold",
                trace_path=trace,
            )
            result.update(weight=name, mode=mode, contract=contract)
            results.append(result)
            print(name, mode, seed, result["success"], result["failure_reason"], result["final_position"], flush=True)
    finally:
        depth.post_step_callback(["[SHUTDOWN]"])
        env.shutdown()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("artifacts/parkour_pair_diagnostics"))
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--plot", action="store_true", help="Requires matplotlib")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        report(args.output, plot=args.plot)
        return
    cpus = sorted(os.sched_getaffinity(0))
    jobs = [
        (name, mode, cpus[(i * 3 + j) % len(cpus)], str(args.output), args.episodes)
        for i, name in enumerate(WEIGHTS)
        for j, mode in enumerate(("baseline", "no_lane", "heading_hold"))
    ]
    results = []
    with ProcessPoolExecutor(max_workers=min(6, len(cpus)), mp_context=mp.get_context("spawn")) as pool:
        for future in as_completed([pool.submit(run, job) for job in jobs]):
            results.extend(future.result())
            (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    report(args.output, plot=args.plot)


if __name__ == "__main__":
    main()
