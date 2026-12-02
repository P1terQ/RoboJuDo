"""Extract scalar windows without retaining unrelated training events."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
from tensorboard.compat.proto.event_pb2 import Event


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-step", type=int, default=28000)
    args = parser.parse_args()
    tags = (
        "Episode/Curriculum/terrain_levels",
        "Episode/Metrics/base_velocity/error_vel_xy",
        "Episode/Metrics/base_velocity/error_vel_yaw",
        "Episode/Metrics/base_velocity/standing_env_ratio",
        "Episode_Reward/rewards_action_rate_l2/timestep",
        "Episode_Reward/rewards_stand_still/timestep",
        "Train/mean_episode_length",
        "Train/mean_reward",
        "Episode_Termination/time_out",
        "Episode_Termination/base_contact",
        "Episode_Termination/bad_orientation",
        "Episode_Termination/root_height",
        "Episode_Termination/gap_ankle_below_ground",
    )
    values = defaultdict(list)
    for path in sorted(args.run.glob("events.out.tfevents.*")):
        for raw in RawEventFileLoader(str(path)).Load():
            event = Event.FromString(raw)
            if event.step > args.max_step:
                continue
            for value in event.summary.value:
                if value.tag in tags and value.HasField("simple_value"):
                    values[value.tag].append((event.step, value.simple_value))
    result = {}
    for tag, points in values.items():
        data = np.asarray(sorted(dict(points).items()))
        windows = {}
        for label, start, end in (("initial", 0, 2000), ("middle", 12000, 14000), ("final", 26000, 28000)):
            selected = data[(data[:, 0] >= start) & (data[:, 0] < end), 1]
            if len(selected):
                windows[label] = {"mean": float(selected.mean()), "samples": len(selected)}
        result[tag] = {"windows": windows, "last": data[-1].tolist(), "points": data[::100].tolist()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v["windows"] for k, v in result.items()}, indent=2))


if __name__ == "__main__":
    main()
