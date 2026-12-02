#!/usr/bin/env python3
"""Export InstinctMJ whole-body shadowing checkpoints for RoboJuDo runtime."""

from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
build_actor_critic = None


JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

POLICY_JOINT_NAMES = [
    "waist_pitch_joint",
    "waist_roll_joint",
    "waist_yaw_joint",
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


OBS_FORMAT = {
    "policy": OrderedDict(
        [
            ("joint_pos_ref", (10, 29)),
            ("joint_vel_ref", (10, 29)),
            ("position_ref", (10, 3)),
            ("rotation_ref", (10, 6)),
            ("projected_gravity", (3,)),
            ("base_ang_vel", (3,)),
            ("joint_pos", (29,)),
            ("joint_vel", (29,)),
            ("last_action", (29,)),
        ]
    ),
    "critic": OrderedDict(),
}


POLICY_KWARGS = {
    "class_name": "MoEActorCritic",
    "init_noise_std": 1.0,
    "actor_hidden_dims": [256, 256, 128],
    "critic_hidden_dims": [256, 256, 128],
    "activation": "elu",
    "num_moe_experts": 8,
    "moe_gate_hidden_dims": [128, 64],
    "encoder_configs": None,
    "critic_encoder_configs": None,
    "vae_encoder_kwargs": None,
    "vae_decoder_kwargs": None,
    "vae_latent_size": None,
    "vae_input_subobs_components": None,
    "vae_aux_subobs_components": None,
}


def _default_exports(instinct_root: Path, motion_root: Path) -> list[dict]:
    run_root = instinct_root / "logs/instinct_rl/g1_shadowing"
    return [
    {
        "policy_name": "InstinctMJ_WholebodyWalk_20260624",
        "checkpoint": run_root / "2026-06-24_14-06-28_wholebody_walk/model_24000.pt",
        "source_run": run_root / "2026-06-24_14-06-28_wholebody_walk",
        "motion_files": [
            motion_root / "walk1_subject1_retargeted.npz",
            motion_root / "walk1_subject2_retargeted.npz",
            motion_root / "walk1_subject5_retargeted.npz",
            motion_root / "walk2_subject1_retargeted.npz",
            motion_root / "walk2_subject3_retargeted.npz",
            motion_root / "walk2_subject4_retargeted.npz",
            motion_root / "walk3_subject1_retargeted.npz",
            motion_root / "walk3_subject2_retargeted.npz",
            motion_root / "walk3_subject3_retargeted.npz",
        ],
    },
    {
        "policy_name": "InstinctMJ_Walk1Subject2_20260624",
        "checkpoint": run_root / "2026-06-24_17-26-50_walk1subject2/model_22000.pt",
        "source_run": run_root / "2026-06-24_17-26-50_walk1subject2",
        "motion_files": [
            motion_root / "walk1_subject2_retargeted.npz",
        ],
    },
]


def _copy_motion_file(src: str, motion_dir: Path) -> str:
    src_path = Path(src)
    if not src_path.is_file():
        raise FileNotFoundError(f"Motion file not found: {src_path}")
    data = np.load(src_path, allow_pickle=True)
    joint_names = [str(item) for item in data["joint_names"].tolist()]
    if joint_names != JOINT_NAMES:
        raise ValueError(f"Unexpected joint order in {src_path}")
    dst_path = motion_dir / src_path.name
    if not dst_path.exists() or src_path.stat().st_size != dst_path.stat().st_size:
        dst_path.write_bytes(src_path.read_bytes())
    return dst_path.as_posix()


def _export_one(spec: dict, model_root: Path, motion_dir: Path) -> None:
    checkpoint_path = Path(spec["checkpoint"]).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    export_dir = model_root / spec["policy_name"]
    export_dir.mkdir(parents=True, exist_ok=True)
    motion_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    policy_cfg = dict(POLICY_KWARGS)
    class_name = policy_cfg.pop("class_name")
    actor_critic = build_actor_critic(
        class_name,
        policy_cfg,
        OBS_FORMAT,
        num_actions=29,
        num_rewards=1,
    )
    actor_state_dict = {
        key.removeprefix("actor."): value
        for key, value in checkpoint["model_state_dict"].items()
        if key.startswith("actor.")
    }
    actor_critic.actor.load_state_dict(actor_state_dict, strict=True)
    actor_critic.eval()

    normalizer = checkpoint["policy_normalizer_state_dict"]
    mean = normalizer["_mean"].cpu().numpy()
    std = normalizer["_std"].cpu().numpy()
    eps = 1e-2
    obs = torch.zeros(1, mean.reshape(-1).shape[0], dtype=torch.float32)

    with torch.no_grad():
        torch.onnx.export(
            actor_critic.actor,
            obs,
            export_dir / "actor.onnx",
            input_names=["input"],
            output_names=["output"],
            opset_version=12,
        )

    np.savez(
        export_dir / "policy_normalizer.npz",
        mean=mean,
        std=std,
        eps=np.asarray(eps, dtype=np.float32),
        until=np.asarray(-1, dtype=np.int64),
    )

    copied_motion_files = [_copy_motion_file(path, motion_dir) for path in spec["motion_files"]]
    metadata = {
        "policy_name": spec["policy_name"],
        "checkpoint": checkpoint_path.name,
        "source_run": Path(spec["source_run"]).name,
        "checkpoint_iter": int(checkpoint["iter"]),
        "obs_format": OBS_FORMAT,
        "num_actions": 29,
        "motion_joint_names": JOINT_NAMES,
        "policy_joint_names": POLICY_JOINT_NAMES,
        "motion_files": copied_motion_files,
    }
    (export_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[OK] Exported {spec['policy_name']} -> {export_dir}")


def main() -> None:
    global build_actor_critic

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--instinct-root",
        type=Path,
        required=True,
        help="Path to the external InstinctMJ checkout.",
    )
    parser.add_argument(
        "--motion-root",
        type=Path,
        required=True,
        help="Path to the external retargeted LAFAN motion directory.",
    )
    parser.add_argument(
        "--model-root",
        default=(REPO_ROOT / "assets/models/g1/instinct_shadowing").as_posix(),
    )
    parser.add_argument(
        "--motion-dir",
        default=(REPO_ROOT / "assets/motions/g1/instinct_shadowing").as_posix(),
    )
    args = parser.parse_args()

    instinct_src = args.instinct_root.expanduser().resolve() / "src"
    instinct_rl_src = instinct_src / "instinct-rl"
    for path in (instinct_src, instinct_rl_src):
        if path.as_posix() not in sys.path:
            sys.path.insert(0, path.as_posix())
    from instinct_rl.modules import build_actor_critic as imported_build_actor_critic

    build_actor_critic = imported_build_actor_critic

    model_root = Path(args.model_root).expanduser().resolve()
    motion_dir = Path(args.motion_dir).expanduser().resolve()
    for spec in _default_exports(args.instinct_root.expanduser().resolve(), args.motion_root.expanduser().resolve()):
        _export_one(spec, model_root, motion_dir)


if __name__ == "__main__":
    main()
