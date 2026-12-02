#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as sRot
from scipy.spatial.transform import Slerp


def _quat_wxyz_to_xyzw(quat: np.ndarray) -> np.ndarray:
    return np.asarray(quat, dtype=np.float32)[..., [1, 2, 3, 0]]


def _quat_xyzw_to_wxyz(quat: np.ndarray) -> np.ndarray:
    return np.asarray(quat, dtype=np.float32)[..., [3, 0, 1, 2]]


def _resample_motion(
    joint_pos: np.ndarray,
    base_pos_w: np.ndarray,
    base_quat_wxyz: np.ndarray,
    source_framerate: float,
    target_framerate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if np.isclose(source_framerate, target_framerate):
        return joint_pos.astype(np.float32), base_pos_w.astype(np.float32), base_quat_wxyz.astype(np.float32)

    time_max = (joint_pos.shape[0] - 1) / source_framerate
    num_frames = int(np.ceil(time_max * target_framerate))
    frame_idx = np.arange(num_frames, dtype=np.float32) / target_framerate * source_framerate
    frame_idx = frame_idx[frame_idx <= (joint_pos.shape[0] - 1)]

    front_idx = np.floor(frame_idx).astype(np.int64)
    back_idx = np.ceil(frame_idx).astype(np.int64)
    ratio = frame_idx - front_idx.astype(np.float32)

    ratio_col = ratio[:, None]
    joint_pos_out = (ratio_col * joint_pos[back_idx] + (1.0 - ratio_col) * joint_pos[front_idx]).astype(np.float32)
    base_pos_out = (ratio_col * base_pos_w[back_idx] + (1.0 - ratio_col) * base_pos_w[front_idx]).astype(np.float32)

    base_quat_out = np.empty((frame_idx.shape[0], 4), dtype=np.float32)
    for out_idx, (idx0, idx1, alpha) in enumerate(zip(front_idx, back_idx, ratio, strict=True)):
        if idx0 == idx1:
            base_quat_out[out_idx] = base_quat_wxyz[idx0]
            continue
        q0 = _quat_wxyz_to_xyzw(base_quat_wxyz[idx0])
        q1 = _quat_wxyz_to_xyzw(base_quat_wxyz[idx1])
        slerp = Slerp([0.0, 1.0], sRot.from_quat(np.stack([q0, q1], axis=0)))
        base_quat_out[out_idx] = _quat_xyzw_to_wxyz(slerp([float(alpha)]).as_quat()[0])

    return joint_pos_out, base_pos_out, base_quat_out


def _estimate_joint_vel(joint_pos: np.ndarray, framerate: float) -> np.ndarray:
    dt = 1.0 / framerate
    joint_vel = np.zeros_like(joint_pos, dtype=np.float32)
    if joint_pos.shape[0] <= 1:
        return joint_vel
    joint_vel[1:-1] = (joint_pos[2:] - joint_pos[:-2]) / (2.0 * dt)
    joint_vel[0] = (joint_pos[1] - joint_pos[0]) / (2.0 * dt)
    joint_vel[-1] = (joint_pos[-1] - joint_pos[-2]) / (2.0 * dt)
    return joint_vel


def convert_file(path: Path, target_framerate: float, overwrite: bool) -> Path:
    output_path = path.with_name(f"{path.stem}_{int(target_framerate)}hz{path.suffix}")
    if output_path.exists() and not overwrite:
        return output_path

    data = np.load(path, allow_pickle=True)
    source_framerate = float(data["framerate"])
    joint_pos, base_pos_w, base_quat_w = _resample_motion(
        np.asarray(data["joint_pos"], dtype=np.float32),
        np.asarray(data["base_pos_w"], dtype=np.float32),
        np.asarray(data["base_quat_w"], dtype=np.float32),
        source_framerate,
        target_framerate,
    )
    joint_vel = _estimate_joint_vel(joint_pos, target_framerate)

    np.savez(
        output_path,
        framerate=np.array(target_framerate, dtype=np.float32),
        joint_names=data["joint_names"],
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        base_pos_w=base_pos_w,
        base_quat_w=base_quat_w,
        source_file=str(path),
        source_framerate=np.array(source_framerate, dtype=np.float32),
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--motion-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "assets/motions/g1/instinct_shadowing",
    )
    parser.add_argument("--target-fps", type=float, default=50.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    files = sorted(args.motion_dir.glob("*_retargeted.npz")) + sorted(args.motion_dir.glob("*_retargetted.npz"))
    files = [path for path in files if not path.stem.endswith(f"_{int(args.target_fps)}hz")]
    if not files:
        raise SystemExit(f"No source retargeted motions found in {args.motion_dir}")

    for path in files:
        output_path = convert_file(path, args.target_fps, args.overwrite)
        data = np.load(output_path, allow_pickle=True)
        print(f"{path.name} -> {output_path.name}: fps={float(data['framerate'])}, frames={data['joint_pos'].shape[0]}")


if __name__ == "__main__":
    main()
