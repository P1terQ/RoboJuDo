import json
import logging
import os
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation as sRot
from scipy.spatial.transform import Slerp

from robojudo.environment.utils.mujoco_viz import MujocoVisualizer
from robojudo.policy import Policy, policy_registry
from robojudo.policy.policy_cfgs import PolicyCfg
from robojudo.tools.dof import DoFConfig
from robojudo.utils.util_func import get_gravity_orientation, quat_rotate_inverse_np

logger = logging.getLogger(__name__)


def _quat_wxyz_to_xyzw(quat: np.ndarray) -> np.ndarray:
    return np.asarray(quat, dtype=np.float32)[..., [1, 2, 3, 0]]


def _quat_xyzw_to_wxyz(quat: np.ndarray) -> np.ndarray:
    return np.asarray(quat, dtype=np.float32)[..., [3, 0, 1, 2]]


def _quat_to_tan_norm_wxyz(quat_wxyz: np.ndarray) -> np.ndarray:
    quat_xyzw = _quat_wxyz_to_xyzw(quat_wxyz)
    rot = sRot.from_quat(quat_xyzw.reshape(-1, 4))
    tan = rot.apply(np.tile(np.array([1.0, 0.0, 0.0]), (quat_xyzw.reshape(-1, 4).shape[0], 1)))
    norm = rot.apply(np.tile(np.array([0.0, 0.0, 1.0]), (quat_xyzw.reshape(-1, 4).shape[0], 1)))
    tan_norm = np.concatenate([tan, norm], axis=-1)
    return tan_norm.reshape(quat_wxyz.shape[:-1] + (6,)).astype(np.float32)


def _quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    r1 = sRot.from_quat(q1)
    r2 = sRot.from_quat(q2)
    return (r1 * r2).as_quat().astype(np.float32)


def _quat_inv_xyzw(quat: np.ndarray) -> np.ndarray:
    return sRot.from_quat(quat).inv().as_quat().astype(np.float32)


@dataclass
class _MotionClip:
    path: str
    joint_names: list[str]
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    base_pos_w: np.ndarray
    base_quat_wxyz: np.ndarray
    framerate: float

    @property
    def num_frames(self) -> int:
        return int(self.joint_pos.shape[0])


@policy_registry.register
class InstinctShadowingPolicy(Policy):
    """Run InstinctMJ whole-body shadowing actor-only exports inside RoboJuDo.

    The InstinctMJ training environment applies:
      processed_action = raw_action * action_scale + default_joint_pos
    RoboJuDo's PolicyWrapper adds default_joint_pos after get_action(), so this policy
    returns only raw_action * action_scale.
    """

    cfg_policy: PolicyCfg
    REFERENCE_SHADOW_MARKER_IDS = range(20200, 20350)

    def __init__(self, cfg_policy: PolicyCfg, device):
        if not os.path.isfile(cfg_policy.policy_file):
            raise FileNotFoundError(f"Model file not found at {cfg_policy.policy_file}")
        if not os.path.isfile(cfg_policy.normalizer_file):
            raise FileNotFoundError(f"Normalizer file not found at {cfg_policy.normalizer_file}")

        providers = self._get_onnx_providers(device)
        self.session = ort.InferenceSession(cfg_policy.policy_file, ort.SessionOptions(), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        normalizer = np.load(cfg_policy.normalizer_file)
        self.obs_mean = np.asarray(normalizer["mean"], dtype=np.float32).reshape(-1)
        self.obs_std = np.asarray(normalizer["std"], dtype=np.float32).reshape(-1)
        self.obs_eps = float(np.asarray(normalizer["eps"]).reshape(-1)[0])

        self.metadata = self._load_metadata(cfg_policy)
        cfg_policy = self._apply_metadata_config(cfg_policy, self.metadata)
        super().__init__(cfg_policy=cfg_policy, device="cpu")

        self.action_scales = np.asarray(self.cfg_policy.action_scales, dtype=np.float32)
        self.motion_clips = self._load_motion_clips()
        self.motion_idx = int(np.clip(self.cfg_policy.motion_index, 0, len(self.motion_clips) - 1))
        self.motion = self.motion_clips[self.motion_idx]
        self.motion_anchor_pos: np.ndarray | None = None
        self.motion_anchor_yaw: sRot | None = None

        self.reference_shadow_edges = self._build_reference_shadow_edges()
        self.reset()

    @staticmethod
    def _get_onnx_providers(device: str) -> list[str]:
        available = ort.get_available_providers()
        if device == "tensorrt" and "TensorrtExecutionProvider" in available:
            return ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        if device.startswith("cuda") and "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if device.startswith("cuda"):
            logger.warning("CUDAExecutionProvider is unavailable for onnxruntime; using CPUExecutionProvider.")
        return ["CPUExecutionProvider"]

    @staticmethod
    def _load_metadata(cfg_policy: PolicyCfg) -> dict:
        metadata_path = os.path.join(cfg_policy.policy_dir, "metadata.json")
        if not os.path.isfile(metadata_path):
            return {}
        with open(metadata_path, encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _metadata_float_list(metadata: dict, key: str) -> list[float] | None:
        values = metadata.get(key)
        if values is None:
            return None
        return [float(value) for value in values]

    @classmethod
    def _apply_metadata_config(cls, cfg_policy: PolicyCfg, metadata: dict) -> PolicyCfg:
        joint_names = metadata.get("joint_names")
        if not joint_names:
            return cfg_policy

        dof_config = DoFConfig(
            joint_names=[str(name) for name in joint_names],
            default_pos=cls._metadata_float_list(metadata, "default_joint_pos"),
            stiffness=cls._metadata_float_list(metadata, "joint_stiffness"),
            damping=cls._metadata_float_list(metadata, "joint_damping"),
            torque_limits=cls._metadata_float_list(metadata, "torque_limits"),
        )
        updates = {
            "obs_dof": dof_config,
            "action_dof": dof_config,
        }
        action_scales = cls._metadata_float_list(metadata, "action_scale")
        if action_scales is not None:
            updates["action_scales"] = action_scales
        if "num_reference_frames" in metadata:
            updates["num_reference_frames"] = int(metadata["num_reference_frames"])
        if "control_dt" in metadata:
            updates["control_dt"] = float(metadata["control_dt"])
        return cfg_policy.model_copy(update=updates)

    def _load_motion_clips(self) -> list[_MotionClip]:
        motion_files = list(self.cfg_policy.motion_files)
        if not motion_files:
            motion_files = self.metadata.get("motion_files", [])
        if not motion_files:
            raise ValueError(f"No motion files configured for {self.cfg_policy.policy_name}")

        clips: list[_MotionClip] = []
        for path in motion_files:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Motion file not found at {path}")
            data = np.load(path, allow_pickle=True)
            joint_names = [str(item) for item in data["joint_names"].tolist()]
            missing_joints = [name for name in self.cfg_obs_dof.joint_names if name not in joint_names]
            if missing_joints:
                raise ValueError(f"Motion joint order mismatch in {path}. Missing joints: {missing_joints}")
            motion_to_policy_ids = [joint_names.index(name) for name in self.cfg_obs_dof.joint_names]
            joint_pos = np.asarray(data["joint_pos"], dtype=np.float32)[:, motion_to_policy_ids]
            base_pos_w = np.asarray(data["base_pos_w"], dtype=np.float32)
            base_quat_wxyz = np.asarray(data["base_quat_w"], dtype=np.float32)
            framerate = float(data["framerate"])
            joint_vel_data = data["joint_vel"] if "joint_vel" in data.files else None
            joint_vel = None
            if joint_vel_data is not None:
                joint_vel = np.asarray(joint_vel_data, dtype=np.float32)[:, motion_to_policy_ids]

            joint_pos, base_pos_w, base_quat_wxyz, framerate = self._resample_motion(
                joint_pos,
                base_pos_w,
                base_quat_wxyz,
                framerate,
            )
            if joint_vel is None or joint_vel.shape[0] != joint_pos.shape[0]:
                joint_vel = self._estimate_joint_vel(joint_pos, framerate)
            clips.append(
                _MotionClip(
                    path=path,
                    joint_names=list(self.cfg_obs_dof.joint_names),
                    joint_pos=joint_pos,
                    joint_vel=joint_vel,
                    base_pos_w=base_pos_w,
                    base_quat_wxyz=base_quat_wxyz,
                    framerate=framerate,
                )
            )
        return clips

    def _target_motion_framerate(self, source_framerate: float) -> float:
        motion_source = self.metadata.get("motion_source", {})
        target_framerate = motion_source.get("motion_target_framerate")
        if target_framerate is None:
            target_framerate = self.metadata.get("motion_target_framerate")
        if target_framerate is None:
            return float(source_framerate)
        return float(target_framerate)

    def _resample_motion(
        self,
        joint_pos: np.ndarray,
        base_pos_w: np.ndarray,
        base_quat_wxyz: np.ndarray,
        framerate: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        target_framerate = self._target_motion_framerate(framerate)
        if np.isclose(target_framerate, framerate):
            return joint_pos, base_pos_w, base_quat_wxyz, framerate

        time_max = (joint_pos.shape[0] - 1) / framerate
        num_frames = int(np.ceil(time_max * target_framerate))
        frame_idx = np.arange(num_frames, dtype=np.float32) / target_framerate * framerate
        frame_idx = frame_idx[frame_idx <= (joint_pos.shape[0] - 1)]

        front_idx = np.floor(frame_idx).astype(np.int64)
        back_idx = np.ceil(frame_idx).astype(np.int64)
        ratio = frame_idx - front_idx.astype(np.float32)

        ratio_col = ratio[:, None]
        joint_pos_resampled = (
            ratio_col * joint_pos[back_idx] + (1.0 - ratio_col) * joint_pos[front_idx]
        ).astype(np.float32)
        base_pos_resampled = (
            ratio_col * base_pos_w[back_idx] + (1.0 - ratio_col) * base_pos_w[front_idx]
        ).astype(np.float32)

        base_quat_resampled = np.empty((frame_idx.shape[0], 4), dtype=np.float32)
        for out_idx, (idx0, idx1, alpha) in enumerate(zip(front_idx, back_idx, ratio, strict=True)):
            if idx0 == idx1:
                base_quat_resampled[out_idx] = base_quat_wxyz[idx0]
                continue
            q0 = _quat_wxyz_to_xyzw(base_quat_wxyz[idx0])
            q1 = _quat_wxyz_to_xyzw(base_quat_wxyz[idx1])
            slerp = Slerp([0.0, 1.0], sRot.from_quat(np.stack([q0, q1], axis=0)))
            base_quat_resampled[out_idx] = _quat_xyzw_to_wxyz(slerp([float(alpha)]).as_quat()[0])

        return joint_pos_resampled, base_pos_resampled, base_quat_resampled, target_framerate

    @staticmethod
    def _estimate_joint_vel(joint_pos: np.ndarray, framerate: float) -> np.ndarray:
        dt = 1.0 / framerate
        joint_vel = np.zeros_like(joint_pos, dtype=np.float32)
        if joint_pos.shape[0] <= 1:
            return joint_vel
        joint_vel[1:-1] = (joint_pos[2:] - joint_pos[:-2]) / (2.0 * dt)
        joint_vel[0] = (joint_pos[1] - joint_pos[0]) / (2.0 * dt)
        joint_vel[-1] = (joint_pos[-1] - joint_pos[-2]) / (2.0 * dt)
        return joint_vel

    @staticmethod
    def _estimate_root_vel(
        base_pos_w: np.ndarray,
        base_quat_wxyz: np.ndarray,
        framerate: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        dt = 1.0 / framerate
        lin_vel = np.zeros_like(base_pos_w, dtype=np.float32)
        ang_vel = np.zeros_like(base_pos_w, dtype=np.float32)
        if base_pos_w.shape[0] <= 1:
            return lin_vel, ang_vel

        lin_vel[1:-1] = (base_pos_w[2:] - base_pos_w[:-2]) / (2.0 * dt)
        lin_vel[0] = (base_pos_w[1] - base_pos_w[0]) / (2.0 * dt)
        lin_vel[-1] = (base_pos_w[-1] - base_pos_w[-2]) / (2.0 * dt)

        quat_xyzw = _quat_wxyz_to_xyzw(base_quat_wxyz)
        for idx in range(1, base_quat_wxyz.shape[0] - 1):
            delta = sRot.from_quat(quat_xyzw[idx + 1]) * sRot.from_quat(quat_xyzw[idx - 1]).inv()
            ang_vel[idx] = (delta.as_rotvec() / (2.0 * dt)).astype(np.float32)
        delta_first = sRot.from_quat(quat_xyzw[1]) * sRot.from_quat(quat_xyzw[0]).inv()
        delta_last = sRot.from_quat(quat_xyzw[-1]) * sRot.from_quat(quat_xyzw[-2]).inv()
        ang_vel[0] = (delta_first.as_rotvec() / (2.0 * dt)).astype(np.float32)
        ang_vel[-1] = (delta_last.as_rotvec() / (2.0 * dt)).astype(np.float32)
        return lin_vel, ang_vel

    @staticmethod
    def _build_reference_shadow_edges() -> list[tuple[str, str]]:
        return [
            ("pelvis", "left_hip_roll_link"),
            ("left_hip_roll_link", "left_knee_link"),
            ("left_knee_link", "left_ankle_roll_link"),
            ("pelvis", "right_hip_roll_link"),
            ("right_hip_roll_link", "right_knee_link"),
            ("right_knee_link", "right_ankle_roll_link"),
            ("pelvis", "torso_link"),
            ("torso_link", "left_shoulder_roll_link"),
            ("left_shoulder_roll_link", "left_elbow_link"),
            ("left_elbow_link", "left_wrist_yaw_link"),
            ("torso_link", "right_shoulder_roll_link"),
            ("right_shoulder_roll_link", "right_elbow_link"),
            ("right_elbow_link", "right_wrist_yaw_link"),
        ]

    def reset(self):
        self.timestep: float = self.cfg_policy.start_timestep
        self.flag_motion_done = False
        self.play_speed: float = 1.0
        self.motion_anchor_pos = None
        self.motion_anchor_yaw = None
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)

    def reset_alignment(self):
        self.motion_anchor_pos = None
        self.motion_anchor_yaw = None

    def post_step_callback(self, commands: list[str] | None = None):
        self.timestep += 1 * self.play_speed
        if self._end_timestep() <= self.timestep:
            self.play_speed = 0.0
            self.flag_motion_done = True

        for command in commands or []:
            match command:
                case "[MOTION_RESET]":
                    self.reset()
                case "[MOTION_FADE_IN]":
                    self.play_speed = 1.0
                    self.flag_motion_done = False
                    self.reset_alignment()
                case "[MOTION_FADE_OUT]":
                    self.play_speed = 0.0

    def _end_timestep(self) -> int:
        max_timestep = int(self.cfg_policy.max_timestep)
        motion_end = int(np.floor((self.motion.num_frames - 1) / (self.motion.framerate * self.cfg_policy.control_dt)))
        if max_timestep > 0:
            return min(max_timestep, motion_end)
        return motion_end

    def _frame_index(self, offset: int = 0) -> int:
        idx = int(round(self.timestep + offset))
        return int(np.clip(idx, 0, self._end_timestep()))

    def _reference_window_indices(self) -> np.ndarray:
        return np.asarray(
            [self._frame_index(i) for i in range(int(self.cfg_policy.num_reference_frames))],
            dtype=np.int64,
        )

    def _raw_frame(self, control_timestep: float) -> tuple[int, int, float]:
        raw = float(control_timestep) * float(self.cfg_policy.control_dt) * self.motion.framerate
        raw = float(np.clip(raw, 0.0, self.motion.num_frames - 1))
        idx0 = int(np.floor(raw))
        idx1 = min(idx0 + 1, self.motion.num_frames - 1)
        alpha = raw - idx0
        return idx0, idx1, alpha

    def _sample_motion(self, control_timestep: float) -> dict[str, np.ndarray]:
        idx0, idx1, alpha = self._raw_frame(control_timestep)
        blend0 = 1.0 - alpha
        joint_pos = blend0 * self.motion.joint_pos[idx0] + alpha * self.motion.joint_pos[idx1]
        joint_vel = blend0 * self.motion.joint_vel[idx0] + alpha * self.motion.joint_vel[idx1]
        base_pos_w = blend0 * self.motion.base_pos_w[idx0] + alpha * self.motion.base_pos_w[idx1]

        q0 = _quat_wxyz_to_xyzw(self.motion.base_quat_wxyz[idx0])
        q1 = _quat_wxyz_to_xyzw(self.motion.base_quat_wxyz[idx1])
        if idx0 == idx1:
            base_quat_wxyz = self.motion.base_quat_wxyz[idx0].copy()
        else:
            slerp = Slerp([0.0, 1.0], sRot.from_quat(np.stack([q0, q1], axis=0)))
            base_quat_wxyz = _quat_xyzw_to_wxyz(slerp([alpha]).as_quat()[0])

        return {
            "joint_pos": joint_pos.astype(np.float32),
            "joint_vel": joint_vel.astype(np.float32),
            "base_pos_w": base_pos_w.astype(np.float32),
            "base_quat_wxyz": base_quat_wxyz.astype(np.float32),
        }

    def _sample_motion_window(self) -> dict[str, np.ndarray]:
        samples = [self._sample_motion(step) for step in self._reference_window_indices()]
        return {
            "joint_pos": np.stack([sample["joint_pos"] for sample in samples], axis=0),
            "joint_vel": np.stack([sample["joint_vel"] for sample in samples], axis=0),
            "base_pos_w": np.stack([sample["base_pos_w"] for sample in samples], axis=0),
            "base_quat_wxyz": np.stack([sample["base_quat_wxyz"] for sample in samples], axis=0),
        }

    def _robot_root(self, env_data) -> tuple[np.ndarray, np.ndarray]:
        if self.cfg_policy.use_torso_frame and env_data.torso_pos is not None and env_data.torso_quat is not None:
            return np.asarray(env_data.torso_pos, dtype=np.float32), np.asarray(env_data.torso_quat, dtype=np.float32)
        base_pos = env_data.base_pos if env_data.base_pos is not None else np.zeros(3, dtype=np.float32)
        return np.asarray(base_pos, dtype=np.float32), np.asarray(env_data.base_quat, dtype=np.float32)

    def _robot_root_ang_vel(self, env_data) -> np.ndarray:
        if self.cfg_policy.use_torso_frame and env_data.torso_ang_vel is not None:
            torso_ang_vel = np.asarray(env_data.torso_ang_vel, dtype=np.float32)
            if env_data.torso_quat is not None:
                # FK-backed torso velocities come from MuJoCo cvel (world frame),
                # while InstinctMJ trains base_ang_vel in the root body frame.
                return quat_rotate_inverse_np(np.asarray(env_data.torso_quat, dtype=np.float32), torso_ang_vel)
            return torso_ang_vel
        return np.asarray(env_data.base_ang_vel, dtype=np.float32)

    def _ensure_motion_alignment(self, env_data) -> None:
        if self.motion_anchor_pos is not None and self.motion_anchor_yaw is not None:
            return
        robot_pos, robot_quat = self._robot_root(env_data)
        sample0 = self._sample_motion(self.timestep)
        ref_pos0 = sample0["base_pos_w"].copy()
        ref_quat0_xyzw = _quat_wxyz_to_xyzw(sample0["base_quat_wxyz"])

        robot_yaw = sRot.from_euler("z", sRot.from_quat(robot_quat).as_euler("xyz")[2])
        ref_yaw = sRot.from_euler("z", sRot.from_quat(ref_quat0_xyzw).as_euler("xyz")[2])
        self.motion_anchor_yaw = robot_yaw * ref_yaw.inv()
        self.motion_anchor_pos = robot_pos - self.motion_anchor_yaw.apply(ref_pos0)

    def _aligned_ref_pos(self, positions: np.ndarray) -> np.ndarray:
        if self.motion_anchor_pos is None or self.motion_anchor_yaw is None:
            return positions.copy()
        return (self.motion_anchor_pos + self.motion_anchor_yaw.apply(positions)).astype(np.float32)

    def _aligned_ref_quat_xyzw(self, quat_wxyz: np.ndarray) -> np.ndarray:
        quat_xyzw = _quat_wxyz_to_xyzw(quat_wxyz)
        if self.motion_anchor_yaw is None:
            return quat_xyzw.astype(np.float32)
        rot = self.motion_anchor_yaw * sRot.from_quat(quat_xyzw.reshape(-1, 4))
        return rot.as_quat().reshape(quat_xyzw.shape).astype(np.float32)

    def _position_ref(self, env_data, ref_pos: np.ndarray, ref_quat_wxyz: np.ndarray) -> np.ndarray:
        del env_data
        anchor_pos = ref_pos[0]
        anchor_quat_xyzw = _quat_wxyz_to_xyzw(ref_quat_wxyz[0])
        return quat_rotate_inverse_np(anchor_quat_xyzw, ref_pos - anchor_pos).reshape(-1).astype(np.float32)

    def _rotation_ref(self, env_data, ref_quat_wxyz: np.ndarray) -> np.ndarray:
        _, robot_quat_xyzw = self._robot_root(env_data)
        robot_inv = _quat_inv_xyzw(robot_quat_xyzw)
        ref_quat_xyzw = self._aligned_ref_quat_xyzw(ref_quat_wxyz)
        relative_xyzw = np.asarray([_quat_mul_xyzw(robot_inv, quat) for quat in ref_quat_xyzw], dtype=np.float32)
        return _quat_to_tan_norm_wxyz(_quat_xyzw_to_wxyz(relative_xyzw)).reshape(-1).astype(np.float32)

    def _reference_root_for_viz(self, env_data, control_timestep: int) -> tuple[np.ndarray, np.ndarray]:
        self._ensure_motion_alignment(env_data)
        sample = self._sample_motion(control_timestep)
        pos = self._aligned_ref_pos(sample["base_pos_w"][None, :])[0]
        quat = self._aligned_ref_quat_xyzw(sample["base_quat_wxyz"])
        return pos, quat

    def get_observation(self, env_data, ctrl_data):
        del ctrl_data
        self._ensure_motion_alignment(env_data)
        motion_window = self._sample_motion_window()
        _, root_quat = self._robot_root(env_data)

        joint_pos_ref = (motion_window["joint_pos"] - self.default_dof_pos).reshape(-1)
        joint_vel_ref = motion_window["joint_vel"].reshape(-1)
        position_ref = self._position_ref(env_data, motion_window["base_pos_w"], motion_window["base_quat_wxyz"])
        rotation_ref = self._rotation_ref(env_data, motion_window["base_quat_wxyz"])

        projected_gravity = get_gravity_orientation(root_quat)
        obs = np.concatenate(
            [
                joint_pos_ref,
                joint_vel_ref,
                position_ref,
                rotation_ref,
                projected_gravity,
                self._robot_root_ang_vel(env_data),
                np.asarray(env_data.dof_pos, dtype=np.float32) - self.default_dof_pos,
                np.asarray(env_data.dof_vel, dtype=np.float32),
                self.last_action.astype(np.float32),
            ],
            axis=0,
        ).astype(np.float32)

        extras = {
            "CALLBACK": ["[MOTION_DONE]"] if self.flag_motion_done else [],
            "reference_frame": self._frame_index(0),
            "reference_raw_frame": self._raw_frame(self.timestep)[0],
        }
        if obs.shape[0] != self.obs_mean.shape[0]:
            raise ValueError(
                f"Observation dim mismatch for {self.cfg_policy.policy_name}: "
                f"built {obs.shape[0]}, normalizer expects {self.obs_mean.shape[0]}"
            )
        return obs, extras

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        obs_norm = (obs.astype(np.float32) - self.obs_mean) / (self.obs_std + self.obs_eps)
        ort_inputs = {self.input_name: np.expand_dims(obs_norm, axis=0).astype(np.float32)}
        ort_outputs = self.session.run([self.output_name], ort_inputs)
        actions = np.asarray(ort_outputs[0]).squeeze().astype(np.float32)

        if actions.shape != (self.num_actions,):
            raise ValueError(f"Expected action shape {(self.num_actions,)}, got {actions.shape}")

        actions = (1 - self.action_beta) * self.last_action + self.action_beta * actions
        self.last_action = actions.copy()
        processed_actions = actions
        if self.action_clip is not None:
            processed_actions = np.clip(processed_actions, -self.action_clip, self.action_clip)
        return processed_actions * self.action_scales

    def get_init_dof_pos(self) -> np.ndarray:
        return self._sample_motion(self.cfg_policy.start_timestep)["joint_pos"].copy()

    def get_init_state(self) -> dict[str, np.ndarray]:
        sample = self._sample_motion(self.cfg_policy.start_timestep)
        root_lin_vel, root_ang_vel = self._estimate_root_vel(
            self.motion.base_pos_w,
            self.motion.base_quat_wxyz,
            self.motion.framerate,
        )
        raw_frame, _, _ = self._raw_frame(self.cfg_policy.start_timestep)
        return {
            "root_pos": sample["base_pos_w"].copy(),
            "root_quat_wxyz": sample["base_quat_wxyz"].copy(),
            "root_lin_vel": root_lin_vel[raw_frame].copy(),
            "root_ang_vel": root_ang_vel[raw_frame].copy(),
            "dof_pos": sample["joint_pos"].copy(),
            "dof_vel": sample["joint_vel"].copy(),
        }

    @classmethod
    def clear_reference_shadow(cls, visualizer: MujocoVisualizer):
        for marker_id in cls.REFERENCE_SHADOW_MARKER_IDS:
            visualizer.remove_marker(marker_id)

    def debug_viz(self, visualizer: MujocoVisualizer, env_data, ctrl_data, extras):
        del ctrl_data, extras
        frame_id = self._frame_index(0)
        root_pos, root_quat = self._reference_root_for_viz(env_data, frame_id)
        visualizer.draw_sphere(root_pos, radius=0.045, color=[0.0, 0.85, 1.0, 0.85], id=20200)
        visualizer.draw_arrow(root_pos, root_quat, [0.25, 0.0, 0.0], color=[0.0, 0.85, 1.0, 0.9], scale=1.0, id=20201)

        fk_info = env_data.fk_info
        if fk_info is None or "torso_link" not in fk_info:
            return
        torso = fk_info["torso_link"]
        base_pos = env_data.base_pos if env_data.base_pos is not None else np.zeros(3, dtype=np.float32)
        rel_pos_by_body = {}
        for body_name, body in fk_info.items():
            rel_body_pos_torso = quat_rotate_inverse_np(torso["quat"], body["pos"] - torso["pos"])
            rel_pos_by_body[body_name] = root_pos + sRot.from_quat(root_quat).apply(rel_body_pos_torso)
        if "pelvis" not in rel_pos_by_body:
            rel_pos_by_body["pelvis"] = base_pos

        for marker_offset, body_pos in enumerate(rel_pos_by_body.values()):
            if marker_offset >= 40:
                break
            visualizer.draw_sphere(body_pos, radius=0.025, color=[0.0, 0.85, 1.0, 0.65], id=20210 + marker_offset)

        for edge_id, (start, end) in enumerate(self.reference_shadow_edges):
            if start not in rel_pos_by_body or end not in rel_pos_by_body:
                continue
            visualizer.draw_capsule(
                rel_pos_by_body[start],
                rel_pos_by_body[end],
                radius=0.012,
                color=[0.0, 0.85, 1.0, 0.55],
                id=20270 + edge_id,
            )
