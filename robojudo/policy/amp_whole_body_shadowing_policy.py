import logging
import os

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation as sRot

from robojudo.environment.utils.mujoco_viz import MujocoVisualizer
from robojudo.policy import Policy, policy_registry
from robojudo.policy.policy_cfgs import PolicyCfg
from robojudo.tools.dof import DoFConfig
from robojudo.utils.util_func import get_gravity_orientation, quat_rotate_inverse_np

logger = logging.getLogger(__name__)


def _parse_floats(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item]


def _parse_strings(value: str) -> list[str]:
    return [item for item in value.split(",") if item]


def _quat_wxyz_to_xyzw(quat: np.ndarray) -> np.ndarray:
    return np.asarray(quat, dtype=np.float32)[..., [1, 2, 3, 0]]


def _quat_xyzw_to_wxyz(quat: np.ndarray) -> np.ndarray:
    return np.asarray(quat, dtype=np.float32)[..., [3, 0, 1, 2]]


def _quat_inv_xyzw(quat: np.ndarray) -> np.ndarray:
    return sRot.from_quat(quat).inv().as_quat().astype(np.float32)


def _quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    return (sRot.from_quat(q1) * sRot.from_quat(q2)).as_quat().astype(np.float32)


def _quat_to_tan_norm_wxyz(quat_wxyz: np.ndarray) -> np.ndarray:
    quat_xyzw = _quat_wxyz_to_xyzw(quat_wxyz)
    flat = quat_xyzw.reshape(-1, 4)
    rot = sRot.from_quat(flat)
    tan = rot.apply(np.tile(np.array([1.0, 0.0, 0.0]), (flat.shape[0], 1)))
    norm = rot.apply(np.tile(np.array([0.0, 0.0, 1.0]), (flat.shape[0], 1)))
    return np.concatenate([tan, norm], axis=-1).reshape(quat_wxyz.shape[:-1] + (6,)).astype(np.float32)


@policy_registry.register
class AmpWholeBodyShadowingPolicy(Policy):
    """Run AMP_mjlab whole-body shadowing ONNX exports inside RoboJuDo.

    The ONNX exported by AMP_mjlab bundles both the actor and the reference motion.
    It takes actor observations plus a scalar time_step and returns the action and
    the requested reference frame. RoboJuDo's PolicyWrapper adds default joint
    position after get_action(), so this policy returns action * action_scale.
    """

    cfg_policy: PolicyCfg
    REFERENCE_SHADOW_MARKER_IDS = range(20400, 20550)

    def __init__(self, cfg_policy: PolicyCfg, device):
        if not os.path.isfile(cfg_policy.policy_file):
            raise FileNotFoundError(f"Model file not found at {cfg_policy.policy_file}")

        providers = self._get_onnx_providers(device)
        self.session = ort.InferenceSession(cfg_policy.policy_file, ort.SessionOptions(), providers=providers)
        self.input_names = [item.name for item in self.session.get_inputs()]
        self.output_names = [item.name for item in self.session.get_outputs()]
        if "obs" not in self.input_names or "time_step" not in self.input_names:
            raise ValueError(f"{cfg_policy.policy_file} must expose inputs: obs, time_step")

        self.metadata = self.session.get_modelmeta().custom_metadata_map
        if "joint_names" not in self.metadata:
            raise ValueError(f"{cfg_policy.policy_file} does not contain joint metadata")

        cfg_policy = self._apply_metadata_config(cfg_policy)
        super().__init__(cfg_policy=cfg_policy, device="cpu")

        self.action_scales = np.asarray(self.cfg_policy.action_scales, dtype=np.float32)
        self.num_reference_frames = int(self.cfg_policy.num_reference_frames)
        self.motion_body_names = _parse_strings(self.metadata["body_names"])
        self.motion_anchor_body_name = self.metadata.get("anchor_body_name", "torso_link")
        self.motion_anchor_body_index = self.motion_body_names.index(self.motion_anchor_body_name)
        self.reference_shadow_edges = self._build_reference_shadow_edges(self.motion_body_names)
        self.motion_length = self._infer_motion_length()

        self.reference_runtime_pos: np.ndarray | None = None
        self.reference_runtime_yaw: sRot | None = None
        self._reference_cache_key: tuple[int, int] | None = None
        self._reference_cache: dict[str, np.ndarray] | None = None
        self._current_reference: dict[str, np.ndarray] | None = None
        self.reset()

    @staticmethod
    def _get_onnx_providers(device: str) -> list[str]:
        available = ort.get_available_providers()
        if device == "tensorrt" and "TensorrtExecutionProvider" in available:
            return ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        if str(device).startswith("cuda") and "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if str(device).startswith("cuda"):
            logger.warning("CUDAExecutionProvider is unavailable for onnxruntime; using CPUExecutionProvider.")
        return ["CPUExecutionProvider"]

    def _apply_metadata_config(self, cfg_policy: PolicyCfg) -> PolicyCfg:
        dof_config = DoFConfig(
            joint_names=_parse_strings(self.metadata["joint_names"]),
            default_pos=_parse_floats(self.metadata["default_joint_pos"]),
            stiffness=_parse_floats(self.metadata["joint_stiffness"]),
            damping=_parse_floats(self.metadata["joint_damping"]),
        )
        updates = {
            "obs_dof": dof_config,
            "action_dof": dof_config,
            "action_scales": _parse_floats(self.metadata["action_scale"]),
        }
        return cfg_policy.model_copy(update=updates)

    def _infer_motion_length(self) -> int:
        end = int(self.cfg_policy.max_timestep)
        if end > 0:
            return end

        low = 1
        high = 2
        first = self._reference_frame(0)["joint_pos"]
        while high < 1_000_000:
            sample = self._reference_frame(high)["joint_pos"]
            if np.allclose(sample, first):
                break
            prev = self._reference_frame(high - 1)["joint_pos"]
            if np.allclose(sample, prev):
                break
            low = high
            high *= 2
        else:
            return high

        while low + 1 < high:
            mid = (low + high) // 2
            sample = self._reference_frame(mid)["joint_pos"]
            next_sample = self._reference_frame(mid + 1)["joint_pos"]
            if np.allclose(sample, next_sample):
                high = mid
            else:
                low = mid
        return max(high, 1)

    @staticmethod
    def _build_reference_shadow_edges(body_names: list[str]) -> list[tuple[int, int]]:
        body_index = {name: idx for idx, name in enumerate(body_names)}
        body_edges = [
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
        return [(body_index[a], body_index[b]) for a, b in body_edges if a in body_index and b in body_index]

    def _zero_obs(self) -> np.ndarray:
        obs_dim = int(self.session.get_inputs()[0].shape[1])
        return np.zeros((1, obs_dim), dtype=np.float32)

    def _reference_frame(self, timestep: int) -> dict[str, np.ndarray]:
        time_step = np.array([[int(max(timestep, 0))]], dtype=np.float32)
        outputs = self.session.run(
            ["joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"],
            {"obs": self._zero_obs(), "time_step": time_step},
        )
        return {
            "joint_pos": np.asarray(outputs[0]).squeeze(axis=0).astype(np.float32),
            "joint_vel": np.asarray(outputs[1]).squeeze(axis=0).astype(np.float32),
            "body_pos_w": np.asarray(outputs[2]).squeeze(axis=0).astype(np.float32),
            "body_quat_w": np.asarray(outputs[3]).squeeze(axis=0).astype(np.float32),
            "body_lin_vel_w": np.asarray(outputs[4]).squeeze(axis=0).astype(np.float32),
            "body_ang_vel_w": np.asarray(outputs[5]).squeeze(axis=0).astype(np.float32),
        }

    def _reference_window(self) -> dict[str, np.ndarray]:
        key = (int(round(self.timestep)), self.num_reference_frames)
        if self._reference_cache_key == key and self._reference_cache is not None:
            return self._reference_cache

        frame_ids = [
            int(np.clip(key[0] + offset, 0, max(self.motion_length - 1, 0)))
            for offset in range(self.num_reference_frames)
        ]
        frames = [self._reference_frame(frame_id) for frame_id in frame_ids]
        window = {
            "frame_ids": np.asarray(frame_ids, dtype=np.int64),
            "joint_pos": np.stack([frame["joint_pos"] for frame in frames], axis=0),
            "joint_vel": np.stack([frame["joint_vel"] for frame in frames], axis=0),
            "body_pos_w": np.stack([frame["body_pos_w"] for frame in frames], axis=0),
            "body_quat_w": np.stack([frame["body_quat_w"] for frame in frames], axis=0),
            "body_lin_vel_w": np.stack([frame["body_lin_vel_w"] for frame in frames], axis=0),
            "body_ang_vel_w": np.stack([frame["body_ang_vel_w"] for frame in frames], axis=0),
        }
        self._reference_cache_key = key
        self._reference_cache = window
        self._current_reference = frames[0]
        return window

    def reset(self):
        self.timestep: float = self.cfg_policy.start_timestep
        self.flag_motion_done = False
        self.play_speed: float = 1.0
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.reference_runtime_pos = None
        self.reference_runtime_yaw = None
        self._reference_cache_key = None
        self._reference_cache = None
        self._current_reference = self._reference_frame(int(self.timestep))

    def reset_alignment(self):
        self.reference_runtime_pos = None
        self.reference_runtime_yaw = None
        self._reference_cache_key = None
        self._reference_cache = None

    def post_step_callback(self, commands: list[str] | None = None):
        self.timestep += 1 * self.play_speed
        if self.motion_length <= self.timestep:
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

    def _robot_anchor_quat(self, env_data) -> np.ndarray:
        if env_data.torso_quat is not None:
            return np.asarray(env_data.torso_quat, dtype=np.float32)
        return np.asarray(env_data.base_quat, dtype=np.float32)

    def _robot_anchor_pos(self, env_data) -> np.ndarray:
        if env_data.torso_pos is not None:
            return np.asarray(env_data.torso_pos, dtype=np.float32)
        if env_data.base_pos is not None:
            return np.asarray(env_data.base_pos, dtype=np.float32)
        return np.zeros(3, dtype=np.float32)

    @staticmethod
    def _yaw_rotation_xyzw(quat_xyzw: np.ndarray) -> sRot:
        yaw = sRot.from_quat(quat_xyzw).as_euler("xyz")[2]
        return sRot.from_euler("z", yaw)

    def _ensure_reference_runtime_alignment(self, env_data, window: dict[str, np.ndarray]) -> None:
        if self.reference_runtime_pos is not None and self.reference_runtime_yaw is not None:
            return

        robot_anchor_pos = self._robot_anchor_pos(env_data)
        robot_anchor_quat = self._robot_anchor_quat(env_data)
        ref_anchor_pos = window["body_pos_w"][0, self.motion_anchor_body_index]
        ref_anchor_quat = _quat_wxyz_to_xyzw(window["body_quat_w"][0, self.motion_anchor_body_index])

        robot_yaw = self._yaw_rotation_xyzw(robot_anchor_quat)
        ref_yaw = self._yaw_rotation_xyzw(ref_anchor_quat)
        self.reference_runtime_yaw = robot_yaw * ref_yaw.inv()
        self.reference_runtime_pos = robot_anchor_pos - self.reference_runtime_yaw.apply(ref_anchor_pos)

    def _align_reference_positions(self, positions: np.ndarray) -> np.ndarray:
        if self.reference_runtime_pos is None or self.reference_runtime_yaw is None:
            return positions.copy()
        flat = positions.reshape(-1, 3)
        aligned = self.reference_runtime_pos + self.reference_runtime_yaw.apply(flat)
        return aligned.reshape(positions.shape).astype(np.float32)

    def _align_reference_quat_wxyz(self, quat_wxyz: np.ndarray) -> np.ndarray:
        if self.reference_runtime_yaw is None:
            return quat_wxyz.copy()
        quat_xyzw = _quat_wxyz_to_xyzw(quat_wxyz)
        flat = quat_xyzw.reshape(-1, 4)
        aligned = self.reference_runtime_yaw * sRot.from_quat(flat)
        return _quat_xyzw_to_wxyz(aligned.as_quat().reshape(quat_xyzw.shape)).astype(np.float32)

    def _aligned_reference_window(self, window: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        aligned = dict(window)
        aligned["body_pos_w"] = self._align_reference_positions(window["body_pos_w"])
        aligned["body_quat_w"] = self._align_reference_quat_wxyz(window["body_quat_w"])
        return aligned

    def _position_ref(self, window: dict[str, np.ndarray]) -> np.ndarray:
        ref_pos = window["body_pos_w"][:, self.motion_anchor_body_index]
        ref_quat0_xyzw = _quat_wxyz_to_xyzw(window["body_quat_w"][0, self.motion_anchor_body_index])
        rel_pos = ref_pos - ref_pos[0]
        return quat_rotate_inverse_np(ref_quat0_xyzw, rel_pos).reshape(-1).astype(np.float32)

    def _rotation_ref(self, env_data, window: dict[str, np.ndarray]) -> np.ndarray:
        robot_quat_inv = _quat_inv_xyzw(self._robot_anchor_quat(env_data))
        ref_quat_xyzw = _quat_wxyz_to_xyzw(window["body_quat_w"][:, self.motion_anchor_body_index])
        relative_xyzw = np.asarray([_quat_mul_xyzw(robot_quat_inv, quat) for quat in ref_quat_xyzw], dtype=np.float32)
        return _quat_to_tan_norm_wxyz(_quat_xyzw_to_wxyz(relative_xyzw)).reshape(-1).astype(np.float32)

    def get_observation(self, env_data, ctrl_data):
        del ctrl_data
        raw_window = self._reference_window()
        self._ensure_reference_runtime_alignment(env_data, raw_window)
        window = self._aligned_reference_window(raw_window)
        joint_pos_ref = (window["joint_pos"] - self.default_dof_pos).reshape(-1).astype(np.float32)
        joint_vel_ref = window["joint_vel"].reshape(-1).astype(np.float32)
        position_ref = self._position_ref(window)
        rotation_ref = self._rotation_ref(env_data, window)

        base_quat = np.asarray(env_data.base_quat, dtype=np.float32)
        projected_gravity = get_gravity_orientation(base_quat).astype(np.float32)
        obs = np.concatenate(
            [
                joint_pos_ref,
                joint_vel_ref,
                position_ref,
                rotation_ref,
                projected_gravity,
                np.asarray(env_data.base_ang_vel, dtype=np.float32),
                np.asarray(env_data.dof_pos, dtype=np.float32) - self.default_dof_pos,
                np.asarray(env_data.dof_vel, dtype=np.float32),
                self.last_action.astype(np.float32),
            ],
            axis=0,
        ).astype(np.float32)

        expected_dim = int(self.session.get_inputs()[0].shape[1])
        if obs.shape[0] != expected_dim:
            raise ValueError(
                f"Observation dim mismatch for {self.cfg_policy.policy_name}: built {obs.shape[0]}, expected {expected_dim}"
            )
        extras = {
            "CALLBACK": ["[MOTION_DONE]"] if self.flag_motion_done else [],
            "reference_frame": int(window["frame_ids"][0]),
            "anchor_pos_w": window["body_pos_w"][0, self.motion_anchor_body_index],
            "anchor_quat_w": _quat_wxyz_to_xyzw(window["body_quat_w"][0, self.motion_anchor_body_index]),
            "robot_anchor_pos_w": self._robot_anchor_pos(env_data),
            "robot_anchor_quat_w": self._robot_anchor_quat(env_data),
        }
        return obs, extras

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        ort_inputs = {
            "obs": np.expand_dims(obs, axis=0).astype(np.float32),
            "time_step": np.array([[int(round(self.timestep))]], dtype=np.float32),
        }
        outputs = self.session.run(
            ["actions", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"],
            ort_inputs,
        )
        actions = np.asarray(outputs[0]).squeeze(axis=0).astype(np.float32)
        if actions.shape != (self.num_actions,):
            raise ValueError(f"Expected action shape {(self.num_actions,)}, got {actions.shape}")

        self._current_reference = {
            "joint_pos": np.asarray(outputs[1]).squeeze(axis=0).astype(np.float32),
            "joint_vel": np.asarray(outputs[2]).squeeze(axis=0).astype(np.float32),
            "body_pos_w": np.asarray(outputs[3]).squeeze(axis=0).astype(np.float32),
            "body_quat_w": np.asarray(outputs[4]).squeeze(axis=0).astype(np.float32),
            "body_lin_vel_w": np.asarray(outputs[5]).squeeze(axis=0).astype(np.float32),
            "body_ang_vel_w": np.asarray(outputs[6]).squeeze(axis=0).astype(np.float32),
        }

        actions = (1 - self.action_beta) * self.last_action + self.action_beta * actions
        self.last_action = actions.copy()
        processed_actions = actions
        if self.action_clip is not None:
            processed_actions = np.clip(processed_actions, -self.action_clip, self.action_clip)
        return processed_actions * self.action_scales

    def get_init_dof_pos(self) -> np.ndarray:
        return self._reference_frame(int(self.cfg_policy.start_timestep))["joint_pos"].copy()

    def get_init_state(self) -> dict[str, np.ndarray]:
        frame = self._reference_frame(int(self.cfg_policy.start_timestep))
        pelvis_idx = self.motion_body_names.index("pelvis") if "pelvis" in self.motion_body_names else 0
        return {
            "root_pos": frame["body_pos_w"][pelvis_idx].copy(),
            "root_quat_wxyz": frame["body_quat_w"][pelvis_idx].copy(),
            "root_lin_vel": frame["body_lin_vel_w"][pelvis_idx].copy(),
            "root_ang_vel": frame["body_ang_vel_w"][pelvis_idx].copy(),
            "dof_pos": frame["joint_pos"].copy(),
            "dof_vel": frame["joint_vel"].copy(),
        }

    def _reference_shadow_body_pos(self) -> np.ndarray | None:
        if self._current_reference is None:
            return None
        body_pos_w = np.asarray(self._current_reference["body_pos_w"], dtype=np.float32)
        if body_pos_w.ndim != 2 or body_pos_w.shape[1] != 3:
            return None
        return self._align_reference_positions(body_pos_w)

    def _draw_reference_shadow(self, visualizer: MujocoVisualizer):
        body_pos_w = self._reference_shadow_body_pos()
        if body_pos_w is None:
            return

        sphere_color = [1.0, 0.25, 0.0, 0.85]
        link_color = [1.0, 0.85, 0.0, 0.70]
        for body_id, body_pos in enumerate(body_pos_w):
            visualizer.draw_sphere(body_pos, radius=0.035, color=sphere_color, id=20400 + body_id)
        for edge_id, (start, end) in enumerate(self.reference_shadow_edges):
            if start >= body_pos_w.shape[0] or end >= body_pos_w.shape[0]:
                continue
            visualizer.draw_capsule(
                body_pos_w[start],
                body_pos_w[end],
                radius=0.018,
                color=link_color,
                id=20500 + edge_id,
            )

    @classmethod
    def clear_reference_shadow(cls, visualizer: MujocoVisualizer):
        for marker_id in cls.REFERENCE_SHADOW_MARKER_IDS:
            visualizer.remove_marker(marker_id)

    def debug_viz(self, visualizer: MujocoVisualizer, env_data, ctrl_data, extras):
        del env_data, ctrl_data, extras
        self._draw_reference_shadow(visualizer)
