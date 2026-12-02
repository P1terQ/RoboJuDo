import logging

import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation as sRot

from robojudo.environment.utils.mujoco_viz import MujocoVisualizer
from robojudo.policy import Policy, policy_registry
from robojudo.policy.policy_cfgs import BeyondMimicPolicyCfg
from robojudo.tools.dof import DoFConfig
from robojudo.utils.progress import ProgressBar
from robojudo.utils.rotation import TransformAlignment
from robojudo.utils.util_func import calc_heading_quat_np, matrix_from_quat, subtract_frame_transforms

logger = logging.getLogger(__name__)


@policy_registry.register
class BeyondMimicPolicy(Policy):
    cfg_policy: BeyondMimicPolicyCfg
    REFERENCE_SHADOW_MARKER_IDS = range(20000, 20150)

    def __init__(self, cfg_policy: BeyondMimicPolicyCfg, device):
        # init onnx, override dof cfg if needed
        sess_options = ort.SessionOptions()

        device = "cpu"
        if device == "cpu":
            providers = ["CPUExecutionProvider"]
        elif device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif device == "tensorrt":
            # Jetson
            providers = [
                "TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ]
        else:
            raise ValueError(f"Unknown device: {device}")

        self.session = ort.InferenceSession(cfg_policy.policy_file, sess_options, providers=providers)

        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.motion_anchor_body_index = -1
        self.motion_body_names: list[str] = []
        self.reference_shadow_edges: list[tuple[int, int]] = []
        self.command_init_align: TransformAlignment | None = None
        self.reference_runtime_pos: np.ndarray | None = None
        self.reference_runtime_yaw: sRot | None = None

        cfg_policy_new = cfg_policy.model_copy()
        if cfg_policy_new.use_modelmeta_config:
            logger.info("[BeyondMimicPolicy] Using modelmeta as config ...")
            modelmeta = self.session.get_modelmeta()  # all str,
            modelmeta_dict = modelmeta.custom_metadata_map

            # dict_keys(['joint_names', 'run_path', 'command_names', 'joint_stiffness', 'joint_damping',
            # 'default_joint_pos', 'action_scale', 'observation_names', 'anchor_body_name', 'body_names'])
            def parse_floats(s):
                return [float(item) for item in s.split(",")]

            def parse_strings(s):
                return [item for item in s.split(",")]

            dof_config = DoFConfig(
                joint_names=parse_strings(modelmeta_dict["joint_names"]),
                default_pos=parse_floats(modelmeta_dict["default_joint_pos"]),
                stiffness=parse_floats(modelmeta_dict["joint_stiffness"]),
                damping=parse_floats(modelmeta_dict["joint_damping"]),
            )
            action_scales = parse_floats(modelmeta_dict["action_scale"])

            anchor_body_name = modelmeta_dict["anchor_body_name"]
            body_names = parse_strings(modelmeta_dict["body_names"])
            self.motion_anchor_body_index = body_names.index(anchor_body_name)
            self.motion_body_names = body_names
            self.reference_shadow_edges = self._build_reference_shadow_edges(body_names)

            # command_names = parse_strings(modelmeta_dict["command_names"])
            # observation_names = parse_strings(modelmeta_dict["observation_names"])

            cfg_policy_new.action_dof = dof_config
            cfg_policy_new.obs_dof = dof_config

            cfg_policy_new.action_scales = action_scales
        elif cfg_policy_new.use_motion_from_model:
            if cfg_policy_new.anchor_body_name is None:
                raise ValueError("anchor_body_name must be set when use_motion_from_model without model metadata")
            if not cfg_policy_new.body_names:
                raise ValueError("body_names must be set when use_motion_from_model without model metadata")
            self.motion_anchor_body_index = cfg_policy_new.body_names.index(cfg_policy_new.anchor_body_name)
            self.motion_body_names = cfg_policy_new.body_names
            self.reference_shadow_edges = self._build_reference_shadow_edges(cfg_policy_new.body_names)

        super().__init__(cfg_policy=cfg_policy_new, device=device)
        self.action_scales = np.asarray(self.cfg_policy.action_scales)
        self.without_state_estimator = self.cfg_policy.without_state_estimator
        self.override_robot_anchor_pos = self.cfg_policy.override_robot_anchor_pos
        self.use_motion_from_model = self.cfg_policy.use_motion_from_model

        self.max_timestep = self.cfg_policy.max_timestep
        self.command = None
        self.reset()

        if self.use_motion_from_model:
            assert self.motion_anchor_body_index >= 0, "motion_anchor_body_index not set"
            assert self.command is not None, "command not initialized"
            command_init = self.command.copy()

            # motion init2anchor alignment
            anchor_pos_w_init = command_init["body_pos_w"][self.motion_anchor_body_index, :]
            anchor_quat_w_init = command_init["body_quat_w"][self.motion_anchor_body_index, :][[1, 2, 3, 0]]

            self.command_init_align = TransformAlignment(
                quat=anchor_quat_w_init, pos=anchor_pos_w_init, yaw_only=True, xy_only=False
            )

    @staticmethod
    def _build_reference_shadow_edges(body_names: list[str]) -> list[tuple[int, int]]:
        body_index = {name: idx for idx, name in enumerate(body_names)}
        body_edges = [
            ("pelvis", "left_hip_roll_link"),
            ("left_hip_roll_link", "left_knee_link"),
            ("left_knee_link", "left_ankle_roll_link"),
            ("left_knee_link", "left_ankle_pitch_link"),
            ("pelvis", "right_hip_roll_link"),
            ("right_hip_roll_link", "right_knee_link"),
            ("right_knee_link", "right_ankle_roll_link"),
            ("right_knee_link", "right_ankle_pitch_link"),
            ("pelvis", "torso_link"),
            ("torso_link", "left_shoulder_roll_link"),
            ("left_shoulder_roll_link", "left_elbow_link"),
            ("left_elbow_link", "left_wrist_yaw_link"),
            ("torso_link", "right_shoulder_roll_link"),
            ("right_shoulder_roll_link", "right_elbow_link"),
            ("right_elbow_link", "right_wrist_yaw_link"),
        ]
        return [(body_index[a], body_index[b]) for a, b in body_edges if a in body_index and b in body_index]

    def _prepare_policy(self):
        obs_shape = self.session.get_inputs()[0].shape  # e.g. [1, 154]
        obs = np.zeros(obs_shape[1], dtype=np.float32)
        self.get_action(obs)

    def reset(self):
        self.timestep: float = self.cfg_policy.start_timestep
        self.reference_runtime_pos = None
        self.reference_runtime_yaw = None
        if self.use_motion_from_model:
            self.pbar = ProgressBar(f"Beyondmimic {self.cfg_policy.policy_name}", self.max_timestep)
        else:
            self.pbar = None
        self.play_speed: float = 1.0
        self.flag_motion_done = False
        self._prepare_policy()

    def reset_alignment(self):
        self.reference_runtime_pos = None
        self.reference_runtime_yaw = None

    def post_step_callback(self, commands: list[str] | None = None):
        self.timestep += 1 * self.play_speed
        if self.pbar:
            self.pbar.set(self.timestep)

        if 0 < self.max_timestep <= self.timestep:
            self.play_speed = 0.0
            self.flag_motion_done = True

        for command in commands or []:
            match command:
                case "[MOTION_RESET]":
                    self.reset()
                case "[MOTION_FADE_IN]":
                    self.reference_runtime_pos = None
                    self.reference_runtime_yaw = None
                    self.play_speed = 1.0
                case "[MOTION_FADE_OUT]":
                    self.play_speed = 0.0

    def _ensure_reference_runtime_alignment(self, env_data):
        if self.reference_runtime_pos is not None and self.reference_runtime_yaw is not None:
            return

        robot_anchor_pos = env_data.torso_pos if env_data.torso_pos is not None else env_data.base_pos
        robot_anchor_quat = env_data.torso_quat if env_data.torso_quat is not None else env_data.base_quat
        if robot_anchor_pos is None or robot_anchor_quat is None:
            return

        self.reference_runtime_pos = np.asarray(robot_anchor_pos, dtype=float).copy()
        self.reference_runtime_yaw = sRot.from_quat(calc_heading_quat_np(np.asarray(robot_anchor_quat, dtype=float)))

    def _align_reference_transform(self, quat_xyzw: np.ndarray, pos: np.ndarray):
        if self.command_init_align is not None:
            quat_xyzw, pos = self.command_init_align.align_transform(quat_xyzw, pos)
        if self.reference_runtime_pos is not None and self.reference_runtime_yaw is not None:
            pos = self.reference_runtime_pos + self.reference_runtime_yaw.apply(pos)
            quat_xyzw = (self.reference_runtime_yaw * sRot.from_quat(quat_xyzw)).as_quat()
        return quat_xyzw, pos

    def _align_reference_positions(self, pos: np.ndarray):
        if self.command_init_align is not None:
            pos = self.command_init_align.align_pos(pos)
        if self.reference_runtime_pos is not None and self.reference_runtime_yaw is not None:
            pos = self.reference_runtime_pos + self.reference_runtime_yaw.apply(pos)
        return pos

    def _get_command(self, env_data, ctrl_data):
        if not self.use_motion_from_model:
            assert "BeyondMimicCtrl" in ctrl_data, "BeyondMimicCtrl not found in ctrl_data"
            command = ctrl_data.get("BeyondMimicCtrl")
            self.command = command
            # print(command.time_steps[0])
            return (
                command.command,
                command.robot_anchor_pos_w,
                command.robot_anchor_quat_w,
                command.anchor_pos_w,
                command.anchor_quat_w,
                command.get("hand_pose", None),
            )
        else:
            assert self.command is not None, "command not initialized"
            self._ensure_reference_runtime_alignment(env_data)
            # print(self.command["time_step"])
            command = np.concatenate([self.command["joint_pos"], self.command["joint_vel"]], axis=-1)

            anchor_pos_w = self.command["body_pos_w"][self.motion_anchor_body_index, :]
            anchor_quat_w = self.command["body_quat_w"][self.motion_anchor_body_index, :][[1, 2, 3, 0]]

            anchor_quat_w, anchor_pos_w = self._align_reference_transform(anchor_quat_w, anchor_pos_w)

            if self.override_robot_anchor_pos:  # OVERRIDE
                robot_anchor_pos_w = anchor_pos_w.copy()
            else:
                base_pos = env_data.torso_pos
                robot_anchor_pos_w = base_pos

            robot_anchor_quat_w = env_data.torso_quat

            return command, robot_anchor_pos_w, robot_anchor_quat_w, anchor_pos_w, anchor_quat_w, None

    def get_observation(self, env_data, ctrl_data):
        dof_pos = env_data.dof_pos
        dof_vel = env_data.dof_vel
        ang_vel = env_data.base_ang_vel
        lin_vel = env_data.base_lin_vel

        command, robot_anchor_pos_w, robot_anchor_quat_w, anchor_pos_w, anchor_quat_w, hand_pose = self._get_command(
            env_data, ctrl_data
        )

        pos, ori = subtract_frame_transforms(
            robot_anchor_pos_w,
            robot_anchor_quat_w,
            anchor_pos_w,
            anchor_quat_w,
        )
        mat = matrix_from_quat(ori)

        obs_command = command
        obs_motion_anchor_pos_b = pos
        obs_motion_anchor_ori_b = mat[:, :2].flatten()

        obs_base_lin_vel = lin_vel
        obs_base_ang_vel = ang_vel
        obs_joint_pos_rel = dof_pos - self.default_dof_pos
        obs_joint_vel_rel = dof_vel
        obs_last_action = self.last_action

        obs_prop = np.concatenate(
            [
                obs_command,
                obs_motion_anchor_pos_b if not self.without_state_estimator else [],
                obs_motion_anchor_ori_b,
                obs_base_lin_vel if not self.without_state_estimator else [],
                obs_base_ang_vel,
                obs_joint_pos_rel,
                obs_joint_vel_rel,
                obs_last_action,
            ]
        )

        obs = obs_prop
        extras = {
            "pos": pos,
            "ori": ori,
            "robot_anchor_pos_w": robot_anchor_pos_w,
            "robot_anchor_quat_w": robot_anchor_quat_w,
            "anchor_pos_w": anchor_pos_w,
            "anchor_quat_w": anchor_quat_w,
            "command": command,
            "hand_pose": hand_pose,
            "CALLBACK": ["[MOTION_DONE]"] if self.flag_motion_done else [],
        }
        return obs, extras

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        ort_inputs = {
            "obs": np.expand_dims(obs, axis=0).astype(np.float32),
            "time_step": np.expand_dims(np.array([int(self.timestep)]), axis=0).astype(np.float32),
        }

        ort_outputs = self.session.run(
            [
                "actions",
                "joint_pos",
                "joint_vel",
                "body_pos_w",
                "body_quat_w",
            ],
            ort_inputs,
        )
        actions: np.ndarray = np.asarray(ort_outputs[0]).squeeze()

        actions = (1 - self.action_beta) * self.last_action + self.action_beta * actions
        self.last_action = actions.copy()

        scaled_actions = actions * self.action_scales

        if self.use_motion_from_model:
            self.command = {
                "time_step": self.timestep,
                "joint_pos": np.asarray(ort_outputs[1]).squeeze(),
                "joint_vel": np.asarray(ort_outputs[2]).squeeze(),
                "body_pos_w": np.asarray(ort_outputs[3]).squeeze(),
                "body_quat_w": np.asarray(ort_outputs[4]).squeeze(),  # as [w, x, y, z]
            }
        return scaled_actions

    def get_init_dof_pos(self) -> np.ndarray:
        """
        Return first frame of the reference motion.
        """
        if self.command is not None:
            joint_pos = self.command["joint_pos"]
            return joint_pos.copy()
        else:
            return self.default_dof_pos.copy()

    def _reference_shadow_body_pos(self) -> np.ndarray | None:
        if not self.use_motion_from_model or self.command is None:
            return None
        body_pos_w = self.command.get("body_pos_w")
        if body_pos_w is None:
            return None
        body_pos_w = np.asarray(body_pos_w, dtype=float)
        if body_pos_w.ndim != 2 or body_pos_w.shape[1] != 3:
            return None
        return self._align_reference_positions(body_pos_w)

    def _draw_reference_shadow(self, visualizer: MujocoVisualizer):
        body_pos_w = self._reference_shadow_body_pos()
        if body_pos_w is None:
            return

        sphere_color = [1.0, 0.05, 0.0, 0.85]
        link_color = [1.0, 0.8, 0.0, 0.70]
        for body_id, body_pos in enumerate(body_pos_w):
            visualizer.draw_sphere(body_pos, radius=0.035, color=sphere_color, id=20000 + body_id)
        for edge_id, (start, end) in enumerate(self.reference_shadow_edges):
            if start >= body_pos_w.shape[0] or end >= body_pos_w.shape[0]:
                continue
            visualizer.draw_capsule(
                body_pos_w[start],
                body_pos_w[end],
                radius=0.018,
                color=link_color,
                id=20100 + edge_id,
            )

    @classmethod
    def clear_reference_shadow(cls, visualizer: MujocoVisualizer):
        for marker_id in cls.REFERENCE_SHADOW_MARKER_IDS:
            visualizer.remove_marker(marker_id)

    def debug_viz(self, visualizer: MujocoVisualizer, env_data, ctrl_data, extras):
        self._draw_reference_shadow(visualizer)

        robot_anchor_pos_w = extras["robot_anchor_pos_w"]
        robot_anchor_quat_w = extras["robot_anchor_quat_w"]
        anchor_pos_w = extras["anchor_pos_w"]
        anchor_quat_w = extras["anchor_quat_w"]

        pos = extras["pos"]
        # ori = extras["ori"]

        visualizer.draw_arrow(anchor_pos_w, anchor_quat_w, [0.2, 0, 0], color=[1, 0, 0, 1], scale=2, id=0)
        visualizer.draw_arrow(
            robot_anchor_pos_w,
            robot_anchor_quat_w,
            [0.2, 0, 0],
            color=[0, 1, 0, 1],
            scale=2,
            id=1,
        )
        visualizer.draw_arrow(robot_anchor_pos_w, robot_anchor_quat_w, pos, color=[0, 1, 1, 1], scale=2, id=2)

        torso_pos = env_data["torso_pos"]
        torso_quat = env_data["torso_quat"]

        visualizer.draw_arrow(torso_pos, torso_quat, [0.2, 0, 0], color=[1, 1, 0, 1], scale=2, id=3)
