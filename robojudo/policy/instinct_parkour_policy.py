import json
import logging
import os
from collections import deque

import numpy as np
import onnxruntime as ort

from robojudo.policy import Policy, policy_registry
from robojudo.policy.policy_cfgs import PolicyCfg
from robojudo.utils.util_func import get_gravity_orientation, quat_rotate_inverse_np

logger = logging.getLogger(__name__)


@policy_registry.register
class InstinctParkourPolicy(Policy):
    """Run InstinctMJ parkour AMP actor + depth encoder exports inside RoboJuDo.

    Two export layouts are supported:
    1. RoboJuDo's fixed-batch export normalizes the full observation with
       policy_normalizer.npz before depth encoding.
    2. The official instinct_onboard export feeds raw/scaled proprioception and
       normalized depth directly into the exported ONNX files.
    """

    cfg_policy: PolicyCfg

    def __init__(self, cfg_policy: PolicyCfg, device):
        self.use_policy_normalizer = bool(getattr(cfg_policy, "use_policy_normalizer", True))
        required_paths = ["policy_file", "depth_encoder_file"]
        if self.use_policy_normalizer:
            required_paths.append("normalizer_file")

        for path_name in required_paths:
            path = getattr(cfg_policy, path_name)
            if path is None:
                raise FileNotFoundError(f"{path_name} is required for this parkour policy config")
            if not os.path.isfile(path):
                raise FileNotFoundError(f"{path_name} not found at {path}")

        providers = self._get_onnx_providers(device)
        sess_options = ort.SessionOptions()
        self.actor = ort.InferenceSession(cfg_policy.policy_file, sess_options, providers=providers)
        self.depth_encoder = ort.InferenceSession(cfg_policy.depth_encoder_file, sess_options, providers=providers)
        self.actor_input_name = self.actor.get_inputs()[0].name
        self.actor_output_name = self.actor.get_outputs()[0].name
        self.depth_input_name = self.depth_encoder.get_inputs()[0].name
        self.depth_output_name = self.depth_encoder.get_outputs()[0].name
        self.actor_fixed_batch = self._fixed_batch(self.actor)
        self.depth_fixed_batch = self._fixed_batch(self.depth_encoder)

        self.obs_mean = None
        self.obs_std = None
        self.obs_eps = 0.0
        if self.use_policy_normalizer:
            normalizer = np.load(cfg_policy.normalizer_file, allow_pickle=True)
            self.obs_mean = np.asarray(normalizer["mean"], dtype=np.float32).reshape(-1)
            self.obs_std = np.asarray(normalizer["std"], dtype=np.float32).reshape(-1)
            self.obs_eps = float(np.asarray(normalizer["eps"]).reshape(-1)[0])

        self.metadata = self._load_metadata(cfg_policy)
        super().__init__(cfg_policy=cfg_policy, device="cpu")

        self.action_scales = np.asarray(self.cfg_policy.action_scales, dtype=np.float32)
        if self.action_scales.shape != (self.num_actions,):
            raise ValueError(f"action_scales length must be {self.num_actions}, got {self.action_scales.shape}")

        self.proprio_dim = int(self.cfg_policy.history_length * self.cfg_policy.history_obs_size)
        self.depth_dim = int(self.cfg_policy.depth_frames * self.cfg_policy.depth_height * self.cfg_policy.depth_width)
        self.full_obs_dim = self.proprio_dim + self.depth_dim
        if self.use_policy_normalizer and self.full_obs_dim != self.obs_mean.shape[0]:
            raise ValueError(
                f"Parkour obs dim mismatch: built {self.full_obs_dim}, normalizer expects {self.obs_mean.shape[0]}"
            )
        self._check_onnx_shapes()
        self.proprio_component_names = (
            "base_ang_vel",
            "projected_gravity",
            "velocity_commands",
            "joint_pos",
            "joint_vel",
            "actions",
        )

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
    def _fixed_batch(session: ort.InferenceSession) -> int | None:
        batch = session.get_inputs()[0].shape[0]
        return batch if isinstance(batch, int) and batch > 0 else None

    def _check_onnx_shapes(self) -> None:
        actor_shape = self.actor.get_inputs()[0].shape
        depth_output_shape = self.depth_encoder.get_outputs()[0].shape
        actor_input_dim = actor_shape[1] if len(actor_shape) == 2 and isinstance(actor_shape[1], int) else None
        depth_latent_dim = (
            depth_output_shape[1] if len(depth_output_shape) == 2 and isinstance(depth_output_shape[1], int) else None
        )
        if actor_input_dim is None or depth_latent_dim is None:
            return

        expected_actor_input_dim = self.proprio_dim + depth_latent_dim
        if actor_input_dim != expected_actor_input_dim:
            raise ValueError(
                "Parkour ONNX dim mismatch: actor expects "
                f"{actor_input_dim}, but proprio {self.proprio_dim} + depth latent {depth_latent_dim} "
                f"= {expected_actor_input_dim}"
            )

    @staticmethod
    def _load_metadata(cfg_policy: PolicyCfg) -> dict:
        metadata_path = os.path.join(cfg_policy.policy_dir, "metadata.json")
        if not os.path.isfile(metadata_path):
            return {}
        with open(metadata_path, encoding="utf-8") as f:
            return json.load(f)

    def _run_onnx(
        self, session: ort.InferenceSession, input_name: str, output_name: str, value: np.ndarray
    ) -> np.ndarray:
        fixed_batch = self._fixed_batch(session)
        if fixed_batch is not None and value.shape[0] != fixed_batch:
            if value.shape[0] != 1:
                raise ValueError(f"Cannot pad non-single batch {value.shape[0]} to fixed ONNX batch {fixed_batch}")
            padded = np.repeat(value, fixed_batch, axis=0).astype(np.float32, copy=False)
            return session.run([output_name], {input_name: padded})[0][:1]
        return session.run([output_name], {input_name: value.astype(np.float32, copy=False)})[0]

    def reset(self):
        self.timestep = 0
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.history_bufs = {
            name: deque(maxlen=self.cfg_policy.history_length) for name in self.proprio_component_names
        }
        self.depth_history_buf = deque(maxlen=self.cfg_policy.depth_frames)
        self._history_initialized = False
        self._keyboard_active_keys: set[str] = set()

    def post_step_callback(self, commands: list[str] | None = None):
        self.timestep += 1

    def _map_deadband(self, value: float, deadband: float, pos_range: list[float], neg_range: list[float]) -> float:
        value = float(np.clip(value, -1.0, 1.0))
        if value > deadband:
            scaled = (value - deadband) / max(1.0 - deadband, 1e-6)
            return float(scaled * (pos_range[1] - pos_range[0]) + pos_range[0])
        if value < -deadband:
            scaled = (value + deadband) / max(1.0 - deadband, 1e-6)
            return float(scaled * (neg_range[1] - neg_range[0]) - neg_range[0])
        return 0.0

    @staticmethod
    def _normalize_key_name(name: str) -> str:
        return name.lower() if len(name) == 1 else name

    def _update_keyboard_keys(self, events) -> None:
        for event in events:
            if event.get("type") != "keyboard":
                continue
            key_name = self._normalize_key_name(event["name"])
            if event["pressed"]:
                self._keyboard_active_keys.add(key_name)
            else:
                self._keyboard_active_keys.discard(key_name)

    def _keyboard_axes(self, events) -> tuple[float, float, float]:
        self._update_keyboard_keys(events)
        ly = float("w" in self._keyboard_active_keys) - float("s" in self._keyboard_active_keys)
        lx = float("a" in self._keyboard_active_keys) - float("d" in self._keyboard_active_keys)
        rx = float("q" in self._keyboard_active_keys) - float("e" in self._keyboard_active_keys)
        return ly, lx, rx

    def _commands_from_axes(self, ly: float, lx: float, rx: float) -> np.ndarray:
        vx = self._map_deadband(
            ly,
            self.cfg_policy.lin_vel_deadband,
            self.cfg_policy.cmd_px_range,
            self.cfg_policy.cmd_nx_range,
        )
        vy = self._map_deadband(
            -lx,
            self.cfg_policy.lin_vel_deadband,
            self.cfg_policy.cmd_py_range,
            self.cfg_policy.cmd_ny_range,
        )
        yaw = self._map_deadband(
            -rx,
            self.cfg_policy.ang_vel_deadband,
            self.cfg_policy.cmd_pyaw_range,
            self.cfg_policy.cmd_nyaw_range,
        )
        return np.asarray([vx, vy, yaw], dtype=np.float32)

    def _get_commands(self, ctrl_data) -> np.ndarray:
        if "parkour_command_override" in ctrl_data:
            return np.asarray(ctrl_data["parkour_command_override"], dtype=np.float32)
        if "loco_command_override" in ctrl_data:
            return np.asarray(ctrl_data["loco_command_override"], dtype=np.float32)

        if "UnitreeCtrl" in ctrl_data:
            axes = ctrl_data["UnitreeCtrl"]["axes"]
            return self._commands_from_axes(float(axes["LeftY"]), float(axes["LeftX"]), float(axes["RightX"]))
        # Poll keyboard events even with a connected, centered gamepad.
        if "KeyboardCtrl" in ctrl_data:
            keyboard_axes = self._keyboard_axes(ctrl_data["KeyboardCtrl"]["keyboard_event"])
            if any(abs(axis) > 1e-6 for axis in keyboard_axes):
                return self._commands_from_axes(*keyboard_axes)
        if "JoystickCtrl" in ctrl_data:
            axes = ctrl_data["JoystickCtrl"]["axes"]
            ranges = self.cfg_policy.joystick_command_ranges
            if ranges is not None:
                values = (float(axes["LeftY"]), -float(axes["LeftX"]), -float(axes["RightX"]))
                return np.asarray(
                    [
                        self._map_deadband(value, self.cfg_policy.joystick_deadband, [0.0, high], [0.0, -low])
                        for value, (low, high) in zip(values, ranges, strict=True)
                    ],
                    dtype=np.float32,
                )
            return self._commands_from_axes(float(axes["LeftY"]), float(axes["LeftX"]), float(axes["RightX"]))

        return np.asarray(self.cfg_policy.default_command, dtype=np.float32)

    def _update_history(self, components: dict[str, np.ndarray]) -> np.ndarray:
        if not self._history_initialized:
            for name in self.proprio_component_names:
                self.history_bufs[name].clear()
                value = components[name]
                for _ in range(self.cfg_policy.history_length):
                    self.history_bufs[name].append(value.copy())
            self._history_initialized = True
        else:
            for name in self.proprio_component_names:
                self.history_bufs[name].append(components[name].copy())

        # Match mjlab ObservationManager: each observation term has its own
        # history buffer and is flattened oldest-to-newest before terms are concatenated.
        return np.concatenate(
            [np.concatenate(list(self.history_bufs[name]), axis=0) for name in self.proprio_component_names],
            axis=0,
        ).astype(np.float32)

    def _preprocess_depth_image(self, depth_image: np.ndarray) -> np.ndarray:
        depth = np.asarray(depth_image, dtype=np.float32)
        if depth.ndim == 3:
            depth = depth[-1]
        if depth.shape != (self.cfg_policy.depth_input_height, self.cfg_policy.depth_input_width):
            depth = self._resize_depth_nearest(
                depth,
                self.cfg_policy.depth_input_height,
                self.cfg_policy.depth_input_width,
            )

        top, bottom, left, right = self.cfg_policy.depth_crop_region
        h, w = depth.shape
        depth = depth[top : h - bottom if bottom > 0 else h, left : w - right if right > 0 else w]
        if depth.shape != (self.cfg_policy.depth_height, self.cfg_policy.depth_width):
            raise ValueError(
                f"Processed depth image shape {depth.shape} does not match "
                f"{(self.cfg_policy.depth_height, self.cfg_policy.depth_width)}"
            )

        depth_min, depth_max = self.cfg_policy.depth_range
        out_min, out_max = self.cfg_policy.depth_output_range
        depth = np.clip(depth, depth_min, depth_max)
        depth = (depth - depth_min) / max(depth_max - depth_min, 1e-6)
        return (depth * (out_max - out_min) + out_min).astype(np.float32)

    @staticmethod
    def _resize_depth_nearest(depth: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        src_h, src_w = depth.shape
        row_idx = np.floor((np.arange(target_h, dtype=np.float32) + 0.5) * src_h / target_h).astype(np.int64)
        col_idx = np.floor((np.arange(target_w, dtype=np.float32) + 0.5) * src_w / target_w).astype(np.int64)
        row_idx = np.clip(row_idx, 0, src_h - 1)
        col_idx = np.clip(col_idx, 0, src_w - 1)
        return depth[row_idx[:, None], col_idx[None, :]].astype(np.float32)

    def _constant_depth_frame(self) -> np.ndarray:
        return np.full(
            (self.cfg_policy.depth_height, self.cfg_policy.depth_width),
            float(self.cfg_policy.constant_depth_value),
            dtype=np.float32,
        )

    def _iter_depth_sources(self, env_data, ctrl_data):
        for source in (ctrl_data, env_data):
            if source is None:
                continue
            yield source
            if hasattr(source, "values"):
                for value in source.values():
                    if hasattr(value, "keys"):
                        yield value

    def _depth_from_sources(self, env_data, ctrl_data) -> tuple[np.ndarray, str]:
        for source in self._iter_depth_sources(env_data, ctrl_data):
            if "depth_history" in source:
                depth = np.asarray(source["depth_history"], dtype=np.float32)
                if depth.shape == (
                    self.cfg_policy.depth_frames,
                    self.cfg_policy.depth_height,
                    self.cfg_policy.depth_width,
                ):
                    return depth.reshape(-1), "depth_history"
            if "depth_image" in source:
                frame = self._preprocess_depth_image(source["depth_image"])
                self.depth_history_buf.append(frame)
                source_name = "depth_image"
                break
        else:
            self.depth_history_buf.append(self._constant_depth_frame())
            source_name = "constant"

        while len(self.depth_history_buf) < self.cfg_policy.depth_frames:
            self.depth_history_buf.append(self.depth_history_buf[-1].copy())
        return np.stack(list(self.depth_history_buf), axis=0).reshape(-1).astype(np.float32), source_name

    def _root_quat_for_obs(self, env_data) -> np.ndarray:
        if self.cfg_policy.use_torso_frame and env_data.torso_quat is not None:
            return np.asarray(env_data.torso_quat, dtype=np.float32)
        return np.asarray(env_data.base_quat, dtype=np.float32)

    def _root_ang_vel_for_obs(self, env_data) -> np.ndarray:
        if self.cfg_policy.use_torso_frame and env_data.torso_ang_vel is not None:
            torso_ang_vel = np.asarray(env_data.torso_ang_vel, dtype=np.float32)
            if env_data.torso_quat is not None:
                return quat_rotate_inverse_np(np.asarray(env_data.torso_quat, dtype=np.float32), torso_ang_vel)
            return torso_ang_vel
        return np.asarray(env_data.base_ang_vel, dtype=np.float32)

    def get_observation(self, env_data, ctrl_data):
        commands = self._get_commands(ctrl_data)
        if getattr(self.cfg_policy, "debug_command_mapping", False):
            should_log = (
                self._last_debug_command is None
                or not np.allclose(self._last_debug_command, commands, atol=1e-4, rtol=0.0)
                or (self.timestep % getattr(self.cfg_policy, "debug_command_interval", 25) == 0)
            )
            if should_log:
                logger.info(
                    "[CMD_VEL] t=%s vx=%.4f vy=%.4f wz=%.4f",
                    self.timestep,
                    float(commands[0]),
                    float(commands[1]),
                    float(commands[2]),
                )
                self._last_debug_command = commands.copy()
        root_quat = self._root_quat_for_obs(env_data)
        root_ang_vel = self._root_ang_vel_for_obs(env_data)
        gravity_orientation = env_data.get("projected_gravity")
        if gravity_orientation is None:
            gravity_orientation = get_gravity_orientation(root_quat)
        components = {
            "base_ang_vel": root_ang_vel * 0.25,
            "projected_gravity": gravity_orientation.astype(np.float32),
            "velocity_commands": commands,
            "joint_pos": np.asarray(env_data.dof_pos, dtype=np.float32) - self.default_dof_pos,
            "joint_vel": np.asarray(env_data.dof_vel, dtype=np.float32) * 0.05,
            "actions": self.last_action.astype(np.float32),
        }
        proprio = self._update_history(components)
        depth, depth_source = self._depth_from_sources(env_data, ctrl_data)
        obs = np.concatenate([proprio, depth], axis=0).astype(np.float32)
        if obs.shape[0] != self.full_obs_dim:
            raise ValueError(f"Parkour obs dim mismatch: built {obs.shape[0]}, expected {self.full_obs_dim}")
        return obs, {"commands": commands, "depth_source": depth_source}

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        obs_model = obs.astype(np.float32)
        if self.use_policy_normalizer:
            obs_model = (obs_model - self.obs_mean) / (self.obs_std + self.obs_eps)

        proprio = obs_model[: self.proprio_dim][None, :]
        depth = obs_model[self.proprio_dim :].reshape(
            1,
            self.cfg_policy.depth_frames,
            self.cfg_policy.depth_height,
            self.cfg_policy.depth_width,
        )

        depth_latent = self._run_onnx(self.depth_encoder, self.depth_input_name, self.depth_output_name, depth)
        actor_input = np.concatenate([proprio, depth_latent], axis=1).astype(np.float32)
        actor_output = self._run_onnx(self.actor, self.actor_input_name, self.actor_output_name, actor_input)
        actions = np.asarray(actor_output).reshape(-1).astype(np.float32)
        if actions.shape != (self.num_actions,):
            raise ValueError(f"Expected action shape {(self.num_actions,)}, got {actions.shape}")

        actions = (1 - self.action_beta) * self.last_action + self.action_beta * actions
        self.last_action = actions.copy()
        processed_actions = actions
        if self.action_clip is not None:
            processed_actions = np.clip(processed_actions, -self.action_clip, self.action_clip)
        return processed_actions * self.action_scales

    def get_init_dof_pos(self) -> np.ndarray:
        return self.default_pos.copy()

    def get_init_state(self) -> dict[str, np.ndarray]:
        return {
            "root_pos": np.asarray(self.cfg_policy.init_root_pos, dtype=np.float32).copy(),
            "root_quat_wxyz": np.asarray(self.cfg_policy.init_root_quat_wxyz, dtype=np.float32).copy(),
            "root_lin_vel": np.zeros(3, dtype=np.float32),
            "root_ang_vel": np.zeros(3, dtype=np.float32),
            "dof_pos": self.default_pos.copy(),
            "dof_vel": np.zeros(self.num_actions, dtype=np.float32),
        }

    def debug_viz(self, visualizer, env_data, ctrl_data, extras):
        base_pos = env_data.get("base_pos")
        if base_pos is None:
            return
        commands = extras.get("commands")
        if commands is None:
            return
        base_quat = env_data["base_quat"]
        visualizer.draw_arrow(
            base_pos, base_quat, [commands[0], 0, 0], color=[1, 0, 0, 1], scale=2, horizontal_only=True, id=4010
        )
        visualizer.draw_arrow(
            base_pos, base_quat, [0, commands[1], 0], color=[0, 1, 0, 1], scale=2, horizontal_only=True, id=4011
        )
        visualizer.draw_arrow(
            base_pos + np.array([0.0, 0.0, 0.6]),
            base_quat,
            [0, commands[2], 0],
            color=[1, 1, 1, 1],
            scale=2,
            horizontal_only=True,
            id=4012,
        )
