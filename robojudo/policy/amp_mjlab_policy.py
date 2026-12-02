import logging
import os
from collections import deque

import numpy as np
import onnxruntime as ort

from robojudo.environment.utils.mujoco_viz import MujocoVisualizer
from robojudo.policy import Policy, policy_registry
from robojudo.policy.policy_cfgs import AmpMjlabPolicyCfg
from robojudo.utils.util_func import command_remap, get_gravity_orientation

logger = logging.getLogger(__name__)


@policy_registry.register
class AmpMjlabPolicy(Policy):
    """AMP locomotion policy exported from AMP_mjlab/mjlab."""

    cfg_policy: AmpMjlabPolicyCfg

    def __init__(self, cfg_policy: AmpMjlabPolicyCfg, device):
        if not os.path.isfile(cfg_policy.policy_file):
            raise FileNotFoundError(f"Model file not found at {cfg_policy.policy_file}")

        providers = self._get_onnx_providers(device)
        sess_options = ort.SessionOptions()
        self.session = ort.InferenceSession(cfg_policy.policy_file, sess_options, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        super().__init__(cfg_policy=cfg_policy, device=device)

        self.action_scales = np.asarray(self.cfg_policy.action_scales, dtype=np.float32)
        self.commands_map = self.cfg_policy.commands_map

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

    def reset(self):
        self.timestep = 0
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.history_buf = deque(maxlen=self.history_length)
        self._history_initialized = False
        self._keyboard_active_keys: set[str] = set()
        self._last_debug_command: np.ndarray | None = None

    def post_step_callback(self, commands: list[str] | None = None):
        self.timestep += 1

    def _map_command(self, value: float, output_range: list[float]) -> float:
        value = float(np.clip(value, -1.0, 1.0))
        deadband = self.cfg_policy.command_deadband
        if deadband is not None:
            deadband = float(np.clip(deadband, 0.0, 0.99))
            if abs(value) <= deadband:
                return float(output_range[1])
            output_min, output_mid, output_max = output_range
            if value > 0.0:
                return float(output_mid + (value - deadband) / (1.0 - deadband) * (output_max - output_mid))
            return float(output_mid + (value + deadband) / (1.0 - deadband) * (output_mid - output_min))
        return float(command_remap(value, output_range))

    @staticmethod
    def _normalize_key_name(name: str) -> str:
        return name.lower() if len(name) == 1 else name

    def _update_keyboard_keys(self, events) -> None:
        for event in events:
            if event["type"] != "keyboard":
                continue
            key_name = self._normalize_key_name(event["name"])
            if event["pressed"]:
                self._keyboard_active_keys.add(key_name)
            else:
                self._keyboard_active_keys.discard(key_name)

    def _get_keyboard_commands(self, events) -> np.ndarray:
        self._update_keyboard_keys(events)

        raw_commands = np.array(
            [
                float("w" in self._keyboard_active_keys) - float("s" in self._keyboard_active_keys),
                float("d" in self._keyboard_active_keys) - float("a" in self._keyboard_active_keys),
                float("e" in self._keyboard_active_keys) - float("q" in self._keyboard_active_keys),
            ],
            dtype=np.float32,
        )
        # print(f"Active keys: {self._keyboard_active_keys}, raw commands: {raw_commands}")
        # raw cmd就是三维的[vx, vy, wz]，范围是[-1, 1]，根据按键情况计算得到
        
        maped_command = np.array(
            [
                self._map_command(raw_commands[0], self.commands_map[0]),
                self._map_command(raw_commands[1], self.commands_map[1]),
                self._map_command(raw_commands[2], self.commands_map[2]),
            ],
            dtype=np.float32,
        )
        # print(f"Mapped commands: {maped_command}")  # Log mapped commands
        
        return maped_command
        
        # return np.array(
        #     [
        #         self._map_command(raw_commands[0], self.commands_map[0]),
        #         self._map_command(raw_commands[1], self.commands_map[1]),
        #         self._map_command(raw_commands[2], self.commands_map[2]),
        #     ],
        #     dtype=np.float32,
        # )

    def _get_commands(self, ctrl_data):
        source = None
        raw_desc = None

        if "loco_command_override" in ctrl_data:
            source = "loco_command_override"
            commands = np.asarray(ctrl_data["loco_command_override"], dtype=np.float32)
            raw_desc = commands.copy()
        else:
            commands = np.zeros(3, dtype=np.float32)
            for key in ctrl_data.keys():
                if key in ["JoystickCtrl", "UnitreeCtrl"]:  #! 手柄
                    axes = ctrl_data[key]["axes"]
                    source = key
                    raw_desc = {
                        "LeftY": float(axes["LeftY"]),
                        "LeftX": float(axes["LeftX"]),
                        "RightX": float(axes["RightX"]),
                    }
                    commands[0] = self._map_command(axes["LeftY"], self.commands_map[0])
                    commands[1] = self._map_command(axes["LeftX"], self.commands_map[1])
                    commands[2] = self._map_command(axes["RightX"], self.commands_map[2])
                    break

                if key in ["KeyboardCtrl"]: #! 键盘
                    source = key
                    keyboard_event = ctrl_data[key]["keyboard_event"]
                    raw_desc = [
                        {
                            "name": event["name"],
                            "pressed": bool(event["pressed"]),
                        }
                        for event in keyboard_event
                    ]
                    commands = self._get_keyboard_commands(keyboard_event)
                    break

        if getattr(self.cfg_policy, "debug_command_mapping", False):
            should_log = self._last_debug_command is None or not np.allclose(
                self._last_debug_command, commands, atol=1e-4, rtol=0.0
            ) or (self.timestep % 25 == 0)
            if should_log:
                logger.info(
                    "[CMD_MAP] t=%s source=%s raw=%s mapped=%s deadband=%s",
                    self.timestep,
                    source,
                    raw_desc,
                    np.array2string(commands, precision=4, floatmode="fixed"),
                    self.cfg_policy.command_deadband,
                )
                self._last_debug_command = commands.copy()

        return commands

    def _update_history(self, obs_current: np.ndarray) -> np.ndarray:
        if not self._history_initialized:
            self.history_buf.clear()
            for _ in range(self.history_length):
                self.history_buf.append(obs_current.copy())
            self._history_initialized = True
        else:
            self.history_buf.append(obs_current.copy())
        return np.concatenate(list(self.history_buf), axis=0).astype(np.float32)

    def get_observation(self, env_data, ctrl_data):
        commands = self._get_commands(ctrl_data)
        # print(f"Step {self.timestep}, Commands: {commands}")  #! Log commands at each step
        
        gravity_orientation = get_gravity_orientation(env_data.base_quat)

        obs_current = np.concatenate(
            [
                env_data.base_ang_vel,
                gravity_orientation,
                commands,
                env_data.dof_pos - self.default_dof_pos,
                env_data.dof_vel,
                self.last_action,
            ],
            axis=0,
        ).astype(np.float32)
        obs = self._update_history(obs_current)

        extras = {
            "commands": commands,
        }
        
        return obs, extras

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        ort_inputs = {self.input_name: np.expand_dims(obs, axis=0).astype(np.float32)}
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
        return self.default_dof_pos.copy()

    def debug_viz(self, visualizer: MujocoVisualizer, env_data, ctrl_data, extras):
        base_pos = env_data["base_pos"]
        if base_pos is None:
            return

        base_quat = env_data["base_quat"]
        command_x = extras["commands"][0]
        command_y = extras["commands"][1]
        command_yaw = extras["commands"][2]

        visualizer.draw_arrow(
            base_pos,
            base_quat,
            [command_x, 0, 0],
            color=[1, 0, 0, 1],
            scale=2,
            horizontal_only=True,
            id=0,
        )
        visualizer.draw_arrow(
            base_pos,
            base_quat,
            [0, command_y, 0],
            color=[0, 1, 0, 1],
            scale=2,
            horizontal_only=True,
            id=1,
        )
        visualizer.draw_arrow(
            base_pos + np.array([0.0, 0, 0.6]),
            base_quat,
            [0, command_yaw, 0],
            color=[1, 1, 1, 1],
            scale=2,
            horizontal_only=True,
            id=2,
        )
