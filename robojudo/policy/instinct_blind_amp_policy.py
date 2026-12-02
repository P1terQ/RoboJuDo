"""October 6 InstinctMJ blind AMP inference with explicit normalization."""

import numpy as np

from robojudo.policy import policy_registry
from robojudo.policy.amp_mjlab_policy import AmpMjlabPolicy
from robojudo.tools.kinematics import MujocoKinematics
from robojudo.tools.tool_cfgs import ForwardKinematicCfg


@policy_registry.register
class InstinctBlindAmpPolicy(AmpMjlabPolicy):
    def __init__(self, cfg_policy, device):
        with np.load(cfg_policy.normalizer_file, allow_pickle=False) as normalizer:
            self.obs_mean = normalizer["mean"].reshape(-1).astype(np.float32)
            self.obs_std = normalizer["std"].reshape(-1).astype(np.float32)
            self.obs_eps = float(normalizer["eps"])
        expected_size = cfg_policy.history_length * cfg_policy.history_obs_size
        if self.obs_mean.shape != (expected_size,) or self.obs_std.shape != (expected_size,):
            raise ValueError(f"Expected {expected_size} observation normalizer values")
        super().__init__(cfg_policy, device)
        self.kinematics = MujocoKinematics(
            ForwardKinematicCfg(
                xml_path=cfg_policy.observation_xml,
                kinematic_joint_names=cfg_policy.obs_dof.joint_names,
            )
        )

    def _get_commands(self, ctrl_data):
        keyboard_events = ctrl_data.get("KeyboardCtrl", {}).get("keyboard_event", [])
        self._update_keyboard_keys(keyboard_events)
        if "loco_command_override" in ctrl_data:
            return super()._get_commands(ctrl_data)
        if self._keyboard_active_keys.intersection({"w", "a", "s", "d", "q", "e"}):
            return super()._get_commands({"KeyboardCtrl": {"keyboard_event": []}})
        # An idle keyboard must not hide joystick axes, regardless of controller order.
        return super()._get_commands({name: data for name, data in ctrl_data.items() if name != "KeyboardCtrl"})

    def get_observation(self, env_data, ctrl_data):
        # This checkpoint observes the pelvis IMU/gravity, while the free root is the torso.
        bodies = self.kinematics.forward(
            joint_pos=env_data.dof_pos,
            joint_vel=env_data.dof_vel,
            base_pos=env_data.base_pos,
            base_quat=env_data.base_quat,
            base_ang_vel=env_data.base_ang_vel,
        )
        observation_data = env_data.copy()
        observation_data.base_quat = bodies["pelvis"]["quat"]
        observation_data.base_ang_vel = self.kinematics.data.sensor("imu_ang_vel").data.copy()
        return super().get_observation(observation_data, ctrl_data)

    def get_action(self, obs):
        normalized = (np.asarray(obs, dtype=np.float32) - self.obs_mean) / (self.obs_std + self.obs_eps)
        return super().get_action(normalized)

    def get_init_state(self):
        return {
            "root_pos": np.array([0.0, 0.0, 0.82], dtype=np.float32),
            "root_quat_wxyz": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "root_lin_vel": np.zeros(3, dtype=np.float32),
            "root_ang_vel": np.zeros(3, dtype=np.float32),
            "dof_pos": self.get_init_dof_pos(),
            "dof_vel": np.zeros(self.num_actions, dtype=np.float32),
        }
