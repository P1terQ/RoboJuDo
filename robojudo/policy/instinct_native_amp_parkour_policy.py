"""Native AMP pelvis history plus a teacher CNN depth encoder."""

from collections import deque

import numpy as np

from robojudo.policy import policy_registry
from robojudo.policy.instinct_parkour_policy import InstinctParkourPolicy
from robojudo.tools.kinematics import MujocoKinematics
from robojudo.tools.tool_cfgs import ForwardKinematicCfg
from robojudo.utils.util_func import get_gravity_orientation


@policy_registry.register
class InstinctNativeAmpParkourPolicy(InstinctParkourPolicy):
    def __init__(self, cfg_policy, device):
        super().__init__(cfg_policy, device)
        self.kinematics = MujocoKinematics(
            ForwardKinematicCfg(
                xml_path=cfg_policy.observation_xml,
                kinematic_joint_names=cfg_policy.obs_dof.joint_names,
            )
        )

    def reset(self):
        super().reset()
        self.amp_history = deque(maxlen=self.cfg_policy.history_length)

    def get_observation(self, env_data, ctrl_data):
        commands = self._get_commands(ctrl_data)
        bodies = self.kinematics.forward(
            joint_pos=env_data.dof_pos,
            joint_vel=env_data.dof_vel,
            base_pos=env_data.base_pos,
            base_quat=env_data.base_quat,
            base_ang_vel=env_data.base_ang_vel,
        )
        frame = np.concatenate(
            [
                self.kinematics.data.sensor("imu_ang_vel").data,
                get_gravity_orientation(bodies["pelvis"]["quat"]),
                commands,
                np.asarray(env_data.dof_pos) - self.default_dof_pos,
                env_data.dof_vel,
                self.last_action,
            ]
        ).astype(np.float32)
        self.amp_history.append(frame)
        while len(self.amp_history) < self.cfg_policy.history_length:
            self.amp_history.append(frame.copy())
        depth, depth_source = self._depth_from_sources(env_data, ctrl_data)
        observation = np.concatenate([*self.amp_history, depth]).astype(np.float32)
        if observation.shape != (self.full_obs_dim,):
            raise ValueError(f"Expected {self.full_obs_dim} native AMP/depth values, got {observation.shape}")
        return observation, {"commands": commands, "depth_source": depth_source}
