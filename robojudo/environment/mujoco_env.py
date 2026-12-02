import logging
import time

import mujoco
import mujoco_viewer
import numpy as np

from robojudo.environment import Environment, env_registry
from robojudo.environment.env_cfgs import MujocoEnvCfg
from robojudo.environment.utils.mujoco_domain_rand import MujocoDomainRandomizer
from robojudo.environment.utils.mujoco_viz import MujocoVisualizer
from robojudo.utils.util_func import quat_rotate_inverse_np, quatToEuler
from robojudo.utils.util_func import get_gravity_orientation

logger = logging.getLogger(__name__)


@env_registry.register
class MujocoEnv(Environment):
    cfg_env: MujocoEnvCfg

    def __init__(self, cfg_env: MujocoEnvCfg, device="cpu"):
        super().__init__(cfg_env=cfg_env, device=device)

        self.sim_duration = cfg_env.sim_duration
        self.sim_dt = cfg_env.sim_dt
        self.sim_decimation = cfg_env.sim_decimation
        self.control_dt = self.sim_dt * self.sim_decimation
        self.viewer_lookat_offset = np.asarray(cfg_env.viewer_lookat_offset, dtype=np.float32)

        self.model = mujoco.MjModel.from_xml_path(cfg_env.xml)  # pyright: ignore[reportAttributeAccessIssue]
        self.model.opt.timestep = self.sim_dt
        self.data = mujoco.MjData(self.model)  # pyright: ignore[reportAttributeAccessIssue]
        self.domain_randomizer = MujocoDomainRandomizer(
            self.model, cfg_env.domain_rand, self.num_dofs, cfg_env.torso_name
        )
        self._init_root_pos = (
            None if cfg_env.init_root_pos is None else np.asarray(cfg_env.init_root_pos, dtype=np.float64)
        )
        self._init_root_quat_wxyz = (
            None if cfg_env.init_root_quat_wxyz is None else np.asarray(cfg_env.init_root_quat_wxyz, dtype=np.float64)
        )
        self._apply_init_root_state()
        # mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_step(self.model, self.data)  # pyright: ignore[reportAttributeAccessIssue]

        if cfg_env.headless:
            self.viewer = None
        else:
            self.viewer = mujoco_viewer.MujocoViewer(
                self.model,
                self.data,
                width=1200,
                height=900,
                hide_menus=True,
                diable_key_callbacks=True,
            )
            self.viewer.cam.distance = 3.0
            self.viewer.cam.elevation = -10.0
            self.viewer.cam.azimuth = 180.0
            if cfg_env.viewer_geomgroup is not None:
                if len(cfg_env.viewer_geomgroup) != len(self.viewer.vopt.geomgroup):
                    raise ValueError("viewer_geomgroup must have length 6")
                self.viewer.vopt.geomgroup[:] = np.asarray(cfg_env.viewer_geomgroup, dtype=np.uint8)
        # self.viewer._paused = True

        if cfg_env.visualize_extras and self.viewer is not None:
            self.visualizer = MujocoVisualizer(self.viewer)
        else:
            self.visualizer = None

        self.last_time = time.time()
        self.random_heading = cfg_env.random_heading
        self._push_force = np.zeros(3, dtype=np.float64)
        self._push_steps = 0
        self._push_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, cfg_env.torso_name)

        self._apply_random_heading()

        self.update()  # get initial state

    def _apply_init_root_state(self) -> None:
        if self._init_root_pos is not None:
            if self._init_root_pos.shape != (3,):
                raise ValueError(f"init_root_pos must have shape (3,), got {self._init_root_pos.shape}")
            self.data.qpos[:3] = self._init_root_pos
        if self._init_root_quat_wxyz is not None:
            if self._init_root_quat_wxyz.shape != (4,):
                raise ValueError(
                    f"init_root_quat_wxyz must have shape (4,), got {self._init_root_quat_wxyz.shape}"
                )
            self.data.qpos[3:7] = self._init_root_quat_wxyz
        if self._init_root_pos is not None or self._init_root_quat_wxyz is not None:
            self.data.qvel[:6] = 0.0
            mujoco.mj_forward(self.model, self.data)

    def _apply_random_heading(self):
        """Rotate the root body by a random yaw if random_heading is enabled."""
        if not self.random_heading:
            return
        yaw = np.random.uniform(0, 2 * np.pi)
        c, s = np.cos(yaw / 2), np.sin(yaw / 2)
        q = self.data.qpos[3:7].copy()  # MuJoCo [w, x, y, z]
        # Pre-multiply by yaw rotation q_yaw=[c,0,0,s]: q_new = q_yaw ⊗ q
        self.data.qpos[3] = c * q[0] - s * q[3]
        self.data.qpos[4] = c * q[1] - s * q[2]
        self.data.qpos[5] = c * q[2] + s * q[1]
        self.data.qpos[6] = c * q[3] + s * q[0]

    def reborn(self, init_qpos=None):
        self._clear_push()
        if init_qpos is not None:
            self.data.qpos[0:7] = init_qpos
            self.data.qvel[:] = 0.0
            if self.model.nu > 0:
                self.data.ctrl[:] = 0.0
            self.data.qfrc_applied[:] = 0.0
        else:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)  # pyright: ignore[reportAttributeAccessIssue]
            self._apply_random_heading()
        self.domain_randomizer.reset(self.data)
        mujoco.mj_forward(self.model, self.data)  # pyright: ignore[reportAttributeAccessIssue]

    def set_state(
        self,
        root_pos=None,
        root_quat_wxyz=None,
        root_lin_vel=None,
        root_ang_vel=None,
        dof_pos=None,
        dof_vel=None,
    ):
        """Set MuJoCo root and joint state directly.

        This is mainly used by motion-reference policies whose training reset writes
        the robot to a reference frame before rollout.
        """
        self._clear_push()
        self.domain_randomizer.reset(self.data)
        if root_pos is not None:
            self.data.qpos[0:3] = np.asarray(root_pos, dtype=np.float64)
        if root_quat_wxyz is not None:
            self.data.qpos[3:7] = np.asarray(root_quat_wxyz, dtype=np.float64)
        if dof_pos is not None:
            self.data.qpos[-self.num_dofs :] = np.asarray(dof_pos, dtype=np.float64)

        if root_lin_vel is not None:
            self.data.qvel[0:3] = np.asarray(root_lin_vel, dtype=np.float64)
        if root_ang_vel is not None:
            self.data.qvel[3:6] = np.asarray(root_ang_vel, dtype=np.float64)
        if dof_vel is not None:
            self.data.qvel[-self.num_dofs :] = np.asarray(dof_vel, dtype=np.float64)

        if self.model.nu > 0:
            self.data.ctrl[:] = 0.0
        self.data.qfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)  # pyright: ignore[reportAttributeAccessIssue]
        self.update()

    def random_fall(self):
        """Place the robot in a random tilted root pose to exercise recoverable safety."""
        qpos = self.data.qpos.copy()
        qpos[0:3] = np.array([
            np.random.uniform(-0.2, 0.2),
            np.random.uniform(-0.2, 0.2),
            np.random.uniform(0.35, 0.55),
        ])
        roll = np.random.choice([-1.0, 1.0]) * np.random.uniform(1.15, 1.45)
        pitch = np.random.uniform(-0.35, 0.35)
        yaw = np.random.uniform(-np.pi, np.pi)

        cr, sr = np.cos(roll / 2), np.sin(roll / 2)
        cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
        cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
        # MuJoCo root quaternion order is [w, x, y, z].
        qpos[3:7] = np.array([
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ])
        self.reborn(init_qpos=qpos[:7])
        self.update()
        logger.warning("Simulation random fall reset triggered.")

    def _clear_push(self):
        self._push_force.fill(0.0)
        self._push_steps = 0
        self.data.xfrc_applied[:] = 0.0

    def random_push(
        self,
        force_range: tuple[float, float] = (120.0, 200.0),
        duration_range: tuple[float, float] = (0.15, 0.25),
    ):
        """Apply one short random horizontal force to the torso in simulation."""
        if self._push_body_id <= 0:
            raise ValueError(f"Push body not found: {self.cfg_env.torso_name}")
        angle = np.random.uniform(-np.pi, np.pi)
        force = np.random.uniform(*force_range)
        self._push_force[:] = force * np.array([np.cos(angle), np.sin(angle), 0.0])
        duration = np.random.uniform(*duration_range)
        self._push_steps = max(1, int(np.ceil(duration / self.sim_dt)))
        logger.warning(
            "Simulation push: force=(%.1f, %.1f) N, duration=%.3f s",
            self._push_force[0],
            self._push_force[1],
            self._push_steps * self.sim_dt,
        )

    def reset(self):
        self._clear_push()
        self.domain_randomizer.reset(self.data)
        self._apply_init_root_state()
        if self.born_place_align:  # TODO: merge
            self.born_place_align = False  # disable during reset
            self.update()
            self.born_place_align = True  # enable after reset
            self.set_born_place()
            self.update()

    def set_gains(self, stiffness, damping):
        assert len(stiffness) == self.num_dofs and len(damping) == self.num_dofs
        self.stiffness = np.asarray(stiffness)
        self.damping = np.asarray(damping)

    def self_check(self):
        pass

    def set_born_place(self, quat: np.ndarray | None = None, pos: np.ndarray | None = None):
        quat_ = self.base_quat if quat is None else quat
        pos_ = self.base_pos if pos is None else pos
        super().set_born_place(quat_, pos_)

    def update(self, simple=False):  # TODO: clean sensors in xml
        """simple: only update dof pos & vel"""
        dof_pos = self.data.qpos.astype(np.float32)[-self.num_dofs :]
        dof_vel = self.data.qvel.astype(np.float32)[-self.num_dofs :]

        self._dof_pos = dof_pos.copy()
        self._dof_vel = dof_vel.copy()

        if simple:
            return

        quat = self.data.qpos.astype(np.float32)[3:7][[1, 2, 3, 0]]
        ang_vel = self.data.qvel.astype(np.float32)[3:6]
        base_pos = self.data.qpos.astype(np.float32)[:3]
        lin_vel = self.data.qvel.astype(np.float32)[0:3]

        if self.born_place_align:
            quat, base_pos = self.base_align.align_transform(quat, base_pos)

        lin_vel = quat_rotate_inverse_np(quat, lin_vel)
        rpy = quatToEuler(quat)

        self._base_rpy = rpy.copy()
        self._base_quat = quat.copy()
        self._base_ang_vel = ang_vel.copy()

        self._base_pos = base_pos.copy()
        self._base_lin_vel = lin_vel.copy()

        if self.update_with_fk:
            fk_info = self.fk()
            self._fk_info = fk_info.copy()
            self._torso_ang_vel = fk_info[self._torso_name]["ang_vel"]
            self._torso_quat = fk_info[self._torso_name]["quat"]
            self._torso_pos = fk_info[self._torso_name]["pos"]

    def step(self, pd_target, hand_pose=None):
        assert len(pd_target) == self.num_dofs, "pd_target len should be num_dofs of env"
        pd_target = self.domain_randomizer.delayed_target(pd_target, self.dof_pos)

        if hand_pose is not None:
            logger.info("Hand pose-->", hand_pose)

        if self.viewer is not None:
            self.viewer.cam.lookat = self.data.qpos.astype(np.float32)[:3] + self.viewer_lookat_offset
        if self.viewer is not None and self.viewer.is_alive:
            self.viewer.render()

        for _ in range(self.sim_decimation):
            torque = (
                (pd_target - self.dof_pos) * self.stiffness * self.domain_randomizer.kp_scale
                - self.dof_vel * self.damping * self.domain_randomizer.kd_scale
            )
            torque = np.clip(torque, -self.torque_limits, self.torque_limits)

            if self.model.nu > 0:
                self.data.ctrl = torque
            else:
                self.data.qfrc_applied[:] = 0.0
                self.data.qfrc_applied[-self.num_dofs :] = torque

            self.data.xfrc_applied[:] = 0.0
            if self._push_steps > 0:
                self.data.xfrc_applied[self._push_body_id, :3] = self._push_force

            mujoco.mj_step(self.model, self.data)  # pyright: ignore[reportAttributeAccessIssue]
            if self._push_steps > 0:
                self._push_steps -= 1
            self.update(simple=True)
        self.data.xfrc_applied[:] = 0.0
        self.update(simple=False)

    def shutdown(self):
        if self.viewer is not None:
            self.viewer.close()

    def get_data(self):
        data = super().get_data()
        data["projected_gravity"] = get_gravity_orientation(data["base_quat"])
        return self.domain_randomizer.observation(data)


if __name__ == "__main__":
    from robojudo.config.g1.env.g1_mujuco_env_cfg import G1MujocoEnvCfg

    mujoco_env = MujocoEnv(cfg_env=G1MujocoEnvCfg())
    mujoco_env.viewer._paused = False

    while True:
        # mujoco_env.update()
        mujoco_env.step(np.zeros(mujoco_env.num_dofs))
        time.sleep(0.02)
