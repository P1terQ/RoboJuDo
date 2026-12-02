"""Optional MuJoCo parameter and observation randomization for deployment tests."""

import logging
from collections import deque

import mujoco
import numpy as np

from robojudo.environment.env_cfgs import MujocoDomainRandCfg

logger = logging.getLogger(__name__)


class MujocoDomainRandomizer:
    def __init__(self, model, cfg: MujocoDomainRandCfg, num_dofs: int, torso_name: str):
        self.model = model
        self.cfg = cfg
        seed = np.random.SeedSequence(cfg.seed)
        params_seed, noise_seed = seed.spawn(2)
        self.rng = np.random.default_rng(params_seed)
        self.noise_rng = np.random.default_rng(noise_seed)
        self.nominal_mass = model.body_mass.copy()
        self.nominal_inertia = model.body_inertia.copy()
        self.nominal_ipos = model.body_ipos.copy()
        self.nominal_friction = model.geom_friction.copy()
        self.nominal_priority = model.geom_priority.copy()
        self.torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, torso_name)
        self.robot_bodies = np.flatnonzero((model.body_rootid != 0) & (model.body_mass > 0))
        self.foot_geoms = np.array(
            [
                i
                for i in range(model.ngeom)
                if "ankle_roll" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[i]) or "")
                and (model.geom_contype[i] or model.geom_conaffinity[i])
            ],
            dtype=int,
        )
        self.kp_scale = np.ones(num_dofs)
        self.kd_scale = np.ones(num_dofs)
        self.encoder_bias = np.zeros(num_dofs)
        self.delay_steps = 0
        self.targets = deque()

    def reset(self, data):
        self.targets.clear()
        self.encoder_bias.fill(0.0)
        if not self.cfg.enabled:
            return
        cfg, model = self.cfg, self.model
        model.body_mass[:] = self.nominal_mass
        model.body_inertia[:] = self.nominal_inertia
        model.body_ipos[:] = self.nominal_ipos
        model.geom_friction[:] = self.nominal_friction
        model.geom_priority[:] = self.nominal_priority
        if cfg.friction:
            # Share a coefficient across both feet, preserving torsion/rolling friction.
            model.geom_friction[self.foot_geoms, 0] = self.rng.uniform(*cfg.friction_range)
            # Foot friction must win over terrain friction, including values < 1
            # on the no-shoe model whose foot priority otherwise equals the floor.
            model.geom_priority[self.foot_geoms] = int(np.max(self.nominal_priority)) + 1
        if cfg.mass:
            scales = self.rng.uniform(*cfg.mass_scale_range, len(self.robot_bodies))
            model.body_mass[self.robot_bodies] *= scales
            model.body_inertia[self.robot_bodies] *= scales[:, None]
        if cfg.com:
            if self.torso_id <= 0:
                raise ValueError("Domain randomization needs a valid torso body for COM offsets")
            bounds = np.asarray(cfg.com_offset)
            model.body_ipos[self.torso_id] += self.rng.uniform(-bounds, bounds)
        if cfg.encoder_bias_range != (0.0, 0.0):
            self.encoder_bias[:] = self.rng.uniform(*cfg.encoder_bias_range, len(self.encoder_bias))
        self.kp_scale[:] = self.rng.uniform(*cfg.gain_scale_range, len(self.kp_scale)) if cfg.pd_gains else 1.0
        self.kd_scale[:] = self.rng.uniform(*cfg.gain_scale_range, len(self.kd_scale)) if cfg.pd_gains else 1.0
        self.delay_steps = (
            int(self.rng.integers(cfg.action_delay_steps[0], cfg.action_delay_steps[1] + 1)) if cfg.action_delay else 0
        )
        # Rebuild mass/COM-dependent constants without resetting the live simulation state.
        mujoco.mj_setConst(model, mujoco.MjData(model))
        mujoco.mj_forward(model, data)
        logger.info(
            "MuJoCo DR: foot friction=%s, mass scale=%.3f..%.3f, torso COM offset=%s, delay=%d control steps",
            np.unique(model.geom_friction[self.foot_geoms, 0]).tolist(),
            np.min(model.body_mass[self.robot_bodies] / self.nominal_mass[self.robot_bodies]),
            np.max(model.body_mass[self.robot_bodies] / self.nominal_mass[self.robot_bodies]),
            (model.body_ipos[self.torso_id] - self.nominal_ipos[self.torso_id]).tolist(),
            self.delay_steps,
        )

    def delayed_target(self, target, current_pos):
        if not self.cfg.enabled or self.delay_steps == 0:
            return target
        if not self.targets:
            self.targets.extend(np.array(current_pos, copy=True) for _ in range(self.delay_steps))
        self.targets.append(np.array(target, copy=True))
        return self.targets.popleft()

    def observation(self, data):
        if self.cfg.enabled and self.cfg.observation_noise:
            if self.cfg.base_ang_vel_noise:
                data["base_ang_vel"] = data["base_ang_vel"] + self.noise_rng.uniform(
                    -self.cfg.base_ang_vel_noise, self.cfg.base_ang_vel_noise, data["base_ang_vel"].shape
                )
            if self.cfg.projected_gravity_noise and "projected_gravity" in data:
                data["projected_gravity"] = data["projected_gravity"] + self.noise_rng.uniform(
                    -self.cfg.projected_gravity_noise,
                    self.cfg.projected_gravity_noise,
                    data["projected_gravity"].shape,
                )
            data["dof_pos"] = data["dof_pos"] + self.encoder_bias
            for field, amplitude in (("dof_pos", self.cfg.joint_pos_noise), ("dof_vel", self.cfg.joint_vel_noise)):
                if amplitude:
                    data[field] = data[field] + self.noise_rng.uniform(-amplitude, amplitude, data[field].shape)
        return data
