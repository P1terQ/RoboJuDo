import unittest

import mujoco
import numpy as np

from robojudo.environment.env_cfgs import MujocoDomainRandCfg
from robojudo.environment.utils.mujoco_domain_rand import MujocoDomainRandomizer


class TestMujocoDomainRandomization(unittest.TestCase):
    def make_randomizer(self, **options):
        model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody>
            <geom type="plane" size="2 2 .1" friction="1 .005 .0001"/>
            <body name="torso" pos="0 0 1"><freejoint/>
            <geom type="sphere" size=".1" mass="2"/>
            <body name="left_ankle_roll_link" pos="0 0 -.3">
            <geom type="sphere" size=".05" mass=".5" priority="1" friction=".6 .005 .0001"/>
            </body></body></worldbody></mujoco>
        """)
        data = mujoco.MjData(model)
        cfg = MujocoDomainRandCfg(**options)
        return model, data, MujocoDomainRandomizer(model, cfg, 2, "torso")

    def test_disabled_preserves_model_state_and_observations(self):
        model, data, dr = self.make_randomizer()
        mass, friction, qpos = model.body_mass.copy(), model.geom_friction.copy(), data.qpos.copy()
        dr.reset(data)
        np.testing.assert_array_equal(model.body_mass, mass)
        np.testing.assert_array_equal(model.geom_friction, friction)
        np.testing.assert_array_equal(data.qpos, qpos)
        target = np.array([1.0, 2.0])
        self.assertIs(dr.delayed_target(target, np.zeros(2)), target)
        obs = {"dof_pos": target.copy(), "dof_vel": target.copy()}
        dr.observation(obs)
        np.testing.assert_array_equal(obs["dof_pos"], target)

    def test_seed_ranges_and_no_parameter_accumulation(self):
        model, data, dr = self.make_randomizer(enabled=True, seed=7)
        model2, data2, dr2 = self.make_randomizer(enabled=True, seed=7)
        for _ in range(5):
            qpos = data.qpos.copy()
            dr.reset(data)
            dr2.reset(data2)
            np.testing.assert_array_equal(data.qpos, qpos)
            np.testing.assert_array_equal(model.body_mass, model2.body_mass)
            np.testing.assert_array_equal(model.geom_friction, model2.geom_friction)
            np.testing.assert_array_equal(dr.kp_scale, dr2.kp_scale)
            ratio = model.body_mass[dr.robot_bodies] / dr.nominal_mass[dr.robot_bodies]
            self.assertTrue(np.all((ratio >= 0.9) & (ratio <= 1.1)))
            self.assertTrue(0.3 <= model.geom_friction[dr.foot_geoms[0], 0] <= 1.6)
            self.assertEqual(model.geom_friction[0, 0], 1.0)
            self.assertTrue(np.all(np.abs(model.body_ipos - dr.nominal_ipos) <= 0.02))
            self.assertTrue(np.all(np.abs(dr.kp_scale - 1) <= 0.1))
            self.assertTrue(np.isfinite(model.dof_M0).all())

    def test_delay_and_noise_do_not_mutate_targets_or_true_state(self):
        _, data, dr = self.make_randomizer(enabled=True, seed=9, action_delay_steps=(2, 2))
        dr.reset(data)
        current = np.array([0.1, 0.2])
        first, second, third = np.ones(2), np.ones(2) * 2, np.ones(2) * 3
        np.testing.assert_array_equal(dr.delayed_target(first, current), current)
        np.testing.assert_array_equal(dr.delayed_target(second, current), current)
        np.testing.assert_array_equal(dr.delayed_target(third, current), first)
        original = np.zeros(2)
        obs = dr.observation({"dof_pos": original, "dof_vel": original})
        np.testing.assert_array_equal(original, np.zeros(2))
        self.assertTrue(np.all(np.abs(obs["dof_pos"]) <= 0.01))
        self.assertTrue(np.any(obs["dof_pos"] != 0))
        self.assertTrue(np.all(np.abs(obs["dof_vel"]) <= 1))
        dr.reset(data)
        np.testing.assert_array_equal(dr.delayed_target(first, current), current)

    def test_invalid_ranges(self):
        for options in ({"mass_scale_range": (0, 1)}, {"action_delay_steps": (2, 1)}, {"joint_pos_noise": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                MujocoDomainRandCfg(**options)

    def test_low_foot_friction_overrides_high_floor_friction(self):
        model, data, dr = self.make_randomizer(enabled=True, seed=5, friction_range=(0.4, 0.4), com=False)
        model.geom_priority[:] = 0
        dr.nominal_priority[:] = 0
        data.qpos[2] = 0.34
        dr.reset(data)
        contacts = [c for c in data.contact if c.geom1 in dr.foot_geoms or c.geom2 in dr.foot_geoms]
        self.assertTrue(contacts)
        for contact in contacts:
            self.assertAlmostEqual(contact.friction[0], 0.4)
