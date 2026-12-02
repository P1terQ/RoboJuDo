import json
import unittest
from pathlib import Path

from robojudo.config.g1.g1_custom_cfg import g1_amp_parkour_hybrid_native_amp_no_shoe_sim2real_terrain


class TestNativeAmpSim2RealConfig(unittest.TestCase):
    def test_checkpoint_and_training_randomization(self):
        cfg = g1_amp_parkour_hybrid_native_amp_no_shoe_sim2real_terrain()

        self.assertTrue(cfg.env.xml.endswith("g1_29dof_torsobase_popsicle_parkour_terrain.xml"))
        self.assertNotIn("_shoe.xml", cfg.env.xml)
        self.assertEqual(cfg.env.xml, cfg.policy.observation_xml)
        self.assertEqual(cfg.policy.policy_name, "2026-11-26_21-15-03_11-26-dorand")
        self.assertTrue(cfg.env.domain_rand.enabled)
        self.assertEqual(cfg.env.domain_rand.friction_range, (0.3, 1.6))
        self.assertFalse(cfg.env.domain_rand.mass)
        self.assertTrue(cfg.env.domain_rand.com)
        self.assertEqual(cfg.env.domain_rand.com_offset, (0.025, 0.025, 0.0))
        self.assertFalse(cfg.env.domain_rand.pd_gains)
        self.assertTrue(cfg.env.domain_rand.action_delay)
        self.assertEqual(cfg.env.domain_rand.action_delay_steps, (0, 2))
        self.assertTrue(cfg.env.domain_rand.observation_noise)
        self.assertEqual(cfg.env.domain_rand.base_ang_vel_noise, 0.2)
        self.assertEqual(cfg.env.domain_rand.projected_gravity_noise, 0.05)
        self.assertEqual(cfg.env.domain_rand.joint_pos_noise, 0.01)
        self.assertEqual(cfg.env.domain_rand.joint_vel_noise, 0.5)
        self.assertEqual(cfg.env.domain_rand.encoder_bias_range, (-0.015, 0.015))

        metadata = json.loads((Path(cfg.policy.policy_dir) / "metadata.json").read_text())
        self.assertEqual(metadata["checkpoint"], "model_14000.pt")
        self.assertTrue(metadata["native_amp_actor"])
        self.assertEqual(metadata["policy_class"], "instinct_mj.rl.hybrid_student:HybridDepthStudent")


if __name__ == "__main__":
    unittest.main()
