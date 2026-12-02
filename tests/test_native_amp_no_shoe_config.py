import json
import unittest
from pathlib import Path

from robojudo.config.g1.g1_custom_cfg import g1_amp_parkour_hybrid_native_amp_no_shoe_terrain


class TestNativeAmpNoShoeConfig(unittest.TestCase):
    def test_checkpoint_model_and_domain_randomization(self):
        cfg = g1_amp_parkour_hybrid_native_amp_no_shoe_terrain()
        self.assertTrue(cfg.env.xml.endswith("g1_29dof_torsobase_popsicle_parkour_terrain.xml"))
        self.assertNotIn("_shoe.xml", cfg.env.xml)
        self.assertEqual(cfg.env.xml, cfg.policy.observation_xml)
        self.assertTrue(cfg.env.domain_rand.enabled)
        self.assertEqual(cfg.env.domain_rand.friction_range, (0.3, 1.6))
        self.assertFalse(cfg.env.domain_rand.mass)
        self.assertFalse(cfg.env.domain_rand.com)
        self.assertFalse(cfg.env.domain_rand.pd_gains)
        self.assertFalse(cfg.env.domain_rand.action_delay)
        self.assertFalse(cfg.env.domain_rand.observation_noise)
        self.assertEqual(cfg.policy.policy_name, "2026-11-24_18-27-25_noshoe-blind42500-depth26000")

        metadata = json.loads((Path(cfg.policy.policy_dir) / "metadata.json").read_text())
        self.assertEqual(metadata["checkpoint"], "model_28000.pt")
        self.assertEqual(metadata["policy_class"], "instinct_mj.rl.hybrid_student:HybridDepthStudent")
        self.assertTrue(metadata["native_amp_actor"])


if __name__ == "__main__":
    unittest.main()
