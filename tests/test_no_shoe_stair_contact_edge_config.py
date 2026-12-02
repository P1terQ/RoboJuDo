import json
import unittest
from pathlib import Path

from robojudo.config.g1.g1_custom_cfg import g1_amp_parkour_no_shoe_stair_contact_edge_terrain


class TestNoShoeStairContactEdgeConfig(unittest.TestCase):
    def test_checkpoint_model_and_domain_randomization(self):
        cfg = g1_amp_parkour_no_shoe_stair_contact_edge_terrain()

        self.assertTrue(cfg.env.xml.endswith("g1_29dof_torsobase_popsicle_parkour_terrain.xml"))
        self.assertNotIn("_shoe.xml", cfg.env.xml)
        self.assertTrue(cfg.env.domain_rand.enabled)
        self.assertTrue(cfg.env.domain_rand.friction)
        self.assertTrue(cfg.env.domain_rand.mass)
        self.assertTrue(cfg.env.domain_rand.com)
        self.assertTrue(cfg.env.domain_rand.pd_gains)
        self.assertTrue(cfg.env.domain_rand.action_delay)
        self.assertTrue(cfg.env.domain_rand.observation_noise)

        metadata_path = Path(cfg.policy.policy_dir) / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        self.assertEqual(metadata["checkpoint"], "model_26000.pt")
        self.assertEqual(metadata["policy_class"], "EncoderMoEActorCritic")
        self.assertEqual(metadata["task_id"], "Instinct-Parkour-Target-Amp-G1-NoShoe-EdgeCurriculum-v0")


if __name__ == "__main__":
    unittest.main()
