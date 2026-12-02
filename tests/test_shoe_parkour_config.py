import json
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from robojudo.config.g1.g1_custom_cfg import (
    g1_amp_parkour_aligned_blind_shoe_native_scale_terrain,
    g1_amp_parkour_aligned_blind_shoe_terrain,
    g1_amp_parkour_shoe_edge_terrain,
)
from robojudo.policy.instinct_parkour_policy import InstinctParkourPolicy


class TestShoeParkourConfig(unittest.TestCase):
    def test_native_scale_blind_shoe_contract(self):
        cfg = g1_amp_parkour_aligned_blind_shoe_native_scale_terrain()
        self.assertTrue(cfg.env.xml.endswith("_shoe.xml"))
        self.assertFalse(cfg.do_safety_check)
        self.assertNotIn("MujocoDepthCtrl", [controller.ctrl_type for controller in cfg.ctrl])
        self.assertTrue(cfg.policy.use_policy_normalizer)
        self.assertEqual(cfg.policy.init_root_pos, [0.0, 0.0, 0.82])
        for joint, scale in zip(cfg.policy.action_dof.joint_names, cfg.policy.action_scales, strict=True):
            if "hip_pitch" in joint:
                self.assertAlmostEqual(scale, 0.35066146637882434)
            if "wrist_pitch" in joint or "wrist_yaw" in joint:
                self.assertAlmostEqual(scale, 0.2903252328080005)
        with open(f"{cfg.policy.policy_dir}/metadata.json") as stream:
            metadata = json.load(stream)
        self.assertEqual(metadata["checkpoint"], "model_25000.pt")
        self.assertEqual(metadata["source_run"], "2026-11-09_12-11-00_11-9-shoe-blind-native-scale")
        self.assertTrue(metadata["blind_mode"])
        policy = InstinctParkourPolicy(cfg.policy, device="cpu")
        observation = np.zeros(5376, dtype=np.float32)
        first = policy.get_action(observation)
        self.assertEqual(first.shape, (29,))
        self.assertTrue(np.isfinite(first).all())
        policy.reset()
        observation[768:] = np.random.default_rng(42).normal(size=4608)
        np.testing.assert_allclose(first, policy.get_action(observation), atol=1e-6)

    def test_shoe_geometry_and_export_contract(self):
        cfg = g1_amp_parkour_shoe_edge_terrain()
        root = ET.parse(cfg.env.xml).getroot()
        for side in ("left", "right"):
            for index in range(1, 8):
                geom = root.find(f".//geom[@name='{side}_foot{index}_collision']")
                self.assertIsNotNone(geom)
                self.assertAlmostEqual(float(geom.get("pos").split()[2]), -0.048)
                self.assertEqual(geom.get("priority"), "1")
                self.assertAlmostEqual(float(geom.get("friction").split()[0]), 0.6)
        for joint, scale in zip(cfg.policy.action_dof.joint_names, cfg.policy.action_scales, strict=True):
            if "hip_pitch" in joint:
                self.assertAlmostEqual(scale, 0.5475464652142303)
            if "wrist_pitch" in joint or "wrist_yaw" in joint:
                self.assertAlmostEqual(scale, 0.07450087032950714)
        self.assertEqual(cfg.policy.joystick_command_ranges, ((0, 1), (0, 0), (-1, 1)))
        self.assertFalse(cfg.do_safety_check)
        self.assertEqual(cfg.env.xml, cfg.env.forward_kinematic.xml_path)
        with open(f"{cfg.policy.policy_dir}/metadata.json") as stream:
            metadata = json.load(stream)
        self.assertEqual(metadata["checkpoint"], "model_28000.pt")
        self.assertEqual(metadata["policy_class"], "EncoderMoEActorCritic")

    def test_export_loads_and_produces_finite_actions(self):
        policy = InstinctParkourPolicy(g1_amp_parkour_shoe_edge_terrain().policy, device="cpu")
        action = policy.get_action(np.zeros(5376, dtype=np.float32))
        self.assertEqual(action.shape, (29,))
        self.assertTrue(np.isfinite(action).all())

    def test_blind_shoe_ignores_depth(self):
        cfg = g1_amp_parkour_aligned_blind_shoe_terrain()
        self.assertNotIn("MujocoDepthCtrl", [controller.ctrl_type for controller in cfg.ctrl])
        self.assertTrue(cfg.env.xml.endswith("_shoe.xml"))
        self.assertEqual(cfg.policy.init_root_pos, [0.0, 0.0, 0.82])
        self.assertEqual(cfg.policy.joystick_command_ranges[:2], ((-1.5, 3.0), (-1.0, 1.0)))
        with open(f"{cfg.policy.policy_dir}/metadata.json") as stream:
            metadata = json.load(stream)
        self.assertEqual(metadata["checkpoint"], "model_50000.pt")
        self.assertTrue(metadata["blind_mode"])
        policy = InstinctParkourPolicy(cfg.policy, device="cpu")
        observation = np.zeros(5376, dtype=np.float32)
        first = policy.get_action(observation)
        policy.reset()
        observation[768:] = np.random.default_rng(42).normal(size=4608)
        second = policy.get_action(observation)
        np.testing.assert_allclose(first, second, atol=1e-6)
