import unittest

import numpy as np

from robojudo.config.g1.g1_custom_cfg import g1_amp_parkour_hybrid_teacher_encoder_terrain
from robojudo.policy.instinct_parkour_policy import InstinctParkourPolicy


class TestHybridTeacherEncoderParkourConfig(unittest.TestCase):
    def test_action_encoding_matches_training(self):
        policy = g1_amp_parkour_hybrid_teacher_encoder_terrain().policy
        for name, scale in zip(policy.action_dof.joint_names, policy.action_scales, strict=True):
            with self.subTest(joint=name):
                if "hip_yaw" in name or name == "waist_yaw_joint":
                    expected = 0.5475464629911068
                elif any(part in name for part in ("hip_pitch", "hip_roll", "knee")):
                    expected = 0.35066146637882434
                elif "wrist_pitch" in name or "wrist_yaw" in name:
                    expected = 0.2903252328080005
                else:
                    expected = 0.43857731392336724
                self.assertAlmostEqual(scale, expected)

    def test_reset_and_observation_contract(self):
        cfg = g1_amp_parkour_hybrid_teacher_encoder_terrain()
        self.assertEqual(cfg.policy.policy_name, "2026-10-28_15-22-32_10-28-tunecurriculum")
        self.assertEqual(cfg.policy.init_root_pos, [0.0, 0.0, 0.82])
        self.assertEqual(cfg.policy.history_length, 8)
        self.assertFalse(cfg.policy.use_torso_frame)
        self.assertTrue(cfg.policy.use_policy_normalizer)
        self.assertEqual(cfg.policy.cmd_px_range, [0.0, 0.8])
        self.assertEqual(cfg.policy.cmd_nx_range, [0.0, 0.3])
        self.assertEqual(cfg.policy.cmd_py_range, [0.0, 0.25])
        self.assertEqual(cfg.policy.cmd_ny_range, [0.0, 0.25])
        self.assertEqual(cfg.policy.cmd_pyaw_range, [0.0, 1.0])
        self.assertEqual(cfg.policy.cmd_nyaw_range, [0.0, 1.0])
        self.assertFalse(cfg.do_safety_check)

    def test_analog_commands_and_keyboard_fallback(self):
        cfg = g1_amp_parkour_hybrid_teacher_encoder_terrain()
        self.assertIn("JoystickCtrl", [controller.ctrl_type for controller in cfg.ctrl])
        policy = object.__new__(InstinctParkourPolicy)
        policy.cfg_policy = cfg.policy
        policy._keyboard_active_keys = set()
        data = {
            "JoystickCtrl": {"axes": {"LeftY": 1.0, "LeftX": -1.0, "RightX": -1.0}},
            "KeyboardCtrl": {"keyboard_event": []},
        }
        np.testing.assert_allclose(policy._get_commands(data), [1.8, 0.5, 1.2])
        data["JoystickCtrl"]["axes"] = {"LeftY": -1.0, "LeftX": 1.0, "RightX": 1.0}
        np.testing.assert_allclose(policy._get_commands(data), [-0.6, -0.5, -1.2])
        data["JoystickCtrl"]["axes"] = {"LeftY": 0.55, "LeftX": 0.0, "RightX": 0.0}
        np.testing.assert_allclose(policy._get_commands(data), [0.9, 0, 0])
        data["JoystickCtrl"]["axes"] = {"LeftY": 0.09, "LeftX": -0.09, "RightX": 0.09}
        np.testing.assert_allclose(policy._get_commands(data), [0, 0, 0])
        data["KeyboardCtrl"]["keyboard_event"] = [{"type": "keyboard", "name": "w", "pressed": True}]
        np.testing.assert_allclose(policy._get_commands(data), [0.8, 0, 0])
        data["KeyboardCtrl"]["keyboard_event"] = [{"type": "keyboard", "name": "w", "pressed": False}]
        np.testing.assert_allclose(policy._get_commands(data), [0, 0, 0])
