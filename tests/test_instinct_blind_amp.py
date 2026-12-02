import unittest

import numpy as np

from robojudo.config import g1_blind_amp_rough_no_shoe
from robojudo.environment import MujocoEnv
from robojudo.pipeline.rl_pipeline import PolicyWrapper, RlPipeline
from robojudo.policy.instinct_blind_amp_policy import InstinctBlindAmpPolicy
from robojudo.utils.util_func import get_gravity_orientation


class TestInstinctBlindAmp(unittest.TestCase):
    def test_joystick_with_idle_keyboard_and_keyboard_takeover(self):
        cfg = g1_blind_amp_rough_no_shoe()
        self.assertIn("JoystickCtrl", [controller.ctrl_type for controller in cfg.ctrl])
        policy = InstinctBlindAmpPolicy(cfg.policy, "cpu")
        data = {
            "KeyboardCtrl": {"keyboard_event": []},
            "JoystickCtrl": {"axes": {"LeftY": 0.34, "LeftX": -0.55, "RightX": 0}},
        }
        np.testing.assert_allclose(policy._get_commands(data), [0.8, 0.5, 0], atol=1e-6)
        np.testing.assert_allclose(policy._get_commands(dict(reversed(list(data.items())))), [0.8, 0.5, 0])
        data["KeyboardCtrl"]["keyboard_event"] = [{"type": "keyboard", "name": "w", "pressed": True}]
        np.testing.assert_allclose(policy._get_commands(data), [3, 0, 0])
        data["KeyboardCtrl"]["keyboard_event"] = []
        np.testing.assert_allclose(policy._get_commands(data), [3, 0, 0])
        data["loco_command_override"] = [0.2, -0.1, 0.3]
        np.testing.assert_allclose(policy._get_commands(data), [0.2, -0.1, 0.3])
        del data["loco_command_override"]
        data["KeyboardCtrl"]["keyboard_event"] = [{"type": "keyboard", "name": "w", "pressed": False}]
        np.testing.assert_allclose(policy._get_commands(data), [0.8, 0.5, 0])
        data["KeyboardCtrl"]["keyboard_event"] = []
        data["JoystickCtrl"]["axes"] = {"LeftY": -1, "LeftX": 1, "RightX": -1}
        np.testing.assert_allclose(policy._get_commands(data), [-1.5, -1, np.pi / 2])
        data["JoystickCtrl"]["axes"] = {"LeftY": 0.1, "LeftX": -0.09, "RightX": 0}
        np.testing.assert_array_equal(policy._get_commands(data), [0, 0, 0])

    def make_pipeline(self):
        cfg = g1_blind_amp_rough_no_shoe()
        cfg.env.headless = True
        cfg.env.visualize_extras = False
        cfg.env.random_heading = False
        cfg.ctrl = []
        return RlPipeline(cfg)

    def test_native_order_and_pelvis_observation(self):
        cfg = g1_blind_amp_rough_no_shoe()
        cfg.env.headless = True
        cfg.env.visualize_extras = False
        cfg.env.random_heading = False
        env = MujocoEnv(cfg.env)
        self.addCleanup(env.shutdown)
        policy = PolicyWrapper(cfg.policy, cfg.env.dof, "cpu")
        self.assertEqual(cfg.env.dof.joint_names, [env.model.joint(i).name for i in range(1, env.model.njnt)])
        state = policy.get_init_state()
        state["dof_pos"][:3] = [0.15, -0.1, 0.2]
        state["dof_vel"][:3] = [0.4, -0.2, 0.3]
        env.set_state(**state)
        policy.reset()
        command = np.array([0.8, 0.1, -0.2], dtype=np.float32)
        obs, _ = policy.get_observation(env.get_data(), {"loco_command_override": command})
        pelvis_quat = env.data.body("pelvis").xquat[[1, 2, 3, 0]]
        frame = np.concatenate(
            [
                env.data.sensor("imu_ang_vel").data,
                get_gravity_orientation(pelvis_quat),
                command,
                state["dof_pos"] - policy.default_dof_pos,
                state["dof_vel"],
                np.zeros(29),
            ]
        )
        # This older checkpoint's normalizer statistics repeat every 96 values.
        np.testing.assert_allclose(obs, np.tile(frame, 4), atol=1e-6)
        inner = policy.policy
        expected = inner.session.run(
            [inner.output_name],
            {inner.input_name: ((obs - inner.obs_mean) / (inner.obs_std + inner.obs_eps))[None].astype(np.float32)},
        )[0].reshape(-1)
        actual = inner.get_action(obs)
        np.testing.assert_allclose(actual, expected * inner.action_scales, atol=1e-6)
        inner.reset()
        np.testing.assert_array_equal(inner.last_action, np.zeros(29))
        next_frame = frame.copy()
        next_frame[6] = 0.3
        inner._update_history(frame)
        np.testing.assert_allclose(inner._update_history(next_frame), np.concatenate([frame] * 3 + [next_frame]))

    def test_pipeline_start_reset_and_tracking(self):
        pipeline = self.make_pipeline()
        self.addCleanup(pipeline.env.shutdown)
        for _ in range(2):
            pipeline.reset()
            np.testing.assert_allclose(pipeline.env.data.qpos[2], 0.82, atol=1e-6)
            np.testing.assert_allclose(pipeline.env.dof_pos, pipeline.policy.get_init_dof_pos(), atol=1e-6)
            speed = []
            for step in range(500):
                forward_axis = 0.34 if 100 <= step < 300 else 0.0
                obs, _ = pipeline.policy.get_observation(
                    pipeline.env.get_data(),
                    {
                        "KeyboardCtrl": {"keyboard_event": []},
                        "JoystickCtrl": {"axes": {"LeftY": forward_axis, "LeftX": 0.0, "RightX": 0.0}},
                    },
                )
                target = pipeline.policy.get_pd_target(obs)
                pipeline.env.step(target)
                pipeline.policy.post_step_callback()
                self.assertTrue(np.isfinite(pipeline.env.data.qpos).all())
                self.assertGreater(pipeline.env.data.qpos[2], 0.7)
                self.assertLess(pipeline.env.data.qpos[2], 1.0)
                speed.append(pipeline.env.base_lin_vel[0])
            self.assertGreater(np.mean(speed[200:300]), 0.4)
            self.assertLess(abs(np.mean(speed[400:500])), 0.15)


if __name__ == "__main__":
    unittest.main()
