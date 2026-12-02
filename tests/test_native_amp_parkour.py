import json
import unittest

import numpy as np

from robojudo.config import cfg_registry
from robojudo.environment import MujocoEnv
from robojudo.pipeline.rl_pipeline import PolicyWrapper
from robojudo.utils.util_func import get_gravity_orientation


class TestNativeAmpParkour(unittest.TestCase):
    def test_pelvis_frames_normalizer_and_depth_inference(self):
        cfg = cfg_registry.get("g1_amp_parkour_hybrid_native_amp_shoe_terrain")()
        self.assertTrue(cfg.env.xml.endswith("_shoe.xml"))
        self.assertEqual(cfg.env.xml, cfg.policy.observation_xml)
        self.assertIn("MujocoDepthCtrl", [controller.ctrl_type for controller in cfg.ctrl])
        self.assertFalse(cfg.do_safety_check)
        self.assertEqual(cfg.policy.joystick_command_ranges, ((-0.6, 1.8), (-0.5, 0.5), (-1.2, 1.2)))
        with open(cfg.policy.policy_dir + "/metadata.json") as stream:
            metadata = json.load(stream)
        self.assertEqual(metadata["checkpoint"], "model_36000.pt")
        self.assertTrue(metadata["native_amp_actor"])
        self.assertEqual(metadata["runtime_normalizer_source_ranges"], [[5376, 5760], [768, 5376]])
        cfg.env.headless = True
        cfg.env.visualize_extras = False
        cfg.env.random_heading = False
        env = MujocoEnv(cfg.env)
        self.addCleanup(env.shutdown)
        policy = PolicyWrapper(cfg.policy, cfg.env.dof, "cpu")
        state = policy.get_init_state()
        state["dof_pos"][:3] = [0.15, -0.1, 0.2]
        state["dof_vel"][:3] = [0.4, -0.2, 0.3]
        env.set_state(**state)
        policy.reset()
        depth = np.full((8, 18, 32), 0.5, dtype=np.float32)
        commands = np.array([0.8, 0.1, -0.2], dtype=np.float32)
        ctrl = {"depth_history": depth, "parkour_command_override": commands}
        observation, extras = policy.get_observation(env.get_data(), ctrl)
        frame = np.concatenate(
            [
                env.data.sensor("imu_ang_vel").data,
                get_gravity_orientation(env.data.body("pelvis").xquat[[1, 2, 3, 0]]),
                commands,
                state["dof_pos"] - policy.default_dof_pos,
                state["dof_vel"],
                np.zeros(29),
            ]
        )
        np.testing.assert_allclose(observation[:384], np.tile(frame, 4), atol=1e-6)
        np.testing.assert_array_equal(observation[384:], depth.ravel())
        self.assertEqual(extras["depth_source"], "depth_history")
        inner = policy.policy
        self.assertEqual(inner.obs_mean.shape, (4992,))
        normalized = (observation - inner.obs_mean) / (inner.obs_std + inner.obs_eps)
        latent = inner.depth_encoder.run(None, {inner.depth_input_name: normalized[384:].reshape(1, 8, 18, 32)})[0]
        expected = inner.actor.run(
            None, {inner.actor_input_name: np.concatenate([normalized[:384][None], latent], axis=1)}
        )[0].ravel()
        action = inner.get_action(observation)
        np.testing.assert_allclose(action, expected * inner.action_scales, atol=1e-6)
        changed_depth = observation.copy()
        changed_depth[384:] = 0.8
        inner.reset()
        self.assertGreater(float(np.max(np.abs(inner.get_action(changed_depth) - action))), 1e-5)
        inner.reset()
        obs_after_reset, _ = inner.get_observation(env.get_data(), ctrl)
        np.testing.assert_array_equal(obs_after_reset, observation)


if __name__ == "__main__":
    unittest.main()
