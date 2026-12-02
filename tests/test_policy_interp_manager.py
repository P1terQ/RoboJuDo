import unittest

import numpy as np

from robojudo.pipeline.rl_loco_mimic_pipeline import PolicyInterpManager
from robojudo.utils.step_timer import StepTimer


class _FakeEnv:
    def __init__(self):
        self.dof_pos = np.zeros(3, dtype=np.float32)


class TestPolicyInterpManager(unittest.TestCase):
    def _make_manager(self):
        manager = PolicyInterpManager.__new__(PolicyInterpManager)
        manager.env = _FakeEnv()
        manager.timer = StepTimer()
        manager.interp_state = manager.InterpState.IDLE
        manager.interp_pbar = None
        manager.interp_callback_start = None
        manager.interp_callback_end = None
        manager.override_dof_pos = manager.env.dof_pos.copy()
        return manager

    @staticmethod
    def _tick_interpolation(manager, steps: int):
        for _ in range(steps):
            manager.timer.tick()
            manager._interpolate_step()

    def test_zero_end_delay_finishes_transition(self):
        manager = self._make_manager()
        target = np.ones(3, dtype=np.float32)
        callback_calls = []

        manager._interpolate_init(
            get_target_pos=lambda: target,
            durations=[0, 3, 0],
            callback_end=lambda: callback_calls.append("end"),
        )
        self._tick_interpolation(manager, steps=5)

        self.assertEqual(["end"], callback_calls)
        self.assertEqual(manager.InterpState.IDLE, manager.interp_state)
        np.testing.assert_allclose(target, manager.override_dof_pos)


if __name__ == "__main__":
    unittest.main()
