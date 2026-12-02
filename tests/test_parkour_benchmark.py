import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "parkour_benchmark", Path(__file__).resolve().parents[1] / "scripts/evaluate_g1_parkour_weights.py"
)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)
make_config = benchmark.make_config
summarize = benchmark.summarize


class TestParkourBenchmark(unittest.TestCase):
    def test_export_contracts_and_official_joint_mapping(self):
        from robojudo.tools.dof import DoFAdapter

        official, _, _ = make_config("official")
        legacy, _, _ = make_config("model_57000_onnx")
        hybrid, _, _ = make_config("2026-10-28_15-22-32_10-28-tunecurriculum")
        self.assertFalse(official.policy.use_policy_normalizer)
        self.assertTrue(legacy.policy.use_policy_normalizer)
        self.assertNotEqual(official.policy.obs_dof.joint_names, official.env.dof.joint_names)
        adapter = DoFAdapter(official.policy.action_dof.joint_names, official.env.dof.joint_names)
        mapped = adapter.fit(official.policy.action_scales)
        self.assertEqual(list(mapped), legacy.policy.action_scales)
        index = legacy.policy.action_dof.joint_names.index("left_hip_pitch_joint")
        self.assertNotEqual(legacy.policy.action_scales[index], hybrid.policy.action_scales[index])

    def test_fallen_smooth_policy_does_not_win_ranking(self):
        def result(alive):
            return {
                "episodes": [
                    {
                        "scenario": scenario,
                        "success": alive,
                        "velocity_rmse": [0.1, 0.1, 0.1] if alive else [0, 0, 0],
                        "action_delta_squared": 0.1 if alive else 0,
                        "target_rate_rad_s": 1.0 if alive else 0,
                    }
                    for scenario in ("course", "obstacles", "tracking", "push", "fall")
                ]
            }

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "results.json").write_text(json.dumps({"alive": result(True), "fallen": result(False)}))
            rows = summarize(output)
            self.assertEqual(rows[0]["weight"], "alive")
            self.assertEqual(rows[1]["score"], 0)
            self.assertTrue((output / "ranking.csv").is_file())


if __name__ == "__main__":
    unittest.main()
