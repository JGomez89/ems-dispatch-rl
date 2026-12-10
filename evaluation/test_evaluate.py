import unittest
from unittest.mock import patch

from evaluation.evaluate import _arguments, _metrics, _scenarios


class TestEvaluationMetrics(unittest.TestCase):
    def test_surge_rate_preserves_forecast(self):
        from simulator.engine.sim import Sim
        sim = Sim.__new__(Sim)
        sim.load, sim.start_hour, sim.surge_hour = 0.4, 0, 6
        for t in (21599, 21600, 25199, 25200):
            self.assertAlmostEqual(sim.actual_lam(t), sim.lam(t) * (2 if 21600 <= t < 25200 else 1))

    def test_seed_range_cli_options_parse(self):
        with patch("sys.argv", ["evaluate", "--seed-start", "20000", "--seed-count", "5"]):
            args = _arguments()

        self.assertEqual(args.seed_start, 20_000)
        self.assertEqual(args.seed_count, 5)

    def test_scenario_seeds_can_be_changed_for_validation(self):
        _, scenarios = _scenarios(2, range(20_000, 20_002))

        self.assertEqual(scenarios, [(0, 0.4, 20_000), (0, 0.4, 20_001)])

    def test_metrics_use_post_warmup_calls_and_exclude_queued_decisions(self):
        records = [
            {"t_call": 3500, "severity": 0, "zone": 0, "T": 100, "closest_road": 1, "unit": 1, "held": False},
            {"t_call": 3600, "severity": 0, "zone": 0, "T": 200, "closest_road": 3, "unit": 3, "held": False},
            {"t_call": 3700, "severity": 0, "zone": 0, "T": 300, "closest_road": 3, "unit": 5, "held": False},
            {"t_call": 3800, "severity": 1, "zone": 1, "T": 500, "closest_road": -1, "unit": -1, "held": False},
            {"t_call": 3900, "severity": 2, "zone": 1, "T": 1300, "closest_road": 2, "unit": 2, "held": True},
        ]

        result = _metrics(records)

        self.assertEqual(result["call_count"], 4)
        self.assertEqual(result["on_time_rate_critical"], 0.5)
        self.assertEqual(result["on_time_rate_urgent"], 1.0)
        self.assertEqual(result["mean_lateness_s"], 32.5)
        self.assertEqual(result["nonclosest_decisions"], 2)
        self.assertEqual(result["nonclosest_rate"], 0.5)
        self.assertEqual(result["hold_decisions"], 1)
        self.assertAlmostEqual(result["teacher_agreement"], 1 / 3)
        self.assertAlmostEqual(result["hold_rate"], 1 / 3)
        self.assertEqual(result["worst_zone_late_rate"], 0.5)
        self.assertEqual(result["zone_late_rate_spread"], 0.0)


if __name__ == "__main__":
    unittest.main()
