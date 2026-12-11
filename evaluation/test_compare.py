import unittest

import numpy as np
import pandas as pd

from evaluation.compare import summarise
from evaluation.evaluate import _scenarios, _surge_window, coverage_rule_action
from simulator import simulator_config as cfg
from simulator.agent_interface import contract as C


def _obs(severity, slack, coverage_lost):
    policy = np.zeros(C.POLICY_DIM, np.float32)
    policy[C.OBS_SLICES["severity"].start + severity] = 1.0
    for slot, (s, c) in enumerate(zip(slack, coverage_lost)):
        policy[slot * C.UNIT_DIM + C.UNIT_FIELDS["slack"]] = s
        policy[slot * C.UNIT_DIM + C.UNIT_FIELDS["coverage_lost"]] = c
    return {"policy": policy}


class TestSurgeWindow(unittest.TestCase):
    def test_keeps_surge_hour_and_the_hour_after(self):
        records = [{"t_call": t} for t in (3599, 10800, 14000, 18000)]

        self.assertEqual([r["t_call"] for r in _surge_window(records, 3)], [10800, 14000])
        self.assertEqual(_surge_window(records, None), records)


class TestCoverageRule(unittest.TestCase):
    mask = np.array([True, True, True, False, False, False, False])

    def test_critical_call_gets_closest_unit(self):
        obs = _obs(0, [5, 5, 5, 0, 0, 0], [0.3, 0.0, 0.1, 0, 0, 0])
        self.assertEqual(coverage_rule_action(obs, self.mask), 0)

    def test_other_calls_keep_coverage_when_there_is_time(self):
        obs = _obs(2, [5, 5, 5, 0, 0, 0], [0.3, 0.0, 0.1, 0, 0, 0])
        self.assertEqual(coverage_rule_action(obs, self.mask), 1)

    def test_units_without_spare_time_are_skipped(self):
        obs = _obs(1, [5, 0.5, 5, 0, 0, 0], [0.3, 0.0, 0.1, 0, 0, 0])
        self.assertEqual(coverage_rule_action(obs, self.mask), 2)

    def test_holds_only_when_no_unit_is_free(self):
        obs = _obs(2, [0] * 6, [0] * 6)
        no_free = np.array([False] * 6 + [True])
        self.assertEqual(coverage_rule_action(obs, no_free), cfg.HOLD_ACTION)


class TestHeldoutScenarios(unittest.TestCase):
    def test_heldout_split_uses_heldout_maps(self):
        maps, _ = _scenarios(1, range(10_000, 10_001), "heldout")
        self.assertTrue(all("heldout" in str(path) for path in maps))
        self.assertEqual(len(maps), 10)


class TestPairedSummary(unittest.TestCase):
    def test_difference_is_measured_on_the_same_episodes(self):
        rows = []
        for seed, (ref_hits, agent_hits) in enumerate([(5, 6), (4, 6)]):
            for model, experiment, arm, hits in (("baseline-closest_road", "baseline", "", ref_hits),
                                                 ("run-a", "E1", "D", agent_hits)):
                rows.append({"model_id": model, "experiment": experiment, "arm": arm, "training_seed": 0,
                             "checkpoint": "baseline" if experiment == "baseline" else "final_model",
                             "map_id": 0, "load": 0.4, "seed": seed,
                             "calls_critical": 10, "on_time_critical": hits, "calls_urgent": 0, "on_time_urgent": 0,
                             "calls_non_urgent": 0, "on_time_non_urgent": 0})
        summary = summarise(pd.DataFrame(rows))
        agent = summary[(summary.group == "E1-D") & (summary.severity == "critical") & (summary.load == "all")].iloc[0]
        self.assertAlmostEqual(agent.on_time_rate, 0.6)
        self.assertAlmostEqual(agent.reference_rate, 0.45)
        self.assertAlmostEqual(agent.diff_pp, 15.0)
        self.assertEqual(agent.n_episodes, 2)


if __name__ == "__main__":
    unittest.main()
