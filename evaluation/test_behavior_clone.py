import unittest

import numpy as np

from evaluation.behavior_clone import _discounted_returns, _teacher_action
from evaluation.test_compare import _obs


class TestBehaviorClone(unittest.TestCase):
    def test_returns_discount_using_elapsed_simulation_time(self):
        returns = _discounted_returns([1.0, 2.0], [240.0, 480.0], 0.99)

        np.testing.assert_allclose(returns, [1.0 + 0.99 * 2.0, 2.0])

    def test_coverage_teacher_follows_the_coverage_rule(self):
        mask = np.array([True, True, True, False, False, False, False])
        obs = _obs(2, [5, 5, 5, 0, 0, 0], [0.3, 0.0, 0.1, 0, 0, 0])

        self.assertEqual(_teacher_action("coverage-rule", obs, mask, {"closest_road": 0}), 1)
        self.assertEqual(_teacher_action("closest-road", obs, mask, {"closest_road": 0}), 0)


if __name__ == "__main__":
    unittest.main()
