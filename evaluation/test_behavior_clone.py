import unittest

import numpy as np

from evaluation.behavior_clone import _discounted_returns


class TestBehaviorClone(unittest.TestCase):
    def test_returns_discount_using_elapsed_simulation_time(self):
        returns = _discounted_returns([1.0, 2.0], [240.0, 480.0], 0.99)

        np.testing.assert_allclose(returns, [1.0 + 0.99 * 2.0, 2.0])


if __name__ == "__main__":
    unittest.main()
