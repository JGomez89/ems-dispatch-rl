import unittest

import numpy as np
import torch as th
from torch import nn
from gymnasium import spaces

from agent.smdp import DT_UNIT_S, PrivilegedCriticPolicy, SMDPMaskablePPO, SMDPRolloutBuffer, policy_kwargs
from agent.train import _merge_progress, _scale_action_logits
from simulator.environment.env import DispatchEnv
from simulator.environment.rewards import reward_a, reward_b, reward_c


class TestSMDP(unittest.TestCase):
    def test_initial_logit_scaling_softens_action_head(self):
        action_net = nn.Linear(2, 3)
        original_weight = action_net.weight.detach().clone()
        original_bias = action_net.bias.detach().clone()

        _scale_action_logits(action_net, 0.25)

        th.testing.assert_close(action_net.weight, original_weight * 0.25)
        th.testing.assert_close(action_net.bias, original_bias * 0.25)

    def test_progress_merge_preserves_rows(self):
        merged = _merge_progress("step,reward\n1,2\n", "step,reward,loss\n2,3,4\n")
        self.assertEqual(merged, "step,reward,loss\n1,2,\n2,3,4\n")

    def test_gae_uses_elapsed_time(self):
        observation_space = spaces.Dict({
            "policy": spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32),
            "critic": spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32),
        })
        buffer = SMDPRolloutBuffer(2, observation_space, spaces.Discrete(2), gamma=0.9, gae_lambda=0.8)
        dts = [240.0, 480.0]
        rewards = [1.0, 2.0]
        values = [0.5, 0.2]
        for dt, reward, value in zip(dts, rewards, values):
            buffer.next_dt[:] = dt
            buffer.add(
                {"policy": np.zeros((1, 2), np.float32), "critic": np.zeros((1, 1), np.float32)},
                np.zeros((1, 1)),
                np.array([reward]),
                np.array([False]),
                th.tensor([value]),
                th.tensor([0.0]),
                action_masks=np.ones((1, 2), dtype=bool),
            )
        buffer.compute_returns_and_advantage(th.tensor([0.7]), np.array([False]))
        discounts = [0.9 ** (dt / DT_UNIT_S) for dt in dts]
        next_values = [values[1], 0.7]
        advantage = 0.0
        expected = [0.0, 0.0]
        for step in reversed(range(2)):
            delta = rewards[step] + discounts[step] * next_values[step] - values[step]
            advantage = delta + discounts[step] * 0.8 * advantage
            expected[step] = advantage
        np.testing.assert_allclose(buffer.advantages[:, 0], expected, rtol=1e-5)

    def test_actor_cannot_read_critic_features(self):
        env = DispatchEnv()
        model = SMDPMaskablePPO(
            PrivilegedCriticPolicy,
            env,
            n_steps=32,
            batch_size=16,
            seed=0,
            policy_kwargs=policy_kwargs(),
        )
        observation, _ = env.reset(seed=0)
        changed = {
            "policy": observation["policy"].copy(),
            "critic": observation["critic"].copy() + 10,
        }
        tensor_a, _ = model.policy.obs_to_tensor(observation)
        tensor_b, _ = model.policy.obs_to_tensor(changed)
        with th.no_grad():
            logits_a = model.policy.get_distribution(tensor_a).distribution.logits
            logits_b = model.policy.get_distribution(tensor_b).distribution.logits
            value_a = model.policy.predict_values(tensor_a)
            value_b = model.policy.predict_values(tensor_b)
        self.assertTrue(th.allclose(logits_a, logits_b))
        self.assertFalse(th.allclose(value_a, value_b))
        env.close()

    def test_training_records_elapsed_time(self):
        env = DispatchEnv()
        model = SMDPMaskablePPO(
            PrivilegedCriticPolicy,
            env,
            n_steps=32,
            batch_size=16,
            seed=1,
            policy_kwargs=policy_kwargs(),
        )
        model.learn(64)
        self.assertTrue(np.any(model.rollout_buffer.dts > 0))
        env.close()

    def test_reward_arms(self):
        on_time = {"T": 270, "severity": 0}
        late = {"T": 330, "severity": 0}
        self.assertEqual(reward_a(on_time), 1.0)
        self.assertEqual(reward_a(late), 0.0)
        self.assertEqual(reward_b(on_time), 3.0)
        self.assertEqual(reward_c(on_time), 1.0)
        self.assertEqual(reward_c(late), -1.0)


if __name__ == "__main__":
    unittest.main()
