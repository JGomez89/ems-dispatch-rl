from __future__ import annotations

from typing import Any

import numpy as np
import torch as th
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.buffers import MaskableDictRolloutBuffer
from sb3_contrib.common.maskable.policies import MaskableMultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from simulator.agent_interface import contract as C

DT_UNIT_S = 240.0
DEFAULT_GAMMA = 0.99
POLICY_LAYERS = (64, 64)


class PrivilegedFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Dict):
        super().__init__(observation_space, features_dim=C.POLICY_DIM + C.CRITIC_DIM)

    def forward(self, observations: dict[str, th.Tensor]) -> th.Tensor:
        return th.cat((observations["policy"], observations["critic"]), dim=1)


class _SplitActorCritic(nn.Module):
    def __init__(self, n_policy: int, n_features: int, pi_layers: list[int], vf_layers: list[int],
                 activation_fn: type[nn.Module]):
        super().__init__()
        self.n_policy = n_policy

        def build_mlp(n_in: int, sizes: list[int]) -> tuple[nn.Sequential, int]:
            layers: list[nn.Module] = []
            for size in sizes:
                layers.extend((nn.Linear(n_in, size), activation_fn()))
                n_in = size
            return nn.Sequential(*layers), n_in

        self.policy_net, self.latent_dim_pi = build_mlp(n_policy, pi_layers)
        self.value_net, self.latent_dim_vf = build_mlp(n_features, vf_layers)

    def forward(self, features: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        return self.policy_net(features[..., :self.n_policy])

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        return self.value_net(features)


class PrivilegedCriticPolicy(MaskableMultiInputActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("features_extractor_class", PrivilegedFeatureExtractor)
        kwargs.setdefault("share_features_extractor", True)
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        arch = self.net_arch if isinstance(self.net_arch, dict) else {"pi": self.net_arch, "vf": self.net_arch}
        self.mlp_extractor = _SplitActorCritic(
            C.POLICY_DIM,
            self.features_dim,
            arch.get("pi", []),
            arch.get("vf", []),
            self.activation_fn,
        )


class SMDPRolloutBuffer(MaskableDictRolloutBuffer):
    def reset(self) -> None:
        super().reset()
        self.dts = np.zeros((self.buffer_size, self.n_envs), dtype=np.float32)
        self.next_dt = np.zeros(self.n_envs, dtype=np.float32)

    def add(self, *args, **kwargs) -> None:
        self.dts[self.pos] = self.next_dt
        super().add(*args, **kwargs)

    def compute_returns_and_advantage(self, last_values: th.Tensor, dones: np.ndarray) -> None:
        last_values = last_values.clone().cpu().numpy().flatten()
        discounts = self.gamma ** (self.dts / DT_UNIT_S)
        last_gae_lam = 0
        for step in reversed(range(self.buffer_size)):
            if step == self.buffer_size - 1:
                next_non_terminal = 1.0 - dones.astype(np.float32)
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.episode_starts[step + 1]
                next_values = self.values[step + 1]
            discount = discounts[step]
            delta = self.rewards[step] + discount * next_values * next_non_terminal - self.values[step]
            last_gae_lam = delta + discount * self.gae_lambda * next_non_terminal * last_gae_lam
            self.advantages[step] = last_gae_lam
        self.returns = self.advantages + self.values


class SMDPMaskablePPO(MaskablePPO):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("rollout_buffer_class", SMDPRolloutBuffer)
        super().__init__(*args, **kwargs)

    def _update_info_buffer(self, infos: list[dict[str, Any]], dones: np.ndarray | None = None) -> None:
        super()._update_info_buffer(infos, dones)
        if hasattr(self, "rollout_buffer") and isinstance(self.rollout_buffer, SMDPRolloutBuffer):
            self.rollout_buffer.next_dt[:] = [float(info["dt"]) for info in infos]


def policy_kwargs() -> dict[str, Any]:
    return {
        "net_arch": {"pi": list(POLICY_LAYERS), "vf": list(POLICY_LAYERS)},
        "activation_fn": nn.Tanh,
    }
