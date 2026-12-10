from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from torch.nn import functional as F

from agent.smdp import DEFAULT_GAMMA, DT_UNIT_S, POLICY_LAYERS, PrivilegedCriticPolicy, SMDPMaskablePPO, policy_kwargs
from agent.train import BATCH_SIZE, ENTROPY_COEF, GAE_LAMBDA, LEARNING_RATE, N_EPOCHS, N_STEPS, REWARD_NORM_GAMMA
from simulator.agent_interface import contract as C
from simulator.environment.env import DispatchEnv
from simulator.environment.rewards import reward_d

DEFAULT_DECISIONS = 200_000
DATA_SEED_START = 50_000
CRITIC_EPOCHS = 10
DATA_PROGRESS = 20_000


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain a PPO policy on closest-road teacher decisions.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--decisions", type=int, default=DEFAULT_DECISIONS)
    parser.add_argument("--actor-epochs", type=int, default=10)
    parser.add_argument("--critic-epochs", type=int, default=CRITIC_EPOCHS)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if args.decisions <= 0:
        parser.error("--decisions must be positive")
    if args.actor_epochs <= 0 or args.critic_epochs <= 0:
        parser.error("training epochs must be positive")
    return args


def _discounted_returns(rewards: list[float], dts: list[float], gamma: float) -> np.ndarray:
    returns = np.zeros(len(rewards), dtype=np.float32)
    value = 0.0
    for index in reversed(range(len(rewards))):
        value = rewards[index] + gamma ** (dts[index] / DT_UNIT_S) * value
        returns[index] = value
    return returns


def _collect_teacher_data(decisions: int, seed: int, gamma: float) -> tuple[np.ndarray, np.ndarray, int]:
    maps = sorted(Path("data/maps/train").glob("*.json"))
    if not maps:
        raise FileNotFoundError("No training maps found under data/maps/train")
    env = DispatchEnv(maps=maps, loads=C.LOADS, reward_fn=reward_d)
    feature_chunks = []
    return_chunks = []
    total_decisions = 0
    episode_index = 0
    next_progress = DATA_PROGRESS
    while total_decisions < decisions:
        obs, info = env.reset(seed=DATA_SEED_START + seed * 1_000_000 + episode_index)
        episode_index += 1
        policy_obs, critic_obs, rewards, dts = [], [], [], []
        done = False
        while not done:
            mask = env.action_masks()
            if not mask[0] or info["closest_road"] != 0:
                raise RuntimeError("Closest-road teacher action 0 must be legal at every dispatch decision")
            policy_obs.append(obs["policy"])
            critic_obs.append(obs["critic"])
            obs, reward, terminated, truncated, info = env.step(0)
            rewards.append(float(reward))
            dts.append(float(info["dt"]))
            done = terminated or truncated
        policy_array = np.asarray(policy_obs, dtype=np.float32)
        critic_array = np.asarray(critic_obs, dtype=np.float32)
        feature_chunks.append(np.concatenate((policy_array, critic_array), axis=1))
        return_chunks.append(_discounted_returns(rewards, dts, gamma))
        total_decisions += len(policy_obs)
        if total_decisions >= next_progress:
            print(f"Collected {min(total_decisions, decisions)}/{decisions} teacher decisions", flush=True)
            next_progress += DATA_PROGRESS
    features = np.concatenate(feature_chunks, axis=0)
    returns = np.concatenate(return_chunks, axis=0)
    return features, returns, episode_index


def _policy_logits(policy, features: th.Tensor) -> th.Tensor:
    latent = policy.mlp_extractor.forward_actor(features)
    return policy.action_net(latent)


def _critic_values(policy, features: th.Tensor) -> th.Tensor:
    latent = policy.mlp_extractor.forward_critic(features)
    return policy.value_net(latent).flatten()


def _train_actor(model: SMDPMaskablePPO, features: np.ndarray, decisions: int, epochs: int, seed: int) -> dict:
    policy_features = th.as_tensor(features[:decisions, :C.POLICY_DIM], dtype=th.float32)
    labels = th.zeros(decisions, dtype=th.long)
    permutation = np.random.default_rng(seed).permutation(decisions)
    split = max(1, int(decisions * 0.9))
    train_indices = th.as_tensor(permutation[:split], dtype=th.long)
    validation_indices = th.as_tensor(permutation[split:], dtype=th.long)
    if validation_indices.numel() == 0:
        validation_indices = train_indices[:1]
    optimizer = th.optim.Adam(
        list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters()),
        lr=LEARNING_RATE,
    )
    generator = th.Generator().manual_seed(seed)
    losses = []
    for _ in range(epochs):
        order = train_indices[th.randperm(train_indices.numel(), generator=generator)]
        for start in range(0, order.numel(), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            logits = _policy_logits(model.policy, policy_features[batch])
            loss = F.cross_entropy(logits, labels[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
    with th.no_grad():
        validation_logits = _policy_logits(model.policy, policy_features[validation_indices])
        validation_loss = float(F.cross_entropy(validation_logits, labels[validation_indices]))
        validation_accuracy = float((validation_logits.argmax(dim=1) == labels[validation_indices]).float().mean())
    return {
        "actor_examples": decisions,
        "actor_epochs": epochs,
        "actor_training_loss": float(np.mean(losses)),
        "actor_validation_loss": validation_loss,
        "actor_validation_accuracy": validation_accuracy,
    }


def _train_critic(model: SMDPMaskablePPO, features: np.ndarray, returns: np.ndarray, epochs: int, seed: int) -> dict:
    critic_scale = max(float(np.std(returns)), 1.0)
    training_env = model.get_env()
    if not isinstance(training_env, VecNormalize):
        raise TypeError("BC critic warmup requires a VecNormalize training environment")
    training_env.ret_rms.mean = 0.0
    training_env.ret_rms.var = critic_scale**2
    tensors = th.as_tensor(features, dtype=th.float32)
    targets = th.as_tensor(returns / critic_scale, dtype=th.float32)
    optimizer = th.optim.Adam(
        list(model.policy.mlp_extractor.value_net.parameters()) + list(model.policy.value_net.parameters()),
        lr=LEARNING_RATE,
    )
    generator = th.Generator().manual_seed(seed + 1)
    order_size = tensors.shape[0]
    losses = []
    for _ in range(epochs):
        order = th.randperm(order_size, generator=generator)
        for start in range(0, order_size, BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            values = _critic_values(model.policy, tensors[batch])
            loss = F.mse_loss(values, targets[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
    return {
        "critic_examples": int(order_size),
        "critic_epochs": epochs,
        "critic_return_scale": critic_scale,
        "critic_warmup_mse": float(np.mean(losses)),
    }


def main() -> None:
    args = _arguments()
    run_dir = args.run_dir or Path("runs") / f"{date.today().isoformat()}-E3-BC-seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=False)
    gamma = DEFAULT_GAMMA
    maps = sorted(Path("data/maps/train").glob("*.json"))
    config = {
        "experiment": "E3-BC",
        "arm": "D",
        "seed": args.seed,
        "decisions": args.decisions,
        "teacher": "closest-road",
        "teacher_action": 0,
        "reward_arm": "D",
        "gamma": gamma,
        "gamma_unit_seconds": DT_UNIT_S,
        "training_maps": [str(path) for path in maps],
        "loads": C.LOADS,
        "contract_version": C.CONTRACT_VERSION,
        "policy_layers": list(POLICY_LAYERS),
        "policy_activation": "tanh",
        "critic_epochs": args.critic_epochs,
        "actor_epochs": args.actor_epochs,
        "actor_learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "critic_return_discount": "gamma ** (dt / 240)",
        "data_seed_start": DATA_SEED_START + args.seed * 1_000_000,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    started = time.monotonic()
    features, returns, episodes = _collect_teacher_data(args.decisions, args.seed, gamma)
    if features.shape[0] < args.decisions:
        raise RuntimeError(f"Collected only {features.shape[0]} decisions")
    base_env = DummyVecEnv([
        lambda: Monitor(DispatchEnv(maps=maps, loads=C.LOADS, reward_fn=reward_d))
    ])
    vec_env = VecNormalize(base_env, norm_obs=False, norm_reward=True, gamma=REWARD_NORM_GAMMA)
    th.manual_seed(args.seed)
    model = SMDPMaskablePPO(
        PrivilegedCriticPolicy,
        vec_env,
        seed=args.seed,
        gamma=gamma,
        policy_kwargs=policy_kwargs(),
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        n_epochs=N_EPOCHS,
        learning_rate=LEARNING_RATE,
        gae_lambda=GAE_LAMBDA,
        ent_coef=ENTROPY_COEF,
        verbose=0,
    )
    actor_metrics = _train_actor(model, features, args.decisions, args.actor_epochs, args.seed)
    critic_metrics = _train_critic(model, features, returns, args.critic_epochs, args.seed)
    if actor_metrics["actor_validation_accuracy"] < 0.99:
        raise RuntimeError(f"BC actor did not learn the closest-road teacher: {actor_metrics}")
    model.save(run_dir / "final_model")
    vec_env.save(run_dir / "vecnormalize.pkl")
    metrics = {
        **actor_metrics,
        **critic_metrics,
        "teacher_decisions_requested": args.decisions,
        "critic_trajectory_decisions": int(features.shape[0]),
        "teacher_episodes": episodes,
        "elapsed_seconds": time.monotonic() - started,
    }
    (run_dir / "bc_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({"run_dir": str(run_dir), **metrics}, indent=2), flush=True)
    vec_env.close()


if __name__ == "__main__":
    main()
