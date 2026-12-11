from __future__ import annotations

import argparse
import csv
import io
import json
import math
import tempfile
import time
from contextlib import nullcontext
from datetime import date
from pathlib import Path

import torch as th
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from agent.smdp import DT_UNIT_S, POLICY_LAYERS, PrivilegedCriticPolicy, SMDPMaskablePPO, policy_kwargs
from simulator.agent_interface import contract as C
from simulator.environment.env import DispatchEnv
from simulator.environment.rewards import reward_a, reward_b, reward_c, reward_d

REWARDS = {"A": reward_a, "B": reward_b, "C": reward_c, "D": reward_d}
N_STEPS = 512
BATCH_SIZE = 64
N_EPOCHS = 10
LEARNING_RATE = 3e-4
GAE_LAMBDA = 0.95
ENTROPY_COEF = 0.01
REWARD_NORM_GAMMA = 1.0


class TimeCheckpointCallback(BaseCallback):
    def __init__(self, run_dir: Path, interval_s: float):
        super().__init__()
        self.run_dir = run_dir
        self.interval_s = interval_s
        self.last_save = time.monotonic()

    def _on_step(self) -> bool:
        now = time.monotonic()
        if now - self.last_save >= self.interval_s:
            path = self.run_dir / f"checkpoint_{self.num_timesteps}"
            self.model.save(path)
            if isinstance(self.training_env, VecNormalize):
                self.training_env.save(self.run_dir / "vecnormalize.pkl")
            self.last_save = now
        return True


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=REWARDS, default="D")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--entropy-coef", type=float, default=ENTROPY_COEF)
    parser.add_argument("--initial-logit-scale", type=float, default=1.0)
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument("--n-steps", type=int, default=N_STEPS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--checkpoint-minutes", type=float, default=30.0)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init-from", type=Path)
    args = parser.parse_args()
    if args.resume and args.init_from:
        parser.error("--resume and --init-from cannot be used together")
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if not 0 < args.gamma <= 1:
        parser.error("--gamma must be in (0, 1]")
    if args.entropy_coef < 0:
        parser.error("--entropy-coef must be non-negative")
    if not 0 < args.initial_logit_scale <= 1:
        parser.error("--initial-logit-scale must be in (0, 1]")
    if not args.init_from and args.initial_logit_scale != 1.0:
        parser.error("--initial-logit-scale requires --init-from")
    if args.checkpoint_minutes <= 0:
        parser.error("--checkpoint-minutes must be positive")
    if args.n_envs <= 0 or args.n_steps <= 0 or args.batch_size <= 0 or args.learning_rate <= 0:
        parser.error("--n-envs, --n-steps, --batch-size and --learning-rate must be positive")
    if (args.n_envs * args.n_steps) % args.batch_size:
        parser.error("--batch-size must divide n_envs * n_steps")
    return args


def _scale_action_logits(action_net: th.nn.Linear, scale: float) -> None:
    with th.no_grad():
        action_net.weight.mul_(scale)
        if action_net.bias is not None:
            action_net.bias.mul_(scale)


def _train_maps() -> list[Path] | None:
    paths = sorted(Path("data/maps/train").glob("*.json"))
    return paths or None


def _latest_checkpoint(run_dir: Path) -> Path:
    checkpoints = list(run_dir.glob("checkpoint_*.zip"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint found in {run_dir}")
    return max(checkpoints, key=lambda path: int(path.stem.removeprefix("checkpoint_")))


def _merge_progress(previous: str, current: str) -> str:
    if not previous.strip():
        return current
    previous_reader = csv.DictReader(io.StringIO(previous))
    current_reader = csv.DictReader(io.StringIO(current))
    fieldnames = list(dict.fromkeys((previous_reader.fieldnames or []) + (current_reader.fieldnames or [])))
    rows = list(previous_reader) + list(current_reader)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def main() -> None:
    args = _arguments()
    if args.init_from and (
        not (args.init_from / "final_model.zip").is_file()
        or not (args.init_from / "vecnormalize.pkl").is_file()
    ):
        raise FileNotFoundError(f"Initial run must contain final_model.zip and vecnormalize.pkl: {args.init_from}")
    init_name = "-initialized" if args.init_from else ""
    run_name = f"{date.today().isoformat()}-ppo-{args.arm}-seed{args.seed}{init_name}"
    run_dir = args.run_dir or Path("runs") / run_name
    if args.resume:
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)

    env = DummyVecEnv([
        lambda: Monitor(DispatchEnv(maps=_train_maps(), loads=C.LOADS, reward_fn=REWARDS[args.arm]))
    ] * args.n_envs)
    env = VecNormalize(env, norm_obs=False, norm_reward=True, gamma=REWARD_NORM_GAMMA)

    config = {
        "arm": args.arm,
        "seed": args.seed,
        "steps": args.steps,
        "gamma": args.gamma,
        "gamma_unit_seconds": DT_UNIT_S,
        "initial_model": str(args.init_from / "final_model.zip") if args.init_from else None,
        "entropy_coefficient": args.entropy_coef,
        "initial_logit_scale": args.initial_logit_scale,
        "loads": C.LOADS,
        "training_maps": [str(path) for path in _train_maps() or []],
        "contract_version": C.CONTRACT_VERSION,
        "policy_layers": list(POLICY_LAYERS),
        "policy_activation": "tanh",
        "n_envs": args.n_envs,
        "env_seed_start": args.seed * args.n_envs,
        "n_steps": args.n_steps,
        "batch_size": args.batch_size,
        "n_epochs": N_EPOCHS,
        "learning_rate": args.learning_rate,
        "gae_lambda": GAE_LAMBDA,
        "reward_normalization_gamma": REWARD_NORM_GAMMA,
    }
    config_path = run_dir / "config.json"
    if args.resume:
        existing_config = json.loads(config_path.read_text())
        legacy_config = dict(config)
        legacy_config.pop("initial_logit_scale")
        legacy_config.pop("n_envs")
        legacy_config.pop("env_seed_start")
        legacy_config["entropy_coefficient"] = ENTROPY_COEF
        legacy_defaults = (
            args.entropy_coef == ENTROPY_COEF and args.initial_logit_scale == 1.0 and args.n_envs == 1
            and args.n_steps == N_STEPS and args.batch_size == BATCH_SIZE and args.learning_rate == LEARNING_RATE
        )
        if existing_config != config and not (legacy_defaults and existing_config == legacy_config):
            raise ValueError(f"Resume config does not match {config_path}")
        previous_progress = (run_dir / "progress.csv").read_text()
        env = VecNormalize.load(run_dir / "vecnormalize.pkl", env)
        env.training = True
        model = SMDPMaskablePPO.load(_latest_checkpoint(run_dir), env=env)
    elif args.init_from:
        initial_model = args.init_from / "final_model.zip"
        initial_vecnormalize = args.init_from / "vecnormalize.pkl"
        env = VecNormalize.load(initial_vecnormalize, env)
        env.training = True
        model = SMDPMaskablePPO.load(initial_model, env=env, custom_objects={
            "n_steps": args.n_steps, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        })
        if not math.isclose(model.gamma, args.gamma):
            raise ValueError(f"Initial model gamma {model.gamma} does not match requested gamma {args.gamma}")
        model.ent_coef = args.entropy_coef
        if args.initial_logit_scale != 1.0:
            _scale_action_logits(model.policy.action_net, args.initial_logit_scale)
        model.set_random_seed(args.seed)
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    else:
        previous_progress = ""
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        model = SMDPMaskablePPO(
            PrivilegedCriticPolicy,
            env,
            seed=args.seed,
            gamma=args.gamma,
            policy_kwargs=policy_kwargs(),
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=N_EPOCHS,
            learning_rate=args.learning_rate,
            gae_lambda=GAE_LAMBDA,
            ent_coef=args.entropy_coef,
            verbose=0,
        )

    if not args.resume:
        # SB3 seeds environment i with seed + i, so with several environments consecutive training seeds would
        # share most of their episodes. Each training seed gets its own block; one environment keeps seed s.
        env.seed(config["env_seed_start"])

    log_directory = tempfile.TemporaryDirectory(prefix="ems-ppo-resume-") if args.resume else nullcontext(str(run_dir))
    with log_directory as logger_dir:
        model.set_logger(configure(logger_dir, ["csv"]))
        callback = TimeCheckpointCallback(run_dir, args.checkpoint_minutes * 60)
        model.learn(args.steps, callback=callback, reset_num_timesteps=not args.resume)
        model.logger.close()
        if args.resume:
            new_progress = (Path(logger_dir) / "progress.csv").read_text()
            progress_path = run_dir / "progress.csv"
            progress_path.write_text(_merge_progress(previous_progress, new_progress))
        model.save(run_dir / "final_model")
        env.save(run_dir / "vecnormalize.pkl")


if __name__ == "__main__":
    main()
