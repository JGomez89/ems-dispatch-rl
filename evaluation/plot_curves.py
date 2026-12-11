# Learning curves: training episode reward vs decisions, mean over seeds, for two sets of runs of one arm.
# Usage from the repo root:
# python -m evaluation.plot_curves --arm D --out runs/steady/learning_curve_D.png "Original settings=runs/2026-12-08-E1-D-seed*" "Steadier settings=runs/steady/2026-12-10-E1-D-seed*"
# The dashed line is closest-by-road's mean episode reward on 300 training episodes (random training map and
# load, as in training), so a curve above it beats the baseline on the training reward.
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from agent.train import REWARDS, _train_maps  # noqa: E402
from simulator.agent_interface import contract as C  # noqa: E402
from simulator.environment.env import DispatchEnv  # noqa: E402

COLORS = ("#257de0", "#f47230")   # categorical slots 1 and 2
GRID = np.linspace(0, 1_000_000, 201)
SMOOTH = 11   # grid points of 5k decisions


def _curve(run_dir: Path) -> np.ndarray:
    progress = pd.read_csv(run_dir / "progress.csv").dropna(subset=["rollout/ep_rew_mean"])
    curve = np.interp(GRID, progress["time/total_timesteps"], progress["rollout/ep_rew_mean"])
    # moving average over SMOOTH grid points (50k decisions), shrinking at the ends
    kernel = np.ones(SMOOTH)
    return np.convolve(curve, kernel, "same") / np.convolve(np.ones_like(curve), kernel, "same")


def _closest_reward(arm: str, episodes: int = 300) -> float:
    env = DispatchEnv(maps=_train_maps(), loads=C.LOADS, reward_fn=REWARDS[arm])
    totals = []
    for seed in range(episodes):
        env.reset(seed=900_000 + seed)
        total, done = 0.0, False
        while not done:
            _, reward, terminated, truncated, _ = env.step(0 if env.action_masks()[0] else 6)
            total += reward
            done = terminated or truncated
        totals.append(total)
    return float(np.mean(totals))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="D")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("groups", nargs=2, help='"Label=glob" for each set of runs')
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    for color, group in zip(COLORS, args.groups):
        label, pattern = group.split("=", 1)
        runs = sorted(Path(path) for path in glob.glob(pattern))
        curves = np.stack([_curve(run) for run in runs])
        mean, sd = curves.mean(axis=0), curves.std(axis=0)
        ax.fill_between(GRID / 1e6, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0)
        ax.plot(GRID / 1e6, mean, color=color, linewidth=2, label=f"{label} ({len(runs)} seeds)")
    baseline = _closest_reward(args.arm)
    ax.axhline(baseline, color="#666666", linewidth=1.2, linestyle="--", label="Closest unit (baseline)")

    ax.set_title(f"Training reward per episode, reward {args.arm}\n50k-decision average, band = ±1 SD over seeds",
                 fontsize=10, color="#191919", loc="left")
    ax.set_xlabel("Dispatch decisions (millions)", fontsize=9, color="#666666")
    ax.set_ylabel("Episode reward", fontsize=9, color="#666666")
    ax.tick_params(colors="#666666", labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_xlim(0, 1)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"closest-unit mean episode reward {baseline:.1f}; wrote {args.out}")


if __name__ == "__main__":
    main()
