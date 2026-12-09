"""Check the 20-map set: validate, draw, and run closest-unit on every map.

From the repo root, after `python -m data.make_maps`:
    python -m data.check_maps

1. Loads every map through DispatchEnv (validates it).
2. Draws data/maps/train.png and data/maps/heldout.png.
3. Busy fraction per map at each LAMBDA_BAR rate.
4. Closest-unit on seeds 10000-10009 at every load, calls with t_call >= 3600: on-time rate per severity,
   lateness, no free unit, and how often it falls into the map type's trap.
   Writes data/maps/closest_unit_check.csv.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from simulator import simulator_config as cfg  # noqa: E402
from simulator.agent_interface import contract as C  # noqa: E402
from simulator.environment.env import DispatchEnv  # noqa: E402
from simulator.utils.calibrate import busy_fraction, episodes  # noqa: E402
from simulator.utils.render_env import plot_city  # noqa: E402

MAPS = Path(__file__).resolve().parent / "maps"
EVAL_SEEDS = range(10000, 10010)
WARMUP_S = 3600
CORE_R = 2.5   # data/make_maps.HOTSPOT_CORE_R


def draw(env, split):
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.6))
    for ax, city in zip(axes.flat, env.cities):
        plot_city(city, demand=True, ax=ax)
        ax.set_title(city.name)
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"{split} maps: demand (green), posts (blue, one pip per unit), hospitals (red), "
                 f"blocked (dark), highway (orange)")
    fig.tight_layout()
    out = MAPS / f"{split}.png"
    fig.savefig(out, dpi=80)
    plt.close(fig)
    return out


def trap_regions(city):
    """Node mask of the region served by post 0: the divided district (north of the river) or the hotspot core."""
    G = city.G
    rows, cols = np.divmod(np.arange(city.n), G)
    if city.name.startswith("divided"):
        river = city.blocked[0] // G
        return rows < river
    core_r, core_c = divmod(city.posts[0], G)
    return np.hypot(rows - core_r, cols - core_c) <= CORE_R


def run_closest(env, map_id, load):
    """Closest-unit episodes on the evaluation seeds; per-call rows after the warm-up."""
    city = env.cities[map_id]
    inside = trap_regions(city)
    rows = []
    for seed in EVAL_SEEDS:
        env.reset(seed=seed, options={"map_id": map_id, "load": load})
        done = False
        while not done:
            _, _, done, _, _ = env.step(0)
        special = {u.id for u in env.sim.units if u.post == city.posts[0]}
        for c in env.sim.calls:
            if c.t < WARMUP_S:
                continue
            rows.append(dict(sev=c.sev, T=c.t_first - c.t, no_free=c.closest_road == -1,
                             inside=bool(inside[c.node]), special_unit=c.unit in special))
    return pd.DataFrame(rows)


def score(df, kind):
    sev, T = df["sev"].to_numpy(), df["T"].to_numpy()
    tau = np.array(cfg.REWARD_TAU)[sev]
    out = {f"on_time_{s}": float((T[sev == i] <= tau[sev == i]).mean()) for i, s in enumerate(cfg.SEVERITIES)}
    out["mean_lateness_s"] = float(np.maximum(0, T - tau).mean())
    out["no_free_unit"] = float(df.no_free.mean())
    if kind == "divided":
        out["trap_district_served_from_south"] = float((~df.special_unit[df.inside]).mean())
        out["trap_district_unit_sent_south"] = float(df.special_unit[~df.inside].mean())
    else:
        out["trap_suburb_served_by_core_unit"] = float(df.special_unit[~df.inside].mean())
    return out


def main():
    rows = []
    for split in ("train", "heldout"):
        paths = sorted((MAPS / split).glob("*.json"))
        assert len(paths) == 10, f"{split}: expected 10 maps, found {len(paths)}"
        env = DispatchEnv(maps=paths)
        print(f"{split}: {len(paths)} maps load and validate; drawing -> {draw(env, split)}")
        for map_id, city in enumerate(env.cities):
            kind = city.name.split("_")[0]
            for load in C.LOADS:
                busy = float(np.mean([busy_fraction(s) for s in episodes([city], cfg.LAMBDA_BAR[load], 10)]))
                rows.append(dict(split=split, map=city.name, type=kind, load=load, busy=busy,
                                 **score(run_closest(env, map_id, load), kind)))
    df = pd.DataFrame(rows)
    df.to_csv(MAPS / "closest_unit_check.csv", index=False, float_format="%.4f")

    pd.set_option("display.width", 200, "display.precision", 3)
    cols = ["busy", "on_time_critical", "on_time_urgent", "on_time_non_urgent", "mean_lateness_s", "no_free_unit"]
    print("\nClosest-unit, mean over maps (calls after the first hour, eval seeds 10000-10009):")
    print(df.groupby(["type", "split", "load"])[cols].mean().to_string())
    print("\nTrap frequency under closest-unit:")
    traps = [c for c in df.columns if c.startswith("trap_")]
    print(df.groupby(["type", "split", "load"])[traps].mean().dropna(axis=1, how="all").to_string())
    print("\nBusy fraction per map at each nominal load (calibrated on the default map):")
    print(df.pivot_table(index=["split", "map"], columns="load", values="busy").to_string())
    print(f"\nWrote {MAPS / 'closest_unit_check.csv'}")


if __name__ == "__main__":
    main()
