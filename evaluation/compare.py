# Paired comparison of every policy against closest-by-road, from the episodes.csv that evaluate.py writes.
# Every policy and baseline runs on the same episodes, so each comparison is a difference on identical calls.
# For each policy and severity (overall and per load) it reports the on-time rate, the difference from
# closest-by-road in percentage points, and two 95% intervals:
# ci_seeds is across the 5 training seeds (t, 4 df), showing how much the result depends on the training run.
# ci_episodes is across episodes (t), showing how much it depends on which test episodes were drawn.
# Usage from the repo root: python -m evaluation.compare runs/<evaluation-dir> [more dirs ...]
# It writes paired_summary.csv next to each episodes.csv and prints the critical-call rows.
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

SEVERITIES = ("critical", "urgent", "non_urgent")
REFERENCE = "baseline-closest_road"
KEYS = ["map_id", "load", "seed"]
# two-sided 95% t critical values by degrees of freedom; above 30 df the normal value is within 2%
T_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        15: 2.131, 20: 2.086, 30: 2.042}


def _t_critical(df: int) -> float:
    if df > 30:
        return 1.96 + 2.4 / df   # 2.02 at 40 df, 1.97 at 300
    return T_95[max(key for key in T_95 if key <= df)]


def _t_interval(values: np.ndarray) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return math.nan, math.nan
    half = _t_critical(len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values))
    return values.mean() - half, values.mean() + half


def _rate(frame: pd.DataFrame, severity: str) -> float:
    calls = frame[f"calls_{severity}"].sum()
    return frame[f"on_time_{severity}"].sum() / calls if calls else math.nan


# Policy name shared by a run's seeds, such as "E1-D", "E3-BC" or "E3-BCPPO", or a baseline's name.
def _group_label(row: pd.Series) -> str:
    if row["experiment"] == "baseline":
        return row["model_id"].removeprefix("baseline-")
    match = re.search(r"\d{4}-\d{2}-\d{2}-(.+)-seed\d+-", row["model_id"])
    return match.group(1) if match else f"{row['experiment']}-{row['arm']}"


def summarise(episodes: pd.DataFrame) -> pd.DataFrame:
    episodes = episodes[episodes["checkpoint"].isin(["final_model", "baseline"])].copy()
    episodes["group"] = episodes.apply(_group_label, axis=1)
    reference = episodes[episodes["model_id"] == REFERENCE].set_index(KEYS)
    rows = []
    for load in ["all", *sorted(episodes["load"].unique())]:
        subset = episodes if load == "all" else episodes[episodes["load"] == load]
        ref = reference if load == "all" else reference[reference.index.get_level_values("load") == load]
        for group, frame in subset.groupby("group", sort=False):
            for severity in SEVERITIES:
                ref_rate = _rate(ref, severity)
                per_model = frame.groupby("model_id").apply(lambda f: _rate(f, severity), include_groups=False)
                seed_diffs = (per_model.to_numpy() - ref_rate) * 100
                # per-episode on-time rate, averaged over the group's models, minus the reference's
                calls, on_time = f"calls_{severity}", f"on_time_{severity}"
                per_episode = frame.groupby(KEYS)[[calls, on_time]].sum()
                joined = per_episode.join(ref[[calls, on_time]].add_suffix("_ref"))
                joined = joined[(joined[calls] > 0) & (joined[f"{calls}_ref"] > 0)]
                episode_diffs = (joined[on_time] / joined[calls] - joined[f"{on_time}_ref"] / joined[f"{calls}_ref"]) * 100
                seeds_low, seeds_high = _t_interval(seed_diffs)
                episodes_low, episodes_high = _t_interval(episode_diffs.to_numpy())
                rows.append({
                    "group": group, "load": load, "severity": severity, "n_models": len(per_model),
                    "on_time_rate": per_model.mean(), "reference_rate": ref_rate,
                    "diff_pp": seed_diffs.mean(),
                    "ci_seeds_low_pp": seeds_low, "ci_seeds_high_pp": seeds_high,
                    "n_episodes": len(joined),
                    "ci_episodes_low_pp": episodes_low, "ci_episodes_high_pp": episodes_high,
                })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("evaluation_dirs", type=Path, nargs="+")
    args = parser.parse_args()
    for directory in args.evaluation_dirs:
        summary = summarise(pd.read_csv(directory / "episodes.csv"))
        summary.to_csv(directory / "paired_summary.csv", index=False, float_format="%.4f")
        critical = summary[(summary["severity"] == "critical") & (summary["load"] == "all")]
        print(f"== {directory}")
        print(critical.drop(columns=["severity", "load"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
