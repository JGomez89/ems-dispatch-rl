from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from datetime import datetime
from pathlib import Path

import numpy as np

from agent.smdp import SMDPMaskablePPO
from simulator import simulator_config as cfg
from simulator.agent_interface import contract as C
from simulator.environment.env import DispatchEnv
from simulator.environment.rewards import reward_a, reward_b, reward_c, reward_d

REWARDS = {"A": reward_a, "B": reward_b, "C": reward_c, "D": reward_d}
EVAL_SEEDS = range(10_000, 10_010)
ARM_ORDER = {"D": 0, "A": 1, "B": 2, "C": 3}
SEVERITY_NAMES = tuple(cfg.SEVERITIES)
T_CRITICAL_95_DF4 = 2.7764451051977987

BASE_COLUMNS = (
    "model_id",
    "experiment",
    "arm",
    "training_seed",
    "checkpoint",
    "timesteps",
    "episodes",
    "call_count",
    "nonclosest_decisions",
    "hold_decisions",
)
METRIC_COLUMNS = (
    *(f"on_time_rate_{severity}" for severity in SEVERITY_NAMES),
    *(f"p90_response_s_{severity}" for severity in SEVERITY_NAMES),
    "mean_lateness_s",
    "worst_1pct_wait_s",
    "nonclosest_rate",
    "hold_rate",
    *(f"late_rate_zone_{zone:02d}" for zone in range(16)),
    "worst_zone_late_rate",
    "zone_late_rate_spread",
)
RESULT_COLUMNS = BASE_COLUMNS + METRIC_COLUMNS
EPISODE_COLUMNS = (
    "model_id", "experiment", "arm", "training_seed", "checkpoint", "map_id", "load", "seed",
    *(f"{kind}_{severity}" for severity in SEVERITY_NAMES for kind in ("calls", "on_time")),
)
BASELINES = ("closest_road", "closest_straight", "coverage_rule")
RULE_SLACK = 1.0   # coverage rule: candidates must arrive at least 4 min (1 x 240 s) before the goal


# Reference rule: closest unit for critical calls. For other calls, among free units that arrive with at
# least 4 min to spare, send the one whose absence costs the least coverage.
def coverage_rule_action(obs: dict, mask: np.ndarray) -> int:
    policy = obs["policy"]
    free = [slot for slot in range(cfg.V1_N_UNITS) if mask[slot]]
    if not free:
        return cfg.HOLD_ACTION
    if int(np.argmax(policy[C.OBS_SLICES["severity"]])) == 0:
        return free[0]
    def field(slot: int, name: str) -> float:
        return float(policy[slot * C.UNIT_DIM + C.UNIT_FIELDS[name]])
    spare = [slot for slot in free if field(slot, "slack") >= RULE_SLACK]
    return min(spare, key=lambda slot: field(slot, "coverage_lost")) if spare else free[0]


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PPO runs on the shared E1/E2 scenarios.")
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--run-dir", type=Path, action="append")
    parser.add_argument("--final-only", action="store_true")
    parser.add_argument("--limit-episodes", type=int)
    parser.add_argument("--seed-start", type=int, default=10_000)
    parser.add_argument("--seed-count", type=int, default=10)
    parser.add_argument("--maps", choices=("train", "heldout"), default="train")
    # Doubles the call rate during this episode hour; the policy's demand input stays at the normal forecast.
    parser.add_argument("--surge-hour", type=int)
    args = parser.parse_args()
    if args.limit_episodes is not None and args.limit_episodes <= 0:
        parser.error("--limit-episodes must be positive")
    if args.seed_count <= 0:
        parser.error("--seed-count must be positive")
    if args.surge_hour is not None and not 1 <= args.surge_hour < cfg.EPISODE_HOURS - 1:
        parser.error("--surge-hour must be after the warm-up hour and leave one hour after it")
    return args


def _scenarios(limit: int | None, seeds: range, split: str = "train") -> tuple[list[Path], list[tuple[int, float, int]]]:
    maps = sorted(Path(f"data/maps/{split}").glob("*.json"))
    if not maps:
        raise FileNotFoundError(f"No maps found under data/maps/{split}")
    scenarios = [
        (map_id, float(load), seed)
        for map_id in range(len(maps))
        for load in C.LOADS
        for seed in seeds
    ]
    return maps, scenarios[:limit] if limit is not None else scenarios


def _discover_run_dirs(runs_root: Path, selected: list[Path] | None) -> list[Path]:
    if selected:
        run_dirs = [path if path.is_absolute() else Path.cwd() / path for path in selected]
    else:
        pattern = re.compile(r"-E[12]-([ABCD])-seed([0-4])$")
        run_dirs = sorted(
            path
            for path in runs_root.iterdir()
            if path.is_dir() and pattern.search(path.name)
        )
        found = {
            (json.loads((path / "config.json").read_text())["arm"],
             int(json.loads((path / "config.json").read_text())["seed"]))
            for path in run_dirs
        }
        expected = {("D", seed) for seed in range(5)}
        expected |= {(arm, seed) for arm in "ABC" for seed in range(5)}
        if found != expected:
            missing = sorted(expected - found)
            extra = sorted(found - expected)
            raise ValueError(f"Expected all E1/E2 runs; missing={missing}, extra={extra}")
    if not run_dirs:
        raise FileNotFoundError(f"No E1/E2 run directories found under {runs_root}")
    for run_dir in run_dirs:
        for filename in ("config.json", "final_model.zip", "vecnormalize.pkl"):
            if not (run_dir / filename).is_file():
                raise FileNotFoundError(f"Missing {run_dir / filename}")
        config = json.loads((run_dir / "config.json").read_text())
        if config["arm"] not in REWARDS:
            raise ValueError(f"Unknown reward arm in {run_dir / 'config.json'}")
    return sorted(run_dirs, key=lambda path: (
        ARM_ORDER[json.loads((path / "config.json").read_text())["arm"]],
        int(json.loads((path / "config.json").read_text())["seed"]),
    ))


def _model_specs(run_dirs: list[Path], final_only: bool) -> tuple[list[dict], list[dict]]:
    final_specs, checkpoint_specs = [], []
    for run_dir in run_dirs:
        config = json.loads((run_dir / "config.json").read_text())
        match = re.search(r"-E([123])-", run_dir.name)
        experiment = f"E{match.group(1)}" if match else "custom"
        common = {
            "run_dir": run_dir,
            "arm": config["arm"],
            "seed": int(config["seed"]),
            "experiment": experiment,
        }
        final_specs.append({**common, "checkpoint": "final_model", "path": run_dir / "final_model.zip"})
        if not final_only:
            paths = sorted(
                run_dir.glob("checkpoint_*.zip"),
                key=lambda path: int(path.stem.removeprefix("checkpoint_")),
            )
            checkpoint_specs.extend(
                {**common, "checkpoint": path.stem, "path": path}
                for path in paths
            )
    return final_specs, checkpoint_specs


def _episode_records(
    env: DispatchEnv, scenario: tuple[int, float, int], model=None, baseline: str | None = None, surge_hour=None
) -> list[dict]:
    map_id, load, seed = scenario
    obs, info = env.reset(seed=seed, options={"map_id": map_id, "load": load, "surge_hour": surge_hour})
    done = False
    records = []
    while not done:
        if model is not None:
            action, _ = model.predict(obs, deterministic=True, action_masks=env.action_masks())
            action = int(action)
        elif baseline == "closest_road":
            action = 0 if info["closest_road"] >= 0 else cfg.HOLD_ACTION
        elif baseline == "closest_straight":
            action = info["closest_straight"]
            if action < 0:
                action = cfg.HOLD_ACTION
        elif baseline == "coverage_rule":
            action = coverage_rule_action(obs, env.action_masks())
        else:
            raise ValueError(f"Unsupported baseline: {baseline}")
        obs, _, terminated, truncated, info = env.step(action)
        records.extend(info["calls"])
        done = terminated or truncated
    return records


def _metrics(records: list[dict]) -> dict[str, float | int]:
    scored = [record for record in records if record["t_call"] >= 3600]
    if not scored:
        raise ValueError("No post-warm-up calls were recorded")
    response_times = np.asarray([float(record["T"]) for record in scored])
    severities = np.asarray([int(record["severity"]) for record in scored])
    taus = np.asarray([cfg.REWARD_TAU[int(record["severity"])] for record in scored])
    lateness = np.maximum(0.0, response_times - taus)
    result: dict[str, float | int] = {
        "call_count": len(scored),
        "mean_lateness_s": float(np.mean(lateness)),
        "worst_1pct_wait_s": float(np.percentile(response_times, 99)),
    }
    for severity, name in enumerate(SEVERITY_NAMES):
        selected = response_times[severities == severity]
        if selected.size == 0:
            result[f"on_time_rate_{name}"] = math.nan
            result[f"p90_response_s_{name}"] = math.nan
        else:
            result[f"on_time_rate_{name}"] = float(np.mean(selected <= cfg.REWARD_TAU[severity]))
            result[f"p90_response_s_{name}"] = float(np.percentile(selected, 90))
    direct = [record for record in scored if record["closest_road"] != -1 and not record["held"]]
    decisions = [record for record in scored if record["closest_road"] != -1]
    result["nonclosest_decisions"] = len(direct)
    result["hold_decisions"] = sum(bool(record["held"]) for record in decisions)
    result["nonclosest_rate"] = (
        float(np.mean([record["unit"] != record["closest_road"] for record in direct]))
        if direct else math.nan
    )
    result["hold_rate"] = (
        float(np.mean([bool(record["held"]) for record in decisions]))
        if decisions else math.nan
    )
    zone_rates = []
    for zone in range(16):
        zone_calls = [record for record in scored if int(record["zone"]) == zone]
        rate = (
            float(np.mean([
                float(record["T"]) > cfg.REWARD_TAU[int(record["severity"])]
                for record in zone_calls
            ]))
            if zone_calls else math.nan
        )
        result[f"late_rate_zone_{zone:02d}"] = rate
        if zone_calls:
            zone_rates.append(rate)
    result["worst_zone_late_rate"] = max(zone_rates) if zone_rates else math.nan
    result["zone_late_rate_spread"] = max(zone_rates) - min(zone_rates) if zone_rates else math.nan
    return result


# On-time counts per severity for one episode (post-warm-up calls), for paired comparisons.
def _episode_row(spec: dict, scenario: tuple[int, float, int], records: list[dict]) -> dict:
    map_id, load, seed = scenario
    row = {key: spec[key] for key in ("model_id", "experiment", "arm", "checkpoint")}
    row.update(training_seed=spec["seed"], map_id=map_id, load=load, seed=seed)
    scored = [record for record in records if record["t_call"] >= 3600]
    for severity, name in enumerate(SEVERITY_NAMES):
        times = [float(record["T"]) for record in scored if int(record["severity"]) == severity]
        row[f"calls_{name}"] = len(times)
        row[f"on_time_{name}"] = sum(time <= cfg.REWARD_TAU[severity] for time in times)
    return row


# With a surge, episodes.csv counts only calls in the surge hour and the hour after it, when the backlog clears.
def _surge_window(records: list[dict], surge_hour) -> list[dict]:
    if surge_hour is None:
        return records
    return [record for record in records if surge_hour * 3600 <= record["t_call"] < (surge_hour + 2) * 3600]


def _run_scenarios(env, scenarios, spec, episode_writer, model=None, baseline=None, surge_hour=None) -> list[dict]:
    records = []
    for scenario in scenarios:
        episode = _episode_records(env, scenario, model=model, baseline=baseline, surge_hour=surge_hour)
        episode_writer.writerow(_episode_row(spec, scenario, _surge_window(episode, surge_hour)))
        records.extend(episode)
    return records


def _result_row(spec: dict, episodes: int, records: list[dict], timesteps: int | None) -> dict:
    return {
        "model_id": spec["model_id"],
        "experiment": spec["experiment"],
        "arm": spec["arm"],
        "training_seed": spec["seed"],
        "checkpoint": spec["checkpoint"],
        "timesteps": timesteps if timesteps is not None else "",
        "episodes": episodes,
        **_metrics(records),
    }


def _write_summary(rows: list[dict], output_path: Path) -> None:
    final_rows = [row for row in rows if row["checkpoint"] == "final_model"]
    with output_path.open("w", newline="") as stream:
        fields = ("arm", "metric", "n_seeds", "mean", "ci95_low", "ci95_high")
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for arm in "DABC":
            arm_rows = [row for row in final_rows if row["arm"] == arm]
            if len(arm_rows) != 5:
                continue
            for metric in METRIC_COLUMNS:
                values = [float(row[metric]) for row in arm_rows]
                if not all(math.isfinite(value) for value in values):
                    continue
                mean = statistics.fmean(values)
                half_width = T_CRITICAL_95_DF4 * statistics.stdev(values) / math.sqrt(5)
                writer.writerow({
                    "arm": arm,
                    "metric": metric,
                    "n_seeds": 5,
                    "mean": mean,
                    "ci95_low": mean - half_width,
                    "ci95_high": mean + half_width,
                })


def _evaluate_specs(
    specs: list[dict],
    scenarios: list[tuple[int, float, int]],
    maps: list[Path],
    metrics_writer: csv.DictWriter,
    metrics_stream,
    rows: list[dict],
    episode_writer: csv.DictWriter,
    surge_hour=None,
) -> None:
    for spec in specs:
        env = DispatchEnv(maps=maps, loads=C.LOADS, reward_fn=REWARDS[spec["arm"]])
        model = SMDPMaskablePPO.load(spec["path"], device="cpu")
        spec["model_id"] = f"{spec['run_dir'].name}-{spec['checkpoint']}"
        records = _run_scenarios(env, scenarios, spec, episode_writer, model=model, surge_hour=surge_hour)
        row = _result_row(spec, len(scenarios), records, int(model.num_timesteps))
        metrics_writer.writerow(row)
        metrics_stream.flush()
        rows.append(row)
        print(
            f"Evaluated {spec['model_id']}: {row['call_count']} scored calls, "
            f"{row['episodes']} episodes",
            flush=True,
        )


def main() -> None:
    args = _arguments()
    runs_root = args.runs_root.resolve()
    run_dirs = _discover_run_dirs(runs_root, args.run_dir)
    final_specs, checkpoint_specs = _model_specs(run_dirs, args.final_only)
    eval_seeds = range(args.seed_start, args.seed_start + args.seed_count)
    maps, scenarios = _scenarios(args.limit_episodes, eval_seeds, args.maps)
    output_dir = args.output_dir or runs_root / f"evaluation-{datetime.now().date().isoformat()}"
    output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "created_at": datetime.now().astimezone().isoformat(),
        "protocol": "E1/E2, warm-up calls excluded, deterministic policy inference",
        "map_split": args.maps,
        "surge_hour": args.surge_hour,
        "episodes_csv_window": "all scored calls" if args.surge_hour is None else "surge hour and the hour after",
        "maps": [str(path) for path in maps],
        "loads": list(C.LOADS),
        "evaluation_seeds": list(eval_seeds),
        "scenario_count": len(scenarios),
        "complete_protocol": (
            args.seed_start == 10_000
            and args.seed_count == 10
            and len(scenarios) == len(maps) * len(C.LOADS) * 10
        ),
        "run_count": len(run_dirs),
        "final_model_count": len(final_specs),
        "checkpoint_count": len(checkpoint_specs),
        "evaluates_checkpoints": not args.final_only,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    rows = []
    metrics_path = output_dir / "metrics.csv"
    with metrics_path.open("w", newline="") as metrics_stream, \
            (output_dir / "episodes.csv").open("w", newline="") as episode_stream:
        writer = csv.DictWriter(metrics_stream, fieldnames=RESULT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        episode_writer = csv.DictWriter(episode_stream, fieldnames=EPISODE_COLUMNS, lineterminator="\n")
        episode_writer.writeheader()
        for baseline in BASELINES:
            env = DispatchEnv(maps=maps, loads=C.LOADS, reward_fn=reward_d)
            spec = {
                "model_id": f"baseline-{baseline}",
                "experiment": "baseline",
                "arm": "",
                "seed": "",
                "checkpoint": "baseline",
            }
            records = _run_scenarios(env, scenarios, spec, episode_writer, baseline=baseline, surge_hour=args.surge_hour)
            row = _result_row(spec, len(scenarios), records, None)
            writer.writerow(row)
            metrics_stream.flush()
            rows.append(row)
            print(f"Evaluated {baseline}: {row['call_count']} scored calls", flush=True)
        _evaluate_specs(final_specs, scenarios, maps, writer, metrics_stream, rows, episode_writer, args.surge_hour)
        _write_summary(rows, output_dir / "final_arm_summary.csv")
        _evaluate_specs(checkpoint_specs, scenarios, maps, writer, metrics_stream, rows, episode_writer, args.surge_hour)
    _write_summary(rows, output_dir / "final_arm_summary.csv")
    print(f"Evaluation results saved under {output_dir}", flush=True)


if __name__ == "__main__":
    main()
