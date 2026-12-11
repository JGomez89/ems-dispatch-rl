# How often real SF hours see a surge like the one in E4 (call rate doubled for one hour).
# Usage from the repo root: python -m data.surge_check
# Reads data/raw/datasf_medical_2025.csv and writes data/surge_check.json.
import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/datasf_medical_2025.csv")
OUT = Path("data/surge_check.json")
THRESHOLDS = (1.25, 1.5, 2.0)
POISSON_DRAWS = 200


def hourly_counts() -> pd.Series:
    df = pd.read_csv(RAW, usecols=["call_number", "received_dttm"], dtype=str)
    received = pd.to_datetime(df.groupby("call_number").received_dttm.first(), errors="coerce").dropna()
    hours = received.dt.floor("h")
    full = pd.date_range(hours.min(), hours.max(), freq="h")
    return hours.value_counts().reindex(full, fill_value=0).sort_index()


# Expected calls for each hour: the 2025 mean for the same hour of day and day of week.
def expected_counts(counts: pd.Series) -> pd.Series:
    key = [counts.index.day_of_week, counts.index.hour]
    return counts.groupby(key).transform("mean")


def share_above(ratio: np.ndarray, threshold: float) -> float:
    return float(np.mean(ratio >= threshold))


def main() -> None:
    counts = hourly_counts()
    expected = expected_counts(counts)
    ratio = (counts / expected).to_numpy()
    rng = np.random.default_rng(0)
    # The same comparison if hourly counts were pure Poisson noise around the expected rate.
    poisson_ratio = rng.poisson(np.tile(expected.to_numpy(), (POISSON_DRAWS, 1))) / expected.to_numpy()
    # A 2 x 2 mi map patch gets about 3 calls an hour, so the same test at that scale is mostly noise.
    patch_scale = 3.0 / counts.mean()
    patch_ratio = rng.poisson(np.tile(expected.to_numpy() * patch_scale, (POISSON_DRAWS, 1))) / (
        expected.to_numpy() * patch_scale
    )
    top = (counts / expected).sort_values(ascending=False).head(5)
    result = {
        "hours": int(len(counts)),
        "mean_calls_per_hour": round(float(counts.mean()), 2),
        "variance_to_mean": round(float(((counts - expected) ** 2).mean() / counts.mean()), 2),
        "citywide_share_of_hours": {str(t): round(share_above(ratio, t), 5) for t in THRESHOLDS},
        "poisson_noise_share_of_hours": {str(t): round(share_above(poisson_ratio, t), 5) for t in THRESHOLDS},
        "patch_scale_poisson_share_of_hours": {str(t): round(share_above(patch_ratio, t), 4) for t in THRESHOLDS},
        "largest_hours": [
            {"hour": str(hour), "calls": int(counts[hour]), "expected": round(float(expected[hour]), 1),
             "ratio": round(float(value), 2)}
            for hour, value in top.items()
        ],
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
