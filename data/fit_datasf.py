"""Fit the simulator's data-dependent inputs from one year of DataSF medical calls.

Input: data/raw/datasf_medical_<year>.csv from `python -m data.download_datasf` (one row per dispatched unit).
Output: a table of fitted values, cross-checks, a block to paste into simulator/simulator_config.py,
and data/fits_<year>.json.

From the repo root:
    python -m data.fit_datasf                  # 2025
    python -m data.fit_datasf --year 2024

Severity mapping, medical calls only. final_priority is Code 3 (lights and sirens) or Code 2:
    critical   = "Potentially Life-Threatening" and Code 3
    urgent     = "Potentially Life-Threatening" and Code 2, or "Non Life-threatening" and Code 3
    non-urgent = "Non Life-threatening" and Code 2

SEVERITY_SHARES      share of calls per tier.
TRANSPORT_PROB       per tier, share of calls where any unit has a transport_dttm.
HOURLY_WEIGHTS       calls per hour of day (received_dttm), normalised to mean 1.
ON_SCENE_LOGNORMAL   first-arriving ambulance (MEDIC, PRIVATE, BLS) per call: transport_dttm - on_scene_dttm,
                     or available_dttm - on_scene_dttm when not transported.
UNLOAD_LOGNORMAL     same rows: available_dttm - hospital_dttm. Lognormal = (median s, sd of log duration).
ROAD_SPEED_MPH       DataSF has drive times but no start locations. Each engine's station is placed at the
                     median location of its 20 shortest Code 3 responses; speed = Manhattan miles / drive time,
                     median over trips of 0.5-2 mi. The side / main / highway ratio is kept and one scale is
                     fitted so nearest-post drives on the default map match that median.

Dropped: durations <= 60 s or > 4 h, drive times outside 30 s - 1 h.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from simulator import simulator_config as cfg
from simulator.engine.city import City

DATA = Path(__file__).resolve().parent
AMBULANCES = ("MEDIC", "PRIVATE", "BLS")
TIMES = ["received_dttm", "dispatch_dttm", "response_dttm", "on_scene_dttm",
         "transport_dttm", "hospital_dttm", "available_dttm"]
DUR_MIN_S, DUR_MAX_S = 60, 4 * 3600          # service-time rows outside this are timestamp errors
DRIVE_MIN_S, DRIVE_MAX_S = 30, 3600          # drive-time rows outside this are timestamp errors
SPEED_BAND_MI = (0.5, 2.0)                   # trip lengths comparable to the 2 x 2 mi city
STATION_N = 20                               # shortest responses used to place an engine's station
MI_PER_DEG_LAT = 69.05
MI_PER_DEG_LON = 69.17 * np.cos(np.radians(37.77))   # at San Francisco's latitude
REFERENCE_SPEED_MPH = {"side": 15.0, "main": 25.0, "highway": 45.0}   # the proposal's speeds; the fit scales these


def severity(call_type_group, final_priority):
    """0 / 1 / 2 in cfg.SEVERITIES order."""
    code3 = final_priority == "3"
    plt = call_type_group == "Potentially Life-Threatening"
    return np.where(code3 & plt, 0, np.where(code3 | plt, 1, 2))


def load(year):
    path = DATA / "raw" / f"datasf_medical_{year}.csv"
    if not path.exists():
        raise SystemExit(f"{path} missing: run `python -m data.download_datasf --year {year}` first")
    df = pd.read_csv(path, dtype=str)
    for c in TIMES:
        df[c] = pd.to_datetime(df[c])
    df["lat"], df["lon"] = df.lat.astype(float), df.lon.astype(float)
    return df


def seconds(a, b):
    return (b - a).dt.total_seconds()


def lognormal(x):
    #(median_s, sigma) of a lognormal, plus empirical vs fitted p10 / p90 to judge the fit.
    lx = np.log(x)
    med, sig = float(np.exp(lx.mean())), float(lx.std())
    emp = np.percentile(x, [10, 90])
    fit = med * np.exp(sig * np.array([-1.2816, 1.2816]))
    return med, sig, emp, fit


def clean(x, lo, hi, what, report):
    x = x.dropna()
    keep = x[(x > lo) & (x <= hi)]
    report.append(f"{what}: kept {len(keep):,} of {len(x):,} (dropped {len(x) - len(keep):,} outside {lo}-{hi} s)")
    return keep


def fit_calls(df):
    #Call-level values: severity shares, transport probabilities, hourly weights
    calls = df.assign(transported=df.transport_dttm.notna()).groupby("call_number").agg(
        group=("call_type_group", "first"), fp=("final_priority", "first"),
        received=("received_dttm", "first"), transported=("transported", "max"))
    calls["sev"] = severity(calls.group, calls.fp)
    counts = calls.sev.value_counts().reindex(range(3), fill_value=0)
    shares = (counts / counts.sum()).round(3).tolist()
    transport = calls.groupby("sev").transported.mean().reindex(range(3)).round(3).tolist()
    per_hour = calls.received.dt.hour.value_counts().reindex(range(24), fill_value=0)
    hourly = (per_hour / per_hour.mean()).round(3).tolist()
    # earlier mapping: Potentially Life-Threatening Code 2 as non-urgent
    alt = np.where((calls.fp == "2") & (calls.group == "Potentially Life-Threatening"), 2, calls.sev)
    alt_shares = (pd.Series(alt).value_counts(normalize=True).reindex(range(3), fill_value=0)).round(3).tolist()
    return dict(n_calls=len(calls), severity_counts=counts.tolist(), severity_shares=shares,
                transport_prob=transport, transport_overall=round(float(calls.transported.mean()), 3),
                hourly_weights=hourly, calls_per_hour_mean=round(float(len(calls) / (365 * 24)), 2),
                alt_mapping_shares=alt_shares)


def fit_service(df, report):
    #Lognormal on-scene and unload times from the first-arriving ambulance of each call
    amb = df[df.unit_type.isin(AMBULANCES) & df.on_scene_dttm.notna()]
    amb = amb.sort_values("on_scene_dttm").groupby("call_number").first()
    scene = np.where(amb.transport_dttm.notna(), seconds(amb.on_scene_dttm, amb.transport_dttm),
                     seconds(amb.on_scene_dttm, amb.available_dttm))
    scene = clean(pd.Series(scene), DUR_MIN_S, DUR_MAX_S, "on-scene", report)
    unload = clean(seconds(amb.hospital_dttm, amb.available_dttm), DUR_MIN_S, DUR_MAX_S, "unload", report)
    out = {}
    for name, x in (("on_scene", scene), ("unload", unload)):
        med, sig, emp, fit = lognormal(x.to_numpy())
        out[name] = dict(n=len(x), median_s=round(med), sigma=round(sig, 3),
                         p10_p90_empirical_s=emp.round().tolist(), p10_p90_fitted_s=fit.round().tolist())
    turnout = seconds(df.dispatch_dttm, df.response_dttm).dropna()
    out["turnout_median_s"] = float(turnout[turnout >= 0].median())
    return out


def sf_effective_speed(df, report):
    #Median effective Manhattan speed (mph) of Code 3 engine responses of 0.5-2 mi from the estimated station
    e = df[(df.unit_type == "ENGINE") & (df.final_priority == "3") & df.lat.notna()].copy()
    e["drive"] = seconds(e.response_dttm, e.on_scene_dttm)
    e = e.loc[clean(e.drive, DRIVE_MIN_S, DRIVE_MAX_S, "engine Code 3 drive", report).index]
    station = e.sort_values("drive").groupby("unit_id").head(STATION_N).groupby("unit_id")[["lat", "lon"]].median()
    st = station.loc[e.unit_id].to_numpy()
    e["miles"] = np.abs(e.lat - st[:, 0]) * MI_PER_DEG_LAT + np.abs(e.lon - st[:, 1]) * MI_PER_DEG_LON
    band = e[e.miles.between(*SPEED_BAND_MI)]
    mph = band.miles / (band.drive / 3600)
    # drive time = overhead + distance / speed, fitted on binned medians
    b = e[e.miles.between(0.25, 3.0)]
    m = b.groupby((b.miles / 0.25).astype(int)).agg(d=("miles", "median"), t=("drive", "median"))
    slope, overhead = np.polyfit(m.d, m.t, 1)
    return dict(n_engines=len(station), n_trips=len(band), median_mph=round(float(mph.median()), 2),
                iqr_mph=mph.quantile([0.25, 0.75]).round(1).tolist(),
                overhead_s=round(float(overhead)), marginal_mph=round(float(3600 / slope), 1))


def sim_effective_speed():
    """Same statistic in the simulator: demand-weighted nearest-post drives of 0.5-2 mi on the default map,
    at REFERENCE_SPEED_MPH (travel time scales as 1 / speed, so one scale fits). Built at the reference speeds,
    not the config's, so reruns after the config is updated give the same scale."""
    saved, cfg.ROAD_SPEED_MPH = cfg.ROAD_SPEED_MPH, REFERENCE_SPEED_MPH
    try:
        city = City.load(cfg.DEFAULT_MAP)
    finally:
        cfg.ROAD_SPEED_MPH = saved
    T = city.T[city.posts]                                   # (posts, nodes) road seconds
    nearest = T.argmin(0)
    cells = np.flatnonzero(city.demand > 0)
    src = np.array(city.posts)[nearest[cells]]
    miles = np.abs(city.xy[src] - city.xy[cells]).sum(1)
    secs = T.min(0)[cells]
    ok = (miles >= SPEED_BAND_MI[0]) & (miles <= SPEED_BAND_MI[1])
    mph = miles[ok] / (secs[ok] / 3600)
    w = city.demand[cells][ok]
    order = np.argsort(mph)
    return float(mph[order][np.searchsorted(np.cumsum(w[order]) / w.sum(), 0.5)])   # weighted median


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--year", type=int, default=2025)
    args = ap.parse_args()
    df = load(args.year)
    report = []

    calls = fit_calls(df)
    service = fit_service(df, report)
    sf = sf_effective_speed(df, report)
    sim_mph = sim_effective_speed()
    scale = sf["median_mph"] / sim_mph
    speeds = {k: round(v * scale, 1) for k, v in REFERENCE_SPEED_MPH.items()}

    fits = dict(source="DataSF nuek-vuh3, medical calls (Potentially Life-Threatening, Non Life-threatening)",
                year=args.year, **calls, **service, sf_speed=sf,
                sim_mph_at_reference_speeds=round(sim_mph, 2), speed_scale=round(scale, 3), road_speed_mph=speeds,
                dropped=report)
    out = DATA / f"fits_{args.year}.json"
    out.write_text(json.dumps(fits, indent=2))

    sc, ul = service["on_scene"], service["unload"]
    print(f"DataSF {args.year}: {len(df):,} unit rows, {calls['n_calls']:,} medical calls "
          f"({calls['calls_per_hour_mean']} per hour citywide)\n")
    print("Fitted vs placeholder")
    print(f"  SEVERITY_SHARES     {calls['severity_shares']}   was {cfg.SEVERITY_SHARES}   "
          f"(counts {calls['severity_counts']})")
    print(f"  TRANSPORT_PROB      {calls['transport_prob']}   was {cfg.TRANSPORT_PROB}")
    print(f"  ON_SCENE_LOGNORMAL  ({sc['median_s']}, {sc['sigma']})   was {cfg.ON_SCENE_LOGNORMAL}")
    print(f"  UNLOAD_LOGNORMAL    ({ul['median_s']}, {ul['sigma']})   was {cfg.UNLOAD_LOGNORMAL}")
    print(f"  ROAD_SPEED_MPH      {speeds}   was {cfg.ROAD_SPEED_MPH}")
    print(f"  HOURLY_WEIGHTS      min {min(calls['hourly_weights'])} (hour "
          f"{calls['hourly_weights'].index(min(calls['hourly_weights']))}), max {max(calls['hourly_weights'])} "
          f"(hour {calls['hourly_weights'].index(max(calls['hourly_weights']))})")
    print("\nCross-checks")
    print(f"  transported overall {calls['transport_overall']:.0%}  (SF reference ~62%)")
    print(f"  unload median {ul['median_s'] / 60:.1f} min  (SF offload alone ~35 min; EMSA goal: turnaround "
          f"<= 30 min 90% of the time)")
    for name, v in (("on-scene", sc), ("unload", ul)):
        print(f"  {name} lognormal fit, p10 / p90 s: empirical {v['p10_p90_empirical_s']}, "
              f"fitted {v['p10_p90_fitted_s']}")
    print(f"  turnout (dispatch -> en route) median {service['turnout_median_s']:.0f} s  (simulator uses "
          f"{cfg.TURNOUT_S} s, fixed by proposal)")
    print(f"  SF Code 3 engine drives 0.5-2 mi: {sf['n_trips']:,} trips, {sf['n_engines']} engines, effective "
          f"{sf['median_mph']} mph (IQR {sf['iqr_mph']}); drive = {sf['overhead_s']} s + distance at "
          f"{sf['marginal_mph']} mph")
    print(f"  simulator at reference speeds {REFERENCE_SPEED_MPH}: {sim_mph:.2f} mph effective -> scale {scale:.3f}")
    print(f"  first mapping tried (PLT Code 2 as non-urgent) gave shares {calls['alt_mapping_shares']}")
    print("\nRows dropped")
    for line in report:
        print("  " + line)
    hw = ", ".join(f"{w}" for w in calls["hourly_weights"])
    print(f"\nWrote {out}\n\nPaste into simulator/simulator_config.py:\n")
    print(f"ROAD_SPEED_MPH = {speeds}")
    print(f"SEVERITY_SHARES = {calls['severity_shares']}")
    print(f"TRANSPORT_PROB = {calls['transport_prob']}")
    print(f"HOURLY_WEIGHTS = [{hw}]")
    print(f"ON_SCENE_LOGNORMAL = ({sc['median_s']:.1f}, {sc['sigma']})")
    print(f"UNLOAD_LOGNORMAL = ({ul['median_s']:.1f}, {ul['sigma']})")


if __name__ == "__main__":
    main()
