"""Calibrate LAMBDA_BAR: the mean call rate at which closest-unit dispatch keeps the fleet busy a target share of
the time. Rerun whenever the maps or the service times change. From the repo root:

    python -m simulator.utils.calibrate                          # every load in LAMBDA_BAR, default map
    python -m simulator.utils.calibrate --load 0.7 --maps a.json b.json

Busy = dispatch to available (SF's definition), all units, hours 1-12 (the warm-up hour is excluded, as in every
metric). Prints the rate per load and how the queue behaves at that rate. Copy the rates into
simulator_config.LAMBDA_BAR by hand.
"""
import argparse

import numpy as np

from simulator import simulator_config as cfg
from simulator.engine.city import City
from simulator.engine.sim import Sim

WARMUP_S = 3600
TOL = 0.002   # busy fraction within this of the target


class RateSim(Sim):
    """Sim with the mean call rate given directly (calls/hour) instead of looked up in LAMBDA_BAR."""

    def __init__(self, city, lam_bar, start_hour, seed):
        self.lam_bar = lam_bar
        super().__init__(city, None, start_hour, seed)

    def lam(self, t):
        return self.lam_bar * cfg.HOURLY_WEIGHTS[int(self.start_hour + t // 3600) % 24]


def episodes(cities, lam_bar, n):
    """n closest-unit episodes per map; start hours spread evenly over the day, seeds 0..n-1."""
    out = []
    for city in cities:
        for k in range(n):
            sim = RateSim(city, lam_bar, 24 * k // n, k)
            while (call := sim.advance()) is not None:
                sim.dispatch(call, sim.closest(call)[1])
            out.append(sim)
    return out


def busy_fraction(sim):
    """Share of unit time from dispatch to available, over hours 1-12."""
    lo, hi = WARMUP_S, cfg.EPISODE_HOURS * 3600
    start = {cid: t for _, t, _, event, cid in sim.trace if event == "UNIT_ARRIVES_SCENE"}
    end = {cid: t for t, kind, _, cid in sim.log
           if kind == "UNLOAD_DONE" or (kind == "SCENE_DONE" and not sim.calls[cid].transport)}
    assert start.keys() == end.keys() == set(range(len(sim.calls))), "every call is dispatched and finished once"
    busy = sum(max(0.0, min(end[c], hi) - max(start[c], lo)) for c in start)
    return busy / (len(sim.units) * (hi - lo))


def calibrate(cities, target, n):
    """Bisection on the mean call rate until the mean busy fraction is within TOL of the target."""
    run = lambda lam: float(np.mean([busy_fraction(s) for s in episodes(cities, lam, n)]))
    lo, hi = 0.0, 1.0
    while run(hi) < target:
        lo, hi = hi, 2 * hi
    while True:
        mid = (lo + hi) / 2
        b = run(mid)
        if abs(b - target) <= TOL or hi - lo < 1e-3:
            return mid, b
        lo, hi = (mid, hi) if b < target else (lo, mid)


def queue_report(sims):
    """After the warm-up: share of calls that found no free unit, and p90 response time per severity."""
    calls = [c for s in sims for c in s.calls if c.t >= WARMUP_S]
    no_free = np.mean([c.closest_road == -1 for c in calls])
    p90 = [np.percentile([c.t_first - c.t for c in calls if c.sev == s], 90) for s in range(len(cfg.SEVERITIES))]
    return no_free, p90


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--load", type=float, nargs="+", default=sorted(cfg.LAMBDA_BAR), help="target busy fractions")
    ap.add_argument("--maps", nargs="+", default=[cfg.DEFAULT_MAP], help="JSON maps, pooled")
    ap.add_argument("--episodes", type=int, default=20, help="episodes per map per rate")
    args = ap.parse_args()
    assert all(0 < x < 1 for x in args.load), "loads are busy fractions in (0, 1)"
    cities = [City.load(p) for p in args.maps]
    for target in args.load:
        lam, b = calibrate(cities, target, args.episodes)
        no_free, p90 = queue_report(episodes(cities, lam, args.episodes))
        p90s = " / ".join(f"{p / 60:.0f}" for p in p90)
        print(f"load {target:.2f}: LAMBDA_BAR = {lam:.2f} calls/h (busy {b:.3f}); "
              f"no free unit {no_free:.0%}; p90 response crit / urg / non {p90s} min")
