"""Gymnasium semi-MDP: one step() = one dispatch decision. Contract: agent_interface/CONTRACT.md."""
import bisect
import math

import gymnasium as gym
import numpy as np

from simulator import simulator_config as cfg
from simulator.agent_interface import contract as C
from simulator.engine.city import City
from simulator.engine.sim import BUSY, TRANSPORTING, UNLOADING, Sim
from simulator.environment.rewards import reward_d


class DispatchEnv(gym.Env):
    observation_space = C.OBSERVATION_SPACE
    action_space = C.ACTION_SPACE

    def __init__(self, maps=None, loads=None, reward_fn=reward_d):
        self.cities = [City.load(p) for p in (maps or [cfg.DEFAULT_MAP])]
        for c in self.cities:   # a v1 contract rule, not a simulator rule: the engine runs any fleet size
            assert len(c.unit_posts) == cfg.V1_N_UNITS, f"{c.name}: v1 needs {cfg.V1_N_UNITS} units, map has {len(c.unit_posts)}"
        self.loads = list(loads or C.LOADS)
        self.reward_fn = reward_fn

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        r, o = self.np_random, options or {}
        # always draw all four in this order so the same seed gives the same episode whatever is pinned
        m, load = int(r.integers(len(self.cities))), self.loads[r.integers(len(self.loads))]
        hour, sim_seed = int(r.integers(24)), int(r.integers(2**31))
        self.map_id = o.get("map_id", m)
        self.sim = Sim(self.cities[self.map_id], o.get("load", load), o.get("start_hour", hour), sim_seed, surge_hour=o.get("surge_hour"))
        self.call_times = [c.t for c in self.sim.calls]   # for the critic's time-to-next-call
        self.call = self.sim.advance()
        assert self.call is not None, "episode produced no dispatch decision"
        self._sort_slots()
        self.t_prev = self.sim.now
        return self._obs(), self._info(0.0, [])

    def step(self, action):
        action = int(action)
        assert self.action_masks()[action], f"masked action {action}"
        self.sim.dispatch(self.call, action if action == cfg.HOLD_ACTION else self.slots[action])
        self.call = self.sim.advance()
        self._sort_slots()
        records = [self._record(c) for c in self.sim.pop_credited()]
        dt, self.t_prev = self.sim.now - self.t_prev, self.sim.now
        reward = float(sum(rec["reward"] for rec in records))
        return self._obs(), reward, self.call is None, False, self._info(dt, records)

    def _sort_slots(self):
        """slots[i] = unit id in slot i: free units by ETA to the call, then busy ones (ties: unit id)."""
        s, c = self.sim, self.call
        if c is None:
            self.slots = list(range(cfg.V1_N_UNITS))
            return
        self.slots = sorted(range(cfg.V1_N_UNITS), key=lambda i: (not s.can_dispatch(s.units[i], c), s.eta(s.units[i], c.node), i))

    def action_masks(self):
        if self.call is None:   # terminal: nothing to decide
            return np.ones(cfg.N_ACTIONS, bool)
        s, units = self.sim, self.sim.units
        mask = np.array([s.can_dispatch(units[i], self.call) for i in self.slots] + [False])
        hold = any(u.state in BUSY for u in units)   # else a held call would never be served
        if hold and self.call.sev == cfg.CRITICAL:
            node = self.call.node
            best_free = min(s.eta(u, node) for u in units if s.can_dispatch(u, self.call))
            best_busy = min((s.eta(u, node) for u in units if u.state in (TRANSPORTING, UNLOADING)),
                            default=math.inf)
            hold = (best_busy <= best_free - cfg.HOLD_ADVANTAGE_S
                    and not any(q.sev == cfg.CRITICAL for q in s.queue))
        mask[cfg.HOLD_ACTION] = hold
        return mask

    # ---- contract encoding ----------------------------------------------
    def _obs(self):
        s, c, norm = self.sim, self.call, cfg.TIME_NORM_S
        log = lambda t: math.log1p(max(t, 0.0) / norm)
        pol = np.zeros(C.POLICY_DIM, np.float32)
        if c is not None:
            etas = [s.eta(u, c.node) for u in s.units]
            rank = np.argsort(np.argsort(etas, kind="stable"), kind="stable")
            cov = s.coverage_lost()
            for k, i in enumerate(self.slots):
                u, b, f = s.units[i], k * C.UNIT_DIM, C.UNIT_FIELDS
                pol[b + u.state] = 1.0
                pol[b + f["eta"]] = etas[i] / norm
                pol[b + f["rank"]] = rank[i] / (cfg.V1_N_UNITS - 1)
                pol[b + f["time_to_free"]] = log(s.time_to_free(u))
                pol[b + f["coverage_lost"]] = cov[i]
                pol[b + f["slack"]] = (cfg.REWARD_TAU[c.sev] - etas[i]) / norm
            pol[C.OBS_SLICES["severity"].start + c.sev] = 1.0
            for k in range(C.N_SEV):
                q = [x for x in s.queue if x.sev == k]
                pol[C.OBS_SLICES["queue_count"].start + k] = len(q) / cfg.V1_N_UNITS
                pol[C.OBS_SLICES["queue_wait"].start + k] = log(max((s.now - x.t for x in q), default=0.0))
            for u in s.units:
                pol[C.OBS_SLICES["fleet"].start + u.state] += 1.0 / cfg.V1_N_UNITS
            pol[C.OBS_SLICES["coverage"]] = s.coverage()
        hour = (s.start_hour + s.now / 3600) % 24
        pol[C.OBS_SLICES["time_of_day"]] = (math.sin(2 * math.pi * hour / 24), math.cos(2 * math.pi * hour / 24))
        pol[C.OBS_SLICES["lambda"]] = s.lam(s.now) / cfg.LAMBDA_BAR[0.6]

        crit = np.zeros(C.CRITIC_DIM, np.float32)
        crit[C.CRITIC_SLICES["true_time_to_free"]] = [log(s.time_to_free(s.units[i], true=True)) for i in self.slots]
        j = bisect.bisect_right(self.call_times, s.now)   # first call after now
        if j < len(self.call_times):
            crit[C.CRITIC_SLICES["time_to_next_call"]] = log(self.call_times[j] - s.now)
            crit[C.CRITIC_SLICES["next_call_severity"].start + s.calls[j].sev] = 1.0
        else:   # no arrivals left: an infinite gap, clipped
            crit[C.CRITIC_SLICES["time_to_next_call"]] = C.TIME_CLIP
        window = cfg.EPISODE_HOURS * 3600
        crit[C.CRITIC_SLICES["time_left"]] = max(0.0, window - s.now) / window
        return {"policy": np.clip(pol, C.POLICY_LOW, C.POLICY_HIGH),
                "critic": np.clip(crit, C.CRITIC_LOW, C.CRITIC_HIGH)}

    def _info(self, dt, records):
        """closest_* are slot indices (actions); call records keep real unit ids."""
        straight, road = self.sim.closest(self.call) if self.call is not None else (-1, -1)
        slot = lambda i: self.slots.index(i) if i >= 0 else -1
        return {"dt": dt, "closest_straight": slot(straight), "closest_road": slot(road), "calls": records}

    def _record(self, c):
        rec = dict(call_id=c.id, t_call=c.t, severity=c.sev, zone=self.sim.city.zone(c.node),
                   unit=c.unit, closest_straight=c.closest_straight, closest_road=c.closest_road,
                   T=c.t_first - c.t, held=c.held)
        rec["reward"] = self.reward_fn(rec)   # sees every other key, so new rewards need no contract change
        return rec
