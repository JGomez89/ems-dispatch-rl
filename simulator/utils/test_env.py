"""Acceptance checks. Run from the repo root: python -m simulator.utils.test_env"""
import copy
import json
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

from simulator import simulator_config as cfg
from simulator.agent_interface import contract as C
from simulator.engine.city import City
from simulator.engine.sim import BUSY, FREE, remaining
from simulator.environment.env import DispatchEnv
from simulator.environment.rewards import reward_d


def check_step(env, obs, info):
    assert env.observation_space.contains(obs), "obs outside contract space/dtype"
    assert set(C.INFO_KEYS) <= info.keys()
    assert info["dt"] >= 0
    for rec in info["calls"]:
        assert set(rec) == set(C.CALL_RECORD_KEYS)


def check_mask(env, mask):
    units = env.sim.units
    for k, i in enumerate(env.slots):
        assert not mask[k] or units[i].state in FREE, "mask allows a busy unit"
    if not any(u.state in BUSY for u in units):
        assert not mask[cfg.HOLD_ACTION], "HOLD allowed with nothing to wait for"


def run(env, seed):
    """One episode under a uniformly random legal policy. Returns the trajectory."""
    rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed)
    check_step(env, obs, info)
    traj, done, predicted = [], False, {}
    while not done:
        mask = env.action_masks()
        assert mask.dtype == bool and mask.shape == (cfg.N_ACTIONS,) and mask.any()
        check_mask(env, mask)
        a = int(rng.choice(np.flatnonzero(mask)))
        if a != cfg.HOLD_ACTION:
            predicted[env.call.id] = env.sim.eta(env.sim.units[env.slots[a]], env.call.node)
        obs, r, done, trunc, info = env.step(a)
        check_step(env, obs, info)
        assert not trunc
        for rec in info["calls"]:   # timetable rule: predicted ETA is the real response time
            if rec["call_id"] in predicted:
                assert abs(rec["T"] - predicted[rec["call_id"]]) < 1e-6, (rec, predicted[rec["call_id"]])
        traj.append((a, r, info["dt"], obs["policy"].tobytes(), obs["critic"].tobytes()))
    return traj


def test_interface_and_determinism():
    for seed in range(3):
        assert run(DispatchEnv(), seed) == run(DispatchEnv(), seed), "DispatchEnv not deterministic"


def test_real_env_serves_every_call():
    env, held = DispatchEnv(), 0
    for seed in range(6):
        for load in C.LOADS:
            env.reset(seed=seed, options={"load": load})
            rng = np.random.default_rng(seed)
            done = False
            while not done:
                mask = env.action_masks()
                check_mask(env, mask)
                _, _, done, _, _ = env.step(int(rng.choice(np.flatnonzero(mask))))
            calls = env.sim.calls
            assert not env.sim.queue and all(np.isfinite(c.t_first) for c in calls), "unserved call"
            held += sum(c.held for c in calls)
    assert held > 0, "random policy never held a call; HOLD path untested"


def test_same_calls_across_policies():
    a, b = DispatchEnv(), DispatchEnv()
    a.reset(seed=7, options={"load": 0.6})
    b.reset(seed=7, options={"load": 0.6})
    key = lambda env: [(c.t, c.node, c.sev, c.on_scene, c.transport, c.unload) for c in env.sim.calls]
    assert key(a) == key(b)
    for env, pick in ((a, lambda e: e.action_masks()[:cfg.V1_N_UNITS].argmax()),
                      (b, lambda e: np.flatnonzero(e.action_masks())[-1])):
        done = False
        while not done:
            _, _, done, _, _ = env.step(int(pick(env)))
    assert key(a) == key(b), "call sequence depended on the policy"


def test_reward_hand_computed():
    cases = [(0, 270, 3.0), (0, 330, -3.0), (1, 840, -6.0), (2, 1200, 0.5),
             (2, 1500, -0.5), (0, 10_000, -30.0)]
    for sev, T, want in cases:
        got = reward_d({"severity": sev, "T": T})
        assert abs(got - want) < 1e-9, (sev, T, got, want)


def test_step_reward_sums_call_records():
    env = DispatchEnv()
    _, info = env.reset(seed=3)
    done, n_calls = False, 0
    while not done:
        _, r, done, _, info = env.step(info["closest_road"])
        assert abs(r - sum(rec["reward"] for rec in info["calls"])) < 1e-9
        n_calls += len(info["calls"])
    assert n_calls == len(env.sim.calls), "every call credited exactly once"


def test_v1_1_features():
    """Slot 0 is the closest-unit baseline; coverage is a share and losing a unit never adds coverage;
    the elapsed-aware estimator starts at the median."""
    assert remaining(900.0, 0.5, 0.0) == 900.0 and remaining(900.0, 0.5, 3000.0) > 0
    env = DispatchEnv()
    for seed in range(3):
        obs, info = env.reset(seed=seed, options={"load": 0.8})
        done = False
        while not done:
            assert info["closest_road"] == 0, "slot 0 must be closest_road"
            cov = env.sim.coverage()
            assert ((0 <= cov) & (cov <= 1 + 1e-9)).all() and cov[0] <= cov[1] <= cov[2]
            assert min(env.sim.coverage_lost()) >= -1e-12
            obs, _, done, _, info = env.step(info["closest_road"])
        assert info["closest_road"] == -1


def test_default_map_loads():
    c = City.load(cfg.DEFAULT_MAP)
    assert c.unit_posts == [0, 0, 1, 2, 3, 3] and len(c.hospitals) == 2
    assert c.T[14 * 16, 14 * 16 + 8] < 8 * cfg.BLOCK_MILES / cfg.ROAD_SPEED_MPH["side"] * 3600, "highway not faster"
    assert abs(c.demand.sum() - 1) < 1e-9


def test_bad_maps_rejected():
    tmp = tempfile.TemporaryDirectory()   # removed when this test returns
    tmp_path = Path(tmp.name)
    shutil.copy(cfg.DEFAULT_MAP.parent / "dispatch.tsj", tmp_path)
    base = json.loads(cfg.DEFAULT_MAP.read_text())
    layer = lambda m, name: next(l for l in m["layers"] if l["name"] == name)

    def broken(edit):
        m = copy.deepcopy(base)
        edit(m)
        (tmp_path / "bad.tmj").write_text(json.dumps(m))
        try:
            DispatchEnv(maps=[tmp_path / "bad.tmj"])   # City checks + the v1 fleet-size check
        except AssertionError:
            return True
        return False

    park = 5 * 16 + 5
    assert broken(lambda m: layer(m, "demand")["data"].__setitem__(park, 18))      # demand on blocked cell
    assert broken(lambda m: layer(m, "plan")["data"].__setitem__(0, 18))           # demand tile in plan layer
    assert broken(lambda m: layer(m, "plan")["data"].__setitem__(3 * 16 + 3, 3))   # post 2 -> 1 unit: 5 units total
    assert broken(lambda m: layer(m, "plan")["data"].__setitem__(0, 99))           # unknown tile
    assert broken(lambda m: m["properties"][0].__setitem__("value", "M" * 16))     # bad road symbol
    hw = lambda m: layer(m, "highways")["objects"][0]
    assert broken(lambda m: hw(m)["polyline"].append({"x": 9999, "y": 0}))       # highway off the map
    assert broken(lambda m: hw(m).update(x=5 * 32 + 16, y=5 * 32 + 16))          # interchange in the park
    assert not broken(lambda m: None)                                               # control: unedited copy loads


FINGERPRINT = "7dd115a3c09e1b2c6243c31b22c531063931a8153e70b4dc50337c18584dcfe0"   # v1.1 (Nov 27): slots, coverage, estimator, 12 h episodes, lambda_bar


def test_episode_fingerprint():
    """Refactors must not change behaviour. Update FINGERPRINT only for a deliberate dynamics/obs/reward change."""
    import hashlib, pickle
    h = hashlib.sha256()
    for seed in range(6):
        env, rng = DispatchEnv(), np.random.default_rng(seed)
        env.reset(seed=seed)
        done = False
        while not done:
            m = env.action_masks()
            obs, r, done, _, info = env.step(int(rng.choice(np.flatnonzero(m))))
            h.update(obs["policy"].tobytes()); h.update(obs["critic"].tobytes()); h.update(m.tobytes())
            h.update(pickle.dumps((r, info["dt"], info["closest_straight"], info["closest_road"],
                                   [sorted(rec.items()) for rec in info["calls"]])))
        h.update(pickle.dumps(env.sim.trace))
    assert h.hexdigest() == FINGERPRINT, f"episodes changed: {h.hexdigest()}"

def test_replay_positions():
    """render_env.py's replay agrees with the live engine: same unit states, no teleports, parked while on scene/unloading."""
    from simulator.engine.sim import IDLE, ON_SCENE, UNLOADING
    from simulator.utils.render_env import drives, unit_at
    max_speed = cfg.ROAD_SPEED_MPH["highway"] / 3600 / cfg.BLOCK_MILES   # blocks per second
    for seed in range(3):
        env, rng = DispatchEnv(), np.random.default_rng(seed)
        _, info = env.reset(seed=seed, options={"load": 0.8})
        live, done = [], False
        while not done:   # random policy: exercises HOLD and mid-return redispatch
            live.append((env.sim.now, [u.state for u in env.sim.units]))
            _, _, done, _, info = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
        sim, ds = env.sim, drives(env.sim)
        for t, states in live:   # just before the decision, so drives started by it don't count
            assert [unit_at(sim, ds, u, t - 1e-6)[0] for u in range(cfg.V1_N_UNITS)] == states, t
        for u in range(cfg.V1_N_UNITS):
            prev = None
            for t in np.arange(0, sim.now, 1.0):
                state, xy = unit_at(sim, ds, u, t)
                if prev:
                    step = np.hypot(xy[0] - prev[1][0], xy[1] - prev[1][1])
                    assert step <= max_speed * 1.0 + 1e-9, (u, t, prev, xy)
                    if prev[0] == state and state in (IDLE, ON_SCENE, UNLOADING):
                        assert step == 0, (u, t, state)
                prev = (state, xy)


if __name__ == "__main__":
    failed = 0
    for name, test in [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]:
        try:
            test()
            print("ok  ", name)
        except Exception:
            failed += 1
            print("FAIL", name)
            traceback.print_exc()
    print(f"{failed} failed" if failed else "all passed")
    sys.exit(1 if failed else 0)
