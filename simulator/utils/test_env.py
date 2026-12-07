"""Acceptance checks. Run from the repo root: python -m simulator.utils.test_env"""
import copy
import json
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
        obs, info = env.reset(seed=seed, options={"load": max(C.LOADS)})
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
    bad = Path(tmp.name) / "bad.json"
    base = json.loads(cfg.DEFAULT_MAP.read_text())

    def broken(edit):
        m = copy.deepcopy(base)
        edit(m)
        bad.write_text(json.dumps(m))
        try:
            DispatchEnv(maps=[bad])   # City checks + the v1 fleet-size check
        except AssertionError:
            return True
        return False

    park = [5, 5]   # a blocked cell in default.json
    assert broken(lambda m: m["demand"][5].__setitem__(5, 3))                 # demand on a blocked cell
    assert broken(lambda m: m["unit_posts"].pop())                           # 5 units, v1 needs 6
    assert broken(lambda m: m["row_types"].__setitem__(0, "highway"))         # bad road type
    assert broken(lambda m: m["posts"].__setitem__(0, park))                  # post on a blocked cell
    assert broken(lambda m: m["hospitals"].extend([[1, 1], [2, 2]]))         # 3 hospitals
    assert broken(lambda m: m["highways"][0].append([14, 99]))                # highway off the map
    assert broken(lambda m: m["highways"][0].insert(1, park))                 # interchange in the park
    assert broken(lambda m: m.pop("name"))                                    # missing key
    assert broken(lambda m: m.update(hospital=[[1, 1]]))                      # unknown key (typo)
    assert not broken(lambda m: None)                                         # control: unedited copy loads


def test_lambda_bar_calibrated():
    """Each LAMBDA_BAR rate keeps closest-unit busy within 0.01 of its load on the default map. Fails after a
    service-time or map change until `python -m simulator.utils.calibrate` is rerun and LAMBDA_BAR updated."""
    from simulator.utils.calibrate import busy_fraction, episodes
    city = [City.load(cfg.DEFAULT_MAP)]
    for load, lam in cfg.LAMBDA_BAR.items():
        busy = np.mean([busy_fraction(s) for s in episodes(city, lam, 20)])
        assert abs(busy - load) < 0.01, f"LAMBDA_BAR[{load}] = {lam} gives busy {busy:.3f}; recalibrate"


FINGERPRINT = "a3582bf1353149b4f6439e92b3a783de7ab214525a3b620819dd8cbd07adb4ca"   # Dec 7: loads 40/50/60, recalibrated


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
