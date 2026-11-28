"""Environment-agent contract v1.1. See CONTRACT.md. DispatchEnv builds its spaces from here."""
import numpy as np
from gymnasium import spaces

from simulator import simulator_config as cfg

CONTRACT_VERSION = "1.1"

N_STATES = len(cfg.UNIT_STATES)
N_SEV = len(cfg.SEVERITIES)
TIME_CLIP = 10.0      # linear time features are /240 s, clipped here (= 40 min); log ones are log1p(t / 240)
SLACK_CLIP = 10.0     # on-time slack is (tau_s - ETA) / 240, clipped to +-this
QUEUE_CLIP = 2.0      # queue counts are /V1_N_UNITS, clipped here

# Per-slot block layout (11 per slot). Slots are units sorted each step: free units by ETA, then busy ones;
# slot 0 = closest free unit = closest_road. Action i sends the unit in slot i.
UNIT_FIELDS = {"status": slice(0, N_STATES),
               "eta": N_STATES,
               "rank": N_STATES + 1,
               "time_to_free": N_STATES + 2,
               "coverage_lost": N_STATES + 3,
               "slack": N_STATES + 4}
UNIT_DIM = N_STATES + 5

# name -> (start, stop) in the "policy" vector
_blocks = [("units", cfg.V1_N_UNITS * UNIT_DIM), 
           ("severity", N_SEV), 
           ("queue_count", N_SEV),
           ("queue_wait", N_SEV), 
           ("fleet", N_STATES),
           ("coverage", N_SEV),
           ("time_of_day", 2),
           ("lambda", 1)]
OBS_SLICES, _i = {}, 0
for _name, _n in _blocks:
    OBS_SLICES[_name] = slice(_i, _i + _n)
    _i += _n
POLICY_DIM = _i       # 87

_N = cfg.V1_N_UNITS
CRITIC_SLICES = {"true_time_to_free": slice(0, _N),                  # per slot, log
                 "time_to_next_call": slice(_N, _N + 1),             # log
                 "next_call_severity": slice(_N + 1, _N + 1 + N_SEV),
                 "time_left": slice(_N + 1 + N_SEV, _N + 2 + N_SEV)}   # share of the arrival window left
CRITIC_DIM = _N + 2 + N_SEV   # 11
LOADS = sorted(cfg.LAMBDA_BAR)                       # default loads DispatchEnv samples (no longer observed)


def _policy_bounds():
    lo, hi = np.zeros(POLICY_DIM, np.float32), np.ones(POLICY_DIM, np.float32)
    for u in range(cfg.V1_N_UNITS):
        b = u * UNIT_DIM
        hi[b + UNIT_FIELDS["eta"]] = hi[b + UNIT_FIELDS["time_to_free"]] = TIME_CLIP
        lo[b + UNIT_FIELDS["slack"]], hi[b + UNIT_FIELDS["slack"]] = -SLACK_CLIP, SLACK_CLIP
    hi[OBS_SLICES["queue_count"]] = QUEUE_CLIP
    hi[OBS_SLICES["queue_wait"]] = TIME_CLIP
    hi[OBS_SLICES["lambda"]] = TIME_CLIP   # lambda(t) / the map's 60%-load mean rate
    lo[OBS_SLICES["time_of_day"]] = -1.0
    return lo, hi


POLICY_LOW, POLICY_HIGH = _policy_bounds()
CRITIC_LOW = np.zeros(CRITIC_DIM, np.float32)
CRITIC_HIGH = np.ones(CRITIC_DIM, np.float32)
CRITIC_HIGH[CRITIC_SLICES["true_time_to_free"]] = TIME_CLIP
CRITIC_HIGH[CRITIC_SLICES["time_to_next_call"]] = TIME_CLIP

OBSERVATION_SPACE = spaces.Dict({
    "policy": spaces.Box(POLICY_LOW, POLICY_HIGH, dtype=np.float32),
    "critic": spaces.Box(CRITIC_LOW, CRITIC_HIGH, dtype=np.float32),
})
ACTION_SPACE = spaces.Discrete(cfg.N_ACTIONS)

# info keys every step must carry
INFO_KEYS = ("dt", "closest_straight", "closest_road", "calls")
# keys of each record in info["calls"] (one per call whose first unit arrived this step)
CALL_RECORD_KEYS = ("call_id", "t_call", "severity", "zone", "unit", "closest_straight", "closest_road", "T", "held", "reward")
