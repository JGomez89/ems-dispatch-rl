"""Simulator configuration.

Values fixed by the proposal are final.
Values marked "DataSF fit" come from `python -m data.fit_datasf` (DataSF nuek-vuh3, 2025 medical calls, Dec 8);
method and cross-checks in data/fit_datasf.py, numbers in data/fits_2025.json.
"""
from pathlib import Path

# Map (fixed by proposal)
BLOCK_MILES = 1 / 8           # 2 x 2 mi city
ZONE_BLOCKS = 4                # equity-metric zones are 4 x 4 blocks (16 zones on 16 x 16)
DEFAULT_MAP = Path(__file__).resolve().parent / "maps" / "default.json"   # used when DispatchEnv(maps=None)

# Road speeds in mph. DataSF fit: 15 / 25 / 45 ratio kept, scaled by 0.624 so drives from the nearest post (0.5-2 mi,
# default map) match SF Code 3 engine drives: 13.4 mph effective Manhattan speed (23,253 trips, overhead included).
ROAD_SPEED_MPH = {
    "side": 9.4,
    "main": 15.6,
    "highway": 28.1,
}

# Fleet
V1_N_UNITS = 6
N_POSTS = 4

UNIT_STATES = ["IDLE_AT_POST", "EN_ROUTE", "ON_SCENE",
               "TRANSPORTING", "UNLOADING", "RETURNING"]   # one-hot order in obs

# Severity tiers
SEVERITIES = ["critical", "urgent", "non_urgent"]   # index 0, 1, 2
CRITICAL = SEVERITIES.index("critical")             # HOLD mask rule for critical calls

# DataSF fit, 134,716 calls. Mapping (final_priority): critical = Potentially Life-Threatening + Code 3;
# urgent = Potentially Life-Threatening + Code 2, or Non Life-threatening + Code 3; non-urgent = Non Life-threatening
# + Code 2.
SEVERITY_SHARES = [0.466, 0.17, 0.364]              # pi_s
TRANSPORT_PROB = [0.662, 0.537, 0.583]              # p_s: share of calls with a transport_dttm (61% overall)

# Call arrivals: lambda(t) = LAMBDA_BAR[load] * HOURLY_WEIGHTS[hour]
# 24 weights, mean 1.0. DataSF fit: medical calls per hour of day (received_dttm).
HOURLY_WEIGHTS = [
    0.753, 0.676, 0.622, 0.537, 0.477, 0.496,   # 00-05
    0.572, 0.81, 1.018, 1.194, 1.323, 1.323,    # 06-11
    1.351, 1.378, 1.354, 1.359, 1.319, 1.28,    # 12-17
    1.182, 1.156, 1.083, 1.002, 0.909, 0.827,   # 18-23
]
_mean = sum(HOURLY_WEIGHTS) / len(HOURLY_WEIGHTS)
HOURLY_WEIGHTS = [w / _mean for w in HOURLY_WEIGHTS]

# Mean calls per hour for each target utilization (closest-unit busy fraction, dispatch to available, hours 1-12).
# From `python -m simulator.utils.calibrate` (Dec 8: default map, 12 h episodes, DataSF-fitted service times and
# speeds). No free unit on arrival: 6% / 17% / 29% of calls at 40 / 50 / 60%.
# Recalibrate when maps or service times change; test_lambda_bar_calibrated fails until you do.
# 40 / 50 / 60% (decided Dec 7): 70% and 80% build a backlog that doesn't clear after peaks.
LAMBDA_BAR = {
    0.4: 2.62,
    0.5: 3.31,
    0.6: 3.78,
}

# Service times (seconds)
TURNOUT_S = 60                # fixed by proposal

# Lognormal: (median_s, sigma of underlying normal). DataSF fit, first-arriving ambulance (MEDIC / PRIVATE / BLS).
ON_SCENE_LOGNORMAL = (982.0, 0.821)   # on scene -> leaves for hospital, or -> available if no transport (110,254 calls)
UNLOAD_LOGNORMAL = (2503.0, 0.411)    # hospital arrival -> available (78,701 calls); 42 min vs SF offload alone ~35 min

# Reward indexed by severity
REWARD_W = [3.0, 1.5, 0.5]          # importance weight w_s
REWARD_TAU = [270, 600, 1200]       # on-time target tau_s (s)
REWARD_SIGMA = [60, 120, 300]       # lateness scale sigma_s (s)
REWARD_K = [2, 2, 1]                # lateness exponent k_s
REWARD_LATE_CAP = 10.0


# Episode lenght (seconds). DataSF fit: 12 h episodes, arrivals stop after 12 h, then drain the queue. 6 h episodes are too short to see the effect of the peak in the late afternoon. 12 h episodes are long enough to see the effect of the peak, but not so long that the queue is drained and the system is empty for the last few hours. 
EPISODE_HOURS = 12            # arrivals stop after this, then drain the queue (proposal: 6; changed Nov 27)

# Agent interface
N_ACTIONS = V1_N_UNITS + 1    # send unit 0-5, or HOLD
HOLD_ACTION = V1_N_UNITS
TIME_NORM_S = 240.0           # observation times divided by this
HOLD_ADVANTAGE_S = 30         # busy unit must beat best free unit by this
