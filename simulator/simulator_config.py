"""Simulator configuration.

Values fixed by the proposal are final.
Values marked PLACEHOLDER are dummies until Anjali delivers the DataSF fits.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Map (fixed by proposal)
# ---------------------------------------------------------------------------
BLOCK_MILES = 1 / 8           # 2 x 2 mi city
ZONE_BLOCKS = 4                # equity-metric zones are 4 x 4 blocks (16 zones on 16 x 16)
DEFAULT_MAP = Path(__file__).resolve().parent / "maps" / "default.json"   # used when DispatchEnv(maps=None)

# Road speeds in mph                                      # PLACEHOLDER
ROAD_SPEED_MPH = {
    "side": 15.0,
    "main": 25.0,
    "highway": 45.0,
}

# ---------------------------------------------------------------------------
# Fleet (fixed by proposal)
# ---------------------------------------------------------------------------
V1_N_UNITS = 6
N_POSTS = 4

UNIT_STATES = ["IDLE_AT_POST", "EN_ROUTE", "ON_SCENE",
               "TRANSPORTING", "UNLOADING", "RETURNING"]   # one-hot order in obs

# ---------------------------------------------------------------------------
# Severity tiers
# ---------------------------------------------------------------------------
SEVERITIES = ["critical", "urgent", "non_urgent"]   # index 0, 1, 2
CRITICAL = SEVERITIES.index("critical")             # HOLD mask rule for critical calls

SEVERITY_SHARES = [0.20, 0.40, 0.40]                # PLACEHOLDER (pi_s)
TRANSPORT_PROB = [0.80, 0.60, 0.30]                 # PLACEHOLDER (p_s)

# ---------------------------------------------------------------------------
# Call arrivals: lambda(t) = LAMBDA_BAR[load] * HOURLY_WEIGHTS[hour]
# ---------------------------------------------------------------------------
# 24 weights, mean 1.0. Rough day/night shape.            # PLACEHOLDER
HOURLY_WEIGHTS = [
    0.6, 0.5, 0.45, 0.4, 0.4, 0.5,     # 00-05
    0.7, 0.9, 1.1, 1.2, 1.25, 1.3,     # 06-11
    1.3, 1.3, 1.3, 1.3, 1.3, 1.3,      # 12-17
    1.25, 1.2, 1.1, 1.0, 0.85, 0.7,    # 18-23
]
_mean = sum(HOURLY_WEIGHTS) / len(HOURLY_WEIGHTS)
HOURLY_WEIGHTS = [w / _mean for w in HOURLY_WEIGHTS]

# Mean calls per hour for each target utilization (closest-unit busy fraction, dispatch to available, hours 1-12).
# From `python -m simulator.utils.calibrate` (Dec 7: default map, 12 h episodes, placeholder service times).
# Recalibrate when maps or service times change; test_lambda_bar_calibrated fails until you do.   # PLACEHOLDER
# 40 / 50 / 60% (decided Dec 7): 70% and 80% build a backlog that doesn't clear after peaks.
LAMBDA_BAR = {
    0.4: 3.59,
    0.5: 4.50,
    0.6: 5.44,
}

# ---------------------------------------------------------------------------
# Service times (seconds)
# ---------------------------------------------------------------------------
TURNOUT_S = 60                # fixed by proposal

# Lognormal: (median_s, sigma of underlying normal)        # PLACEHOLDER
ON_SCENE_LOGNORMAL = (900.0, 0.5)
UNLOAD_LOGNORMAL = (2100.0, 0.5)    # 35 min: SF average offload alone is ~35 min (SFFD Fire Commission EMS reports, 2026)

# ---------------------------------------------------------------------------
# Reward (fixed by proposal), indexed by severity
# ---------------------------------------------------------------------------
REWARD_W = [3.0, 1.5, 0.5]          # importance weight w_s
REWARD_TAU = [270, 600, 1200]       # on-time target tau_s (s)
REWARD_SIGMA = [60, 120, 300]       # lateness scale sigma_s (s)
REWARD_K = [2, 2, 1]                # lateness exponent k_s
REWARD_LATE_CAP = 10.0

# ---------------------------------------------------------------------------
# Episode (fixed by proposal)
# ---------------------------------------------------------------------------
EPISODE_HOURS = 12            # arrivals stop after this, then drain the queue (proposal: 6; changed Nov 27)

# ---------------------------------------------------------------------------
# Agent interface (fixed by proposal)
# ---------------------------------------------------------------------------
N_ACTIONS = V1_N_UNITS + 1    # send unit 0-5, or HOLD
HOLD_ACTION = V1_N_UNITS
TIME_NORM_S = 240.0           # observation times divided by this
HOLD_ADVANTAGE_S = 30         # busy unit must beat best free unit by this
