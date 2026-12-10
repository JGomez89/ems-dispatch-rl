# Per-call reward functions used by DispatchEnv.
# Reward constants are defined in simulator_config.
from simulator import simulator_config as cfg


def reward_a(rec):
    # Give every on-time call the same reward.
    sev = rec["severity"]
    return 1.0 if rec["T"] <= cfg.REWARD_TAU[sev] else 0.0


def reward_b(rec):
    # Give higher-severity calls more weight.
    sev = rec["severity"]
    return cfg.REWARD_W[sev] * reward_a(rec)


def reward_c(rec):
    # Penalize lateness without weighting by severity.
    T = rec["T"]
    sev = rec["severity"]
    target_s = cfg.REWARD_TAU[sev]
    if T <= target_s:
        return 1.0
    lateness = (T - target_s) / cfg.REWARD_SIGMA[sev]
    return -min(lateness ** cfg.REWARD_K[sev], cfg.REWARD_LATE_CAP)


def reward_d(rec):
    # Weight on-time calls and cap the lateness penalty.
    T       = rec["T"]
    sev     = rec["severity"]
    target_s = cfg.REWARD_TAU[sev]
    w_s     = cfg.REWARD_W[sev]

    if T <= target_s:
        return w_s
    else:
        scale_s = cfg.REWARD_SIGMA[sev]
        k_s     = cfg.REWARD_K[sev]
        max_penalty = cfg.REWARD_LATE_CAP
        return -w_s * min(((T - target_s) / scale_s) ** k_s, max_penalty)
