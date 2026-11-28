"""Per-call reward functions, reward_fn(rec) -> float, rec = the call record (CONTRACT.md, info). DispatchEnv(reward_fn=...) picks one.
Add E2 arms A-C (and any stretch-goal reward structure) here; constants live in simulator_config."""
from simulator import simulator_config as cfg


def reward_d(rec):
    """Proposal reward (arm D): +w_s if T <= tau_s, else a capped late penalty. Spec: CONTRACT.md, Reward."""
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
