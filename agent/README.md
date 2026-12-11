# PPO agent and training

This folder holds the masked PPO dispatcher, its training code and the
experiment runs that train agents (E1, E2, the PPO side of E3, and the
checkpoints E4 uses). The agent's only decision is which ambulance to send
when a call arrives, or to HOLD the call. Goal: beat the closest-unit
baseline. Final handoff: **Thu Dec 10**.

Read first:

- [`README.md`](../README.md) at the repo root: every core deliverable in
  order, and the shared evaluation protocol and metrics.
- [`simulator/agent_interface/CONTRACT.md`](../simulator/agent_interface/CONTRACT.md):
  the exact observation, action, mask, reward and `info` the env gives you.
- [`simulator/README.md`](../simulator/README.md), "Scope cut (Dec 7)": what
  is in and out of scope.

## What to deliver

| # | Deliverable | Due |
|---|---|---|
| 1 | A masked PPO agent that trains on `DispatchEnv` (design below), with a smoke run that learns at least to match closest-unit | Tue Dec 8 |
| 2 | E1 and E2 runs: 5 seeds per arm, learning curves, final checkpoints | Wed Dec 9 |
| 3 | E3 PPO arms, and E1 / E3 checkpoints for E4 | Wed Dec 9 |
| 4 | Your report section, with the evidence for each claim | Thu Dec 10 |

Add `stable-baselines3`, `sb3-contrib` and `torch` to `requirements.txt`.
Keep the code to a few files here, for example `agent/train.py` (one entry
point) and `agent/smdp.py` (policy and rollout-buffer changes).

## The environment in 30 seconds

```python
from simulator.environment.env import DispatchEnv
from simulator.environment.rewards import reward_d
from simulator.agent_interface import contract as C

env = DispatchEnv(maps=None, loads=None, reward_fn=reward_d)   # default map, loads C.LOADS
obs, info = env.reset(seed=0)                 # same seed -> same episode
mask = env.action_masks()                     # bool (7,), MaskablePPO finds this method
obs, r, terminated, truncated, info = env.step(0)
```

- **Semi-MDP:** one `step()` = one dispatch decision, for the call that just
  arrived. `info["dt"]` is the sim seconds since the previous decision. An
  episode is 12 h of calls plus the drain, about 40–45 decisions.
  `truncated` is always `False`.
- **Actions:** `Discrete(7)`. 0–5 send the unit in that *slot*, 6 is HOLD.
  Slots are re-sorted every step by ETA, so **slot 0 is always the closest
  free unit**. Closest-unit by road time is "always action 0"; closest by
  straight line is `info["closest_straight"]`. Those are the two baselines.
- **Observation:** a `Dict` with `"policy"` (actor and critic) and `"critic"`
  (critic only: future randomness no dispatcher knows). Read sizes and
  slices from `contract.py` (`C.POLICY_DIM`, `C.OBS_SLICES`,
  `C.CRITIC_SLICES`); never hardcode them. Contract v1.2 is planned and
  changes `"policy"` from 87 to 84 dims.
- **Reward:** the step reward is the sum over calls whose first unit arrived
  since the last decision. Credit is delayed, not tied to the last action.
- **Determinism:** `env.reset(seed=k, options={"map_id": i, "load": L})`
  gives the same calls whatever the policy does, so every policy and
  baseline can be compared on identical episodes.

## Agent design (proposal §4, decided)

- **Algorithm:** `MaskablePPO` from `sb3-contrib`, using the env's action
  mask.
- **Networks:** separate actor and critic MLPs, 2 layers of 64. The actor
  outputs 7 masked logits.
- **Actor sees only `obs["policy"]`; the critic sees `"policy"` and
  `"critic"`.** SB3's stock Dict policy (`MultiInputPolicy`) gives both heads
  the same inputs, so subclass the policy (or its features extractors) to
  keep `"critic"` away from the actor. If the actor sees `"critic"`, results
  are invalid: it would be reading the future.
- **Discounting by elapsed time:** SB3's rollout buffer uses one γ per step.
  GAE uses `gamma ** (info["dt"] / 240)` with γ defined per 240 simulated
  seconds, equivalent to `(gamma ** (1 / 240)) ** info["dt"]`. Choose γ and
  record it in the run config.
- **Reward scaling:** episode returns vary a lot across loads. Normalise
  rewards for training (for example `VecNormalize(norm_obs=False)`) but
  report raw rewards.
- A shared per-slot scorer and attention policies are stretch goals, not v1.

## Experiments you run

All arms train on the training maps (`data/maps/train/*.json`; until those
land, the default map) and all loads in `C.LOADS`. Never train on
`data/maps/heldout/`.

| Exp | Your part | Arms |
|---|---|---|
| E1 | Does the agent beat current practice? Train it and compare with both baselines | agent with `reward_d` vs closest by straight line vs closest by road |
| E2 | How does the reward change who is served? Lead it | A: +1 per on-time call; B: +w_s per on-time call; C: the reward formula with w_s = 1; D: `reward_d`. Add A–C to `simulator/environment/rewards.py` as `reward_a`, `reward_b`, `reward_c`, each taking the call record `rec` |
| E3 | Does imitation learning help PPO? | PPO from scratch (the E1 agent), BC only, and BC then PPO. `evaluation/behavior_clone.py` pretrains the actor on 200,000 closest-road decisions and warms up the critic. Its output uses the same `final_model.zip` and `vecnormalize.pkl` format accepted by `--init-from`. The auxiliary-BC-loss arm is cut. |
| E4 | Supply checkpoints | the E1 and E3 agents, run on held-out maps and surge episodes |

On time means `T <= tau_s` (`simulator_config.REWARD_TAU`). The teacher for
BC is closest-unit, so its label is always action 0.

## Rules for every run

- Every run takes `--seed`. Train 5 seeds per arm and report mean with a
  95% CI.
- Write each run to `runs/<date>-<name>/` (gitignored): config (including
  γ, seed and reward arm), learning curve, final checkpoint. Never overwrite
  an existing run directory; fail instead.
- Score every checkpoint with the shared evaluation harness
  (`evaluation/`), never a private copy. It runs every policy and both
  baselines on the same episodes (seeds 10000–10009, which training never
  uses) and computes the seven metrics defined in the root README.

## Training commands

Run a short smoke training before starting a full experiment:

```bash
python -m agent.train --arm D --seed 0 --steps 4096
```

The run writes its configuration, `progress.csv`, checkpoints, final model and
reward-normalization state under `runs/`. Runs never overwrite an existing
directory. Resume an interrupted run by passing its directory:

```bash
python -m agent.train --arm D --seed 0 --steps 1000000 --run-dir runs/2026-12-08-ppo-D-seed0 --resume
```

The configured discount applies per 240 simulated seconds; each transition
uses `gamma ** (dt / 240)`.

For BC-then-PPO, the BC side should save a run directory containing
`final_model.zip` and `vecnormalize.pkl` with this agent implementation. Start
fine-tuning from that directory with `--init-from`.

Create one BC initialization per seed and then fine-tune PPO from the matching
directory:

```bash
python -m evaluation.behavior_clone --seed 0 --run-dir runs/2026-12-09-E3-BC-seed0
python -m agent.train --arm D --seed 0 --steps 1000000 \
  --init-from runs/2026-12-09-E3-BC-seed0 \
  --run-dir runs/2026-12-09-E3-BCPPO-seed0
```

For an exploration sweep, `--entropy-coef` controls PPO's entropy bonus.
When fine-tuning from BC, `--initial-logit-scale` can soften the cloned action
preferences before PPO starts; use values in `(0, 1]`, where `1` keeps the
original BC policy unchanged.

Repeat with seeds 0–4 for the E3 comparison. The BC-only checkpoints can be
scored with `python -m evaluation.evaluate --run-dir <bc-run> --final-only`.

### Steadier settings (Dec 10)

The defaults (1 environment, 512 steps per update, batch 64, learning rate
3e-4, entropy 0.01) learn from small, noisy samples: reward D ended below
closest-unit. `--n-envs`, `--n-steps`, `--batch-size` and `--learning-rate`
change that, and every value is recorded in `config.json`. The Dec 10 reruns
of E1, E2 and E3 use 8 environments, 256 steps each (2,048 decisions per
update), batch 256, learning rate 1e-4 and no entropy bonus. They also train
about 3x faster:

```bash
python -m agent.train --arm D --seed 0 --steps 1000000 \
  --n-envs 8 --n-steps 256 --batch-size 256 --learning-rate 1e-4 --entropy-coef 0 \
  --run-dir runs/steady/2026-12-10-E1-D-seed0
```

`runs/steady/launch.sh` starts all 25 runs (E1 D, E2 A–C, E3 BC then PPO,
seeds 0–4) in parallel.

### Learning from the coverage rule (Dec 10)

BC on closest-road gives an actor that is 100% sure of action 0, so PPO
never moves away from it. `evaluation/behavior_clone.py` can instead copy
the coverage rule from `evaluation/evaluate.py`, and label smoothing keeps
the copy from being fully certain:

```bash
python -m evaluation.behavior_clone --teacher coverage-rule --label-smoothing 0.1 \
  --decisions 400000 --actor-epochs 30 --min-accuracy 0.9 --seed 0 \
  --run-dir runs/steady/2026-12-10-E3-BCcov-seed0
```

The copy agrees with the rule on about 99% of held-back decisions.
`runs/steady/launch_bccov.sh` runs BC and then 1M decisions of PPO (reward
D, steadier settings) for seeds 0–4. `runs/steady/launch_long.sh` trains
rewards D and C for 3M decisions. `runs/steady/evaluate_round2.sh` scores
all of them on both map sets.

## Checks before long runs

- Run a short smoke training first (a few thousand decisions) and confirm
  the loss moves and no masked action is ever taken. The env asserts on a
  masked action.
- Log the share of actions ≠ 0 and the HOLD rate at every evaluation. A
  policy that never leaves action 0 is just copying the baseline. One that
  holds most calls usually points to the reward scaling.
- If something in the env looks wrong, check `CONTRACT.md` first. Changes to
  the observation, action or reward go through the simulator owner, because
  they make old results incomparable.
