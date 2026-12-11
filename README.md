# Learning When Not to Send the Closest EMS Unit

A PPO agent dispatches ambulances in a simulated 16 × 16 grid city built from
San Francisco data, and is compared with current practice: send the closest
available unit. The agent's only decision is which unit to send when a call
arrives, or to HOLD the call.

**Final handoff: Thu Dec 10.** This file lists the core deliverables in the
order they depend on each other. Lane owners are in
[`TEAM_WORK_ALLOCATION.md`](TEAM_WORK_ALLOCATION.md); the plan is in the
proposal PDF.

## Quick start

From the repo root:

```bash
pip install -r requirements.txt
python -m simulator.utils.test_env    # acceptance checks
```

```python
from simulator.environment.env import DispatchEnv
env = DispatchEnv()                       # default map, loads 40 / 50 / 60%
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(0)   # action 0 = closest free unit
```

## Layout

| Folder | What lives there | Read |
|---|---|---|
| `simulator/` | the city, the event-driven engine and the Gymnasium env (done) | [`simulator/README.md`](simulator/README.md), [`CONTRACT.md`](simulator/agent_interface/CONTRACT.md) |
| `data/` | DataSF fits, the map generator and the 20 maps | [`data/README.md`](data/README.md) |
| `agent/` | the PPO agent, training code and training runs | [`agent/README.md`](agent/README.md) |
| `evaluation/` | local evaluator, E3 BC pretraining and tests; plots and report integration remain pending | this file, "Evaluation protocol" |
| `runs/` | every run's outputs, one folder per run (gitignored) | |

## Core deliverables, in order

Steps in the same stage can run in parallel. "Needs" lists the steps that
must be finished first.

### Stage 0: done

| # | Deliverable | Where |
|---|---|---|
| 0.1 | Event-driven simulator: 16 × 16 grid, 6 ambulances, 4 posts, 1–2 hospitals, Poisson calls by hour, the full service cycle and fixed rules | `simulator/engine/` |
| 0.2 | `DispatchEnv`: semi-MDP with action mask, observation, reward and `info["dt"]`; identical call sequences for every policy | `simulator/environment/` |
| 0.3 | Both baselines: closest by road time (always action 0) and by straight line (`info["closest_straight"]`) | in the env |
| 0.4 | Call rates calibrated for 40 / 50 / 60% load | `simulator/utils/calibrate.py` |

### Stage 1: foundations (start now, due Tue Dec 8)

| # | Deliverable | Where | Needs | Done when |
|---|---|---|---|---|
| 1 | **DataSF fits**: severity mapping, severity shares, transport probabilities, hourly weights, on-scene and unload times, road speeds; then recalibrate call rates | `data/`, values into `simulator/simulator_config.py` | – | no `# PLACEHOLDER` left on fitted values and the tests pass (if not ready by Dec 8, placeholders stay and the report says so) |
| 2 | **Map set**: 20 maps of at least two types, 10 training and 10 held out | `data/maps/train/`, `data/maps/heldout/` | – | every map loads in `DispatchEnv` and closest-unit has been run on each type |
| 3 | **Evaluation harness** with all seven metrics (below) | `evaluation/` | – | both baselines produce the full metric table on the default map |
| 4 | **PPO agent**: MaskablePPO, separate 2 × 64 actor and critic, actor that never sees `obs["critic"]`, γ^Δt discounting in the rollout buffer | `agent/` | – | a short training run on the default map takes no masked action and is scored by step 3 |
| 5 | **E2 reward arms A–C** | `simulator/environment/rewards.py` | – | each returns hand-checked values |
| 6 | **BC actor**: 200,000 closest-unit decisions, actor pretrained on them, critic warmed up | `evaluation/` | 4 (same network) | the BC-only policy is scored by step 3, with its agreement with the teacher |
| 7 | **Surge episodes** for E4: call rate doubled for 1 h; the agent's λ(t) input stays at the normal forecast | `simulator/` | – | a reset option and a test |

### Stage 2: first result (Dec 8–9)

| # | Deliverable | Needs | Done when |
|---|---|---|---|
| 8 | **E1: does the agent beat current practice?** Agent with reward D, 5 seeds, trained on the training maps at all loads; evaluated against both baselines | 1–4 | metric table with 95% CIs and learning curves |

### Stage 3: the two core studies (Dec 9)

| # | Deliverable | Needs | Done when |
|---|---|---|---|
| 9 | **E2: how does the reward change who is served?** Arms A, B and C, 5 seeds each; D is the E1 agent | 5, 8 | metrics per arm, by severity and by zone |
| 10 | **E3: does imitation learning help PPO?** PPO from scratch (the E1 agent), BC only, and BC then PPO (5 seeds) | 6, 8 | learning curves, steps to match closest-unit, final score and agreement with the teacher for each arm |

### Stage 4: generalisation (Dec 9–10)

| # | Deliverable | Needs | Done when |
|---|---|---|---|
| 11 | **E4: does it generalise?** The E1 and E3 agents on the held-out maps and on surge episodes, neither seen in training. Evaluation only, no training | 2, 7, 8, 10 | metric table for each agent on both |

### Stage 5: report (Dec 10)

| # | Deliverable | Needs |
|---|---|---|
| 12 | **Report**: each lane writes its own section with the evidence for its claims; one person integrates and edits | 8–11 |

## Evaluation protocol (shared by every experiment)

- **Episodes:** every policy and baseline runs the same episodes. Use 10
  episodes per map and load, with `env.reset(seed=s, options={"map_id": i,
  "load": L})` for `s` in 10000–10009. The same seed gives the same calls
  whatever the policy does. Training never uses these seeds.
- **Maps and loads:** training maps for E1–E3, held-out maps only in E4;
  loads `C.LOADS` (40 / 50 / 60%).
- **Warm-up:** score only calls with `t_call >= 3600`. The first hour starts
  with every unit idle, so it is easier than steady state.
- **Seeds:** 5 training seeds per agent arm; report the mean with a 95% CI
  across seeds.
- **Runs:** every run takes `--seed` and writes to `runs/<date>-<name>/`
  (config, learning curve, checkpoint). Never overwrite an existing run
  folder; fail instead.

Run the local E1/E2 evaluator from the repo root:

```bash
python -m evaluation.evaluate --output-dir runs/evaluation-YYYY-MM-DD
```

By default it scores final models and saved checkpoints on the full protocol.
Use `--final-only` to score final models only. It writes `metrics.csv`,
`final_arm_summary.csv`, and `metadata.json` under the requested output folder.
For independent validation, set `--seed-start` and `--seed-count` to a new seed
range; keep the official evaluation seeds separate for final confirmation.

`--maps heldout` scores the same policies on the 10 held-out maps (E4).
The evaluator also scores a third reference, `coverage_rule`: the closest
unit for critical calls, and for other calls the free unit with the least
coverage lost among those arriving at least 4 min before the goal. It writes
`episodes.csv` (on-time counts per episode, severity and policy), which
`python -m evaluation.compare <evaluation-dir>` turns into
`paired_summary.csv`: each policy's difference from closest-by-road on the
same episodes, in percentage points, with a 95% CI across training seeds and
one across episodes, overall and per load.

`--surge-hour h` doubles the call rate during episode hour `h` (E4 surges)
while the policy's demand input stays at the normal forecast. With a surge,
`episodes.csv` counts only calls in the surge hour and the hour after it;
`metrics.csv` still covers every scored call. `runs/steady/evaluate_surge.sh`
runs it for the main agents on both map sets.

**Metrics,** computed from the per-call records in `info["calls"]` (T is the
time from the call to the first unit's arrival; τ is 270 / 600 / 1200 s for
critical / urgent / non-urgent):

| Metric | Definition |
|---|---|
| On-time rate per severity | share of calls with T ≤ τ (headline; SF's goal is 90%) |
| p90 response time per severity | 90th percentile of T |
| Mean lateness | mean of max(0, T − τ) over all calls |
| Worst 1% of waits | 99th percentile of T over all calls |
| Late rate per zone (equity) | share of calls with T > τ in each of the 16 zones; report the worst zone and the spread |
| Non-closest dispatches | among calls the policy sent a unit to directly (`closest_road` ≠ −1 and not `held`), the share where `unit` ≠ `closest_road` |
| HOLD rate | among calls the policy decided on (`closest_road` ≠ −1), the share with `held` true. Calls with `closest_road` = −1 queued because no unit was free, so no decision was made |

## Out of scope

Cut on Dec 7 to make the Dec 10 handoff:

- E3's fourth arm (BC then PPO with an auxiliary BC loss): the most custom
  code for one arm.
- E4 on an unseen map *type*: only if a third map type gets built anyway.
- The proposal's 80% load (replaced by 40 / 50 / 60%), realistic SF-sized
  maps, and every stretch goal.

What changed from the proposal and why: [`simulator/README.md`](simulator/README.md),
"Scope cut (Dec 7)", and [`CONTRACT.md`](simulator/agent_interface/CONTRACT.md).
