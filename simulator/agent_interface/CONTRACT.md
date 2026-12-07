# Environment–agent contract v1.1

Frozen **Fri Nov 27, 2026**. Changes after that go to Josh and Addy first and
bump `CONTRACT_VERSION` in `contract.py`. Owner: Justin.

**v1.1 (Nov 27, before any agent work):** slots sorted by ETA, per-slot
on-time slack, severity-budget coverage, elapsed-aware time to free, log-scaled
waits, λ(t) moved to the actor, load input removed, new critic inputs. Policy
77 → 87, critic 10 → 11. Results from v1.0 are not comparable.

**Planned v1.2 (decided Dec 7, scope cut for the Dec 10 handoff; goes to Josh
and Addy before it is built):**

- `"policy"` drops the `coverage` block (3), and `coverage_lost` uses only
  the critical budget: a node is covered if some free unit reaches it with
  ETA ≤ 270 s, turnout included. No w_s · π_s weighting. Policy 87 → 84;
  critic unchanged (11).
- The Nov 27 plan for v1.2 (16 padded slots with an absent flag) is cut.

**Built Dec 7 (no change to spaces, mask or reward):** loads are
`[0.4, 0.5, 0.6]` (70% and 80% leave a backlog after peak hours), and maps are
plain JSON files instead of Tiled `.tmj`.

Until v1.2 is built, the rest of this file is v1.1 with the Dec 7 changes,
which the environment implements exactly:

```python
from simulator.environment.env import DispatchEnv
```

Code constants live in `agent_interface/contract.py` (`OBSERVATION_SPACE`,
`ACTION_SPACE`, `OBS_SLICES`, `UNIT_FIELDS`, `CRITIC_SLICES`, `INFO_KEYS`,
`CALL_RECORD_KEYS`). Never hardcode indices.

## Episode

- Semi-MDP: one `step()` = one dispatch decision for the call that just
  arrived. Time between decisions varies; discount with γ^`info["dt"]`.
- `DispatchEnv(maps=[paths], loads=[0.4, 0.5, 0.6], reward_fn=reward_d)`.
  `maps` are JSON map files (default: `simulator_config.DEFAULT_MAP`); loads
  default to `C.LOADS`.
  Each `reset` samples map, load and start hour uniformly.
- `reset(seed, options={"map_id": int, "load": float, "start_hour": int})`:
  any option given pins that part. `map_id` indexes the `maps` list. The same
  seed gives the same episode whichever options are pinned.
- Cold start: all units idle at their posts.
- 12 h of arrivals (v1.1; the proposal had 6 h), then the queue drains. `terminated=True` on the step after
  which no call needs a decision; `truncated` is always `False`.

## Action

`Discrete(7)`: 0–5 = send the unit in **slot** 0–5, 6 = HOLD (the call waits in
the queue; the next freed unit takes the most severe waiting call, oldest
first).

Slots are re-sorted every step: free units by ETA to the call, then busy units
by ETA (ties: unit id). Slot 0 is always the closest free unit, so the
closest-unit baseline is "always action 0". The env maps slots back to units;
call records keep real unit ids.

## Mask: `env.action_masks()`

Bool array, shape `(7,)`, at least one `True` (MaskablePPO convention).

- Slot `i` is legal only if its unit is `IDLE_AT_POST` or `RETURNING`.
- HOLD is illegal when no unit is `EN_ROUTE`, `ON_SCENE`, `TRANSPORTING` or
  `UNLOADING` (nothing would ever serve the held call).
- For a critical call, HOLD is also illegal unless a transporting/unloading
  unit's expected ETA beats the best free unit's ETA by ≥ 30 s and no other
  critical call is waiting.

## Observation: `Dict`

| Key | Shape | Who may read it |
|---|---|---|
| `"policy"` | `Box(87,)` float32 | actor and critic |
| `"critic"` | `Box(11,)` float32 | critic only: future randomness no dispatcher knows |

The actor gets everything a dispatch centre knows or forecasts. Only outcomes of
future randomness are privileged.

### `"policy"` (87)

| Slice (`OBS_SLICES`) | Dims | Encoding |
|---|---|---|
| `units` | 6 × 11 | per slot, sorted as above (slot i = action i); see below |
| `severity` | 3 | one-hot: critical, urgent, non-urgent |
| `queue_count` | 3 | per severity, `min(count / 6, 2)` |
| `queue_wait` | 3 | per severity, log1p(longest current wait / 240) |
| `fleet` | 6 | share of units in each state |
| `coverage` | 3 | per severity, demand share a free unit reaches on time (ETA ≤ τ_s) |
| `time_of_day` | 2 | sin, cos of 2π · hour / 24 |
| `lambda` | 1 | mean call rate λ(t) / the map's 60%-load mean rate, clipped at 10 |

Per-slot block (`UNIT_FIELDS`, offsets within each 11-dim block):

| Field | Offset | Meaning |
|---|---|---|
| `status` | 0–5 | one-hot over `IDLE_AT_POST, EN_ROUTE, ON_SCENE, TRANSPORTING, UNLOADING, RETURNING` |
| `eta` | 6 | expected time to reach the call / 240 (see ETA) |
| `rank` | 7 | rank of `eta` among all 6 units (0 = soonest) / 5 |
| `time_to_free` | 8 | log1p(expected time until free / 240); 0 if idle or returning |
| `coverage_lost` | 9 | reward-weighted coverage with this unit minus without it; 0 if busy (see Coverage) |
| `slack` | 10 | (τ_s − eta) / 240 for this call's severity, clipped to ±10; > 0 means on time |

ETA:

- idle at post: 60 s turnout + road time from the post
- returning: time to finish its current road edge + road time from that node
  (no U-turns, no turnout). This equals the real response time if sent.
- busy: expected time until free + road time from where it will be freed,
  averaged over transport / no transport with probability p_s

Expected time until free uses known travel legs plus the median *remaining*
on-scene or unloading time given the time already spent in that phase
(`sim.remaining`, a lognormal conditional median). The transport leg is
weighted by p_s until the transport outcome is known. This one estimator drives
`eta`, `time_to_free`, the HOLD mask and `closest_road`, so they never
disagree.

Coverage: a node is covered for severity s if some free unit (idle or
returning, from where it would start) reaches it with ETA ≤ τ_s, turnout
included (270 / 600 / 1200 s). `coverage` is the covered demand share per
severity. `coverage_lost` combines the three with weights w_s · π_s
(normalised), so leaving a critical-heavy area costs most. π_s is citywide in
v1; a per-node severity mix plugs into the same formula.

Linear time features are / 240 s and clipped at 10; `time_to_free` and
`queue_wait` use log1p(t / 240). Observations are clipped to the declared Box
bounds.

λ(t) is the forecast mean rate, not an observed count; the policy has no rate
memory.

### `"critic"` (11)

| Slice (`CRITIC_SLICES`) | Dims | Meaning |
|---|---|---|
| `true_time_to_free` | 6 | per slot, log1p(true remaining time until free (actual sampled durations) / 240) |
| `time_to_next_call` | 1 | log1p(time until the next arrival / 240); 10 when no arrivals remain |
| `next_call_severity` | 3 | one-hot severity of the next arrival; zeros when none remain |
| `time_left` | 1 | share of the 12 h arrival window left (0 during the drain) |

The calls are drawn before the episode and do not depend on the policy, so
conditioning the critic on them lowers variance without biasing the policy.

**Reward scaling (agent side):** episode returns vary about 40× across loads.
Normalise rewards for the critic during training (e.g. SB3 `VecNormalize` with
`norm_obs=False`); report raw rewards.

## Reward

Per call, credited when its first unit arrives (T = queue wait + turnout +
travel):

```text
r = w_s * ( +1                                    if T <= tau_s
            -min(((T - tau_s)/sigma_s)^k_s, 10)   otherwise )
```

| | critical | urgent | non-urgent |
|---|---|---|---|
| w_s | 3 | 1.5 | 0.5 |
| tau_s (s) | 270 | 600 | 1200 |
| sigma_s (s) | 60 | 120 | 300 |
| k_s | 2 | 2 | 1 |

tau_s are San Francisco EMS Agency goals, each met 90% of the time
([SF.gov, Response times for 911 calls](https://www.sf.gov/data/response-times-911-calls)):

- critical 270 s: the 4.5-min goal for the first basic-life-support vehicle on
  scene. Applied to the first ambulance, because the model has no fire-engine
  first responders.
- urgent 600 s: the Code 3 (life-threatening) ambulance goal.
- non-urgent 1200 s: the Code 2 (not life-threatening) ambulance goal.

SF measures from dispatch to on scene. T here starts at call arrival and
includes queue wait on purpose: from dispatch, holding a call would cost
nothing.

The **step reward** is the sum over calls whose first unit arrived between this
decision and the next one. That includes held and queued calls, and the last
step includes the whole drain. Credit is delayed and not tied to the action
just taken. E2 arms pass their own `reward_fn(rec)`, where `rec` is the call
record below without `reward`; `reward_d` and future reward functions live in
`simulator/environment/rewards.py`.

## `info`

| Key | Type | Meaning |
|---|---|---|
| `dt` | float | seconds since the previous decision (0 after `reset`) |
| `closest_straight` | int | slot of the closest free unit by straight-line distance (-1 at terminal) |
| `closest_road` | int | slot of the free unit with the lowest ETA; always 0 (-1 at terminal) |
| `calls` | list[dict] | one record per call credited this step |

Call record keys (`CALL_RECORD_KEYS`): `call_id`, `t_call` (s since episode
start), `severity`, `zone` (4 × 4-block zone, 0–15), `unit`,
`closest_straight`, `closest_road` (real unit ids, not slots; -1 if the call
queued without a decision),
`T`, `held`, `reward`.

## Agent architecture (decided Dec 7; agent side, not contract)

Stock MaskablePPO (sb3-contrib) with an MLP policy on `"policy"`. Sorted slots
give a flat MLP most of what a shared per-slot scorer would: slot 0 is always
the closest free unit, so the policy only has to learn when to deviate from
action 0. The shared-slot-scorer design (Nov 28) was cut for the Dec 10
handoff and moved to stretch goal 1.

SB3's default `MultiInputPolicy` feeds every `Dict` key to both the actor and
the critic, so keeping `"critic"` away from the actor needs a small custom
features extractor.
