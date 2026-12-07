# Simulator

Event-driven EMS dispatch simulator for a 16 × 16 grid city, with a Gymnasium
interface for the PPO agent. Inputs from DataSF and the map set come from
[`data/`](../data/README.md); the agent lives in [`agent/`](../agent/README.md).

The agent's only decision is **which unit to send** when a call arrives (or
HOLD). Everything else follows fixed rules.

**Agent-facing spec: [`agent_interface/CONTRACT.md`](agent_interface/CONTRACT.md)**
(v1.1, Fri Nov 27, 2026; amended before any agent work; v1.2 trims planned
Dec 7). This README covers how the simulator works inside, as decided after
the Dec 7 scope cut. Where the code still differs, the checklist below says so.

## Scope cut (decided Dec 7)

The final handoff is Dec 10, so the design was cut back to the proposal's
feasibility. Each change since the proposal was judged as if nothing had been
built: kept when it is cheap and fixes a bug or helps the agent learn, cut
when it adds realism the research question doesn't need. The full
keep/trim/cut list with reasons is in `README_UPDATES.md`.

- **Cut:** realistic SF-density maps and the size sweep; contract v1.2 as
  planned Nov 27 (16 padded slots); the SF-modelled map type and the headroom
  gate; Tiled maps; engine support for fleets over 6 units and other map
  sizes; MP4 replays; the shared-slot-scorer agent (agent side).
- **Trimmed:** coverage features (one critical threshold, contract v1.2);
  the map set (two or three types); loads 40 / 50 / 60%.

**Code checklist.** The rest of this README describes the result.

- [x] Size-sweep and fleet-generality code removed (kept in the git stash
  "Size sweep + fleet generality (cut Dec 7, kept for reference)"): no scipy
  route cache, per-map block size, extra posts or hospitals, or `Sim.hold`.
- [x] Maps are plain JSON (`maps/default.json`, converted from the Tiled map
  with an unchanged episode fingerprint). The Tiled loader and tileset are
  gone, and `City` checks road types and map keys.
- [x] MP4 replays removed; `plot_city` stays.
- [x] Loads 40 / 50 / 60%, all calibrated with `utils/calibrate.py`. 70% was
  tried first and dropped: the queue kept growing through the episode (57% of
  calls found no free unit).
- [ ] E4 surge episodes (call rate doubled for 1 h, λ(t) input left at the
  forecast): not built. Needs a reset option and a separate true rate in
  `Sim`.
- [ ] Contract v1.2 (coverage trim), after the agent and evaluation owners
  have seen it: `CONTRACT.md`, "Planned v1.2".

## Quick start

From the repo root:

```bash
pip install -r requirements.txt
python -m simulator.utils.test_env    # acceptance checks, ~2 s
```

```python
from simulator.environment.env import DispatchEnv
env = DispatchEnv()                          # default map, all three loads
obs, info = env.reset(seed=0, options={"load": 0.6})
obs, reward, terminated, truncated, info = env.step(info["closest_road"])
```

Run code from the repo root so the `simulator` package imports. (The notebook
runs from `simulator/` and puts the repo root on the path itself.)

## Layout

```text
simulator/
├── simulator_config.py   # every number + DEFAULT_MAP, CRITICAL (placeholders marked)
├── engine/
│   ├── city.py           # JSON map -> road graph, all-pairs Dijkstra
│   └── sim.py            # discrete-event core
├── environment/
│   ├── env.py            # DispatchEnv
│   └── rewards.py        # reward_fn(rec): reward_d now, E2 arms / stretch rewards later
├── agent_interface/
│   ├── contract.py       # spaces, OBS_SLICES, info keys
│   └── CONTRACT.md       # the agent-facing spec
├── maps/                # JSON maps (default.json)
├── utils/
│   ├── render_env.py     # plot_city (map view)
│   ├── calibrate.py      # LAMBDA_BAR per load (closest-unit busy fraction)
│   └── test_env.py       # acceptance checks (plain asserts)
└── simulator.ipynb       # smoke test and sanity plots
```

Dependency direction: `environment` imports `engine` and `agent_interface`.
`engine` and `agent_interface` import only `simulator_config`. `utils` imports
the other packages, and only the notebook imports `utils`. The engine never
imports Gymnasium.

Dependencies (`requirements.txt` at the repo root): numpy, gymnasium,
matplotlib (`utils/render_env.py` and the notebook). No test framework.

## engine/

| Piece | Spec |
|---|---|
| Map | 16 × 16 grid of intersections, 1/8-mi blocks. Side and main roads per row/column, highways, blocked cells, posts, hospitals, demand. Loaded from a JSON map (see `maps/`). Validated on load. |
| Travel | Dijkstra on the road graph when the map loads: all-pairs times and paths (`City.T`, `City.path`); 256 nodes, so no cache. Node positions in miles in `City.xy`; straight-line miles (`City.miles`, for the straight-line baseline) and equity zones (`City.zone`, `ZONE_BLOCKS` = 4-block squares) are derived from `xy`. Only `City.__init__` and `City.load` know the grid; nothing else uses row/column. |
| Moving units | Every drive stores a timetable of `(node, arrival_time)` along its route. A unit dispatched mid-drive first finishes its current edge (no U-turns): `next_node, t_arrive` = first timetable entry with `t_arrive >= now`, `ETA = (t_arrive - now) + road_time[next_node][call]`, and the new route starts from `next_node` at `t_arrive`. Pessimistic, no position snapping, and the predicted ETA equals the real arrival (tested). |
| Fleet | 6 units at 4 posts, 1–2 hospitals, 1/8-mi blocks (`BLOCK_MILES`); `City` checks the posts and hospitals, `DispatchEnv` checks the 6 units (`V1_N_UNITS`). Unit → post assignment comes from the map file (`unit_posts`). `Sim.dispatch(call, u)` sends unit `u`, or holds the call when `u` = 6 (`HOLD_ACTION`), so fleets over 6 are not supported (cut Dec 7). |
| Calls | Poisson, λ(t) = λ̄ · h(hour), piecewise constant per hour. Location drawn from the map's demand grid. The 24 hourly weights and severity shares π_s are fitted from DataSF (`data/README.md`); λ̄ for each load comes from `utils/calibrate.py`. |
| Service | 60 s turnout (only when dispatched idle at post) → travel → on scene (lognormal) → transport with prob. p_s to the nearest hospital by road time → unloading (lognormal) → free. |
| Fixed rules | Freed unit takes the most severe waiting call, oldest first, else returns to post. No backfilling of empty posts. No redirecting en route units. Who may take a call is decided in one place, `Sim.can_dispatch(unit, call)` (v1: idle or returning); the mask, `dispatch` and the closest-unit baselines all use it. If no unit is free, the call queues and no decision is made. |

Unit states: `IDLE_AT_POST`, `EN_ROUTE`, `ON_SCENE`, `TRANSPORTING`,
`UNLOADING`, `RETURNING`.

Event types: `CALL_ARRIVAL`, `UNIT_ARRIVES_SCENE`, `SCENE_DONE`,
`ARRIVE_HOSPITAL`, `UNLOAD_DONE`, `ARRIVE_POST`. Every processed event is
appended to `sim.log` as `(t, event, unit_id, call_id)`, and every drive to
`sim.trace` as `(unit_id, t_start, timetable, arrive_event, call_id)` (the
episode fingerprint hashes it; nothing in the engine reads it).

**Determinism / common random numbers.** When a `Sim` is created, it
pre-generates the full call list from its seed: arrival time, location,
severity, on-scene duration, transport flag, unloading duration. Nothing else
in the engine is random, so every policy sees identical calls for the same
(map, load, seed, start hour). The evaluation protocol requires this, and a
test checks it.

## environment/

`DispatchEnv` (`env.py`) wraps the engine in a Gymnasium semi-MDP. One
`step()` = one dispatch decision. `maps` is a list of JSON map paths (default:
`simulator_config.DEFAULT_MAP`). `reset` draws map, load, start hour and the
simulation seed from `np_random` in a fixed order, then applies any pinned
`options`. Cold start: all units idle at their posts. Episodes run 12 h of
arrivals (`EPISODE_HOURS`; the proposal had 6 h), then drain until every call is
served.

**Loads (decided Dec 7): 40 / 50 / 60% busy.** A load is closest-unit's busy
fraction (dispatch to available, all units, hours 1–12), and
`utils/calibrate.py` finds the mean call rate λ̄ that hits it. Every load must
recover after peaks rather than build an ever-growing backlog. Under
closest-unit on the default map (20 episodes, placeholder service times,
Dec 7):

| Load | λ̄ (calls/h) | No free unit | p90 response, crit / urg / non | Mean queue, hours 1–12 |
|---|---|---|---|---|
| 40% | 3.59 | 7% | 5 / 5 / 5 min | – |
| 50% | 4.50 | 23% | 11 / 12 / 17 min | – |
| 60% | 5.44 | 31% | 11 / 18 / 30 min | 0.1–1.2, no steady rise |
| 70% (dropped) | 6.25 | 57% | 16 / 32 / 199 min | rises from 0.7 to 4.2 by hour 9 |
| 80% (proposal, dropped) | 7.44 | 75% | 18 / 63 / 354 min | – |

The constant fleet meets hourly demand that varies about 3× across the day,
so above about 60% average load the peaks leave a backlog that doesn't clear,
and results would measure the queue rather than dispatch.

The reward function is a constructor argument (`reward_fn(rec)`, default
`reward_d` from `rewards.py`) so E2 can run arms A–D. `rec` is the call record
from `info["calls"]` without its `reward` key, so new rewards (equity by zone,
HOLD penalties, non-closest penalties) go in `rewards.py` with no env or
contract change.

Spaces, mask, observation, reward and `info` are specified in `CONTRACT.md`.

**Agent inputs, v1.1 (decided Nov 27, Q53–Q63).** Amended in place of v1.0
because no agent work had started; one fingerprint change.

| Decision | Why |
|---|---|
| Slots sorted each step (free by ETA, then busy); action i = slot i; slot 0 = `closest_road` | slot meaning is the same on every map (held-out maps, E4); BC target is "action 0" |
| One estimator: time to free uses the median *remaining* on-scene/unload time given time spent (`sim.remaining`); it drives ETA, the HOLD mask and `closest_road` | mask and features never disagree; a dispatcher knows elapsed time |
| Coverage per severity with ETA ≤ τ_s (turnout included), free units = idle + returning; `coverage_lost` weighted by w_s · π_s; current `coverage` (3) to the actor. **Trimmed in v1.2 (Dec 7):** `coverage_lost` uses only the critical budget (ETA ≤ 270 s) and the `coverage` block is dropped (policy 87 → 84). | matches the reward's tightest target (210 s of travel, not 240 s); the per-severity weighting was more code for a refinement |
| Per-slot on-time slack (τ_s − ETA) / 240 | "can this unit make it" becomes a sign check |
| log1p(t / 240) for time to free and longest queue wait | overload stays readable past 40 min |
| λ(t) (forecast mean rate) moves to the actor; load input dropped | dispatch centres have demand forecasts; load follows from λ(t) and time of day |
| Critic only = future randomness: true time to free (6), time to next call, next call severity, time left in the arrival window | no dispatcher knows these; calls are policy-independent, so no bias. Time left fixes a value-estimate bug (hour 1 vs 5.9 looked the same) |
| Reward normalised for the critic on the agent side; raw rewards reported | returns vary ~40× across loads |

Not adopted: an observed call rate (λ(t) is given), the raw demand heatmap
(coverage distils it), map identity, a held-call ETA input (add only if trained
agents hold > ~5% of calls), agent decisions for freed units (stretch 4).
None of v1.1 is measured against closest-unit yet.

## maps/

Maps are plain JSON files, one per map, holding the dict `City` takes (v1.0's
format; Tiled maps were cut on Dec 7). `default.json` is the hand-made
smoke-test map. The 20-map set uses the same format and lives in `data/maps/`
(`data/README.md`).

| Key | Contents |
|---|---|
| `name` | map name |
| `grid_size` | 16 |
| `row_types`, `col_types` | 16 entries each, `"main"` or `"side"` (row 0 / column 0 first) |
| `blocked` | `[row, col]` cells that are parks or water |
| `posts` | 4 `[row, col]` cells, numbered in list order |
| `hospitals` | 1–2 `[row, col]` cells |
| `unit_posts` | 6 entries, the post index of each unit |
| `demand` | 16 rows of 16 relative call densities; 0 on blocked cells |
| `highways` | one list of `[row, col]` interchanges per highway, joined in order at highway speed; edges can span many blocks (length is straight-line) |

`City` rejects a map that breaks any rule: wrong row, column or demand sizes,
a road type other than `main` / `side`, not 4 posts or not 1–2 hospitals, a
unit at a post that doesn't exist, a post or hospital on a blocked cell,
negative or all-zero demand, demand on a blocked cell, a highway point off the
map or on a blocked cell, or demand unreachable from the posts. `DispatchEnv`
also rejects a map without exactly 6 units (v1 contract). Road speeds are in
`simulator_config.ROAD_SPEED_MPH`. Draw a loaded map with `plot_city` in the
notebook to check what the simulator actually sees.

**Map set (decided Nov 27, trimmed Dec 7).** 20 maps on the same 16 × 16,
6-unit grid, from two or three *map types* (divided city, hotspot +
periphery, hospital-skewed), each built around a situation where sending the
closest unit is the wrong choice. 10 are for training and 10 are held out.
Results are reported per type. The types, split, file layout and checks are
in `data/README.md`. The SF-modelled type and the headroom gate were cut on
Dec 7.

λ̄ is calibrated on the default map against placeholder service times.
Recalibrate it whenever the maps or service times change;
`test_lambda_bar_calibrated` fails until you do.

**Realistic SF-density maps (cut Dec 7).** The Nov 27 plan matched SF's
citywide densities (0.30 calls/h and 0.62 units per sq mi, a hospital per
5.2 sq mi) and picked the map size with a closest-unit sweep (provisionally
5 mi, 16 units, 40 × 40). It was cut for the Dec 10 handoff because it adds
realism, not a better answer to when closest-unit is wrong. One finding stays
for the report's limitations: under closest-unit at SF's utilization (0.51),
about 24% of calls found no free unit with 6 units on a 3-mi SF-density map,
against about 3% on an SF-sized map with 30 units
(`runs/2026-11-28-size-sweep-placeholders-10x20-final`, placeholder service
times). Six-unit maps overstate how often every unit is busy. The other
`size-sweep` runs in `runs/` are superseded and can be deleted by hand.

## utils/

`render_env.py`: map drawing. It imports `engine` and `simulator_config`.
`test_env.py` holds the acceptance checks (below). MP4 episode replays
(`render_episode`) were cut on Dec 7.

`calibrate.py`: `python -m simulator.utils.calibrate [--load 0.4 0.5]
[--maps a.json b.json] [--episodes 20]` finds λ̄ per load by bisection on the
call rate. It runs closest-unit episodes with start hours spread evenly over
the day and seeds 0..n−1, until the mean busy fraction is within 0.002 of the
load. It prints each rate with the share of calls that found no free unit and
p90 response times. Copy the rates into `LAMBDA_BAR` by hand. It takes about
2 s.

`plot_city(city, demand=False)` draws a map: roads by type, highway,
blocked cells, hospitals, and each post as a blue die face with one pip per
unit. `demand=True` adds the call heatmap.

## utils/test_env.py

`python -m simulator.utils.test_env` from the repo root. No test
framework: plain-assert `test_*` functions, and the file's `__main__` block runs
each one, prints ok / FAIL with the traceback, and exits 1 if any failed.

- **Interface:** observations inside the contract space, mask is bool (7,)
  with at least one `True`, `info` and call-record keys, same seed →
  identical trajectory.
- **Dynamics:**
  - every call served by episode end, including held calls
  - mask never allows a busy unit
  - HOLD masked when nothing is busy
  - predicted ETA = real response time for every dispatch
  - call sequence independent of the policy
  - step reward = sum of the step's call records, and every call is credited
    exactly once
  - rewards match hand-computed values
  - episode fingerprint: a hash of six random-policy episodes (obs, masks,
    rewards, `info`, drives) equals `FINGERPRINT`. Refactors must keep it;
    update it only for a deliberate behaviour change.
- **v1.1 features:** slot 0 is `closest_road` at every decision, losing a
  unit never adds coverage, the elapsed-aware estimator equals the median at
  time 0.
- **Maps:** `default.json` loads with the expected posts, units, hospitals
  and a faster highway; broken copies (demand on a blocked cell, wrong unit
  total, bad road type, post on a blocked cell, three hospitals, highway off
  the map or in the park, a missing or unknown key) are each rejected.
- **Calibration:** each `LAMBDA_BAR` rate keeps closest-unit busy within 0.01
  of its load on the default map (20 episodes). Fails after a service-time or
  map change until `utils/calibrate.py` is rerun.

## simulator.ipynb

Map view (`plot_city`), one closest-unit episode and sanity plots
(response-time histogram, fleet state over time). Code lives in the `.py`
files; the notebook only imports and plots. After editing a `.py` file,
restart the kernel.

## Inputs and outputs

| From / to | What |
|---|---|
| `data/` → simulator | fitted values in `simulator_config.py` (`# PLACEHOLDER` lines) and the map set in `data/maps/`; see `data/README.md` |
| simulator → `agent/` | `DispatchEnv`, `CONTRACT.md`; see `agent/README.md` |
| simulator → evaluation | per-call records in `info["calls"]` (call time, severity, zone, unit sent, both closest units, T, HOLD flag, reward) |

**Headline metric (for evaluation):** % of calls on time (T ≤ τ_s) per severity,
against SF's 90% compliance goal, reported next to reward and mean response
time. τ_s and their SF sources are in `CONTRACT.md`, Reward.

**Warm-up excluded (decided Nov 27):** every metric uses only calls with
`t_call` ≥ 3600 s. Episodes start with the whole fleet idle, so the first hour
is easier than steady state. Training is unchanged.

## Inputs from data/

The DataSF fits (severity mapping, π_s, p_s, hourly weights, on-scene and
unload times, road speeds) and the map set are specified in
[`data/README.md`](../data/README.md): what each value is, how to fit it, where
it goes, and how to check it. Config values marked `PLACEHOLDER` in
`simulator_config.py` are dummies until then. Everything else in the config
is fixed by the proposal or by team decisions.

## Out of scope (report limitations)

- Fire-engine first responders (critical calls use the first-responder
  τ on the ambulance instead; see `CONTRACT.md`, Reward).
- Priority upgrades or downgrades en route; multiple units per call.
- Fleet size changing with shifts, and a shift-change depot.
- Choosing a hospital by its offload delay: units go to the nearest hospital
  by road time.
- Post-siting details (parking, crew amenities, noise).
- Realistic map size and fleet: every map is 2 × 2 mi with 6 units, which
  overstates how often every unit is busy (maps/, "Realistic SF-density maps").
- Real SF streets: maps are synthetic grids.

## Stretch (not in v1.0)

Out of scope for the Dec 10 handoff, along with the refactors below that
aren't done yet. Order (changed from the proposal's, which the report notes):
the agent should drop into any map, so generalisation comes first and the
decisions that replace fixed rules follow. Each goal is added alone and
compared with the basic agent.

| # | Goal | Plan | Status |
|---|---|---|---|
| 1 | Generalisation (v2): attention or shared-slot-scorer policy for any fleet size (proposal 4; the shared scorer was cut from v1 on Dec 7), severity mix by hour and zone (6), unknown call distribution (online demand estimate), 32 × 32 / varied maps | per-entity features + attention + per-unit scoring head; `CallModel`; env-side decayed demand estimate | design open (v2 Q2–Q12) |
| 2 | Redirect en route units to more severe calls (proposal 3) | `can_dispatch` allows `EN_ROUTE` → strictly more severe call (mask enforces it). The old call goes back in the queue, wait clock still running from its arrival. | rules decided; `can_dispatch` built |
| 3 | Backfill empty posts (proposal 2) | System Status Management (SSM) style move-ups. **Trigger:** the number of available units drops. **Who:** only `IDLE_AT_POST` units (retargeting a returning unit is stretch 4). **Limit:** a unit may move up once per dispatch cycle; the mask blocks a second move until it has gone `EN_ROUTE` again. **Effect:** the unit's assigned post changes (no home station), and it returns there when freed. **Arms:** no backfill / fixed compliance table (max demand coverage per available-unit count, computed once per map) / agent. **Cost:** no reward penalty; relocation count and minutes reported as secondary metrics. | rules decided; built after decision points |
| 4 | Agent decisions for freed units (proposal 1) | only on v2: the per-unit scoring head also scores waiting calls and posts; the obs carries a decision-type one-hot (call / freed unit / backfill) | decided: waits for v2 |
| 5 | Real SF streets, OpenStreetMap (proposal 5) | second loader (OSMnx GraphML) that fills the same `City` fields; `City.__init__` takes nodes + edges when this starts | `City.xy` done |

Refactors that make these swaps instead of rewrites (decided):

| Refactor | When | Check |
|---|---|---|
| `reward_fn(rec)` gets the whole call record | done (before the freeze) | hand-computed reward test |
| `Sim.can_dispatch(unit, call)`: one legality rule | done | episode fingerprint unchanged |
| `City.xy`: miles and zones derived from coordinates | done | fingerprint unchanged; zones equal the old formula |
| Fleet size from the map; v1 env checks 6 (`V1_N_UNITS`) | done | fleets over 6 need HOLD split from unit ids in `Sim.dispatch` first (cut Dec 7) |
| `CallModel` (`rate(t)`, `location(rng, t)`, `severity(rng, t, node)`); default reproduces today's calls | after the freeze | call lists identical before/after |
| Decision points: `Sim.advance()` returns `Decision(kind, …)`; fixed rules become functions passed to `Sim` (`on_free`, `on_post_empty`) | week after the freeze, before stretch 2–4 | v1 episodes identical |
| Per-entity feature functions (`_unit_row`, `_call_row`, `_queue_rows`) shared by v1 layout and v2 entity arrays | with decision points | v1 obs byte-identical |

The episode fingerprint is a hash of six random-policy episodes (obs, masks,
rewards, `info`, drives); every refactor above must leave it unchanged.
