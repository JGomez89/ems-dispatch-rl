# Simulator

Event-driven EMS dispatch simulator for a 16 × 16 grid city, with a Gymnasium
interface for the PPO agent. Owner: Justin.

The agent's only decision is **which unit to send** when a call arrives (or
HOLD). Everything else follows fixed rules.

**Agent-facing spec: [`agent_interface/CONTRACT.md`](agent_interface/CONTRACT.md)**
(v1.1, Fri Nov 27, 2026; amended before any agent work). This README covers how the simulator works
inside.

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
│   ├── city.py           # Tiled map -> road graph, all-pairs Dijkstra cache
│   └── sim.py            # discrete-event core
├── environment/
│   ├── env.py            # DispatchEnv
│   └── rewards.py        # reward_fn(rec): reward_d now, E2 arms / stretch rewards later
├── agent_interface/
│   ├── contract.py       # spaces, OBS_SLICES, info keys
│   └── CONTRACT.md       # the agent-facing spec
├── maps/                # Tiled maps (default.tmj) + shared tileset
├── utils/
│   ├── render_env.py     # plot_city (map view) + render_episode (MP4 replay)
│   └── test_env.py       # acceptance checks (plain asserts)
└── simulator.ipynb       # smoke test and sanity plots
```

Dependency direction: `environment` imports `engine` and `agent_interface`.
`engine` and `agent_interface` import only `simulator_config`. `utils` imports
the other packages, and only the notebook imports `utils`. The engine never
imports Gymnasium.

Dependencies (`requirements.txt` at the repo root): numpy, gymnasium,
matplotlib (`utils/render_env.py` and the notebook). No test framework. MP4
replays also need ffmpeg (`brew install ffmpeg`), which is not a pip package.

## engine/

| Piece | Spec |
|---|---|
| Map | 16 × 16 grid of intersections, 1/8-mi blocks. Side and main roads per row/column, highways, blocked cells, posts, hospitals, demand. Loaded from a Tiled map (see `maps/`). Validated on load. |
| Travel | Dijkstra on the road graph, all-pairs times and paths cached per map (`City.T`, `City.path`). Node positions in miles in `City.xy`; straight-line miles (`City.miles`, for the straight-line baseline) and equity zones (`City.zone`, `ZONE_BLOCKS` = 4-block squares) are derived from `xy`. Only `City.__init__` and `City.load` know the grid; nothing else uses row/column. |
| Moving units | Every drive stores a timetable of `(node, arrival_time)` along its route. A unit dispatched mid-drive first finishes its current edge (no U-turns): `next_node, t_arrive` = first timetable entry with `t_arrive >= now`, `ETA = (t_arrive - now) + road_time[next_node][call]`, and the new route starts from `next_node` at `t_arrive`. Pessimistic, no position snapping, and the predicted ETA equals the real arrival (tested). |
| Fleet | 4 posts, 1–2 hospitals. Unit → post assignment and fleet size come from the map file; the engine runs any fleet size. The v1 env requires 6 units (`V1_N_UNITS`, checked in `DispatchEnv`), because 6 is a contract rule, not a simulator rule. |
| Calls | Poisson, λ(t) = λ̄ · h(hour), piecewise constant per hour. Location drawn from the map's demand grid. 24 hourly weights, λ̄ (for 40/60/80% load) and severity shares π_s are fitted inputs from Anjali. |
| Service | 60 s turnout (only when dispatched idle at post) → travel → on scene (lognormal) → transport with prob. p_s to the nearest hospital by road time → unloading (lognormal) → free. |
| Fixed rules | Freed unit takes the most severe waiting call, oldest first, else returns to post. No backfilling of empty posts. No redirecting en route units. Who may take a call is decided in one place, `Sim.can_dispatch(unit, call)` (v1: idle or returning); the mask, `dispatch` and the closest-unit baselines all use it. If no unit is free, the call queues and no decision is made. |

Unit states: `IDLE_AT_POST`, `EN_ROUTE`, `ON_SCENE`, `TRANSPORTING`,
`UNLOADING`, `RETURNING`.

Event types: `CALL_ARRIVAL`, `UNIT_ARRIVES_SCENE`, `SCENE_DONE`,
`ARRIVE_HOSPITAL`, `UNLOAD_DONE`, `ARRIVE_POST`. Every processed event is
appended to `sim.log` as `(t, event, unit_id, call_id)`, and every drive to
`sim.trace` as `(unit_id, t_start, timetable, arrive_event, call_id)` (replays
only; nothing in the engine reads it).

**Determinism / common random numbers.** When a `Sim` is created, it
pre-generates the full call list from its seed: arrival time, location,
severity, on-scene duration, transport flag, unloading duration. Nothing else
in the engine is random, so every policy sees identical calls for the same
(map, load, seed, start hour). The evaluation protocol requires this, and a
test checks it.

## environment/

`DispatchEnv` (`env.py`) wraps the engine in a Gymnasium semi-MDP. One
`step()` = one dispatch decision. `maps` is a list of `.tmj` paths (default:
`simulator_config.DEFAULT_MAP`). `reset` draws map, load, start hour and the
simulation seed from `np_random` in a fixed order, then applies any pinned
`options`. Cold start: all units idle at their posts. Episodes run 12 h of
arrivals (`EPISODE_HOURS`; the proposal had 6 h), then drain until every call is
served. λ̄ is calibrated on 12 h episodes, and the 80% load must recover
after peaks rather than build an ever-growing backlog. Not yet true on
`default.tmj`: under closest-unit at 80%, 72% of calls (after the warm-up
hour) arrive with no free unit, and the slowest 10% of non-urgent calls wait
over 5.6 h (20 seeds, Nov 27).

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
| Coverage per severity with ETA ≤ τ_s (turnout included), free units = idle + returning; `coverage_lost` weighted by w_s · π_s; current `coverage` (3) to the actor | matches what the reward pays for (critical budget is 210 s of travel, not 240 s); a per-node severity mix plugs in later |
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

Maps are [Tiled](https://www.mapeditor.org/) JSON maps (`.tmj`), one file per
map, all sharing the tileset `dispatch.tsj` / `dispatch.png`. Open a map in
Tiled to see and edit it. `default.tmj` is the hand-made smoke-test map; Anjali
delivers the real 20-map set in this format (her generator writes `.tmj`
directly, it is plain JSON).

**Layers** (by name; at most one tile per cell per layer):

| Layer | Tiled type | Contents |
|---|---|---|
| `plan` | tile layer | empty = intersection; tiles `#` blocked (park, water), `H` hospital, post (a die face with 1–6 pips = that many units). A cell holds one of these. |
| `demand` | tile layer | tiles `0`–`9` = relative call density. Empty = 0. Must be 0 on blocked cells. |
| `highways` | object layer | one **polyline** per highway; its points are the interchanges, joined in order at highway speed. Edges can span many blocks (length is straight-line). Points snap to the cell they fall in. |

**Map properties:** `row_types` and `col_types`, 16 characters each:
`=` main road, `-` side road (row 0 / column 0 first).

**Tileset:** each tile has a `kind` property (`blocked`, `hospital`, `post`,
`demand`) plus `units` (posts) or `weight` (demand). Post tiles show one die
pip per unit, the same layout the replay video uses. The loader reads meaning
from these properties, never from tile ids, so the tileset can be reordered or
extended. Posts are numbered in reading order (left to right, top to bottom).

**Editing in Tiled:** paint `plan` and `demand` with the tileset, draw
highways with the polyline tool on `highways`, and edit `row_types` /
`col_types` in Map → Map Properties. Keep Tile Layer Format = CSV (the
default) so the file stays readable JSON.

`City.load` rejects a map that breaks any rule: wrong layer contents or unknown
tiles, ≠ 4 posts or no units, not 1–2 hospitals, demand on a blocked cell, a
highway point off the map or on a blocked cell, a bad road symbol, or demand
unreachable from the posts. `DispatchEnv` also rejects a map without exactly
6 units (v1 contract). Road speeds are in
`simulator_config.ROAD_SPEED_MPH`. Draw a loaded map with `plot_city` in the
notebook to check what the simulator actually sees.

**Map set plan (decided Nov 27).** The 20 maps are built from *map types*,
each designed around one situation where sending the closest unit is the
wrong choice. They are not cut-outs of one city. All types share the same SF
data (call density, service times, severity mix).

| Type | Situation built in |
|---|---|
| Divided city | a district joined to the rest by one bridge or road and served by one post |
| Hotspot + periphery | a dense core and sparse suburbs |
| Hospital-skewed | hospitals clustered on one side of the map |
| SF-modelled | one realistic map from DataSF (the realism showcase) |

- **Split:** 10 training maps from three types. 10 held out: 5 new maps of
  seen types and 5 of an unseen type, so E4 separates "new map" from "new
  type".
- **Before training:** check each type for headroom. Run closest-unit against
  simple rules (coverage-aware, holding non-urgent calls at high load); a type
  stays only if some rule beats closest-unit.
- **Reporting:** results per type, not one average.

λ̄ is calibrated on `default.tmj` against placeholder service times;
recalibrate it whenever the maps or service times change. Map size and grid
are still open (see the size questions in progress).

## utils/

`render_env.py`: map drawing and episode replays. It imports `engine` and
`simulator_config`. `test_env.py` holds the acceptance checks (below).

`plot_city(city, demand=False)` draws a map: roads by type, highway,
blocked cells, hospitals, and each post as a blue die face with one pip per
unit. `demand=True` adds the call heatmap.

`render_episode(sim, path, style="debug", step_s=10, fps=30, t_start=0,
t_end=None)` writes an MP4 replay of a finished episode from `sim.calls` and
`sim.trace`, so it works for any policy (baseline, random, PPO) and never
touches the env. Constant speed: one frame = `step_s` sim seconds, so a full
episode at the defaults is about 80 s of video and takes about 3 min to render.
It refuses to overwrite an existing file; put outputs in
`runs/<date>-<name>/` (gitignored).

| On screen | Meaning |
|---|---|
| Post pips | filled = that unit is idle at its post (no dot drawn); hollow ring = away. Pip *j* is always the same unit. |
| Unit dots (black outline) | en route: flashes red/white; on scene: white; transporting: flashes amber/white; unloading: white (on an H); returning: grey. Units glide along their road route. |
| Call diamonds | red critical, orange urgent, yellow non-urgent. Pulse while no unit is assigned (queued or HOLD), solid once one is dispatched. While the unit is on scene the diamond stays, enlarged behind the unit dot; it disappears when the scene is cleared. |
| White `!` (flashing) | the call's wait has passed its reward target τ (270 / 600 / 1200 s); stops when a unit arrives |
| Grey dashed line | an en-route unit to its call |
| Header | sim clock, time of day, queue length, on-time %, served |
| Unit-state flowchart | the proposal's state flowchart (blue = the agent's dispatch, grey = events and fixed rules) with one white circle per unit, numbered by unit index, inside its current state's box. On a state change the circle travels along the flowchart's arrows to the new box (0.6 s of video). If the unit's spot would change again before the move finishes (large `step_s`), it jumps instead. |

Pulses and flashes run on video time (1 pulse and 2 flashes per second), so
they look the same at any `step_s`.

| Style | Differences |
|---|---|
| `debug` | white, 960×540, demand heatmap, unit index labels, magenta outline on calls where the unit sent ≠ `closest_road` plus a running disagreement count |
| `present` | dark, 1920×1080, no heatmap, labels or disagreement marks |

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
- **v1.1 features:** slot 0 is `closest_road` at every decision, coverage is a
  share ordered critical ≤ urgent ≤ non-urgent, losing a unit never adds
  coverage, the elapsed-aware estimator equals the median at time 0.
- **Maps:** `default.tmj` loads with the expected posts, units, hospitals and
  a faster highway; broken copies (demand on a blocked cell, wrong tile in a
  layer, wrong unit total, unknown tile, bad road symbol, highway off the map or
  in the park) are each rejected.
- **Replay:** `render_env.py`'s unit states match the live engine at every
  decision, units never move faster than highway speed (no teleports, including
  mid-edge redispatch), and units stay put while idle, on scene or unloading.
  The video itself is checked in the notebook, not in the tests.

Not yet a test (deferred to Dec 4): the closest-unit baseline's busy fraction
lands near each target load. λ̄ was tuned to it by hand on Nov 27; make it a
test once the service times are fitted.

## simulator.ipynb

Map view (`plot_city`), one closest-unit episode, its replay video (written
to `runs/`, shown with `IPython.display.Video`; an existing file is shown, not
re-rendered) and sanity plots (response-time histogram, fleet state over
time). Later: a busy-fraction-per-load check for recalibrating λ̄. Code lives in the `.py`
files; the notebook only imports and plots. After editing a `.py` file,
restart the kernel.

## Inputs and outputs

| From / to | What |
|---|---|
| Anjali → simulator | every value in **Values Anjali determines** below |
| simulator → Josh | `DispatchEnv`, `CONTRACT.md` |
| simulator → Addy | per-call records in `info["calls"]` (call time, severity, zone, unit sent, both closest units, T, HOLD flag, reward) |

**Headline metric (for Addy):** % of calls on time (T ≤ τ_s) per severity,
against SF's 90% compliance goal, reported next to reward and mean response
time. τ_s and their SF sources are in `CONTRACT.md`, Reward.

**Warm-up excluded (decided Nov 27):** every metric uses only calls with
`t_call` ≥ 3600 s. Episodes start with the whole fleet idle, so the first hour
is easier than steady state. Training is unchanged.

## Values Anjali determines

Every value below is Anjali's to set. Config values marked `PLACEHOLDER` in
`simulator_config.py` are dummies until she delivers. Everything else in the
config is fixed by the proposal or by team decisions, not by her.

**Source data:** DataSF "Fire Department and Emergency Medical Services
Dispatched Calls for Service" (nuek-vuh3). The dataset has one row per
dispatched unit. Use medical incidents only. Keep one row per call
(`call_number`) for arrivals and demand, and ambulance rows (`unit_type`) for
service times.

**Config values (`simulator_config.py`)**

| Value | Now (placeholder) | What it is | How to get it | Cross-check |
|---|---|---|---|---|
| Severity mapping | none | how SF priority (Code 2 / 3) and call type group map onto critical / urgent / non-urgent | her choice; report the mapping used | |
| `SEVERITY_SHARES` π_s | 0.20 / 0.40 / 0.40 | share of calls per severity | counts after the mapping | |
| `TRANSPORT_PROB` p_s | 0.80 / 0.60 / 0.30 | P(transport to hospital) per severity | share of calls with a `transport_dttm` | ≈ 62% of all calls transported in SF |
| `HOURLY_WEIGHTS` h(hour) | rough day/night shape | 24 relative call rates, mean 1 | calls per hour of day ÷ mean | |
| `LAMBDA_BAR` λ̄ per load | 3.5 / 5.0 / 7.4 calls/h (calibrated on `default.tmj`, 12 h episodes, Nov 27) | mean call rate for 40 / 60 / 80% busy | calibration: run closest-unit dispatch and tune until the busy fraction hits each target (simulation, not data) | SF averages ≈ 370 ambulance dispatches/day |
| `ON_SCENE_LOGNORMAL` | median 900 s, σ 0.5 | on-scene duration | fit `transport_dttm − on_scene_dttm` (no transport: `available_dttm − on_scene_dttm`) | |
| `UNLOAD_LOGNORMAL` | median 2100 s, σ 0.5 | hospital arrival → available again | fit `available_dttm − hospital_dttm` | SF average offload alone ≈ 35 min; EMSA Policy 4000.1 goals: offload ≤ 20 min, turnaround ≤ 30 min, each 90% of the time |
| `ROAD_SPEED_MPH` | side 15 / main 25 / highway 45 | travel speed per road type | from travel times (`response_dttm` → `on_scene_dttm`) against distance, or a cited source | |

**Per map (`.tmj`, format in `maps/`)**

| Value | What it is | Rules the loader checks |
|---|---|---|
| Number of maps | the map set (planned: 20) | |
| `row_types`, `col_types` | main or side road per row and column | `=` or `-` only |
| Blocked cells | parks, water | no demand, posts, hospitals or interchanges on them |
| Demand weights | relative call density per cell (tiles 0–9), from `case_location` | at least one cell > 0; every demand cell reachable from a post |
| Hospitals | locations | 1–2 per map |
| Posts | locations, and units per post (die-face tile) | exactly 4 posts; v1 needs exactly 6 units in total |
| Highways | polylines through interchanges | on the map, not on blocked cells |

## Out of scope (report limitations)

- Fire-engine first responders (critical calls use the first-responder
  τ on the ambulance instead; see `CONTRACT.md`, Reward).
- Priority upgrades or downgrades en route; multiple units per call.
- Fleet size changing with shifts, and a shift-change depot.
- Choosing a hospital by its offload delay: units go to the nearest hospital
  by road time.
- Post-siting details (parking, crew amenities, noise).

## Stretch (not in v1.0)

Order (changed from the proposal's, which the report notes): the agent
should drop into any map, so generalisation comes first and the decisions
that replace fixed rules follow. Each goal is added alone and compared with
the basic agent.

| # | Goal | Plan | Status |
|---|---|---|---|
| 1 | Generalisation (v2): attention policy for any fleet size (proposal 4), severity mix by hour and zone (6), unknown call distribution (online demand estimate), 32 × 32 / varied maps | per-entity features + attention + per-unit scoring head; `CallModel`; env-side decayed demand estimate | design open (v2 Q2–Q12) |
| 2 | Redirect en route units to more severe calls (proposal 3) | `can_dispatch` allows `EN_ROUTE` → strictly more severe call (mask enforces it). The old call goes back in the queue, wait clock still running from its arrival. | rules decided; `can_dispatch` built |
| 3 | Backfill empty posts (proposal 2) | System Status Management (SSM) style move-ups. **Trigger:** the number of available units drops. **Who:** only `IDLE_AT_POST` units (retargeting a returning unit is stretch 4). **Limit:** a unit may move up once per dispatch cycle; the mask blocks a second move until it has gone `EN_ROUTE` again. **Effect:** the unit's assigned post changes (no home station), and it returns there when freed. **Arms:** no backfill / fixed compliance table (max demand coverage per available-unit count, computed once per map) / agent. **Cost:** no reward penalty; relocation count and minutes reported as secondary metrics. | rules decided; built after decision points |
| 4 | Agent decisions for freed units (proposal 1) | only on v2: the per-unit scoring head also scores waiting calls and posts; the obs carries a decision-type one-hot (call / freed unit / backfill) | decided: waits for v2 |
| 5 | Real SF streets, OpenStreetMap (proposal 5) | second loader (OSMnx GraphML) that fills the same `City` fields; `City.__init__` takes nodes + edges when this starts | `City.xy` done |

Refactors that make these swaps instead of rewrites (decided):

| Refactor | When | Check |
|---|---|---|
| `reward_fn(rec)` gets the whole call record | done (before the freeze) | hand-computed reward test |
| `Sim.can_dispatch(unit, call)`: one legality rule | done | episode fingerprint unchanged |
| `City.xy`: miles and zones derived from coordinates, replay positions too | done | fingerprint unchanged; zones equal the old formula |
| Fleet size from the map; v1 env checks 6 (`V1_N_UNITS`) | done | engine runs 4- and 9-unit fleets |
| `CallModel` (`rate(t)`, `location(rng, t)`, `severity(rng, t, node)`); default reproduces today's calls | after the freeze | call lists identical before/after |
| Decision points: `Sim.advance()` returns `Decision(kind, …)`; fixed rules become functions passed to `Sim` (`on_free`, `on_post_empty`) | week after the freeze, before stretch 2–4 | v1 episodes identical |
| Per-entity feature functions (`_unit_row`, `_call_row`, `_queue_rows`) shared by v1 layout and v2 entity arrays | with decision points | v1 obs byte-identical |

The episode fingerprint is a hash of six random-policy episodes (obs, masks,
rewards, `info`, drives); every refactor above must leave it unchanged.
