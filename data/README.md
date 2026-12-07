# Data, maps and scenarios

This folder holds the DataSF fits, the map generator, the generated maps and
the E4 scenario checks. Everything the simulator needs from data comes from
here. Final handoff: **Thu Dec 10**.

Read first: [`README.md`](../README.md) at the repo root (every core
deliverable in order; yours are steps 1, 2 and part of 11), then
[`simulator/README.md`](../simulator/README.md) (how the simulator uses these
inputs) and its "Scope cut (Dec 7)" section (what is in and out of scope).

## What to deliver

| # | Deliverable | Where it goes | Due |
|---|---|---|---|
| 1 | Fitted simulator inputs (table below) | the `# PLACEHOLDER` lines in `simulator/simulator_config.py`, each with a comment citing the fit | Tue Dec 8; if not ready, the placeholders stay and the report lists them as a limitation |
| 2 | 20 maps: 10 training, 10 held out | `data/maps/train/*.json`, `data/maps/heldout/*.json` | Tue Dec 8 |
| 3 | E4 scenario checks and data-specific analysis | `data/README.md` (a short results section) and your report section | Wed Dec 9 |
| 4 | The scripts that produce 1–3 | `data/*.py`, runnable from the repo root | with each deliverable |

Keep raw DataSF downloads in `data/raw/` (gitignored); commit only scripts,
maps and small summaries.

## 1. Fitted simulator inputs

**Source:** DataSF "Fire Department and Emergency Medical Services
Dispatched Calls for Service" (`nuek-vuh3`). One row per dispatched unit.
Use medical incidents only. Keep one row per call (`call_number`) for
arrivals and demand, and ambulance rows (`unit_type`) for service times.

| Value in `simulator_config.py` | Now (placeholder) | What it is | How to get it | Cross-check |
|---|---|---|---|---|
| Severity mapping | none | how SF priority (Code 2 / 3) and call type group map onto critical / urgent / non-urgent | your choice; report the mapping used | |
| `SEVERITY_SHARES` π_s | 0.20 / 0.40 / 0.40 | share of calls per severity | counts after the mapping | |
| `TRANSPORT_PROB` p_s | 0.80 / 0.60 / 0.30 | P(transport to hospital) per severity | share of calls with a `transport_dttm` | ≈ 62% of all calls transported in SF |
| `HOURLY_WEIGHTS` h(hour) | rough day/night shape | 24 relative call rates (the config normalises them to mean 1) | calls per hour of day | |
| `ON_SCENE_LOGNORMAL` | median 900 s, σ 0.5 | on-scene duration | fit `transport_dttm − on_scene_dttm` (no transport: `available_dttm − on_scene_dttm`) | |
| `UNLOAD_LOGNORMAL` | median 2100 s, σ 0.5 | hospital arrival → available again | fit `available_dttm − hospital_dttm` | SF average offload alone ≈ 35 min; EMSA Policy 4000.1 goals: offload ≤ 20 min, turnaround ≤ 30 min, each 90% of the time |
| `ROAD_SPEED_MPH` | side 15 / main 25 / highway 45 | travel speed per road type | travel times (`response_dttm` → `on_scene_dttm`) against distance, or a cited source | |

Lognormal σ is the standard deviation of log(duration), with the median in
seconds. Drop obviously broken rows (negative or multi-day durations) and say
how many you dropped.

**After changing any of these,** the call rates per load must be
recalibrated, because they depend on service times. From the repo root:

```bash
python -m simulator.utils.calibrate
```

Copy the printed rates into `LAMBDA_BAR` in `simulator_config.py`, then run
the tests. `test_lambda_bar_calibrated` fails until the rates match, and
`test_episode_fingerprint` fails because episodes changed. Update
`FINGERPRINT` to the value the failure prints, with a dated comment.

```bash
python -m simulator.utils.test_env
```

Do not change anything else in `simulator_config.py`; the rest is fixed by
the proposal or by team decisions.

## 2. The map set

20 maps on the proposal's city: a 16 × 16 grid of 1/8-mi blocks, a main
road every 4th row and column, 4 posts, 6 ambulances and 1–2 hospitals. Maps
differ in call hotspots, post layout, obstacles and hospital placement. The
road layout stays the same.

Each map is built around one situation where sending the closest unit is the
wrong choice:

| Type | File prefix | Situation built in |
|---|---|---|
| Divided city | `divided_` | a district joined to the rest by one bridge or road (blocked cells elsewhere) and served by one post |
| Hotspot + periphery | `hotspot_` | a dense core and sparse suburbs |
| Hospital-skewed | `hospital_` | hospitals clustered on one side of the map |

Build at least two types; the third only if time allows.

- **Two types:** per type, 5 training maps and 5 held-out maps.
- **Three types:** train on two types (5 each). Held out: 5 new maps of those
  two types and 5 maps of the third type, so E4 can separate "new map" from
  "new type".
- Name files `<prefix><nn>.json` (for example `hotspot_03.json`) and set
  `name` in the file to the same stem.
- Demand comes from DataSF `case_location`, reshaped by the map's type (for
  example, concentrate it for a hotspot map).

**Format.** Each map is a JSON file with exactly these keys; anything missing
or extra is rejected. `simulator/maps/default.json` is a complete example.

| Key | Contents |
|---|---|
| `name` | the file stem |
| `grid_size` | 16 |
| `row_types`, `col_types` | 16 entries each, `"main"` or `"side"` (row 0 / column 0 first); main every 4th, starting at 0 |
| `blocked` | `[row, col]` cells that are parks or water |
| `posts` | 4 `[row, col]` cells, numbered in list order |
| `hospitals` | 1–2 `[row, col]` cells |
| `unit_posts` | 6 entries, the post index of each unit (for example `[0, 0, 1, 2, 3, 3]`) |
| `demand` | 16 rows of 16 non-negative relative call densities; 0 on blocked cells |
| `highways` | one list of `[row, col]` interchanges per highway, joined in order at highway speed |

**Check every map** before handing it over. Loading runs all the validity
rules (sizes, road types, post and hospital counts, nothing on blocked cells,
every demand cell reachable from a post) and fails loudly on the first broken
one:

```python
from pathlib import Path
from simulator.environment.env import DispatchEnv
from simulator.utils.render_env import plot_city

maps = sorted(Path("data/maps/train").glob("*.json"))
env = DispatchEnv(maps=maps)                 # raises on any invalid map
for i, city in enumerate(env.cities):
    plot_city(city, demand=True)             # look at each one
```

**Check that closest-unit can be beaten.** Results are reported per type, so
each type should create situations where the closest unit is the wrong one.
Run closest-unit (always action 0) on each map and look at the on-time rate
per severity and the share of calls that find no free unit. Note any type
where closest-unit already looks near-perfect; that is a finding for the
report.

## 3. E4 scenarios (generalisation)

E4 runs the trained agents on situations they never saw in training:

- **Held-out maps:** the 10 maps in `data/maps/heldout/`. Never load them
  during training.
- **Surge episodes:** the call rate doubles for one hour. The agent's λ(t)
  input stays at the normal forecast, so the surge is a surprise. The
  environment does not support surges yet; that is on the simulator
  checklist.

Your part: check that the held-out maps differ from the training maps as
intended (type, layout, demand). Then use DataSF to report how a 1-hour
doubling compares with real surges, for example how often an hour has twice
the usual calls for that hour of day.

## Loads

Loads are 40 / 50 / 60% busy (decided Dec 7). A load is the share of time
the fleet is busy under closest-unit dispatch, from dispatch to available.
The calibration script turns each load into a call rate. 70% and 80% were
dropped because the queue keeps growing through the episode at those loads.
