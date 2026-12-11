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

**Fitted (Dec 8, 2025 data).** All values above are now fitted and in
`simulator_config.py`. Reproduce from the repo root:

```bash
python -m data.download_datasf     # -> data/raw/datasf_medical_2025.csv (252,958 unit rows, 134,716 calls)
python -m data.fit_datasf          # prints fits, cross-checks, dropped rows; writes data/fits_2025.json
```

| Value | Fitted | Cross-check |
|---|---|---|
| Severity mapping | critical = Potentially Life-Threatening + Code 3; urgent = Potentially Life-Threatening + Code 2, or Non Life-threatening + Code 3; non-urgent = Non Life-threatening + Code 2 (`final_priority`) | first tried urgent = Non Life-threatening + Code 3 only: 3.8% of calls, too few for per-severity results |
| `SEVERITY_SHARES` | 0.466 / 0.17 / 0.364 | |
| `TRANSPORT_PROB` | 0.662 / 0.537 / 0.583 | 61% overall vs ≈ 62% |
| `HOURLY_WEIGHTS` | low 0.48 at 04:00, peak 1.38 at 13:00 | |
| `ON_SCENE_LOGNORMAL` | median 982 s, σ 0.821 | p10 / p90: data 339 / 2755 s, fit 343 / 2813 s |
| `UNLOAD_LOGNORMAL` | median 2503 s, σ 0.411 | 42 min vs SF offload alone ≈ 35 min |
| `ROAD_SPEED_MPH` | 9.4 / 15.6 / 28.1 | the 15 / 25 / 45 ratio scaled by 0.624 to match SF Code 3 drives (13.4 mph effective) |
| `LAMBDA_BAR` (recalibrated) | 2.62 / 3.31 / 3.78 calls/h | no free unit on arrival: 6% / 17% / 29% |

Road speeds: DataSF has no unit start locations, so each engine's station is
estimated as the median location of its 20 shortest Code 3 responses; speed is
Manhattan miles / drive time over 0.5–2 mi trips. SF drives take ≈ 152 s
plus distance at ≈ 45 mph, so the fixed overhead (finding the address,
parking) dominates at city distances; the effective speed folds it in.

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

### Built (Dec 8)

Two types, 5 training + 5 held-out maps each: `divided_00`–`04` and
`hotspot_00`–`04` in `data/maps/train/`, `divided_05`–`09` and
`hotspot_05`–`09` in `data/maps/heldout/`. From the repo root:

```bash
python -m data.make_maps     # writes the 20 maps and data/maps/maps_summary.json
python -m data.check_maps    # validates, draws data/maps/{train,heldout}.png, runs closest-unit
```

- **Demand** is real: SF 2025 medical call locations binned onto 1/8-mi
  cells (the simulator's block size), so each map starts from a 2 × 2 mi patch
  of San Francisco at true scale (≥ 90% land), randomly rotated or flipped.
- **Held-out maps come from unseen neighbourhoods.** Held-out patches come
  from western SF (Richmond / Sunset), training patches from the centre and
  east; a held-out patch overlaps any training patch by at most 9% of its area.
  SF has land for only about 12 disjoint patches, so maps in the same split do
  overlap (up to 49% in training, 82% in held-out), but each is rotated or
  flipped and gets its own river, bridge, core and posts.
- **divided:** river on row 3–5 with one bridge on a main road (column 4, 8
  or 12). District = 15–22% of calls (its one unit is 1/6 of the fleet); both
  hospitals on the main side.
- **hotspot:** core holds 40% of calls within 2.5 blocks, with a two-unit
  post; three suburban posts placed by weighted k-means; one hospital within
  3 blocks of the core, sometimes a second one.
- Road layout and highway are the default map's on every map.

**Closest-unit on the maps** (eval seeds 10000–10009, calls after the first
hour, mean over the 5 maps; full table per map and load in
`data/maps/closest_unit_check.csv`):

| Type | Split | Load | On time crit / urg / non | No free unit | Trap under closest-unit |
|---|---|---|---|---|---|
| divided | train | 40% | 54% / 80% / 87% | 20% | 53% of district calls answered from across the bridge; district unit sent south on 7% of other calls |
| divided | train | 60% | 41% / 57% / 74% | 38% | 68%; 11% |
| divided | held out | 40% | 49% / 77% / 87% | 19% | 50%; 8% |
| hotspot | train | 40% | 65% / 85% / 89% | 18% | 27% of suburban calls answered by a core unit |
| hotspot | train | 60% | 53% / 61% / 79% | 34% | 28% |
| hotspot | held out | 40% | 58% / 82% / 89% | 18% | 27% |

Neither type is near-perfect for closest-unit: critical calls are on time only
35–67% of the time (SF's goal is 90%), and each type's trap occurs often, so
there is room for a policy that protects coverage. Held-out maps are slightly
harder than training maps for closest-unit (4–7 points lower critical on-time).

**Loads on the new maps.** `LAMBDA_BAR` stays calibrated on the default map:
calibrating on the 10 training maps pooled gives 2.67 / 3.34 / 3.78 calls/h,
within 2% of the default map's 2.62 / 3.31 / 3.78. Per map, closest-unit is
busy 0.39–0.41 / 0.50–0.52 / 0.56–0.59 at the three loads.

**Note for evaluation.** Each evaluation episode starts at a random hour, and
the 10 evaluation seeds happen to include three 9–10 am starts that run
through the daytime peak. So the "40%" evaluation episodes are about 51% busy
on average (0.34–0.69 per episode on `divided_00`), and more calls find no free unit (≈ 19%)
than the calibration's all-hours average (≈ 6%). Every policy sees the same
episodes, so comparisons stay fair, but absolute numbers are for this sample
of start hours.

## 3. E4 scenarios (generalisation)

E4 runs the trained agents on situations they never saw in training:

- **Held-out maps:** the 10 maps in `data/maps/heldout/`. Never load them
  during training.
- **Surge episodes:** the call rate doubles for one hour. The agent's λ(t)
  input stays at the normal forecast, so the surge is a surprise. Reset the
  environment with `options={"surge_hour": h}` (any hour after the warm-up),
  or pass `--surge-hour h` to `evaluation.evaluate`.

Your part: check that the held-out maps differ from the training maps as
intended (type, layout, demand). Then use DataSF to report how a 1-hour
doubling compares with real surges, for example how often an hour has twice
the usual calls for that hour of day.

### E4 checks (Dec 10)

**Held-out maps** differ as intended: same two types, patches from western
SF that overlap any training patch by at most 9%, and closest-unit is 4–7
points lower on critical calls than on the training maps (section 2).

**Surge episodes** work as intended: with `surge_hour=3`, calls in episode
hour 3 rise from 2.6 to 5.4 on average (20 episodes, `divided_00`, 50% load)
and every other hour is unchanged. Normal episodes are identical to before
(`test_episode_fingerprint` passes).

**Real SF surges** (`python -m data.surge_check`, writes
`data/surge_check.json`). Each 2025 hour is compared with the mean for the
same hour of day and day of week (15.4 calls per hour citywide):

| Calls at least … the usual | Share of SF hours | If counts were pure Poisson noise |
|---|---|---|
| 1.25× | 17.5% | 16.7% |
| 1.5× | 4.6% | 4.0% |
| 2× | 0.23% (about 20 hours a year) | 0.15% |

Citywide, SF hours are almost as steady as Poisson noise (variance / mean =
1.1), and a doubled hour happens about 20 times a year. The largest is 1 am on
New Year's Day (42 calls against 9.6 expected, 4.4×); the rest are night hours
with a low baseline. So the E4 surge is a rare but real event, comparable to
New Year's Eve. On one 2 × 2 mi map (about 3 calls an hour), plain Poisson
noise already gives an hour with twice the usual count 6.4% of the time. What
makes the E4 surge different is that the *rate* doubles for the whole hour.

## Loads

Loads are 40 / 50 / 60% busy (decided Dec 7). A load is the share of time
the fleet is busy under closest-unit dispatch, from dispatch to available.
The calibration script turns each load into a call rate. 70% and 80% were
dropped because the queue keeps growing through the episode at those loads.
