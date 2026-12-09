"""Generate the 20-map set: 10 training maps and 10 held-out maps, two map types.

From the repo root (needs data/raw/datasf_medical_2025.csv from `python -m data.download_datasf`):
    python -m data.make_maps            # writes data/maps/train/*.json and data/maps/heldout/*.json
    python -m data.check_maps           # validates, plots and runs closest-unit on every map

Roads are the default map's. Each type has a case where the closest unit is the wrong choice:

divided_   A river (blocked row 3-5) with one bridge cuts off a northern district that has one post, one unit
           and 15-22% of calls. Both hospitals are south of the river.
hotspot_   A dense core (about 40% of calls within 2.5 blocks) with a two-unit post, and three suburban posts.

Demand is a real 2 x 2 mi patch of San Francisco (DataSF calls per 1/8-mi cell, at least 90% land, randomly
rotated or flipped), then reshaped by the type. Held-out patches come from the west of SF and training patches
from the centre and east, overlapping by at most 25%. Maps are <type>_<nn>: nn 00-04 train, 05-09 held out.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from simulator import simulator_config as cfg

DATA = Path(__file__).resolve().parent
OUT = DATA / "maps"
RAW = DATA / "raw" / "datasf_medical_2025.csv"
G = 16
N_PER_SPLIT = 5
SPLITS = {"train": range(0, 5), "heldout": range(5, 10)}
TYPES = ("divided", "hotspot")

# San Francisco bounding box and degrees -> miles at its latitude
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 37.70, 37.83, -122.52, -122.35
MI_PER_DEG_LAT = 69.05
MI_PER_DEG_LON = 69.17 * np.cos(np.radians(37.77))
MIN_LAND = 0.90                 # share of a 16 x 16 window's cells with at least one call

HOTSPOT_CORE_SHARE = 0.40       # share of calls within HOTSPOT_CORE_R blocks of the core center
HOTSPOT_CORE_R = 2.5
HOTSPOT_SIGMA = 1.5             # core bump width (blocks)
DISTRICT_SHARE = (0.15, 0.22)   # district's share of calls (it has 1 of 6 units = 0.167 of the fleet)
# Held-out windows start at column <= 14, training windows at >= 26: at most 4 of 16 columns shared.
HELDOUT_MAX_COL = 14
TRAIN_MIN_COL = 26
MAX_OVERLAP_SAME = 0.50         # within a split: pick at random among windows at most this overlapped, else least
RIVER_ROWS = (3, 4, 5)
BRIDGE_COLS = (4, 8, 12)        # bridges carry a main road


def sf_grid():
    #Medical calls per 1/8-mi cell over San Francisco (row 0 = north), lightly smoothed on land."""
    calls = pd.read_csv(RAW, usecols=["call_number", "lat", "lon"]).drop_duplicates("call_number").dropna()
    calls = calls[calls.lat.between(LAT_MIN, LAT_MAX) & calls.lon.between(LON_MIN, LON_MAX)]
    col = ((calls.lon - LON_MIN) * MI_PER_DEG_LON / cfg.BLOCK_MILES).astype(int).to_numpy()
    row = ((LAT_MAX - calls.lat) * MI_PER_DEG_LAT / cfg.BLOCK_MILES).astype(int).to_numpy()
    raw = np.zeros((row.max() + 1, col.max() + 1))
    np.add.at(raw, (row, col), 1)
    pad = np.pad(raw, 1)
    smooth = sum(pad[1 + dr:pad.shape[0] - 1 + dr, 1 + dc:pad.shape[1] - 1 + dc]
                 for dr in (-1, 0, 1) for dc in (-1, 0, 1)) / 9
    return np.where(raw > 0, smooth, 0.0)   # water and empty cells stay at zero


def land_windows(grid):
    #Top-left corners of every 16 x 16 window that is at least MIN_LAND land
    land = (grid > 0).astype(float)
    out = []
    for r in range(grid.shape[0] - G + 1):
        for c in range(grid.shape[1] - G + 1):
            if land[r:r + G, c:c + G].mean() >= MIN_LAND:
                out.append((r, c))
    return out


def overlap(a, b):
    #Shared area of two 16 x 16 windows given by top-left corners, as a share of one window
    return max(0, G - abs(a[0] - b[0])) * max(0, G - abs(a[1] - b[1])) / G ** 2


def sf_patch(grid, windows, rng, used=()):
    """A land window from `windows`, randomly rotated / flipped, scaled to mean 1. Chosen at random among those
    overlapping every window in `used` by at most MAX_OVERLAP_SAME; if none, the least-overlapping one."""
    worst = np.array([max((overlap(w, u) for u in used), default=0.0) for w in windows])
    ok = np.flatnonzero(worst <= MAX_OVERLAP_SAME)
    if not len(ok):
        ok = np.flatnonzero(worst == worst.min())
    r, c = windows[ok[rng.integers(len(ok))]]
    w = np.rot90(grid[r:r + G, c:c + G], k=int(rng.integers(4)))
    if rng.random() < 0.5:
        w = w[:, ::-1]
    return w / w.mean(), (int(r), int(c))


def cells(mask):
    return np.argwhere(mask)


def weighted_kmeans(pts, w, k, rng, iters=50):
    """Weighted Lloyd's k-means on cell coordinates; returns k centers (float) and each point's cluster."""
    centers = pts[rng.choice(len(pts), size=k, replace=False, p=w / w.sum())].astype(float)
    for _ in range(iters):
        lab = ((pts[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if w[lab == j].sum() > 0:
                centers[j] = (pts[lab == j] * w[lab == j, None]).sum(0) / w[lab == j].sum()
    return centers, lab


def snap(center, allowed, taken):
    """The allowed cell nearest to a float center that is not already taken."""
    pts = [p for p in cells(allowed) if tuple(p) not in taken]
    p = min(pts, key=lambda q: (q[0] - center[0]) ** 2 + (q[1] - center[1]) ** 2)
    return int(p[0]), int(p[1])


def units_by_demand(post_demand, fixed):
    """6 units over 4 posts: fixed {post: n} first, then the rest one at a time to the post with most demand per unit."""
    n = {p: fixed.get(p, 1) for p in range(cfg.N_POSTS)}
    while sum(n.values()) < cfg.V1_N_UNITS:
        free = [p for p in n if p not in fixed]
        n[max(free, key=lambda p: post_demand[p] / n[p])] += 1
    return [p for p in range(cfg.N_POSTS) for _ in range(n[p])]


def hospitals_in(region, demand, rng, n, taken, near=None):
    """n hospitals on high-demand cells of a region, spread apart."""
    out = []
    pts = cells(region)
    score = demand[region]
    if near is not None:   # first hospital within 3 blocks of `near`
        close = np.hypot(*(pts - np.array(near)).T) <= 3
        pick = pts[close][rng.choice(close.sum(), p=score[close] / score[close].sum())]
        out.append((int(pick[0]), int(pick[1])))
    while len(out) < n:
        far = np.array([all(np.hypot(*(p - np.array(h))) >= 6 for h in out) and tuple(p) not in taken for p in pts])
        s = score * far
        pick = pts[rng.choice(len(pts), p=s / s.sum())]
        out.append((int(pick[0]), int(pick[1])))
    return out


def divided(base, rng):
    river, bridge = int(rng.choice(RIVER_ROWS)), int(rng.choice(BRIDGE_COLS))
    blocked = np.zeros((G, G), bool)
    blocked[river, :] = True
    blocked[river, bridge] = False
    demand = np.where(blocked, 0.0, base)
    district = np.zeros((G, G), bool)
    district[:river] = True
    # rescale the district to DISTRICT_SHARE of calls
    share = rng.uniform(*DISTRICT_SHARE)
    rest = demand[~district].sum()
    demand[district] *= share / (1 - share) * rest / demand[district].sum()
    main = ~district & ~blocked
    main[river] = False   # the bridge cell is road, not a place for a post or hospital

    taken = set()
    d_pts, d_w = cells(district), demand[district]
    posts = [snap((d_pts * d_w[:, None]).sum(0) / d_w.sum(), district & (demand > 0), taken)]
    taken.add(posts[0])
    m_pts, m_w = cells(main), demand[main]
    centers, lab = weighted_kmeans(m_pts, m_w, 3, rng)
    order = np.argsort(centers[:, 1])                      # posts west to east
    for j in order:
        posts.append(snap(centers[j], main & (demand > 0), taken))
        taken.add(posts[-1])
    post_demand = {0: d_w.sum(), **{1 + i: m_w[lab == j].sum() for i, j in enumerate(order)}}
    unit_posts = units_by_demand(post_demand, fixed={0: 1})
    hospitals = hospitals_in(main & (demand > 0), demand, rng, n=2, taken=taken)
    meta = dict(river_row=river, bridge_col=bridge, district_share=round(float(d_w.sum() / demand.sum()), 3))
    return demand, blocked, posts, hospitals, unit_posts, meta


def hotspot(base, rng):
    core = (int(rng.integers(5, 11)), int(rng.integers(5, 11)))
    rr, cc = np.mgrid[:G, :G]
    d = np.hypot(rr - core[0], cc - core[1])
    in_core = d <= HOTSPOT_CORE_R
    bump = np.exp(-d ** 2 / (2 * HOTSPOT_SIGMA ** 2)) * (base > 0)
    # demand = base + K * bump, with K set so the core holds HOTSPOT_CORE_SHARE of calls
    s = HOTSPOT_CORE_SHARE
    K = max(0.0, (s * base.sum() - base[in_core].sum()) / (bump[in_core].sum() - s * bump.sum()))
    demand = base + K * bump
    blocked = np.zeros((G, G), bool)

    taken = set()
    posts = [snap(core, in_core & (demand > 0), taken)]
    taken.add(posts[0])
    outer = (d > HOTSPOT_CORE_R + 1) & (demand > 0)
    o_pts, o_w = cells(outer), demand[outer]
    centers, lab = weighted_kmeans(o_pts, o_w, 3, rng)
    order = np.argsort(np.arctan2(centers[:, 0] - core[0], centers[:, 1] - core[1]))   # around the core
    for j in order:
        posts.append(snap(centers[j], outer, taken))
        taken.add(posts[-1])
    post_demand = {0: demand[in_core].sum(), **{1 + i: o_w[lab == j].sum() for i, j in enumerate(order)}}
    unit_posts = units_by_demand(post_demand, fixed={0: 2})
    hospitals = hospitals_in(demand > 0, demand, rng, n=int(rng.integers(1, 3)), taken=taken, near=core)
    meta = dict(core=list(core), core_share=round(float(demand[in_core].sum() / demand.sum()), 3))
    return demand, blocked, posts, hospitals, unit_posts, meta


BUILDERS = {"divided": divided, "hotspot": hotspot}


def build(kind, nn, grid, windows, default, used=()):
    rng = np.random.default_rng([TYPES.index(kind), nn, 2025])
    base, window = sf_patch(grid, windows, rng, used)
    demand, blocked, posts, hospitals, unit_posts, meta = BUILDERS[kind](base, rng)
    demand = demand / demand.sum() * 1000          # relative densities; City normalises
    name = f"{kind}_{nn:02d}"
    m = {"name": name, "grid_size": G, "row_types": default["row_types"], "col_types": default["col_types"],
         "highways": default["highways"], "blocked": [[int(r), int(c)] for r, c in cells(blocked)],
         "posts": [list(p) for p in posts], "hospitals": [list(h) for h in hospitals], "unit_posts": unit_posts,
         "demand": np.round(demand, 3).tolist()}
    return m, dict(name=name, type=kind, sf_window_top_left=list(window), **meta)


def main():
    default = json.loads(cfg.DEFAULT_MAP.read_text())
    grid = sf_grid()
    windows = land_windows(grid)
    region = {"train": [w for w in windows if w[1] >= TRAIN_MIN_COL],
              "heldout": [w for w in windows if w[1] <= HELDOUT_MAX_COL]}
    print(f"SF grid {grid.shape[0]} x {grid.shape[1]} cells of {cfg.BLOCK_MILES} mi; {len(windows)} 2 x 2 mi land "
          f"windows: {len(region['train'])} training (east), {len(region['heldout'])} held-out (west)")
    summary = []
    for split, nns in SPLITS.items():
        (OUT / split).mkdir(parents=True, exist_ok=True)
        used = []   # windows already used in this split
        for kind in TYPES:
            for nn in nns:
                m, info = build(kind, nn, grid, region[split], default, used)
                used.append(tuple(info["sf_window_top_left"]))
                (OUT / split / f"{m['name']}.json").write_text(json.dumps(m))
                summary.append({"split": split, **info, "posts": m["posts"], "hospitals": m["hospitals"],
                                "unit_posts": m["unit_posts"]})
                print(f"  {split:8s} {m['name']}  " + ", ".join(f"{k}={v}" for k, v in info.items()
                                                                  if k not in ("name", "type")))
    win = {s: [x["sf_window_top_left"] for x in summary if x["split"] == s] for s in SPLITS}
    cross = max(overlap(a, b) for a in win["heldout"] for b in win["train"])
    within = {s: max(overlap(a, b) for i, a in enumerate(w) for b in w[i + 1:]) for s, w in win.items()}
    assert cross <= 0.25, f"a held-out patch overlaps a training patch by {cross:.0%}"
    print(f"SF patch overlap: held-out vs training at most {cross:.0%}; within training at most "
          f"{within['train']:.0%}, within held-out at most {within['heldout']:.0%}")
    (OUT / "maps_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"Wrote {len(summary)} maps to {OUT} and maps_summary.json")


if __name__ == "__main__":
    main()
