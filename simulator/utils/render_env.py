"""Map drawing and episode replay videos. Replays read a finished Sim (sim.calls + sim.trace); nothing here drives the env."""
import math
from bisect import bisect_right
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

from simulator import simulator_config as cfg
from simulator.engine.sim import EN_ROUTE, IDLE, ON_SCENE, RETURNING, TRANSPORTING, UNLOADING

# die-face pip offsets (in cell units) for a post holding 1..6 units; dispatch.png post tiles use the same layout
PIPS = {1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)],
        4: [(-1, -1), (1, -1), (-1, 1), (1, 1)], 5: [(-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)],
        6: [(-1, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (1, 1)]}
PIP_STEP = 0.22
POST_COLOR, HOSPITAL_COLOR, HIGHWAY_COLOR = "#1f77b4", "#d62728", "orange"
SEV_COLORS = ["#d62728", "#ff7f0e", "#ffd92f"]            # critical, urgent, non-urgent
DRIVE_STATE = {"UNIT_ARRIVES_SCENE": EN_ROUTE, "ARRIVE_HOSPITAL": TRANSPORTING, "ARRIVE_POST": RETURNING}
STOP_STATE = {"UNIT_ARRIVES_SCENE": ON_SCENE, "ARRIVE_HOSPITAL": UNLOADING, "ARRIVE_POST": IDLE}
STYLES = {
    "debug": dict(bg="white", fg="black", road="gray", blocked="#3a3a3a", line="#303030", dpi=100, font=9),
    "present": dict(bg="#121212", fg="white", road="#6b6b6b", blocked="#3d3d3d", line="#e0e0e0", dpi=200, font=11),
}


def plot_city(city, demand=False, ax=None, dark=False):
    """Draw a map: roads by type, highways, blocked cells, die-face posts, hospitals (+ demand heatmap).
    Returns (ax, pips); pips holds one marker per unit, in unit order, filled = at post."""
    st = STYLES["present" if dark else "debug"]
    G, own = city.G, ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_facecolor(st["bg"])
    ax.set_xlim(-0.5, G - 0.5)
    ax.set_ylim(G - 0.5, -0.5)   # row 0 on top, like Tiled
    ax.set_aspect("equal")
    if demand:
        im = ax.imshow(city.demand.reshape(G, G), cmap="YlGn", zorder=0)
        if own:
            ax.figure.colorbar(im, ax=ax, shrink=0.7, label="call probability")
    for i, (row, col) in enumerate(zip(city.row_types, city.col_types)):
        ax.axhline(i, color=st["road"], lw=3 if row == "main" else 0.6, zorder=1)
        ax.axvline(i, color=st["road"], lw=3 if col == "main" else 0.6, zorder=1)
    for line in city.highways:
        r, c = zip(*line)
        ax.plot(c, r, color=HIGHWAY_COLOR, lw=5, marker="o", ms=9, zorder=2)
    for v in city.blocked:
        ax.add_patch(Rectangle((v % G - 0.5, v // G - 0.5), 1, 1, color=st["blocked"], zorder=2))
    for v in city.hospitals:
        ax.text(v % G, v // G, "H", ha="center", va="center", color="white", weight="bold", zorder=3,
                bbox=dict(boxstyle="round", fc=HOSPITAL_COLOR, ec="none"))
    xy = []
    for k, v in enumerate(city.posts):
        ax.add_patch(FancyBboxPatch((v % G - 0.36, v // G - 0.36), 0.72, 0.72, boxstyle="round,pad=0.04",
                                    fc=POST_COLOR, ec="none", zorder=3))
    for u, k in enumerate(city.unit_posts):
        v, j = city.posts[k], city.unit_posts[:u].count(k)
        dx, dy = PIPS[city.unit_posts.count(k)][j]
        xy.append((v % G + dx * PIP_STEP, v // G + dy * PIP_STEP))
    pips = ax.scatter(*zip(*xy), s=(0.2 * _cell_pt(ax)) ** 2, c="white", edgecolors="white", linewidths=1.2, zorder=4)
    if not own:
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.set_title(f"{city.name}: blue = post (pip per unit), H = hospital, thick = main road")
    return ax, pips


def _cell_pt(ax):
    """Width of one grid cell in points, so markers scale with the figure."""
    w = ax.get_position().width * ax.figure.get_figwidth() * 72
    return w / (ax.get_xlim()[1] - ax.get_xlim()[0])


# ---- replay: where every unit was at any sim time ---------------------------
def drives(sim):
    """Per unit: its drives in start order, [(t_start, timetable, arrive_event)], from sim.trace."""
    out = [[] for _ in sim.units]
    for uid, t0, tt, kind, _ in sim.trace:
        out[uid].append((t0, tt, kind))
    return out


def _xy(city, v):
    """Plot position of node v, in block units (City.xy is miles)."""
    x, y = city.xy[v] / cfg.BLOCK_MILES
    return float(x), float(y)


def _along(city, tt, t):
    """Point on a timetable's route at time t: linear between consecutive nodes, clamped at both ends."""
    times = [ti for _, ti in tt]
    i = bisect_right(times, t)
    if i == 0 or i == len(tt):
        v = tt[0][0] if i == 0 else tt[-1][0]
        return _xy(city, v)
    (a, ta), (b, tb) = tt[i - 1], tt[i]
    f = (t - ta) / (tb - ta) if tb > ta else 1.0
    (xa, ya), (xb, yb) = _xy(city, a), _xy(city, b)
    return xa + f * (xb - xa), ya + f * (yb - ya)


def unit_at(sim, ds, uid, t):
    """(state, (x, y)) of unit uid at sim time t. ds = drives(sim)."""
    d, city = ds[uid], sim.city
    k = bisect_right([t0 for t0, _, _ in d], t) - 1
    if k < 0:
        v = sim.units[uid].post
        return IDLE, _xy(city, v)
    _, tt, kind = d[k]
    state = DRIVE_STATE[kind] if t < tt[-1][1] else STOP_STATE[kind]
    if t < tt[0][1] and k > 0:   # dispatched mid-edge or during turnout: still on the previous route
        return state, _along(city, d[k - 1][1], t)
    return state, _along(city, tt, t)


# ---- the video ------------------------------------------------------------
def render_episode(sim, path, style="debug", step_s=10.0, fps=30, t_start=0.0, t_end=None):
    """Write an MP4 replay of a finished episode (needs ffmpeg). Refuses to overwrite an existing file.
    style: "debug" (white, demand heatmap, unit labels, PPO-vs-baseline disagreements) or "present" (dark, 1080p)."""
    path = Path(path)
    assert not path.exists(), f"{path} exists; runs are never overwritten"
    st, debug = STYLES[style], style == "debug"
    city, calls = sim.city, sim.calls
    ds = drives(sim)
    t_end = sim.now if t_end is None else t_end
    dispatched = {}
    for uid, t0, _, kind, cid in sim.trace:
        if kind == "UNIT_ARRIVES_SCENE":
            dispatched.setdefault(cid, t0)
    first = np.array([c.t_first if np.isfinite(c.t_first) else math.inf for c in calls])
    scene_done = first + np.array([c.on_scene for c in calls])   # call icon stays until the scene is cleared
    t_call = np.array([c.t for c in calls])
    tau = np.array([cfg.REWARD_TAU[c.sev] for c in calls])
    late_at = t_call + tau
    t_disp = np.array([dispatched.get(c.id, math.inf) for c in calls])
    disagree = np.array([c.closest_road >= 0 and c.unit != c.closest_road for c in calls])

    plt.rcParams.update({"font.size": st["font"]})
    fig = plt.figure(figsize=(9.6, 5.4), facecolor=st["bg"])   # 960x540 debug, 1920x1080 present
    ax = fig.add_axes([0.01, 0.02, 0.55, 0.96])
    _, pips = plot_city(city, demand=debug, ax=ax, dark=not debug)
    side = fig.add_axes([0.58, 0.02, 0.41, 0.96])
    side.axis("off")
    cell = _cell_pt(ax)
    lines = ax.add_collection(LineCollection([], colors=st["line"], linestyles=(0, (3, 2)), linewidths=1.8, zorder=5))
    call_dots = ax.scatter([], [], marker="D", edgecolors="black", linewidths=0.8, zorder=6)
    caution = ax.scatter([], [], marker="$!$", s=(0.75 * cell) ** 2, c="white", edgecolors="black",
                         linewidths=0.8, zorder=7)
    unit_dots = ax.scatter([], [], s=(0.42 * cell) ** 2, edgecolors="black", linewidths=1, zorder=8)
    labels = [ax.text(0, 0, str(u), fontsize=7, color=st["fg"], zorder=9, visible=False) for u in range(len(sim.units))]
    header = side.text(0, 1, "", va="top", family="monospace", color=st["fg"], transform=side.transAxes)
    # the proposal's unit-state flowchart, with one circle per unit inside its current state's box
    flow = fig.add_axes([0.585, 0.49, 0.405, 0.40])
    boxes, unit_r, paths = _flowchart(flow, st)
    shown, prev, target, moving = {}, {}, {}, {}   # per unit: drawn pos, last state, last slot, (start frame, waypoints)
    n_move = max(1, round(0.6 * fps))     # a state change travels the arrows in 0.6 video seconds
    n = int((t_end - t_start) // step_s) + 1
    track = [[unit_at(sim, ds, u, t_start + i * step_s) for u in range(len(sim.units))] for i in range(n)]
    slots = [_slots([s for s, _ in units], boxes) for units in track]
    # frames each unit's slot stays put from frame i on; moves only animate if they can finish undisturbed,
    # else the circle snaps (large step_s: states change faster than an animation could follow)
    hold = np.ones((n, len(sim.units)), int)
    for i in range(n - 2, -1, -1):
        same = np.array([a == b for a, b in zip(slots[i], slots[i + 1])])
        hold[i] = np.where(same, hold[i + 1] + 1, 1)
    fleet = flow.scatter([], [], s=(2 * unit_r) ** 2, c="white", edgecolors="black", linewidths=0.8, zorder=5)
    fleet_num = [flow.text(0, 0, str(u), ha="center", va="center", fontsize=1.1 * unit_r, color="black", zorder=6)
                 for u in range(len(sim.units))]
    side.legend(handles=_legend(st), loc="lower left", frameon=False, labelcolor=st["fg"], fontsize=st["font"] - 1)

    def frame(i):
        t, tv = t_start + i * step_s, i / fps            # sim time, video time
        flash = int(tv * 4) % 2 == 0                      # 2 flashes per video second
        pulse = 1 + 0.35 * math.sin(2 * math.pi * tv)     # 1 pulse per video second
        units = track[i]
        pips.set_facecolors([("white" if s == IDLE else POST_COLOR) for s, _ in units])
        away = [(u, s, p) for u, (s, p) in enumerate(units) if s != IDLE]
        unit_dots.set_offsets([p for _, _, p in away] or np.empty((0, 2)))
        unit_dots.set_facecolors([_unit_color(s, flash) for _, s, _ in away])
        for u, lab in enumerate(labels):
            s, (x, y) = units[u]
            lab.set_visible(debug and s != IDLE)
            lab.set_position((x + 0.22, y - 0.22))

        live = np.flatnonzero((t_call <= t) & (t < scene_done))
        waiting = live[t < t_disp[live]]
        cxy = [_xy(city, calls[j].node) for j in live]
        call_dots.set_offsets(cxy or np.empty((0, 2)))
        call_dots.set_facecolors([SEV_COLORS[calls[j].sev] for j in live])
        # on scene: enlarged so the diamond frames the unit dot sitting on it
        call_dots.set_sizes([(cell * (0.7 if t >= first[j] else 0.4 * pulse if t < t_disp[j] else 0.4)) ** 2
                             for j in live])
        call_dots.set_edgecolors(["magenta" if debug and disagree[j] else "black" for j in live])
        call_dots.set_linewidths([2.0 if debug and disagree[j] else 0.8 for j in live])
        late = [cxy[n] for n, j in enumerate(live) if late_at[j] <= t < first[j]] if flash else []
        caution.set_offsets(late or np.empty((0, 2)))
        lines.set_segments([[units[calls[j].unit][1], cxy[n]] for n, j in enumerate(live)
                            if t >= t_disp[j] and units[calls[j].unit][0] == EN_ROUTE])

        served = first <= t
        on_time = np.mean(first[served] - t_call[served] <= tau[served]) if served.any() else math.nan
        tod = (sim.start_hour * 3600 + t) % 86400
        text = [f"sim   {int(t // 3600)}:{int(t % 3600 // 60):02d}   time of day {int(tod // 3600):02d}:{int(tod % 3600 // 60):02d}",
                f"queue {len(waiting)}   on-time {'-' if math.isnan(on_time) else f'{on_time:.0%}'}"
                f"   served {int(served.sum())}/{int((t_call <= t).sum())}"]
        if i == 0:   # FuncAnimation may draw frame 0 twice; start clean
            prev.clear()
            target.clear()
            moving.clear()
        xy = []
        for u, (s, _) in enumerate(units):
            slot = slots[i][u]
            if u in prev and slot != target[u]:
                moving.pop(u, None)
                if hold[i, u] >= n_move and prev[u] == s:      # box neighbours shifted: glide to the new slot
                    moving[u] = (i, [shown[u]])
                elif hold[i, u] >= n_move and (prev[u], s) in paths:   # state change: follow the arrows
                    moving[u] = (i, [shown[u]] + paths[(prev[u], s)])
            prev[u], target[u] = s, slot
            if u in moving and i - moving[u][0] < n_move:
                f = (i - moving[u][0]) / n_move
                shown[u] = _polyline_at(moving[u][1] + [slot], f * f * (3 - 2 * f))   # smoothstep easing
            else:
                moving.pop(u, None)
                shown[u] = slot
            xy.append(shown[u])
        fleet.set_offsets(xy)
        for txt, p in zip(fleet_num, xy):
            txt.set_position(p)
        if debug:
            text.append(f"disagreements {int((disagree & (t_disp <= t)).sum())}   (sent != closest_road)")
        header.set_text("\n".join(text))

    path.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, frame, frames=n).save(path, writer=FFMpegWriter(fps=fps), dpi=st["dpi"],
                                             savefig_kwargs={"facecolor": st["bg"]})
    plt.close(fig)
    return path


def _flowchart(ax, st):
    """Draw the proposal's unit-state flowchart (blue = agent's dispatch, grey = events / fixed rules).
    Returns ({state: box centre}, unit circle radius in points, {(from, to): arrow waypoints})."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    edge, blue, f = ("#b8b8ad" if st["bg"] == "white" else "#8a8a80"), "#2a7de1", st["font"] - 2
    w, h = 2.2, 1.35
    boxes = {IDLE: (1.2, 4.6), EN_ROUTE: (3.75, 4.6), ON_SCENE: (6.3, 4.6), TRANSPORTING: (8.8, 4.6),
             RETURNING: (1.2, 1.1), UNLOADING: (8.8, 1.1)}
    names = {IDLE: "Idle at post", EN_ROUTE: "En route", ON_SCENE: "On scene", TRANSPORTING: "Transporting",
             RETURNING: "Returning", UNLOADING: "Unloading"}
    for s, (x, y) in boxes.items():
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.2",
                                    fc=st["bg"], ec=edge, lw=1.2))
        ax.text(x, y + 0.3, names[s], ha="center", va="center", color=st["fg"], fontsize=f - 1)
    q = (3.75, 1.1)   # "Call waiting?" decision
    ax.add_patch(plt.Polygon([(q[0] - 1.05, q[1]), (q[0], q[1] + 0.75), (q[0] + 1.05, q[1]), (q[0], q[1] - 0.75)],
                             fc=st["bg"], ec=edge, lw=1.2))
    ax.text(*q, "Call\nwaiting?", ha="center", va="center", color=st["fg"], fontsize=f - 1)

    def arrow(a, b, label="", color=edge, at=(0, 0), ha="center", head=True, along=False):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>" if head else "-", color=color, lw=1.6 if color == blue else 1.1,
                                              shrinkA=0, shrinkB=0))
        if label:   # along=True: text follows the arrow's on-screen angle
            (x0, y0), (x1, y1) = ax.transData.transform([a, b])
            ax.text((a[0] + b[0]) / 2 + at[0], (a[1] + b[1]) / 2 + at[1], label, ha=ha, va="center",
                    rotation=math.degrees(math.atan2(y1 - y0, x1 - x0)) if along else 0,
                    color=st["fg"], fontsize=f - 2, alpha=0.8)

    top, bot, hw = 4.6, 1.1, w / 2
    arrow((1.2 + hw, top), (3.75 - hw, top), "dispatched\n(+60 s)", blue, (0, 1.0))
    arrow((3.75 + hw, top), (6.3 - hw, top), "arrives", at=(0, 0.9))
    arrow((6.3 + hw, top), (8.8 - hw, top), "transport (p_s)", at=(0, 0.9))
    arrow((8.8, top - h / 2), (8.8, bot + h / 2), "at hospital", at=(-0.1, 0), ha="right")
    arrow((8.8 - hw, bot), (q[0] + 1.05, bot), "done", at=(0.9, 0.25))
    arrow((6.3, top - h / 2), (6.3, bot), "no\ntransport", at=(0.12, 0), ha="left", head=False)
    arrow((q[0], bot + 0.75), (3.75, top - h / 2), "yes:\nmost severe\ncall", at=(0.15, 0), ha="left")
    arrow((q[0] - 1.05, bot), (1.2 + hw, bot), "no", at=(0, 0.25))
    arrow((1.2, bot + h / 2), (1.2, top - h / 2), "arrives", at=(-0.1, 0), ha="right")
    arrow((1.2 + hw * 0.6, bot + h / 2), (3.75 - hw * 0.6, top - h / 2), "dispatched", blue, (-0.3, 0.15), along=True)
    pt_per_x = ax.get_position().width * ax.figure.get_figwidth() * 72 / 10

    right, left = (q[0] + 1.05, bot), (q[0] - 1.05, bot)              # diamond corners
    yes, no = [(q[0], bot + 0.75), (3.75, top - h / 2)], [left, (1.2 + hw, bot)]
    done, no_transport = [(8.8 - hw, bot), right], [(6.3, top - h / 2), (6.3, bot), right]
    paths = {(IDLE, EN_ROUTE): [(1.2 + hw, top), (3.75 - hw, top)],
             (EN_ROUTE, ON_SCENE): [(3.75 + hw, top), (6.3 - hw, top)],
             (ON_SCENE, TRANSPORTING): [(6.3 + hw, top), (8.8 - hw, top)],
             (TRANSPORTING, UNLOADING): [(8.8, top - h / 2), (8.8, bot + h / 2)],
             (UNLOADING, EN_ROUTE): done + yes, (UNLOADING, RETURNING): done + no,
             (ON_SCENE, EN_ROUTE): no_transport + yes, (ON_SCENE, RETURNING): no_transport + no,
             (RETURNING, IDLE): [(1.2, bot + h / 2), (1.2, top - h / 2)],
             (RETURNING, EN_ROUTE): [(1.2 + hw * 0.6, bot + h / 2), (3.75 - hw * 0.6, top - h / 2)]}
    return boxes, 0.16 * pt_per_x, paths


def _slots(states, boxes):
    """Flowchart position of each unit: the k-th unit in a state sits k-th in that box's row."""
    out = []
    for u, s in enumerate(states):
        k, n = states[:u].count(s), states.count(s)
        cx, cy = boxes[s]
        out.append((cx + (k - (n - 1) / 2) * 0.34, cy - 0.3))
    return out


def _polyline_at(pts, f):
    """Point at fraction f (0..1) of the way along a polyline, by length."""
    pts = np.asarray(pts, float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    d = f * seg.sum()
    for k, length in enumerate(seg):
        if d <= length or k == len(seg) - 1:
            return tuple(pts[k] + (d / length if length else 1.0) * (pts[k + 1] - pts[k]))
        d -= length
    return tuple(pts[-1])


def _unit_color(state, flash):
    if state == EN_ROUTE:
        return "#e41a1c" if flash else "white"
    if state == TRANSPORTING:
        return "#ffbf00" if flash else "white"
    return {IDLE: "white", ON_SCENE: "white", UNLOADING: "white", RETURNING: "#9e9e9e"}[state]


def _legend(st):
    dot = lambda fc, label, m="o", ec="black": Line2D([], [], marker=m, ls="", ms=8, mfc=fc, mec=ec, label=label)
    return [dot("#e41a1c", "en route (flashes white)"), dot("white", "on scene / unloading (at H)"),
            dot("#ffbf00", "transporting (flashes white)"), dot("#9e9e9e", "returning"),
            dot("white", "pip: unit at post", ec=POST_COLOR), dot(POST_COLOR, "pip: unit away", ec="white"),
            dot(SEV_COLORS[0], "critical call", "D"), dot(SEV_COLORS[1], "urgent call", "D"),
            dot(SEV_COLORS[2], "non-urgent call", "D"),
            Line2D([], [], color=st["line"], ls="--", label="unit -> its call"),
            Line2D([], [], ls="", marker="$!$", ms=12, mfc="white", mec=st["fg"], label="call past target (flashes)")]
