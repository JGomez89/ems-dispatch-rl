"""Map drawing: plot_city shows what the simulator sees in a loaded map."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

# die-face pip offsets (in cell units) for a post holding 1..6 units
PIPS = {1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)],
        4: [(-1, -1), (1, -1), (-1, 1), (1, 1)], 5: [(-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)],
        6: [(-1, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (1, 1)]}
PIP_STEP = 0.22
POST_COLOR, HOSPITAL_COLOR, HIGHWAY_COLOR = "#1f77b4", "#d62728", "orange"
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
    ax.set_ylim(G - 0.5, -0.5)   # row 0 on top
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
