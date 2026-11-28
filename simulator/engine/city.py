"""Road graph for one map file, with all-pairs road times and paths cached."""
import heapq
import json
from pathlib import Path

import numpy as np

from simulator import simulator_config as cfg


class City:
    def __init__(self, m):
        G = self.G = m["grid_size"]
        self.name = m.get("name", "")
        self.n = G * G
        node = lambda rc: rc[0] * G + rc[1]
        blocked = {node(b) for b in m["blocked"]}
        self.posts = [node(p) for p in m["posts"]]
        self.hospitals = [node(h) for h in m["hospitals"]]
        self.unit_posts = list(m["unit_posts"])
        self.row_types, self.col_types, self.highways = m["row_types"], m["col_types"], m["highways"]
        self.blocked = sorted(blocked)
        demand = np.asarray(m["demand"], float).reshape(-1)

        # validate at the trust boundary: map files come from outside this module
        assert len(m["row_types"]) == len(m["col_types"]) == G and demand.size == self.n
        assert len(self.posts) == cfg.N_POSTS and 1 <= len(self.hospitals) <= 2
        assert self.unit_posts and all(0 <= p < cfg.N_POSTS for p in self.unit_posts)
        assert not blocked & set(self.posts + self.hospitals), "post/hospital on a blocked cell"
        assert (demand >= 0).all() and demand.sum() > 0
        assert not demand[list(blocked)].any(), "demand on a blocked cell"
        assert all(0 <= r < G and 0 <= c < G for line in m["highways"] for r, c in line), "highway point off the map"
        assert not blocked & {node(p) for line in m["highways"] for p in line}, "interchange on a blocked cell"

        # (x, y) miles per node, x = column. Everything outside this constructor and load() uses xy, never row/col,
        # so a non-grid loader (OSM stretch) only has to fill the same fields.
        self.xy = np.array([(i % G, i // G) for i in range(self.n)], float) * cfg.BLOCK_MILES
        sec = lambda blocks, road: blocks * cfg.BLOCK_MILES / cfg.ROAD_SPEED_MPH[road] * 3600
        adj = [[] for _ in range(self.n)]

        def add(a, b, t):
            if a not in blocked and b not in blocked:
                adj[a].append((b, t))
                adj[b].append((a, t))

        for r in range(G):
            for c in range(G):
                if c + 1 < G:
                    add(node((r, c)), node((r, c + 1)), sec(1, m["row_types"][r]))
                if r + 1 < G:
                    add(node((r, c)), node((r + 1, c)), sec(1, m["col_types"][c]))
        for line in m["highways"]:   # interchanges joined in order; edges may span many blocks
            for a, b in zip(line, line[1:]):
                add(node(a), node(b), sec(float(np.hypot(a[0] - b[0], a[1] - b[1])), "highway"))

        self.T = np.full((self.n, self.n), np.inf)          # road seconds
        self.pred = np.full((self.n, self.n), -1, int)      # pred[s, v] = node before v on s->v path
        for s in range(self.n):
            if s not in blocked:
                self._dijkstra(s, adj)
        self.miles = np.hypot(*(self.xy[:, None, :] - self.xy[None, :, :]).transpose(2, 0, 1))
        zx, zy = np.floor(self.xy / (cfg.ZONE_BLOCKS * cfg.BLOCK_MILES) + 1e-9).astype(int).T
        self.zones = zy * (zx.max() + 1) + zx   # square zones in reading order

        self.demand = demand / demand.sum()
        assert np.isfinite(self.T[np.ix_(self.posts, np.flatnonzero(self.demand))]).all(), \
            "some demand cell is unreachable from a post"

    def _dijkstra(self, s, adj):
        T, pred = self.T[s], self.pred[s]
        T[s] = 0.0
        pq = [(0.0, s)]
        while pq:
            d, v = heapq.heappop(pq)
            if d > T[v]:
                continue
            for w, t in adj[v]:
                if d + t < T[w]:
                    T[w], pred[w] = d + t, v
                    heapq.heappush(pq, (d + t, w))

    def path(self, s, t):
        """Nodes from s to t inclusive along the cached shortest path."""
        out = [t]
        while out[-1] != s:
            out.append(self.pred[s, out[-1]])
        return out[::-1]

    def zone(self, v):
        """ZONE_BLOCKS-square zones (16 on a 16x16 map), for equity metrics."""
        return int(self.zones[v])

    @classmethod
    def load(cls, path):
        """Read a Tiled JSON map (.tmj): layers "plan", "demand", "highways". Format: README, maps/."""
        path = Path(path)
        m = json.loads(path.read_text())
        assert m.get("orientation") == "orthogonal" and not m.get("infinite"), f"{path}: need a finite orthogonal map"
        G = m["width"]
        assert m["height"] == G, f"{path}: map must be square"

        tiles = {}   # gid -> tile properties, e.g. {"kind": "post", "units": 2}
        for ts in m["tilesets"]:
            t = json.loads((path.parent / ts["source"]).read_text()) if "source" in ts else ts
            for tile in t.get("tiles", []):
                tiles[ts["firstgid"] + tile["id"]] = {p["name"]: p["value"] for p in tile.get("properties", [])}
        layers = {layer["name"]: layer for layer in m["layers"]}
        props = {p["name"]: p["value"] for p in m.get("properties", [])}

        def grid(name, kinds):
            data = layers[name]["data"]
            assert isinstance(data, list), f"{path}: set layer '{name}' Tile Layer Format to CSV"
            cells = [tiles.get(gid & 0x1FFFFFFF, {"kind": f"unknown gid {gid}"}) if gid else {} for gid in data]
            for i, t in enumerate(cells):   # top 3 gid bits are Tiled's flip flags, masked above
                assert not t or t.get("kind") in kinds, f"{path}: layer '{name}' cell {divmod(i, G)} holds {t}"
            return cells

        plan, demand = grid("plan", {"blocked", "post", "hospital"}), grid("demand", {"demand"})
        cells = lambda kind: [i for i, t in enumerate(plan) if t.get("kind") == kind]
        rc = lambda i: [i // G, i % G]
        road = {"=": "main", "-": "side"}
        for key in ("row_types", "col_types"):
            assert set(props[key]) <= set(road), f"{path}: {key} may only use '=' (main) and '-' (side)"
        highways = []
        for obj in layers.get("highways", {}).get("objects", []):
            assert "polyline" in obj, f"{path}: highway object {obj['id']} must be a polyline"
            highways.append([[int((obj["y"] + p["y"]) // m["tileheight"]), int((obj["x"] + p["x"]) // m["tilewidth"])]
                             for p in obj["polyline"]])
        return cls({
            "name": path.stem, "grid_size": G,
            "row_types": [road[ch] for ch in props["row_types"]],
            "col_types": [road[ch] for ch in props["col_types"]],
            "highways": highways,
            "blocked": [rc(i) for i in cells("blocked")],
            "posts": [rc(i) for i in cells("post")],          # numbered in reading order
            "hospitals": [rc(i) for i in cells("hospital")],
            "unit_posts": [k for k, i in enumerate(cells("post")) for _ in range(plan[i]["units"])],
            "demand": [[t.get("weight", 0) for t in demand[r * G:(r + 1) * G]] for r in range(G)],
        })
