"""
Global planner: A* on a coarse grid over the map, then smoothing.

The grid cells are CELL map pixels wide (about 0.12 m) and keep the SMALLEST clearance in
the cell, so a cell is only free if all of it is. Moving through a cell costs its length
times (1 + WEIGHT * obstacle cost), which keeps the path away from walls where there is
room (middle of a corridor) but still lets it through doors.
"""
import heapq
import math

from final_project.navigation.costmap import NavMap
import numpy as np
from scipy import ndimage

CELL = 3          # map pixels per planner cell
WEIGHT = 4.0      # how much the planner avoids being close to walls
SHORTCUT_CLEAR = 0.75   # m, smoothing only cuts corners keeping this much room
STEP = 0.1        # m, spacing of the returned path points
NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class Planner:

    def __init__(self, nav):
        self.nav = nav
        h, w = nav.clear.shape
        hh, ww = h // CELL, w // CELL
        blocks = nav.clear[:hh * CELL, :ww * CELL].reshape(hh, CELL, ww, CELL)
        self.map_clear = blocks.min(axis=(1, 3))
        self.h, self.w = hh, ww
        self.cell = CELL * nav.res
        # obstacles seen blocking the way that aren't on the map; they count like walls
        self.seen = np.zeros((hh, ww), bool)
        self.update_cost()

    def update_cost(self):
        self.clear = self.map_clear
        if self.seen.any():
            self.clear = np.minimum(self.clear, ndimage.distance_transform_edt(~self.seen) *
                                    self.cell)
        self.cost = NavMap.cost(self.clear)

    def to_cell(self, x, y):
        row = int((self.nav.m.h - y / self.nav.res) // CELL)
        col = int((x / self.nav.res) // CELL)
        return row, col

    def to_world(self, row, col):
        return (col + 0.5) * self.cell, (self.nav.m.h * self.nav.res) - (row + 0.5) * self.cell

    def nearest_free(self, row, col, radius=6):
        """Nearest free cell, for a start or goal that is a little too close to a wall."""
        if self.free(row, col):
            return row, col
        best = None
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if self.free(row + dr, col + dc):
                    d = dr * dr + dc * dc
                    if best is None or d < best[0]:
                        best = (d, row + dr, col + dc)
        return None if best is None else best[1:]

    def free(self, row, col):
        return 0 <= row < self.h and 0 <= col < self.w and np.isfinite(self.cost[row, col])

    def block(self, pts):
        """Add obstacle points (x, y) the map doesn't have; paths keep clear of them like walls."""
        for x, y in pts:
            r, c = self.to_cell(x, y)
            if 0 <= r < self.h and 0 <= c < self.w:
                self.seen[r, c] = True
        self.update_cost()

    def clear_blocks(self):
        self.seen[:] = False
        self.update_cost()

    def plan(self, start, goal):
        """(n, 2) points from start to goal in the map frame, None if there is no way."""
        s = self.nearest_free(*self.to_cell(*start))
        g = self.nearest_free(*self.to_cell(*goal))
        if s is None or g is None:
            return None
        cells = self.astar(s, g)
        if cells is None:
            return None
        pts = [self.to_world(r, c) for r, c in cells]
        pts[0], pts[-1] = tuple(start[:2]), tuple(goal[:2])
        return resample(self.shortcut(pts), STEP)

    def astar(self, s, g):
        gscore = np.full((self.h, self.w), np.inf)
        parent = np.full((self.h, self.w), -1, dtype=np.int64)
        gscore[s] = 0.0
        heap = [(0.0, s)]
        while heap:
            _, cur = heapq.heappop(heap)
            if cur == g:
                break
            r, c = cur
            base = gscore[r, c]
            for dr, dc in NEIGHBORS:
                nr, nc = r + dr, c + dc
                if not self.free(nr, nc):
                    continue
                step = math.hypot(dr, dc) * (1.0 + WEIGHT * self.cost[nr, nc])
                if base + step < gscore[nr, nc]:
                    gscore[nr, nc] = base + step
                    parent[nr, nc] = r * self.w + c
                    heapq.heappush(heap, (base + step + math.hypot(nr - g[0], nc - g[1]),
                                          (nr, nc)))
        if not np.isfinite(gscore[g]):
            return None
        path = [g]
        while path[-1] != s:
            p = parent[path[-1]]
            path.append((p // self.w, p % self.w))
        return path[::-1]

    def line_clear(self, a, b):
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (self.nav.res * 2)))
        xs, ys = np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)
        ok = self.nav.clearance(xs, ys) >= SHORTCUT_CLEAR
        if self.seen.any():   # obstacles marked on the planner grid count too
            rows = ((self.nav.m.h - ys / self.nav.res) // CELL).astype(int).clip(0, self.h - 1)
            cols = ((xs / self.nav.res) // CELL).astype(int).clip(0, self.w - 1)
            ok &= self.clear[rows, cols] >= SHORTCUT_CLEAR
        return bool(ok.all())

    def shortcut(self, pts):
        """Remove the grid zigzag: from each point, go straight as far as the view stays clear."""
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            j = i + 1
            while j + 1 < len(pts) and self.line_clear(pts[i], pts[j + 1]):
                j += 1
            out.append(pts[j])
            i = j
        return out


def resample(pts, step):
    pts = np.asarray(pts, float)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.arange(0.0, s[-1], step)
    t = np.append(t, s[-1])
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)


def path_length(path):
    return float(np.hypot(*np.diff(path, axis=0).T).sum())
