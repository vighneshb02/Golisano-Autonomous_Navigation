"""Map loading, world <-> pixel conversion, the likelihood field and expected ranges."""
import os

from ament_index_python.packages import get_package_share_directory
import numpy as np
from PIL import Image
from scipy import ndimage

RES = 0.0388            # m per pixel, origin at the bottom left of the image
OCC_THRESH = 100        # darker than this is an obstacle
OFF_MAP_DIST = 2.0      # likelihood field value outside the image
START_CLEARANCE = 0.8   # m, starts are at least 1 m from walls (minus a margin)

# sim: the map the simulator's world is built from
# hd: the professor's high resolution map, matches the real building better
# edited: the hd map with the fixed furniture drawn in (drawn at 1.5x coarser pixels)
MAP_FILES = {'sim': 'golisano3bw.png', 'hd': 'golisano3hidef.png',
             'edited': 'golisano3occupancy_final.png'}
GRID_SIZE = (2012, 3069)  # all maps cover the same area, scaled to this grid

# expected range table: from the centre of every free TABLE_STEP cell, the distance to the
# first wall in each of 360 directions. built once per map (~2 min) and cached
TABLE_STEP = 0.2
TABLE_MAX = 20.0
CACHE_DIR = os.path.expanduser('~/.cache/final_project')


class Map:

    def __init__(self, which='hd', start_clearance=START_CLEARANCE):
        self.which = which
        self.res = RES
        path = os.path.join(get_package_share_directory('final_project'), 'maps',
                            MAP_FILES[which])
        im = Image.open(path).convert('L')
        if im.size != GRID_SIZE:
            im = im.resize(GRID_SIZE, Image.NEAREST)
        self.img = np.array(im)
        self.h, self.w = self.img.shape
        self.occ = self.img < OCC_THRESH

        # likelihood field = distance to the nearest wall EDGE. the outside of the building
        # is solid black, so with distance to any black pixel a beam ending inside a wall
        # would count as a perfect hit
        inner = ndimage.binary_erosion(self.occ, np.ones((3, 3)), border_value=1)
        edge = self.occ & ~inner
        self.dist = (ndimage.distance_transform_edt(~edge) * RES).astype(np.float32)

        self.clearance = (ndimage.distance_transform_edt(~self.occ) * RES).astype(np.float32)
        self.valid_start = ~self.occ & (self.clearance >= start_clearance)

        # padded copies: clipping an index into these handles points off the map
        self.dist_pad = np.pad(self.dist, 1, constant_values=np.float32(OFF_MAP_DIST))
        self.occ_pad = np.pad(self.occ, 1, constant_values=True)
        self._idx = self._table = None

    # ---------------- coordinates ----------------
    def world_to_pixel(self, x, y):
        col = np.floor(np.asarray(x) / RES).astype(np.int64)
        row = np.floor(self.h - np.asarray(y) / RES).astype(np.int64)   # rows go down
        return row, col

    def pixel_to_world(self, row, col):
        return (np.asarray(col) + 0.5) * RES, (self.h - np.asarray(row) - 0.5) * RES

    def inside(self, row, col):
        return (row >= 0) & (row < self.h) & (col >= 0) & (col < self.w)

    def lookup(self, grid, x, y, off_map):
        row, col = self.world_to_pixel(x, y)
        ok = self.inside(row, col)
        out = np.full(row.shape, off_map, dtype=grid.dtype)
        out[ok] = grid[row[ok], col[ok]]
        return out

    def _padded(self, grid, x, y):
        row, col = self.world_to_pixel(x, y)
        return grid[np.clip(row + 1, 0, self.h + 1), np.clip(col + 1, 0, self.w + 1)]

    def distance(self, x, y):
        """Likelihood field: metres to the nearest wall edge."""
        return self._padded(self.dist_pad, x, y)

    def is_free(self, x, y):
        return ~self._padded(self.occ_pad, x, y)

    def wall_clearance(self, x, y):
        return self.lookup(self.clearance, x, y, np.float32(0.0))

    # ---------------- expected ranges ----------------
    def range_table(self):
        if self._table is None:
            path = os.path.join(CACHE_DIR, f'range_table_{self.which}_{TABLE_STEP}.npz')
            if os.path.exists(path):
                f = np.load(path)
                self._idx, self._table = f['idx'], f['table']
            else:
                print(f'building the expected range table for the {self.which} map '
                      '(only the first time)...', flush=True)
                self._idx, self._table = self._build_range_table()
                os.makedirs(CACHE_DIR, exist_ok=True)
                np.savez_compressed(path, idx=self._idx, table=self._table)
        return self._idx, self._table

    def _build_range_table(self):
        nx = int(np.ceil(self.w * RES / TABLE_STEP))
        ny = int(np.ceil(self.h * RES / TABLE_STEP))
        gx, gy = np.meshgrid((np.arange(nx) + 0.5) * TABLE_STEP,
                             (np.arange(ny) + 0.5) * TABLE_STEP)
        free = self.is_free(gx, gy)
        idx = np.full((ny, nx), -1, dtype=np.int32)
        idx[free] = np.arange(free.sum())
        cx, cy = gx[free], gy[free]
        ang = np.radians(np.arange(360))
        table = np.empty((len(cx), 360), dtype=np.float16)
        steps = np.arange(0, TABLE_MAX, RES / 2)
        seg = int(1.0 / (RES / 2))
        for i in range(0, len(cx), 300):
            ox = np.repeat(cx[i:i + 300], 360)
            oy = np.repeat(cy[i:i + 300], 360)
            dx = np.tile(np.cos(ang), len(ox) // 360)
            dy = np.tile(np.sin(ang), len(ox) // 360)
            d = np.full(len(ox), TABLE_MAX)
            active = np.arange(len(ox))
            # march 1 m at a time, dropping the rays that already hit something
            for k in range(0, len(steps), seg):
                r = steps[k:k + seg]
                hit = ~self.is_free(ox[active, None] + r * dx[active, None],
                                    oy[active, None] + r * dy[active, None])
                got = hit.any(axis=1)
                d[active[got]] = r[np.argmax(hit[got], axis=1)]
                active = active[~got]
                if active.size == 0:
                    break
            table[i:i + 300] = d.reshape(-1, 360)
        return idx, table

    def expected_range(self, x, y, ang):
        """Distance to the first wall from (x, y) in direction ang, NaN if (x, y) isn't free."""
        idx, table = self.range_table()
        x, y, ang = np.broadcast_arrays(x, y, ang)
        ix = np.floor(x / TABLE_STEP).astype(np.int64)
        iy = np.floor(y / TABLE_STEP).astype(np.int64)
        ok = (ix >= 0) & (ix < idx.shape[1]) & (iy >= 0) & (iy < idx.shape[0])
        row = np.full(x.shape, -1, dtype=np.int64)
        row[ok] = idx[iy[ok], ix[ok]]
        b = np.floor(np.mod(np.degrees(ang) + 0.5, 360)).astype(np.int64) % 360
        out = np.full(x.shape, np.nan, dtype=np.float32)
        good = row >= 0
        out[good] = table[row[good], b[good]]
        return out
