"""LaserScan -> beams in the robot frame, and merging stopped scans into one 360 deg scan."""
import math

import numpy as np
from scipy.spatial import cKDTree

# lidar position in front of the robot centre (sim URDF / real robot's static transform)
LIDAR_X = {'sim': 0.17, 'real': 0.14}
ANGLE_OFFSET = -math.pi / 2   # the lidar is mounted so index 0 points to the robot's left
MIN_RANGE = 0.4               # closer than this is the robot's own body
MAX_RANGE = 16.0              # the real lidar's range; the sim one is capped to match

ALIGN_SEARCH = math.radians(30)   # heading correction searched around the odometry turn
ALIGN_TRUNC = 0.3                 # m, nearest neighbour distances are capped at this


class Beams:
    """Beams in the robot frame: origin (ox, oy), angle a, range r, endpoint (ex, ey)."""

    def __init__(self, ox, oy, a, r):
        self.ox, self.oy = np.asarray(ox, float), np.asarray(oy, float)
        self.a, self.r = np.asarray(a, float), np.asarray(r, float)
        self.ex = self.ox + self.r * np.cos(self.a)
        self.ey = self.oy + self.r * np.sin(self.a)

    def __len__(self):
        return len(self.r)

    def take(self, idx):
        return Beams(self.ox[idx], self.oy[idx], self.a[idx], self.r[idx])

    def subsample(self, n):
        """Keep n beams spread evenly around."""
        if len(self) <= n:
            return self
        order = np.argsort(np.mod(self.a, 2 * math.pi))
        return self.take(order[np.linspace(0, len(self) - 1, n).astype(int)])


def from_ranges(ranges, angle_min, angle_increment, range_max, lidar_x):
    """Body hits and no-return beams are dropped: the likelihood field can't score them."""
    r = np.asarray(ranges, float)
    a = ANGLE_OFFSET + angle_min + np.arange(len(r)) * angle_increment
    keep = np.isfinite(r) & (r >= MIN_RANGE) & (r < range_max)
    return Beams(np.full(keep.sum(), lidar_x), np.zeros(keep.sum()), a[keep], r[keep])


def from_scan(msg, lidar_x):
    return from_ranges(msg.ranges, msg.angle_min, msg.angle_increment,
                       min(msg.range_max, MAX_RANGE), lidar_x)


def scan_angles(msg):
    """Robot frame angle of every beam, and ranges with no-return = inf, body = NaN."""
    r = np.array(msg.ranges, float)
    a = ANGLE_OFFSET + msg.angle_min + np.arange(len(r)) * msg.angle_increment
    r[np.isnan(r) | (r >= msg.range_max)] = np.inf
    r[r < MIN_RANGE] = np.nan
    return np.arctan2(np.sin(a), np.cos(a)), r


def _rotated(b, dt):
    c, s = math.cos(dt), math.sin(dt)
    return np.stack([c * b.ex - s * b.ey, s * b.ex + c * b.ey], axis=1)


def align(views):
    """
    Correct the heading of each stopped view by matching it to the views before it.

    views: list of (beams, heading change from odometry since the first view). Odometry
    heading drifts several degrees per 90 deg turn, which would smear the merged scan, so
    it is only the starting guess. Returns the corrected heading changes.
    """
    out = [views[0][1]]
    ref = _rotated(views[0][0], views[0][1])
    for b, dt_odom in views[1:]:
        tree = cKDTree(ref)

        def cost(dt):
            d, _ = tree.query(_rotated(b, dt), distance_upper_bound=ALIGN_TRUNC)
            return np.minimum(d, ALIGN_TRUNC).mean()

        coarse = dt_odom + np.arange(-ALIGN_SEARCH, ALIGN_SEARCH + 1e-9, math.radians(0.5))
        best = min(coarse, key=cost)
        fine = best + np.radians(np.arange(-0.5, 0.51, 0.1))
        best = min(fine, key=cost)
        out.append(float(best))
        ref = np.concatenate([ref, _rotated(b, best)])
    return out


def merge(views, bin_deg=1.0):
    """
    Merge views (beams, heading change) taken while turning in place into one scan.

    Keeps one beam per bin_deg of direction (the median range one).
    """
    ox, oy, a, r = [], [], [], []
    for b, dt in views:
        c, s = math.cos(dt), math.sin(dt)
        ox.append(c * b.ox - s * b.oy)
        oy.append(s * b.ox + c * b.oy)
        a.append(b.a + dt)
        r.append(b.r)
    merged = Beams(np.concatenate(ox), np.concatenate(oy), np.concatenate(a),
                   np.concatenate(r))
    bins = np.floor(np.degrees(np.mod(merged.a, 2 * math.pi)) / bin_deg).astype(int)
    keep = []
    for k in np.unique(bins):
        idx = np.nonzero(bins == k)[0]
        keep.append(idx[np.argsort(merged.r[idx])[len(idx) // 2]])
    return merged.take(np.array(keep))
