"""Where does a 360 deg scan fit on the map: around known start poses, or anywhere."""
import math

from final_project.geometry import ang_diff, wrap
from final_project.localization import sensor_model as sm
import numpy as np

# Project 1 start poses (x, y, yaw); the simulator adds up to 0.5 m and 0.1 rad
STARTS = {
    'p1': [(43, 73.3, -1.57), (66, 73.3, 1.57), (20, 10, 0), (43, 43, -1.57)],
    'bonus': [(43, 60, 1), (66, 85, -1.57), (43, 35, 0)],
}
START_WINDOW = (0.6, 0.05, math.radians(10), math.radians(1))   # half xy, step, half yaw, step

# whole map search (used when no start fits, and after the robot got lost)
GRID_XY = 0.2
GRID_YAW = math.radians(5)
BEAMS_COARSE = 90
N_CANDIDATES = 200
PRE_NMS = (0.4, math.radians(10))
NMS = (1.0, math.radians(30))
K_MAX = 50
REFINE = (0.1, 0.05, math.radians(3), math.radians(1))


def start_poses(spec):
    """'p1', 'p1+bonus', 'x,y,yaw;x,y,yaw;...' or '' -> list of poses."""
    if not spec:
        return []
    if all(part in STARTS for part in spec.split('+')):
        return [p for part in spec.split('+') for p in STARTS[part]]
    return [tuple(float(v) for v in p.split(',')) for p in spec.split(';') if p.strip()]


def local_grid(window):
    half, step, half_t, step_t = window
    d = np.arange(-half, half + 1e-9, step)
    t = np.arange(-half_t, half_t + 1e-9, step_t)
    return (v.ravel() for v in np.meshgrid(d, d, t, indexing='ij'))


def search_starts(m, beams, starts):
    """Best pose in a small window around each start, best first: (n, 4) x, y, yaw, score."""
    dx, dy, dt = local_grid(START_WINDOW)
    out = []
    for sx, sy, st in starts:
        x, y, th = sx + dx, sy + dy, st + dt
        s = sm.score(m, beams, x, y, th, sm.Z_SHORT_SEARCH)
        k = int(np.argmax(s))
        out.append((x[k], y[k], float(wrap(th[k])), s[k]))
    return np.array(sorted(out, key=lambda c: -c[3]))


def nms(x, y, th, order, radius, angle, limit):
    """Greedy non-max suppression: keep a pose unless a kept one is within radius AND angle."""
    kept = []
    for i in order:
        if kept:
            k = np.array(kept)
            close = np.hypot(x[k] - x[i], y[k] - y[i]) < radius
            if (close & (ang_diff(th[k], th[i]) < angle)).any():
                continue
        kept.append(i)
        if len(kept) == limit:
            break
    return np.array(kept, dtype=int)


def search_map(m, beams, mask):
    """
    Coarse grid over every free cell in mask, then refine the best distinct candidates.

    Returns (n, 4) x, y, yaw, score (all beams), best first.
    """
    xs = np.arange(GRID_XY / 2, m.w * m.res, GRID_XY)
    ys = np.arange(GRID_XY / 2, m.h * m.res, GRID_XY)
    gx, gy = (v.ravel() for v in np.meshgrid(xs, ys))
    row, col = m.world_to_pixel(gx, gy)
    ok = m.inside(row, col)
    ok[ok] = mask[row[ok], col[ok]]
    cx, cy = gx[ok], gy[ok]
    yaws = np.arange(0, 2 * math.pi, GRID_YAW)
    x, y = np.repeat(cx, len(yaws)), np.repeat(cy, len(yaws))
    th = np.tile(yaws, len(cx))
    ll = sm.log_likelihood(m, beams.subsample(BEAMS_COARSE), x, y, th, sm.Z_SHORT_SEARCH)

    top = np.argpartition(-ll, min(20000, len(ll) - 1))[:20000]
    top = top[np.argsort(-ll[top])]
    keep = nms(x, y, th, top, *PRE_NMS, N_CANDIDATES)
    px, py, pt = x[keep], y[keep], th[keep]

    dx, dy, dt = local_grid(REFINE)
    rx = (px[:, None] + dx[None]).ravel()
    ry = (py[:, None] + dy[None]).ravel()
    rt = (pt[:, None] + dt[None]).ravel()
    s = sm.log_likelihood(m, beams, rx, ry, rt, sm.Z_SHORT_SEARCH).reshape(len(px), -1)
    idx = np.arange(len(px)) * s.shape[1] + s.argmax(axis=1)
    px, py, pt = rx[idx], ry[idx], rt[idx]

    score = sm.score(m, beams, px, py, pt, sm.Z_SHORT_SEARCH)
    final = nms(px, py, pt, np.argsort(-score), *NMS, K_MAX)
    return np.stack([px[final], py[final], wrap(pt[final]), score[final]], axis=1)
