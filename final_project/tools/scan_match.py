"""2D scan matching (ICP) between two scans, used to measure true motion for calibration."""
import math

import numpy as np
from scipy.spatial import cKDTree


def transform(pts, dx, dy, dt):
    c, s = math.cos(dt), math.sin(dt)
    return np.stack([c * pts[:, 0] - s * pts[:, 1] + dx, s * pts[:, 0] + c * pts[:, 1] + dy], 1)


def cost(tree, pts, pose, trunc=0.3):
    d, _ = tree.query(transform(pts, *pose), distance_upper_bound=trunc)
    return float(np.minimum(d, trunc).mean())


def icp(ref, src, init, iters=40, max_dist=0.5):
    """
    Pose of src's frame in ref's frame: ref_point = R(dt) src_point + (dx, dy).

    ref, src: (n, 2) endpoints in each scan's robot frame. init: guess (dx, dy, dt), e.g.
    from odometry. A coarse rotation search comes first because odometry heading can be
    tens of degrees off after a full spin.
    """
    tree = cKDTree(ref)
    dx, dy, dt = init
    rots = dt + np.radians(np.arange(-40, 40.01, 0.5))
    dt = min(rots, key=lambda r: cost(tree, src, (dx, dy, r)))
    pose = np.array([dx, dy, dt])
    for i in range(iters):
        moved = transform(src, *pose)
        d, j = tree.query(moved)
        # tighter outlier gate as it converges
        gate = max(max_dist * (1 - i / iters), 0.1)
        ok = d < gate
        if ok.sum() < 10:
            break
        a, b = src[ok], ref[j[ok]]
        ca, cb = a.mean(0), b.mean(0)
        h = (a - ca).T @ (b - cb)
        u, _, vt = np.linalg.svd(h)
        r = vt.T @ u.T
        if np.linalg.det(r) < 0:
            vt[1] *= -1
            r = vt.T @ u.T
        t = cb - r @ ca
        new = np.array([t[0], t[1], math.atan2(r[1, 0], r[0, 0])])
        done = np.abs(new - pose).max() < 1e-5
        pose = new
        if done:
            break
    d, _ = tree.query(transform(src, *pose))
    inl = d < 0.1
    rmse = float(np.sqrt(np.mean(d[inl] ** 2))) if inl.any() else float('nan')
    return pose, rmse, float(inl.mean())


def along_constrained(ref, src, pose, direction, step=0.3):
    """
    How much worse the match gets when shifted +-step along direction (rad, ref frame).

    Near 0 means the scans can't tell where along that line we are (a featureless corridor),
    so a distance from scan matching shouldn't be trusted there.
    """
    tree = cKDTree(ref)
    base = cost(tree, src, pose)
    worse = []
    for s in (-step, step):
        p = (pose[0] + s * math.cos(direction), pose[1] + s * math.sin(direction), pose[2])
        worse.append(cost(tree, src, p) - base)
    return min(worse)
