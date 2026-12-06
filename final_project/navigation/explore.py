"""Choosing where to drive while the robot doesn't know where it is yet."""
import math

import numpy as np

# deg either side of straight ahead (the real robot's body blocks the scan beyond ~110 deg)
PICK_RANGE = 100
SMOOTH = 10           # deg either side of a direction that count for it
MIN_VALID = 0.5       # a direction needs at least half of its beams not hidden by the body
OPEN_CAP = 5.0        # m, more open than this doesn't matter
NEAR_BEST = 0.9       # among directions this close to the most open, take the smallest turn


def pick_direction(a, r):
    """
    Relative heading (rad) towards open space, and how open it is (m).

    a, r: robot frame beam angles and ranges, inf = no return, NaN = robot body. A
    direction's openness is the closest echo within SMOOTH deg of it, so one long beam
    through a gap doesn't win, capped at OPEN_CAP so a missing return can't beat a real long
    one. Taking the smallest turn among the nearly-best keeps the robot going along a
    corridor instead of zig-zagging.
    """
    cands = []
    for c in range(-PICK_RANGE, PICK_RANGE + 1, 5):
        cr = math.radians(c)
        win = np.abs(np.degrees(np.arctan2(np.sin(a - cr), np.cos(a - cr)))) <= SMOOTH
        ok = win & ~np.isnan(r)
        if win.sum() == 0 or ok.sum() < MIN_VALID * win.sum():
            continue
        cands.append((c, min(float(np.min(r[ok])), OPEN_CAP)))
    if not cands:
        return math.radians(90), 0.0   # nothing usable in front: turn and look again
    best = max(v for _, v in cands)
    _, c, v = min((abs(c), c, v) for c, v in cands if v >= NEAR_BEST * best)
    return math.radians(c), v
