"""
Beam scoring shared by the start search and the particle filter.

Likelihood field model: a beam scores by how close its end point lands to a wall edge,
    p = Z_HIT * exp(-d^2 / 2 SIGMA^2) + Z_RAND
plus partial credit for beams that stop clearly SHORT of the wall the map expects in that
direction (furniture, people). A beam that goes past an expected wall gets no credit.
"""
import numpy as np

SIGMA = 0.3       # m, the maps are up to ~0.3 m off the real walls in places
Z_HIT = 0.9
Z_RAND = 0.1      # one unexplained beam can't zero a pose
SHORT_MARGIN = 0.3    # m shorter than expected counts as "something in the way"
# credit for a short beam. The search is generous so the true pose stays a candidate even
# in clutter, the filter is stricter so wrong candidates still lose while driving
Z_SHORT_SEARCH = 0.65
Z_SHORT_FILTER = 0.25
CHUNK = 4_000_000     # poses x beams per batch, keeps memory bounded


def log_likelihood(m, beams, x, y, th, z_short=Z_SHORT_FILTER):
    """Sum of log p over the beams for each pose (arrays). -inf if the pose is in a wall."""
    x, y, th = (np.atleast_1d(np.asarray(v, float)) for v in (x, y, th))
    out = np.empty(len(x))
    per = max(1, CHUNK // max(len(beams), 1))
    ex, ey = beams.ex[None, :], beams.ey[None, :]
    rr, aa = np.hypot(ex, ey), np.arctan2(ey, ex)   # end points seen from the robot centre
    for i in range(0, len(x), per):
        px, py, pt = x[i:i + per, None], y[i:i + per, None], th[i:i + per, None]
        c, s = np.cos(pt), np.sin(pt)
        d = m.distance(px + c * ex - s * ey, py + s * ex + c * ey)
        g = np.exp(-d * d / (2 * SIGMA ** 2))
        short = rr < m.expected_range(px, py, pt + aa) - SHORT_MARGIN   # NaN -> False
        p = Z_HIT * g + Z_RAND + z_short * short * (1 - g)
        out[i:i + per] = np.log(p).sum(axis=1)
    out[~m.is_free(x, y)] = -np.inf
    return out


def score(m, beams, x, y, th, z_short=Z_SHORT_FILTER):
    """Geometric mean of p per beam: Z_RAND when nothing matches, 1 when everything does."""
    return np.exp(log_likelihood(m, beams, x, y, th, z_short) / len(beams))
