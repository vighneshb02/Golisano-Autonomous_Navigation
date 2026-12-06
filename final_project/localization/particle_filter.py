"""Monte Carlo localization seeded from the start search: predict, update, resample, estimate."""
import math

from final_project.geometry import wrap
from final_project.localization import sensor_model as sm
import numpy as np

N_PARTICLES = 5000
SEED_FRAC = 0.80            # seed the candidates scoring at least this fraction of the best
SEED_MIN, SEED_MAX = 5, 50
SEED_SIGMA_XY, SEED_SIGMA_YAW = 0.25, math.radians(5)
RANDOM_FRAC = 0.05          # uniform random particles when seeding a search
RANDOM_FRAC_RESAMPLE = 0.02  # ...and at each resample, but only until converged

BEAMS = 60
# beams aren't independent; dividing the log likelihood keeps the weights from collapsing
# onto one look-alike place before driving could tell them apart
TEMP = 25.0

# odometry motion model noise (a1..a4, Probabilistic Robotics). real: measured with
# calibrate_odom (x1.5 margin). sim: generous, the simulated odometry is ~10% off
ALPHA = {'sim': (0.1, 0.05, 0.1, 0.05), 'real': (0.02, 0.02, 0.02, 0.005)}
# odometry scale (distance, rotation): the sim odometry reports 3.00 m for 2.70 m driven
# and 361 deg for a 335 deg turn (measured against gazebo); the real robot is within 1%
ODOM_SCALE = {'sim': (2.70 / 3.00, 335.3 / 360.8), 'real': (1.0, 1.0)}

CONV_RADIUS, CONV_ANGLE = 0.5, math.radians(15)
CONV_FRAC = 0.8             # weight within CONV_RADIUS / ANGLE of the estimate
CONV_N = 5                  # updates in a row
MIN_TRAVEL = 1.5            # m driven before a convergence counts
MIN_SCORE = 0.5             # scan fit at the estimate (geometric mean per beam)
LOST_N = 5                  # updates below MIN_SCORE after converging -> lost
STUCK_N = 10                # ...or before converging -> search again
MODE_CANDIDATES = 200
POLISH = (0.3, 0.02, math.radians(5), math.radians(0.5))


class ParticleFilter:

    def __init__(self, m, robot='sim', rng=None):
        self.m = m
        self.alpha = ALPHA[robot]
        self.rng = rng or np.random.default_rng()
        self.x = self.y = self.th = self.logw = np.zeros(0)
        # pose each particle was seeded at, to tell where the robot started (NaN = random)
        self.x0 = self.y0 = self.th0 = np.zeros(0)
        self.conv_count = self.low_count = self.stuck_count = 0
        self.travel = 0.0
        self.converged = False
        r, c = np.nonzero(m.valid_start)
        self.free_x, self.free_y = m.pixel_to_world(r, c)

    def __len__(self):
        return len(self.x)

    # ---------------- seeding ----------------
    def random_particles(self, n):
        i = self.rng.integers(0, len(self.free_x), n)
        j = self.m.res / 2
        return (self.free_x[i] + self.rng.uniform(-j, j, n),
                self.free_y[i] + self.rng.uniform(-j, j, n),
                self.rng.uniform(-math.pi, math.pi, n))

    def seed(self, candidates, random_frac=RANDOM_FRAC):
        """Particles around the best candidates (x, y, yaw, score), count ~ score."""
        s = candidates[:, 3]
        n = int((s >= SEED_FRAC * s[0]).sum())
        kept = candidates[:min(max(n, SEED_MIN), SEED_MAX, len(candidates))]
        n_rand = int(random_frac * N_PARTICLES)
        counts = np.floor((N_PARTICLES - n_rand) * kept[:, 3] / kept[:, 3].sum()).astype(int)
        xs, ys, ts = [], [], []
        for (cx, cy, ct, _), k in zip(kept, counts):
            xs.append(cx + self.rng.normal(0, SEED_SIGMA_XY, k))
            ys.append(cy + self.rng.normal(0, SEED_SIGMA_XY, k))
            ts.append(ct + self.rng.normal(0, SEED_SIGMA_YAW, k))
        rx, ry, rt = self.random_particles(N_PARTICLES - counts.sum())
        self.x = np.concatenate(xs + [rx])
        self.y = np.concatenate(ys + [ry])
        self.th = wrap(np.concatenate(ts + [rt]))
        self.logw = np.zeros(len(self.x))
        self.x0, self.y0, self.th0 = self.x.copy(), self.y.copy(), self.th.copy()
        self.x0[counts.sum():] = np.nan
        self.conv_count = self.low_count = self.stuck_count = 0
        self.travel = 0.0
        self.converged = False
        return kept

    # ---------------- filter ----------------
    def predict(self, rot1, trans, rot2):
        n = len(self.x)
        a1, a2, a3, a4 = self.alpha
        self.travel += trans
        r1 = rot1 + self.rng.normal(0, a1 * abs(rot1) + a2 * trans + 1e-4, n)
        tr = trans + self.rng.normal(0, a3 * trans + a4 * (abs(rot1) + abs(rot2)) + 1e-4, n)
        r2 = rot2 + self.rng.normal(0, a1 * abs(rot2) + a2 * trans + 1e-4, n)
        self.x = self.x + tr * np.cos(self.th + r1)
        self.y = self.y + tr * np.sin(self.th + r1)
        self.th = wrap(self.th + r1 + r2)

    def update(self, beams):
        ll = sm.log_likelihood(self.m, beams.subsample(BEAMS), self.x, self.y, self.th)
        self.logw = self.logw + ll / TEMP    # -inf for particles inside walls
        if not np.isfinite(self.logw).any():
            self.logw = np.zeros(len(self.x))
            return
        self.logw -= self.logw[np.isfinite(self.logw)].max()

    def weights(self):
        w = np.exp(self.logw)
        return w / w.sum()

    def n_eff(self):
        w = self.weights()
        return 1.0 / np.sum(w * w)

    def resample_if_needed(self):
        """Systematic resampling when the effective sample size drops below half."""
        n = len(self.x)
        if self.n_eff() >= n / 2:
            return False
        pos = (self.rng.random() + np.arange(n)) / n
        idx = np.minimum(np.searchsorted(np.cumsum(self.weights()), pos), n - 1)
        self.x, self.y, self.th = self.x[idx], self.y[idx], self.th[idx]
        self.x0, self.y0, self.th0 = self.x0[idx], self.y0[idx], self.th0[idx]
        # random particles help while still deciding. once converged they can grow into a
        # rival cluster in a cluttered stretch; a real loss is handled by lost() instead
        k = 0 if self.converged else int(RANDOM_FRAC_RESAMPLE * n)
        if k:
            j = self.rng.choice(n, k, replace=False)
            self.x[j], self.y[j], self.th[j] = self.random_particles(k)
            self.x0[j] = np.nan
        self.logw = np.zeros(n)
        return True

    # ---------------- estimate ----------------
    def _near(self, pose):
        return ((np.hypot(self.x - pose[0], self.y - pose[1]) < CONV_RADIUS) &
                (np.abs(wrap(self.th - pose[2])) < CONV_ANGLE))

    def estimate(self):
        """
        Pose at the strongest mode, its 3x3 covariance, and the weight near it.

        The mode is the place with the most weight within CONV_RADIUS / ANGLE (a weighted
        mean over all particles lands between candidates, often inside a wall).
        """
        w = self.weights()
        pos = (np.arange(MODE_CANDIDATES) + 0.5) / MODE_CANDIDATES
        cand = np.unique(np.minimum(np.searchsorted(np.cumsum(w), pos), len(w) - 1))
        near = ((np.hypot(self.x[None] - self.x[cand, None], self.y[None] - self.y[cand, None])
                 < CONV_RADIUS) & (np.abs(wrap(self.th[None] - self.th[cand, None])) < CONV_ANGLE))
        b = int(cand[np.argmax(near @ w)])
        sel = self._near((self.x[b], self.y[b], self.th[b]))
        wn = w[sel] / w[sel].sum()
        mx, my = np.sum(wn * self.x[sel]), np.sum(wn * self.y[sel])
        mt = math.atan2(np.sum(wn * np.sin(self.th[sel])), np.sum(wn * np.cos(self.th[sel])))
        d = np.stack([self.x[sel] - mx, self.y[sel] - my, wrap(self.th[sel] - mt)])
        cov = (wn * d) @ d.T
        return (mx, my, mt), cov, float(w[self._near((mx, my, mt))].sum())

    def check(self, beams):
        """Update the converged / lost counters. Returns (pose, cov, frac, score)."""
        pose, cov, frac = self.estimate()
        score = float(sm.score(self.m, beams, *pose)[0])
        if self.converged:
            self.low_count = self.low_count + 1 if score < MIN_SCORE else 0
        else:
            self.stuck_count = self.stuck_count + 1 if score < MIN_SCORE else 0
            good = frac >= CONV_FRAC and score >= MIN_SCORE
            self.conv_count = self.conv_count + 1 if good else 0
            if self.conv_count >= CONV_N and self.travel >= MIN_TRAVEL:
                self.converged = True
                self.low_count = 0
        return pose, cov, frac, score

    def polish(self, beams, pose):
        """Best pose on a fine grid around the estimate; the cloud is shifted to match."""
        half, step, half_t, step_t = POLISH
        d = np.arange(-half, half + 1e-9, step)
        t = np.arange(-half_t, half_t + 1e-9, step_t)
        gx, gy, gt = (v.ravel() for v in np.meshgrid(pose[0] + d, pose[1] + d, pose[2] + t,
                                                     indexing='ij'))
        s = sm.score(self.m, beams, gx, gy, gt)
        k = int(np.argmax(s))
        best = (float(gx[k]), float(gy[k]), float(wrap(gt[k])))
        self.x = self.x + best[0] - pose[0]
        self.y = self.y + best[1] - pose[1]
        self.th = wrap(self.th + best[2] - pose[2])
        return best, float(s[k])

    def commit(self, pose):
        """
        Keep only the converged cluster: resample every particle from it.

        Otherwise a rival candidate that drove along with the same odometry (the two ends of
        the north aisle look alike) can take over when the scan briefly fits worse. Once
        converged, losing the track is handled by lost() and a new search instead.
        """
        w = self.weights() * self._near(pose)
        if w.sum() == 0:
            return
        n = len(self.x)
        pos = (self.rng.random() + np.arange(n)) / n
        idx = np.minimum(np.searchsorted(np.cumsum(w / w.sum()), pos), n - 1)
        self.x, self.y, self.th = self.x[idx], self.y[idx], self.th[idx]
        self.x0, self.y0, self.th0 = self.x0[idx], self.y0[idx], self.th0[idx]
        self.logw = np.zeros(n)

    def start_estimate(self, pose):
        """Weighted mean seed pose of the particles in the cluster at pose (None if random)."""
        w = self.weights() * self._near(pose)
        ok = np.isfinite(self.x0)
        if w.sum() == 0 or w[ok].sum() < 0.5 * w.sum():
            return None
        w = w[ok] / w[ok].sum()
        t = math.atan2(np.sum(w * np.sin(self.th0[ok])), np.sum(w * np.cos(self.th0[ok])))
        return float(np.sum(w * self.x0[ok])), float(np.sum(w * self.y0[ok])), t

    def lost(self):
        return self.converged and self.low_count >= LOST_N

    def stuck(self):
        return not self.converged and self.stuck_count >= STUCK_N
