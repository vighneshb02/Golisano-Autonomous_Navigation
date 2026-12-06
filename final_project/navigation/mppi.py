"""
log-MPPI path follower for a differential drive robot (numpy, CPU).

Each cycle: sample K control sequences around the current plan, roll each out with the
unicycle model, score it (path distance, progress, obstacles, smoothness), and move the plan
towards the cheap ones with weights exp(-cost / lambda).

log-MPPI (Mohamed, Yin and Liu, RA-L 2022) draws the noise as a normal times a log-normal
instead of a plain normal. The heavier tails let a few samples reach much further (a sharp
turn around an obstacle) without making all of them noisy, so fewer samples are needed.
The paper's version runs on a GPU with a 3D costmap; the robot here is planar and 1000
rollouts of 30 steps take a few milliseconds in numpy.
"""
import math

from final_project.navigation.costmap import LETHAL, NavMap
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree

DT = 0.1                  # s per step
HORIZON = 30              # steps (3 s)
SAMPLES = 1000
V_MAX, V_MIN = 0.3, -0.1  # m/s, a little reverse to get out of tight spots
W_MAX = 1.0               # rad/s
SIGMA = np.array([0.12, 0.4])   # normal part of the noise (v, w)
LOGN_SIGMA = 0.5          # log-normal part, exp(N(0, LOGN_SIGMA^2))
TARGET_NEFF = 100         # lambda is picked each cycle so ~this many samples count
LAMBDAS = np.geomspace(0.01, 1000.0, 40)
SMOOTH_WINDOW = 9         # Savitzky-Golay window over the plan
LOOKAHEAD = 6.0           # m of path considered
LIDAR_RANGE = 4.0         # m, lidar points used as obstacles
LIDAR_REACH = 2.0         # m, lidar points further than this from a state don't count

W_PATH = 4.0              # per m^2 off the path, per step
W_OBST = 3.0              # times the obstacle cost (0..1), per step
W_COLLIDE = 1000.0        # per step closer than LETHAL to anything
W_PROGRESS = 40.0         # per m of path covered by the end of the rollout
W_GOAL = 10.0             # per m from the goal at the end, once the goal is within reach
W_SMOOTH = 0.5            # per (change in v, w)^2 between steps


def rollout(state, u):
    """Unicycle model: state (3,), controls (K, T, 2) -> states (K, T, 3)."""
    k, t, _ = u.shape
    x, y, th = (np.full(k, v) for v in state)
    out = np.empty((k, t, 3))
    for i in range(t):
        v, w = u[:, i, 0], u[:, i, 1]
        x = x + v * np.cos(th) * DT
        y = y + v * np.sin(th) * DT
        th = th + w * DT
        out[:, i, 0], out[:, i, 1], out[:, i, 2] = x, y, th
    return out


class MPPI:

    def __init__(self, nav=None, v_max=V_MAX, samples=SAMPLES, rng=None):
        """nav: a NavMap for map obstacles, or None to use the lidar only."""
        self.nav = nav
        self.v_max = v_max
        self.k = samples
        self.rng = rng or np.random.default_rng()
        self.u = np.zeros((HORIZON, 2))   # the plan, shifted and reused every cycle
        self.last = np.zeros(2)           # command sent last cycle
        self.path = None
        self.lidar = None

    def set_path(self, path, keep_plan=False):
        """Path to follow, (n, 2). keep_plan avoids a jerk when swapping paths on the move."""
        self.path = np.asarray(path, float)
        self.s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(self.path, axis=0).T))])
        self.i_near = 0
        if not keep_plan:
            self.u[:] = 0.0
            self.last[:] = 0.0

    def set_lidar(self, pts):
        """Lidar end points (n, 2) in the same frame as the path, or None."""
        self.lidar = cKDTree(pts) if pts is not None and len(pts) else None

    def clearance(self, xs, ys):
        c = self.nav.clearance(xs, ys) if self.nav is not None else np.full(np.shape(xs), np.inf)
        if self.lidar is not None:
            d, _ = self.lidar.query(np.stack([xs, ys], axis=-1), distance_upper_bound=LIDAR_REACH)
            c = np.minimum(c, d)
        return c

    def step(self, state):
        """One control cycle. Returns ((v, w), info)."""
        state = np.asarray(state, float)
        # progress along the path, searched forward only (a path can pass itself)
        j = self.i_near
        win = self.path[j:j + 200]
        j += int(np.argmin(np.hypot(win[:, 0] - state[0], win[:, 1] - state[1])))
        self.i_near = j
        s0 = self.s[j]
        idx = np.flatnonzero((self.s >= s0) & (self.s <= s0 + LOOKAHEAD))
        tree = cKDTree(self.path[idx])
        goal = self.path[-1]
        to_goal = math.hypot(goal[0] - state[0], goal[1] - state[1])
        v_cap = min(self.v_max, 0.15 + 0.5 * to_goal)    # slow down near the goal

        noise = self.rng.normal(0.0, 1.0, (self.k, HORIZON, 2)) * SIGMA
        noise *= np.exp(self.rng.normal(0.0, LOGN_SIGMA, (self.k, HORIZON, 2)))
        u = self.u[None] + noise
        u[..., 0] = np.clip(u[..., 0], V_MIN, v_cap)
        u[..., 1] = np.clip(u[..., 1], -W_MAX, W_MAX)
        eps = u - self.u[None]
        xs = rollout(state, u)

        pts = xs[..., :2].reshape(-1, 2)
        d_path, near = tree.query(pts)
        d_path = d_path.reshape(self.k, HORIZON)
        clear = self.clearance(pts[:, 0], pts[:, 1]).reshape(self.k, HORIZON)
        # once a rollout hits something the rest of it counts as hitting too
        collide = np.maximum.accumulate(clear < LETHAL, axis=1)
        cost = (W_PATH * d_path ** 2 + W_OBST * NavMap.cost(np.maximum(clear, LETHAL)) +
                W_COLLIDE * collide).sum(axis=1)
        cost -= W_PROGRESS * (self.s[idx[near.reshape(self.k, HORIZON)[:, -1]]] - s0)
        if self.s[-1] - s0 < LOOKAHEAD:
            cost += W_GOAL * np.hypot(xs[:, -1, 0] - goal[0], xs[:, -1, 1] - goal[1])
        du = np.diff(u, axis=1, prepend=np.broadcast_to(self.last, (self.k, 1, 2)))
        cost += W_SMOOTH * (du ** 2).sum(axis=(1, 2))

        # weights at the temperature that gives ~TARGET_NEFF effective samples
        c = cost - cost.min()
        ws = np.exp(-c[None] / LAMBDAS[:, None])
        ws /= ws.sum(axis=1, keepdims=True)
        w = ws[int(np.argmin(np.abs(1.0 / (ws ** 2).sum(axis=1) - TARGET_NEFF)))]
        self.u = savgol_filter(self.u + np.einsum('k,ktc->tc', w, eps), SMOOTH_WINDOW, 2, axis=0)
        self.u[:, 0] = np.clip(self.u[:, 0], V_MIN, v_cap)
        self.u[:, 1] = np.clip(self.u[:, 1], -W_MAX, W_MAX)
        cmd = self.u[0].copy()
        self.last = cmd
        self.u = np.roll(self.u, -1, axis=0)
        self.u[-1] = self.u[-2]
        info = {'to_goal': to_goal, 'clear': float(self.clearance(state[:1], state[1:2])[0]),
                'collide_frac': float(collide[:, -1].mean())}
        return cmd, info
