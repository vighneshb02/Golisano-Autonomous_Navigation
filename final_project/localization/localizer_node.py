"""
Localizer: stop-and-scan views -> start search -> particle filter tracking.

ros2 run final_project localizer --ros-args -p map:=sim -p robot:=sim -p starts:=p1+bonus

Status on /loc/status:
  SPINNING       collecting a view at each stop of the spin (the mission node does the spin)
  GLOBAL_SEARCH  scoring the merged 360 deg scan around the candidate starts
  LOCALIZING     particle filter running, not sure yet
  CONVERGED      sure; /loc/pose is the robot's map pose
  LOST           the scan stopped fitting -> back to SPINNING, this time searching everywhere
With start:=x,y,yaw it skips the search and tracks from that pose (status WAITING, then
CONVERGED). It only needs /scan and /RosAria/odom, so it also runs on a bag replay.
"""
from collections import deque
import csv
import math
import os
import time

from final_project import scan_utils as su
from final_project.geometry import dead_reckon, odom_delta, quat, wrap, yaw_of
from final_project.localization import global_search as gs
from final_project.localization import particle_filter as pfm
from final_project.localization import sensor_model as sm
from final_project.maps import Map
from geometry_msgs.msg import Pose, PoseArray, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

STILL_DIST, STILL_YAW, STILL_TIME = 0.01, math.radians(0.5), 0.3   # standing still
SPIN_VIEWS = 4
SPIN_TIMEOUT = 60.0         # s after the first view: search with what we have
MOVED_DIST = 0.1            # the robot drove off during the spin: search now
UPDATE_DIST, UPDATE_ANGLE = 0.2, math.radians(10)
LOST_CLEARANCE = 0.25       # after getting lost the robot can be anywhere free


class Localizer(Node):

    def __init__(self):
        super().__init__('localizer')
        self.declare_parameter('map', 'sim')          # sim | hd | edited
        self.declare_parameter('robot', 'sim')        # sim | real
        self.declare_parameter('starts', 'p1+bonus')  # candidate starts, '' = whole map
        self.declare_parameter('start', '')           # known start 'x,y,yaw': track only
        self.declare_parameter('log_dir', '')
        self.declare_parameter('seed', -1)
        which = self.get_parameter('map').value
        robot = self.get_parameter('robot').value
        self.lidar_x = su.LIDAR_X[robot]
        self.odom_scale = pfm.ODOM_SCALE[robot]
        self.m = Map(which)
        self.m.range_table()   # build / load now rather than during the first search
        self.lost_mask = ~self.m.occ & (self.m.clearance >= LOST_CLEARANCE)
        seed = self.get_parameter('seed').value
        self.pf = pfm.ParticleFilter(self.m, robot,
                                     np.random.default_rng(None if seed < 0 else seed))
        self.starts = gs.start_poses(self.get_parameter('starts').value)
        start = self.get_parameter('start').value
        self.known_start = tuple(float(v) for v in start.split(',')) if start else None
        self.log_dir = self.get_parameter('log_dir').value
        if self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)

        self.odom = None
        self.odom_hist = deque()     # (time, x, y, yaw) over the last second
        self.still_since = None
        self.views = []              # (beams, odom pose) taken while standing still
        self.view_taken = False
        self.t_first_view = None
        self.pf_odom = None          # odometry pose the particles were last moved to
        self.last_est = None         # (pose, cov, odom) at the last filter update
        self.first_search = True
        self.first_scan = None       # merged 360 deg scan of the first search
        self.n_searches = 0
        self.t0 = time.monotonic()

        self.create_subscription(Odometry, '/RosAria/odom', self.on_odom, 50)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, '/loc/pose', 10)
        self.start_pub = self.create_publisher(PoseWithCovarianceStamped, '/loc/start_pose', 10)
        self.parts_pub = self.create_publisher(PoseArray, '/loc/particles', 2)
        self.status_pub = self.create_publisher(String, '/loc/status', 10)
        self.create_timer(0.5, self.publish_status)
        self.set_status('WAITING' if self.known_start else 'SPINNING')
        self.get_logger().info(f'map={which} robot={robot} starts={len(self.starts)} '
                               f'known_start={self.known_start}')

    # ---------------- status / logging ----------------
    def set_status(self, s):
        self.status = s
        self.publish_status()
        self.log('status')

    def publish_status(self):
        self.status_pub.publish(String(data=self.status))

    def log(self, kind, **kw):
        if not self.log_dir:
            return
        path = os.path.join(self.log_dir, 'localizer_log.csv')
        fields = ['t', 'kind', 'status', 'x', 'y', 'yaw', 'frac', 'score', 'n_eff',
                  'odom_x', 'odom_y', 'odom_yaw']
        row = {'t': f'{time.monotonic() - self.t0:.2f}', 'kind': kind, 'status': self.status}
        row.update(kw)
        new = not os.path.exists(path)
        with open(path, 'a', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, '') for k in fields})

    # ---------------- callbacks ----------------
    def on_odom(self, msg):
        p = msg.pose.pose
        self.odom = (p.position.x, p.position.y, yaw_of(p.orientation))
        now = time.monotonic()
        self.odom_hist.append((now,) + self.odom)
        while now - self.odom_hist[0][0] > 1.0:
            self.odom_hist.popleft()
        recent = [e for e in self.odom_hist if now - e[0] <= STILL_TIME]
        covered = now - self.odom_hist[0][0] >= STILL_TIME * 0.9
        still = covered and all(
            math.hypot(e[1] - self.odom[0], e[2] - self.odom[1]) < STILL_DIST and
            abs(wrap(e[3] - self.odom[2])) < STILL_YAW for e in recent)
        if still and self.still_since is None:
            self.still_since = now - STILL_TIME
        elif not still:
            self.still_since = None
            self.view_taken = False

    def on_scan(self, msg):
        if self.odom is None:
            return
        if self.status == 'WAITING':
            self.start_tracking()
        elif self.status == 'SPINNING':
            self.collect_view(msg)
        elif self.status in ('LOCALIZING', 'CONVERGED'):
            self.filter_step(msg)

    # ---------------- spin -> search ----------------
    def collect_view(self, msg):
        if self.views:
            o0 = self.views[0][1]
            moved = math.hypot(self.odom[0] - o0[0], self.odom[1] - o0[1]) > MOVED_DIST
            if moved or time.monotonic() - self.t_first_view > SPIN_TIMEOUT:
                self.get_logger().info(f'spin ended early ({len(self.views)} views)')
                self.search()
                return
        if (self.still_since is None or self.view_taken or
                time.monotonic() - self.still_since < STILL_TIME):
            return
        self.views.append((su.from_scan(msg, self.lidar_x), self.odom))
        self.view_taken = True
        if self.t_first_view is None:
            self.t_first_view = time.monotonic()
        if len(self.views) >= SPIN_VIEWS:
            self.search()

    def search(self):
        self.set_status('GLOBAL_SEARCH')
        o0 = self.views[0][1]
        turns = su.align([(b, float(wrap(o[2] - o0[2]))) for b, o in self.views])
        scan = su.merge([(b, t) for (b, _), t in zip(self.views, turns)])
        self.n_searches += 1
        if self.first_search:
            self.first_scan = scan
        t0 = time.monotonic()
        cands = None
        if self.starts and self.first_search:
            cands = gs.search_starts(self.m, scan, self.starts)
            self.get_logger().info('start windows: ' + ', '.join(
                f'({c[0]:.2f}, {c[1]:.2f}) {c[3]:.3f}' for c in cands))
            if cands[0, 3] < pfm.MIN_SCORE:    # the scan fits none of the starts
                self.get_logger().warn('no start fits, searching the whole map')
                cands = None
        if cands is None:
            mask = self.m.valid_start if self.first_search else self.lost_mask
            cands = gs.search_map(self.m, scan, mask)
        kept = self.pf.seed(cands)
        self.get_logger().info(f'search: {len(cands)} candidates, {len(kept)} seeded, '
                               f'{time.monotonic() - t0:.1f} s')
        self.save_candidates(cands, len(kept))
        # particles are poses at the first view; the robot has since turned in place to the
        # last view. use the scan matched turn (odometry drifts in a spin)
        self.pf.th = wrap(self.pf.th + turns[-1])
        self.pf_odom = self.views[-1][1]
        self.predict_to(self.odom)
        self.views, self.t_first_view, self.last_est = [], None, None
        self.first_search = False
        self.set_status('LOCALIZING')
        self.publish_particles()

    def save_candidates(self, cands, n_kept):
        if not self.log_dir:
            return
        with open(os.path.join(self.log_dir, 'search.csv'), 'a', newline='') as fh:
            w = csv.writer(fh)
            if fh.tell() == 0:
                w.writerow(['search', 'rank', 'x', 'y', 'yaw', 'score', 'seeded'])
            for k, c in enumerate(cands):
                w.writerow([self.n_searches, k + 1, f'{c[0]:.3f}', f'{c[1]:.3f}',
                            f'{c[2]:.4f}', f'{c[3]:.4f}', int(k < n_kept)])

    def start_tracking(self):
        x, y, yaw = self.known_start
        self.pf.seed(np.array([[x, y, yaw, 1.0]]), random_frac=0.0)
        self.pf.converged = True
        self.pf_odom = self.odom
        self.last_est = ((x, y, yaw), np.zeros((3, 3)), self.odom)
        self.first_search = False
        self.set_status('CONVERGED')

    # ---------------- tracking ----------------
    def predict_to(self, odom):
        rot1, trans, rot2 = odom_delta(self.pf_odom, odom)
        ds, dr = self.odom_scale
        self.pf.predict(rot1 * dr, trans * ds, rot2 * dr)
        self.pf_odom = odom

    def filter_step(self, msg):
        dx, dy = self.odom[0] - self.pf_odom[0], self.odom[1] - self.pf_odom[1]
        if (math.hypot(dx, dy) < UPDATE_DIST and
                abs(wrap(self.odom[2] - self.pf_odom[2])) < UPDATE_ANGLE):
            # between updates keep /loc/pose current with odometry
            if self.last_est is not None:
                pose, cov, odom0 = self.last_est
                self.publish_pose(dead_reckon(pose, odom0, self.odom, self.odom_scale), cov,
                                  msg.header.stamp)
            return
        odom = self.odom
        beams = su.from_scan(msg, self.lidar_x)
        self.predict_to(odom)
        self.pf.update(beams)
        pose, cov, frac, score = self.pf.check(beams)   # before resampling flattens weights
        just_converged = self.pf.converged and self.status != 'CONVERGED'
        if just_converged:
            pose, score = self.pf.polish(beams, pose)
        n_eff = self.pf.n_eff()
        self.pf.resample_if_needed()
        self.log('update', x=f'{pose[0]:.3f}', y=f'{pose[1]:.3f}', yaw=f'{pose[2]:.4f}',
                 frac=f'{frac:.3f}', score=f'{score:.3f}', n_eff=f'{n_eff:.0f}',
                 odom_x=f'{odom[0]:.3f}', odom_y=f'{odom[1]:.3f}', odom_yaw=f'{odom[2]:.4f}')
        self.publish_pose(pose, cov, msg.header.stamp)
        self.last_est = (pose, cov, odom)
        self.publish_particles()
        if self.pf.lost() or self.pf.stuck():
            self.get_logger().warn('the scan stopped fitting: lost, spinning and searching again')
            self.set_status('LOST')
            self.set_status('SPINNING')
        elif just_converged:
            self.get_logger().info(f'converged at ({pose[0]:.2f}, {pose[1]:.2f}, '
                                   f'{math.degrees(pose[2]):.1f} deg), score {score:.3f}')
            self.report_start(pose)
            self.pf.commit(pose)
            self.set_status('CONVERGED')

    def report_start(self, pose):
        """
        Publish where the robot started.

        That is the seed pose of the converged cluster, refined with the first 360 deg scan.
        Only meaningful after the first search.
        """
        if self.n_searches != 1:
            return
        start = self.pf.start_estimate(pose)
        if start is None:
            return
        d = np.arange(-0.3, 0.301, 0.02)
        t = np.radians(np.arange(-5, 5.01, 0.5))
        gx, gy, gt = (v.ravel() for v in np.meshgrid(start[0] + d, start[1] + d, start[2] + t,
                                                     indexing='ij'))
        s = sm.score(self.m, self.first_scan, gx, gy, gt)
        k = int(np.argmax(s))
        start = (float(gx[k]), float(gy[k]), float(wrap(gt[k])))
        self.get_logger().info(f'started at ({start[0]:.2f}, {start[1]:.2f}, '
                               f'{math.degrees(start[2]):.1f} deg)')
        self.log('start', x=f'{start[0]:.3f}', y=f'{start[1]:.3f}', yaw=f'{start[2]:.4f}',
                 score=f'{s[k]:.3f}')
        self.publish_pose(start, np.zeros((3, 3)), self.get_clock().now().to_msg(),
                          self.start_pub)

    # ---------------- output ----------------
    def publish_pose(self, pose, cov, stamp, pub=None):
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = stamp
        p = msg.pose.pose
        p.position.x, p.position.y = float(pose[0]), float(pose[1])
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = quat(pose[2])
        c = np.zeros((6, 6))
        c[np.ix_([0, 1, 5], [0, 1, 5])] = cov
        msg.pose.covariance = [float(v) for v in c.ravel()]
        (pub or self.pose_pub).publish(msg)

    def publish_particles(self, n=500):
        msg = PoseArray()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        for i in np.linspace(0, len(self.pf) - 1, min(n, len(self.pf))).astype(int):
            p = Pose()
            p.position.x, p.position.y = float(self.pf.x[i]), float(self.pf.y[i])
            p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = \
                quat(self.pf.th[i])
            msg.poses.append(p)
        self.parts_pub.publish(msg)


def main():
    rclpy.init()
    node = Localizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
