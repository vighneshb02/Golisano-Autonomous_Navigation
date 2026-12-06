"""
Mission: localize, then visit the goals in order, without hitting anything.

ros2 run final_project mission --ros-args -p map:=sim -p robot:=sim -p goals:=<file>
(run next to the localizer; see launch/project.launch.py)

States (published on /mission/state):
  START     wait for the localizer
  SPIN      stop-and-scan spin: hold still, turn 90 deg, four times
  WAIT      the localizer is searching
  EXPLORE   drive towards open space until the localizer converges. The map can't be used
            yet, so the obstacles are the lidar only and everything is in the odometry frame
  NAVIGATE  A* to the next goal on the map, followed with log-MPPI (map + lidar obstacles)
            using the localizer's pose. Waits whenever the localizer isn't converged
  OBSERVE   no progress for STUCK_TIME while navigating: stop and watch the lidar for a few
            seconds. Obstacles that stay put (and aren't on the map) next to the path ahead are
            static: they get marked in the planner and it plans around them (until this goal is
            reached, then it looks again). If whatever was in the way moved (a person, another
            robot), just try the same way again
  BACKUP    reverse a little, then re-plan / pick a new direction
  DONE      every goal reached (or, with no goals, localized)
  FAILED    explored too long without converging, or no path to a goal
If the localizer gets lost it goes back to SPINNING and so does the mission.
With odom_start:=x,y,yaw there is no localizer: the pose is that start plus odometry.
"""
import csv
import math
import os
import time

from final_project import scan_utils as su
from final_project.geometry import dead_reckon, wrap, yaw_of
from final_project.localization.particle_filter import ODOM_SCALE
from final_project.navigation import mppi
from final_project.navigation.astar import path_length, Planner
from final_project.navigation.costmap import NavMap
from final_project.navigation.explore import pick_direction
from final_project.navigation.goals import load_goals
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Odometry, Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

SPIN_STOPS, HOLD_TIME, SPIN_SPEED = 4, 1.0, 0.4
LEG = 1.0                  # m driven before picking a new open direction
LEG_PATH = 3.0             # m, straight path towards the open direction
EXPLORE_LIMIT = (25.0, 300.0)   # m, s
GOAL_TOL = 0.25            # m
OFF_PATH = 1.5             # m from the path -> re-plan
STUCK_TIME, STUCK_DIST, STUCK_TURN = 10.0, 0.15, math.radians(45)
BACKUP_SPEED, BACKUP_TIME = -0.1, 2.5
# MPPI dithers on a ~180 deg turn (left and right look equally good), so when the path
# starts behind the robot it turns in place first
ALIGN_START, ALIGN_DONE = math.radians(60), math.radians(30)
OBSERVE_TIME = 3.0         # s watching a blocker before deciding whether it is static
STATIC_FRAC = 0.8          # a cell seen this often while watching is a static obstacle
BLOCK_CELL = 0.1           # m
MAP_SLACK = 0.3            # m, closer than this to a mapped wall is that wall (the map is off a bit)
PATH_AHEAD, PATH_NEAR = 4.0, 0.6   # m of path checked, how close a blocker has to be to it


class Mission(Node):

    def __init__(self):
        super().__init__('mission')
        self.declare_parameter('map', 'sim')
        self.declare_parameter('robot', 'sim')
        self.declare_parameter('goals', '')        # goal file, or 'x,y;x,y'
        self.declare_parameter('v_max', mppi.V_MAX)
        self.declare_parameter('odom_start', '')   # 'x,y,yaw': no localizer, odometry only
        self.declare_parameter('log_dir', '')
        robot = self.get_parameter('robot').value
        self.lidar_x = su.LIDAR_X[robot]
        self.odom_scale = ODOM_SCALE[robot]
        self.nav = NavMap(self.get_parameter('map').value)
        self.planner = Planner(self.nav)
        v_max = float(self.get_parameter('v_max').value)
        self.explore_ctrl = mppi.MPPI(None, v_max=v_max)
        self.nav_ctrl = mppi.MPPI(self.nav, v_max=v_max)
        self.goals = load_goals(self.get_parameter('goals').value)
        self.goal_k = 0
        odom_start = self.get_parameter('odom_start').value
        self.odom_start = tuple(float(v) for v in odom_start.split(',')) if odom_start else None
        self.log_dir = self.get_parameter('log_dir').value

        self.odom = self.odom0 = self.last_odom = None
        self.scan = None
        self.pose = None
        self.loc_status = ''
        self.state = 'START'
        self.t_state = time.monotonic()
        self.stops, self.target_yaw = 0, None
        self.leg_start = None
        self.path = None
        self.explore_dist, self.t_explore = 0.0, None
        self.progress = []
        self.after_backup = None
        self.aligning = False
        self.seen, self.n_seen = {}, 0    # cell -> scans it was hit in, while observing
        self.blocked = False
        self.rows = []
        self.saved = 0

        self.cmd_pub = self.create_publisher(Twist, '/RosAria/cmd_vel', 10)
        self.state_pub = self.create_publisher(String, '/mission/state', 10)
        self.path_pub = self.create_publisher(Path, '/mission/path', 1)
        self.create_subscription(Odometry, '/RosAria/odom', self.on_odom, 50)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped, '/loc/pose', self.on_pose, 10)
        self.create_subscription(String, '/loc/status', self.on_status, 10)
        self.create_timer(mppi.DT, self.tick)
        self.get_logger().info(f'map={self.nav.which} robot={robot} goals={self.goals}')

    # ---------------- inputs ----------------
    def on_odom(self, msg):
        p = msg.pose.pose
        self.odom = (p.position.x, p.position.y, yaw_of(p.orientation))
        if self.odom0 is None:
            self.odom0 = self.odom
        if self.odom_start is not None:
            self.pose = dead_reckon(self.odom_start, self.odom0, self.odom, self.odom_scale)
            self.loc_status = 'CONVERGED'
        if self.last_odom is not None and self.state == 'EXPLORE':
            self.explore_dist += math.hypot(self.odom[0] - self.last_odom[0],
                                            self.odom[1] - self.last_odom[1])
        self.last_odom = self.odom

    def on_scan(self, msg):
        self.scan = msg

    def on_pose(self, msg):
        if self.odom_start is None:
            p = msg.pose.pose
            self.pose = (p.position.x, p.position.y, yaw_of(p.orientation))

    def on_status(self, msg):
        if self.odom_start is None:
            self.loc_status = msg.data

    # ---------------- helpers ----------------
    def set_state(self, s):
        if s != self.state:
            self.get_logger().info(f'{self.state} -> {s}')
        self.state = s
        self.t_state = time.monotonic()
        self.progress = []

    def send(self, v=0.0, w=0.0):
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        self.cmd_pub.publish(t)

    def lidar_points(self, pose):
        """Lidar end points within LIDAR_RANGE, moved into the frame of pose."""
        b = su.from_scan(self.scan, self.lidar_x)
        keep = np.hypot(b.ex, b.ey) < mppi.LIDAR_RANGE
        c, s = math.cos(pose[2]), math.sin(pose[2])
        ex, ey = b.ex[keep], b.ey[keep]
        return np.stack([pose[0] + c * ex - s * ey, pose[1] + s * ex + c * ey], axis=1)

    def stuck(self):
        """Hardly moved or turned over the last STUCK_TIME s."""
        now = time.monotonic()
        self.progress.append((now, *self.odom))
        while now - self.progress[0][0] > STUCK_TIME:
            self.progress.pop(0)
        old = self.progress[0]
        turned = max(abs(float(wrap(p[3] - old[3]))) for p in self.progress)
        moved = math.hypot(self.odom[0] - old[1], self.odom[1] - old[2])
        return now - old[0] >= 0.95 * STUCK_TIME and moved < STUCK_DIST and turned < STUCK_TURN

    def drive(self, ctrl, pose):
        (v, w), info = ctrl.step(pose)
        self.send(v, w)
        self.rows.append([f'{time.monotonic():.2f}', self.state, f'{pose[0]:.3f}',
                          f'{pose[1]:.3f}', f'{pose[2]:.4f}', f'{v:.3f}', f'{w:.3f}',
                          f'{info["clear"]:.3f}'])

    def publish_path(self):
        msg = Path()
        msg.header.frame_id = 'map'
        for x, y in self.path:
            ps = PoseStamped()
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            msg.poses.append(ps)
        self.path_pub.publish(msg)

    # ---------------- state machine ----------------
    def tick(self):
        if self.odom is None or self.scan is None:
            self.send()
            return
        self.state_pub.publish(String(data=self.state))
        if self.loc_status == 'SPINNING' and self.state not in ('START', 'SPIN'):
            self.stops, self.target_yaw = 0, None    # the localizer got lost: spin again
            self.set_state('SPIN')
        getattr(self, 'do_' + self.state.lower())()

    def do_start(self):
        self.send()
        if self.loc_status == 'SPINNING':
            self.set_state('SPIN')
        elif self.loc_status == 'CONVERGED':     # known start
            self.set_state('NAVIGATE')

    def do_spin(self):
        if self.target_yaw is None:
            self.send()
            if time.monotonic() - self.t_state >= HOLD_TIME:
                self.stops += 1
                if self.stops >= SPIN_STOPS:
                    self.set_state('WAIT')
                else:
                    self.target_yaw = float(wrap(self.odom[2] + math.pi / 2))
            return
        err = float(wrap(self.target_yaw - self.odom[2]))
        if abs(err) < math.radians(2):
            self.send()
            self.target_yaw = None
            self.t_state = time.monotonic()
        else:
            self.send(0.0, max(-SPIN_SPEED, min(SPIN_SPEED, 1.5 * err)))

    def do_wait(self):
        self.send()
        if self.loc_status == 'CONVERGED':
            self.set_state('NAVIGATE')
        elif self.loc_status == 'LOCALIZING':
            if self.t_explore is None:
                self.t_explore = time.monotonic()
            self.leg_start = None
            self.set_state('EXPLORE')

    def do_explore(self):
        if self.loc_status == 'CONVERGED':
            self.set_state('NAVIGATE')
            return
        if (self.explore_dist >= EXPLORE_LIMIT[0] or
                time.monotonic() - self.t_explore >= EXPLORE_LIMIT[1]):
            self.get_logger().warn('explored too long without converging')
            self.finish('FAILED')
            return
        if self.stuck():
            self.after_backup = 'EXPLORE'
            self.set_state('BACKUP')
            return
        if self.leg_start is None or math.hypot(self.odom[0] - self.leg_start[0],
                                                self.odom[1] - self.leg_start[1]) >= LEG:
            rel, _ = pick_direction(*su.scan_angles(self.scan))
            h = self.odom[2] + rel
            d = np.arange(0.0, LEG_PATH + 1e-9, 0.1)
            path = np.stack([self.odom[0] + d * math.cos(h), self.odom[1] + d * math.sin(h)], 1)
            self.explore_ctrl.set_path(path, keep_plan=self.leg_start is not None)
            self.leg_start = self.odom[:2]
        self.explore_ctrl.set_lidar(self.lidar_points(self.odom))
        self.drive(self.explore_ctrl, np.array(self.odom))

    def do_navigate(self):
        if self.loc_status != 'CONVERGED' or self.pose is None:
            self.send()
            return
        if self.goal_k >= len(self.goals):
            self.finish('DONE')     # localized (and every goal visited)
            return
        pose, goal = self.pose, self.goals[self.goal_k]
        if math.hypot(goal[0] - pose[0], goal[1] - pose[1]) < GOAL_TOL:
            self.get_logger().info(f'goal {self.goal_k + 1}/{len(self.goals)} {goal} reached')
            self.goal_k += 1
            self.path = None
            self.forget_blocks()
            return
        if self.stuck():
            self.seen, self.n_seen = {}, 0
            self.set_state('OBSERVE')
            return
        if self.path is None or np.hypot(*(self.path - pose[:2]).T).min() > OFF_PATH:
            self.path = self.planner.plan(pose[:2], goal)
            if self.path is None:
                self.get_logger().warn(f'no path to goal {goal}')
                self.finish('FAILED')
                return
            self.nav_ctrl.set_path(self.path)
            self.publish_path()
            self.progress = []   # planning time is not being stuck
            self.get_logger().info(f'path to goal {self.goal_k + 1}: '
                                   f'{path_length(self.path):.1f} m')
        i = int(np.argmin(np.hypot(*(self.path - pose[:2]).T)))
        ahead = self.path[min(i + 10, len(self.path) - 1)]    # ~1 m along the path
        err = float(wrap(math.atan2(ahead[1] - pose[1], ahead[0] - pose[0]) - pose[2]))
        if abs(err) > ALIGN_START or (self.aligning and abs(err) > ALIGN_DONE):
            self.aligning = True
            self.send(0.0, math.copysign(SPIN_SPEED, err))
            return
        self.aligning = False
        self.nav_ctrl.set_lidar(self.lidar_points(pose))
        self.drive(self.nav_ctrl, np.array(pose))

    def do_observe(self):
        """Stand still and count, per cell, in how many scans something was there."""
        self.send()
        pose = self.pose
        cells = {(int(x // BLOCK_CELL), int(y // BLOCK_CELL)) for x, y in self.lidar_points(pose)}
        for c in cells:
            self.seen[c] = self.seen.get(c, 0) + 1
        self.n_seen += 1
        if time.monotonic() - self.t_state < OBSERVE_TIME:
            return
        static = np.array([((cx + 0.5) * BLOCK_CELL, (cy + 0.5) * BLOCK_CELL)
                           for (cx, cy), k in self.seen.items() if k >= STATIC_FRAC * self.n_seen])
        if len(static):
            # only what isn't on the map already
            static = static[self.nav.clearance(static[:, 0], static[:, 1]) > MAP_SLACK]
        ahead = self.path_ahead()
        if len(static) and len(ahead):
            dx = static[:, None, 0] - ahead[None, :, 0]
            d = np.hypot(dx, static[:, None, 1] - ahead[None, :, 1])
            static = static[d.min(axis=1) < PATH_NEAR]
        if len(static):
            self.planner.block(static)
            self.blocked = True
            cx, cy = static.mean(axis=0)
            self.get_logger().info(f'static obstacle near ({cx:.1f}, {cy:.1f}) blocks the path, '
                                   'planning around it')
        else:
            self.get_logger().info('whatever was in the way moved, trying again')
        self.path = None
        self.after_backup = 'NAVIGATE'
        self.set_state('BACKUP')

    def path_ahead(self):
        if self.path is None:
            return np.zeros((0, 2))
        i = self.nav_ctrl.i_near
        return self.path[i:i + int(PATH_AHEAD / 0.1)]

    def forget_blocks(self):
        if self.blocked:
            self.planner.clear_blocks()
            self.blocked = False

    def do_backup(self):
        if time.monotonic() - self.t_state < BACKUP_TIME:
            self.send(BACKUP_SPEED, 0.0)
            return
        self.send()
        self.leg_start = None
        self.path = None
        self.set_state(self.after_backup)

    def do_done(self):
        self.send()

    def do_failed(self):
        self.send()

    def finish(self, state):
        self.send()
        self.set_state(state)
        self.save_log()

    def save_log(self):
        # written once, through a temporary file: the node can be killed while shutting down
        if not self.log_dir or not self.rows or self.saved == len(self.rows):
            return
        os.makedirs(self.log_dir, exist_ok=True)
        path = os.path.join(self.log_dir, 'mission_log.csv')
        with open(path + '.tmp', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t', 'state', 'x', 'y', 'yaw', 'v', 'w', 'clearance'])
            w.writerows(self.rows)
        os.replace(path + '.tmp', path)
        self.saved = len(self.rows)


def main():
    rclpy.init()
    node = Mission()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save_log()
        try:
            node.send()
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()
