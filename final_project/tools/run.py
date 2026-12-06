"""
One recorded experiment: localize (and visit goals), then compare with the truth.

Simulation (start the simulator first with sim.launch.py):
  ros2 run final_project run --robot sim --start 1 --goals path1_start1_to_2_4.txt
  ros2 run final_project run --robot sim --start 3                   (localize only)
Real robot (rit.launch.py running):
  ros2 run final_project run --robot real --start 1 --goals path1_start1_to_2_4.txt
  ros2 run final_project run --robot real                            (click the start)

  --known-start         tell the robot its start pose (no search, the localizer only tracks)
  --known-start --odom-only   no localizer at all, odometry from the start pose
  --starts p1+bonus | p1 | all    candidate starts for the search (all = whole map)

The truth: in simulation the true start and end come from gazebo; on the robot it's the
start you give or click, and you click where it stopped at the end. Each run gets a folder
(logs, picture, optional bag) and a line in results.csv. Ctrl-C stops the robot.
"""
import argparse
import csv
from datetime import datetime
import math
import os
import re
import signal
import subprocess
import time

from final_project.geometry import ang_diff, yaw_of
from final_project.localization.global_search import STARTS
from final_project.maps import Map
from final_project.navigation.goals import goal_file, load_goals
from final_project.tools import map_picker as mp
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

OUT = os.path.expanduser('~/ros2_ws/final_project_results/runs')
BAG_TOPICS = ['/scan', '/RosAria/odom', '/loc/pose', '/loc/start_pose', '/loc/status',
              '/mission/state', '/mission/path']
FIELDS = ['time', 'label', 'robot', 'map', 'mode', 'starts', 'n_goals', 'result', 'time_s',
          'dist_m', 'localized_s', 'truth_rank', 'start_x', 'start_y', 'start_yaw',
          'start_err_m', 'start_err_deg', 'goals_reached', 'end_x', 'end_y', 'end_est_err_m',
          'goal_err_m', 'notes']


class Monitor:
    """Watches the run from the outside: states, poses, distance driven."""

    def __init__(self, node):
        self.loc = self.mission = ''
        self.pose = self.start = None
        self.t_localized = None
        self.dist, self.last = 0.0, None
        self.got_scan = self.got_odom = False
        self.cmd = node.create_publisher(Twist, '/RosAria/cmd_vel', 10)
        node.create_subscription(String, '/loc/status', self.on_loc, 10)
        node.create_subscription(String, '/mission/state', self.on_mission, 10)
        node.create_subscription(PoseWithCovarianceStamped, '/loc/pose', self.on_pose, 10)
        node.create_subscription(PoseWithCovarianceStamped, '/loc/start_pose', self.on_start, 10)
        node.create_subscription(Odometry, '/RosAria/odom', self.on_odom, 50)
        node.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)

    @staticmethod
    def show(who, what):
        print(f'  [{time.strftime("%H:%M:%S")}] {who}: {what}', flush=True)

    def on_loc(self, msg):
        if msg.data != self.loc:
            self.show('localizer', msg.data)
            if msg.data == 'CONVERGED' and self.t_localized is None:
                self.t_localized = time.monotonic()
        self.loc = msg.data

    def on_mission(self, msg):
        if msg.data != self.mission:
            self.show('mission', msg.data)
        self.mission = msg.data

    @staticmethod
    def pose_of(msg):
        p = msg.pose.pose
        return p.position.x, p.position.y, yaw_of(p.orientation)

    def on_pose(self, msg):
        self.pose = self.pose_of(msg)

    def on_start(self, msg):
        self.start = self.pose_of(msg)

    def on_odom(self, msg):
        self.got_odom = True
        p = msg.pose.pose.position
        if self.last is not None:
            self.dist += math.hypot(p.x - self.last[0], p.y - self.last[1])
        self.last = (p.x, p.y)

    def on_scan(self, msg):
        self.got_scan = True

    def stop_robot(self):
        for _ in range(10):
            self.cmd.publish(Twist())
            time.sleep(0.05)


def start_proc(cmd, log):
    return subprocess.Popen(cmd, stdout=open(log, 'w'), stderr=subprocess.STDOUT,
                            start_new_session=True)


def stop_proc(proc, grace=8.0):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(grace)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def gazebo_pose():
    out = subprocess.run(['gz', 'model', '-m', 'pioneer', '-p'], capture_output=True,
                         text=True, timeout=20).stdout
    rows = re.findall(r'\[([-\d.e+ ]+)\]', out)
    xyz, rpy = [float(v) for v in rows[-2].split()], [float(v) for v in rows[-1].split()]
    return xyz[0], xyz[1], rpy[2]


def truth_rank(run_dir, truth):
    """Rank of the true start among the first search's candidates."""
    path = os.path.join(run_dir, 'search.csv')
    if not os.path.exists(path):
        return ''
    for r in csv.DictReader(open(path)):
        if r['search'] != '1':
            break
        if (math.hypot(float(r['x']) - truth[0], float(r['y']) - truth[1]) < 1.0 and
                math.degrees(ang_diff(float(r['yaw']), truth[2])) < 20):
            return int(r['rank'])
    return 'missed'


def goals_reached(run_dir):
    path = os.path.join(run_dir, 'run.log')
    if not os.path.exists(path):
        return 0
    return len(re.findall(r'goal \d+/\d+ .* reached', open(path).read()))


def picture(m, run_dir, items):
    """Draw the map around the run with the poses and the path driven after localizing."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.imshow(m.img, cmap='gray', extent=(0, m.w * m.res, 0, m.h * m.res))
    xs, ys = [], []
    log = os.path.join(run_dir, 'mission_log.csv')
    if os.path.exists(log):
        rows = [r for r in csv.DictReader(open(log)) if r['state'] == 'NAVIGATE']
        if rows:
            px, py = [float(r['x']) for r in rows], [float(r['y']) for r in rows]
            ax.plot(px, py, '-', color='tab:red', lw=1.5, alpha=0.7, label='driven (estimate)')
            xs, ys = xs + px, ys + py
    for pose, color, label in items:
        if pose is None:
            continue
        xs.append(pose[0])
        ys.append(pose[1])
        ax.plot(pose[0], pose[1], 'o', color=color, ms=9, label=label)
        if pose[2] is not None:
            ax.arrow(pose[0], pose[1], 0.8 * math.cos(pose[2]), 0.8 * math.sin(pose[2]),
                     color=color, width=0.08)
    if xs:
        ax.set_xlim(min(xs) - 4, max(xs) + 4)
        ax.set_ylim(min(ys) - 4, max(ys) + 4)
    ax.legend(loc='best', fontsize=8, framealpha=1)
    fig.savefig(os.path.join(run_dir, 'result.png'), dpi=80, bbox_inches='tight')


def parse_args():
    p = argparse.ArgumentParser(description='localize (and visit goals) with the truth recorded')
    p.add_argument('--robot', required=True, choices=['sim', 'real'])
    p.add_argument('--map', choices=['sim', 'hd', 'edited'],
                   help='default: sim in simulation, edited on the robot')
    p.add_argument('--goals', default='', help='goal file or x,y;x,y (none = localize only)')
    p.add_argument('--start', type=int, help='project 1 start number 1-7')
    p.add_argument('--x', type=float)
    p.add_argument('--y', type=float)
    p.add_argument('--yaw', type=float, help='radians')
    p.add_argument('--known-start', action='store_true')
    p.add_argument('--odom-only', action='store_true')
    p.add_argument('--starts', default='p1+bonus', help='p1+bonus, p1, or all')
    p.add_argument('--v-max', type=float, default=0.3)
    p.add_argument('--timeout', type=float, default=900.0)
    p.add_argument('--label', default='')
    p.add_argument('--notes', default='')
    p.add_argument('--bag', action=argparse.BooleanOptionalAction, default=None,
                   help='record a bag (default: on the real robot only)')
    p.add_argument('--out', default=OUT)
    args, _ = p.parse_known_args()
    args.map = args.map or ('sim' if args.robot == 'sim' else 'edited')
    args.bag = args.robot == 'real' if args.bag is None else args.bag
    if args.goals and ',' not in args.goals:
        args.goals = os.path.abspath(goal_file(args.goals))   # the nodes need a full path
    return args


def given_start(args, m):
    """Return the start pose the user gave (number, x/y/yaw or a click), or None."""
    if args.start:
        return (STARTS['p1'] + STARTS['bonus'])[args.start - 1]
    if args.x is not None:
        return args.x, args.y, args.yaw or 0.0
    if args.robot == 'real':
        p = mp.pick_pose(m, 'START: click the position, then the direction it faces')
        if p is not None and input('snap the heading to 90 deg? [Y/n] ').strip().lower() != 'n':
            p = (p[0], p[1], mp.snap_yaw(p[2]))
        return p
    return None


def main():
    try:
        args = parse_args()
    except FileNotFoundError as e:
        print(e)
        return
    m = Map(args.map)
    goals = load_goals(args.goals)
    given = given_start(args, m)
    if args.known_start and given is None:
        print('--known-start needs --start, --x/--y/--yaw or a click')
        return
    mode = ('odom' if args.odom_only else 'known') if args.known_start else 'global'
    if not args.goals:
        what = 'localize'
    elif os.path.isfile(args.goals):
        what = os.path.splitext(os.path.basename(args.goals))[0]
    else:
        what = 'goals'
    label = args.label or (f's{args.start}' if args.start else 'run') + '_' + what
    if args.robot == 'real':
        input('put the robot at the start, then press Enter (Ctrl-C stops it at any time)')

    stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    run_dir = os.path.join(args.out, f'{stamp}_{args.robot}_{args.map}_{mode}_{label}')
    os.makedirs(run_dir, exist_ok=True)
    rclpy.init()
    node = rclpy.create_node('run_monitor')
    mon = Monitor(node)
    t0 = time.monotonic()
    while not (mon.got_scan and mon.got_odom) and time.monotonic() - t0 < 30:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not (mon.got_scan and mon.got_odom):
        print('no /scan or /RosAria/odom: is the simulator / robot running?')
        return
    truth = gazebo_pose() if args.robot == 'sim' else given
    print(f'start: {truth}  map: {args.map}  mode: {mode}  goals: {goals}')

    procs = []
    if args.bag:
        procs.append(start_proc(['ros2', 'bag', 'record', '-o', os.path.join(run_dir, 'bag')] +
                                BAG_TOPICS, os.path.join(run_dir, 'bag.log')))
        time.sleep(2)
    launch = ['ros2', 'launch', 'final_project', 'project.launch.py', f'map:={args.map}',
              f'robot:={args.robot}', f'starts:={args.starts}', f'v_max:={args.v_max}',
              f'log_dir:={run_dir}', f'odom_only:={str(args.odom_only).lower()}']
    if args.goals:
        launch.append(f'goals:={args.goals}')
    if args.known_start:
        launch.append('start:={},{},{}'.format(*given))
    procs.append(start_proc(launch, os.path.join(run_dir, 'run.log')))
    print(f'running, logs in {run_dir}')

    t_start = time.monotonic()
    mon.dist = 0.0
    result = 'timeout'
    try:
        while time.monotonic() - t_start < args.timeout:
            rclpy.spin_once(node, timeout_sec=0.1)
            if mon.mission in ('DONE', 'FAILED'):
                result = mon.mission.lower()
                break
            if procs[-1].poll() is not None:
                result = 'crashed (see run.log)'
                break
    except KeyboardInterrupt:
        result = 'stopped by hand'
    t_run = time.monotonic() - t_start
    t_end = time.monotonic() + 2.0
    while time.monotonic() < t_end:
        rclpy.spin_once(node, timeout_sec=0.05)
    mon.stop_robot()
    for p in reversed(procs):
        stop_proc(p)
    end = gazebo_pose() if args.robot == 'sim' else None
    node.destroy_node()
    rclpy.shutdown()

    res = {'time': stamp, 'label': label, 'robot': args.robot, 'map': args.map, 'mode': mode,
           'starts': args.starts, 'n_goals': len(goals), 'result': result,
           'time_s': f'{t_run:.0f}', 'dist_m': f'{mon.dist:.1f}',
           'goals_reached': goals_reached(run_dir), 'notes': args.notes}
    if mon.t_localized is not None:
        res['localized_s'] = f'{mon.t_localized - t_start:.0f}'
    print(f'\n==== {label}: {result} after {t_run:.0f} s, {mon.dist:.1f} m driven, '
          f'{res["goals_reached"]}/{len(goals)} goals ====')
    if truth is not None:
        res.update({'start_x': f'{truth[0]:.3f}', 'start_y': f'{truth[1]:.3f}',
                    'start_yaw': f'{truth[2]:.4f}', 'truth_rank': truth_rank(run_dir, truth)})
        if mon.start is not None:
            e = math.hypot(mon.start[0] - truth[0], mon.start[1] - truth[1])
            ed = math.degrees(ang_diff(mon.start[2], truth[2]))
            res.update({'start_err_m': f'{e:.3f}', 'start_err_deg': f'{ed:.1f}'})
            print(f'started at  ({truth[0]:.2f}, {truth[1]:.2f}), it thinks '
                  f'({mon.start[0]:.2f}, {mon.start[1]:.2f}): {e:.2f} m, {ed:.1f} deg off')
    if end is None and args.robot == 'real' and mon.pose is not None:
        end = mp.pick_pose(m, 'where the robot STOPPED (Esc = skip)',
                           markers=[(*mon.pose, 'red', 'estimate')], center=mon.pose[:2])
    if end is not None:
        res.update({'end_x': f'{end[0]:.3f}', 'end_y': f'{end[1]:.3f}'})
        if mon.pose is not None:
            e = math.hypot(mon.pose[0] - end[0], mon.pose[1] - end[1])
            res['end_est_err_m'] = f'{e:.3f}'
            print(f'pose estimate at the end: {e:.2f} m off')
        if goals:
            e = math.hypot(end[0] - goals[-1][0], end[1] - goals[-1][1])
            res['goal_err_m'] = f'{e:.3f}'
            print(f'stopped {e:.2f} m from the last goal')
    picture(m, run_dir, [(truth, 'tab:green', 'true start'),
                         (mon.start, 'tab:orange', 'estimated start'),
                         *[((x, y, None), 'tab:purple', f'goal {k + 1}')
                           for k, (x, y) in enumerate(goals)],
                         (end, 'tab:blue', 'true end'), (mon.pose, 'tab:red', 'estimated end')])
    path = os.path.join(args.out, 'results.csv')
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: res.get(k, '') for k in FIELDS})
    print(f'picture: {os.path.join(run_dir, "result.png")}\nresults: {path}')


if __name__ == '__main__':
    main()
