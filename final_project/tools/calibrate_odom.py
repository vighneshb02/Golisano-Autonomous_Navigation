"""
Odometry calibration: how far off the wheel odometry is, measured with the lidar.

The true motion is measured by scan matching the scan before against the scan after
(walls don't move), and compared with what odometry says.

  ros2 run final_project calibrate_odom --mode straight [--tape 1.98]   drive 2 m straight
  ros2 run final_project calibrate_odom --mode spin                     turn 360 deg in place
  ros2 run final_project calibrate_odom --mode compute                  alpha1..4 from the runs

The computed values go into ALPHA in localization/particle_filter.py.

Do it where walls are in view and nobody walks through the scan. In a long featureless
corridor the distance along it can't be measured by the lidar; give --tape for that.
"""
import argparse
import csv
from datetime import datetime
import math
import os
import time

from final_project import scan_utils as su
from final_project.geometry import wrap, yaw_of
from final_project.tools import scan_match as sm
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

OUT = os.path.expanduser('~/ros2_ws/final_project_results/calibration')
FIELDS = ['time', 'robot', 'mode', 'odom_forward', 'odom_lateral', 'odom_rot', 'lidar_forward',
          'lidar_lateral', 'lidar_rot', 'tape', 'icp_rmse', 'icp_inliers', 'along_ok']
SAFETY = 1.5  # alphas are made this much bigger than the measured errors


class Runner:

    def __init__(self, node, robot):
        self.node = node
        self.lidar_x = su.LIDAR_X[robot]
        self.speed = 0.15 if robot == 'real' else 0.2
        self.front_stop = 0.6 if robot == 'real' else 0.5
        self.cmd = node.create_publisher(Twist, '/RosAria/cmd_vel', 10)
        node.create_subscription(Odometry, '/RosAria/odom', self.on_odom, 50)
        node.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.odom = None
        self.scan = None
        self.cum_yaw = 0.0
        self.last_yaw = None

    def on_odom(self, msg):
        p = msg.pose.pose
        self.odom = (p.position.x, p.position.y, yaw_of(p.orientation))
        if self.last_yaw is not None:
            self.cum_yaw += wrap(self.odom[2] - self.last_yaw)
        self.last_yaw = self.odom[2]

    def on_scan(self, msg):
        self.scan = msg

    def spin_for(self, secs):
        end = time.monotonic() + secs
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def send(self, v=0.0, w=0.0):
        t = Twist()
        t.linear.x, t.angular.z = float(v), float(w)
        self.cmd.publish(t)

    def hold(self, secs):
        end = time.monotonic() + secs
        while time.monotonic() < end:
            self.send()
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def snapshot(self):
        # a fresh scan taken while standing still
        self.hold(1.5)
        self.scan = None
        while self.scan is None:
            self.send()
            rclpy.spin_once(self.node, timeout_sec=0.05)
        b = su.from_scan(self.scan, self.lidar_x)
        return np.stack([b.ex, b.ey], 1), self.odom, self.cum_yaw

    def front_clear(self):
        b = su.from_scan(self.scan, self.lidar_x)
        a = np.arctan2(np.sin(b.a), np.cos(b.a))
        front = b.r[np.abs(a) < math.radians(30)]
        return front.size == 0 or front.min() > self.front_stop

    def straight(self, dist):
        o0 = self.odom
        while True:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            gone = math.hypot(self.odom[0] - o0[0], self.odom[1] - o0[1])
            if gone >= dist:
                return True
            if not self.front_clear():
                print('stopped early: something in front')
                return False
            slow = min(1.0, (dist - gone) / 0.3 + 0.2)
            self.send(self.speed * slow, 1.0 * wrap(o0[2] - self.odom[2]))

    def full_turn(self):
        c0 = self.cum_yaw
        while True:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            left = 2 * math.pi - (self.cum_yaw - c0)
            if left <= math.radians(0.5):
                return True
            self.send(0.0, max(0.08, min(0.3, 1.5 * left)))


def run(mode, robot, dist, tape, out):
    rclpy.init()
    node = rclpy.create_node('calibrate_odom')
    r = Runner(node, robot)
    print('waiting for /scan and /RosAria/odom ...')
    while r.odom is None or r.scan is None:
        rclpy.spin_once(node, timeout_sec=0.1)
    try:
        ref, o0, c0 = r.snapshot()
        print(f'start: odom ({o0[0]:.3f}, {o0[1]:.3f}, {math.degrees(o0[2]):.1f} deg)')
        ok = r.straight(dist) if mode == 'straight' else r.full_turn()
        src, o1, c1 = r.snapshot()
    finally:
        for _ in range(10):
            r.send()
            time.sleep(0.05)
        node.destroy_node()
        rclpy.shutdown()

    # odometry motion, end pose in the start frame
    c, s = math.cos(o0[2]), math.sin(o0[2])
    dx, dy = o1[0] - o0[0], o1[1] - o0[1]
    of, ol = c * dx + s * dy, -s * dx + c * dy
    orot = c1 - c0  # accumulated, so a full turn shows as ~360
    pose, rmse, inl = sm.icp(ref, src, (of, ol, wrap(orot)))
    lrot = orot + wrap(pose[2] - wrap(orot))  # the lidar's small angle, on top of full turns
    along = sm.along_constrained(ref, src, pose, 0.0) if mode == 'straight' else float('nan')
    along_ok = mode != 'straight' or along > 0.01

    print(f'\n{"":14s} {"forward m":>10s} {"sideways m":>11s} {"turn deg":>9s}')
    print(f'{"odometry":14s} {of:10.3f} {ol:11.3f} {math.degrees(orot):9.2f}')
    print(f'{"lidar (true)":14s} {pose[0]:10.3f} {pose[1]:11.3f} {math.degrees(lrot):9.2f}')
    if tape is None and mode == 'straight':
        a = input('distance you measured with the tape in m (Enter to skip): ').strip()
        tape = float(a) if a else None
    if tape is not None:
        print(f'{"tape":14s} {tape:10.3f}    (odometry error vs tape {tape - of:+.3f} m)')
    print(f'\nerrors (true - odometry): forward {pose[0] - of:+.3f} m, '
          f'sideways {pose[1] - ol:+.3f} m, heading {math.degrees(lrot - orot):+.2f} deg')
    print(f'scan match: rmse {rmse * 100:.1f} cm, {inl * 100:.0f}% of points matched')
    if not along_ok:
        print('WARNING: the lidar can barely tell distance along this line (featureless '
              'corridor). Use --tape for the distance.')
    if not ok:
        print('WARNING: motion stopped early')
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, 'calibration.csv')
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({'time': datetime.now().strftime('%Y-%m-%d_%H-%M-%S'), 'robot': robot,
                    'mode': mode, 'odom_forward': f'{of:.4f}', 'odom_lateral': f'{ol:.4f}',
                    'odom_rot': f'{orot:.5f}', 'lidar_forward': f'{pose[0]:.4f}',
                    'lidar_lateral': f'{pose[1]:.4f}', 'lidar_rot': f'{lrot:.5f}',
                    'tape': '' if tape is None else f'{tape:.4f}', 'icp_rmse': f'{rmse:.4f}',
                    'icp_inliers': f'{inl:.3f}', 'along_ok': int(along_ok)})
    print(f'saved to {path}')


def compute(robot, out):
    rows = [r for r in csv.DictReader(open(os.path.join(out, 'calibration.csv')))
            if r['robot'] == robot]
    a1, a2, a3, a4 = [], [], [], []
    for r in rows:
        orot, lrot = float(r['odom_rot']), float(r['lidar_rot'])
        if r['mode'] == 'straight':
            if r['tape']:
                true = float(r['tape'])
            elif r['along_ok'] == '1':
                true = math.hypot(float(r['lidar_forward']), float(r['lidar_lateral']))
            else:
                print(f"skipping a straight run from {r['time']}: no tape and the lidar "
                      f"couldn't measure the distance")
                continue
            odom = math.hypot(float(r['odom_forward']), float(r['odom_lateral']))
            a3.append(abs(true - odom) / true)          # distance error per metre
            a2.append(abs(lrot - orot) / true)          # heading error per metre driven
        else:
            a1.append(abs(lrot - orot) / abs(lrot))     # heading error per radian turned
            drift = math.hypot(float(r['lidar_forward']), float(r['lidar_lateral']))
            a4.append(drift / abs(lrot))                # position drift per radian turned

    def rms(v, floor):
        return max(SAFETY * math.sqrt(np.mean(np.square(v))), floor) if v else None

    alpha = [rms(a1, 0.02), rms(a2, 0.02), rms(a3, 0.02), rms(a4, 0.005)]
    print(f'{len(a1)} spin runs, {len(a3)} straight runs (robot={robot})')
    for name, v, what in zip(('alpha1', 'alpha2', 'alpha3', 'alpha4'), alpha,
                             ('heading error per rad turned', 'heading error per m driven',
                              'distance error per m driven', 'drift (m) per rad turned')):
        print(f'  {name} = {v:.4f}   ({what})' if v is not None else f'  {name}: no runs yet')
    if None in alpha:
        print('need at least one spin and one straight run')
        return
    s = ', '.join(f'{v:.4f}' for v in alpha)
    with open(os.path.join(out, f'alpha_{robot}.txt'), 'w') as fh:
        fh.write(s + '\n')
    print(f"\nput this in ALPHA['{robot}'] in localization/particle_filter.py: ({s})")


def main():
    p = argparse.ArgumentParser(description='odometry calibration with the lidar')
    p.add_argument('--mode', required=True, choices=['straight', 'spin', 'compute'])
    p.add_argument('--robot', default='real', choices=['real', 'sim'])
    p.add_argument('--dist', type=float, default=2.0)
    p.add_argument('--tape', type=float, help='distance you measured with a tape (m)')
    p.add_argument('--out', default=OUT)
    args, _ = p.parse_known_args()
    if args.mode == 'compute':
        compute(args.robot, args.out)
    else:
        run(args.mode, args.robot, args.dist, args.tape, args.out)
