"""
Angles, quaternions and odometry deltas shared by the localization and navigation code.

Frames used everywhere: the map frame (origin at the bottom left of the map image, metres),
the odometry frame (where the robot was when the driver started) and the robot frame
(x forward, y left).
"""
import math

import numpy as np


def wrap(a):
    """Angle(s) to [-pi, pi)."""
    return np.mod(np.asarray(a) + math.pi, 2 * math.pi) - math.pi


def ang_diff(a, b):
    """Absolute difference between angles, in [0, pi]."""
    return np.abs(wrap(np.asarray(a) - np.asarray(b)))


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def quat(yaw):
    """(x, y, z, w) of a rotation about z."""
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


def odom_delta(p0, p1):
    """Odometry motion model terms (rot1, trans, rot2) from odom pose p0 to p1."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    trans = math.hypot(dx, dy)
    # turning in place has no direction of travel, put all of the rotation in rot1
    rot1 = float(wrap(math.atan2(dy, dx) - p0[2])) if trans > 0.01 else 0.0
    rot2 = float(wrap(p1[2] - p0[2] - rot1))
    return rot1, trans, rot2


def dead_reckon(pose, odom0, odom1, scale=(1.0, 1.0)):
    """
    Move a map frame pose by the odometry motion from odom0 to odom1.

    scale = (distance, rotation) correction for odometry that over or under reports.
    """
    dx, dy = odom1[0] - odom0[0], odom1[1] - odom0[1]
    c, s = math.cos(odom0[2]), math.sin(odom0[2])
    fx = scale[0] * (c * dx + s * dy)     # motion in the robot frame at odom0
    fy = scale[0] * (-s * dx + c * dy)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dyaw = scale[1] * float(wrap(odom1[2] - odom0[2]))
    return pose[0] + c * fx - s * fy, pose[1] + s * fx + c * fy, float(wrap(pose[2] + dyaw))
