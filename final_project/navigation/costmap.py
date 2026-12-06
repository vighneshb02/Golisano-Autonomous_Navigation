"""
Obstacle cost from the map, shared by the planner and the controller.

Everything black on the map is an obstacle, including glass and the railing, which the
lidar can't see: once localized the map is what keeps the robot off them.
"""
from final_project.maps import Map
import numpy as np

ROBOT_RADIUS = 0.26            # m, the Pioneer 3-DX is about 0.45 x 0.38 m
LETHAL = ROBOT_RADIUS + 0.06   # robot centre closer than this to an obstacle = collision
SOFT = 0.9                     # m, the cost starts rising inside this distance


class NavMap:

    def __init__(self, which='hd'):
        self.which = which
        self.m = Map(which)
        self.res = self.m.res
        self.clear = self.m.clearance   # metres to the nearest obstacle, per pixel

    def clearance(self, x, y):
        return self.m.wall_clearance(x, y)

    @staticmethod
    def cost(clear):
        """0 in the open, rising to 1 at LETHAL, inf closer than that."""
        c = np.clip((SOFT - clear) / (SOFT - LETHAL), 0.0, None) ** 2
        return np.where(clear < LETHAL, np.inf, c)
