"""
Plan paths through a goal file (or between two points) and save a picture. No ROS needed.

ros2 run final_project plan_viewer --start 43,73.3 --goals goals/path1_start1_to_2_4.txt
ros2 run final_project plan_viewer --map edited            (click the start and the goal)
"""
import argparse
import os

from final_project.navigation.astar import path_length, Planner
from final_project.navigation.costmap import NavMap
from final_project.navigation.goals import load_goals
from final_project.tools import map_picker as mp


def main():
    p = argparse.ArgumentParser(description='plan with A* and draw the result')
    p.add_argument('--map', default='hd', choices=['sim', 'hd', 'edited'])
    p.add_argument('--start', help='x,y (click if left out)')
    p.add_argument('--goals', help='goal file, or x,y;x,y (click one if left out)')
    p.add_argument('--out', default='plan.png')
    args = p.parse_args()
    nav = NavMap(args.map)
    if args.start:
        start = tuple(float(v) for v in args.start.split(','))
    else:
        start = mp.pick_pose(nav.m, 'START (click the position, then any second point)')
    try:
        goals = load_goals(args.goals)
    except FileNotFoundError as e:
        print(e)
        return
    if not goals:
        g = mp.pick_pose(nav.m, 'GOAL (click the position, then any second point)')
        goals = [g[:2]] if g else []
    if start is None or not goals:
        return

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    planner = Planner(nav)
    m = nav.m
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.imshow(m.img, cmap='gray', extent=(0, m.w * m.res, 0, m.h * m.res))
    here, total, xs, ys = start[:2], 0.0, [start[0]], [start[1]]
    for k, g in enumerate(goals):
        path = planner.plan(here, g)
        if path is None:
            print(f'no path from {here} to goal {k + 1} {g}')
            break
        c = nav.clearance(path[:, 0], path[:, 1]).min()
        print(f'goal {k + 1} {g}: {path_length(path):.1f} m, closest to an obstacle {c:.2f} m')
        total += path_length(path)
        ax.plot(path[:, 0], path[:, 1], '-', lw=2)
        ax.plot(*g, 's', ms=8, color='tab:purple')
        ax.annotate(str(k + 1), g, xytext=(4, 4), textcoords='offset points')
        xs += list(path[:, 0])
        ys += list(path[:, 1])
        here = g
    ax.plot(*start[:2], 'o', ms=9, color='tab:green')
    ax.set_xlim(min(xs) - 4, max(xs) + 4)
    ax.set_ylim(min(ys) - 4, max(ys) + 4)
    ax.set_title(f'{args.map} map, {total:.1f} m')
    fig.savefig(args.out, dpi=80, bbox_inches='tight')
    print(f'total {total:.1f} m, picture: {os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
