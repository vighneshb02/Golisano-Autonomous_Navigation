# final_project

Localization, path planning and path following for the Pioneer 3-DX on the third floor of
the Golisano building (CSCI-632, Project 1). Everything is written from scratch in Python
(numpy/scipy); no Nav2 or other planning/localization libraries.

## Build

```bash
cd ~/ros2_ws
colcon build --packages-select final_project
source install/setup.bash
```
Needs the course's `p3dx` packages (`p3dx_gazebo`, `p3dx_description`). The first run on
each map builds a table of expected ranges (about 2 minutes) and caches it in
`~/.cache/final_project`.

## Run in simulation

Terminal 1, the simulator at a start pose (1-4, bonus 5-7):
```bash
ros2 launch final_project sim.launch.py start:=1 exact:=False
```
With other robots wandering the hallways (the course's busy variant; needs the course's
`wander` package in the workspace):
```bash
ros2 launch final_project sim.launch.py start:=2 exact:=False busy:=true
```
The busy world also has a few fixed boxes in the corridors that are not on the map;
`block:=true` adds one that closes the north aisle, so the robot has to find another way round.

Terminal 2, localize and visit the points in a goal file (one `x y` per line):
```bash
ros2 launch final_project project.launch.py goals:=$(ros2 pkg prefix final_project)/share/final_project/goals/path1_start1_to_2_4.txt
```
The robot spins in place, works out which start it is at, drives a little until it is
sure, then plans a path to each goal in turn and drives it while avoiding obstacles.
Without `goals:=` it stops once localized.

For a recorded experiment (truth from Gazebo, a picture and a line in `results.csv`):
```bash
ros2 run final_project run --robot sim --start 1 --goals path1_start1_to_2_4.txt
```

## Run on the robot

Start the robot with `rit.launch.py`, then:
```bash
ros2 run final_project run --robot real --start 1 --goals path1_start1_to_2_4.txt
```
`--known-start` gives the robot its start pose (no localization search), and
`--known-start --odom-only` drives on odometry alone.

## Launch arguments (project.launch.py)

| argument | default | |
|---|---|---|
| `map` | `sim` | `sim` (the simulator's map), `hd` (high resolution map), `edited` (hd + furniture) |
| `robot` | `sim` | `sim` or `real`: lidar offset, odometry correction and noise |
| `starts` | `p1+bonus` | candidate starts searched first (`p1`, `p1+bonus`, or `all` for the whole map) |
| `goals` | | goal file or `x,y;x,y`; empty = localize only |
| `start` | | known start `x,y,yaw`: skip the search |
| `odom_only` | `false` | with `start`: no localizer, odometry only |
| `v_max` | `0.3` | top speed, m/s |
| `log_dir` | | write logs (localizer updates, search candidates, driven path) here |

## Nodes and topics

| node | subscribes | publishes |
|---|---|---|
| `localizer` | `/scan`, `/RosAria/odom` | `/loc/status`, `/loc/pose`, `/loc/start_pose`, `/loc/particles` |
| `mission` | `/scan`, `/RosAria/odom`, `/loc/status`, `/loc/pose` | `/RosAria/cmd_vel`, `/mission/state`, `/mission/path` |

## Code layout

```
final_project/
  geometry.py, maps.py, scan_utils.py   frames, map + likelihood field + expected ranges, scans
  localization/   sensor_model, global_search (start windows / whole map), particle_filter,
                  localizer_node
  navigation/     costmap, astar (global planner), mppi (log-MPPI controller), explore,
                  goals, mission_node
  tools/          run (experiments), plan_viewer, map_picker, calibrate_odom, scan_match
launch/   sim.launch.py, project.launch.py, spawn_p3dx-project.launch.py (course file)
maps/     golisano3bw.png (sim), golisano3hidef.png (hd), golisano3occupancy_final.png (edited)
goals/    example goal files
worlds/   the course's Gazebo world
```
