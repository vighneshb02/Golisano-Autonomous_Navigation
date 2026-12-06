"""
Localizer + mission: localize, then visit the goals.

ros2 launch final_project project.launch.py goals:=<goal file>                 (simulation)
ros2 launch final_project project.launch.py robot:=real map:=edited goals:=<goal file>

  map         sim (simulator world) | hd | edited (hd + furniture)
  robot       sim | real            lidar offset, odometry correction and noise
  starts      p1+bonus | p1 | all   candidate start poses (all = search the whole map)
  goals       goal file ("x y" per line) or "x,y;x,y"; empty = just localize
  start       x,y,yaw: known start, no search (the localizer only tracks)
  odom_only   true: with start, no localizer at all (odometry only)
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGS = {'map': 'sim', 'robot': 'sim', 'starts': 'p1+bonus', 'goals': '', 'start': '',
        'odom_only': 'false', 'v_max': '0.3', 'log_dir': '', 'use_sim_time': ''}


def nodes(context):
    a = {k: LaunchConfiguration(k).perform(context) for k in ARGS}
    sim_time = a['use_sim_time'].lower() == 'true' if a['use_sim_time'] else a['robot'] == 'sim'
    odom_only = a['odom_only'].lower() == 'true'
    out = []
    if not odom_only:
        out.append(Node(package='final_project', executable='localizer', name='localizer',
                        output='screen',
                        parameters=[{'map': a['map'], 'robot': a['robot'],
                                     'starts': '' if a['starts'] == 'all' else a['starts'],
                                     'start': a['start'],
                                     'log_dir': a['log_dir'], 'use_sim_time': sim_time}]))
    out.append(Node(package='final_project', executable='mission', name='mission',
                    output='screen',
                    parameters=[{'map': a['map'], 'robot': a['robot'], 'goals': a['goals'],
                                 'v_max': float(a['v_max']), 'log_dir': a['log_dir'],
                                 'odom_start': a['start'] if odom_only else '',
                                 'use_sim_time': sim_time}]))
    return out


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()]
                             + [OpaqueFunction(function=nodes)])
