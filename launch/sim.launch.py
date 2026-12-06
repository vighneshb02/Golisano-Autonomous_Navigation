"""
Gazebo with the Pioneer at one of the Project 1 start poses.

ros2 launch final_project sim.launch.py start:=1                (exact start pose)
ros2 launch final_project sim.launch.py start:=3 exact:=False   (random offset, up to 0.5 m
                                                                 and 0.1 rad)
ros2 launch final_project sim.launch.py start:=2 exact:=False busy:=true
start 1-4 are the project starts, 5-7 the bonus ones. busy:=true adds three more Pioneers at
the bonus poses that wander around (the course's project1-busy, needs the wander package) and
a few fixed boxes in the corridors. block:=true puts a box across the north aisle (the
planner has to find another way round).
Same as the course's launch files, but the world and spawn file come from this package, and it
bridges the simulated odometry, which the stock bridge publishes on a topic nothing writes to.
"""
from os.path import join

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, DeclareLaunchArgument, \
    IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


# fixed obstacles for busy:=true (x, y, size): boxes in corridors that aren't on the map, each
# leaving room to pass on one side. block:=true adds one that closes the north aisle
BOXES = [(43.7, 50.0, 0.6), (55.0, 72.95, 0.35), (65.5, 58.0, 0.4)]
BLOCKER = (55.0, 73.47, 1.4)


def box_sdf(name, size, height=0.8):
    geom = f'<geometry><box><size>{size} {size} {height}</size></box></geometry>'
    return (f'<sdf version="1.7"><model name="{name}"><static>true</static><link name="link">'
            f'<collision name="c">{geom}</collision><visual name="v">{geom}</visual>'
            '</link></model></sdf>')


def obstacles(context):
    """Wandering Pioneers at the bonus start poses (5-7) and fixed boxes, if busy:=true."""
    boxes = []
    if LaunchConfiguration('block').perform(context).lower() == 'true':
        boxes.append(BLOCKER)
    if LaunchConfiguration('busy').perform(context).lower() != 'true':
        return box_nodes(boxes)
    spawn_file = join(get_package_share_directory('final_project'), 'launch',
                      'spawn_p3dx-project.launch.py')
    out = []
    for k in range(1, 4):
        ns = f'obstacle_{k}'
        out.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(spawn_file),
            launch_arguments={'world_name': LaunchConfiguration('world_name', default='golisano'),
                              'camera_enabled': 'false', 'lidar_enabled': 'true',
                              'odometry_source': 'encoders', 'robot_namespace': ns,
                              'start': str(k + 4),
                              'exact': LaunchConfiguration('exact')}.items()))
        out.append(Node(package='wander', executable='wander', name='wander', namespace=ns))
    return out + box_nodes(boxes + BOXES)


def box_nodes(boxes):
    return [Node(package='ros_gz_sim', executable='create', output='screen',
                 arguments=['-name', f'box_{k}', '-string', box_sdf(f'box_{k}', size),
                            '-x', str(x), '-y', str(y), '-z', '0.4'])
            for k, (x, y, size) in enumerate(boxes, 1)]


def generate_launch_description():
    share = get_package_share_directory('final_project')
    gazebo = get_package_share_directory('p3dx_gazebo')
    world_name = LaunchConfiguration('world_name', default='golisano')

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(join(gazebo, 'launch', 'empty_world.launch.py')),
        launch_arguments={'use_sim_time': 'true', 'world_name': world_name,
                          'world_file': LaunchConfiguration('world_file'),
                          'headless': LaunchConfiguration('headless')}.items())
    spawn = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(join(share, 'launch', 'spawn_p3dx-project.launch.py')),
        launch_arguments={'world_name': world_name, 'camera_enabled': 'false',
                          'lidar_enabled': 'true', 'odometry_source': 'encoders',
                          'start': LaunchConfiguration('start'),
                          'exact': LaunchConfiguration('exact')}.items())
    odom_bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge', name='odom_bridge',
        arguments=['/model/pioneer/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry'],
        remappings=[('/model/pioneer/odometry', '/RosAria/odom')], output='screen')

    return LaunchDescription([
        AppendEnvironmentVariable(name='GZ_SIM_RESOURCE_PATH', value=join(gazebo, 'worlds')),
        AppendEnvironmentVariable(name='GZ_SIM_RESOURCE_PATH', value=join(gazebo, 'models')),
        DeclareLaunchArgument('start', default_value='1'),
        DeclareLaunchArgument('exact', default_value='True'),
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('busy', default_value='false'),
        DeclareLaunchArgument('block', default_value='false'),
        DeclareLaunchArgument('world_file', default_value=join(share, 'worlds', 'golisano.sdf')),
        gz_sim,
        spawn,
        odom_bridge,
        OpaqueFunction(function=obstacles),
    ])
