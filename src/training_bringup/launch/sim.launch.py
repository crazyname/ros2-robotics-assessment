"""Run the indoor training world with a selectable robot description."""

import os
from pathlib import Path
import tempfile

from ament_index_python.packages import get_package_prefix, get_package_share_path
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
    Shutdown,
)
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro

from training_sim.field import prepare_field


def launch_simulation(context):
    gui = LaunchConfiguration('gui').perform(context) == 'true'
    sensors = LaunchConfiguration('sensors').perform(context) == 'true'
    bridge_camera = LaunchConfiguration('bridge_camera').perform(context) == 'true'
    robot_path = LaunchConfiguration('robot_xacro').perform(context)
    description = xacro.process_file(
        robot_path, mappings={'sensors': str(sensors).lower()}
    ).toxml()

    sim_share = get_package_share_path('training_sim')
    output_arg = LaunchConfiguration('run_directory').perform(context)
    output = Path(output_arg or tempfile.mkdtemp(prefix='training-field-')).expanduser().resolve()
    seed = int(LaunchConfiguration('seed').perform(context))
    gap = float(LaunchConfiguration('bar_gap').perform(context))
    world, field = prepare_field(
        sim_share / 'config' / 'field.yaml', sim_share / 'assets' / 'labels', output, seed, gap
    )
    robot_file = output / 'training_robot.urdf'
    robot_file.write_text(description, encoding='utf-8')
    spawn_x, spawn_y = field['start_center']
    offset = float(LaunchConfiguration('start_y_offset').perform(context))
    if not -0.1 <= offset <= 0.1:
        raise ValueError('start_y_offset must be within ±0.1 m')
    spawn_y += offset
    if LaunchConfiguration('spawn').perform(context) == 'pickup':
        spawn_x = field['storage_rows'][0] - 0.445
        spawn_y = field['storage_columns'][1]
    plugin_dir = str(Path(get_package_prefix('training_sim')) / 'lib')
    plugin_paths = [plugin_dir, os.environ.get('GZ_SIM_SYSTEM_PLUGIN_PATH', '')]
    server_command = ['gz', 'sim', '-s', '-r']
    if sensors and not gui:
        server_command.append('--headless-rendering')
    server_command.append(str(world))
    server = ExecuteProcess(
        cmd=server_command,
        additional_env={
            'GZ_SIM_SYSTEM_PLUGIN_PATH': os.pathsep.join(filter(None, plugin_paths))
        },
        output='screen',
    )

    clock = '/world/training_room/clock'
    bridge_topics = [f'{clock}@rosgraph_msgs/msg/Clock[gz.msgs.Clock']
    split_lidar = sensors and LaunchConfiguration('split_lidar').perform(context) == 'true'
    if sensors:
        if bridge_camera:
            bridge_topics.extend((
                '/training/camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
                '/training/camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image',
                '/training/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
            ))
        lidar = '/training/lidar/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked'
        if not split_lidar:
            bridge_topics.append(lidar)

    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-world', 'training_room', '-name', 'training_robot',
            '-file', str(robot_file), '-x', str(spawn_x), '-y', str(spawn_y), '-z', '0.004',
        ],
        output='screen',
    )

    def check_spawn(event, _context):
        if event.returncode != 0:
            return [Shutdown(reason='Failed to spawn training_robot')]
        return []

    actions = [
        LogInfo(msg=f'Field files and navigation maps: {output}'),
        RegisterEventHandler(OnProcessExit(
            target_action=server, on_exit=[Shutdown(reason='Gazebo server exited')]
        )),
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=check_spawn)),
        server,
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': description, 'use_sim_time': True}],
            output='screen',
        ),
        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            arguments=bridge_topics,
            remappings=[(clock, '/clock')],
            output='screen',
        ),
        spawn,
    ]
    if split_lidar:
        # Keep PointCloud2 conversion and serialization off the clock bridge.
        actions.insert(-1, Node(package='ros_gz_bridge', executable='parameter_bridge',
                                name='lidar_bridge', arguments=[lidar], output='screen'))
    if gui:
        client = ExecuteProcess(cmd=['gz', 'sim', '-g'], output='screen')
        actions.extend([
            RegisterEventHandler(OnProcessExit(
                target_action=client, on_exit=[Shutdown(reason='Gazebo GUI exited')]
            )),
            client,
        ])
    return actions


def generate_launch_description():
    model = get_package_share_path('training_description') / 'urdf' / 'training_robot.urdf.xacro'
    return LaunchDescription([
        DeclareLaunchArgument(
            'gui', default_value='true', choices=['true', 'false'],
            description='Run the Gazebo GUI.',
        ),
        DeclareLaunchArgument(
            'sensors', default_value='false', choices=['true', 'false'],
            description='Enable the camera and LiDAR and publish their ROS topics.',
        ),
        DeclareLaunchArgument(
            'split_lidar', default_value='false', choices=['true', 'false'],
            description='Give the lidar its own bridge process.',
        ),
        DeclareLaunchArgument(
            'bridge_camera', default_value='true', choices=['true', 'false'],
            description='Bridge RGB-D and camera info when sensors are enabled.',
        ),
        DeclareLaunchArgument(
            'robot_xacro', default_value=str(model),
            description='Path to the robot Xacro to spawn.',
        ),
        DeclareLaunchArgument(
            'spawn', default_value='start', choices=['start', 'pickup'],
            description='Start in the entrance zone or in front of a pickup block.',
        ),
        DeclareLaunchArgument('start_y_offset', default_value='0.0',
                              description='Lateral start offset in metres, ignored at pickup.'),
        DeclareLaunchArgument(
            'seed', default_value='7',
            description='Random seed for the order of the blocks in the far row.',
        ),
        DeclareLaunchArgument(
            'bar_gap', default_value='1.0',
            description='Width of the passage between the low barriers in meters (0.85–1.05).',
        ),
        DeclareLaunchArgument(
            'run_directory', default_value='',
            description='Directory for the generated SDF and navigation maps.',
        ),
        OpaqueFunction(function=launch_simulation),
    ])
