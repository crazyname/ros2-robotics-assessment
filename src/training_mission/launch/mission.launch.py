"""Unified launch entrypoint for the ROS 2 Visual Pickup mission Action server (M4)."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'workspace_dir',
            default_value='.',
            description='Absolute path to training_ws root',
        ),
        DeclareLaunchArgument(
            'build_dir',
            default_value='',
            description='Isolated build directory from tools/run_m1_local.sh build',
        ),
        DeclareLaunchArgument(
            'item_timeout_s',
            default_value='1400.0',
            description='Per-item wall-clock timeout in seconds',
        ),
        DeclareLaunchArgument(
            'dry_run',
            default_value='false',
            description='Run state-machine Action verification without launching Gazebo',
        ),
        Node(
            package='training_mission',
            executable='mission_server.py',
            name='training_mission_server',
            output='screen',
            parameters=[{
                'workspace_dir': LaunchConfiguration('workspace_dir'),
                'build_dir': LaunchConfiguration('build_dir'),
                'item_timeout_s': LaunchConfiguration('item_timeout_s'),
                'dry_run': LaunchConfiguration('dry_run'),
            }],
        ),
    ])
