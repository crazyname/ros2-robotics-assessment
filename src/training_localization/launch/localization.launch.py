"""Launch alongside control.launch.py (sensors:=true), never a second simulator."""

from pathlib import Path

from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def setup(context):
    config = get_package_share_path('training_localization') / 'config'
    map_path = Path(LaunchConfiguration('map').perform(context)).expanduser().resolve()
    if not map_path.is_file():
        raise RuntimeError(f'Cannot read localization map: {map_path}')
    sim = {'use_sim_time': True}
    initial = {
        'initial_pose.' + name: float(LaunchConfiguration(name).perform(context))
        for name in ('x', 'y', 'yaw')
    }
    amcl_model = LaunchConfiguration('amcl_motion_model').perform(context)
    model = [{'robot_model_type': 'nav2_amcl::OmniMotionModel'}] if amcl_model == 'omni' else []
    if LaunchConfiguration('passive_pivot').perform(context) == 'true':
        if amcl_model != 'omni':
            raise ValueError('passive_pivot requires omni odometry')
        # The calibrated wheel model already accounts for the forward
        # pivot. Avoid injecting large lateral noise again on every turn.
        model.append({f'alpha{i}': .01 for i in range(1, 6)})
    return [
        Node(package='nav2_map_server', executable='map_server', name='map_server',
             parameters=[sim, {'yaml_filename': str(map_path)}], output='screen'),
        Node(package='nav2_amcl', executable='amcl', name='amcl',
             parameters=[str(config / 'localization.yaml'), sim, initial, *model],
             output='screen'),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='localization_manager', parameters=[sim, {
                 'autostart': ParameterValue(LaunchConfiguration('autostart'), value_type=bool),
                 'node_names': ['map_server', 'amcl'],
             }], output='screen'),
        Node(package='training_localization', executable='lidar_localization',
             name='lidar_localization', parameters=[str(config / 'localization.yaml'), sim, {
                 'trajectory': ParameterValue(LaunchConfiguration('trajectory'), value_type=str),
                 'input_trace': ParameterValue(LaunchConfiguration('input_trace'), value_type=str),
                 'native_wall_angles': ParameterValue(LaunchConfiguration('native_wall_angles'), value_type=bool),
             }], output='screen'),
        Node(package='rviz2', executable='rviz2', parameters=[sim],
             arguments=['-d', str(config / 'localization.rviz')],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('map', description='Path to the current run/localization.yaml'),
        DeclareLaunchArgument('x', default_value='-0.4'),
        DeclareLaunchArgument('y', default_value='0.0'),
        DeclareLaunchArgument('yaw', default_value='0.0'),
        DeclareLaunchArgument('autostart', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('amcl_motion_model', default_value='stock', choices=['stock', 'omni']),
        DeclareLaunchArgument('passive_pivot', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('native_wall_angles', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('trajectory', default_value=''),
        DeclareLaunchArgument('input_trace', default_value=''),
        DeclareLaunchArgument('rviz', default_value='false', choices=['false', 'true']),
        OpaqueFunction(function=setup),
    ])
