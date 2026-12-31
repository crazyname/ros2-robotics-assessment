"""Start the supplied simulator using the controlled training robot."""
from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    defaults = {
        'gui': 'true', 'sensors': 'false', 'spawn': 'start',
        'seed': '7', 'start_y_offset': '0.0', 'bar_gap': '1.0', 'run_directory': '',
    }
    bringup = get_package_share_path('training_bringup')
    control = get_package_share_path('training_control')
    arguments = {key: LaunchConfiguration(key) for key in defaults}
    arguments['robot_xacro'] = str(control / 'urdf' / 'controlled_robot.urdf.xacro')
    simulator = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(bringup / 'launch' / 'sim.launch.py')),
        launch_arguments=arguments.items(),
    )
    spawner = Node(
        package='controller_manager', executable='spawner',
        arguments=[
            'joint_state_broadcaster', 'base_controller', 'arm_controller',
            '--controller-manager', '/controller_manager', '--controller-manager-timeout', '60',
            '--switch-timeout', '15', '--service-call-timeout', '20', '--activate-as-group',
        ],
        output='screen',
    )

    def check_spawner(event, _context):
        if event.returncode:
            return [Shutdown(reason='Controller activation failed')]
        return []

    return LaunchDescription([
        *(DeclareLaunchArgument(key, default_value=value) for key, value in defaults.items()),
        simulator,
        RegisterEventHandler(OnProcessExit(target_action=spawner, on_exit=check_spawner)),
        spawner,
    ])
