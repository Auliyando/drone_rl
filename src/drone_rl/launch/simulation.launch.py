import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, OpaqueFunction, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

def launch_setup(context, *args, **kwargs):
    # Package folders
    pkg_drone_rl = get_package_share_directory('drone_rl')

    # Add models directory to Gazebo Sim resource paths
    models_dir = os.path.join(pkg_drone_rl, 'models')
    for env_var in ['GZ_SIM_RESOURCE_PATH', 'IGN_GAZEBO_RESOURCE_PATH']:
        if env_var in os.environ:
            os.environ[env_var] = f"{models_dir}:{os.environ[env_var]}"
        else:
            os.environ[env_var] = models_dir

    # Path to the SDF world file
    world_path = os.path.join(pkg_drone_rl, 'worlds', 'empty_drone.sdf')

    # Read headless parameter (default: false)
    headless = context.launch_configurations.get('headless', 'false')
    gz_mode = '-s' if headless.lower() == 'true' else ''

    # 1. Gazebo Sim Launch
    # We include the standard gazebo launch file from ros_gz_sim
    gz_sim_pkg = get_package_share_directory('ros_gz_sim')
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gz_sim_pkg, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={
            'gz_args': f'-r {gz_mode} {world_path}'.strip()  # -r starts simulator running immediately, -s runs headless
        }.items(),
    )

    # 2. ROS-Gazebo Bridge (ros_gz_bridge)
    # Bridges communication topics between ROS2 and Gazebo Sim:
    # - /cmd_vel: Twist commands to control drone linear/angular velocity
    # - /odom: Odometry output containing position and velocity updates
    # - /clock: Sync simulation time with ROS 2 clock
    bridge_node = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/drone_0/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist',
            '/drone_0/odom@nav_msgs/msg/Odometry@gz.msgs.Odometry',
            '/drone_1/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist',
            '/drone_1/odom@nav_msgs/msg/Odometry@gz.msgs.Odometry',
            '/drone_2/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist',
            '/drone_2/odom@nav_msgs/msg/Odometry@gz.msgs.Odometry',
            '/drone_3/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist',
            '/drone_3/odom@nav_msgs/msg/Odometry@gz.msgs.Odometry',
            '/cargo/odom@nav_msgs/msg/Odometry@gz.msgs.Odometry',
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/world/empty/control/state@gz.msgs.WorldState[gz.msgs.WorldState',
            '/world/empty/control/reset@std_msgs/msg/Empty]gz.msgs.Empty'
        ],
        remappings=[
            ('/world/empty/control/reset', '/reset_simulation')
        ],
        output='screen'
    )

    # 3. TF static transforms (optional helper for TF visualization)
    static_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        arguments=[
            '--x', '0', '--y', '0', '--z', '0',
            '--roll', '0', '--pitch', '0', '--yaw', '0',
            '--frame-id', 'world',
            '--child-frame-id', 'odom'
        ],
        output='screen'
    )

    return [
        gz_sim,
        bridge_node,
        static_tf
    ]

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'headless',
            default_value='false',
            description='Run Gazebo in headless mode (no GUI/Window)'
        ),
        OpaqueFunction(function=launch_setup)
    ])
