import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchSubstitution, LaunchArgument, PathJoinSubstitution
from launch_ros.actions import Node

def launch_setup(context, *args, **kwargs):
    # Package folders
    pkg_drone_rl = get_package_share_directory('drone_rl')

    # Path to the SDF world file
    world_path = os.path.join(pkg_drone_rl, 'worlds', 'empty_drone.sdf')

    # 1. Gazebo Sim Launch
    # We include the standard gazebo launch file from ros_gz_sim
    gz_sim_pkg = get_package_share_directory('ros_gz_sim')
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gz_sim_pkg, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={
            'gz_args': f'-r {world_path}'  # -r starts simulator running immediately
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
            '/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist',
            '/odom@nav_msgs/msg/Odometry@gz.msgs.Odometry',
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
        arguments=['0', '0', '0', '0', '0', '0', 'world', 'odom'],
        output='screen'
    )

    return [
        gz_sim,
        bridge_node,
        static_tf
    ]

def generate_description():
    return LaunchDescription([
        OpaqueFunction(function=launch_setup)
    ])
