import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_srvs.srv import Empty

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import threading
import time
import math

class DroneEnv(gym.Env):
    """
    Gymnasium Environment for training a drone to fly straight in ROS2 and Gazebo.
    """
    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(self, node_name="drone_rl_env", target_height=2.0, max_episode_steps=200):
        super(DroneEnv, self).__init__()

        # RL Target parameters
        self.target_height = target_height
        self.max_episode_steps = max_episode_steps
        self.current_step = 0

        # Action Space: [vx, vy, vz, yaw_rate]
        # vx: forward velocity (0.0 to 1.5 m/s) - we want it to fly straight forward
        # vy: lateral velocity (-0.5 to 0.5 m/s) - used to correct drift
        # vz: vertical velocity (-0.5 to 0.5 m/s) - used to maintain height
        # yaw_rate: angular velocity z (-0.5 to 0.5 rad/s) - used to maintain heading
        self.action_space = spaces.Box(
            low=np.array([0.0, -0.5, -0.5, -0.5], dtype=np.float32),
            high=np.array([1.5, 0.5, 0.5, 0.5], dtype=np.float32),
            dtype=np.float32
        )

        # Observation Space:
        # [y_deviation, z_deviation, roll, pitch, yaw, vx, vy, vz, wx, wy, wz]
        # bounds are set to reasonable physics limits
        self.observation_space = spaces.Box(
            low=np.array([-10.0, -5.0, -np.pi, -np.pi, -np.pi, -5.0, -5.0, -5.0, -3.0, -3.0, -3.0], dtype=np.float32),
            high=np.array([10.0, 5.0, np.pi, np.pi, np.pi, 5.0, 5.0, 5.0, 3.0, 3.0, 3.0], dtype=np.float32),
            dtype=np.float32
        )

        # Initialize ROS 2
        if not rclpy.ok():
            rclpy.init()
        
        self.node = Node(node_name)
        
        # ROS Publishers and Subscribers
        self.cmd_vel_pub = self.node.create_publisher(Twist, '/cmd_vel', 10)
        self.odom_sub = self.node.create_subscription(
            Odometry, 
            '/odom', 
            self._odom_callback, 
            10
        )
        
        # Gazebo Reset Client
        self.reset_client = self.node.create_client(Empty, '/world/empty/control/reset' if self._is_gz_sim() else '/gazebo/reset_simulation')
        self.reset_service_alternative = self.node.create_client(Empty, '/reset_simulation')

        # Threading for ROS 2 spin
        self.latest_odom = None
        self.odom_lock = threading.Lock()
        self.spin_thread = threading.Thread(target=self._spin_ros, daemon=True)
        self.spin_thread.start()

    def _is_gz_sim(self):
        # Place-holder helper to detect Gazebo Sim (Ignition) vs Classic.
        # We can dynamically fallback, but setting it as default is safe.
        return True

    def _spin_ros(self):
        """Spins the ROS 2 node in a background thread."""
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(self.node)
        try:
            executor.spin()
        except Exception as e:
            self.node.get_logger().error(f"Executor spin failed: {e}")
        finally:
            executor.shutdown()

    def _odom_callback(self, msg):
        """Callback for Odometry messages from Gazebo."""
        with self.odom_lock:
            self.latest_odom = msg

    def _euler_from_quaternion(self, q):
        """Converts quaternion to Euler angles (roll, pitch, yaw)."""
        x, y, z, w = q.x, q.y, q.z, q.w
        t0 = +2.0 * (w * x + y * z)
        t1 = +1.0 - 2.0 * (x * x + y * y)
        roll = math.atan2(t0, t1)

        t2 = +2.0 * (w * y - z * x)
        t2 = +1.0 if t2 > +1.0 else t2
        t2 = -1.0 if t2 < -1.0 else t2
        pitch = math.asin(t2)

        t3 = +2.0 * (w * z + x * y)
        t4 = +1.0 - 2.0 * (y * y + z * z)
        yaw = math.atan2(t3, t4)

        return roll, pitch, yaw

    def _get_observation(self):
        """Extracts and formats observation state from latest odometry."""
        with self.odom_lock:
            odom = self.latest_odom

        if odom is None:
            # Fallback to zeros if odom hasn't been received yet
            return np.zeros(11, dtype=np.float32)

        pos = odom.pose.pose.position
        orient = odom.pose.pose.orientation
        lin_vel = odom.twist.twist.linear
        ang_vel = odom.twist.twist.angular

        roll, pitch, yaw = self._euler_from_quaternion(orient)

        # y_deviation: Y coordinate (offset from straight line X)
        y_dev = pos.y
        # z_deviation: offset from target height
        z_dev = pos.z - self.target_height

        obs = np.array([
            y_dev,
            z_dev,
            roll,
            pitch,
            yaw,
            lin_vel.x,
            lin_vel.y,
            lin_vel.z,
            ang_vel.x,
            ang_vel.y,
            ang_vel.z
        ], dtype=np.float32)

        # Clip values to fit in observation space
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _call_reset_service(self):
        """Tries to call available simulation reset services."""
        # Find which reset client is available and call it
        req = Empty.Request()
        for client in [self.reset_client, self.reset_service_alternative]:
            if client.wait_for_service(timeout_sec=0.1):
                future = client.call_async(req)
                # Wait briefly for execution
                time.sleep(0.2)
                return True
        return False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0

        # Command drone to stop before resetting
        self._send_command(0.0, 0.0, 0.0, 0.0)
        time.sleep(0.1)

        # Call simulation reset service
        self._call_reset_service()

        # Wait for a fresh odometry reading after reset
        time.sleep(0.5)
        
        # Make sure we cleared any remaining velocity commands
        self._send_command(0.0, 0.0, 0.0, 0.0)

        obs = self._get_observation()
        info = {}
        return obs, info

    def _send_command(self, vx, vy, vz, yaw_rate):
        """Publishes twist commands to cmd_vel."""
        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.linear.z = float(vz)
        msg.angular.x = 0.0
        msg.angular.y = 0.0
        msg.angular.z = float(yaw_rate)
        self.cmd_vel_pub.publish(msg)

    def step(self, action):
        self.current_step += 1

        # Clip actions to space range just in case
        action = np.clip(action, self.action_space.low, self.action_space.high)
        vx, vy, vz, yaw_rate = action

        # Apply action
        self._send_command(vx, vy, vz, yaw_rate)

        # Wait for the physics engine to step (frequency: 10Hz)
        time.sleep(0.1)

        # Get updated observation
        obs = self._get_observation()

        # Calculate reward
        y_dev = obs[0]
        z_dev = obs[1]
        yaw = obs[4]
        vx_current = obs[5]

        # Reward formulation for flying straight along the X axis:
        # 1. High reward for progress along X (vx_current)
        # 2. Penalty for drift along Y (deviation from straight line)
        # 3. Penalty for drift along Z (deviation from target height)
        # 4. Penalty for yaw deviation (we want it pointing straight along X)
        
        progress_reward = vx_current
        drift_penalty = -2.0 * (y_dev ** 2)
        height_penalty = -2.0 * (z_dev ** 2)
        heading_penalty = -1.0 * (yaw ** 2)
        action_penalty = -0.05 * (vy**2 + vz**2 + yaw_rate**2) # Penalize aggressive actions

        reward = progress_reward + drift_penalty + height_penalty + heading_penalty + action_penalty

        # Check conditions
        terminated = False
        truncated = False

        # Termination conditions:
        # - Crashed / Too low (e.g., Z < 0.2m)
        # - Too high (Z > 5.0m)
        # - Drifted too far left or right (Y > 3.0m or Y < -3.0m)
        # - Flipped (pitch/roll exceeds 60 degrees / approx 1.0 rad)
        pos_z = obs[1] + self.target_height
        roll = obs[2]
        pitch = obs[3]

        if pos_z < 0.2:
            terminated = True
            reward -= 50.0  # Big penalty for crash
            self.node.get_logger().info("Terminated: Drone crashed/grounded!")
        elif pos_z > 5.0:
            terminated = True
            reward -= 10.0
            self.node.get_logger().info("Terminated: Drone flew too high!")
        elif abs(y_dev) > 3.0:
            terminated = True
            reward -= 20.0
            self.node.get_logger().info("Terminated: Drone strayed too far laterally!")
        elif abs(roll) > 1.0 or abs(pitch) > 1.0:
            terminated = True
            reward -= 30.0
            self.node.get_logger().info("Terminated: Drone flipped/unstable!")

        # Truncation condition:
        # - Maximum episode steps reached
        if self.current_step >= self.max_episode_steps:
            truncated = True

        info = {
            "x_velocity": vx_current,
            "lateral_drift": y_dev,
            "height_deviation": z_dev,
            "current_step": self.current_step
        }

        return obs, float(reward), terminated, truncated, info

    def close(self):
        # Stop drone
        self._send_command(0.0, 0.0, 0.0, 0.0)
        # Destroys Node
        self.node.destroy_node()
        rclpy.shutdown()
