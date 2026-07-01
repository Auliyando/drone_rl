import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Empty as EmptyMsg

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import threading
import time
import math
import subprocess

class DroneEnv(gym.Env):
    """
    Gymnasium Environment for training a single drone using Reinforcement Learning
    to reach a randomized 3D target coordinate in Gazebo.
    """
    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(self, node_name="drone_target_env", target_height=2.0, max_episode_steps=300):
        super(DroneEnv, self).__init__()

        # RL Target and Episode parameters
        self.target_height = target_height
        self.max_episode_steps = max_episode_steps
        self.current_step = 0

        # Initial and Target positions
        self.model_init_pos = np.zeros(3, dtype=np.float32) # [x, y, z] of the drone model origin
        self.target_pos = np.zeros(3, dtype=np.float32)     # [x, y, z] absolute target location
        self.prev_dist = 0.0

        # Action Space: [vx, vy, vz, yaw_rate]
        # vx: forward/backward velocity (-1.0 to 1.5 m/s)
        # vy: lateral velocity (-1.0 to 1.0 m/s)
        # vz: vertical velocity (-1.0 to 1.0 m/s)
        # yaw_rate: angular velocity z (-1.0 to 1.0 rad/s)
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.5, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )

        # Observation Space:
        # - Drone state: 11 dimensions [y_abs, z_dev, roll, pitch, yaw, vx, vy, vz, wx, wy, wz]
        # - Target relative vector: 3 dimensions [dx, dy, dz]
        # Total = 14 dimensions
        obs_low = np.array([
            -10.0, -5.0, -np.pi, -np.pi, -np.pi, -5.0, -5.0, -5.0, -3.0, -3.0, -3.0,  # Drone
            -20.0, -20.0, -5.0                                                        # Target vector
        ], dtype=np.float32)
        
        obs_high = np.array([
            10.0, 5.0, np.pi, np.pi, np.pi, 5.0, 5.0, 5.0, 3.0, 3.0, 3.0,             # Drone
            20.0, 20.0, 5.0                                                           # Target vector
        ], dtype=np.float32)

        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

        # Initialize ROS 2
        if not rclpy.ok():
            rclpy.init()
        
        self.node = Node(node_name)
        self.lock = threading.Lock()

        # Telemetry storage
        self.latest_odom = None

        # ROS Publishers and Subscribers
        self.cmd_vel_pub = self.node.create_publisher(Twist, '/cmd_vel', 10)
        self.odom_sub = self.node.create_subscription(
            Odometry, 
            '/odom', 
            self._odom_callback, 
            10
        )
        
        # Reset Publisher
        self.reset_pub = self.node.create_publisher(EmptyMsg, '/reset_simulation', 10)

        # Threading for ROS 2 spin
        self.spin_thread = threading.Thread(target=self._spin_ros, daemon=True)
        self.spin_thread.start()

    def _spin_ros(self):
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(self.node)
        try:
            executor.spin()
        except Exception as e:
            self.node.get_logger().error(f"Executor spin failed: {e}")
        finally:
            executor.shutdown()

    def _odom_callback(self, msg):
        with self.lock:
            self.latest_odom = msg

    def _euler_from_quaternion(self, q):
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

    def _get_drone_absolute_position(self):
        """Helper to get drone absolute coordinates."""
        with self.lock:
            odom = self.latest_odom
        if odom is None:
            return np.array([self.model_init_pos[0], self.model_init_pos[1], 2.0 + self.model_init_pos[2]], dtype=np.float32)
        
        pos = odom.pose.pose.position
        return np.array([pos.x, pos.y, pos.z], dtype=np.float32)

    def _get_observation(self):
        """Builds combined observation vector [DroneState, TargetRelativeVector]."""
        with self.lock:
            odom = self.latest_odom

        if odom is None:
            return np.zeros(14, dtype=np.float32)

        pos = odom.pose.pose.position
        orient = odom.pose.pose.orientation
        lin_vel = odom.twist.twist.linear
        ang_vel = odom.twist.twist.angular

        roll, pitch, yaw = self._euler_from_quaternion(orient)

        # Absolute coordinates directly from odom
        abs_y = pos.y
        abs_z = pos.z
        z_dev = abs_z - self.target_pos[2]  # Deviation relative to the dynamic target height

        drone_state = np.array([
            abs_y,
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

        # Target relative coordinates
        drone_pos = self._get_drone_absolute_position()
        target_relative = self.target_pos - drone_pos

        obs = np.concatenate([drone_state, target_relative], dtype=np.float32)
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _call_set_pose(self, model_name, x, y, z):
        """Calls the Gazebo Sim set_pose service to position an entity."""
        req_str = f"name: \"{model_name}\", position: {{x: {x}, y: {y}, z: {z}}}, orientation: {{x: 0, y: 0, z: 0, w: 1}}"
        cmds = [
            f"/opt/ros/lyrical/opt/gz_tools_vendor/bin/gz service -s /world/empty/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --req '{req_str}'",
            f"gz service -s /world/empty/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --req '{req_str}'"
        ]
        
        for cmd in cmds:
            try:
                res = subprocess.run(cmd, shell=True, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if res.returncode == 0:
                    return True
            except Exception:
                continue
        return False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0

        # Command drone to stop and publish simulation reset to clear physics velocities
        self._send_command(0.0, 0.0, 0.0, 0.0)
        self.reset_pub.publish(EmptyMsg())
        time.sleep(0.3)

        # 1. Randomize Initial Position
        # Spawn in a region of [-4.0, 4.0] in X and Y, and keep initial Z displacement at 0.0 (starts at 2.0m height)
        x_init = np.random.uniform(-4.0, 4.0)
        y_init = np.random.uniform(-4.0, 4.0)
        z_init = np.random.uniform(-0.1, 0.1) # Small vertical randomization
        self.model_init_pos = np.array([x_init, y_init, z_init], dtype=np.float32)

        # 2. Randomize Target Coordinate
        # Place target at some distance (between 1.5m and 5.0m) away from the initial position
        while True:
            t_x = np.random.uniform(-5.0, 5.0)
            t_y = np.random.uniform(-5.0, 5.0)
            t_z = np.random.uniform(1.5, 3.0) # Height between 1.5m and 3.0m
            temp_target = np.array([t_x, t_y, t_z], dtype=np.float32)
            
            drone_start = np.array([x_init, y_init, z_init + 2.0], dtype=np.float32)
            if np.linalg.norm(temp_target - drone_start) >= 1.5:
                self.target_pos = temp_target
                break

        # Clear telemetry buffers
        with self.lock:
            self.latest_odom = None

        # Teleport Drone (starts at z=2.0m in SDF, teleporting to absolute world coordinates)
        self._call_set_pose("drone", x_init, y_init, 2.0 + z_init)
        
        # Teleport Target Marker (starts at z=3.0m in SDF, teleporting to absolute world coordinates)
        self._call_set_pose("target_marker", self.target_pos[0], self.target_pos[1], self.target_pos[2])

        # Wait for Gazebo to complete the teleport and publish fresh odom coordinates close to the teleport target
        start_wait = time.time()
        while True:
            with self.lock:
                odom = self.latest_odom
            if odom is not None:
                pos = odom.pose.pose.position
                # Check if absolute odom is within 0.5 meters of the teleport coordinate
                if abs(pos.x - x_init) < 0.5 and abs(pos.y - y_init) < 0.5:
                    break
            time.sleep(0.05)
            if time.time() - start_wait > 5.0:
                break

        # Calculate initial distance to target
        drone_pos = self._get_drone_absolute_position()
        self.prev_dist = np.linalg.norm(self.target_pos - drone_pos)
        
        # Initialize previous action to zero for smoothness penalty tracking
        self.prev_action = np.zeros(4, dtype=np.float32)

        self.node.get_logger().info(f"Target: [{self.target_pos[0]:.2f}, {self.target_pos[1]:.2f}, {self.target_pos[2]:.2f}] | Spawning at: [{drone_pos[0]:.2f}, {drone_pos[1]:.2f}, {drone_pos[2]:.2f}]")

        time.sleep(0.5)
        self._send_command(0.0, 0.0, 0.0, 0.0)

        obs = self._get_observation()
        info = {}
        return obs, info

    def _send_command(self, vx, vy, vz, yaw_rate):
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

        action = np.clip(action, self.action_space.low, self.action_space.high)
        vx, vy, vz, yaw_rate = action

        # Apply command
        self._send_command(vx, vy, vz, yaw_rate)

        # Wait for physics update (10Hz)
        time.sleep(0.1)

        # Get observations
        obs = self._get_observation()

        # Extract drone state
        abs_y = obs[0]
        z_dev = obs[1]
        roll = obs[2]
        pitch = obs[3]
        yaw = obs[4]
        
        drone_pos = self._get_drone_absolute_position()
        dist = np.linalg.norm(self.target_pos - drone_pos)

        # REWARD FORMULATION (TARGET GOAL ORIENTED)
        # 1. Progress reward: Positive if the drone moved closer to the target
        progress = self.prev_dist - dist
        progress_reward = 10.0 * progress
        
        # 2. Distance penalty: Encourage reaching the target faster
        dist_penalty = -0.05 * dist
        
        # 3. Attitude stability: Penalize aggressive tilting
        stability_penalty = -1.0 * (roll**2 + pitch**2)
        
        # 4. Heading alignment
        heading_penalty = -0.05 * (yaw ** 2)

        # 5. Control effort penalty
        action_penalty = -0.001 * np.sum(action ** 2)

        # 6. Smoothness penalty: Penalize high frequency action change rate (discourages shaking)
        action_diff = action - self.prev_action
        smoothness_penalty = -0.15 * np.sum(action_diff ** 2)

        reward = progress_reward + dist_penalty + stability_penalty + heading_penalty + action_penalty + smoothness_penalty
        
        # Save previous action and distance
        self.prev_action = action.copy()
        self.prev_dist = dist

        # Check conditions
        terminated = False
        truncated = False

        # TERMINATION CONDITIONS
        # 1. Target Reached (Success!)
        if dist < 0.25:
            terminated = True
            reward += 50.0  # Success bonus
            self.node.get_logger().info("SUCCESS: Drone reached the target coordinate!")

        # 2. Drone crashed to ground (altitude < 0.25m)
        elif drone_pos[2] < 0.25:
            terminated = True
            reward -= 30.0
            self.node.get_logger().info("Terminated: Drone crashed/grounded!")

        # 3. Drone tilted too far (unstable/flipped > 68 deg / 1.2 rad)
        elif abs(roll) > 1.2 or abs(pitch) > 1.2:
            terminated = True
            reward -= 20.0
            self.node.get_logger().info("Terminated: Drone flipped/unstable!")

        # 4. Out of bounds (e.g. drifted more than 10 meters from target region)
        elif abs(drone_pos[0]) > 10.0 or abs(drone_pos[1]) > 10.0 or drone_pos[2] > 6.0:
            terminated = True
            reward -= 20.0
            self.node.get_logger().info("Terminated: Drone flew out of bounds!")

        if self.current_step >= self.max_episode_steps:
            truncated = True

        info = {
            "target_dist": dist,
            "drone_drift_y": abs_y,
            "drone_height_dev": z_dev,
            "drone_tilt_roll": roll,
            "drone_tilt_pitch": pitch,
            "drone_pos": drone_pos,
            "target_pos": self.target_pos,
            "current_step": self.current_step
        }

        return obs, float(reward), terminated, truncated, info

    def close(self):
        self._send_command(0.0, 0.0, 0.0, 0.0)
        self.node.destroy_node()
        rclpy.shutdown()
