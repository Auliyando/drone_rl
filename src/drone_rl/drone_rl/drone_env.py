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
    Gymnasium Environment for training 4 drones in a cooperative MARL scheme
    to deliver a central cargo box to a randomized target coordinate while balancing it.
    """
    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(self, node_name="drone_marl_env", target_height=2.0, max_episode_steps=300):
        super(DroneEnv, self).__init__()

        # RL Target and Episode parameters
        self.target_height = target_height
        self.max_episode_steps = max_episode_steps
        self.current_step = 0
        self.num_agents = 4

        # Initial and Target positions
        self.model_init_pos = np.zeros(3, dtype=np.float32) # [x, y, z] of the model base origin
        self.target_pos = np.zeros(3, dtype=np.float32)     # [x, y, z] absolute target location
        self.prev_dist = 0.0

        # Action Space: Concatenated actions for all 4 drones (16 dimensions)
        # Each drone: [vx, vy, vz, yaw_rate]
        single_action_low = np.array([0.0, -0.5, -0.5, -0.5], dtype=np.float32)
        single_action_high = np.array([1.5, 0.5, 0.5, 0.5], dtype=np.float32)
        
        self.action_space = spaces.Box(
            low=np.tile(single_action_low, self.num_agents),
            high=np.tile(single_action_high, self.num_agents),
            dtype=np.float32
        )

        # Observation Space:
        # - 4 Drones * 11 dims = 44 dimensions
        # - 1 Cargo * 11 dims = 11 dimensions
        # - 1 Relative target vector * 3 dims = 3 dimensions
        # Total = 58 dimensions
        single_obs_low = np.array([-10.0, -5.0, -np.pi, -np.pi, -np.pi, -5.0, -5.0, -5.0, -3.0, -3.0, -3.0], dtype=np.float32)
        single_obs_high = np.array([10.0, 5.0, np.pi, np.pi, np.pi, 5.0, 5.0, 5.0, 3.0, 3.0, 3.0], dtype=np.float32)
        
        # Relative target vector bounds
        target_low = np.array([-20.0, -20.0, -5.0], dtype=np.float32)
        target_high = np.array([20.0, 20.0, 5.0], dtype=np.float32)

        self.observation_space = spaces.Box(
            low=np.concatenate([np.tile(single_obs_low, self.num_agents + 1), target_low]),
            high=np.concatenate([np.tile(single_obs_high, self.num_agents + 1), target_high]),
            dtype=np.float32
        )

        # Initialize ROS 2
        if not rclpy.ok():
            rclpy.init()
        
        self.node = Node(node_name)
        self.lock = threading.Lock()

        # Telemetry storage
        self.latest_drones_odom = [None] * self.num_agents
        self.latest_cargo_odom = None

        # ROS Publishers and Subscribers
        self.cmd_vel_pubs = []
        self.odom_subs = []
        for i in range(self.num_agents):
            pub = self.node.create_publisher(Twist, f'/drone_{i}/cmd_vel', 10)
            self.cmd_vel_pubs.append(pub)
            
            sub = self.node.create_subscription(
                Odometry, 
                f'/drone_{i}/odom', 
                lambda msg, idx=i: self._drone_odom_callback(msg, idx), 
                10
            )
            self.odom_subs.append(sub)
        
        # Cargo Box Subscriber
        self.cargo_sub = self.node.create_subscription(
            Odometry,
            '/cargo/odom',
            self._cargo_odom_callback,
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

    def _drone_odom_callback(self, msg, idx):
        with self.lock:
            self.latest_drones_odom[idx] = msg

    def _cargo_odom_callback(self, msg):
        with self.lock:
            self.latest_cargo_odom = msg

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

    def _get_entity_state(self, odom, initial_x=0.0, initial_y=0.0, initial_z=0.0):
        """Extracts observations from an Odometry message using absolute offsets."""
        if odom is None:
            return np.zeros(11, dtype=np.float32)

        pos = odom.pose.pose.position
        orient = odom.pose.pose.orientation
        lin_vel = odom.twist.twist.linear
        ang_vel = odom.twist.twist.angular

        roll, pitch, yaw = self._euler_from_quaternion(orient)

        # Absolute coordinates relative to world origin
        abs_y = initial_y + pos.y
        abs_z = initial_z + pos.z
        
        # Express vertical state relative to target height
        z_dev = abs_z - self.target_height

        return np.array([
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

    def _get_cargo_absolute_position(self):
        """Helper to get cargo absolute coordinates."""
        with self.lock:
            odom = self.latest_cargo_odom
        if odom is None:
            return np.array([self.model_init_pos[0], self.model_init_pos[1], self.model_init_pos[2] + 2.0], dtype=np.float32)
        
        pos = odom.pose.pose.position
        return np.array([
            self.model_init_pos[0] + pos.x,
            self.model_init_pos[1] + pos.y,
            self.model_init_pos[2] + 2.0 + pos.z
        ], dtype=np.float32)

    def _get_observation(self):
        """Builds combined observation vector [Drones, Cargo, TargetRelativeVector]."""
        obs_list = []
        
        # Absolute origin offsets for this episode
        init_x, init_y, init_z = self.model_init_pos

        with self.lock:
            # 1. Append Drones observations (44 dimensions)
            # Local offset: drone X/Y as defined in SDF, Z = init_z + 2.65
            drone_local_offsets = [
                (0.2, 0.2),    # Drone 0
                (0.2, -0.2),   # Drone 1
                (-0.2, -0.2),  # Drone 2
                (-0.2, 0.2)    # Drone 3
            ]
            for idx in range(self.num_agents):
                lx, ly = drone_local_offsets[idx]
                obs_list.append(self._get_entity_state(
                    self.latest_drones_odom[idx],
                    initial_x=init_x + lx,
                    initial_y=init_y + ly,
                    initial_z=init_z + 2.65
                ))
            
            # 2. Append Cargo observations (11 dimensions)
            # Cargo center: init_z + 2.0
            obs_list.append(self._get_entity_state(
                self.latest_cargo_odom,
                initial_x=init_x,
                initial_y=init_y,
                initial_z=init_z + 2.0
            ))

        # 3. Append target relative coordinates (3 dimensions)
        cargo_pos = self._get_cargo_absolute_position()
        target_relative = self.target_pos - cargo_pos

        obs = np.concatenate(obs_list + [target_relative], dtype=np.float32)
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _call_reset_service(self, x, y, z):
        """Calls the Gazebo Sim set_pose service to position the model at startup."""
        req_str = f"name: \"cargo_delivery_system\", position: {{x: {x}, y: {y}, z: {z}}}, orientation: {{x: 0, y: 0, z: 0, w: 1}}"
        cmds = [
            f"/opt/ros/lyrical/opt/gz_tools_vendor/bin/gz service -s /world/empty/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --req '{req_str}'",
            f"gz service -s /world/empty/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --req '{req_str}'"
        ]
        
        success = False
        for cmd in cmds:
            try:
                res = subprocess.run(cmd, shell=True, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if res.returncode == 0:
                    success = True
                    break
            except Exception:
                continue
        
        time.sleep(0.2)
        return success

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0

        # Command all drones to stop
        self._send_marl_commands(np.zeros(16, dtype=np.float32))
        time.sleep(0.1)

        # 1. Randomize Initial Position
        # Spawn in a region of [-2.0, 2.0] in X and Y, and keep initial Z displacement at 0.0 (starts at 2.0m height)
        x_init = np.random.uniform(-2.0, 2.0)
        y_init = np.random.uniform(-2.0, 2.0)
        z_init = np.random.uniform(-0.1, 0.1) # Small vertical randomization
        self.model_init_pos = np.array([x_init, y_init, z_init], dtype=np.float32)

        # 2. Randomize Target Coordinate
        # We place the target at some distance (between 2m and 4m) away from the initial position
        while True:
            t_x = np.random.uniform(-5.0, 5.0)
            t_y = np.random.uniform(-5.0, 5.0)
            t_z = np.random.uniform(1.8, 2.5) # Maintain safe cargo target height
            temp_target = np.array([t_x, t_y, t_z], dtype=np.float32)
            
            # Initial cargo position is [x_init, y_init, z_init + 2.0]
            cargo_start = np.array([x_init, y_init, z_init + 2.0], dtype=np.float32)
            if np.linalg.norm(temp_target - cargo_start) >= 1.5:
                self.target_pos = temp_target
                break

        # Clear telemetry buffers before reset
        with self.lock:
            self.latest_cargo_odom = None
            self.latest_drones_odom = [None] * self.num_agents

        # Set model position in Gazebo
        self._call_reset_service(x_init, y_init, z_init)

        # Wait for Gazebo to complete the teleport and publish fresh, valid odom messages
        start_wait = time.time()
        while True:
            with self.lock:
                if self.latest_cargo_odom is not None and all(o is not None for o in self.latest_drones_odom):
                    break
            time.sleep(0.05)
            if time.time() - start_wait > 5.0:
                break

        # Calculate initial distance to target *after* spawning at new position
        cargo_pos = self._get_cargo_absolute_position()
        self.prev_dist = np.linalg.norm(self.target_pos - cargo_pos)

        self.node.get_logger().info(f"Target: [{self.target_pos[0]:.2f}, {self.target_pos[1]:.2f}, {self.target_pos[2]:.2f}] | Spawning at: [{cargo_pos[0]:.2f}, {cargo_pos[1]:.2f}, {cargo_pos[2]:.2f}]")

        time.sleep(0.6)
        
        self._send_marl_commands(np.zeros(16, dtype=np.float32))

        obs = self._get_observation()
        info = {}
        return obs, info

    def _send_marl_commands(self, action):
        for i in range(self.num_agents):
            idx = i * 4
            msg = Twist()
            msg.linear.x = float(action[idx])
            msg.linear.y = float(action[idx+1])
            msg.linear.z = float(action[idx+2])
            msg.angular.x = 0.0
            msg.angular.y = 0.0
            msg.angular.z = float(action[idx+3])
            self.cmd_vel_pubs[i].publish(msg)

    def step(self, action):
        self.current_step += 1

        action = np.clip(action, self.action_space.low, self.action_space.high)

        # Apply commands
        self._send_marl_commands(action)

        # Wait for physics update (10Hz)
        time.sleep(0.1)

        # Get observations
        obs = self._get_observation()

        # Extract cargo state
        cargo_idx = self.num_agents * 11
        cargo_y_abs = obs[cargo_idx + 0]
        cargo_z_dev = obs[cargo_idx + 1]
        cargo_roll = obs[cargo_idx + 2]
        cargo_pitch = obs[cargo_idx + 3]
        cargo_yaw = obs[cargo_idx + 4]
        
        cargo_pos = self._get_cargo_absolute_position()
        dist = np.linalg.norm(self.target_pos - cargo_pos)

        # REWARD FORMULATION (TARGET GOAL ORIENTED)
        # 1. Progress reward: Positive if the drone moved closer to the target
        progress = self.prev_dist - dist
        progress_reward = 30.0 * progress
        
        # 2. Distance penalty: Encourage reaching the target faster
        dist_penalty = -1.0 * dist
        
        # 3. Balancing penalty: Heavy penalty for cargo box wobbling/tilting
        balance_penalty = -15.0 * (cargo_roll**2 + cargo_pitch**2)
        
        # 4. Height deviation penalty (encouraging staying close to target height relative to target coordinate)
        height_penalty = -2.0 * (cargo_z_dev ** 2)

        # 5. Control effort penalty
        action_penalty = -0.01 * np.sum(action ** 2)

        reward = progress_reward + dist_penalty + balance_penalty + height_penalty + action_penalty
        self.prev_dist = dist

        # Check conditions
        terminated = False
        truncated = False

        # TERMINATION CONDITIONS
        # 1. Target Reached (Success!)
        if dist < 0.25:
            terminated = True
            reward += 300.0  # Massive success bonus
            self.node.get_logger().info("SUCCESS: Cargo box reached the target coordinate!")

        # 2. Cargo box dropped too low (crash)
        elif cargo_pos[2] < 0.25:
            terminated = True
            reward -= 150.0
            self.node.get_logger().info("Terminated: Cargo box dropped/crashed!")

        # 3. Cargo box tilted/wobbled too far (> 45 deg / 0.8 rad)
        elif abs(cargo_roll) > 0.8 or abs(cargo_pitch) > 0.8:
            terminated = True
            reward -= 100.0
            self.node.get_logger().info("Terminated: Cargo box tilted/flipped!")

        # 4. Out of bounds (e.g. drifted more than 10 meters from target region)
        elif abs(cargo_pos[0]) > 10.0 or abs(cargo_pos[1]) > 10.0 or cargo_pos[2] > 6.0:
            terminated = True
            reward -= 80.0
            self.node.get_logger().info("Terminated: System flew out of bounds!")

        # 5. Any individual drone crashed
        else:
            for idx in range(self.num_agents):
                d_offset = idx * 11
                d_z = obs[d_offset + 1] + self.target_height
                d_roll = obs[d_offset + 2]
                d_pitch = obs[d_offset + 3]
                
                if d_z < 0.25:
                    terminated = True
                    reward -= 80.0
                    self.node.get_logger().info(f"Terminated: Drone {idx} crashed!")
                    break
                elif abs(d_roll) > 1.2 or abs(d_pitch) > 1.2:
                    terminated = True
                    reward -= 50.0
                    self.node.get_logger().info(f"Terminated: Drone {idx} flipped/unstable!")
                    break

        if self.current_step >= self.max_episode_steps:
            truncated = True

        info = {
            "target_dist": dist,
            "cargo_drift_y": cargo_y_abs,
            "cargo_height_dev": cargo_z_dev,
            "cargo_tilt_roll": cargo_roll,
            "cargo_tilt_pitch": cargo_pitch,
            "cargo_pos": cargo_pos,
            "target_pos": self.target_pos,
            "current_step": self.current_step
        }

        return obs, float(reward), terminated, truncated, info

    def close(self):
        self._send_marl_commands(np.zeros(16, dtype=np.float32))
        self.node.destroy_node()
        rclpy.shutdown()
