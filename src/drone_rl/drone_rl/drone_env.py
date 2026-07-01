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
    Gymnasium Environment for training 4 drones in a cooperative Multi-Agent Reinforcement Learning
    scheme to deliver a central cargo box while balancing it.
    """
    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(self, node_name="drone_marl_env", target_height=2.0, max_episode_steps=300):
        super(DroneEnv, self).__init__()

        # RL Target parameters
        self.target_height = target_height
        self.max_episode_steps = max_episode_steps
        self.current_step = 0
        self.num_agents = 4

        # Action Space: Concatenated actions for all 4 drones (16 dimensions)
        # Each drone: [vx (forward), vy (lateral), vz (vertical), yaw_rate]
        # Low/high bounds are tiled for 4 agents
        single_action_low = np.array([0.0, -0.5, -0.5, -0.5], dtype=np.float32)
        single_action_high = np.array([1.5, 0.5, 0.5, 0.5], dtype=np.float32)
        
        self.action_space = spaces.Box(
            low=np.tile(single_action_low, self.num_agents),
            high=np.tile(single_action_high, self.num_agents),
            dtype=np.float32
        )

        # Observation Space: Concatenated observations for 4 drones + 1 cargo box (55 dimensions)
        # State vector per entity: [y, z - target_z, roll, pitch, yaw, vx, vy, vz, wx, wy, wz]
        single_obs_low = np.array([-10.0, -5.0, -np.pi, -np.pi, -np.pi, -5.0, -5.0, -5.0, -3.0, -3.0, -3.0], dtype=np.float32)
        single_obs_high = np.array([10.0, 5.0, np.pi, np.pi, np.pi, 5.0, 5.0, 5.0, 3.0, 3.0, 3.0], dtype=np.float32)
        
        self.observation_space = spaces.Box(
            low=np.tile(single_obs_low, self.num_agents + 1),
            high=np.tile(single_obs_high, self.num_agents + 1),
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
            
            # Use default capture in callback lambda to select the right index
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
        
        # Gazebo Reset Publisher (since reset is bridged as a topic, not a service)
        from std_msgs.msg import Empty as EmptyMsg
        self.reset_pub = self.node.create_publisher(EmptyMsg, '/reset_simulation', 10)

        # Threading for ROS 2 spin
        self.spin_thread = threading.Thread(target=self._spin_ros, daemon=True)
        self.spin_thread.start()

    def _is_gz_sim(self):
        return True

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

    def _get_entity_state(self, odom, initial_z=0.0):
        """Extracts observations from an Odometry message."""
        if odom is None:
            return np.zeros(11, dtype=np.float32)

        pos = odom.pose.pose.position
        orient = odom.pose.pose.orientation
        lin_vel = odom.twist.twist.linear
        ang_vel = odom.twist.twist.angular

        roll, pitch, yaw = self._euler_from_quaternion(orient)

        y_dev = pos.y
        
        # Absolute height is the initial SDF height plus the relative displacement from odom
        absolute_z = initial_z + pos.z
        z_dev = absolute_z - self.target_height

        return np.array([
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

    def _get_observation(self):
        """Builds combined observation vector for all entities."""
        obs_list = []
        
        with self.lock:
            # 1. Append Drones observations (44 dimensions)
            # Drones start at Z=2.65 in the SDF
            for idx in range(self.num_agents):
                obs_list.append(self._get_entity_state(self.latest_drones_odom[idx], initial_z=2.65))
            
            # 2. Append Cargo observations (11 dimensions)
            # Cargo box starts at Z=2.0 in the SDF
            obs_list.append(self._get_entity_state(self.latest_cargo_odom, initial_z=2.0))

        obs = np.concatenate(obs_list, dtype=np.float32)
        return np.clip(obs, self.observation_space.low, self.observation_space.high)

    def _call_reset_service(self):
        # Instead of calling the full world reset which crashes Gazebo Sim's ODE solver,
        # we manually reset the pose of the cargo_delivery_system model to (0, 0, 0)
        # using the Gazebo set_pose service.
        import subprocess
        req_str = "name: \"cargo_delivery_system\", position: {x: 0.0, y: 0.0, z: 0.0}, orientation: {x: 0, y: 0, z: 0, w: 1}"
        cmds = [
            f"/opt/ros/lyrical/opt/gz_tools_vendor/bin/gz service -s /world/empty/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --req '{req_str}'",
            f"gz service -s /world/empty/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --req '{req_str}'"
        ]
        
        success = False
        for cmd in cmds:
            try:
                res = subprocess.run(
                    cmd,
                    shell=True,
                    check=False,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE
                )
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

        # Command all drones to stop before reset
        self._send_marl_commands(np.zeros(16, dtype=np.float32))
        time.sleep(0.1)

        # Clear telemetry storage before reset to ensure we get fresh messages
        with self.lock:
            self.latest_cargo_odom = None
            self.latest_drones_odom = [None] * self.num_agents

        # Call gazebo reset service
        self._call_reset_service()

        # Wait for new, valid odometry messages to arrive
        self.node.get_logger().info("Waiting for fresh odometry messages...")
        start_wait = time.time()
        while True:
            with self.lock:
                if self.latest_cargo_odom is not None and all(o is not None for o in self.latest_drones_odom):
                    break
            time.sleep(0.05)
            # Timeout fallback if simulator is not running/publishing
            if time.time() - start_wait > 5.0:
                self.node.get_logger().warning("Timeout waiting for odometry, using fallback values.")
                break

        # Wait for simulator to stabilize
        time.sleep(0.6)
        
        self._send_marl_commands(np.zeros(16, dtype=np.float32))

        obs = self._get_observation()
        info = {}
        return obs, info

    def _send_marl_commands(self, action):
        """Sends command velocities to each individual drone."""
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

        # Clip actions to space bounds
        action = np.clip(action, self.action_space.low, self.action_space.high)

        # Apply commands to all 4 drones
        self._send_marl_commands(action)

        # Wait for physics simulation to step (10Hz)
        time.sleep(0.1)

        # Retrieve new states
        obs = self._get_observation()

        # Extract cargo state (final 11 components of observation vector)
        cargo_idx = self.num_agents * 11
        cargo_y_dev = obs[cargo_idx + 0]
        cargo_z_dev = obs[cargo_idx + 1]
        cargo_roll = obs[cargo_idx + 2]
        cargo_pitch = obs[cargo_idx + 3]
        cargo_yaw = obs[cargo_idx + 4]
        cargo_vx = obs[cargo_idx + 5]

        # REWARD FORMULATION (MARL COOPERATIVE BALANCING AND TRANSPORTATION)
        # 1. Encourage Cargo Forward Progress
        progress_reward = 2.0 * cargo_vx
        
        # 2. Penalty for Cargo Lateral Path Deviation
        drift_penalty = -4.0 * (cargo_y_dev ** 2)
        
        # 3. Penalty for Cargo Altitude Deviation
        height_penalty = -4.0 * (cargo_z_dev ** 2)
        
        # 4. Balancing Penalty: Cargo roll/pitch angles (tilt/wobbling box)
        # This is CRITICAL. High roll/pitch means the box is unbalanced.
        balance_penalty = -10.0 * (cargo_roll**2 + cargo_pitch**2)
        heading_penalty = -1.0 * (cargo_yaw ** 2)

        # 5. Small penalty for active control effort (to encourage smooth inputs)
        action_penalty = -0.01 * np.sum(action ** 2)

        reward = progress_reward + drift_penalty + height_penalty + balance_penalty + heading_penalty + action_penalty

        # Check conditions
        terminated = False
        truncated = False

        # TERMINATION CONDITIONS
        # 1. Cargo Box Crashes to ground (z < 0.15m)
        cargo_pos_z = cargo_z_dev + self.target_height
        if cargo_pos_z < 0.15:
            terminated = True
            reward -= 100.0
            self.node.get_logger().info("Terminated: Cargo box dropped/crashed!")

        # 2. Cargo Box Tilts too much (unbalanced/flipped cargo box > 45 degrees / 0.8 rad)
        elif abs(cargo_roll) > 0.8 or abs(cargo_pitch) > 0.8:
            terminated = True
            reward -= 80.0
            self.node.get_logger().info("Terminated: Cargo spilled / Box unbalanced!")

        # 3. Cargo Box drifted too far laterally
        elif abs(cargo_y_dev) > 3.0:
            terminated = True
            reward -= 50.0
            self.node.get_logger().info("Terminated: Cargo drifted too far laterally!")

        # 4. Any drone crashed or went unstable
        else:
            for idx in range(self.num_agents):
                d_offset = idx * 11
                d_z = obs[d_offset + 1] + self.target_height
                d_roll = obs[d_offset + 2]
                d_pitch = obs[d_offset + 3]
                
                if d_z < 0.18:
                    terminated = True
                    reward -= 50.0
                    self.node.get_logger().info(f"Terminated: Drone {idx} crashed!")
                    break
                elif abs(d_roll) > 1.2 or abs(d_pitch) > 1.2:
                    terminated = True
                    reward -= 40.0
                    self.node.get_logger().info(f"Terminated: Drone {idx} flipped/unstable!")
                    break

        # Truncation check
        if self.current_step >= self.max_episode_steps:
            truncated = True

        info = {
            "cargo_velocity": cargo_vx,
            "cargo_drift": cargo_y_dev,
            "cargo_height_dev": cargo_z_dev,
            "cargo_tilt_roll": cargo_roll,
            "cargo_tilt_pitch": cargo_pitch,
            "current_step": self.current_step
        }

        return obs, float(reward), terminated, truncated, info

    def close(self):
        # Stop all drones
        self._send_marl_commands(np.zeros(16, dtype=np.float32))
        self.node.destroy_node()
        rclpy.shutdown()
