# ROS2 & Gazebo Drone Reinforcement Learning Project

This project implements a Reinforcement Learning (RL) workspace to train a drone to fly in a straight line inside the Gazebo simulation environment using ROS 2 and Gymnasium (with Stable-Baselines3).

## Project Structure

```text
drone_rl_ws/
├── README.md               # Setup, compilation, training, and validation instructions
└── src/
    └── drone_rl/
        ├── package.xml     # ROS2 package dependencies
        ├── setup.py        # Python package installer and entry point declaration
        ├── setup.cfg       # Executable installation paths
        ├── resource/
        │   └── drone_rl    # Colcon marker file
        ├── drone_rl/
        │   ├── __init__.py
        │   ├── drone_env.py # Gymnasium environment wrapping ROS2 interfaces
        │   ├── train.py     # Training script using Stable-Baselines3 (PPO)
        │   └── validate.py  # Performance evaluator using trained policy
        ├── launch/
        │   └── simulation.launch.py # Launches Gazebo world and the ROS-Gazebo bridge
        ├── config/
        │   └── rl_params.yaml # Tunable reward weights and hyperparameters
        └── worlds/
            └── empty_drone.sdf # Gazebo Sim world definition with drone model
```

---

## Prerequisites

Before running, ensure you have installed:
1. **ROS2** (Humble, Jazzy, or Lyrical) and the corresponding **Gazebo Sim** (Fortress, Harmonic, or Garden).
2. **ROS 2 Gazebo Bridge**:
   ```bash
   sudo apt-get install ros-$ROS_DISTRO-ros-gz
   ```
3. **Python Reinforcement Learning packages**:
   ```bash
   pip3 install stable-baselines3[extra] gymnasium tensorboard
   ```

---

## Setup & Compilation

Build the workspace using `colcon`:

```bash
# Navigate to the workspace root
cd ~/drone_rl_ws

# Build the package
colcon build --packages-select drone_rl

# Source the overlay
source install/setup.bash
```

---

## How to Run

### Step 1: Launch the Gazebo Simulation
In a terminal, start the Gazebo simulator, ground plane, drone model, and the ROS 2 communication bridge:

```bash
source ~/drone_rl_ws/install/setup.bash
ros2 launch drone_rl simulation.launch.py
```
*Note: The simulation will start in a running state. Make sure Gazebo is running.*

### Step 2: Run Training (Reinforcement Learning)
Open a new terminal, source the workspace, and launch the training script:

```bash
source ~/drone_rl_ws/install/setup.bash
# Run training using ROS2 command
ros2 run drone_rl train
# Or execute the Python script directly
python3 src/drone_rl/drone_rl/train.py
```
*The script creates a log directory (`./logs/`) and a model directory (`./models/`). You can observe the drone in Gazebo learning to adjust its velocities to fly straight.*

To view learning curves in real-time, open another terminal and run:
```bash
tensorboard --logdir ./logs/tb_logs/
```

### Step 3: Run Validation (Testing the Policy)
Once the model is trained (saves checkpoints under `models/`), evaluate how well the drone flies:

```bash
source ~/drone_rl_ws/install/setup.bash
# Run validation
ros2 run drone_rl validate
# Or execute the Python script directly
python3 src/drone_rl/drone_rl/validate.py
```
This runs the drone for 5 evaluation episodes using the deterministic policy, outputs performance telemetry (drift, velocity, tracking error), and measures overall flight success.
