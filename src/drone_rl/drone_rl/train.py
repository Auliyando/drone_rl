#!/usr/bin/env python3

import os
import sys
import rclpy
from drone_rl.drone_env import DroneEnv

def main(args=None):
    # Initialize ROS2 context for the main thread if needed
    if not rclpy.ok():
        rclpy.init(args=args)

    print("=" * 60)
    print("ROS2 Drone Reinforcement Learning: Training Session")
    print("=" * 60)

    try:
        import stable_baselines3
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.callbacks import CheckpointCallback
    except ImportError:
        print("\n[ERROR] stable-baselines3 is not installed or could not be found.")
        print("Please install stable-baselines3 and its dependencies:")
        print("    pip3 install stable-baselines3[extra] gymnasium tensorboard")
        print("\nOnce installed, source your workspace and run this node again.\n")
        return

    # Create directories for models and logs
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # Initialize Environment
    # target_height = 2.0m, max_episode_steps = 300
    env = DroneEnv(target_height=2.0, max_episode_steps=300)
    env = Monitor(env, filename="logs/drone_train_monitor.csv")

    # Define PPO Agent
    # We use MLP (Multi-Layer Perceptron) policy
    # Hyperparameters tuned for simple continuous control:
    # - learning_rate: 3e-4 (standard Adam LR)
    # - n_steps: 2048 (number of steps to run for each environment per update)
    # - batch_size: 64 (minibatch size)
    # - n_epochs: 10 (number of epochs when optimizing the surrogate loss)
    # - gamma: 0.99 (discount factor)
    # Check for existing checkpoints to resume training
    latest_checkpoint = None
    checkpoint_files = []
    if os.path.exists("models"):
        checkpoint_files = [
            f for f in os.listdir("models") 
            if f.endswith(".zip") and ("checkpoint" in f or "interrupted" in f or "final" in f)
        ]
    
    if checkpoint_files:
        # Sort by modification time to get the newest file
        checkpoint_files.sort(key=lambda x: os.path.getmtime(os.path.join("models", x)), reverse=True)
        latest_checkpoint = os.path.join("models", checkpoint_files[0])

    if latest_checkpoint:
        print(f"\nFound existing checkpoint: {latest_checkpoint}")
        print("Resuming training from this model...")
        model = PPO.load(latest_checkpoint, env=env)
    else:
        print("\nNo existing checkpoint found. Starting training from scratch...")
        policy_kwargs = dict(net_arch=dict(pi=[128, 128], vf=[128, 128]))
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            verbose=1,
            policy_kwargs=policy_kwargs,
            tensorboard_log="./logs/tb_logs/"
        )

    # Create a checkpoint callback to save the model periodically
    checkpoint_callback = CheckpointCallback(
        save_freq=10000, 
        save_path="./models/",
        name_prefix="drone_ppo_checkpoint"
    )

    # Total training timesteps
    total_timesteps = 100000
    print(f"Starting training for {total_timesteps} steps...")
    print("You can monitor progress in Tensorboard using: tensorboard --logdir ./logs/tb_logs/")

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=checkpoint_callback,
            progress_bar=True
        )
        print("Training complete! Saving final model...")
        model.save("models/drone_ppo_final")
        print("Model saved to models/drone_ppo_final.zip")
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving current model checkpoint...")
        model.save("models/drone_ppo_interrupted")
        print("Model saved to models/drone_ppo_interrupted.zip")
    finally:
        env.close()

if __name__ == '__main__':
    main()
