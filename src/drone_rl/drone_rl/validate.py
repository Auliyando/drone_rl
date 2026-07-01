#!/usr/bin/env python3

import os
import sys
import rclpy
import numpy as np
from drone_rl.drone_env import DroneEnv

def main(args=None):
    if not rclpy.ok():
        rclpy.init(args=args)

    print("=" * 60)
    print("ROS2 Drone Reinforcement Learning: Validation / Evaluation")
    print("=" * 60)

    try:
        from stable_baselines3 import PPO
    except ImportError:
        print("\n[ERROR] stable-baselines3 is not installed or could not be found.")
        print("Please install stable-baselines3 and its dependencies:")
        print("    pip3 install stable-baselines3[extra] gymnasium")
        return

    # Check for model existence
    model_paths = [
        "models/drone_ppo_final.zip",
        "models/drone_ppo_interrupted.zip",
        "models/drone_ppo_checkpoint_10000_steps.zip"
    ]
    
    model_to_load = None
    for path in model_paths:
        if os.path.exists(path):
            model_to_load = path
            break

    if not model_to_load:
        print("\n[WARNING] No pre-trained model found under models/ directory.")
        print("You can specify a custom path or run train.py first.")
        print("Expected paths checked:")
        for path in model_paths:
            print(f"  - {path}")
        print("\nPress Ctrl+C to exit or enter the path to a trained model ZIP file:")
        try:
            user_path = input("Model path: ").strip()
            if os.path.exists(user_path):
                model_to_load = user_path
            else:
                print("Invalid model path. Exiting.")
                return
        except KeyboardInterrupt:
            return

    print(f"Loading model: {model_to_load}")
    try:
        model = PPO.load(model_to_load)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    # Initialize environment in evaluation mode
    # target_height = 2.0m, max_episode_steps = 300
    env = DroneEnv(target_height=2.0, max_episode_steps=300)

    num_episodes = 5
    print(f"Running validation for {num_episodes} episodes...")

    all_rewards = []
    
    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        episode_reward = 0.0
        step_count = 0
        
        # Tracking metrics
        distance_history = []
        height_dev_history = []
        tilt_history = []

        print(f"\n--- Episode {episode + 1} starting ---")

        while not (done or truncated):
            # Predict action from observation (deterministic=True for evaluation)
            action, _states = model.predict(obs, deterministic=True)
            
            # Step the environment
            obs, reward, done, truncated, info = env.step(action)
            
            episode_reward += reward
            step_count += 1

            # Log metrics
            distance_history.append(info["target_dist"])
            height_dev_history.append(abs(info["drone_height_dev"]))
            tilt_history.append(max(abs(info["drone_tilt_roll"]), abs(info["drone_tilt_pitch"])))

            if step_count % 30 == 0:
                drone_p = info["drone_pos"]
                target_p = info["target_pos"]
                print(f"  Step {step_count:3d} | Reward: {reward:6.2f} | Dist to Target: {info['target_dist']:5.2f}m | Drone Pos: [{drone_p[0]:.2f}, {drone_p[1]:.2f}, {drone_p[2]:.2f}] | Tilt R/P: {info['drone_tilt_roll']:.2f}/{info['drone_tilt_pitch']:.2f} rad")

        all_rewards.append(episode_reward)
        
        # Calculate summary statistics for this episode
        final_dist = info["target_dist"]
        max_tilt = max(tilt_history) if tilt_history else 0.0
        avg_height_err = np.mean(height_dev_history) if height_dev_history else 0.0

        print(f"Episode {episode + 1} Finished:")
        print(f"  Steps: {step_count}")
        print(f"  Total Reward: {episode_reward:.2f}")
        print(f"  Final Distance to Target: {final_dist:.2f} m")
        print(f"  Max Drone Roll/Pitch Tilt: {max_tilt:.2f} rad")
        print(f"  Average Drone Height Deviation: {avg_height_err:.2f} m")

    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    print(f"Episodes evaluated: {num_episodes}")
    print(f"Mean Reward: {np.mean(all_rewards):.2f} +/- {np.std(all_rewards):.2f}")
    print(f"Best Episode Reward: {np.max(all_rewards):.2f}")
    print(f"Worst Episode Reward: {np.min(all_rewards):.2f}")
    print("=" * 60)

    env.close()

if __name__ == '__main__':
    main()
