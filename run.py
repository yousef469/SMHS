#!/usr/bin/env python3
import sys
import os
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)


def main():
    parser = argparse.ArgumentParser(description="HABITAT — Closed-Loop Mars Habitat AI")
    parser.add_argument("command", nargs="?", default="demo",
                        choices=["train", "demo", "test_env"],
                        help="Command to run")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Number of training epochs")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume training from checkpoint")

    args = parser.parse_args()

    if args.command == "test_env":
        from sim.environment import HabitatEnv
        import numpy as np

        env = HabitatEnv(seed=42)
        obs = env.reset()
        print("=== HABITAT Environment Test ===")
        print(f"Observation dim: {len(obs)}")
        total_reward = 0.0
        from config import OBS_KEYS, ACTION_KEYS

        for i in range(3000):
            o2 = obs[0]
            co2 = obs[1]
            temp = obs[3]
            batt = obs[5]

            oga = 1.0 if o2 < 150 else (0.5 if o2 < 170 else 0.0)
            sabatier = 1.0 if co2 > 8 else (0.5 if co2 > 4 else 0.0)
            scrubber = min(1.0, co2 / 5.0)
            heater = min(1.0, max(0.0, (20.0 - temp) / 20.0))
            isru = 1.0 if batt > 50 and co2 < 10 else 0.0

            action = np.array([oga, sabatier, scrubber, heater, isru, 0.0], dtype=np.float32)
            obs, reward, done, info = env.step(action)
            total_reward += reward

            if i % 1000 == 0:
                env.render()
            if done:
                print(f"Done at step {i}: deaths={info['deaths']}")
                break

        print(f"Total reward: {total_reward:.1f}")
        print(f"Survived: {i * 5 / 60:.1f} hours / {i * 5 / 60 / 24.65:.1f} sols")
        print(f"Final CO2: {obs[1]:.1f} mbar, Temp: {obs[3]:.1f}C")

    elif args.command == "train":
        from agent.train import train
        epochs = args.epochs or 200
        train(resume_path=args.resume, num_epochs=epochs)

    elif args.command == "demo":
        from agent.train import run_demo
        run_demo(args.checkpoint)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
