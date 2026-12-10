import os
import sys
import numpy as np
import pygame
from stable_baselines3 import DQN

from envs.snake_env import SnakeEnv

N_GAMES = 5   # how many games to watch
FPS = 15      # moves per second (lower = slower)

if not os.path.exists("models/snake_dqn.zip"):
    sys.exit("No trained model found. Run train_snake.py first.")

SnakeEnv.metadata["render_fps"] = FPS
model = DQN.load("models/snake_dqn")
env = SnakeEnv(render_mode="human")

scores = []
for g in range(N_GAMES):
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(int(action))
        pygame.display.set_caption(f"Snake AI - game {g + 1}/{N_GAMES} - score {info['score']}")
        done = terminated or truncated
    scores.append(info["score"])
    print(f"game {g + 1}: score {info['score']}")

print(f"\nmean {np.mean(scores):.1f}, best {max(scores)}")
env.close()
