import os
import sys
import numpy as np
import pygame
from stable_baselines3 import DQN, PPO

from envs.snake_env import SnakeEnv

# Посмотреть, как играет змейка.
#   python watch_snake.py       новая версия (PPO + чувство свободного места)
#   python watch_snake.py old   старая версия (DQN, 11 признаков), чтобы сравнить глазами
N_GAMES = 5   # how many games to watch
FPS = 15      # moves per second (lower = slower)
OLD = "old" in sys.argv

path = "models/snake_dqn.zip" if OLD else "models/snake_ppo.zip"
if not os.path.exists(path):
    sys.exit(f"No trained model found ({path}). Run train_snake.py first.")

SnakeEnv.metadata["render_fps"] = FPS
model = DQN.load(path) if OLD else PPO.load(path)
env = SnakeEnv(render_mode="human", space_features=not OLD)
name = "old DQN" if OLD else "new PPO"

scores = []
for g in range(N_GAMES):
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(int(action))
        pygame.display.set_caption(f"Snake AI ({name}) - game {g + 1}/{N_GAMES} - score {info['score']}")
        done = terminated or truncated
    scores.append(info["score"])
    print(f"game {g + 1}: score {info['score']}")

print(f"\nmean {np.mean(scores):.1f}, best {max(scores)}")
env.close()
