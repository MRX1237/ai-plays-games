import sys
import time
import numpy as np
import torch
from stable_baselines3 import DQN, PPO

from envs.snake_env import SnakeEnv

# Сравнение «до и после» доработки змейки, одинаково для всех:
# 100 игр на полях 10×10 и 13×13, раскладки одни и те же (сиды 1000..1099).
#   до:    models/snake_dqn.zip  (DQN, 11 признаков)
#   после: models/snake_ppo.zip  (PPO, 14 признаков: + свободное место)
torch.set_num_threads(2)
N_GAMES = 100


def play(policy, size, space_features):
    env = SnakeEnv(size=size, space_features=space_features)
    scores = []
    for ep in range(N_GAMES):
        obs, _ = env.reset(seed=1000 + ep)
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(int(policy(obs, env)))
            done = term or trunc
        scores.append(info["score"])
    return np.mean(scores), max(scores)


if __name__ == "__main__":
    old = DQN.load("models/snake_dqn.zip", device="cpu")
    new = PPO.load("models/snake_ppo.zip", device="cpu")
    agents = [
        ("random agent", lambda o, e: e.action_space.sample(), True),
        ("before: DQN, 11 features", lambda o, e: old.predict(o, deterministic=True)[0], False),
        ("after:  PPO, 14 features", lambda o, e: new.predict(o, deterministic=True)[0], True),
    ]
    print(f"{'':28s}{'10x10 mean (max)':>20s}{'13x13 mean (max)':>20s}")
    for name, policy, sf in agents:
        t0 = time.time()
        cells = []
        for size in (10, 13):
            mean, best = play(policy, size, sf)
            cells.append(f"{mean:6.2f} ({best})")
        print(f"{name:28s}{cells[0]:>20s}{cells[1]:>20s}", flush=True)
