import os
import sys
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

from envs.snake_env import SnakeEnv

# Новая версия обучения змейки. Что поменялось по сравнению с train_snake_dqn.py
# (подробно и простыми словами — в ИЗМЕНЕНИЯ.md):
#   1) змейка видит свободное место: SnakeEnv(space_features=True), 14 признаков вместо 11
#   2) gamma 0.95 -> 0.99: ИИ ценит не только ближайшие награды, но и далёкие
#   3) PPO и 4 игры параллельно вместо DQN: качество то же, а учится быстрее
N_ENVS = 4              # сколько игр идёт одновременно
TOTAL_STEPS = 1_500_000  # всего ходов обучения (на 4 игры вместе), около 7 минут на процессоре
torch.set_num_threads(2)  # не занимать все ядра процессора


def evaluate(model, size, n_episodes=100):
    """100 игр на поле size×size, у всех одни и те же раскладки (сиды 1000..1099)."""
    env = SnakeEnv(size=size)
    scores = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=1000 + ep)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(int(action))
            done = term or trunc
        scores.append(info["score"])
    return float(np.mean(scores)), max(scores)


def watch(model, n_episodes=5):
    env = SnakeEnv(render_mode="human")
    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(int(action))
            done = term or trunc
        print(f"episode {ep + 1}: score {info['score']}")
    env.close()


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)

    # 4 игры на поле 13×13 идут одновременно, ИИ учится на всех сразу
    venv = make_vec_env(SnakeEnv, n_envs=N_ENVS, seed=0, vec_env_cls=DummyVecEnv,
                        env_kwargs=dict(size=13))
    model = PPO(
        "MlpPolicy",
        venv,
        learning_rate=3e-4,
        n_steps=1024,       # на каждую игру, x4 игры = 4096 ходов на одно обновление сети
        batch_size=256,
        n_epochs=10,
        gamma=0.99,         # было 0.95 у DQN
        gae_lambda=0.95,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=[128, 128]),
        tensorboard_log="logs",
        seed=0,
        verbose=1,
    )

    t0 = time.time()
    model.learn(total_timesteps=TOTAL_STEPS)
    minutes = (time.time() - t0) / 60
    model.save("models/snake_ppo")

    print(f"\ntraining time: {minutes:.1f} min")
    print("random baseline: mean score 0.1")
    for size in (10, 13):
        mean_score, best = evaluate(model, size)
        print(f"trained PPO, {size}x{size}: mean score {mean_score:.2f}, max {best}")

    if "--no-watch" not in sys.argv:
        watch(model)
