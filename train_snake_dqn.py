import os
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from envs.snake_env import SnakeEnv

# СТАРАЯ версия обучения змейки (DQN, 11 признаков). Оставлена для сравнения «до и после».
# Новая версия: train_snake.py


def evaluate(model, n_episodes=100):
    env = SnakeEnv(space_features=False)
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
    env = SnakeEnv(render_mode="human", space_features=False)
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

    env = Monitor(SnakeEnv(space_features=False))
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=1e-3,
        buffer_size=100_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=0.95,
        train_freq=4,
        target_update_interval=500,
        exploration_fraction=0.3,
        exploration_final_eps=0.02,
        policy_kwargs=dict(net_arch=[128, 128]),
        tensorboard_log="logs",
        seed=0,
        verbose=1,
    )

    model.learn(total_timesteps=150_000)
    model.save("models/snake_dqn")

    mean_score, best = evaluate(model)
    print(f"\nrandom baseline: mean score 0.19")
    print(f"trained DQN:     mean score {mean_score:.2f}, max {best}")

    watch(model)
