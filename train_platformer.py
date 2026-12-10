import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

from envs.platformer_env import PlatformerEnv

STEPS_PER_ROUND = 200_000
ROUNDS = 3  # total 600k steps; the model is saved and evaluated after every round


def run_episode(model, env, seed=None):
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(int(action))
        done = term or trunc
    return info


def evaluate(model, n_episodes=30):
    env = PlatformerEnv()
    infos = [run_episode(model, env, seed=1000 + k) for k in range(n_episodes)]
    return np.mean([i["won"] for i in infos]), np.mean([i["progress"] for i in infos])


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)

    venv = make_vec_env(PlatformerEnv, n_envs=8, seed=0, vec_env_cls=DummyVecEnv)
    model = PPO(
        "MlpPolicy",
        venv,
        learning_rate=3e-4,
        n_steps=512,        # per env, x8 envs = 4096 steps per update
        batch_size=512,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log="logs",
        seed=0,
        verbose=1,
    )

    for i in range(ROUNDS):
        model.learn(total_timesteps=STEPS_PER_ROUND, reset_num_timesteps=False)
        model.save("models/platformer_ppo")
        win, prog = evaluate(model)
        print(f"\n=== after {(i + 1) * STEPS_PER_ROUND:,} steps: "
              f"win rate {win:.0%}, mean progress {prog:.0%} ===\n")

    # watch 5 runs
    watch_env = PlatformerEnv(render_mode="human")
    for g in range(5):
        info = run_episode(model, watch_env)
        print(f"run {g + 1}: {'WIN' if info['won'] else 'dead'}, progress {info['progress']:.0%}")
    watch_env.close()
