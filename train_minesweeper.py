import os
import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.monitor import Monitor

from envs.minesweeper_env import MinesweeperEnv

SIZE, MINES = 6, 5


def play(model, env, seed):
    """Play one game. model=None -> random agent that picks only closed cells."""
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        mask = env.action_masks()
        if model is None:
            action = int(np.random.choice(np.flatnonzero(mask)))
        else:
            action, _ = model.predict(obs, action_masks=mask, deterministic=True)
        obs, r, term, trunc, info = env.step(int(action))
        done = term or trunc
    return info["won"]


def win_rate(model, n_episodes=500):
    env = MinesweeperEnv(SIZE, MINES)
    wins = sum(play(model, env, 1000 + ep) for ep in range(n_episodes))
    return wins / n_episodes


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)

    env = Monitor(MinesweeperEnv(SIZE, MINES))
    model = MaskablePPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        gamma=0.99,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log="logs",
        seed=0,
        verbose=1,
    )
    model.learn(total_timesteps=300_000)
    model.save("models/minesweeper_ppo")

    print(f"\nrandom (masked) agent: win rate {win_rate(None):.1%}")
    print(f"trained PPO:           win rate {win_rate(model):.1%}")

    # watch 5 games
    watch_env = MinesweeperEnv(SIZE, MINES, render_mode="human")
    for g in range(5):
        won = play(model, watch_env, seed=g)
        print(f"game {g + 1}: {'WIN' if won else 'lose'}")
    watch_env.close()
