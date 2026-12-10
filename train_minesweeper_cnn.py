import os
import numpy as np
import torch
import torch.nn as nn
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv

from envs.minesweeper_env import MinesweeperEnv

SIZE, MINES = 6, 5
STEPS_PER_ROUND = 500_000
ROUNDS = 3  # total = 1.5M steps; the model is saved and evaluated after each round


class GridCNN(BaseFeaturesExtractor):
    """Small CNN: looks at the board as a picture, so 'local logic' is shared by all cells."""

    def __init__(self, observation_space: spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        channels = observation_space.shape[0]
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            sample = torch.as_tensor(observation_space.sample()[None]).float()
            n_flat = self.cnn(sample).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flat, features_dim), nn.ReLU())

    def forward(self, obs):
        return self.linear(self.cnn(obs))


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

    venv = make_vec_env(
        lambda: MinesweeperEnv(SIZE, MINES), n_envs=8, seed=0, vec_env_cls=DummyVecEnv
    )
    model = MaskablePPO(
        "MlpPolicy",  # the actual network is our CNN below
        venv,
        learning_rate=3e-4,
        n_steps=256,  # per env, x8 envs = 2048 steps per update
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.01,
        policy_kwargs=dict(
            features_extractor_class=GridCNN,
            features_extractor_kwargs=dict(features_dim=256),
            net_arch=[128],
        ),
        tensorboard_log="logs",
        seed=0,
        verbose=1,
    )

    print(f"random (masked) agent: win rate {win_rate(None):.1%}")

    for i in range(ROUNDS):
        model.learn(total_timesteps=STEPS_PER_ROUND, reset_num_timesteps=False)
        model.save("models/minesweeper_cnn")
        done_steps = (i + 1) * STEPS_PER_ROUND
        print(f"\n=== after {done_steps:,} steps: win rate {win_rate(model):.1%} ===\n")

    # watch 5 games
    watch_env = MinesweeperEnv(SIZE, MINES, render_mode="human")
    for g in range(5):
        won = play(model, watch_env, seed=g)
        print(f"game {g + 1}: {'WIN' if won else 'lose'}")
    watch_env.close()
