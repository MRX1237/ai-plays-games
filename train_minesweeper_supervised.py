import os
import time
import numpy as np
import torch
import torch.nn as nn

from envs.minesweeper_env import MinesweeperEnv

SIZE, MINES = 9, 10


# ---------------------------------------------------------------- data
def make_dataset(n_games, seed0=100_000):
    """Play n_games and record (visible board, true mine map, closed mask) after every move.

    The generator peeks at the mines only to keep each game going with a random SAFE move,
    so the boards cover every stage of a game. The network never sees the mines as input:
    it only gets the visible board and has to predict where the mines are.
    """
    env = MinesweeperEnv(SIZE, MINES)
    rng = np.random.default_rng(seed0)
    X, Y, M = [], [], []
    for g in range(n_games):
        obs, _ = env.reset(seed=seed0 + g)
        done = False
        while not done:
            if env.first_move:
                cell = int(rng.integers(SIZE * SIZE))
            else:
                X.append(obs.astype(np.uint8))
                Y.append(env.mine.astype(np.uint8))
                M.append((~env.revealed).astype(np.uint8))
                safe = np.flatnonzero(((~env.revealed) & (~env.mine)).ravel())
                cell = int(rng.choice(safe))
            obs, _, term, trunc, _ = env.step(cell)
            done = term or trunc
    return np.stack(X), np.stack(Y), np.stack(M)


# ---------------------------------------------------------------- model
class MineNet(nn.Module):
    """Fully convolutional: outputs one logit per cell = 'there is a mine here'."""

    def __init__(self, in_channels=10, width=64, depth=5):
        super().__init__()
        layers, c = [], in_channels
        for _ in range(depth):
            layers += [nn.Conv2d(c, width, 3, padding=1), nn.ReLU()]
            c = width
        layers.append(nn.Conv2d(c, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)  # (batch, size, size)


# ---------------------------------------------------------------- play
@torch.no_grad()
def choose_action(model, obs, mask):
    """Open the closed cell with the lowest predicted mine probability."""
    logits = model(torch.from_numpy(obs).float().unsqueeze(0))[0].flatten().numpy()
    logits = np.where(mask, logits, np.inf)
    return int(np.argmin(logits))


def play(model, env, seed):
    obs, _ = env.reset(seed=seed)
    done = False
    first = True
    while not done:
        if first:  # nothing is visible yet, so just open the middle
            action = (SIZE // 2) * SIZE + SIZE // 2
            first = False
        else:
            action = choose_action(model, obs, env.action_masks())
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc
    return info["won"]


def win_rate(model, n_episodes=500):
    env = MinesweeperEnv(SIZE, MINES)
    return sum(play(model, env, 1000 + k) for k in range(n_episodes)) / n_episodes


def random_win_rate(n_episodes=500):
    env = MinesweeperEnv(SIZE, MINES)
    wins = 0
    for k in range(n_episodes):
        env.reset(seed=1000 + k)
        done = False
        while not done:
            action = int(env.np_random.choice(np.flatnonzero(env.action_masks())))
            _, _, term, trunc, info = env.step(action)
            done = term or trunc
        wins += info["won"]
    return wins / n_episodes


# ---------------------------------------------------------------- main
def main(n_games=20_000, epochs=10, n_eval=500, watch=True):
    os.makedirs("models", exist_ok=True)
    torch.manual_seed(0)

    t0 = time.time()
    X, Y, M = make_dataset(n_games)
    print(f"dataset: {len(X):,} board states from {n_games:,} games ({time.time() - t0:.0f}s)")

    split = int(len(X) * 0.9)
    model = MineNet()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    def batch_loss(idx):
        xb = torch.from_numpy(X[idx]).float()
        yb = torch.from_numpy(Y[idx]).float()
        mb = torch.from_numpy(M[idx]).float()
        loss = (bce(model(xb), yb) * mb).sum() / mb.sum()  # only closed cells count
        return loss

    for epoch in range(epochs):
        model.train()
        perm = np.random.permutation(split)
        total = 0.0
        for k in range(0, split, 512):
            idx = perm[k:k + 512]
            loss = batch_loss(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val = np.mean([batch_loss(np.arange(k, min(k + 2048, len(X)))).item()
                           for k in range(split, len(X), 2048)])
        print(f"epoch {epoch + 1}/{epochs}: train loss {total / split:.4f}, val loss {val:.4f}"
              f" ({time.time() - t0:.0f}s)")

    torch.save(model.state_dict(), "models/minesweeper_supervised.pt")
    model.eval()

    print(f"\nrandom agent (only closed cells): win rate {random_win_rate(n_eval):.1%}")
    print(f"trained CNN:                      win rate {win_rate(model, n_eval):.1%}")

    if watch:
        watch_env = MinesweeperEnv(SIZE, MINES, render_mode="human")
        for g in range(5):
            won = play(model, watch_env, seed=g)
            print(f"game {g + 1}: {'WIN' if won else 'lose'}")
        watch_env.close()


if __name__ == "__main__":
    main()
