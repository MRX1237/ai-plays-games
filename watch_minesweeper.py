import torch

from envs.minesweeper_env import MinesweeperEnv
from train_minesweeper_supervised import MineNet, play, SIZE, MINES

N_GAMES = 10   # how many games to watch
FPS = 3        # moves per second (lower = slower)

model = MineNet()
model.load_state_dict(torch.load("models/minesweeper_supervised.pt"))
model.eval()

MinesweeperEnv.metadata["render_fps"] = FPS
env = MinesweeperEnv(SIZE, MINES, render_mode="human")

wins = 0
for g in range(N_GAMES):
    won = play(model, env, seed=None)  # random board every time
    wins += int(won)
    print(f"game {g + 1}: {'WIN' if won else 'lose'}")

print(f"\n{wins}/{N_GAMES} wins")
env.close()
