import numpy as np
import gymnasium as gym
from gymnasium import spaces


class MinesweeperEnv(gym.Env):
    """Minesweeper. Action = index of the cell to open (row * size + col).

    Observation (10, size, size), one-hot per cell:
      - channel 0: cell is closed
      - channel 1 + k: cell is open and has k neighbouring mines (k = 0..8)
    The first click and its neighbours are always safe.
    """

    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(self, size=9, mines=10, render_mode=None, cell=50):
        super().__init__()
        self.size = size
        self.n_mines = mines
        self.render_mode = render_mode
        self.cell = cell
        self.action_space = spaces.Discrete(size * size)
        # 10 channels: closed, open with 0..8 neighbouring mines
        self.observation_space = spaces.Box(
            0.0, 1.0, shape=(10, size, size), dtype=np.float32
        )
        self._screen = None
        self._clock = None
        self._font = None

    # ---------- game logic ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        n = self.size
        self.mine = np.zeros((n, n), dtype=bool)
        self.revealed = np.zeros((n, n), dtype=bool)
        self.counts = np.zeros((n, n), dtype=np.int8)
        self.first_move = True
        self.game_over = False
        self.steps = 0
        return self._obs(), {}

    def _place_mines(self, r, c):
        n = self.size
        forbidden = {(i, j) for i in range(r - 1, r + 2) for j in range(c - 1, c + 2)}
        candidates = [(i, j) for i in range(n) for j in range(n)
                      if (i, j) not in forbidden]
        picks = self.np_random.choice(len(candidates), size=self.n_mines, replace=False)
        for k in picks:
            i, j = candidates[int(k)]
            self.mine[i, j] = True
        for i in range(n):
            for j in range(n):
                block = self.mine[max(0, i - 1):i + 2, max(0, j - 1):j + 2]
                self.counts[i, j] = int(block.sum())

    def _reveal(self, r, c):
        n = self.size
        stack = [(r, c)]
        while stack:
            i, j = stack.pop()
            if self.revealed[i, j]:
                continue
            self.revealed[i, j] = True
            if self.counts[i, j] == 0:
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        a, b = i + di, j + dj
                        if 0 <= a < n and 0 <= b < n and not self.revealed[a, b]:
                            stack.append((a, b))

    def action_masks(self):
        """True for cells that are still closed (valid actions)."""
        return (~self.revealed).ravel()

    def step(self, action):
        n = self.size
        r, c = divmod(int(action), n)
        info = {"won": False}
        self.steps += 1
        terminated = False

        if self.revealed[r, c]:
            # invalid move (only possible for agents that ignore the mask)
            reward = -1.0
        else:
            was_first = self.first_move
            if was_first:
                self._place_mines(r, c)
                self.first_move = False

            if self.mine[r, c]:
                reward, terminated = -10.0, True
                self.game_over = True
            else:
                self._reveal(r, c)
                reward = 0.0 if was_first else 0.3
                if self.revealed.sum() == n * n - self.n_mines:
                    reward, terminated = 10.0, True
                    info["won"] = True
                    self.game_over = True

        truncated = (not terminated) and self.steps >= 4 * n * n

        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, terminated, truncated, info

    def _obs(self):
        obs = np.zeros((10, self.size, self.size), dtype=np.float32)
        obs[0] = ~self.revealed
        for k in range(9):
            obs[1 + k] = self.revealed & (self.counts == k)
        return obs

    # ---------- rendering ----------
    def render(self):
        if self.render_mode != "human":
            return
        import pygame
        n, c = self.size, self.cell
        if self._screen is None:
            pygame.init()
            self._screen = pygame.display.set_mode((n * c, n * c))
            self._font = pygame.font.SysFont(None, int(c * 0.7))
            self._clock = pygame.time.Clock()
        pygame.event.pump()
        self._screen.fill((60, 60, 60))
        colors = {1: (40, 80, 220), 2: (30, 140, 30), 3: (220, 40, 40), 4: (20, 20, 140)}
        for i in range(n):
            for j in range(n):
                rect = pygame.Rect(j * c + 1, i * c + 1, c - 2, c - 2)
                if self.revealed[i, j]:
                    pygame.draw.rect(self._screen, (205, 205, 205), rect)
                    k = int(self.counts[i, j])
                    if k > 0:
                        img = self._font.render(str(k), True, colors.get(k, (120, 0, 120)))
                        self._screen.blit(img, img.get_rect(center=rect.center))
                elif self.game_over and self.mine[i, j]:
                    pygame.draw.rect(self._screen, (220, 60, 60), rect)
                else:
                    pygame.draw.rect(self._screen, (120, 120, 120), rect)
        pygame.display.flip()
        self._clock.tick(self.metadata["render_fps"])
        if self.game_over:
            pygame.time.wait(1200)

    def close(self):
        if self._screen is not None:
            import pygame
            pygame.quit()
            self._screen = None


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env
    check_env(MinesweeperEnv(), warn=True)
    print("check_env: ok")

    # baseline: random agent that only picks closed cells
    env = MinesweeperEnv()
    wins, n_ep = 0, 500
    for ep in range(n_ep):
        env.reset(seed=ep)
        done = False
        while not done:
            mask = env.action_masks()
            action = int(env.np_random.choice(np.flatnonzero(mask)))
            _, _, term, trunc, info = env.step(action)
            done = term or trunc
        wins += info["won"]
    print(f"random (masked) agent: win rate {wins / n_ep:.1%}")
