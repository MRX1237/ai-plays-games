import numpy as np
import gymnasium as gym
from gymnasium import spaces

# Level legend:  # solid block   ^ spikes (deadly)   G goal flag   S start   . empty
# Edit this map to make your own level! All rows must have the same length.
LEVEL = [
    "....................................................................",
    "....................................................................",
    "....................................................................",
    "....................................................................",
    "....................................................................",
    "....................................................................",
    "....................................................................",
    "...............................................##...................",
    "..........................##.................####...................",
    "..S................^......##.............^..#####...^....^.......G..",
    "############..####################...########################..#####",
    "############..####################...########################..#####",
]

TILE = 32      # pixels per tile (rendering only)
VIEW_W = 20    # tiles visible on screen

# physics, in tiles per step (30 steps = 1 second)
MOVE = 0.18        # horizontal speed
GRAVITY = 0.032
JUMP = 0.40        # jump speed -> jump height is about 2.5 tiles
MAX_FALL = 0.6
PW, PH = 0.7, 0.9  # player size in tiles

# what the agent sees: a window of tiles around the player
WIN_X = range(-1, 9)   # 10 columns: 1 behind, 8 ahead
WIN_Y = range(-3, 5)   # 8 rows: 3 above, 4 below

# actions: 0 nothing, 1 left, 2 right, 3 jump, 4 left+jump, 5 right+jump
ACTIONS = [(0, False), (-1, False), (1, False), (0, True), (-1, True), (1, True)]


def generate_level(rng, width=70):
    """Random level: flat ground with a random sequence of obstacles.

    Every obstacle is followed by a flat run-up, so any level is passable
    (pits <= 3 wide, walls <= 2 high, stairs <= 3 steps, 1-2 spikes in a row).
    """
    H = 12
    g = [["."] * width for _ in range(H)]
    for x in range(width):
        g[10][x] = g[11][x] = "#"
    g[9][2] = "S"
    goal_x = width - 4
    x = 8 + int(rng.integers(0, 4))
    while x < goal_x - 12:
        kind = ["pit", "spike", "wall", "stairs"][int(rng.integers(4))]
        if kind == "pit":
            w = int(rng.integers(2, 4))
            for c in range(x, x + w):
                g[10][c] = g[11][c] = "."
            x += w
            gap = 4
        elif kind == "spike":
            w = int(rng.integers(1, 3))
            for c in range(x, x + w):
                g[9][c] = "^"
            x += w
            gap = 4
        elif kind == "wall":
            h, w = int(rng.integers(1, 3)), int(rng.integers(1, 4))
            for c in range(x, x + w):
                for r in range(10 - h, 10):
                    g[r][c] = "#"
            x += w
            gap = 4
        else:  # stairs up, then a drop
            for k in range(1, int(rng.integers(1, 4)) + 1):
                w = int(rng.integers(1, 3))
                for c in range(x, x + w):
                    for r in range(10 - k, 10):
                        g[r][c] = "#"
                x += w
            gap = 5
        x += gap + int(rng.integers(0, 3))
    g[9][goal_x] = "G"
    return ["".join(row) for row in g]


class PlatformerEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, render_mode=None, max_steps=1500, random_levels=False):
        """random_levels=True: a new random level on every reset()."""
        super().__init__()
        self.random_levels = random_levels
        self._load(LEVEL)
        self.render_mode = render_mode
        self.max_steps = max_steps

        self.action_space = spaces.Discrete(len(ACTIONS))
        n_obs = 3 * len(WIN_X) * len(WIN_Y) + 5
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(n_obs,), dtype=np.float32)
        self._screen = None
        self._clock = None
        self.overlay = None  # optional function(surface) drawn on top of every frame

    # ---------- world ----------
    def _load(self, level):
        self.grid = level
        self.H = len(level)
        self.W = len(level[0])
        assert all(len(row) == self.W for row in level), "all level rows must have equal length"
        self.start = next((x, y) for y, row in enumerate(level)
                          for x, ch in enumerate(row) if ch == "S")

    def _tile(self, tx, ty):
        if tx < 0 or tx >= self.W:
            return "#"   # invisible walls on both sides
        if ty < 0 or ty >= self.H:
            return "."   # above and below the map is empty (below = you fall to death)
        return self.grid[ty][tx]

    def _touching(self, ch, inset=0.0):
        x0 = int(np.floor(self.x + inset))
        x1 = int(np.floor(self.x + PW - inset - 1e-6))
        y0 = int(np.floor(self.y))
        y1 = int(np.floor(self.y + PH - 1e-6))
        for ty in range(y0, y1 + 1):
            for tx in range(x0, x1 + 1):
                if self._tile(tx, ty) != ch:
                    continue
                if ch == "^" and self.y + PH <= ty + 0.5:
                    continue  # spikes only fill the lower half of their tile
                return True
        return False

    def _move_x(self, dx):
        self.x += dx
        if dx == 0:
            return
        top = int(np.floor(self.y))
        bottom = int(np.floor(self.y + PH - 1e-6))
        if dx > 0:
            tx = int(np.floor(self.x + PW))
            if any(self._tile(tx, ty) == "#" for ty in range(top, bottom + 1)):
                self.x = tx - PW - 1e-6
        else:
            tx = int(np.floor(self.x))
            if any(self._tile(tx, ty) == "#" for ty in range(top, bottom + 1)):
                self.x = tx + 1 + 1e-6

    def _move_y(self, dy):
        self.y += dy
        self.on_ground = False
        left = int(np.floor(self.x))
        right = int(np.floor(self.x + PW - 1e-6))
        if dy > 0:
            ty = int(np.floor(self.y + PH))
            if any(self._tile(tx, ty) == "#" for tx in range(left, right + 1)):
                self.y = ty - PH - 1e-6
                self.vy = 0.0
                self.on_ground = True
        elif dy < 0:
            ty = int(np.floor(self.y))
            if any(self._tile(tx, ty) == "#" for tx in range(left, right + 1)):
                self.y = ty + 1 + 1e-6
                self.vy = 0.0

    # ---------- gym API ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.random_levels:
            self._load(generate_level(self.np_random))
        elif self.grid is not LEVEL:
            self._load(LEVEL)
        sx, sy = self.start
        self.x = sx + (1 - PW) / 2
        self.y = sy + 1 - PH
        self.vx = 0.0
        self.vy = 0.0
        self.on_ground = True
        self.steps = 0
        self.best_x = self.x
        return self._obs(), {}

    def step(self, action):
        dirx, jump = ACTIONS[int(action)]
        self.vx = dirx * MOVE
        if jump and self.on_ground:
            self.vy = -JUMP
        self.vy = min(self.vy + GRAVITY, MAX_FALL)
        self._move_x(self.vx)
        self._move_y(self.vy)
        self.steps += 1

        reward = -0.01                      # small time penalty
        if self.x > self.best_x:            # reward only NEW progress to the right
            reward += self.x - self.best_x
            self.best_x = self.x

        terminated, won = False, False
        if self._touching("G"):
            reward += 20.0
            terminated, won = True, True
        elif self.y > self.H or self._touching("^", inset=0.15):
            reward -= 5.0
            terminated = True
        truncated = (not terminated) and self.steps >= self.max_steps

        if self.render_mode == "human":
            self.render()
        info = {"won": won, "progress": self.best_x / self.W}
        return self._obs(), reward, terminated, truncated, info

    def _obs(self):
        cx = int(np.floor(self.x + PW / 2))
        cy = int(np.floor(self.y + PH / 2))
        solid, spike, goal = [], [], []
        for dy in WIN_Y:
            for dx in WIN_X:
                t = self._tile(cx + dx, cy + dy)
                solid.append(t == "#")
                spike.append(t == "^")
                goal.append(t == "G")
        fx = ((self.x + PW / 2) - cx) * 2 - 1
        fy = ((self.y + PH / 2) - cy) * 2 - 1
        scalars = [self.vx / MOVE, self.vy / MAX_FALL, float(self.on_ground), fx, fy]
        return np.array(solid + spike + goal + scalars, dtype=np.float32)

    # ---------- rendering ----------
    def render(self):
        if self.render_mode != "human":
            return
        import pygame
        if self._screen is None:
            pygame.init()
            self._screen = pygame.display.set_mode((VIEW_W * TILE, self.H * TILE))
            pygame.display.set_caption("Platformer")
            self._clock = pygame.time.Clock()
        pygame.event.pump()

        s = self._screen
        cam = min(max(self.x - VIEW_W / 2, 0), self.W - VIEW_W)
        s.fill((135, 190, 235))
        for ty in range(self.H):
            for tx in range(int(cam), min(self.W, int(cam) + VIEW_W + 2)):
                t = self.grid[ty][tx]
                px, py = int((tx - cam) * TILE), ty * TILE
                if t == "#":
                    pygame.draw.rect(s, (110, 75, 45), (px, py, TILE, TILE))
                    if self._tile(tx, ty - 1) != "#":
                        pygame.draw.rect(s, (80, 170, 70), (px, py, TILE, 6))
                elif t == "^":
                    pygame.draw.polygon(s, (200, 200, 210), [
                        (px, py + TILE), (px + TILE // 2, py + TILE // 2), (px + TILE, py + TILE)])
                elif t == "G":
                    pygame.draw.rect(s, (240, 220, 80), (px + 14, py, 4, TILE))
                    pygame.draw.polygon(s, (220, 50, 50), [
                        (px + 18, py + 2), (px + 18, py + 14), (px + 32, py + 8)])
        pygame.draw.rect(s, (230, 80, 60), (
            int((self.x - cam) * TILE), int(self.y * TILE), int(PW * TILE), int(PH * TILE)))
        if self.overlay is not None:
            self.overlay(s)
        pygame.display.flip()
        self._clock.tick(self.metadata["render_fps"])

    def close(self):
        if self._screen is not None:
            import pygame
            pygame.quit()
            self._screen = None


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env
    check_env(PlatformerEnv(), warn=True)
    print("check_env: ok")

    # baseline: random agent
    env = PlatformerEnv()
    progress, wins = [], 0
    for ep in range(50):
        env.reset(seed=ep)
        done = False
        while not done:
            _, _, term, trunc, info = env.step(env.action_space.sample())
            done = term or trunc
        progress.append(info["progress"])
        wins += info["won"]
    print(f"random agent: mean progress {np.mean(progress):.1%}, wins {wins}/50")
