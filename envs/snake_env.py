import numpy as np
import gymnasium as gym
from gymnasium import spaces

# направления: 0 вверх, 1 вправо, 2 вниз, 3 влево
DIRS = [(0, -1), (1, 0), (0, 1), (-1, 0)]


class SnakeEnv(gym.Env):
    """Змейка. Действия относительные: 0 прямо, 1 направо, 2 налево.

    space_features=True  (новая версия): к 11 признакам добавлены ещё 3 —
        «сколько свободного места останется, если пойти прямо / направо / налево».
    space_features=False (старая версия): только 11 признаков, как было раньше.
        Нужна, чтобы проверить старую модель models/snake_dqn.zip.
    """

    metadata = {"render_modes": ["human"], "render_fps": 15}

    def __init__(self, size=13, render_mode=None, cell=30, space_features=True):
        super().__init__()
        self.size = size
        self.render_mode = render_mode
        self.cell = cell
        self.space_features = space_features
        self.action_space = spaces.Discrete(3)
        # 3 опасности + 4 направления + 4 положения еды = 11 признаков
        # (+ 3 признака свободного места в новой версии = 14)
        n_obs = 14 if space_features else 11
        self.observation_space = spaces.Box(0.0, 1.0, shape=(n_obs,), dtype=np.float32)
        self._screen = None
        self._clock = None

    # ---------- логика игры ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mid = self.size // 2
        self.direction = 1
        self.snake = [(mid, mid), (mid - 1, mid), (mid - 2, mid)]
        self.score = 0
        self.steps_since_food = 0
        self._place_food()
        return self._obs(), {}

    def _place_food(self):
        free = [(x, y) for x in range(self.size) for y in range(self.size)
                if (x, y) not in self.snake]
        self.food = free[int(self.np_random.integers(len(free)))]

    def _collides(self, p):
        x, y = p
        out = x < 0 or y < 0 or x >= self.size or y >= self.size
        return out or p in self.snake[:-1]

    def _free_space(self, start):
        """Какая доля свободного поля будет доступна, если голова встанет на клетку start.

        Это «заливка», как ведро с краской в Paint: от клетки start расходимся
        во все стороны, пока не упрёмся в стены или в тело змейки, и считаем клетки.
        1.0 — доступно всё свободное поле, 0.1 — тупик (змейка сама себя заперла).
        """
        if self._collides(start):
            return 0.0
        body = set(self.snake[:-1])  # хвост на следующем ходу уедет, его клетка освободится
        seen = {start}
        stack = [start]
        while stack:
            x, y = stack.pop()
            for dx, dy in DIRS:
                p = (x + dx, y + dy)
                if (0 <= p[0] < self.size and 0 <= p[1] < self.size
                        and p not in body and p not in seen):
                    seen.add(p)
                    stack.append(p)
        free = self.size * self.size - len(body)  # все клетки, не занятые телом
        return len(seen) / free

    def _dist(self, p):
        return abs(p[0] - self.food[0]) + abs(p[1] - self.food[1])

    def step(self, action):
        if action == 1:
            self.direction = (self.direction + 1) % 4
        elif action == 2:
            self.direction = (self.direction - 1) % 4

        head = self.snake[0]
        dx, dy = DIRS[self.direction]
        new_head = (head[0] + dx, head[1] + dy)
        old_dist = self._dist(head)
        self.steps_since_food += 1
        reward, terminated, truncated = 0.0, False, False

        if self._collides(new_head):
            reward, terminated = -10.0, True
        else:
            self.snake.insert(0, new_head)
            if new_head == self.food:
                reward = 10.0
                self.score += 1
                self.steps_since_food = 0
                if len(self.snake) == self.size ** 2:
                    terminated = True  # победа: поле заполнено
                else:
                    self._place_food()
            else:
                self.snake.pop()
                reward = 0.1 if self._dist(new_head) < old_dist else -0.1
            # защита от бесконечного кружения
            if self.steps_since_food > 100 * len(self.snake):
                truncated = True

        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, terminated, truncated, {"score": self.score}

    def _obs(self):
        head = self.snake[0]
        d = self.direction

        def danger(direction):
            dx, dy = DIRS[direction % 4]
            return float(self._collides((head[0] + dx, head[1] + dy)))

        fx, fy = self.food
        obs = [
            danger(d), danger(d + 1), danger(d - 1),             # прямо, право, лево
            d == 0, d == 1, d == 2, d == 3,                      # куда смотрим
            fx < head[0], fx > head[0], fy < head[1], fy > head[1],  # где еда
        ]
        if self.space_features:
            # сколько места останется, если пойти прямо / направо / налево
            for turn in (d, d + 1, d - 1):
                dx, dy = DIRS[turn % 4]
                obs.append(self._free_space((head[0] + dx, head[1] + dy)))
        return np.array(obs, dtype=np.float32)

    # ---------- отрисовка ----------
    def render(self):
        if self.render_mode != "human":
            return
        import pygame
        if self._screen is None:
            pygame.init()
            side = self.size * self.cell
            self._screen = pygame.display.set_mode((side, side))
            self._clock = pygame.time.Clock()
        pygame.event.pump()
        c = self.cell
        self._screen.fill((20, 20, 20))
        pygame.draw.rect(self._screen, (220, 60, 60),
                         (self.food[0] * c, self.food[1] * c, c, c))
        for i, (x, y) in enumerate(self.snake):
            color = (80, 220, 100) if i else (170, 255, 170)
            pygame.draw.rect(self._screen, color, (x * c + 1, y * c + 1, c - 2, c - 2))
        pygame.display.flip()
        self._clock.tick(self.metadata["render_fps"])

    def close(self):
        if self._screen is not None:
            import pygame
            pygame.quit()
            self._screen = None


if __name__ == "__main__":
    # 1) проверка, что среда соответствует стандарту gymnasium
    from stable_baselines3.common.env_checker import check_env
    check_env(SnakeEnv(), warn=True)
    print("check_env: ок")

    # 2) бейзлайн: случайный агент (запомни эти цифры!)
    env = SnakeEnv()
    scores = []
    for ep in range(100):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            done = term or trunc
        scores.append(info["score"])
    print(f"случайный агент: средний счёт {np.mean(scores):.2f}, макс {max(scores)}")

    # 3) посмотреть глазами (раскомментируй)
    # env = SnakeEnv(render_mode="human")
    # obs, _ = env.reset()
    # for _ in range(300):
    #     obs, r, term, trunc, _ = env.step(env.action_space.sample())
    #     if term or trunc:
    #         obs, _ = env.reset()
