import sys
import pygame

from envs.platformer_env import PlatformerEnv

# Controls: arrows or A/D to move, SPACE / UP / W to jump, ESC to quit.
# Run with the word 'random' to get a new random level every time:  python play_platformer.py random

env = PlatformerEnv(render_mode="human", max_steps=10_000, random_levels="random" in sys.argv)
env.reset()
env.render()  # opens the window

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            running = False

    keys = pygame.key.get_pressed()
    left = keys[pygame.K_LEFT] or keys[pygame.K_a]
    right = keys[pygame.K_RIGHT] or keys[pygame.K_d]
    jump = keys[pygame.K_SPACE] or keys[pygame.K_UP] or keys[pygame.K_w]

    if jump:
        action = 4 if (left and not right) else 5 if right else 3
    else:
        action = 1 if (left and not right) else 2 if (right and not left) else 0

    _, _, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        print("YOU WIN!" if info["won"] else f"dead, progress {info['progress']:.0%}")
        pygame.time.wait(800)
        env.reset()

env.close()
