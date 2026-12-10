import os
import sys
import numpy as np
import pygame
import torch
from stable_baselines3 import PPO

from envs.platformer_env import PlatformerEnv

# Watch the trained platformer AI.
# Keys:  SPACE pause | R new level | L switch random / hand-made level
#        UP / DOWN speed | ESC quit

FPS = 30
ACTION_NAMES = ["stay", "left", "right", "jump", "left+jump", "right+jump"]

path = next((p for p in ("models/platformer_random_ppo", "models/platformer_ppo")
             if os.path.exists(p + ".zip")), None)
if path is None:
    sys.exit("No trained model found. Run train_platformer_random.py first.")
print("model:", path)
model = PPO.load(path)

PlatformerEnv.metadata["render_fps"] = FPS
env = PlatformerEnv(render_mode="human", random_levels=True)
obs, _ = env.reset()
env.render()  # opens the window
font = pygame.font.SysFont(None, 22)

state = {"probs": np.zeros(6), "action": 0, "wins": 0, "deaths": 0, "banner": ""}


def overlay(surf):
    w, _ = surf.get_size()
    # top-left panel: level type, counters, progress
    panel = pygame.Surface((300, 66), pygame.SRCALPHA)
    panel.fill((0, 0, 0, 140))
    surf.blit(panel, (8, 8))
    kind = "random level" if env.random_levels else "hand-made level"
    surf.blit(font.render(f"{kind}   wins {state['wins']}   deaths {state['deaths']}",
                          True, (255, 255, 255)), (16, 14))
    surf.blit(font.render(f"step {env.steps}   speed {FPS} fps", True, (220, 220, 220)), (16, 34))
    progress = min(1.0, env.best_x / env.W)
    pygame.draw.rect(surf, (60, 60, 60), (16, 56, 284, 10))
    pygame.draw.rect(surf, (90, 200, 90), (16, 56, int(284 * progress), 10))

    # top-right panel: what the network "thinks" (action probabilities)
    panel = pygame.Surface((220, 112), pygame.SRCALPHA)
    panel.fill((0, 0, 0, 140))
    surf.blit(panel, (w - 228, 8))
    for i, name in enumerate(ACTION_NAMES):
        y = 14 + i * 17
        color = (255, 200, 60) if i == state["action"] else (130, 170, 230)
        surf.blit(font.render(name, True, (255, 255, 255)), (w - 220, y))
        pygame.draw.rect(surf, color, (w - 120, y + 3, int(100 * state["probs"][i]), 10))

    if state["banner"]:
        text = font.render(state["banner"], True, (255, 255, 255))
        surf.blit(text, text.get_rect(center=(w // 2, 120)))


env.overlay = overlay


def new_episode():
    global obs
    obs, _ = env.reset()


running, paused, run_no, banner_until = True, False, 0, 0
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_SPACE:
                paused = not paused
            elif event.key == pygame.K_r:
                new_episode()
            elif event.key == pygame.K_l:
                env.random_levels = not env.random_levels
                new_episode()
            elif event.key == pygame.K_UP:
                FPS = min(240, FPS * 2)
                PlatformerEnv.metadata["render_fps"] = FPS
            elif event.key == pygame.K_DOWN:
                FPS = max(5, FPS // 2)
                PlatformerEnv.metadata["render_fps"] = FPS

    if pygame.time.get_ticks() > banner_until:
        state["banner"] = ""

    if paused:
        state["banner"] = "PAUSED"
        env.render()
        continue

    obs_t, _ = model.policy.obs_to_tensor(obs)
    with torch.no_grad():
        probs = model.policy.get_distribution(obs_t).distribution.probs[0].cpu().numpy()
    state["probs"] = probs
    state["action"] = int(np.argmax(probs))

    obs, _, terminated, truncated, info = env.step(state["action"])
    if terminated or truncated:
        run_no += 1
        if info["won"]:
            state["wins"] += 1
            state["banner"] = "WIN!"
        else:
            state["deaths"] += 1
            state["banner"] = "DEAD"
        banner_until = pygame.time.get_ticks() + 900
        env.render()
        pygame.time.wait(600)
        new_episode()

total = state["wins"] + state["deaths"]
print(f"wins {state['wins']} / {total} runs")
env.close()
