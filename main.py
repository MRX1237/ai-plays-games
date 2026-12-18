import subprocess
import sys

# One place to launch everything:  python main.py
MENU = [
    ("Watch snake AI (new)",                    "watch_snake.py"),
    ("Watch snake AI (old, before the update)", "watch_snake.py old"),
    ("Compare snake before / after (100 games)", "compare_snake.py"),
    ("Watch minesweeper AI",                    "watch_minesweeper.py"),
    ("Watch platformer AI",                     "watch_platformer.py"),
    ("Play platformer yourself",                "play_platformer.py"),
    ("Play platformer yourself (random level)", "play_platformer.py random"),
    ("Train snake (PPO, new)",                  "train_snake.py"),
    ("Train minesweeper (mine-probability CNN)", "train_minesweeper_supervised.py"),
    ("Train platformer (PPO, random levels)",   "train_platformer_random.py"),
]

while True:
    print("\n=== AI plays classic games ===")
    for i, (title, _) in enumerate(MENU, 1):
        print(f"  {i}. {title}")
    print("  0. Exit")
    choice = input("> ").strip()
    if choice == "0":
        break
    if choice.isdigit() and 1 <= int(choice) <= len(MENU):
        script = MENU[int(choice) - 1][1]
        subprocess.run([sys.executable, *script.split()])
    else:
        print("Pick a number from the menu.")
