import numpy as np
import torchvision.transforms as transforms
from PIL import Image
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from torch.utils.tensorboard import SummaryWriter
from pprint import pprint

from env.zelda_env import ZeldaEnv

# -----------------------------
# CONFIG
# -----------------------------
ROM_PATH = "roms/zelda.gb"
MODEL_PATH = "models/ppo_zelda.zip"
EPISODES = 5
MAX_STEPS = 50000000
ENABLE_OVERLAY = True
MAP_IMAGE_PATH = "zelda_map.png"  # Optional base map to overlay heatmap on

# -----------------------------
# TENSORBOARD SETUP
# -----------------------------
writer = SummaryWriter(log_dir="./logs_eval")

# -----------------------------
# ENVIRONMENT CREATION
# -----------------------------
def make_env():
    return ZeldaEnv(render_mode="human", enable_debug_overlay=ENABLE_OVERLAY)

env = DummyVecEnv([make_env])

# -----------------------------
# LOAD MODEL
# -----------------------------
try:
    model = PPO.load(MODEL_PATH, env=env)
except FileNotFoundError:
    print(f"Model file {MODEL_PATH} not found. Please train the model first.")
    exit(1)

# -----------------------------
# CUMULATIVE TRACKERS
# -----------------------------
cumulative_rooms = dict()  # {(room_x, room_y): visit_count}

# -----------------------------
# EVALUATION LOOP
# -----------------------------
for episode in range(1, EPISODES + 1):
    print(f"Starting episode {episode}")
    obs = env.reset()
    total_reward = 0
    steps = 0

    rooms_visited = dict()
    max_health = 0
    items_collected = {"small_keys": 0, "sword": 0}

    while steps < MAX_STEPS:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, dones, info = env.step(action)
        steps += 1
        total_reward += reward[0]

        ram_vec = info[0]["ram"]

        # Track rooms visited
        room_id = int(ram_vec[5])
        rooms_visited[room_id] = rooms_visited.get(room_id, 0) + 1
        cumulative_rooms[room_id] = cumulative_rooms.get(room_id, 0) + 1

        # Track items / health
        max_health = max(max_health, ram_vec[4])
        items_collected["small_keys"] = max(items_collected["small_keys"], int(ram_vec[18]))
        items_collected["sword"] = max(items_collected["sword"], int(ram_vec[8]))

        # Log step-wise stats
        writer.add_scalar("Episode/health", ram_vec[4], steps + (episode-1)*MAX_STEPS)
        writer.add_scalar("Episode/small_keys", ram_vec[18], steps + (episode-1)*MAX_STEPS)
        writer.add_scalar("Episode/player_x", ram_vec[1], steps + (episode-1)*MAX_STEPS)
        writer.add_scalar("Episode/player_y", ram_vec[0], steps + (episode-1)*MAX_STEPS)
        writer.add_scalar("Reward/step", reward[0], steps + (episode-1)*MAX_STEPS)

        if dones[0]:
            # Compute objective score
            objective_score = (
                len(rooms_visited) * 10
                + items_collected["small_keys"] * 5
                + items_collected["sword"] * 20
                + max_health
            )

            print(f"[Episode {episode}] Terminated at step {steps}, total reward: {total_reward:.2f}")
            print(f"Objective score: {objective_score}, rooms visited: {len(rooms_visited)}, items: {items_collected}")

            # Log episode metrics
            writer.add_scalar("Episode/total_reward", total_reward, episode)
            writer.add_scalar("Episode/objective_score", objective_score, episode)
            writer.add_scalar("Episode/rooms_visited", len(rooms_visited), episode)
            writer.add_scalar("Episode/max_health", max_health, episode)
            writer.add_scalar("Episode/small_keys_collected", items_collected["small_keys"], episode)
            writer.add_scalar("Episode/sword_collected", items_collected["sword"], episode)

            break

env.close()
writer.close()
print("Evaluation complete. Results logged to TensorBoard.")