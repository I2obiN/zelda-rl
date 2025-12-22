import glob
from contextlib import contextmanager

import numpy as np
import os
import yaml
import time
import multiprocessing as mp
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback, CallbackList
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from env.room_graph_manager import ROOM_GRAPH_MANAGER
from env.zelda_env import ZeldaEnv

# -----------------------------
# CONFIGURATION
# -----------------------------
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

n_envs = int(cfg.get("parallel_envs", 1))
total_timesteps = int(cfg.get("total_timesteps", 50_000_000))
save_freq = int(cfg.get("save_freq", 50_000))
checkpoint_dir = cfg.get("checkpoint_dir", "models")
tensorboard_log = cfg.get("tensorboard_log", "logs")
model_name_prefix = cfg.get("model_name_prefix", "ppo_zelda")

# make folders
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(tensorboard_log, exist_ok=True)

@contextmanager
def suppress_os_stderr():
    """Temporarily redirect the OS-level stderr (fd 2) to /dev/null."""
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        # Save a copy of the current stderr fd
        old_stderr_fd = os.dup(2)
        # Redirect fd 2 to devnull
        os.dup2(devnull_fd, 2)
        yield
    finally:
        # Restore original stderr fd
        os.dup2(old_stderr_fd, 2)
        os.close(old_stderr_fd)
        os.close(devnull_fd)

def make_env_fn(seed=0, shared_graph=None):
    def _init():

        if shared_graph is not None:
            from env.room_graph_manager import ROOM_GRAPH_MANAGER
            ROOM_GRAPH_MANAGER.set_external_graph(shared_graph)

        # build zelda gym env
        env = ZeldaEnv(render_mode="human")
        env.reset()
        return env

    return _init

# Callback for Logging RAM Stats and Rewards to TB
class TBAndRAMLoggingCallback(BaseCallback):

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.last_print_time = 0.0  # seconds

    def _on_step(self) -> bool:

        infos = self.locals.get("infos")
        rewards = self.locals.get("rewards")  # Get rewards from this step (array for vec envs)

        if infos is None:
            return True
        for info in infos:
            if not info:
                continue

            # Episode / VecMonitor info
            if "episode" in info:
                ep = info["episode"]
                if isinstance(ep, dict):
                    if "r" in ep:
                        self.logger.record("train/episode_reward", float(ep["r"]))
                    if "l" in ep:
                        self.logger.record("train/episode_length", int(ep["l"]))
            # RAM info
            if "ram" in info:
                try:
                    ram = np.asarray(info["ram"], dtype=float)
                    # --- Position & Location ---
                    self.logger.record("ram/player_x", float(ram[0]))
                    self.logger.record("ram/player_y", float(ram[1]))
                    self.logger.record("ram/indoor_outdoor", float(ram[2]))
                    self.logger.record("ram/dungeon_id", float(ram[13]))
                    self.logger.record("ram/room", float(ram[3]))

                    # --- Health & Status ---
                    self.logger.record("ram/health_max", float(ram[7]))
                    self.logger.record("ram/health_current", float(ram[6]))

                    # --- Inventory ---
                    self.logger.record("ram/rupees", float(ram[12]))
                    self.logger.record("ram/small_keys", float(ram[18]))
                    self.logger.record("ram/bombs", float(ram[10]))
                    self.logger.record("ram/arrows", float(ram[12]))

                    # --- Equipment Flags (0 or 1) ---
                    self.logger.record("ram/item_a", float(ram[8]))
                    self.logger.record("ram/item_b", float(ram[9]))
                    self.logger.record("ram/has_feather", float(ram[20]))
                    self.logger.record("ram/has_shield", float(ram[10]))
                    self.logger.record("ram/has_flippers", float(ram[25]))
                    self.logger.record("ram/instruments_progress", float(ram[27]))

                except Exception as e:
                    print(f"Error logging RAM info: {e}")

        # Log mean reward across envs for this step
        if rewards is not None:
            if np.isscalar(rewards):
                mean_reward = float(rewards)
            else:
                mean_reward = np.mean(rewards)
            self.logger.record("train/reward(s)", mean_reward)

        # Time-based DEBUG: show size of shared room graph every ~60 second
        now = time.time()
        if now - self.last_print_time >= 60.0:
            self.last_print_time = now
            g = ROOM_GRAPH_MANAGER.graph
            print(f"[DEBUG] shared ROOM_GRAPH has {len(g)} rooms")
            print("[DEBUG] full ROOM_GRAPH dump:")
            for room_id in sorted(g.keys()):
                neighbors = sorted(g[room_id])
                print(f"  room {room_id} -> {neighbors}")

        return True

# -----------------------------
# TRAINING
# -----------------------------
if __name__ == '__main__':

    with suppress_os_stderr():
        # shared graph backing for all subprocesses
        with mp.Manager() as manager:
            shared_graph = manager.dict()

            # bind main-process manager to the same shared backing
            ROOM_GRAPH_MANAGER.set_external_graph(shared_graph)

            env_fns = [make_env_fn(i, shared_graph=shared_graph) for i in range(n_envs)]
            vec_env = SubprocVecEnv(env_fns)
            vec_env = VecMonitor(vec_env)

            checkpoint_callback = CheckpointCallback(
                save_freq=save_freq, save_path=checkpoint_dir, name_prefix=model_name_prefix
            )

            ram_callback = TBAndRAMLoggingCallback()
            callbacks = CallbackList([checkpoint_callback,ram_callback])

            # --- find latest checkpoint ---
            pattern = os.path.join(checkpoint_dir, f"{model_name_prefix}.zip")
            cpkts = glob.glob(pattern)
            latest_checkpoint = max(cpkts, key=os.path.getctime) if cpkts else None

            if latest_checkpoint is not None:
                print(f"Loading latest checkpoint from {latest_checkpoint}")
                model = PPO.load(latest_checkpoint, env=vec_env)
                reset_flag = False
            else:
                model = PPO(
                    "MultiInputPolicy",
                    vec_env,
                    learning_rate=cfg.get("learning_rate", 1e-4),
                    n_steps=cfg.get("n_steps", 2048),
                    batch_size=cfg.get("batch_size", 256),
                    gamma=cfg.get("gamma", 0.999),
                    tensorboard_log=tensorboard_log,
                    verbose=1,
                    ent_coef=cfg.get("ent_coef", 0.01),  # encourage exploration
                )
                reset_flag = True

            try:
                model.learn(total_timesteps=total_timesteps, callback=callbacks, reset_num_timesteps=reset_flag)
            except KeyboardInterrupt:
                print("Training interrupted by user. Saving model...")
                model.save(os.path.join(checkpoint_dir, f"{model_name_prefix}"))
                ROOM_GRAPH_MANAGER.save()
            finally:
                print("Room Graph saved...")
                ROOM_GRAPH_MANAGER.save()