from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
import yaml, os, glob
import numpy as np

from env.zelda_env import ZeldaEnv

# -----------------------------
# CONFIGURATION
# -----------------------------
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

n_envs = int(cfg.get("parallel_envs", 4))
total_timesteps = int(cfg.get("total_timesteps", 5_000_000))
save_freq = int(cfg.get("save_freq", 50_000))
checkpoint_dir = cfg.get("checkpoint_dir", "models")
tensorboard_log = cfg.get("tensorboard_log", "logs")
model_name_prefix = cfg.get("model_name_prefix", "ppo_zelda")

# make folders
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(tensorboard_log, exist_ok=True)


def make_env_fn(seed=0):
    def _init():
        # build zelda gym env
        env = ZeldaEnv(render_mode=None)
        env.reset()
        return env
    return _init

# Callback for Logging RAM Stats and Rewards to TB
class TBAndRAMLoggingCallback(BaseCallback):

    def __init__(self, verbose=0):
        super().__init__(verbose)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos")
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
                    self.logger.record("ram/health", float(ram[3]))
                    self.logger.record("ram/small_keys", float(ram[5]))
                    self.logger.record("ram/map_id", float(ram[2]))
                    self.logger.record("ram/player_x", float(ram[0]))
                    self.logger.record("ram/player_y", float(ram[1]))
                except Exception as e:
                    print(f"Error logging RAM info: {e}")
        return True

    def find_latest_checkpoint(path, prefix):
        pattern = os.path.join(path, f"{prefix}_*.zip")
        files = glob.glob(pattern)
        if not files:
            return None
        latest = max(files, key=os.path.getmtime)
        return latest

# -----------------------------
# TRAINING
# -----------------------------
if __name__ == '__main__':
    env_fns = [make_env_fn(i) for i in range(n_envs)]
    vec_env = SubprocVecEnv(env_fns)
    vec_env = VecMonitor(vec_env)

    checkpoint_callback = CheckpointCallback(
        save_freq=save_freq, save_path=checkpoint_dir, name_prefix=model_name_prefix
    )

    model = PPO(
        "MultiInputPolicy",
        vec_env,
        learning_rate=cfg.get("learning_rate", 3e-4),
        n_steps=cfg.get("n_steps", 2048),
        batch_size=cfg.get("batch_size", 128),
        gamma=cfg.get("gamma", 0.999),
        tensorboard_log=tensorboard_log,
        verbose=1,
    )

    try:
        model.learn(total_timesteps=total_timesteps, callback=checkpoint_callback)
    except KeyboardInterrupt:
        print("Training interrupted by user. Saving model...")
        model.save(os.path.join(checkpoint_dir, f"{model_name_prefix}"))
