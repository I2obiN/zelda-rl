import time
from stable_baselines3.common.vec_env import DummyVecEnv

from env.zelda_env import ZeldaEnv

def make_env():
    return ZeldaEnv(render_mode="human", enable_debug_overlay=True)

def main():
    env = DummyVecEnv([make_env])
    zelda: ZeldaEnv = env.envs[0]

    obs, _ = zelda.reset()
    step = 0

    try:
        while True:
            ram_vec = zelda.step_frame()

            player_y = ram_vec[0]
            player_x = ram_vec[1]
            health = ram_vec[4]
            room_id = ram_vec[3]
            small_keys = ram_vec[18]
            sword = ram_vec[11]

            if step % 100 == 0:
                print(
                    f"step={step} "
                    f"x={player_x} y={player_y} "
                    f"health={health} room_id={room_id} "
                    f"small_keys={small_keys} sword={sword} "
                )

            step += 1

    except KeyboardInterrupt:
        pass

    env.close()

if __name__ == "__main__":
    main()
