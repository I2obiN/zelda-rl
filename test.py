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

            enemy_1 = ram_vec[33]
            enemy_2 = ram_vec[34]
            enemy_3 = ram_vec[35]
            enemy_4 = ram_vec[36]
            enemy_5 = ram_vec[37]
            enemy_6 = ram_vec[38]
            enemy_7 = ram_vec[39]
            enemy_8 = ram_vec[40]
            enemy_9 = ram_vec[41]
            enemy_10 = ram_vec[42]
            enemy_11 = ram_vec[43]
            enemy_12 = ram_vec[44]
            enemy_13 = ram_vec[45]
            enemy_14 = ram_vec[46]
            enemy_15 = ram_vec[47]
            enemy_16 = ram_vec[48]

            if step % 100 == 0:
                print(
                    f"step={step} "
                    f"x={player_x} y={player_y} "
                    f"health={health} room_id={room_id} "
                    f"small_keys={small_keys} sword={sword} "
                    f"e1= {enemy_1} e2= {enemy_2} e3= {enemy_3} e4= {enemy_4} "
                    f"e5= {enemy_5} e6= {enemy_6} e7= {enemy_7} e8= {enemy_8} "
                    f"e9= {enemy_9} e10= {enemy_10} e11= {enemy_11} e12= {enemy_12} "
                    f"e13= {enemy_13} e14= {enemy_14} e15= {enemy_15} e16= {enemy_16}"
                )

            step += 1

    except KeyboardInterrupt:
        pass

    env.close()

if __name__ == "__main__":
    main()
