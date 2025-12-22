import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from pyboy import PyBoy
from pyboy.utils import WindowEvent

from .ram_extract import ZeldaRAM
from .reward_functions import compute_reward
from .macros import Macro, MACRO_FRAMES
from .curriculum import Curriculum

from env.room_graph_manager import ROOM_GRAPH_MANAGER

class ZeldaEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, render_mode=None, enable_debug_overlay=False):
        super().__init__()
        self.episode_steps = 0
        self.render_mode = render_mode
        self.enable_debug_overlay = enable_debug_overlay
        self.visited_positions = {}
        self.cumulative_reward = 0.0

        self.rom_path = os.path.join(os.path.dirname(__file__), "..", "roms", "zelda.gb")
        self.rom_path = os.path.abspath(self.rom_path)
        if not os.path.exists(self.rom_path):
            raise FileNotFoundError(f"Could not find ROM file at {self.rom_path}.")

        self.pyboy = None
        self.ram = None
        self.curriculum = None

        self.img_shape = (84, 84)
        self.observation_space = spaces.Dict({
            "image": spaces.Box(low=0, high=255, shape=(*self.img_shape, 3), dtype=np.uint8),
            "ram": spaces.Box(low=-10.0, high=10.0, shape=(33,), dtype=np.float32)
        })
        self.action_space = spaces.Discrete(len(Macro))
        self.prev_ram_vec = None

    def _get_image(self):
        img = self.pyboy.screen.image
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = img.resize(self.img_shape)
        return np.array(img, dtype=np.uint8)

    def reset(self, *, seed=None, options=None, training=False):
        print("Resetting ZeldaEnv...")
        window_type = "SDL2" if self.render_mode == "human" else "null"
        self.pyboy = PyBoy(self.rom_path, window=window_type)
        self.ram = ZeldaRAM(self.pyboy)
        self.pyboy.set_emulation_speed(0)  # Unlimited speed
        self.visited_positions.clear()
        self.episode_steps = 0
        self.cumulative_reward = 0.0

        # --- SKIP TITLE SCREEN AUTOMATION ---
        # Press Start a few times to get past title screen and file select
        # Note: Ticks depend on emulation speed, these are approximate for "unlimited" or fast speed
        # If visual mode is slow, these might need adjustment or "wait until" logic.

        # 1. Boot logo
        for _ in range(200): self.pyboy.tick()

        # 2. Press Start at Title Screen
        self.pyboy.send_input(WindowEvent.PRESS_BUTTON_START)
        for _ in range(5): self.pyboy.tick()
        self.pyboy.send_input(WindowEvent.RELEASE_BUTTON_START)
        for _ in range(60): self.pyboy.tick()

        # 3. Select "New Game" or existing slot.
        # Usually the cursor is on the first slot. Let's just press Start to select it.
        self.pyboy.send_input(WindowEvent.PRESS_BUTTON_START)
        for _ in range(5): self.pyboy.tick()
        self.pyboy.send_input(WindowEvent.RELEASE_BUTTON_START)
        for _ in range(60): self.pyboy.tick()

        # 4. Name Entry Screen
        # Cursor is on 'A'.
        # Step A: Press A to type "A".
        self.pyboy.send_input(WindowEvent.PRESS_BUTTON_A)
        for _ in range(5): self.pyboy.tick()
        self.pyboy.send_input(WindowEvent.RELEASE_BUTTON_A)
        for _ in range(30): self.pyboy.tick()

        # Press DOWN 4 times
        for _ in range(4):
            self.pyboy.send_input(WindowEvent.PRESS_ARROW_DOWN)
            for _ in range(5): self.pyboy.tick()
            self.pyboy.send_input(WindowEvent.RELEASE_ARROW_DOWN)
            for _ in range(10): self.pyboy.tick()

        # Press RIGHT 6 times
        for _ in range(6):
            self.pyboy.send_input(WindowEvent.PRESS_ARROW_RIGHT)
            for _ in range(5): self.pyboy.tick()
            self.pyboy.send_input(WindowEvent.RELEASE_ARROW_RIGHT)
            for _ in range(10): self.pyboy.tick()

        # 5. Press A on "END"
        self.pyboy.send_input(WindowEvent.PRESS_BUTTON_A)
        for _ in range(5): self.pyboy.tick()
        self.pyboy.send_input(WindowEvent.RELEASE_BUTTON_A)
        for _ in range(200): self.pyboy.tick()  # Wait for the intro cutscene start

        # 6. Skip Intro Cutscene (Storm/Zelda) by mashing Start
        for _ in range(4):
            self.pyboy.send_input(WindowEvent.PRESS_BUTTON_START)
            for _ in range(5): self.pyboy.tick()
            self.pyboy.send_input(WindowEvent.RELEASE_BUTTON_START)
            for _ in range(60): self.pyboy.tick()

        for _ in range(400):
            self.pyboy.tick()

        # 7. Skip the initial dialogue by mashing B
        for _ in range(7):
            self.pyboy.send_input(WindowEvent.PRESS_BUTTON_B)
            for _ in range(10):
                self.pyboy.tick()
            self.pyboy.send_input(WindowEvent.RELEASE_BUTTON_B)
            for _ in range(120):  # wait for item get animation + some dialogue
                self.pyboy.tick()

        # 8. Move Link up to Tarin (tune ticks if needed)
        self.pyboy.send_input(WindowEvent.PRESS_ARROW_RIGHT)
        for _ in range(25):
            self.pyboy.tick()
        self.pyboy.send_input(WindowEvent.RELEASE_ARROW_RIGHT)
        for _ in range(10):
            self.pyboy.tick()

        self.pyboy.send_input(WindowEvent.PRESS_ARROW_DOWN)
        for _ in range(25):
            self.pyboy.tick()
        self.pyboy.send_input(WindowEvent.RELEASE_ARROW_DOWN)
        for _ in range(10):
            self.pyboy.tick()

        for _ in range(2):
            self.pyboy.send_input(WindowEvent.PRESS_ARROW_RIGHT)
            for _ in range(25):
                self.pyboy.tick()
            self.pyboy.send_input(WindowEvent.RELEASE_ARROW_RIGHT)
            for _ in range(10):
                self.pyboy.tick()

        # 9. Talk to Tarin / pick up shield (B is mapped as your "interact" button)
        self.pyboy.send_input(WindowEvent.PRESS_BUTTON_A)
        for _ in range(10):
            self.pyboy.tick()
        self.pyboy.send_input(WindowEvent.RELEASE_BUTTON_A)
        for _ in range(120):  # wait for item get animation + some dialogue
            self.pyboy.tick()

        # 10. Mash B to clear any remaining dialogue
        for _ in range(3):
            self.pyboy.send_input(WindowEvent.PRESS_BUTTON_B)
            for _ in range(5):
                self.pyboy.tick()
            self.pyboy.send_input(WindowEvent.RELEASE_BUTTON_B)
            for _ in range(20):
                self.pyboy.tick()

        # Optional: nudge Link a bit toward the door so the agent starts closer
        self.pyboy.send_input(WindowEvent.PRESS_ARROW_DOWN)
        for _ in range(10):
            self.pyboy.tick()
        self.pyboy.send_input(WindowEvent.RELEASE_ARROW_DOWN)
        for _ in range(10):
            self.pyboy.tick()

        self.curriculum = Curriculum()
        self.prev_ram_vec = self.ram.extract()
        print("ZeldaEnv reset complete.")
        obs = {"image": self._get_image(), "ram": self.prev_ram_vec}
        return obs, {}

    def step(self, action):
        if hasattr(action, "__len__"):
            action = int(action[0])
        else:
            action = int(action)

        self.episode_steps += 1

        macro = Macro(action)
        frames = MACRO_FRAMES.get(macro, 2)

        # Release all buttons
        for btn in [WindowEvent.RELEASE_ARROW_UP, WindowEvent.RELEASE_ARROW_DOWN,
                    WindowEvent.RELEASE_ARROW_LEFT, WindowEvent.RELEASE_ARROW_RIGHT,
                    WindowEvent.RELEASE_BUTTON_A, WindowEvent.RELEASE_BUTTON_B,
                    WindowEvent.RELEASE_BUTTON_START, WindowEvent.RELEASE_BUTTON_SELECT]:
            self.pyboy.send_input(btn)

        mapping = {
            Macro.UP: WindowEvent.PRESS_ARROW_UP,
            Macro.DOWN: WindowEvent.PRESS_ARROW_DOWN,
            Macro.LEFT: WindowEvent.PRESS_ARROW_LEFT,
            Macro.RIGHT: WindowEvent.PRESS_ARROW_RIGHT,
            Macro.A: WindowEvent.PRESS_BUTTON_A,
            Macro.B: WindowEvent.PRESS_BUTTON_B,
            Macro.HOLD_UP: WindowEvent.PRESS_ARROW_UP,
            Macro.HOLD_DOWN: WindowEvent.PRESS_ARROW_DOWN,
            Macro.HOLD_LEFT: WindowEvent.PRESS_ARROW_LEFT,
            Macro.HOLD_RIGHT: WindowEvent.PRESS_ARROW_RIGHT
        }
        if macro in mapping:
            self.pyboy.send_input(mapping[macro])

        for _ in range(frames):
            self.pyboy.tick()

        ram_vec = self.ram.extract()

        # --- death guard: if health is 0, hard-reset the env ---
        if ram_vec[6] == 0:
            # Perform an env reset to avoid getting stuck at title screen
            obs, _ = self.reset()
            self.prev_ram_vec = self.ram.extract()
            # End the episode here; use terminated or truncated as you prefer
            return obs, 0.0, True, False, {"ram": self.prev_ram_vec}
        # -------------------------------------------------------

        reward = compute_reward(self.prev_ram_vec, ram_vec, self.visited_positions, room_visited_limit=200000)
        # reward = self.curriculum.modify_reward(reward) redundant for now but used for higher level objectives
        self.cumulative_reward += reward
        self.curriculum.update(ram_vec)

        # try to skip any dialogue boxes
        if ram_vec[32] > 0:
            # If the text box is open, attempt to skip dialogue
            self.skip_dialogue()

        # check if we have the full moon cello yet
        has_boss_instrument = ram_vec[27] > 0

        # terminate either on the boss instrument or on step limit
        terminated = bool(has_boss_instrument) or bool(self.episode_steps >= 100000)
        truncated = False

        # Debugging for rewards
        # if self.episode_steps % 20 == 0:
        #     print(f"Step {self.episode_steps}: Reward= {reward:.2f} Cumulative Reward = {self.cumulative_reward:.2f}")

        self.prev_ram_vec = ram_vec
        obs = {"image": self._get_image(), "ram": ram_vec}

        return obs, float(reward), bool(terminated), truncated, {"ram": ram_vec}

    def render(self):
        img = self.pyboy.screen.image.convert("RGB").resize(self.img_shape)
        return np.array(img)

    def skip_dialogue(self):
        # --- AUTOMATIC DIALOGUE SKIPPING ---
        # Check if the text box is open (index 32 in RAM vec)
        # We use the previous frame's RAM state to decide
        if self.prev_ram_vec is not None:
            is_text_open = self.prev_ram_vec[32] > 0
            while is_text_open > 0:
                # Override action to be "A" to skip text
                self.pyboy.send_input(WindowEvent.PRESS_BUTTON_B)
                for _ in range(5): self.pyboy.tick()
                self.pyboy.send_input(WindowEvent.RELEASE_BUTTON_B)
                for _ in range(15): self.pyboy.tick()
                # Extract state and return immediately
                ram_vec = self.ram.extract()
                # Reward 0 during dialogue
                reward = 0.0
                terminated = ram_vec[22] > 0
                self.prev_ram_vec = ram_vec
                obs = {"image": self._get_image(), "ram": ram_vec}
                return obs, float(reward), bool(terminated), False, {"ram": ram_vec}
        # -----------------------------------
        return True

    def step_frame(self):
        self.pyboy.tick()

        ram_vec = self.ram.extract()
        self.prev_ram_vec = ram_vec
        return ram_vec