import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from pyboy import PyBoy
from pyboy.utils import WindowEvent
from PIL import Image, ImageDraw, ImageFont

from .ram_extract import ZeldaRAM
from .reward_functions import compute_reward
from .macros import Macro, MACRO_FRAMES
from .curriculum import Curriculum

class ZeldaEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, render_mode=None, enable_debug_overlay=False, training=False):
        super().__init__()
        self.render_mode = render_mode
        self.enable_debug_overlay = enable_debug_overlay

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
            "ram": spaces.Box(low=-10.0, high=10.0, shape=(26,), dtype=np.float32)  # 9 = RAM vector
        })
        self.action_space = spaces.Discrete(len(Macro))
        self.prev_ram_vec = None
        self.stuck_counter = 0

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
        for _ in range(200): self.pyboy.tick()  # Wait for intro cutscene start

        # 6. Skip Intro Cutscene (Storm/Zelda) by mashing Start
        for _ in range(4):
            self.pyboy.send_input(WindowEvent.PRESS_BUTTON_START)
            for _ in range(5): self.pyboy.tick()
            self.pyboy.send_input(WindowEvent.RELEASE_BUTTON_START)
            for _ in range(60): self.pyboy.tick()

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

        # --- AUTOMATIC DIALOGUE SKIPPING ---
        # Check if the text box is open (index 25 in RAM vec)
        # We use the previous frame's RAM state to decide
        # if self.prev_ram_vec is not None and len(self.prev_ram_vec) > 25:
        #     is_text_open = self.prev_ram_vec[25] > 0.5
        #     if is_text_open:
        #         # Override action to be "A" to skip text
        #         print("trying to skip dialogue...")
        #         self.pyboy.send_input(WindowEvent.PRESS_BUTTON_B)
        #         for _ in range(5): self.pyboy.tick()
        #         self.pyboy.send_input(WindowEvent.RELEASE_BUTTON_B)
        #         for _ in range(15): self.pyboy.tick()
        #         # Extract state and return immediately
        #         ram_vec = self.ram.extract()
        #         # Reward 0 during dialogue
        #         reward = 0.0
        #         terminated = ram_vec[22] > 0
        #         self.prev_ram_vec = ram_vec
        #         obs = {"image": self._get_image(), "ram": ram_vec}
        #         return obs, float(reward), bool(terminated), False, {"ram": ram_vec}
        # -----------------------------------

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
        reward = compute_reward(self.prev_ram_vec, ram_vec)
        reward = self.curriculum.modify_reward(reward)
        self.curriculum.update(ram_vec)

        # --- STUCK DETECTION: PRESS A IF NO MOVEMENT FOR X STEPS ---
        # Check if position (X, Y) and Room ID are identical to previous
        # Indices: 0=link_y, 1=link_x, 2=room_id
        if (self.prev_ram_vec is not None and
                ram_vec[0] == self.prev_ram_vec[0] and
                ram_vec[1] == self.prev_ram_vec[1] and
                ram_vec[2] == self.prev_ram_vec[2]):
            self.stuck_counter += 1
        else:
            self.stuck_counter = 0  # Reset if we moved

        if self.stuck_counter >= 5:  # Threshold: 5 steps (~10-20 frames) of no movement
            # Force press A to get unstuck (e.g., advance dialogue)
            self.pyboy.send_input(WindowEvent.PRESS_BUTTON_A)
            for _ in range(5): self.pyboy.tick()  # Hold A for 5 frames
            self.pyboy.send_input(WindowEvent.RELEASE_BUTTON_A)
            for _ in range(15): self.pyboy.tick()  # Wait 15 frames
            self.stuck_counter = 0  # Reset counter after forcing A
        # ----------------------------------------------------------

        # check if we have the full moon cello yet
        has_boss_instrument = ram_vec[22] > 0

        terminated = has_boss_instrument  # the episode ends when we get the boss instrument
        self.prev_ram_vec = ram_vec
        obs = {"image": self._get_image(), "ram": ram_vec}
        # include RAM in info to make it available to callbacks if you want
        truncated = False
        return obs, float(reward), bool(terminated), truncated, {"ram": ram_vec}

    def render(self):
        img = self.pyboy.screen.image.convert("RGB").resize(self.img_shape)
        return np.array(img)
