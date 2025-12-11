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

    def __init__(self, render_mode=None, enable_debug_overlay=False):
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
            "ram": spaces.Box(low=-10.0, high=10.0, shape=(8,), dtype=np.float32)  # 9 = RAM vector
        })
        self.action_space = spaces.Discrete(len(Macro))
        self.prev_ram_vec = None

    def _get_image(self):
        img = self.pyboy.screen.image
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = img.resize(self.img_shape)
        return np.array(img, dtype=np.uint8)

    def reset(self, *, seed=None, options=None):
        self.pyboy = PyBoy(self.rom_path, window="null")
        self.ram = ZeldaRAM(self.pyboy)
        self.curriculum = Curriculum()
        self.prev_ram_vec = self.ram.extract()
        obs = {"image": self._get_image(), "ram": self.prev_ram_vec}
        return obs, {}

    def step(self, action):
        if hasattr(action, "__len__"):
            action = int(action[0])
        else:
            action = int(action)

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

        terminated = ram_vec[3] <= 0  # health check
        self.prev_ram_vec = ram_vec
        obs = {"image": self._get_image(), "ram": ram_vec}
        # include RAM in info to make it available to callbacks if you want
        truncated = False
        return obs, float(reward), bool(terminated), truncated, {"ram": ram_vec}

    def render(self):
        img = self.pyboy.screen.image.convert("RGB").resize(self.img_shape)
        return np.array(img)
