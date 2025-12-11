import numpy as np

class ZeldaRAM:
    """
    Simple RAM extraction helpers.
    NOTE: Addresses here are example addresses and may need to be adapted
    to the specific ROM version you have. Treat these as starting points.
    """
    def __init__(self, pyboy):
        self.pyboy = pyboy

    def read_u8(self, addr):
        mem = self.pyboy.memory[addr]

    def extract(self):
        # Build a structured state dict / vector
        mem = self.pyboy.memory
        state = {}
        try:
            # Example addresses (may need adjusting per ROM)
            state['player_x']   = mem[0xDBA0] / 255.0
            state['player_y']   = mem[0xDBA1] / 255.0
            state['map_id']     = mem[0xDBA4] / 255.0
            state['health']     = mem[0xDB5C] / 64.0
            state['has_sword']  = 1.0 if mem[0xDB5E] != 0 else 0.0
            state['small_keys'] = mem[0xDBF0] / 8.0
            state['room_x']     = mem[0xDB97] / 255.0
            state['room_y']     = mem[0xDB98] / 255.0
        except Exception:
            # If an address is invalid for your ROM, fill with zeros
            state = dict.fromkeys(['player_x','player_y','map_id','health','has_sword','small_keys','room_x','room_y'], 0.0)

        vec = np.array(list(state.values()), dtype=np.float32)
        return vec
