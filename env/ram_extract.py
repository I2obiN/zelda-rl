import numpy as np

class ZeldaRAM:
    """
    RAM extraction for The Legend of Zelda: Link's Awakening.
    Addresses are based on DataCrystal and ZeldaHacking forum.
    Raw values (no normalization).
    """

    def __init__(self, pyboy):
        self.pyboy = pyboy

    def read_u8(self, addr):
        return self.pyboy.memory[addr]

    def extract(self):
        mem = self.pyboy.memory
        state = {}

        try:
            # --- Coordinates & Location ---
            state['link_y'] = float(mem[0xFF99])  # 0
            state['link_x'] = float(mem[0xFF98])  # 1
            state['indoor_outdoor'] = float(mem[0xDBA5])  # 2

            state['current_map'] = float(mem[0xFFF6]) # 3
            state['current_dungeon'] = float(mem[0xFFF7]) # 4

            state['room'] = float(mem[0xFFF8]) # 5

            # --- Health & Status ---
            state['cur_hearts'] = float(mem[0xDB5A])  # 6
            state['max_hearts'] = float(mem[0xDB5B])  # 7

            # --- Inventory / Equipment ---
            state['item_a'] = float(mem[0xDB00]) # 8
            state['item_b'] = float(mem[0xDB01]) # 9
            state['shield_level'] = float(mem[0xDB44]) # 10
            state['sword_level'] = float(mem[0xDB4E]) # 11
            rupees = (mem[0xDB5E] << 8) + mem[0xDB5D]
            state['rupees'] = float(rupees) # 12
            state['bombs'] = float(mem[0xDB4F]) # 13
            state['powder'] = float(mem[0xDB4C]) # 14
            state['arrows'] = float(mem[0xDB45]) # 15

            # Added: More items (from forum)
            state['hookshot'] = float(mem[0xDB0C]) # 16
            state['ocarina'] = float(mem[0xDB43]) # 17

            # --- Dungeon Specifics ---
            state['dungeon_id'] = float(mem[0xDBB0]) # 18
            dungeon_flags = mem[0xDBB1]
            state['has_compass'] = float(1 if (dungeon_flags & 0x02) else 0) # 19
            state['has_map'] = float(1 if (dungeon_flags & 0x01) else 0) # 20
            state['has_beak'] = float(1 if (dungeon_flags & 0x04) else 0) # 21
            state['has_nightmare_key'] = float(1 if (dungeon_flags & 0x08) else 0) # 22
            state['small_keys'] = float(mem[0xDBD0]) # 23

            # --- Game Progress / Events ---
            state['bracelet_level'] = float(mem[0xDB43]) # 24
            state['flippers'] = float(mem[0xDB0C]) # 25
            state['shells'] = float(mem[0xDB0F]) # 26
            instruments = sum(1 for i in range(8) if mem[0xDB65 + i] > 0)
            state['instruments'] = float(instruments) # 27
            state['enemies_killed'] = float(mem[0xD415]) # 28
            state['golden_leaves'] = float(mem[0xDB15]) # 29
            state['first_dungeon_key'] = float(mem[0xDB10]) # 30

            # --- System / UI ---
            win_y = mem[0xFF4A]
            state['is_text_open'] = float(1 if win_y < 144 else 0) # 31

            # Added: Dialogue Text ID (non-zero during dialogue)
            state['dialogue_id'] = float(mem[0xC19F]) # 32

            # state['enemy_1'] = float(mem[0xC3A0]) # 33
            # state['enemy_2'] = float(mem[0xC3A1]) # 34
            # state['enemy_3'] = float(mem[0xC3A2]) # 35
            # state['enemy_4'] = float(mem[0xC3A3]) # 36
            # state['enemy_5'] = float(mem[0xC3A4]) # 37
            # state['enemy_6'] = float(mem[0xC3A5]) # 38
            # state['enemy_7'] = float(mem[0xC3A6]) # 39
            # state['enemy_8'] = float(mem[0xC3A7]) # 40
            # state['enemy_9'] = float(mem[0xC3A8]) # 41
            # state['enemy_10'] = float(mem[0xC3A89]) # 42
            # state['enemy_11'] = float(mem[0xC3AA]) # 43
            # state['enemy_12'] = float(mem[0xC3AB]) # 44
            # state['enemy_13'] = float(mem[0xC3AC]) # 45
            # state['enemy_14'] = float(mem[0xC3AD]) # 46
            # state['enemy_15'] = float(mem[0xC3AE]) # 47
            # state['enemy_16'] = float(mem[0xC3AF]) # 48

            # enemy values
            # 47 = chicken
            # 9 = octopus
            # 197 = spikey block


        except Exception:
            # Fallback: zero-vector of the correct length (31 now)
            return np.zeros(35, dtype=np.float32)

        vec = np.array(list(state.values()), dtype=np.float32)
        return vec