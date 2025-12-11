import numpy as np


class ZeldaRAM:
    """
    RAM extraction for The Legend of Zelda: Link's Awakening.
    Addresses are based on DataCrystal documentation.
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
            # $C124: Link Y World Position (scroll offset + relative Y)
            # $C125: Link X World Position (scroll offset + relative X)
            # Normalizing by 255.0 to keep inputs roughly in [0,1]
            state['link_y'] = mem[0xC124] / 255.0
            state['link_x'] = mem[0xC125] / 255.0

            # $DBA5: Room index (unique ID for the current screen)
            state['room_id'] = mem[0xDBA5] / 255.0

            # --- Health & Status ---
            # $DB5A: Max Hearts (one byte)
            state['max_hearts'] = mem[0xDB5A] / 14.0  # Max is usually 14 hearts (0x0E)
            # $DB5B: Current Hearts (lower nibble seems to be fractional heart)
            state['cur_hearts'] = mem[0xDB5B] / 14.0

            # $DB00-$DB4C: Inventory Slots (Selected items, etc.)
            # We check specific inventory items instead of all slots

            # --- Inventory / Equipment (Booleans or counts) ---
            # $DB00: A Button Item
            # $DB01: B Button Item
            state['item_a'] = mem[0xDB00] / 255.0
            state['item_b'] = mem[0xDB01] / 255.0

            # $DB44: Shield Level (0=None, 1=Lv1, 2=Lv2)
            state['shield_level'] = mem[0xDB44] / 2.0

            # $DB4E: Sword Level (0=None, 1=Lv1, 2=Lv2)
            state['sword_level'] = mem[0xDB4E] / 2.0

            # $DB4D: Rupees (High byte and Low byte) - max 999
            # $DB5D: Rupees (Low)
            # $DB5E: Rupees (High)
            rupees = (mem[0xDB5E] << 8) + mem[0xDB5D]
            state['rupees'] = rupees / 999.0

            # $DB4F: Bombs count
            state['bombs'] = mem[0xDB4F] / 30.0  # Max usually 30 or 60

            # $DB55: Magic Powder count
            state['powder'] = mem[0xDB55] / 20.0

            # $DB45: Arrows count
            state['arrows'] = mem[0xDB45] / 30.0

            # --- Dungeon Specifics ---
            # $DBB0: Dungeon Floor/Map index
            state['dungeon_id'] = mem[0xDBB0] / 8.0

            # $DBB1: Compass flag (Bit 0) and Map flag (Bit 1) for current dungeon
            dungeon_flags = mem[0xDBB1]
            state['has_compass'] = 1.0 if (dungeon_flags & 0x02) else 0.0
            state['has_map'] = 1.0 if (dungeon_flags & 0x01) else 0.0
            state['has_beak'] = 1.0 if (dungeon_flags & 0x04) else 0.0
            state['has_nightmare_key'] = 1.0 if (dungeon_flags & 0x08) else 0.0

            # $DBB2: Small Keys count
            state['small_keys'] = mem[0xDBB2] / 9.0

            # --- Game Progress / Events ---
            # $DB06: Power Bracelet Level (0, 1, 2)
            state['bracelet_level'] = mem[0xDB06] / 2.0

            # $DB0E: Roc's Feather (1 if owned)
            state['feather'] = 1.0 if mem[0xDB0E] > 0 else 0.0

            # $DB11: Pegasus Boots (1 if owned)
            state['boots'] = 1.0 if mem[0xDB11] > 0 else 0.0

            # $DB65 - $DB6C: Instrument Flags (8 instruments)
            # We can sum them up to see total progress
            instruments = sum(1 for i in range(8) if mem[0xDB65 + i] > 0)
            state['instruments'] = instruments / 8.0

            # --- Player State Flags ---
            # $C128: Link Action/State (0=Stand, 1=Walk, etc.)
            state['link_action'] = mem[0xC128] / 255.0

            # $C14A: Link Facing Direction (0=Right, 1=Left, 2=Up, 3=Down) - approximate check
            state['link_facing'] = mem[0xC14A] / 4.0

            # --- System / UI ---
            # $FF4A: Window Y Position (Hardware Register)
            # If this is < 144, the Window layer (used for text/menus) is visible.
            # PyBoy memory usually maps IO registers at 0xFF00+.
            win_y = mem[0xFF4A]
            state['is_text_open'] = 1.0 if win_y < 144 else 0.0

        except Exception:
            # Fallback for safety
            # Create a zero-vector of the correct length (23 items extracted above)
            return np.zeros(26, dtype=np.float32)

        vec = np.array(list(state.values()), dtype=np.float32)
        return vec