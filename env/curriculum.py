import enum

class Stage(enum.IntEnum):
    FIND_SWORD = 0
    ENTER_DUNGEON = 1
    FIRST_ROOMS = 2
    FULL_DUNGEON = 3

class Curriculum:
    def __init__(self):
        self.stage = Stage.FIND_SWORD
        self.rooms_visited = set()  # Track rooms for FIRST_ROOMS stage

    def update(self, ram_vec):
        # ram_vec ordering: [link_y, link_x, room_id, max_hearts, cur_hearts, item_a, item_b, shield, sword, rupees, bombs, powder, arrows, dungeon_id, has_compass, has_map, has_beak, has_nightmare_key, small_keys, bracelet, feather, boots, instruments, link_action, link_facing, is_text_open]
        has_sword = False
        in_dungeon = False
        has_instrument = False
        try:
            has_sword = ram_vec[8] > 0
            in_dungeon = ram_vec[13] > 0
            has_instrument = ram_vec[22] > 0
            room_id = int(ram_vec[2])
            self.rooms_visited.add(room_id)
        except Exception:
            pass

        if self.stage == Stage.FIND_SWORD and has_sword:
            self.stage = Stage.ENTER_DUNGEON
        elif self.stage == Stage.ENTER_DUNGEON and in_dungeon:
            self.stage = Stage.FIRST_ROOMS
        elif self.stage == Stage.FIRST_ROOMS and len(self.rooms_visited) >= 5:  # Arbitrary threshold for "first rooms"
            self.stage = Stage.FULL_DUNGEON
        elif self.stage == Stage.FULL_DUNGEON and has_instrument:
            # Reset or stay, depending on your needs
            pass

    def modify_reward(self, r):
        if self.stage == Stage.FIND_SWORD:
            return r
        if self.stage == Stage.ENTER_DUNGEON:
            return r * 1.2
        if self.stage == Stage.FIRST_ROOMS:
            return r * 1.5
        return r * 2.0