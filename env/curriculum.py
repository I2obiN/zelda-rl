import enum

class Stage(enum.IntEnum):
    FIND_SWORD = 0
    ENTER_DUNGEON = 1
    FIRST_ROOMS = 2
    FULL_DUNGEON = 3

class Curriculum:
    def __init__(self):
        self.stage = Stage.FIND_SWORD

    def update(self, ram_vec):
        # ram_vec ordering: [player_x, player_y, map_id, health, has_sword, small_keys, room_x, room_y]
        has_sword = False
        try:
            has_sword = bool(ram_vec[4])
        except Exception:
            pass

        if self.stage == Stage.FIND_SWORD and has_sword:
            self.stage = Stage.ENTER_DUNGEON

    def modify_reward(self, r):
        if self.stage == Stage.FIND_SWORD:
            return r
        if self.stage == Stage.ENTER_DUNGEON:
            return r * 1.2
        if self.stage == Stage.FIRST_ROOMS:
            return r * 1.5
        return r * 2.0
