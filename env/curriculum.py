import enum

class Stage(enum.IntEnum):
    FIND_SWORD = 0
    ENTER_DUNGEON = 1
    FIRST_ROOMS = 2
    FULL_DUNGEON = 3

class Curriculum:
    def __init__(self):
        self.stage = Stage.FIND_SWORD

        self.rooms_visited = set()
        self.just_found_new_room = False  # set every time update() sees a new room

    def update(self, ram_vec):
        # reset flag each update; set to True only if a new room is discovered
        self.just_found_new_room = False

        try:
            room_id = int(ram_vec[3])  # adjust the index if needed
        except Exception:
            return

        if room_id not in self.rooms_visited:
            self.rooms_visited.add(room_id)
            print("new room found")
            self.just_found_new_room = True

    def modify_reward(self, r):
        # pure exploration shaping: extra reward when entering a new room
        BONUS = 5  # tune this
        if self.just_found_new_room:
            return r + BONUS
        return r
