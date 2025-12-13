from typing import Dict, Set, Tuple

def compute_reward(
        prev_vec,
        curr_vec,
        visited_positions: Dict[int, Set[Tuple[int, int]]],
        room_visited_limit):

    reward = 0.0


    LINK_Y = 0
    LINK_X = 1
    ROOM_ID = 3
    CUR_HEARTS = 6
    SWORD_LEVEL = 11
    SMALL_KEYS = 23

    REVISIT_PENALTY = -0.05      # small
    NO_MOVE_PENALTY = -0.02      # small "anti-camping" penalty
    NEW_TILE_REWARD = 0.5        # clearly better than penalties

    DEATH_PENALTY = -200.0  # strong penalty for dying

    try:
        # Room change reward
        if curr_vec[ROOM_ID] != prev_vec[ROOM_ID]:
            reward += 5.0

        # Detect death (hearts go from >0 to 0)
        if prev_vec[CUR_HEARTS] > 0 and curr_vec[CUR_HEARTS] == 0:
            print("you died")
            reward += DEATH_PENALTY

        # Health penalty
        if curr_vec[CUR_HEARTS] < prev_vec[CUR_HEARTS]:
            print("big ouch, something hit you")
            reward -= 10

        # Health gain (Finding hearts is good)
        if curr_vec[CUR_HEARTS] > prev_vec[CUR_HEARTS]:
            print("health up")
            reward += 0.5

        # Obtaining sword
        if curr_vec[SWORD_LEVEL] > prev_vec[SWORD_LEVEL]:
            reward += 500.0
            print("sword obtained")

        # Getting small keys
        if curr_vec[SMALL_KEYS] > prev_vec[SMALL_KEYS]:
            reward += 10.0

        # Coordinate-based exploration reward with per-room reset
        room_id = int(curr_vec[ROOM_ID])
        x = int(curr_vec[LINK_X])
        y = int(curr_vec[LINK_Y])

        prev_x = int(prev_vec[LINK_X])
        prev_y = int(prev_vec[LINK_Y])

        # ensure entry for this room
        if room_id not in visited_positions:
            visited_positions[room_id] = set()

        moved = (x != prev_x) or (y != prev_y)
        pos = (x, y)

        if moved:
            if pos not in visited_positions[room_id]:
                reward += NEW_TILE_REWARD
                visited_positions[room_id].add(pos)
                if len(visited_positions[room_id]) >= room_visited_limit:
                    visited_positions[room_id].clear()
            else:
                reward += REVISIT_PENALTY
        else:
            reward += NO_MOVE_PENALTY

    except Exception:
        # In the case of malformed vectors, no reward
        reward = 0.0

    return float(reward)
