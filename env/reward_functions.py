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

    # penalty for revisiting same tile in same room
    REVISIT_PENALTY = -5.0

    try:
        # Room change reward
        if curr_vec[ROOM_ID] != prev_vec[ROOM_ID]:
            reward += 5.0

        # Health penalty
        if curr_vec[CUR_HEARTS] < prev_vec[CUR_HEARTS]:
            reward -= 10

        # Health gain (Finding hearts is good)
        if curr_vec[CUR_HEARTS] > prev_vec[CUR_HEARTS]:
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

        if moved and pos not in visited_positions[room_id]:
            reward += 2.0
            visited_positions[room_id].add(pos)

            # reset when room is relatively explored
            if len(visited_positions[room_id]) >= room_visited_limit:
                visited_positions[room_id].clear()
        else:
            # revisiting a known tile: small negative reward
            reward += REVISIT_PENALTY

        # # Move reward legacy code
        # # slight reward for exploration
        # if (curr_vec[LINK_X] != prev_vec[LINK_X] or
        #     curr_vec[LINK_Y] != prev_vec[LINK_Y]):
        #     reward += 1

    except Exception:
        # In the case of malformed vectors, no reward
        reward = 0.0

    return float(reward)
