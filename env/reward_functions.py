def compute_reward(prev_vec, curr_vec):
    """
    prev_vec and curr_vec are numpy arrays produced by ZeldaRAM.extract()
    Their ordering follows ram_extract.py: [player_x, player_y, map_id, health, has_sword, small_keys, room_x, room_y]
    """
    reward = 0.0


    LINK_Y = 0
    LINK_X = 1
    ROOM_ID = 3
    MAX_HEARTS = 7
    CUR_HEARTS = 6

    SWORD_LEVEL = 11
    RUPEES = 12
    SMALL_KEYS = 23
    HAS_NIGHTMARE_KEY = 22
    INSTRUMENTS = 27

    try:
        # Room change reward
        if curr_vec[ROOM_ID] != prev_vec[ROOM_ID]:
            reward += 1.0

        # Health penalty
        if curr_vec[CUR_HEARTS] < prev_vec[CUR_HEARTS]:
            reward -= 0.5

        # Health gain (Finding hearts is good)
        if curr_vec[CUR_HEARTS] > prev_vec[CUR_HEARTS]:
            reward += 0.5

        # Obtaining sword
        if curr_vec[SWORD_LEVEL] > prev_vec[SWORD_LEVEL]:
            reward += 20.0

        # Getting small keys
        if curr_vec[SMALL_KEYS] > prev_vec[SMALL_KEYS]:
            reward += 10.0

        # Idle penalty
        # If position (X, Y) and Room ID are identical, slight penalty
        if (curr_vec[LINK_X] == prev_vec[LINK_X] and
            curr_vec[LINK_Y] == prev_vec[LINK_Y]):
            reward -= 0.5 # Small penalty to encourage movement

        # Move reward
        # slight reward for exploration
        if (curr_vec[LINK_X] != prev_vec[LINK_X] and
            curr_vec[LINK_Y] != prev_vec[LINK_Y]):
            reward += 0.5 # Small penalty to encourage movement

    except Exception:
        # In the case of malformed vectors, no reward
        reward = 0.0

    return float(reward)
