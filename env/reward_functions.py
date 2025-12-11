def compute_reward(prev_vec, curr_vec):
    """
    prev_vec and curr_vec are numpy arrays produced by ZeldaRAM.extract()
    Their ordering follows ram_extract.py: [player_x, player_y, map_id, health, has_sword, small_keys, room_x, room_y]
    """
    reward = 0.0
    # indices for readability
    PLAYER_X = 0
    PLAYER_Y = 1
    MAP_ID = 2
    HEALTH = 3
    HAS_SWORD = 4
    SMALL_KEYS = 5
    ROOM_X = 6
    ROOM_Y = 7

    try:
        # Room change reward
        if curr_vec[ROOM_X] != prev_vec[ROOM_X] or curr_vec[ROOM_Y] != prev_vec[ROOM_Y]:
            reward += 2.0

        # Map change reward
        if curr_vec[MAP_ID] != prev_vec[MAP_ID]:
            reward += 5.0

        # Health penalty
        if curr_vec[HEALTH] < prev_vec[HEALTH]:
            reward -= 1.0

        # Obtaining sword
        if curr_vec[HAS_SWORD] > prev_vec[HAS_SWORD]:
            reward += 20.0

        # Getting small keys
        if curr_vec[SMALL_KEYS] > prev_vec[SMALL_KEYS]:
            reward += 10.0

        # Idle penalty
        if curr_vec[PLAYER_X] == prev_vec[PLAYER_X] and curr_vec[PLAYER_Y] == prev_vec[PLAYER_Y]:
            reward -= 0.01
    except Exception:
        # In case of malformed vectors, no reward
        reward = 0.0

    return float(reward)
