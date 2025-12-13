from typing import Dict, Set, Tuple, Optional
from collections import deque

# effectively our map of the world: room_id -> set(neighbor_room_ids)
ROOM_GRAPH: Dict[int, Set[int]] = {}

# Last potential value to compute φ(s_t+1) - φ(s_t) (black magic)
LAST_ROOM_PHI: Optional[float] = None

GOAL_ROOM_ID = 242  # sword room id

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

    REVISIT_PENALTY = -0.5      # small
    NO_MOVE_PENALTY = -0.5      # small "anti-camping" penalty
    NEW_TILE_REWARD = 0.5        # clearly better than penalties

    DEATH_PENALTY = -200.0  # strong penalty for dying

    try:
        # derive room ids once
        prev_room_id = int(prev_vec[ROOM_ID])
        curr_room_id = int(curr_vec[ROOM_ID])

        # Room change reward
        if curr_vec[ROOM_ID] != prev_vec[ROOM_ID]:
            reward += 10
            _update_room_graph(prev_room_id, curr_room_id)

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

        # --- approach-goal shaping using learned ROOM_GRAPH ---

        has_sword = curr_vec[SWORD_LEVEL] > 0
        reward += _apply_room_shaping(prev_room_id, curr_room_id, has_sword)

    except Exception:
        # In the case of malformed vectors, no reward
        reward = 0.0

    return float(reward)

def _apply_room_shaping(prev_room_id: int, curr_room_id: int, has_sword: bool) -> float:
    """
    Compute potential-based shaping term using the learned ROOM_GRAPH.
    Does not touch compute_reward's signature or external state beyond module globals.
    """
    global LAST_ROOM_PHI

    if has_sword:
        LAST_ROOM_PHI = None
        return 0.0

    curr_phi = _room_potential(curr_room_id)
    prev_phi = LAST_ROOM_PHI if LAST_ROOM_PHI is not None else _room_potential(prev_room_id)
    shaping = curr_phi - prev_phi
    LAST_ROOM_PHI = curr_phi
    return shaping


def _update_room_graph(prev_room_id: int, curr_room_id: int) -> None:
    """
    Update ROOM_GRAPH with an undirected edge between previous and current room.
    Also prints the graph when a new room or edge is discovered.
    """
    # detect if rooms are new before update
    prev_is_new_room = prev_room_id not in ROOM_GRAPH
    curr_is_new_room = curr_room_id not in ROOM_GRAPH

    # detect if the edge is new before update
    edge_is_new = (
        not prev_is_new_room
        and curr_room_id not in ROOM_GRAPH.get(prev_room_id, set())
    )

    # update graph
    ROOM_GRAPH.setdefault(prev_room_id, set()).add(curr_room_id)
    ROOM_GRAPH.setdefault(curr_room_id, set()).add(prev_room_id)

    # if we discovered a new room or a new edge, print a summary
    if prev_is_new_room or curr_is_new_room or edge_is_new:
        print("[ROOM_GRAPH] updated:")
        for room, neighbors in sorted(ROOM_GRAPH.items()):
            print(f"  room {room} -> {sorted(neighbors)}")


def _bfs_distance(
    graph: Dict[int, Set[int]],
    start: int,
    goal: int,
    max_depth: int = 50,
) -> Optional[int]:
    """
    Breadth-first search distance in the learned room graph.
    Returns the number of edges from start to goal, or None if unreachable in the known graph.
    """
    if start == goal:
        return 0
    if start not in graph:
        return None

    visited = {start}
    queue = deque([(start, 0)])

    while queue:
        node, dist = queue.popleft()
        if dist >= max_depth:
            continue
        for nb in graph.get(node, ()):
            if nb == goal:
                return dist + 1
            if nb not in visited:
                visited.add(nb)
                queue.append((nb, dist + 1))

    return None


def _room_potential(room_id: int) -> float:
    """
    Potential based on the shortest known path length in ROOM_GRAPH to GOAL_ROOM_ID.
    Higher (less negative) when graph-distance to goal is smaller.
    If goal not yet connected, returns 0.0 (no shaping).
    """
    dist = _bfs_distance(ROOM_GRAPH, room_id, GOAL_ROOM_ID)
    if dist is None:
        return 0.0
    return -float(dist)