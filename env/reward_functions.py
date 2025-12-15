from typing import Dict, Set, Tuple, Optional
from collections import deque
from env.room_graph_manager import ROOM_GRAPH_MANAGER

# Last potential value to compute φ(s_t+1) - φ(s_t) (black magic)
LAST_ROOM_PHI: Optional[float] = None
LAST_FURTHEST_PHI: Optional[float] = None

ANCHOR_ROOM_ID: Optional[int] = None  # will be set to the first observed room

# short history for anti-cornering / anti-loop shaping:
# list of (room_id, x, y)
POSITION_HISTORY: list[Tuple[int, int, int]] = []
MAX_HISTORY_LEN: int = 30

# streak of consecutive new coordinates (across rooms)
CONSEC_NEW_TILE_STREAK: int = 0
NEW_TILE_MULTIPLIER: float = 1.0
NEW_TILE_REWARD: float = 7.0

GOAL_ROOM_ID = 242  # sword room id

def compute_reward(
        prev_vec,
        curr_vec,
        visited_positions: Dict[int, Set[Tuple[int, int]]],
        room_visited_limit):

    global NEW_TILE_REWARD, CONSEC_NEW_TILE_STREAK, POSITION_HISTORY

    reward = 0.0

    LINK_Y = 0
    LINK_X = 1
    ROOM_ID = 3
    CUR_HEARTS = 6
    SWORD_LEVEL = 11
    SMALL_KEYS = 23

    REVISIT_PENALTY = -5      # small
    NO_MOVE_PENALTY = -5      # small "anti-camping" penalty
    EDGE_DISCOVERY_REWARD = 80.0  # moderate reward for discovering new room connections
    ROOM_REVISIT_PENALTY = -20     # moderate penalty for revisiting rooms

    DEATH_PENALTY = -20.0  # strong penalty for dying

    # extra shaping for consecutive new tiles
    STREAK_BONUS = 70.0

    try:
        # derive room ids once
        prev_room_id = int(prev_vec[ROOM_ID])
        curr_room_id = int(curr_vec[ROOM_ID])

        # Room change and exploration reward
        if curr_vec[ROOM_ID] != prev_vec[ROOM_ID]:
            reward += 1
            edge_is_new = _update_room_graph(prev_room_id, curr_room_id)
            if edge_is_new:
                reward += EDGE_DISCOVERY_REWARD

            # room revisit penalty: only if we already have seen this room
            room_seen_before = (
                    curr_room_id in visited_positions
                    and len(visited_positions[curr_room_id]) > 0
            )
            if room_seen_before and not edge_is_new:
                reward += ROOM_REVISIT_PENALTY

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
            reward += 10

        # Obtaining sword
        if curr_vec[SWORD_LEVEL] > prev_vec[SWORD_LEVEL]:
            reward += 1000.0
            print("sword obtained")

        # Getting small keys
        if curr_vec[SMALL_KEYS] > prev_vec[SMALL_KEYS]:
            reward += 10.0
            print("small key found")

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
                CONSEC_NEW_TILE_STREAK += 1
                NEW_TILE_REWARD += 1
                if CONSEC_NEW_TILE_STREAK >= 10:
                    reward += STREAK_BONUS
                    CONSEC_NEW_TILE_STREAK = 0  # reset after bonus
                    NEW_TILE_REWARD = 7.0
                reward += NEW_TILE_REWARD * NEW_TILE_MULTIPLIER
                if NEW_TILE_REWARD > 100:
                    NEW_TILE_REWARD = 7.0
                visited_positions[room_id].add(pos)
                if len(visited_positions[room_id]) >= room_visited_limit:
                    visited_positions[room_id].clear()
            else:
                CONSEC_NEW_TILE_STREAK = 0
                reward += -5
                NEW_TILE_REWARD = 7.0
        else:
            reward += NO_MOVE_PENALTY
            CONSEC_NEW_TILE_STREAK = 0
            NEW_TILE_REWARD = 7.0

        # --- anti-cornering / anti-loop shaping (room_id, x, y history) ---
        room_id = curr_room_id
        x = int(curr_vec[LINK_X])
        y = int(curr_vec[LINK_Y])

        curr_pos = (room_id, x, y)
        POSITION_HISTORY.append(curr_pos)
        if len(POSITION_HISTORY) > MAX_HISTORY_LEN:
            POSITION_HISTORY.pop(0)

        loop_penalty = 0.0

        # 1\) small oscillation penalty: A->B->A (tight back/forth)
        if len(POSITION_HISTORY) >= 3:
            a, b, c = POSITION_HISTORY[-3:]
            if a == c and a != b:
                loop_penalty -= 5  # stronger

        # 2\) longer oscillation: A->B->C->B or A->B->A->B pattern
        if len(POSITION_HISTORY) >= 4:
            a, b, c, d = POSITION_HISTORY[-4:]
            # pattern like A B A B or A B C B (small line/triangle loops)
            if (a == c and b == d and a != b) or (b == d and b != c):
                loop_penalty -= 20  # very strong

        # 3\) stagnation: almost not moving in the same room
        if len(POSITION_HISTORY) >= 15:
            last_window = POSITION_HISTORY[-15:]
            rooms = {r for (r, _, _) in last_window}
            if len(rooms) == 1:
                xs = [px for (_, px, _) in last_window]
                ys = [py for (_, _, py) in last_window]
                dx = max(xs) - min(xs)
                dy = max(ys) - min(ys)

                # basically the same tile or 1-step jitter
                if dx <= 1 and dy <= 1:
                    loop_penalty -= 7.0
                # same tiny 2x2 region
                elif dx <= 2 and dy <= 2:
                    loop_penalty -= 10

        reward += loop_penalty
        # ---------------------------------------------------------------

        # --- approach-goal shaping using learned ROOM_GRAPH ---
        has_sword = curr_vec[SWORD_LEVEL] > 0
        reward += _apply_room_shaping(prev_room_id, curr_room_id, has_sword)

        # shaping toward the furthest edge room (only while we care)
        if not has_sword:
            reward += _apply_outward_shaping(prev_room_id, curr_room_id)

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


def _update_room_graph(prev_room_id: int, curr_room_id: int):
    """
    Update ROOM_GRAPH with an undirected edge between previous and current room.
    Also prints the graph when a new room or edge is discovered.
    """
    graph = ROOM_GRAPH_MANAGER.graph
    # detect if rooms are new before update
    prev_is_new_room = prev_room_id not in graph
    curr_is_new_room = curr_room_id not in graph

    # detect if the edge is new before update
    edge_is_new = (
        not prev_is_new_room
        and curr_room_id not in graph.get(prev_room_id, set())
    )

    # update graph
    graph.setdefault(prev_room_id, set()).add(curr_room_id)
    graph.setdefault(curr_room_id, set()).add(prev_room_id)

    # persist updates back into the underlying manager
    ROOM_GRAPH_MANAGER._store(graph)

    return edge_is_new


def _bfs_distance(
    start: int,
    goal: int,
    max_depth: int = 50,
) -> Optional[int]:
    """
    Breadth-first search distance in the learned room graph.
    Returns the number of edges from start to goal, or None if unreachable in the known graph.
    """
    graph = ROOM_GRAPH_MANAGER.graph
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
    If the goal is not yet connected, returns 0.0 (no shaping).
    """
    dist = _bfs_distance(room_id, GOAL_ROOM_ID)
    if dist is None:
        return 0.0
    return -float(dist)

def _ensure_anchor_room(curr_room_id: int) -> int:
    """
    Ensure we have a fixed anchor room id.
    Use the first observed room as the anchor.
    """
    global ANCHOR_ROOM_ID
    if ANCHOR_ROOM_ID is None:
        ANCHOR_ROOM_ID = curr_room_id
    return ANCHOR_ROOM_ID

def _outward_potential(room_id: int) -> float:
    """
    Potential that increases with graph-distance from ANCHOR_ROOM_ID.
    Encourages moving outward from the starting/anchor room toward outer rooms.
    """
    if ANCHOR_ROOM_ID is None:
        return 0.0

    dist = _bfs_distance(ANCHOR_ROOM_ID, room_id)
    if dist is None:
        return 0.0

    # Simply use positive distance: further from anchor => larger potential
    return float(dist)

def _apply_outward_shaping(prev_room_id: int, curr_room_id: int) -> float:
    """
    Potential-based shaping that rewards moving outward from the anchor room
    along the discovered graph (encouraging exploration of outer rooms).
    """
    global LAST_FURTHEST_PHI

    # ensure anchor is set based on the earliest room we see
    _ensure_anchor_room(curr_room_id)

    curr_phi = _outward_potential(curr_room_id)
    prev_phi = LAST_FURTHEST_PHI if LAST_FURTHEST_PHI is not None else _outward_potential(prev_room_id)
    shaping = curr_phi - prev_phi
    LAST_FURTHEST_PHI = curr_phi
    return shaping