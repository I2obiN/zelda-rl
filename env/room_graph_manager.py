from typing import Dict, Set
from collections import defaultdict

class RoomGraphManager:
    def __init__(self) -> None:
        # room_id -> set(neighbor_room_ids)
        self._graph: Dict[int, Set[int]] = defaultdict(set)

    @property
    def graph(self) -> Dict[int, Set[int]]:
        return self._graph

# global singleton instance
ROOM_GRAPH_MANAGER = RoomGraphManager()
