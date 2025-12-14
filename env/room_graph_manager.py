import os
import pickle

from typing import Dict, Set
from collections import defaultdict

GRAPH_SAVE_PATH = "room_graph.pkl"

class RoomGraphManager:
    def __init__(self) -> None:
        # room_id -> set(neighbor_room_ids)
        self._graph: Dict[int, Set[int]] = defaultdict(set)

    @property
    def graph(self) -> Dict[int, Set[int]]:
        return self._graph

    def save(self, path: str = GRAPH_SAVE_PATH) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            # convert sets to lists for pickle safety / future flexibility
            serializable = {k: list(v) for k, v in self._graph.items()}
            pickle.dump(serializable, f)

    def load(self, path: str = GRAPH_SAVE_PATH) -> None:
        if not os.path.exists(path):
            return
        with open(path, "rb") as f:
            data = pickle.load(f)
        # rebuild as defaultdict(set)
        self._graph = defaultdict(
            set,
            {int(k): set(map(int, v)) for k, v in data.items()},
        )

# global singleton instance
ROOM_GRAPH_MANAGER = RoomGraphManager()
ROOM_GRAPH_MANAGER.load()
