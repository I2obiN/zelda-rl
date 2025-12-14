import os
import pickle

from typing import Dict, Set, MutableMapping
from collections import defaultdict

GRAPH_SAVE_PATH = "room_graph.pkl"

class RoomGraphManager:
    def __init__(self) -> None:
        # room_id -> set(neighbor_room_ids)
        self._graph: Dict[int, Set[int]] = defaultdict(set)
        self._external_graph: MutableMapping | None = None

    @property
    def graph(self) -> Dict[int, Set[int]]:
        # If using an external/shared mapping, wrap its values as sets on read
        if self._external_graph is not None:
            # expose a dict[int, set[int]] view over the external mapping
            return defaultdict(
                set,
                {
                    int(k): set(map(int, v))
                    for k, v in self._external_graph.items()
                },
            )
        return self._graph

    def _store(self, graph: Dict[int, Set[int]]) -> None:
        """Store `graph` into either internal or external backing."""
        if self._external_graph is not None:
            for k, v in graph.items():
                self._external_graph[int(k)] = list(v)
        else:
            self._graph = defaultdict(set, {int(k): set(v) for k, v in graph.items()})

    def set_external_graph(self, backing: MutableMapping) -> None:
        """
        Use an external (e.g. Manager().dict()) mapping as the backing store.
        Values are stored as lists for pickling / manager compatibility.
        """
        self._external_graph = backing
        # initialize external mapping from the current local graph, if any
        if self._graph:
            self._store(self._graph)

    def save(self, path: str = GRAPH_SAVE_PATH) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        g = self.graph
        with open(path, "wb") as f:
            serializable = {k: list(v) for k, v in g.items()}
            pickle.dump(serializable, f)

    def load(self, path: str = GRAPH_SAVE_PATH) -> None:
        if not os.path.exists(path):
            return
        with open(path, "rb") as f:
            data = pickle.load(f)
        g = {int(k): set(map(int, v)) for k, v in data.items()}
        self._store(g)

# global singleton instance
ROOM_GRAPH_MANAGER = RoomGraphManager()
ROOM_GRAPH_MANAGER.load()
