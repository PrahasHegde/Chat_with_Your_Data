"""Embeddings kept in memory by chunk id.

A cache of what the database holds: chunks never change and their ids are never reused, so it can
be filled on demand and several servers need no coordination.
"""

from threading import Lock

import numpy as np


class VectorIndex:
    def __init__(self):
        self._vectors: dict[int, np.ndarray] = {}
        self._lock = Lock()

    def missing(self, ids: list[int]) -> list[int]:
        with self._lock:
            return [i for i in ids if i not in self._vectors]

    def add(self, embeddings: dict[int, bytes]) -> None:
        vectors = {i: np.frombuffer(data, np.float32) for i, data in embeddings.items()}
        with self._lock:
            self._vectors.update(vectors)

    def remove(self, ids: list[int]) -> None:
        with self._lock:
            for i in ids:
                self._vectors.pop(i, None)

    def search(self, vector: np.ndarray, allowed: list[int], limit: int) -> list[int]:
        """Return the ids nearest to `vector`, best first, considering only `allowed` ids."""
        with self._lock:
            found = [(i, v) for i in allowed if (v := self._vectors.get(i)) is not None]
        if not found:
            return []
        ids, vectors = zip(*found, strict=True)
        scores = np.stack(vectors) @ vector
        return [ids[i] for i in np.argsort(-scores, kind="stable")[:limit]]
