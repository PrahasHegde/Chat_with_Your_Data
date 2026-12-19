"""In-memory FAISS index keyed by chunk id.

The vectors themselves live in SQLite, so this can always be rebuilt and never has to be kept
consistent with a second file on disk.
"""

from threading import Lock

import faiss
import numpy as np


class VectorIndex:
    def __init__(self):
        self._index: faiss.IndexIDMap2 | None = None
        self._lock = Lock()

    def add(self, ids: list[int], vectors: np.ndarray) -> None:
        if not ids:
            return
        with self._lock:
            if self._index is None:
                self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(vectors.shape[1]))
            self._index.add_with_ids(vectors, np.asarray(ids, dtype=np.int64))

    def remove(self, ids: list[int]) -> None:
        with self._lock:
            if self._index is not None and ids:
                self._index.remove_ids(np.asarray(ids, dtype=np.int64))

    def search(self, vector: np.ndarray, allowed: list[int], limit: int) -> list[int]:
        """Return the ids nearest to `vector`, best first, considering only `allowed` ids."""
        with self._lock:
            if self._index is None or not allowed:
                return []
            selector = faiss.IDSelectorBatch(np.asarray(allowed, dtype=np.int64))
            _, ids = self._index.search(
                vector.reshape(1, -1), limit, params=faiss.SearchParameters(sel=selector)
            )
        return [int(i) for i in ids[0] if i != -1]
