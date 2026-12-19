"""Text embeddings. Anything with `name` and `embed` can stand in for the default."""

from threading import Lock
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalised float32 row per text."""


class SentenceTransformerEmbedder:
    def __init__(self, name: str):
        self.name = name
        self._model = None
        self._lock = Lock()

    def embed(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            if self._model is None:
                # Imported here because loading torch takes several seconds.
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.name)
            vectors = self._model.encode(
                texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False
            )
        return np.asarray(vectors, dtype=np.float32)
