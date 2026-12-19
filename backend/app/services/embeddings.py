"""Text embeddings. Anything with `name` and `embed` can stand in for the default.

Run `python -m app.services.embeddings` to download the model ahead of time.
"""

import os
from pathlib import Path
from threading import Lock
from typing import Protocol

import numpy as np

MODEL_FILE, TOKENIZER_FILE = "onnx/model.onnx", "tokenizer.json"
MAX_TOKENS = 256
BATCH_SIZE = 16


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalised float32 row per text."""


class OnnxEmbedder:
    """Runs a sentence-transformers model without PyTorch, which is too large for small hosts.

    Works with models that publish `onnx/model.onnx` and average their token vectors.
    """

    def __init__(self, name: str, directory: Path, threads: int = 0):
        """`threads` limits the CPU threads used; 0 uses every core."""
        self.name = name
        self.threads = threads
        self.directory = directory / name.replace("/", "--")
        self._model = None
        self._tokenizer = None
        self._lock = Lock()

    def download(self) -> None:
        from huggingface_hub import hf_hub_download

        for file in (MODEL_FILE, TOKENIZER_FILE):
            if not (self.directory / file).exists():
                hf_hub_download(self.name, file, local_dir=self.directory)

    def _load(self) -> None:
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"  # read while importing
        # Imported here to keep starting the app quick.
        import onnxruntime
        from tokenizers import Tokenizer

        self.download()
        tokenizer = Tokenizer.from_file(str(self.directory / TOKENIZER_FILE))
        tokenizer.enable_truncation(MAX_TOKENS)
        tokenizer.enable_padding()
        self._tokenizer = tokenizer
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = self.threads
        self._model = onnxruntime.InferenceSession(
            str(self.directory / MODEL_FILE), options, providers=["CPUExecutionProvider"]
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            if self._model is None:
                self._load()
            # Similar lengths together, so short texts are not padded to the longest one.
            order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
            rows: dict[int, np.ndarray] = {}
            for start in range(0, len(order), BATCH_SIZE):
                batch = order[start : start + BATCH_SIZE]
                rows.update(zip(batch, self._run([texts[i] for i in batch]), strict=True))
        return np.stack([rows[i] for i in range(len(texts))])

    def _run(self, texts: list[str]) -> np.ndarray:
        encoded = self._tokenizer.encode_batch(texts)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        inputs = {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
        }
        wanted = {i.name for i in self._model.get_inputs()}
        tokens = self._model.run(None, {k: v for k, v in inputs.items() if k in wanted})[0]
        weights = mask[:, :, None].astype(np.float32)
        means = (tokens * weights).sum(axis=1) / weights.sum(axis=1)
        return (means / np.linalg.norm(means, axis=1, keepdims=True)).astype(np.float32)


if __name__ == "__main__":
    from app.config import get_settings

    settings = get_settings()
    OnnxEmbedder(settings.embedding_model, settings.models_path).download()
