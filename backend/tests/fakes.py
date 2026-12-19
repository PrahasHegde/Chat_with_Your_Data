"""Stand-ins for the model-backed services, plus helpers shared by the tests."""

import time
import zlib

import numpy as np


class HashEmbedder:
    """Deterministic bag-of-words vectors: texts sharing words are close."""

    def __init__(self, name="hash"):
        self.name = name

    def embed(self, texts):
        vectors = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in zip(vectors, texts, strict=True):
            for word in text.lower().split():
                row[zlib.crc32(word.encode()) % 64] += 1
            row /= np.linalg.norm(row) or 1
        return vectors


def is_plan(messages):
    return messages[0].content.startswith("You prepare the search")


class FakeLLM:
    """Replays `reply`, records prompts, and raises `error` after the reply if set.

    Requests to prepare a search are kept apart in `plans` and get `plan` as the reply.
    """

    def __init__(self):
        self.plan = "no plan"
        self.plans = []
        self.reply = ["The answer ", "is 42 [1]."]
        self.error = None
        self.calls = []

    async def stream(self, messages, model, on_switch=None):
        if is_plan(messages):
            self.plans.append((messages, model))
            yield self.plan
            return
        self.calls.append((messages, model))
        for token in self.reply:
            yield token
        if self.error:
            raise self.error


def wait_for(client, document_id):
    for _ in range(500):
        document = next(d for d in client.get("/api/documents").json() if d["id"] == document_id)
        if document["status"] in ("ready", "failed"):
            return document
        time.sleep(0.02)
    raise AssertionError("document never finished indexing")


class ScriptedLLM(FakeLLM):
    """Gives each call the next reply in `script`."""

    def __init__(self, *script):
        super().__init__()
        self.script = list(script)

    async def stream(self, messages, model, on_switch=None):
        if is_plan(messages):
            yield self.plan
            return
        self.calls.append((messages, model))
        yield self.script.pop(0)
