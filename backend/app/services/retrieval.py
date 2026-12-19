"""Hybrid retrieval: semantic and keyword (full-text) results fused by rank."""

import re

from sqlalchemy import func, select, text
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.db import POSTGRES_WORDS, Chunk, Document
from app.schemas import Source
from app.services.embeddings import Embedder
from app.services.vector_index import VectorIndex

LOAD_BATCH = 5000
RRF_K = 60  # standard damping constant for reciprocal rank fusion


class Retriever:
    def __init__(
        self, settings: Settings, sessions: sessionmaker, embedder: Embedder, index: VectorIndex
    ):
        self.settings = settings
        self.sessions = sessions
        self.embedder = embedder
        self.index = index

    def has_documents(self, document_ids: list[str] | None) -> bool:
        with self.sessions() as session:
            return session.scalar(select(Document.id).where(*_scope(document_ids))) is not None

    def documents(self, document_ids: list[str] | None) -> list[tuple[str, str]]:
        """The (id, name) of each searchable document in scope."""
        statement = select(Document.id, Document.name).where(*_scope(document_ids))
        with self.sessions() as session:
            rows = session.execute(statement.order_by(Document.created_at, Document.id))
            return [(row.id, row.name) for row in rows]

    def retrieve(self, query: str, document_ids: list[str] | None) -> list[Source]:
        with self.sessions() as session:
            in_scope = select(Chunk.id).join(Document).where(*_scope(document_ids))
            total = session.scalar(
                select(func.sum(func.length(Chunk.text))).where(Chunk.id.in_(in_scope))
            )
            if not total:
                return []

            statement = select(Chunk, Document.name).join(Document)
            if total <= self.settings.full_context_chars:
                # Small enough to read in full, which also makes "summarise this" work.
                rows = session.execute(
                    statement.where(Chunk.id.in_(in_scope)).order_by(
                        Document.created_at, Document.id, Chunk.ordinal
                    )
                ).all()
            else:
                allowed = list(session.scalars(in_scope))
                limit = self.settings.retrieval_candidates
                self._load_vectors(session, allowed)
                ranked = fuse(
                    self.index.search(self.embedder.embed([query])[0], allowed, limit),
                    _keyword_search(session, query, set(allowed), limit),
                )[: self.settings.retrieval_k]
                found = {
                    row.Chunk.id: row
                    for row in session.execute(statement.where(Chunk.id.in_(ranked)))
                }
                rows = [found[i] for i in ranked if i in found]

        return [
            Source(
                index=number,
                document_id=chunk.document_id,
                document_name=name,
                page=chunk.page,
                text=chunk.text,
            )
            for number, (chunk, name) in enumerate(rows, start=1)
        ]

    def _load_vectors(self, session, ids: list[int]) -> None:
        missing = self.index.missing(ids)
        for start in range(0, len(missing), LOAD_BATCH):
            batch = missing[start : start + LOAD_BATCH]
            rows = session.execute(select(Chunk.id, Chunk.embedding).where(Chunk.id.in_(batch)))
            self.index.add({row.id: row.embedding for row in rows})


def _scope(document_ids: list[str] | None) -> list:
    conditions = [Document.status == "ready"]
    if document_ids is not None:
        conditions.append(Document.id.in_(document_ids))
    return conditions


def _keyword_search(session, query: str, allowed: set[int], limit: int) -> list[int]:
    words = re.findall(r"\w+", query)
    if not words:
        return []
    # Quoting each word keeps search operators in the question from being interpreted.
    if session.get_bind().dialect.name == "postgresql":
        match = " | ".join(f"'{word[:100]}'" for word in words)
        statement = f"""
            SELECT id FROM chunks, to_tsquery('english', :match) query
            WHERE {POSTGRES_WORDS} @@ query
            ORDER BY ts_rank({POSTGRES_WORDS}, query) DESC, id"""
    else:
        match = " OR ".join(f'"{word}"' for word in words)
        statement = "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH :match ORDER BY rank"
    rows = session.execute(text(statement), {"match": match})
    return [rowid for (rowid,) in rows if rowid in allowed][:limit]


def fuse(*rankings: list[int]) -> list[int]:
    """Reciprocal rank fusion: reward items that rank well in several lists."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1 / (RRF_K + rank + 1)
    return sorted(scores, key=scores.__getitem__, reverse=True)
