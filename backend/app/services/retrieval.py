"""Choose the passages to answer from.

Semantic and keyword (full-text) results for each search are fused by rank. The best passages are
then widened with the text around them, because the sentence that matters is often next door.
"""

import re
from itertools import groupby, zip_longest

from sqlalchemy import func, select, text
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.db import POSTGRES_WORDS, Chunk, Document
from app.schemas import Source
from app.services.embeddings import Embedder
from app.services.planning import DocumentInfo
from app.services.vector_index import VectorIndex

LOAD_BATCH = 5000
RRF_K = 60  # standard damping constant for reciprocal rank fusion
OPENING_CHARS = 150
# Keep passages short enough that a citation points somewhere specific.
MAX_PASSAGE_CHARS = 2200
MIN_OVERLAP = 20
# An overview reads at least this much of a passage, since less would say little.
MIN_PART = 0.4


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

    def documents(self, document_ids: list[str] | None) -> list[DocumentInfo]:
        """Each searchable document in scope, with its opening words."""
        statement = (
            select(Document.id, Document.name, func.substr(Chunk.text, 1, OPENING_CHARS))
            .outerjoin(Chunk, (Chunk.document_id == Document.id) & (Chunk.ordinal == 0))
            .where(*_scope(document_ids))
            .order_by(Document.created_at, Document.id)
        )
        with self.sessions() as session:
            return [
                DocumentInfo(id, name, " ".join((opening or "").split()))
                for id, name, opening in session.execute(statement)
            ]

    def retrieve(
        self,
        searches: list[str],
        document_ids: list[str] | None,
        focus: list[str] | None = None,
        budget: int | None = None,
    ) -> list[Source]:
        """Find passages for a set of searches, favouring the documents in `focus`.

        `budget` is how many characters to return, `context_chars` by default.
        """
        budget = budget or self.settings.context_chars
        with self.sessions() as session:
            if self._size(session, document_ids) <= self.settings.full_context_chars:
                # Small enough to read in full.
                return self._sources(session, _in(document_ids))

            rankings = [[] for _ in searches]
            vectors = self.embedder.embed(searches)
            for scope in [document_ids, *([focus] if focus else [])]:
                allowed = list(session.scalars(_chunk_ids(scope)))
                self._load_vectors(session, allowed)
                limit = self.settings.retrieval_candidates
                for search, vector, found in zip(searches, vectors, rankings, strict=True):
                    found.append(self.index.search(vector, allowed, limit))
                    found.append(_keyword_search(session, search, set(allowed), limit))
            # Taking turns gives every part of the question its best passages.
            chosen = self._widen(session, interleave([fuse(*found) for found in rankings]), budget)
            rank = {chunk_id: place for place, chunk_id in enumerate(chosen)}
            return self._sources(session, Chunk.id.in_(chosen), rank)

    def overview(self, document_ids: list[str] | None) -> list[Source]:
        """Read whole documents, or how each passage starts if they are too long for that.

        Of very long documents, an even spread of passages is read.
        """
        budget = self.settings.full_context_chars
        with self.sessions() as session:
            if self._size(session, document_ids) <= budget:
                return self._sources(session, _in(document_ids))
            rows = session.execute(
                select(Chunk.id, Chunk.document_id, func.length(Chunk.text))
                .join(Document)
                .where(*_scope(document_ids))
                .order_by(Document.created_at, Document.id, Chunk.ordinal)
            ).all()
            documents = [list(group) for _, group in groupby(rows, key=lambda row: row[1])]
            # Short documents are read in full, and what they leave over goes to longer ones.
            chosen: dict[int, int] = {}  # how many characters to read of each passage
            remaining = budget
            by_size = sorted(documents, key=lambda chunks: sum(c[2] for c in chunks))
            for position, chunks in enumerate(by_size):
                total = sum(c[2] for c in chunks)
                share = remaining // (len(by_size) - position)
                part = min(1.0, max(MIN_PART, share / total))
                if total * part > share:
                    count = max(1, int(share / part) * len(chunks) // total)
                    chunks = [chunks[i * len(chunks) // count] for i in range(count)]
                sizes = {c[0]: int(c[2] * part) for c in chunks}
                chosen |= sizes
                remaining = max(0, remaining - sum(sizes.values()))
            return self._sources(session, Chunk.id.in_(chosen), sizes=chosen)

    @staticmethod
    def _size(session, document_ids: list[str] | None) -> int:
        statement = select(func.sum(func.length(Chunk.text))).where(_in(document_ids))
        return session.scalar(statement) or 0

    def _load_vectors(self, session, ids: list[int]) -> None:
        missing = self.index.missing(ids)
        for start in range(0, len(missing), LOAD_BATCH):
            batch = missing[start : start + LOAD_BATCH]
            rows = session.execute(select(Chunk.id, Chunk.embedding).where(Chunk.id.in_(batch)))
            self.index.add({row.id: row.embedding for row in rows})

    def _widen(self, session, ranked: list[int], budget: int) -> list[int]:
        """Take the best passages, each with its neighbours, until there is enough to read."""
        ranked = ranked[: self.settings.retrieval_candidates]
        place = {
            row.id: (row.document_id, row.ordinal)
            for row in session.execute(
                select(Chunk.id, Chunk.document_id, Chunk.ordinal).where(Chunk.id.in_(ranked))
            )
        }
        nearby = {
            (row.document_id, row.ordinal): row
            for row in session.execute(
                select(
                    Chunk.id,
                    Chunk.document_id,
                    Chunk.ordinal,
                    func.length(Chunk.text).label("size"),
                ).where(
                    Chunk.document_id.in_({document for document, _ in place.values()}),
                    Chunk.ordinal.in_({o + d for _, o in place.values() for d in (-1, 0, 1)}),
                )
            )
        }
        chosen: dict[int, None] = {}  # keeps the order of importance
        size = 0
        # The best few with their surroundings, then as many further matches as fit.
        plan = [(i, (0, 1, -1)) for i in ranked[: self.settings.retrieval_k]]
        plan += [(i, (0,)) for i in ranked[self.settings.retrieval_k :]]
        for chunk_id, offsets in plan:
            if chunk_id not in place:  # deleted a moment ago
                continue
            document, ordinal = place[chunk_id]
            for offset in offsets:
                row = nearby.get((document, ordinal + offset))
                if row is None or row.id in chosen:
                    continue
                if chosen and size + row.size > budget:
                    return list(chosen)
                chosen[row.id] = None
                size += row.size
        return list(chosen)

    @staticmethod
    def _sources(
        session,
        condition,
        rank: dict[int, int] | None = None,
        sizes: dict[int, int] | None = None,
    ) -> list[Source]:
        """Load chunks, joining those that follow each other on the same page."""
        rows = session.execute(
            select(Chunk, Document.name)
            .join(Document)
            .where(condition)
            .order_by(Document.created_at, Document.id, Chunk.ordinal)
        ).all()
        passages: list[tuple[int, Source]] = []
        previous: Chunk | None = None
        for chunk, name in rows:
            importance = rank[chunk.id] if rank else 0
            passage = shorten(chunk.text, sizes[chunk.id]) if sizes else chunk.text
            if (
                previous is not None
                and (previous.document_id, previous.page) == (chunk.document_id, chunk.page)
                and previous.ordinal + 1 == chunk.ordinal
                and len(passages[-1][1].text) + len(passage) <= MAX_PASSAGE_CHARS
            ):
                best, source = passages[-1]
                source.text = join(source.text, passage)
                passages[-1] = (min(best, importance), source)
            else:
                source = Source(
                    index=0,
                    document_id=chunk.document_id,
                    document_name=name,
                    page=chunk.page,
                    text=passage,
                )
                passages.append((importance, source))
            previous = chunk
        passages.sort(key=lambda passage: passage[0])  # stable: reading order without a rank
        return [
            source.model_copy(update={"index": number})
            for number, (_, source) in enumerate(passages, start=1)
        ]


def shorten(text: str, size: int) -> str:
    """Cut a passage off after the last sentence or line that fits."""
    if len(text) <= size:
        return text
    cut = max(text.rfind(end, size // 2, size) for end in (". ", ".\n", "\n"))
    return text[: cut + 1 if cut > 0 else size].rstrip() + " …"


def join(first: str, second: str) -> str:
    """Append a passage to the one before it, without the text they share."""
    title, separator, body = second.partition("\n")
    if separator and first.startswith(f"{title}\n"):
        second = body  # the same section: do not repeat its heading
    for size in range(min(len(first), len(second)), MIN_OVERLAP - 1, -1):
        if first.endswith(second[:size]):
            return first + second[size:]
    return f"{first}\n{second}"


def _scope(document_ids: list[str] | None) -> list:
    conditions = [Document.status == "ready"]
    if document_ids is not None:
        conditions.append(Document.id.in_(document_ids))
    return conditions


def _chunk_ids(document_ids: list[str] | None):
    return select(Chunk.id).join(Document).where(*_scope(document_ids))


def _in(document_ids: list[str] | None):
    return Chunk.id.in_(_chunk_ids(document_ids))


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


def interleave(rankings: list[list[int]]) -> list[int]:
    """Merge rankings by taking the next best item from each in turn, without repeats."""
    turns = zip_longest(*rankings)
    return list(dict.fromkeys(item for turn in turns for item in turn if item is not None))
