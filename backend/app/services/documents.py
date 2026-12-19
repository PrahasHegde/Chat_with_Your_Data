"""Document lifecycle: store the upload, index it in the background, delete it."""

import hashlib
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from threading import Lock
from typing import BinaryIO

from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.db import Chunk, Conversation, Document, IndexingJob, new_id, now
from app.errors import AppError, Conflict, NotFound, ParseError, TooLarge, UnsupportedType
from app.services import chunking, parsers
from app.services.embeddings import Embedder
from app.services.storage import FileStore, PartialUploads
from app.services.tables import EXTENSIONS as TABLE_EXTENSIONS
from app.services.tables import TableStore
from app.services.vector_index import VectorIndex

logger = logging.getLogger(__name__)

# On serverless hosts a request lasts at most 5 minutes, and indexing ends with its request.
INTERRUPTED_AFTER = timedelta(minutes=6)

# Runs a function with its arguments once the response has been sent.
Defer = Callable[..., None]


class DocumentService:
    def __init__(
        self,
        settings: Settings,
        sessions: sessionmaker,
        embedder: Embedder,
        index: VectorIndex,
        tables: TableStore,
        files: FileStore,
    ):
        self.settings = settings
        self.sessions = sessions
        self.embedder = embedder
        self.index = index
        self.tables = tables
        self.files = files
        self.partial = PartialUploads(sessions)
        self.tesseract = (
            parsers.find_tesseract(settings.tesseract_cmd) if settings.ocr_enabled else None
        )
        self._chunker = chunking.Chunker(settings.chunk_size, settings.chunk_overlap)
        # Documents indexed in another way are not comparable and have to be indexed again.
        self.index_version = f"{embedder.name}#{chunking.VERSION}"
        # One worker: parsing and embedding are CPU-bound and already use every core.
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")
        self._indexing = Lock()  # the same limit for serverless requests, which skip the worker

    # ---- lifecycle -----------------------------------------------------------------------

    def start(self) -> None:
        """Resume work a previous run did not finish."""
        if self.settings.serverless:
            return  # nothing runs between requests; see `list_all`
        with self.sessions() as session:
            documents = session.scalars(select(Document).order_by(Document.created_at)).all()
            pending = []
            for document in documents:
                current = document.embedding_model == self.index_version
                if document.status != "failed" and not (document.status == "ready" and current):
                    document.status = "queued"
                    pending.append(document.id)
            session.commit()

        self._worker.submit(self._warm_up)
        for document_id in pending:
            self._worker.submit(self._ingest, document_id)

    def _update_outdated(self, session, defer: Defer) -> None:
        """Index one document again after an update of the app changed how that is done."""
        waiting = session.scalar(
            select(func.count()).where(Document.status.in_(("queued", "processing")))
        )
        outdated = session.scalar(
            select(Document.id)
            .where(Document.status == "ready", Document.embedding_model != self.index_version)
            .limit(1)
        )
        if waiting or outdated is None:
            return
        claimed = session.execute(
            update(Document)
            .where(Document.id == outdated, Document.status == "ready")
            .values(status="queued")
        )
        if claimed.rowcount:  # otherwise another request was first
            session.merge(IndexingJob(document_id=outdated, started_at=now()))
        session.commit()
        if claimed.rowcount:
            self._schedule(outdated, defer)

    def _fail_interrupted(self, session) -> None:
        started = func.coalesce(IndexingJob.started_at, Document.created_at)
        interrupted = session.scalars(
            select(Document)
            .outerjoin(IndexingJob, IndexingJob.document_id == Document.id)
            .where(Document.status.in_(("queued", "processing")))
            .where(started < now() - INTERRUPTED_AFTER)
        ).all()
        for document in interrupted:
            document.status = "failed"
            document.error = "Indexing took too long and was stopped. Try a smaller file."
        session.commit()

    def _schedule(self, document_id: str, defer: Defer) -> None:
        if self.settings.serverless:
            defer(self._ingest, document_id)
        else:
            self._worker.submit(self._ingest, document_id)

    def stop(self) -> None:
        self._worker.shutdown(wait=True, cancel_futures=True)

    def _warm_up(self) -> None:
        try:
            self.embedder.embed(["warm up"])
        except Exception:
            logger.exception("Could not load the embedding model")

    def check(self) -> None:
        """Raise if the database cannot be read."""
        with self.sessions() as session:
            session.execute(select(1))

    # ---- queries -------------------------------------------------------------------------

    def list_all(self, defer: Defer) -> list[Document]:
        with self.sessions() as session:
            if self.settings.serverless:
                self._fail_interrupted(session)
                self._update_outdated(session, defer)
            return list(session.scalars(select(Document).order_by(Document.created_at.desc())))

    def get(self, document_id: str) -> Document:
        with self.sessions() as session:
            return self._load(session, document_id)

    @property
    def extensions(self) -> list[str]:
        return sorted([*parsers.supported_extensions(), *TABLE_EXTENSIONS])

    def path(self, document: Document) -> Path:
        path = self.files.fetch(self._key(document))
        if path is None:
            raise NotFound("The file for this document is missing.")
        return path

    @staticmethod
    def _key(document: Document) -> str:
        return f"uploads/{document.id}{document.extension}"

    @staticmethod
    def _load(session, document_id: str) -> Document:
        document = session.get(Document, document_id)
        if document is None:
            raise NotFound("This document no longer exists.")
        return document

    # ---- commands ------------------------------------------------------------------------

    def upload_parts(
        self, upload_id: str, filename: str, parts: int, defer: Defer
    ) -> tuple[Document, bool]:
        """Like `upload`, for a file that was sent in parts."""
        path = self.files.scratch()
        try:
            self.partial.assemble(upload_id, parts, path)
            with path.open("rb") as stream:
                return self.upload(filename, stream, defer)
        finally:
            path.unlink(missing_ok=True)
            self.partial.discard(upload_id)

    def upload(self, filename: str, stream: BinaryIO, defer: Defer) -> tuple[Document, bool]:
        """Store a file and queue it. Returns the document and whether it is new."""
        filename = filename.replace("\\", "/").replace("\x00", "")
        name = Path(filename).name[-255:] or "Untitled"
        extension = Path(name).suffix.lower()
        if extension not in self.extensions:
            supported = ", ".join(self.extensions)
            raise UnsupportedType(f"{name} is not a supported file type. Use {supported}.")

        document = Document(id=new_id(), name=name, extension=extension)
        path = self.files.scratch()
        try:
            document.size, document.sha256 = self._save(stream, path, name)
            self.files.put(self._key(document), path)
            with self.sessions() as session:
                session.add(document)
                session.commit()
        except IntegrityError:  # the same content is already in the library
            self.files.delete(self._key(document))
            with self.sessions() as session:
                existing = session.scalars(
                    select(Document).where(Document.sha256 == document.sha256)
                ).one()
            if existing.status == "failed":
                existing = self.retry(existing.id, defer)
            return existing, False
        except BaseException:
            path.unlink(missing_ok=True)
            self.files.delete(self._key(document))
            raise

        self._schedule(document.id, defer)
        return document, True

    def _save(self, stream: BinaryIO, path: Path, name: str) -> tuple[int, str]:
        limit = self.settings.max_upload_mb * 1024 * 1024
        hasher, size = hashlib.sha256(), 0
        with path.open("wb") as target:
            while block := stream.read(1024 * 1024):
                size += len(block)
                if size > limit:
                    raise TooLarge(f"{name} is larger than {self.settings.max_upload_mb} MB.")
                hasher.update(block)
                target.write(block)
        if size == 0:
            raise ParseError(f"{name} is empty.")
        return size, hasher.hexdigest()

    def retry(self, document_id: str, defer: Defer) -> Document:
        with self.sessions() as session:
            document = self._load(session, document_id)
            if document.status != "failed":
                raise Conflict("Only failed documents can be retried.")
            document.status, document.error = "queued", None
            session.merge(IndexingJob(document_id=document_id, started_at=now()))
            session.commit()
        self._schedule(document_id, defer)
        return document

    def delete(self, document_id: str) -> None:
        with self.sessions() as session:
            document = self._load(session, document_id)
            self._delete_chunks(session, document_id)
            session.delete(document)
            # Keep an emptied list as [] so a scoped chat never widens to every document.
            for conversation in session.scalars(
                select(Conversation).where(Conversation.document_ids.is_not(None))
            ):
                if document_id in conversation.document_ids:
                    conversation.document_ids = [
                        i for i in conversation.document_ids if i != document_id
                    ]
            session.commit()
        self.files.delete(self._key(document))
        if document.extension in TABLE_EXTENSIONS:
            self.tables.delete(document_id)

    def _delete_chunks(self, session, document_id: str) -> None:
        ids = list(session.scalars(select(Chunk.id).where(Chunk.document_id == document_id)))
        session.execute(delete(Chunk).where(Chunk.document_id == document_id))
        self.index.remove(ids)

    # ---- background indexing -------------------------------------------------------------

    def _ingest(self, document_id: str) -> None:
        with self._indexing:
            self._ingest_one(document_id)

    def _ingest_one(self, document_id: str) -> None:
        try:
            with self.sessions() as session:
                document = session.get(Document, document_id)
                if document is None:  # deleted while it was queued
                    return
                document.status = "processing"
                session.merge(IndexingJob(document_id=document_id, started_at=now()))
                session.commit()
            self._index_document(document)
        except AppError as error:
            self._fail(document_id, error.message)
        except Exception:
            logger.exception("Indexing %s failed", document_id)
            self._fail(document_id, "Something went wrong while indexing this file.")

    def _index_document(self, document: Document) -> None:
        path, extension = self.path(document), document.extension
        if extension in TABLE_EXTENSIONS:
            # Only the description is searchable text. The rows are queried, not retrieved.
            described = self.tables.build(document.id, path, extension, document.name)
            pages = [parsers.Page(text) for text in described]
        else:
            options = parsers.ParseOptions(tesseract=self.tesseract)
            pages = parsers.parse(path, extension, options)
        pieces = [(page.number, piece) for page in pages for piece in self._chunker.split(page)]
        # The name often says what a passage is about when the passage itself does not.
        title = Path(document.name).stem
        vectors = self.embedder.embed([f"{title}\n{piece}" for _, piece in pieces])

        with self.sessions() as session:
            current = session.get(Document, document.id)
            if current is None:  # deleted while it was being indexed
                self.tables.delete(document.id)
                return
            self._delete_chunks(session, document.id)
            chunks = [
                Chunk(
                    document_id=document.id,
                    ordinal=ordinal,
                    page=page,
                    text=piece,
                    embedding=vector.tobytes(),
                )
                for ordinal, ((page, piece), vector) in enumerate(zip(pieces, vectors, strict=True))
            ]
            session.add_all(chunks)
            current.status, current.error = "ready", None
            current.page_count = sum(page.number is not None for page in pages)
            current.chunk_count = len(chunks)
            current.embedding_model = self.index_version
            session.commit()

    def _fail(self, document_id: str, message: str) -> None:
        with self.sessions() as session:
            document = session.get(Document, document_id)
            if document is not None:
                document.status, document.error = "failed", message
                session.commit()
