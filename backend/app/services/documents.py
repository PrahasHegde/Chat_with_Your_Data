"""Document lifecycle: store the upload, index it in the background, delete it."""

import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.db import Chunk, Conversation, Document, new_id
from app.errors import AppError, Conflict, NotFound, ParseError, TooLarge, UnsupportedType
from app.services import parsers
from app.services.embeddings import Embedder
from app.services.tables import EXTENSIONS as TABLE_EXTENSIONS
from app.services.tables import TableStore
from app.services.vector_index import VectorIndex

logger = logging.getLogger(__name__)


class DocumentService:
    def __init__(
        self,
        settings: Settings,
        sessions: sessionmaker,
        embedder: Embedder,
        index: VectorIndex,
        tables: TableStore,
    ):
        self.settings = settings
        self.sessions = sessions
        self.embedder = embedder
        self.index = index
        self.tables = tables
        self.tesseract = (
            parsers.find_tesseract(settings.tesseract_cmd) if settings.ocr_enabled else None
        )
        self.upload_dir = settings.data_dir / "uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
        )
        # One worker: parsing and embedding are CPU-bound and already use every core.
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")

    # ---- lifecycle -----------------------------------------------------------------------

    def start(self) -> None:
        """Rebuild the vector index and resume work a previous run did not finish."""
        with self.sessions() as session:
            documents = session.scalars(select(Document).order_by(Document.created_at)).all()
            pending = []
            for document in documents:
                # Vectors from different models are not comparable, so re-index after a change.
                current = document.embedding_model == self.embedder.name
                if document.status != "failed" and not (document.status == "ready" and current):
                    document.status = "queued"
                    pending.append(document.id)
            session.commit()

            rows = session.execute(
                select(Chunk.id, Chunk.embedding).join(Document).where(Document.status == "ready")
            ).all()
        if rows:
            vectors = np.stack([np.frombuffer(row.embedding, np.float32) for row in rows])
            self.index.add([row.id for row in rows], vectors)

        self._worker.submit(self._warm_up)
        for document_id in pending:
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

    def list_all(self) -> list[Document]:
        with self.sessions() as session:
            return list(session.scalars(select(Document).order_by(Document.created_at.desc())))

    def get(self, document_id: str) -> Document:
        with self.sessions() as session:
            return self._load(session, document_id)

    @property
    def extensions(self) -> list[str]:
        return sorted([*parsers.supported_extensions(), *TABLE_EXTENSIONS])

    def path(self, document: Document) -> Path:
        return self.upload_dir / f"{document.id}{document.extension}"

    @staticmethod
    def _load(session, document_id: str) -> Document:
        document = session.get(Document, document_id)
        if document is None:
            raise NotFound("This document no longer exists.")
        return document

    # ---- commands ------------------------------------------------------------------------

    def upload(self, filename: str, stream: BinaryIO) -> tuple[Document, bool]:
        """Store a file and queue it. Returns the document and whether it is new."""
        name = Path(filename.replace("\\", "/")).name[-255:] or "Untitled"
        extension = Path(name).suffix.lower()
        if extension not in self.extensions:
            supported = ", ".join(self.extensions)
            raise UnsupportedType(f"{name} is not a supported file type. Use {supported}.")

        document = Document(id=new_id(), name=name, extension=extension)
        path = self.path(document)
        try:
            document.size, document.sha256 = self._save(stream, path, name)
            with self.sessions() as session:
                session.add(document)
                session.commit()
        except IntegrityError:  # the same content is already in the library
            path.unlink(missing_ok=True)
            with self.sessions() as session:
                existing = session.scalars(
                    select(Document).where(Document.sha256 == document.sha256)
                ).one()
            if existing.status == "failed":
                existing = self.retry(existing.id)
            return existing, False
        except BaseException:
            path.unlink(missing_ok=True)
            raise

        self._worker.submit(self._ingest, document.id)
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

    def retry(self, document_id: str) -> Document:
        with self.sessions() as session:
            document = self._load(session, document_id)
            if document.status != "failed":
                raise Conflict("Only failed documents can be retried.")
            document.status, document.error = "queued", None
            session.commit()
        self._worker.submit(self._ingest, document_id)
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
        try:
            self.path(document).unlink(missing_ok=True)
            self.tables.delete(document_id)
        except OSError:  # Windows refuses while the file is being parsed or downloaded
            logger.warning("Could not delete %s", self.path(document))

    def _delete_chunks(self, session, document_id: str) -> None:
        ids = list(session.scalars(select(Chunk.id).where(Chunk.document_id == document_id)))
        session.execute(delete(Chunk).where(Chunk.document_id == document_id))
        self.index.remove(ids)

    # ---- background indexing -------------------------------------------------------------

    def _ingest(self, document_id: str) -> None:
        try:
            with self.sessions() as session:
                document = session.get(Document, document_id)
                if document is None:  # deleted while it was queued
                    return
                document.status = "processing"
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
        pieces = [
            (page.number, piece)
            for page in pages
            for piece in self._splitter.split_text(page.text.replace("\x00", ""))
        ]
        vectors = self.embedder.embed([piece for _, piece in pieces])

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
            current.embedding_model = self.embedder.name
            session.flush()
            # Index before committing: search ignores ids missing from the database, but a
            # document marked ready must already be searchable.
            ids = [chunk.id for chunk in chunks]
            self.index.add(ids, vectors)
            try:
                session.commit()
            except BaseException:
                self.index.remove(ids)
                raise

    def _fail(self, document_id: str, message: str) -> None:
        with self.sessions() as session:
            document = session.get(Document, document_id)
            if document is not None:
                document.status, document.error = "failed", message
                session.commit()
