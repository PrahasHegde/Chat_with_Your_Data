"""Persistence in SQLite, or in Postgres for hosts without a disk of their own."""

import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    LargeBinary,
    String,
    Text,
    TypeDecorator,
    create_engine,
    event,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker


class UtcDateTime(TypeDecorator):
    """Store UTC without a zone, which SQLite would drop, and put it back on the way out."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value, dialect):
        return value.astimezone(UTC).replace(tzinfo=None) if value else None

    def process_result_value(self, value, dialect):
        return value.replace(tzinfo=UTC) if value else None


def now() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    return uuid.uuid4().hex


class Base(DeclarativeBase):
    type_annotation_map = {datetime: UtcDateTime}


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(255))
    extension: Mapped[str] = mapped_column(String(16))
    sha256: Mapped[str] = mapped_column(String(64), unique=True)
    size: Mapped[int]
    status: Mapped[str] = mapped_column(String(16), default="queued")
    error: Mapped[str | None] = mapped_column(Text)
    page_count: Mapped[int] = mapped_column(default=0)
    chunk_count: Mapped[int] = mapped_column(default=0)
    embedding_model: Mapped[str | None] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(default=now)


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = {"sqlite_autoincrement": True}

    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    ordinal: Mapped[int]
    page: Mapped[int | None]
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    title: Mapped[str] = mapped_column(String(120), default="New chat")
    # None searches every document; a list restricts the conversation to those documents.
    document_ids: Mapped[list[str] | None] = mapped_column(JSON(none_as_null=True))
    created_at: Mapped[datetime] = mapped_column(default=now)
    updated_at: Mapped[datetime] = mapped_column(default=now, index=True)

    messages: Mapped[list["Message"]] = relationship(
        order_by="Message.id", cascade="all, delete-orphan", passive_deletes=True
    )


class Message(Base):
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True
    )
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    # Snapshot of the passages given to the model, so citations survive document changes.
    sources: Mapped[list[dict]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(default=now)


class IndexingJob(Base):
    """When indexing a document last started, to notice work that was cut off."""

    __tablename__ = "indexing_jobs"

    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    started_at: Mapped[datetime] = mapped_column(default=now)


class FilePart(Base):
    """A block of a file. See `services/storage.py`."""

    __tablename__ = "file_parts"

    key: Mapped[str] = mapped_column(String(80), primary_key=True)
    number: Mapped[int] = mapped_column(primary_key=True)
    data: Mapped[bytes] = mapped_column(LargeBinary)
    created_at: Mapped[datetime] = mapped_column(default=now)


class Secret(Base):
    __tablename__ = "secrets"

    name: Mapped[str] = mapped_column(String(32), primary_key=True)
    value: Mapped[bytes] = mapped_column(LargeBinary)


class SignInFailure(Base):
    __tablename__ = "sign_in_failures"

    id: Mapped[int] = mapped_column(primary_key=True)
    client: Mapped[str] = mapped_column(String(64), index=True)
    at: Mapped[float]


# A full-text index, kept in step with `chunks` by triggers.
SQLITE_STATEMENTS = (
    """CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
        text, content='chunks', content_rowid='id', tokenize='porter unicode61')""",
    """CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
        INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text); END""",
    """CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
        INSERT INTO chunks_fts(chunks_fts, rowid, text)
        VALUES ('delete', old.id, old.text); END""",
)


# Only words: otherwise Postgres reads "AX-017" as a word and a negative number. Queries must use
# this same expression to benefit from the index.
POSTGRES_WORDS = r"to_tsvector('english', regexp_replace(chunks.text, '\W+', ' ', 'g'))"
POSTGRES_STATEMENTS = (
    f"CREATE INDEX IF NOT EXISTS chunks_text_search ON chunks USING gin ({POSTGRES_WORDS})",
)
POSTGRES_SETUP_LOCK = 0x51756C6F


def create_session_factory(url: str) -> sessionmaker:
    """Prepare connections without opening one; call `create_tables` before using them."""
    if url.startswith("sqlite"):
        engine = create_engine(url)
        event.listen(engine, "connect", _configure_sqlite)
    else:
        # Hosted databases drop idle connections, and poolers do not keep prepared statements.
        engine = create_engine(
            "postgresql+psycopg://" + url.split("://", 1)[-1],
            pool_pre_ping=True,
            pool_recycle=300,
            connect_args={"prepare_threshold": None, "connect_timeout": 15},
        )
    return sessionmaker(engine, expire_on_commit=False)


def _configure_sqlite(connection, _):
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA busy_timeout=10000")


def create_tables(sessions: sessionmaker) -> None:
    engine = sessions.kw["bind"]
    postgres = engine.dialect.name == "postgresql"
    with engine.begin() as connection:
        if postgres:  # several servers may start at once
            connection.execute(text(f"SELECT pg_advisory_xact_lock({POSTGRES_SETUP_LOCK})"))
        Base.metadata.create_all(connection)
        for statement in POSTGRES_STATEMENTS if postgres else SQLITE_STATEMENTS:
            connection.execute(text(statement))
