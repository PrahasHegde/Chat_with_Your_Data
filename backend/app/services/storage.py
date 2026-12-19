"""Where uploaded files and spreadsheet tables are kept.

On disk by default. With Postgres they live in the database too, because hosts such as Vercel have
no disk that lasts.
"""

import logging
import os
from datetime import timedelta
from pathlib import Path
from typing import Protocol

from sqlalchemy import delete, select
from sqlalchemy.orm import sessionmaker

from app.db import FilePart, new_id, now
from app.errors import AppError

logger = logging.getLogger(__name__)

BLOCK_BYTES = 1024 * 1024
# Vercel has 500 MB of temporary space, and installing the app's packages takes most of it.
CACHE_BYTES = 32 * 1024 * 1024
ABANDONED_AFTER = timedelta(days=1)


class FileStore(Protocol):
    def scratch(self) -> Path:
        """Return an unused path for a file that will be passed to `put`."""

    def put(self, key: str, source: Path) -> None:
        """Move a file into the store."""

    def fetch(self, key: str) -> Path | None:
        """Return a readable local path, or None if there is no such file."""

    def delete(self, key: str) -> None: ...


class LocalFiles:
    def __init__(self, root: Path):
        self.root = root

    def scratch(self) -> Path:
        directory = self.root / "tmp"
        directory.mkdir(parents=True, exist_ok=True)
        return directory / new_id()

    def put(self, key: str, source: Path) -> None:
        target = self.root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, target)

    def fetch(self, key: str) -> Path | None:
        path = self.root / key
        return path if path.exists() else None

    def delete(self, key: str) -> None:
        try:
            (self.root / key).unlink(missing_ok=True)
        except OSError:  # Windows refuses while the file is being parsed or downloaded
            logger.warning("Could not delete %s", key)


class DatabaseFiles:
    """Files as rows, with recently used ones cached on local disk."""

    def __init__(self, sessions: sessionmaker, cache: Path):
        self.sessions = sessions
        self.cache = LocalFiles(cache)

    def scratch(self) -> Path:
        return self.cache.scratch()

    def put(self, key: str, source: Path) -> None:
        with self.sessions() as session, source.open("rb") as file:
            session.execute(delete(FilePart).where(FilePart.key == key))
            number = 0
            while block := file.read(BLOCK_BYTES):
                session.add(FilePart(key=key, number=number, data=block))
                session.flush()
                session.expunge_all()  # keep only one block in memory
                number += 1
            session.commit()
        self._make_room()
        self.cache.put(key, source)

    def fetch(self, key: str) -> Path | None:
        if path := self.cache.fetch(key):
            os.utime(path)
            return path
        self._make_room()
        path = self.scratch()
        if not read_parts(self.sessions, key, path):
            path.unlink(missing_ok=True)
            return None
        self.cache.put(key, path)
        return self.cache.fetch(key)

    def delete(self, key: str) -> None:
        with self.sessions() as session:
            session.execute(delete(FilePart).where(FilePart.key == key))
            session.commit()
        self.cache.delete(key)

    def _make_room(self) -> None:
        """Drop the least recently used files once the cache is large."""
        files = [p for p in self.cache.root.glob("*/*") if p.is_file() and p.parent.name != "tmp"]
        known = sorted(((p.stat(), p) for p in files), key=lambda f: f[0].st_mtime, reverse=True)
        total = 0
        for stat, path in known:
            total += stat.st_size
            if total > CACHE_BYTES:
                self.cache.delete(str(path.relative_to(self.cache.root)))


class PartialUploads:
    """Large files sent in several requests, for hosts that limit the size of one.

    The parts wait in the database because each request may reach a different server.
    """

    def __init__(self, sessions: sessionmaker):
        self.sessions = sessions

    def add(self, upload_id: str, number: int, data: bytes) -> None:
        with self.sessions() as session:
            # merge, so that sending a part again after a lost connection is harmless
            session.merge(FilePart(key=_upload_key(upload_id), number=number, data=data))
            session.commit()

    def assemble(self, upload_id: str, parts: int, target: Path) -> None:
        if read_parts(self.sessions, _upload_key(upload_id), target) != parts:
            raise AppError("Part of this file did not arrive. Upload it again.")

    def discard(self, upload_id: str) -> None:
        """Remove an upload's parts, and any that were abandoned."""
        abandoned = FilePart.key.startswith("partial/") & (
            FilePart.created_at < now() - ABANDONED_AFTER
        )
        with self.sessions() as session:
            session.execute(
                delete(FilePart).where((FilePart.key == _upload_key(upload_id)) | abandoned)
            )
            session.commit()


def _upload_key(upload_id: str) -> str:
    return f"partial/{upload_id}"


def read_parts(sessions: sessionmaker, key: str, target: Path) -> int:
    """Write a stored file to `target` and return how many parts it had."""
    number = 0
    with sessions() as session, target.open("wb") as file:
        statement = select(FilePart.data).where(FilePart.key == key)
        while (data := session.scalar(statement.where(FilePart.number == number))) is not None:
            file.write(data)
            number += 1
    return number
