"""Spreadsheets as real tables, so totals and averages are computed instead of guessed.

Each uploaded spreadsheet becomes its own DuckDB file. Questions are answered by running SQL
written by the model, in a connection that can only read the tables it was given.
"""

import logging
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from threading import Timer

import duckdb

from app.errors import ParseError
from app.schemas import Column, QueryResult, TablePreview
from app.services.storage import FileStore

logger = logging.getLogger(__name__)

EXTENSIONS = (".csv", ".xlsx")
MAX_ROWS = 500
PREVIEW_ROWS = 100
TIMEOUT_SECONDS = 15
# Text columns with at most this many distinct values are listed for the model to filter on.
MAX_LISTED_VALUES = 15


def is_spreadsheet(filename: str) -> bool:
    return Path(filename).suffix.lower() in EXTENSIONS


class QueryError(Exception):
    """The SQL could not be run. The message is meant for the model, to correct it."""


@dataclass(frozen=True)
class TableRef:
    """A table as queries see it."""

    name: str
    document_id: str
    document_name: str
    description: str


class TableStore:
    def __init__(self, files: FileStore):
        self.files = files

    @staticmethod
    def key(document_id: str) -> str:
        return f"tables/{document_id}.duckdb"

    # ---- importing -----------------------------------------------------------------------

    def build(self, document_id: str, source: Path, extension: str, filename: str) -> list[str]:
        """Import a file and return a description of each table in it."""
        stem = _identifier(Path(filename).stem)
        temporary = self.files.scratch()
        try:
            with duckdb.connect(str(temporary)) as db:
                if extension == ".csv":
                    _import_csv(db, source, stem)
                else:
                    _import_excel(db, source, stem)
                names = table_names(db)
                if not names:
                    raise ParseError("No table was found in this file.")
                described = [(name, _describe(db, name)) for name in names]
                db.execute("CREATE SCHEMA meta")
                db.execute("CREATE TABLE meta.descriptions (name VARCHAR, description VARCHAR)")
                db.executemany("INSERT INTO meta.descriptions VALUES (?, ?)", described)
            self.files.put(self.key(document_id), temporary)
        finally:
            temporary.unlink(missing_ok=True)
        return [f"Table {name} in {filename}. {text}" for name, text in described]

    def delete(self, document_id: str) -> None:
        self.files.delete(self.key(document_id))

    # ---- reading -------------------------------------------------------------------------

    def preview(self, document_id: str) -> list[TablePreview]:
        path = self.files.fetch(self.key(document_id))
        if path is None:
            return []
        with duckdb.connect(str(path), read_only=True) as db:
            previews = []
            for name in table_names(db):
                table = quote(name)
                (count,) = db.execute(f"SELECT count(*) FROM {table}").fetchone()
                columns, rows = _fetch(db.execute(f"SELECT * FROM {table}"), PREVIEW_ROWS)
                previews.append(
                    TablePreview(name=name, row_count=count, columns=columns, rows=rows)
                )
            return previews

    def open(self, documents: list[tuple[str, str]]) -> "TableSession":
        """Open the tables of the given (id, name) documents for querying."""
        # Fetched one at a time, as each is attached: a later one may push it out of the cache.
        return TableSession(
            (document_id, name, path)
            for document_id, name in documents
            if is_spreadsheet(name) and (path := self.files.fetch(self.key(document_id)))
        )


class TableSession:
    """A sandboxed connection holding one read-only view per table."""

    def __init__(self, files: Iterable[tuple[str, str, Path]]):
        self.tables: list[TableRef] = []
        self._db = duckdb.connect(config={"memory_limit": "1GB"})
        try:
            taken: set[str] = set()
            for number, (document_id, document_name, path) in enumerate(files):
                catalog = f"file{number}"
                location = str(path).replace("'", "''")
                self._db.execute(f"ATTACH '{location}' AS {catalog} (READ_ONLY)")
                rows = self._db.execute(
                    f"SELECT name, description FROM {catalog}.meta.descriptions"
                ).fetchall()
                for original, description in rows:
                    name = _unique(original, taken)
                    self._db.execute(
                        f"CREATE VIEW {quote(name)} AS "
                        f"SELECT * FROM {catalog}.main.{quote(original)}"
                    )
                    self.tables.append(TableRef(name, document_id, document_name, description))
            # The SQL is written by a model that has read untrusted files. From here on it can
            # reach neither the file system nor the network, and cannot undo this.
            self._db.execute("SET enable_external_access = false")
            self._db.execute("SET lock_configuration = true")
        except BaseException:
            self._db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._db.interrupt()  # a cancelled answer may leave a query running
        self._db.close()

    def run(self, sql: str) -> QueryResult:
        try:
            statements = self._db.extract_statements(sql)
        except duckdb.Error as error:
            raise QueryError(str(error)) from error
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise QueryError("Only a single SELECT statement is allowed.")

        timer = Timer(TIMEOUT_SECONDS, self._db.interrupt)
        timer.start()
        try:
            columns, rows = _fetch(self._db.execute(statements[0]), MAX_ROWS + 1)
        except duckdb.InterruptException as error:
            raise QueryError("The query took too long. Simplify it.") from error
        except duckdb.Error as error:
            raise QueryError(str(error)) from error
        finally:
            timer.cancel()
        return QueryResult(
            sql=sql, columns=columns, rows=rows[:MAX_ROWS], truncated=len(rows) > MAX_ROWS
        )


# ---- import helpers --------------------------------------------------------------------------


def _import_csv(db: duckdb.DuckDBPyConnection, source: Path, name: str) -> None:
    utf8 = source.with_suffix(".utf8")
    try:
        # Exports from Excel are often UTF-16 or Windows-1252, which DuckDB does not read.
        utf8.write_text(_decode(source.read_bytes()), encoding="utf-8", newline="")
        relation = db.read_csv(str(utf8), sample_size=-1)
        selection = ", ".join(
            f"{quote(old)} AS {quote(new)}"
            for old, new in zip(relation.columns, _column_names(relation.columns), strict=True)
        )
        relation.project(selection).create(quote(name))
    except (duckdb.Error, UnicodeDecodeError) as error:
        raise ParseError("This CSV file could not be read as a table.") from error
    finally:
        utf8.unlink(missing_ok=True)


def _decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _import_excel(db: duckdb.DuckDBPyConnection, source: Path, stem: str) -> None:
    import pandas as pd

    try:
        sheets = pd.read_excel(source, sheet_name=None, header=None, engine="openpyxl")
    except Exception as error:  # openpyxl leaks zip, XML and key errors for bad files
        raise ParseError(
            "This Excel file is damaged or protected and could not be read."
        ) from error

    frames = {}
    for sheet, raw in sheets.items():
        raw = raw.dropna(how="all").dropna(how="all", axis=1)
        if len(raw) < 2:
            continue
        # Skip titles above the table: the header is the first row that is mostly filled in.
        filled = raw.notna().sum(axis=1)
        header = int((filled >= filled.max() * 0.6).to_numpy().argmax())
        frame = raw.iloc[header + 1 :].convert_dtypes()
        frame.columns = _column_names(["" if pd.isna(c) else c for c in raw.iloc[header]])
        for column in frame.select_dtypes("object"):
            # DuckDB needs one type per column, so mixed ones become text.
            frame[column] = frame[column].map(lambda v: None if pd.isna(v) else str(v))
        if len(frame):
            frames[str(sheet)] = frame

    taken: set[str] = set()
    for sheet, frame in frames.items():
        name = _unique(stem if len(frames) == 1 else f"{stem}_{_identifier(sheet)}", taken)
        db.register("incoming", frame)
        db.execute(f"CREATE TABLE {quote(name)} AS SELECT * FROM incoming")
        db.unregister("incoming")


def _describe(db: duckdb.DuckDBPyConnection, name: str) -> str:
    """Explain a table to the model: size, columns, types and typical values."""
    table = quote(name)
    (count,) = db.execute(f"SELECT count(*) FROM {table}").fetchone()
    lines = [f"{count} rows. Columns, with examples only (compute every figure with a query):"]
    for column, kind, *_ in db.execute(f"DESCRIBE {table}").fetchall():
        quoted = quote(column)
        values = db.execute(
            f"SELECT DISTINCT {quoted} FROM {table} WHERE {quoted} IS NOT NULL "
            f"ORDER BY 1 LIMIT {MAX_LISTED_VALUES + 1}"
        ).fetchall()
        complete = kind == "VARCHAR" and len(values) <= MAX_LISTED_VALUES
        shown = values if complete else values[:3]
        examples = ", ".join(str(value)[:60] for (value,) in shown)
        lines.append(f"- {quoted} {kind}: {'one of' if complete else 'such as'} {examples}")
    return "\n".join(lines)


def table_names(db: duckdb.DuckDBPyConnection) -> list[str]:
    rows = db.execute(
        "SELECT table_name FROM duckdb_tables() WHERE schema_name = 'main' ORDER BY table_oid"
    )
    return [name for (name,) in rows.fetchall()]


def _identifier(text: str) -> str:
    return re.sub(r"\W+", "_", text).strip("_").lower() or "data"


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _unique(name: str, taken: set[str]) -> str:
    """Return `name`, numbered if needed; DuckDB ignores case when comparing names."""
    candidate, number = name, 2
    while candidate.lower() in taken:
        candidate, number = f"{name}_{number}", number + 1
    taken.add(candidate.lower())
    return candidate


def _column_names(names: list) -> list[str]:
    taken: set[str] = set()
    return [
        _unique(" ".join(str(name).split()) or f"column_{i}", taken)
        for i, name in enumerate(names, start=1)
    ]


# ---- result helpers --------------------------------------------------------------------------


def _fetch(cursor, limit: int) -> tuple[list[Column], list[list]]:
    columns = [
        Column(name=name, type=column_kind(str(kind))) for name, kind, *_ in cursor.description
    ]
    return columns, [[plain(value) for value in row] for row in cursor.fetchmany(limit)]


def column_kind(kind: str) -> str:
    if re.match(r"U?(TINY|SMALL|BIG|HUGE)?INT|INTEGER|UINTEGER|DECIMAL|DOUBLE|FLOAT", kind):
        return "number"
    return "date" if re.match(r"DATE|TIMESTAMP", kind) else "text"


def plain(value):
    """Convert a DuckDB value to one JSON can carry."""
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, Decimal):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, datetime):
        midnight = not (value.hour or value.minute or value.second or value.microsecond)
        return value.date().isoformat() if midnight else value.isoformat(sep=" ")
    return value.isoformat() if isinstance(value, date) else str(value)
