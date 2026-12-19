"""Request and response shapes. `frontend/src/api/types.ts` mirrors this file."""

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class DocumentOut(ORMModel):
    id: str
    name: str
    extension: str
    size: int
    status: Literal["queued", "processing", "ready", "failed"]
    error: str | None
    page_count: int
    chunk_count: int
    created_at: datetime


class Column(BaseModel):
    name: str
    type: Literal["number", "date", "text"]


class TablePreview(BaseModel):
    name: str
    row_count: int
    columns: list[Column]
    rows: list[list[Any]]


class QueryResult(BaseModel):
    """Rows computed from spreadsheets, with the SQL that produced them."""

    sql: str
    columns: list[Column]
    rows: list[list[Any]]
    truncated: bool


class Source(BaseModel):
    """Evidence handed to the model: a passage, or a calculation when `query` is set.

    `index` is the number used in [n] citations.
    """

    index: int
    document_id: str
    document_name: str
    page: int | None
    text: str
    query: QueryResult | None = None


class MessageOut(ORMModel):
    id: int
    role: Literal["user", "assistant"]
    content: str
    sources: list[Source]
    created_at: datetime


class ConversationOut(ORMModel):
    id: str
    title: str
    document_ids: list[str] | None
    created_at: datetime
    updated_at: datetime


class ConversationDetail(ConversationOut):
    messages: list[MessageOut]


Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]


class ConversationCreate(BaseModel):
    document_ids: list[str] | None = None


class ConversationUpdate(BaseModel):
    title: Title | None = None
    document_ids: list[str] | None = None


class MessageCreate(BaseModel):
    content: Question
    model: str | None = None


class RegenerateRequest(BaseModel):
    model: str | None = None


class SignIn(BaseModel):
    password: Annotated[str, StringConstraints(max_length=1000)]


class SessionOut(BaseModel):
    required: bool
    signed_in: bool


class AppInfo(BaseModel):
    models: list[str]
    extensions: list[str]
    max_upload_mb: int
    # Files larger than this must be sent in parts of at most this size.
    upload_part_bytes: int | None
    ocr_available: bool


class PartsUploaded(BaseModel):
    name: str
    parts: int = Field(ge=1)


Aggregate = Literal["sum", "average", "median", "highest", "lowest", "count"]


class AnalysisRequest(BaseModel):
    """What to show of a spreadsheet. Anything left out is chosen from the data."""

    table: str | None = None
    measure: str | None = None
    aggregate: Aggregate = "sum"
    filters: dict[str, str] = Field(default_factory=dict, max_length=10)


class InsightsRequest(AnalysisRequest):
    model: str | None = None


class SeriesPoint(BaseModel):
    label: str
    value: float | None


class Series(BaseModel):
    """One chart: a figure per group, or over time when `grain` is set."""

    name: str
    grain: Literal["day", "month", "year"] | None = None
    # How many groups there are; `points` may hold only the largest.
    groups: int
    points: list[SeriesPoint]


class Dimension(BaseModel):
    name: str
    values: list[str]


class ColumnProfile(BaseModel):
    name: str
    type: Literal["number", "date", "text"]
    missing: int
    distinct: int
    lowest: Any
    highest: Any
    average: float | None


class Analysis(BaseModel):
    tables: list[str]
    table: str
    row_count: int
    total_rows: int
    duplicates: int
    measures: list[str]
    measure: str | None
    aggregate: Aggregate
    dimensions: list[Dimension]
    tiles: list[SeriesPoint]
    trend: Series | None
    breakdowns: list[Series]
    columns: list[ColumnProfile]
