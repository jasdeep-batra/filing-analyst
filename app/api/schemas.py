from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import Field

from app.schemas.report import StrictSchema


class HealthResponse(StrictSchema):
    """Readiness probe verifying the web app and Postgres connection."""

    status: Literal["ok", "degraded"]
    database: Literal["ok", "unreachable"]


class DocumentSummary(StrictSchema):
    """Metadata row returned by GET /documents."""

    id: UUID
    company_name: str
    filing_type: str
    period_label: str | None = None
    source_filename: str
    status: str
    page_count: int | None = None
    updated_at: datetime


class IngestResponse(StrictSchema):
    """Summary returned after uploading and indexing (or deduplicating) a PDF."""

    document_id: UUID
    outcome: Literal["indexed", "skipped_duplicate", "already_processing"]
    content_sha256: str
    page_count: int | None = None
    text_chunks: int
    table_chunks: int


class AnalyzeRequest(StrictSchema):
    """JSON body sent to POST /documents/{document_id}/analyze."""

    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=15)