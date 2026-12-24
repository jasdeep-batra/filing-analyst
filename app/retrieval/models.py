from dataclasses import dataclass
from uuid import UUID

from app.ingestion.models import ChunkType


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """One ranked chunk returned by hybrid vector + keyword retrieval."""

    chunk_id: UUID
    document_id: UUID
    chunk_index: int
    page_number: int
    chunk_type: ChunkType
    section: str | None
    content: str
    rrf_score: float
    vector_rank: int | None
    keyword_rank: int | None