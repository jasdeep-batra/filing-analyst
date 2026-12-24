from dataclasses import dataclass
from enum import StrEnum


class ChunkType(StrEnum):
    """Matches the CHECK constraint in document_chunks.chunk_type."""

    TEXT = "text"
    TABLE = "table"


@dataclass(frozen=True, slots=True)
class ParsedBlock:
    """One structural element extracted from a PDF page before chunking."""

    page_number: int
    chunk_type: ChunkType
    content: str
    section: str | None = None


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Full output of parsing one PDF file."""

    page_count: int | None
    blocks: list[ParsedBlock]


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    """Retrieval-ready chunk mirroring the columns of document_chunks."""

    chunk_index: int
    page_number: int
    chunk_type: ChunkType
    content: str
    token_count: int
    section: str | None = None