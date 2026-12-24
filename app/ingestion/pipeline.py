import asyncio
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import UUID

from app.ingestion.chunker import chunk_blocks
from app.ingestion.embedder import EmbedderProtocol
from app.ingestion.models import ChunkDraft, ChunkType, ParsedDocument
from app.ingestion.parser import parse_pdf

IngestionOutcome = Literal["indexed", "skipped_duplicate", "already_processing"]


class RepositoryProtocol(Protocol):
    async def claim_document(
        self,
        *,
        company_name: str,
        filing_type: str,
        period_label: str | None,
        source_filename: str,
        content_sha256: str,
    ) -> tuple[UUID, str]: ...

    async def save_chunks_and_mark_indexed(
        self,
        *,
        document_id: UUID,
        page_count: int | None,
        chunks: list[ChunkDraft],
        embeddings: list[list[float]],
    ) -> None: ...

    async def mark_failed(self, *, document_id: UUID, error_message: str) -> None: ...


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Summary returned after ingesting (or skipping) a PDF filing."""

    document_id: UUID
    outcome: IngestionOutcome
    content_sha256: str
    page_count: int | None
    text_chunks: int
    table_chunks: int


def compute_sha256(file_path: Path, *, block_size: int = 65536) -> str:
    """Stream-hash a file in 64 KiB chunks so large PDFs do not spike RAM."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def build_embedding_input(chunk: ChunkDraft) -> str:
    """Include section heading so tables keep context inside their vector."""
    if chunk.section:
        return f"{chunk.section}\n{chunk.content}"
    return chunk.content


async def ingest_pdf(
    pdf_path: Path,
    *,
    company_name: str,
    filing_type: str,
    repo: RepositoryProtocol,
    embedder: EmbedderProtocol,
    period_label: str | None = None,
    enable_ocr: bool = False,
    max_tokens: int = 350,
    overlap_tokens: int = 50,
    parse_fn: Callable[..., ParsedDocument] = parse_pdf,
    converter: Any | None = None,
) -> IngestionResult:
    """Parse, chunk, embed, and persist one PDF filing idempotently."""
    # Validate inputs before claiming any row in PostgreSQL.
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {pdf_path.name}")

    content_sha256 = await asyncio.to_thread(compute_sha256, pdf_path)

    doc_id, action = await repo.claim_document(
        company_name=company_name.strip(),
        filing_type=filing_type.strip(),
        period_label=period_label.strip() if period_label else None,
        source_filename=pdf_path.name,
        content_sha256=content_sha256,
    )

    if action == "skip_indexed":
        return IngestionResult(
            document_id=doc_id,
            outcome="skipped_duplicate",
            content_sha256=content_sha256,
            page_count=None,
            text_chunks=0,
            table_chunks=0,
        )
    if action == "in_progress":
        return IngestionResult(
            document_id=doc_id,
            outcome="already_processing",
            content_sha256=content_sha256,
            page_count=None,
            text_chunks=0,
            table_chunks=0,
        )

    try:
        # Offload CPU-heavy parsing & embedding so asyncio stays non-blocking.
        parsed = await asyncio.to_thread(
            parse_fn, pdf_path, converter=converter, enable_ocr=enable_ocr
        )
        chunks = chunk_blocks(
            parsed.blocks, max_tokens=max_tokens, overlap_tokens=overlap_tokens
        )
        if not chunks:
            raise ValueError(
                "No text or table chunks extracted; try --ocr for scanned PDFs."
            )

        texts_to_embed = [build_embedding_input(chunk) for chunk in chunks]
        embeddings = await asyncio.to_thread(embedder.embed_passages, texts_to_embed)

        if len(embeddings) != len(chunks):
            raise ValueError(
                f"Embedder returned {len(embeddings)} vectors for {len(chunks)} chunks."
            )

        await repo.save_chunks_and_mark_indexed(
            document_id=doc_id,
            page_count=parsed.page_count,
            chunks=chunks,
            embeddings=embeddings,
        )
    except Exception as exc:
        await repo.mark_failed(
            document_id=doc_id,
            error_message=f"{type(exc).__name__}: {exc}",
        )
        raise

    text_count = sum(1 for c in chunks if c.chunk_type == ChunkType.TEXT)
    table_count = sum(1 for c in chunks if c.chunk_type == ChunkType.TABLE)
    return IngestionResult(
        document_id=doc_id,
        outcome="indexed",
        content_sha256=content_sha256,
        page_count=parsed.page_count,
        text_chunks=text_count,
        table_chunks=table_count,
    )