from typing import Literal
from uuid import UUID

import asyncpg

from app.ingestion.models import ChunkDraft

ClaimAction = Literal["process", "skip_indexed", "in_progress"]


class DocumentRepository:
    """Parameterized asyncpg persistence layer for documents and chunks."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def claim_document(
        self,
        *,
        company_name: str,
        filing_type: str,
        period_label: str | None,
        source_filename: str,
        content_sha256: str,
    ) -> tuple[UUID, ClaimAction]:
        """Atomically register a new PDF or claim retry of a failed one."""
        async with self._pool.acquire() as conn:
            inserted_id = await conn.fetchval(
                """
                INSERT INTO documents (
                    company_name, filing_type, period_label,
                    source_filename, content_sha256, status
                )
                VALUES ($1, $2, $3, $4, $5, 'processing')
                ON CONFLICT (content_sha256) DO NOTHING
                RETURNING id;
                """,
                company_name,
                filing_type,
                period_label,
                source_filename,
                content_sha256,
            )
            if inserted_id is not None:
                return inserted_id, "process"

            existing = await conn.fetchrow(
                "SELECT id, status FROM documents WHERE content_sha256 = $1;",
                content_sha256,
            )
            if existing is None:
                raise RuntimeError(
                    "Document disappeared during idempotency claim check."
                )

            doc_id: UUID = existing["id"]
            status: str = existing["status"]
            if status == "indexed":
                return doc_id, "skip_indexed"
            if status == "processing":
                return doc_id, "in_progress"

            # Atomic compare-and-set so two concurrent retries cannot both win.
            reclaimed_id = await conn.fetchval(
                """
                UPDATE documents
                SET status = 'processing',
                    error_message = NULL,
                    updated_at = NOW()
                WHERE id = $1 AND status IN ('failed', 'pending')
                RETURNING id;
                """,
                doc_id,
            )
            if reclaimed_id is not None:
                return reclaimed_id, "process"
            return doc_id, "in_progress"

    async def save_chunks_and_mark_indexed(
        self,
        *,
        document_id: UUID,
        page_count: int | None,
        chunks: list[ChunkDraft],
        embeddings: list[list[float]],
    ) -> None:
        """Replace any prior chunks and mark the document indexed atomically."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) != embedding count ({len(embeddings)})."
            )

        records = [
            (
                document_id,
                chunk.chunk_index,
                chunk.page_number,
                chunk.chunk_type.value,
                chunk.section,
                chunk.content,
                chunk.token_count,
                embedding,
            )
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]

        async with self._pool.acquire() as conn, conn.transaction():
            await conn.execute(
                "DELETE FROM document_chunks WHERE document_id = $1;",
                document_id,
            )
            await conn.executemany(
                """
                INSERT INTO document_chunks (
                    document_id, chunk_index, page_number, chunk_type,
                    section, content, token_count, embedding
                )
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8);
                """,
                records,
            )
            await conn.execute(
                """
                UPDATE documents
                SET status = 'indexed',
                    page_count = $2,
                    error_message = NULL,
                    updated_at = NOW()
                WHERE id = $1;
                """,
                document_id,
                page_count,
            )

    async def mark_failed(self, *, document_id: UUID, error_message: str) -> None:
        """Record terminal failure details so the document can be inspected/retried."""
        truncated = error_message[:500]
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE documents
                SET status = 'failed',
                    error_message = $2,
                    updated_at = NOW()
                WHERE id = $1;
                """,
                document_id,
                truncated,
            )

    async def get_chunk_counts(self, document_id: UUID) -> dict[str, int]:
        """Return stored text and table chunk counts for verification."""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT chunk_type, COUNT(*)::int AS cnt
                FROM document_chunks
                WHERE document_id = $1
                GROUP BY chunk_type;
                """,
                document_id,
            )
        counts = {"text": 0, "table": 0}
        for row in rows:
            counts[row["chunk_type"]] = row["cnt"]
        counts["total"] = counts["text"] + counts["table"]
        return counts