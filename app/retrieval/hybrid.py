import asyncio
from typing import Any, Protocol
from uuid import UUID

from app.ingestion.embedder import EmbedderProtocol
from app.ingestion.models import ChunkType
from app.retrieval.models import RetrievedChunk

DEFAULT_RRF_K = 60

HYBRID_SEARCH_SQL = """
WITH query_ctx AS (
    SELECT websearch_to_tsquery('english', $2::text) AS tsq
),
vector_candidates AS (
    SELECT dc.id, (dc.embedding <=> $1::vector) AS distance
    FROM document_chunks dc
    WHERE dc.embedding IS NOT NULL
      AND ($3::uuid IS NULL OR dc.document_id = $3::uuid)
      AND ($4::text IS NULL OR dc.chunk_type = $4::text)
    ORDER BY dc.embedding <=> $1::vector
    LIMIT $5::int
),
vector_ranked AS (
    SELECT
        id,
        ROW_NUMBER() OVER (ORDER BY distance ASC, id ASC) AS rank
    FROM vector_candidates
),
keyword_ranked AS (
    SELECT
        dc.id,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(dc.search_vector, q.tsq) DESC, dc.id ASC
        ) AS rank
    FROM document_chunks dc
    CROSS JOIN query_ctx q
    WHERE q.tsq <> ''::tsquery
      AND dc.search_vector @@ q.tsq
      AND ($3::uuid IS NULL OR dc.document_id = $3::uuid)
      AND ($4::text IS NULL OR dc.chunk_type = $4::text)
    ORDER BY ts_rank_cd(dc.search_vector, q.tsq) DESC, dc.id ASC
    LIMIT $5::int
),
fused AS (
    SELECT
        COALESCE(v.id, k.id) AS chunk_id,
        v.rank AS vector_rank,
        k.rank AS keyword_rank,
        (
            COALESCE(1.0 / ($6::int + v.rank), 0.0)
            + COALESCE(1.0 / ($6::int + k.rank), 0.0)
        ) AS rrf_score
    FROM vector_ranked v
    FULL OUTER JOIN keyword_ranked k ON v.id = k.id
)
SELECT
    dc.id AS chunk_id,
    dc.document_id,
    dc.chunk_index,
    dc.page_number,
    dc.chunk_type,
    dc.section,
    dc.content,
    f.rrf_score::double precision AS rrf_score,
    f.vector_rank::int AS vector_rank,
    f.keyword_rank::int AS keyword_rank
FROM fused f
JOIN document_chunks dc ON dc.id = f.chunk_id
ORDER BY f.rrf_score DESC, dc.page_number ASC, dc.chunk_index ASC
LIMIT $7::int;
"""


class AsyncPoolProtocol(Protocol):
    """Minimal pool contract so HybridRetriever stays easy to unit test."""

    def acquire(self) -> Any: ...


def compute_rrf_score(
    *,
    vector_rank: int | None,
    keyword_rank: int | None,
    k: int = DEFAULT_RRF_K,
) -> float:
    """Reference Reciprocal Rank Fusion formula matching HYBRID_SEARCH_SQL."""
    if k < 1:
        raise ValueError("k must be >= 1.")
    score = 0.0
    if vector_rank is not None:
        if vector_rank < 1:
            raise ValueError("vector_rank must be >= 1.")
        score += 1.0 / (k + vector_rank)
    if keyword_rank is not None:
        if keyword_rank < 1:
            raise ValueError("keyword_rank must be >= 1.")
        score += 1.0 / (k + keyword_rank)
    return score


class HybridRetriever:
    """Runs vector (HNSW) + keyword (GIN) search fused via RRF in one SQL query."""

    def __init__(
        self,
        pool: AsyncPoolProtocol,
        embedder: EmbedderProtocol,
        *,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        if rrf_k < 1:
            raise ValueError("rrf_k must be >= 1.")
        self._pool = pool
        self._embedder = embedder
        self._rrf_k = rrf_k

    async def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 25,
        document_id: UUID | None = None,
        chunk_type: ChunkType | None = None,
    ) -> list[RetrievedChunk]:
        """Return top_k chunks ranked by Reciprocal Rank Fusion."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("query cannot be empty.")
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if candidate_k < top_k:
            raise ValueError("candidate_k must be >= top_k.")

        # Offload CPU-bound ONNX query embedding so asyncio stays responsive.
        query_vector = await asyncio.to_thread(
            self._embedder.embed_query, cleaned_query
        )
        if len(query_vector) != self._embedder.expected_dim:
            raise ValueError(
                f"Query embedding dim {len(query_vector)} != "
                f"expected {self._embedder.expected_dim}."
            )

        chunk_type_value = chunk_type.value if chunk_type is not None else None
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                HYBRID_SEARCH_SQL,
                query_vector,
                cleaned_query,
                document_id,
                chunk_type_value,
                candidate_k,
                self._rrf_k,
                top_k,
            )

        return [
            RetrievedChunk(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                chunk_index=row["chunk_index"],
                page_number=row["page_number"],
                chunk_type=ChunkType(row["chunk_type"]),
                section=row["section"],
                content=row["content"],
                rrf_score=float(row["rrf_score"]),
                vector_rank=row["vector_rank"],
                keyword_rank=row["keyword_rank"],
            )
            for row in rows
        ]