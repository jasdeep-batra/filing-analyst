import asyncio
from typing import Any
from uuid import uuid4

import pytest

from app.ingestion.models import ChunkType
from app.retrieval.hybrid import HYBRID_SEARCH_SQL, HybridRetriever, compute_rrf_score


class FakeConn:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.last_sql: str | None = None
        self.last_args: tuple[Any, ...] = ()

    async def fetch(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        self.last_sql = sql
        self.last_args = args
        return self.rows


class FakeAcquireContext:
    def __init__(self, conn: FakeConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> FakeConn:
        return self._conn

    async def __aexit__(self, *_exc: object) -> None:
        return None


class FakePool:
    def __init__(self, conn: FakeConn) -> None:
        self._conn = conn

    def acquire(self) -> FakeAcquireContext:
        return FakeAcquireContext(self._conn)


class FakeEmbedder:
    def __init__(self, *, expected_dim: int = 4, return_dim: int = 4) -> None:
        self.expected_dim = expected_dim
        self._return_dim = return_dim
        self.last_query: str | None = None

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * self._return_dim for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        self.last_query = query
        return [0.2] * self._return_dim


def test_compute_rrf_score_rewards_dual_leg_agreement() -> None:
    both = compute_rrf_score(vector_rank=2, keyword_rank=2, k=60)
    vector_only = compute_rrf_score(vector_rank=1, keyword_rank=None, k=60)
    assert both == pytest.approx(2.0 / 62.0)
    assert vector_only == pytest.approx(1.0 / 61.0)
    assert both > vector_only


def test_hybrid_retriever_maps_rows_and_forwards_filters() -> None:
    doc_id = uuid4()
    chunk_id = uuid4()
    fake_row = {
        "chunk_id": chunk_id,
        "document_id": doc_id,
        "chunk_index": 12,
        "page_number": 4,
        "chunk_type": "table",
        "section": "Income Statement",
        "content": "| Revenue | 100 |",
        "rrf_score": 2.0 / 61.0,
        "vector_rank": 1,
        "keyword_rank": 1,
    }
    conn = FakeConn([fake_row])
    embedder = FakeEmbedder(expected_dim=4, return_dim=4)
    retriever = HybridRetriever(FakePool(conn), embedder, rrf_k=60)

    results = asyncio.run(
        retriever.search(
            "  total revenue  ",
            top_k=3,
            candidate_k=15,
            document_id=doc_id,
            chunk_type=ChunkType.TABLE,
        )
    )

    assert embedder.last_query == "total revenue"
    assert conn.last_sql == HYBRID_SEARCH_SQL
    assert conn.last_args == (
        [0.2, 0.2, 0.2, 0.2],
        "total revenue",
        doc_id,
        "table",
        15,
        60,
        3,
    )
    assert len(results) == 1
    assert results[0].chunk_id == chunk_id
    assert results[0].chunk_type == ChunkType.TABLE
    assert results[0].vector_rank == 1
    assert results[0].keyword_rank == 1


def test_hybrid_retriever_rejects_empty_query() -> None:
    conn = FakeConn([])
    retriever = HybridRetriever(FakePool(conn), FakeEmbedder())
    with pytest.raises(ValueError, match="empty"):
        asyncio.run(retriever.search("   "))


def test_hybrid_retriever_rejects_candidate_k_smaller_than_top_k() -> None:
    conn = FakeConn([])
    retriever = HybridRetriever(FakePool(conn), FakeEmbedder())
    with pytest.raises(ValueError, match="candidate_k"):
        asyncio.run(retriever.search("revenue", top_k=10, candidate_k=5))


def test_hybrid_retriever_rejects_mismatched_query_embedding_dim() -> None:
    conn = FakeConn([])
    embedder = FakeEmbedder(expected_dim=4, return_dim=3)
    retriever = HybridRetriever(FakePool(conn), embedder)
    with pytest.raises(ValueError, match="dim 3"):
        asyncio.run(retriever.search("revenue"))