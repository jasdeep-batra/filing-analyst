import argparse
import asyncio
from uuid import UUID

from app.core.config import get_settings
from app.core.db import create_db_pool
from app.ingestion.embedder import FastEmbedder
from app.ingestion.models import ChunkType
from app.retrieval.hybrid import HybridRetriever


async def run_search(args: argparse.Namespace) -> None:
    settings = get_settings()
    pool = await create_db_pool(settings)
    try:
        embedder = FastEmbedder(
            model_name=settings.embedding_model,
            expected_dim=settings.embedding_dim,
        )
        retriever = HybridRetriever(pool, embedder)
        doc_id = UUID(args.doc_id) if args.doc_id else None
        chunk_type = ChunkType(args.chunk_type) if args.chunk_type else None

        results = await retriever.search(
            args.query,
            top_k=args.top_k,
            candidate_k=max(args.candidate_k, args.top_k),
            document_id=doc_id,
            chunk_type=chunk_type,
        )

        if not results:
            print("No matching chunks found.")
            return

        print(f"Found {len(results)} result(s) for: {args.query!r}")
        for idx, hit in enumerate(results, start=1):
            header = (
                f"\n[{idx}] rrf={hit.rrf_score:.4f} | "
                f"vec_rank={hit.vector_rank} | kw_rank={hit.keyword_rank} | "
                f"page={hit.page_number} | type={hit.chunk_type} | "
                f"section={hit.section!r}"
            )
            print(header)
            print(hit.content[:600])
    finally:
        await pool.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run hybrid vector + keyword search against indexed filings."
    )
    parser.add_argument("query", help="Search question or financial phrase.")
    parser.add_argument(
        "--doc-id",
        default=None,
        help="Optional document UUID filter.",
    )
    parser.add_argument(
        "--type",
        dest="chunk_type",
        choices=["text", "table"],
        default=None,
        help="Optional filter: 'text' or 'table'.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Final rows returned.")
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=25,
        help="Candidates pulled per leg before RRF fusion.",
    )
    args = parser.parse_args()
    asyncio.run(run_search(args))


if __name__ == "__main__":
    main()