import argparse
import asyncio
from uuid import UUID

import asyncpg

from app.agent.graph import build_analysis_graph
from app.agent.llm import GeminiExtractor, build_chat_model
from app.core.config import get_settings
from app.core.db import create_db_pool
from app.ingestion.embedder import FastEmbedder
from app.retrieval.hybrid import HybridRetriever


async def _fetch_document_meta(
    pool: asyncpg.Pool, doc_id: UUID | None
) -> asyncpg.Record:
    """Fetch requested document or fall back to the latest indexed filing."""
    async with pool.acquire() as conn:
        if doc_id is not None:
            row = await conn.fetchrow(
                """
                SELECT id, company_name, filing_type, period_label, status
                FROM documents
                WHERE id = $1;
                """,
                doc_id,
            )
            if row is None:
                raise ValueError(f"Document ID not found: {doc_id}")
            if row["status"] != "indexed":
                raise ValueError(
                    f"Document {doc_id} has status={row['status']!r}, not 'indexed'."
                )
            return row

        row = await conn.fetchrow(
            """
            SELECT id, company_name, filing_type, period_label, status
            FROM documents
            WHERE status = 'indexed'
            ORDER BY updated_at DESC
            LIMIT 1;
            """
        )
        if row is None:
            raise ValueError("No indexed documents found. Run ingest_cli first.")
        return row


async def run_analysis(args: argparse.Namespace) -> None:
    settings = get_settings()
    pool = await create_db_pool(settings)
    try:
        requested_id = UUID(args.doc_id) if args.doc_id else None
        doc = await _fetch_document_meta(pool, requested_id)

        embedder = FastEmbedder(
            model_name=settings.embedding_model,
            expected_dim=settings.embedding_dim,
        )
        retriever = HybridRetriever(pool, embedder)
        chat_model = build_chat_model(settings)
        extractor = GeminiExtractor(chat_model)

        graph = build_analysis_graph(
            retriever=retriever,
            extractor=extractor,
            model_used=settings.llm_model,
        )

        print(
            f"Analyzing {doc['company_name']} {doc['filing_type']} "
            f"(id={doc['id']}) with {settings.llm_model} ..."
        )
        final_state = await graph.ainvoke(
            {
                "document_id": doc["id"],
                "company_name": doc["company_name"],
                "filing_type": doc["filing_type"],
                "question": args.question,
                "top_k": args.top_k,
            }
        )
        report = final_state["report"]
        print(report.model_dump_json(indent=2))
    finally:
        await pool.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run audited LangGraph financial analysis on an indexed filing."
    )
    parser.add_argument("question", help="Financial question to answer with citations.")
    parser.add_argument(
        "--doc-id",
        default=None,
        help="Optional document UUID (defaults to latest indexed filing).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of hybrid-ranked chunks to pass to the LLM.",
    )
    args = parser.parse_args()
    asyncio.run(run_analysis(args))


if __name__ == "__main__":
    main()