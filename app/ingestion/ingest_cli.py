import argparse
import asyncio
from pathlib import Path

from app.core.config import get_settings
from app.core.db import create_db_pool
from app.ingestion.embedder import FastEmbedder
from app.ingestion.pipeline import ingest_pdf
from app.ingestion.repository import DocumentRepository


async def run_ingest(args: argparse.Namespace) -> None:
    settings = get_settings()
    pool = await create_db_pool(settings)
    try:
        repo = DocumentRepository(pool)
        embedder = FastEmbedder(
            model_name=settings.embedding_model,
            expected_dim=settings.embedding_dim,
        )
        print(f"Ingesting {args.pdf_path} for {args.company} ({args.filing_type}) ...")
        result = await ingest_pdf(
            args.pdf_path,
            company_name=args.company,
            filing_type=args.filing_type,
            period_label=args.period,
            enable_ocr=args.ocr,
            repo=repo,
            embedder=embedder,
        )
        print(f"Outcome: {result.outcome}")
        print(f"Document ID: {result.document_id}")
        print(f"SHA-256: {result.content_sha256[:16]}...")
        if result.outcome == "indexed":
            counts = await repo.get_chunk_counts(result.document_id)
            print(f"Pages: {result.page_count}")
            print(f"Stored chunks in DB: {counts}")
    finally:
        await pool.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse, chunk, embed, and store a financial filing PDF in Postgres."
    )
    parser.add_argument("pdf_path", type=Path, help="Path to a local PDF file.")
    parser.add_argument("--company", required=True, help="e.g. 'NVIDIA'.")
    parser.add_argument(
        "--type",
        dest="filing_type",
        required=True,
        help="e.g. '10-Q' or '10-K'.",
    )
    parser.add_argument(
        "--period",
        default=None,
        help="Optional label, e.g. 'FY27 Q3'.",
    )
    parser.add_argument("--ocr", action="store_true", help="Enable OCR for scans.")
    args = parser.parse_args()
    asyncio.run(run_ingest(args))


if __name__ == "__main__":
    main()