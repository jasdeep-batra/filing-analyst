import argparse
from collections import Counter
from pathlib import Path

from app.ingestion.chunker import chunk_blocks
from app.ingestion.parser import parse_pdf


def main() -> None:
    arg_parser = argparse.ArgumentParser(
        description="Preview Docling parsing and chunking for a local PDF."
    )
    arg_parser.add_argument("pdf_path", type=Path, help="Path to a local PDF file.")
    arg_parser.add_argument(
        "--ocr",
        action="store_true",
        help="Enable OCR for scanned PDFs (slower on CPU).",
    )
    args = arg_parser.parse_args()

    print(f"Parsing {args.pdf_path} (ocr={args.ocr}) ...")
    parsed = parse_pdf(args.pdf_path, enable_ocr=args.ocr)
    chunks = chunk_blocks(parsed.blocks)
    counts = Counter(chunk.chunk_type for chunk in chunks)

    print(f"Pages: {parsed.page_count}")
    print(f"Raw blocks: {len(parsed.blocks)}")
    print(f"Chunks: {len(chunks)} (text={counts['text']}, table={counts['table']})")

    tables = [c for c in chunks if c.chunk_type == "table"]
    samples = tables[:2] if tables else chunks[:2]

    for sample in samples:
        header = (
            f"\n--- chunk_index={sample.chunk_index} | "
            f"page={sample.page_number} | type={sample.chunk_type} | "
            f"tokens~{sample.token_count} | section={sample.section!r} ---"
        )
        print(header)
        print(sample.content[:1200])


if __name__ == "__main__":
    main()