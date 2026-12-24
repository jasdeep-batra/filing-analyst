import asyncio
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from app.ingestion.embedder import FastEmbedder
from app.ingestion.models import ChunkDraft, ChunkType, ParsedBlock, ParsedDocument
from app.ingestion.pipeline import build_embedding_input, compute_sha256, ingest_pdf


class FakeRepo:
    def __init__(self, *, action: str = "process") -> None:
        self.action = action
        self.doc_id = uuid4()
        self.saved_chunks: list[ChunkDraft] = []
        self.saved_embeddings: list[list[float]] = []
        self.failed_reason: str | None = None

    async def claim_document(
        self,
        *,
        company_name: str,
        filing_type: str,
        period_label: str | None,
        source_filename: str,
        content_sha256: str,
    ) -> tuple[UUID, str]:
        return self.doc_id, self.action

    async def save_chunks_and_mark_indexed(
        self,
        *,
        document_id: UUID,
        page_count: int | None,
        chunks: list[ChunkDraft],
        embeddings: list[list[float]],
    ) -> None:
        self.saved_chunks = chunks
        self.saved_embeddings = embeddings

    async def mark_failed(self, *, document_id: UUID, error_message: str) -> None:
        self.failed_reason = error_message


class FakeEmbedder:
    def __init__(self, *, expected_dim: int = 4, drop_one: bool = False) -> None:
        self.expected_dim = expected_dim
        self.drop_one = drop_one
        self.received_texts: list[str] = []

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        self.received_texts = texts
        count = len(texts) - 1 if self.drop_one else len(texts)
        return [[0.1] * self.expected_dim for _ in range(count)]

    def embed_query(self, query: str) -> list[float]:
        return [0.1] * self.expected_dim


def _fake_parse(
    _pdf_path: Path, *, converter: Any | None = None, enable_ocr: bool = False
) -> ParsedDocument:
    return ParsedDocument(
        page_count=2,
        blocks=[
            ParsedBlock(
                page_number=1,
                chunk_type=ChunkType.TEXT,
                section="Highlights",
                content="Revenue grew strongly this quarter.",
            ),
            ParsedBlock(
                page_number=2,
                chunk_type=ChunkType.TABLE,
                section="Income Statement",
                content="| Revenue | 100 | 90 |",
            ),
        ],
    )


def _create_dummy_pdf(tmp_path: Path) -> Path:
    pdf_path = tmp_path / "nvidia_q3.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 dummy test bytes")
    return pdf_path


def test_compute_sha256_is_deterministic(tmp_path: Path) -> None:
    pdf_path = _create_dummy_pdf(tmp_path)
    assert compute_sha256(pdf_path) == compute_sha256(pdf_path)
    assert len(compute_sha256(pdf_path)) == 64


def test_build_embedding_input_prepends_section() -> None:
    chunk = ChunkDraft(
        chunk_index=0,
        page_number=3,
        chunk_type=ChunkType.TABLE,
        section="Income Statement",
        content="| Revenue | 100 |",
        token_count=6,
    )
    assert build_embedding_input(chunk) == "Income Statement\n| Revenue | 100 |"


def test_ingest_pdf_indexes_chunks_and_embeds_with_section(tmp_path: Path) -> None:
    pdf_path = _create_dummy_pdf(tmp_path)
    repo = FakeRepo(action="process")
    embedder = FakeEmbedder(expected_dim=4)

    result = asyncio.run(
        ingest_pdf(
            pdf_path,
            company_name="NVIDIA",
            filing_type="10-Q",
            period_label="FY27 Q3",
            repo=repo,
            embedder=embedder,
            parse_fn=_fake_parse,
        )
    )

    assert result.outcome == "indexed"
    assert result.text_chunks == 1
    assert result.table_chunks == 1
    assert len(repo.saved_chunks) == 2
    assert repo.failed_reason is None
    assert embedder.received_texts[1].startswith("Income Statement\n| Revenue")


def test_ingest_pdf_skips_duplicate_without_parsing(tmp_path: Path) -> None:
    pdf_path = _create_dummy_pdf(tmp_path)
    repo = FakeRepo(action="skip_indexed")
    embedder = FakeEmbedder(expected_dim=4)
    called = False

    def should_not_run(*_args: Any, **_kwargs: Any) -> ParsedDocument:
        nonlocal called
        called = True
        return _fake_parse(pdf_path)

    result = asyncio.run(
        ingest_pdf(
            pdf_path,
            company_name="NVIDIA",
            filing_type="10-Q",
            repo=repo,
            embedder=embedder,
            parse_fn=should_not_run,
        )
    )

    assert result.outcome == "skipped_duplicate"
    assert called is False
    assert repo.saved_chunks == []


def test_ingest_pdf_marks_failed_on_embedding_count_mismatch(tmp_path: Path) -> None:
    pdf_path = _create_dummy_pdf(tmp_path)
    repo = FakeRepo(action="process")
    embedder = FakeEmbedder(expected_dim=4, drop_one=True)

    with pytest.raises(ValueError, match="vectors"):
        asyncio.run(
            ingest_pdf(
                pdf_path,
                company_name="NVIDIA",
                filing_type="10-Q",
                repo=repo,
                embedder=embedder,
                parse_fn=_fake_parse,
            )
        )

    assert repo.saved_chunks == []
    assert repo.failed_reason is not None
    assert "ValueError" in repo.failed_reason


def test_fast_embedder_rejects_wrong_dimension() -> None:
    embedder = FastEmbedder(model_name="fake-model", expected_dim=384)
    with pytest.raises(ValueError, match="expected 384"):
        embedder._validate([[0.1, 0.2, 0.3]])