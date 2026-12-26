import asyncio
from decimal import Decimal
from uuid import UUID, uuid4

import pytest

from app.agent.graph import build_analysis_graph
from app.agent.llm import CalculationPlan, LLMExtractionOutput, build_chat_model
from app.core.config import Settings
from app.ingestion.models import ChunkType
from app.retrieval.models import RetrievedChunk
from app.schemas.report import (
    Citation,
    ExtractedMetric,
    ExtractionStatus,
    ScaleUnit,
)


class FakeRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    async def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 25,
        document_id: UUID | None = None,
        chunk_type: ChunkType | None = None,
    ) -> list[RetrievedChunk]:
        return self._chunks[:top_k]


class FakeExtractor:
    def __init__(self, output: LLMExtractionOutput) -> None:
        self._output = output
        self.called = False

    async def extract(
        self,
        *,
        question: str,
        company_name: str,
        filing_type: str,
        chunks: list[RetrievedChunk],
    ) -> LLMExtractionOutput:
        self.called = True
        return self._output


def _sample_chunk(doc_id: UUID, page: int = 3) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid4(),
        document_id=doc_id,
        chunk_index=10,
        page_number=page,
        chunk_type=ChunkType.TABLE,
        section="Condensed Consolidated Statements of Income",
        content="| Revenue | 35,082 | 18,120 |",
        rrf_score=0.032,
        vector_rank=1,
        keyword_rank=1,
    )


def _found_metric(
    name: str,
    period: str,
    value: float,
    *,
    scale: ScaleUnit = ScaleUnit.MILLIONS,
    page: int = 3,
) -> ExtractedMetric:
    return ExtractedMetric(
        metric_name=name,
        period=period,
        status=ExtractionStatus.FOUND,
        raw_value=value,
        scale=scale,
        currency="USD",
        citation=Citation(
            page_number=page,
            exact_quote=f"{name}: {value}",
            section="Income Statement",
        ),
    )


def test_graph_runs_end_to_end_and_computes_yoy_growth() -> None:
    doc_id = uuid4()
    extraction = LLMExtractionOutput(
        extracted_metrics=[
            _found_metric("revenue", "FY27 Q3", 35082.0),
            _found_metric("revenue", "FY26 Q3", 18120.0),
        ],
        calculations=[
            CalculationPlan(
                operation="pct_change",
                metric_name="revenue_yoy_growth",
                primary_index=0,
                secondary_index=1,
            )
        ],
        summary="Revenue rose from $18,120M to $35,082M YoY.",
    )
    extractor = FakeExtractor(extraction)
    graph = build_analysis_graph(
        retriever=FakeRetriever([_sample_chunk(doc_id, page=3)]),
        extractor=extractor,
        model_used="gemini-test",
    )

    state = asyncio.run(
        graph.ainvoke(
            {
                "document_id": doc_id,
                "company_name": "NVIDIA",
                "filing_type": "10-Q",
                "question": "What was revenue and YoY growth?",
            }
        )
    )
    report = state["report"]

    assert extractor.called is True
    assert report.warnings == []
    assert len(report.computed_metrics) == 1
    assert report.computed_metrics[0].status == ExtractionStatus.FOUND
    assert report.computed_metrics[0].value == Decimal("93.61")
    assert report.computed_metrics[0].unit == ScaleUnit.PERCENT


def test_graph_skips_llm_when_no_chunks_retrieved() -> None:
    doc_id = uuid4()
    extractor = FakeExtractor(
        LLMExtractionOutput(extracted_metrics=[], summary="Should not run.")
    )
    graph = build_analysis_graph(
        retriever=FakeRetriever([]),
        extractor=extractor,
        model_used="gemini-test",
    )

    state = asyncio.run(
        graph.ainvoke(
            {
                "document_id": doc_id,
                "company_name": "NVIDIA",
                "filing_type": "10-Q",
                "question": "Unrelated question?",
            }
        )
    )
    report = state["report"]

    assert extractor.called is False
    assert report.extracted_metrics == []
    assert any("skipped LLM call" in w for w in report.warnings)


def test_graph_blocks_math_on_scale_mismatch() -> None:
    doc_id = uuid4()
    extraction = LLMExtractionOutput(
        extracted_metrics=[
            _found_metric("revenue", "FY27 Q3", 35.08, scale=ScaleUnit.BILLIONS),
            _found_metric("revenue", "FY26 Q3", 18120.0, scale=ScaleUnit.MILLIONS),
        ],
        calculations=[
            CalculationPlan(
                operation="pct_change",
                metric_name="revenue_yoy_growth",
                primary_index=0,
                secondary_index=1,
            )
        ],
        summary="Mixed scales extracted.",
    )
    graph = build_analysis_graph(
        retriever=FakeRetriever([_sample_chunk(doc_id, page=3)]),
        extractor=FakeExtractor(extraction),
        model_used="gemini-test",
    )

    state = asyncio.run(
        graph.ainvoke(
            {
                "document_id": doc_id,
                "company_name": "NVIDIA",
                "filing_type": "10-Q",
                "question": "Revenue YoY growth?",
            }
        )
    )
    report = state["report"]

    assert report.computed_metrics[0].status == ExtractionStatus.NOT_FOUND
    assert report.computed_metrics[0].value is None
    assert any("scale mismatch" in w for w in report.warnings)


def test_graph_handles_zero_denominator_without_crashing() -> None:
    doc_id = uuid4()
    extraction = LLMExtractionOutput(
        extracted_metrics=[
            _found_metric("gross_profit", "FY27 Q3", 100.0),
            _found_metric("revenue", "FY27 Q3", 0.0),
        ],
        calculations=[
            CalculationPlan(
                operation="margin_pct",
                metric_name="gross_margin",
                primary_index=0,
                secondary_index=1,
            )
        ],
        summary="Zero revenue edge case.",
    )
    graph = build_analysis_graph(
        retriever=FakeRetriever([_sample_chunk(doc_id, page=3)]),
        extractor=FakeExtractor(extraction),
        model_used="gemini-test",
    )

    state = asyncio.run(
        graph.ainvoke(
            {
                "document_id": doc_id,
                "company_name": "NVIDIA",
                "filing_type": "10-Q",
                "question": "Gross margin?",
            }
        )
    )
    report = state["report"]

    assert report.computed_metrics[0].status == ExtractionStatus.NOT_FOUND
    assert any("greater than zero" in w for w in report.warnings)


def test_graph_warns_when_citation_page_not_in_retrieved_chunks() -> None:
    doc_id = uuid4()
    extraction = LLMExtractionOutput(
        extracted_metrics=[_found_metric("revenue", "FY27 Q3", 35082.0, page=99)],
        summary="Cited wrong page.",
    )
    graph = build_analysis_graph(
        retriever=FakeRetriever([_sample_chunk(doc_id, page=3)]),
        extractor=FakeExtractor(extraction),
        model_used="gemini-test",
    )

    state = asyncio.run(
        graph.ainvoke(
            {
                "document_id": doc_id,
                "company_name": "NVIDIA",
                "filing_type": "10-Q",
                "question": "Revenue?",
            }
        )
    )
    report = state["report"]

    assert any("page 99" in w for w in report.warnings)


def test_build_chat_model_rejects_missing_api_key() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[arg-type]
        postgres_user="analyst",
        postgres_password="secret",
        postgres_db="filing_analyst",
        llm_provider="gemini",
        google_api_key=None,
    )
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        build_chat_model(settings)