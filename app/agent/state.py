from typing import TypedDict
from uuid import UUID

from app.agent.llm import LLMExtractionOutput
from app.retrieval.models import RetrievedChunk
from app.schemas.report import ComputedMetric, FilingAnalysisReport


class AgentState(TypedDict, total=False):
    """Shared state dictionary passed across the 4 LangGraph stations."""

    # Inputs supplied by the caller
    document_id: UUID
    company_name: str
    filing_type: str
    question: str
    top_k: int

    # Intermediate artifacts populated station by station
    chunks: list[RetrievedChunk]
    extraction: LLMExtractionOutput
    computed_metrics: list[ComputedMetric]
    math_warnings: list[str]

    # Final audited contract
    report: FilingAnalysisReport