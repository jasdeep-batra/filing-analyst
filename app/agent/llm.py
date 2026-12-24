from typing import Any, Literal, Protocol

from pydantic import Field

from app.core.config import Settings
from app.retrieval.models import RetrievedChunk
from app.schemas.report import ExtractedMetric, StrictSchema

SYSTEM_PROMPT = (
    "You are a strict financial filing extraction assistant.\n"
    "Rules:\n"
    "1. Use ONLY facts printed in the provided filing chunks.\n"
    "2. Never invent numbers. If a requested figure is missing, set "
    "status='not_found', raw_value=None, scale=None, citation=None, and explain "
    "briefly in reason.\n"
    "3. Whenever status='found', you MUST populate raw_value, scale, and citation "
    "with the exact page_number and a verbatim exact_quote from that chunk.\n"
    "4. NEVER perform mental math (no YoY growth, margins, ratios, or bps changes). "
    "Instead, extract each raw input figure into extracted_metrics and request the "
    "formula in calculations using 0-based primary_index and secondary_index.\n"
    "5. Keep summary concise, factual, and grounded only in extracted figures."
)


class CalculationPlan(StrictSchema):
    """Structured request telling Python which Decimal formula to execute."""

    operation: Literal["pct_change", "margin_pct", "bps_change", "ratio"]
    metric_name: str = Field(..., min_length=1)
    primary_index: int = Field(
        ...,
        ge=0,
        description="0-based index in extracted_metrics (current or numerator).",
    )
    secondary_index: int = Field(
        ...,
        ge=0,
        description="0-based index in extracted_metrics (prior or denominator).",
    )


class LLMExtractionOutput(StrictSchema):
    """Structured JSON contract enforced directly on the LLM response."""

    extracted_metrics: list[ExtractedMetric]
    calculations: list[CalculationPlan] = Field(default_factory=list)
    summary: str = Field(..., min_length=1)
    warnings: list[str] = Field(default_factory=list)


class ExtractorProtocol(Protocol):
    """Contract shared by GeminiExtractor and fast unit-test fakes."""

    async def extract(
        self,
        *,
        question: str,
        company_name: str,
        filing_type: str,
        chunks: list[RetrievedChunk],
    ) -> LLMExtractionOutput: ...


def format_chunks_for_prompt(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit page and section anchors."""
    parts: list[str] = []
    for idx, chunk in enumerate(chunks):
        header = (
            f"[Chunk {idx} | page={chunk.page_number} | "
            f"type={chunk.chunk_type.value} | section={chunk.section or 'N/A'}]"
        )
        parts.append(f"{header}\n{chunk.content}")
    return "\n\n---\n\n".join(parts)


def build_chat_model(settings: Settings) -> Any:
    """Build the configured LangChain chat client (lazy import keeps startup fast)."""
    if settings.llm_provider != "gemini":
        raise ValueError(
            f"Provider {settings.llm_provider!r} is not wired yet; set "
            "LLM_PROVIDER=gemini in .env."
        )
    if settings.google_api_key is None:
        raise ValueError("GOOGLE_API_KEY must be set in .env for Gemini.")

    api_key = settings.google_api_key.get_secret_value().strip()
    if not api_key:
        raise ValueError("GOOGLE_API_KEY cannot be empty.")

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        api_key=api_key,
        temperature=0.0,
        timeout=settings.llm_timeout_seconds,
        max_retries=2,
    )


class GeminiExtractor:
    """Calls Gemini with native JSON Schema enforcement matching Pydantic."""

    def __init__(self, chat_model: Any) -> None:
        self._structured_llm = chat_model.with_structured_output(
            LLMExtractionOutput,
            method="json_schema",
        )

    async def extract(
        self,
        *,
        question: str,
        company_name: str,
        filing_type: str,
        chunks: list[RetrievedChunk],
    ) -> LLMExtractionOutput:
        from langchain_core.messages import HumanMessage, SystemMessage

        context = format_chunks_for_prompt(chunks)
        user_prompt = (
            f"Company: {company_name}\n"
            f"Filing Type: {filing_type}\n"
            f"Question: {question}\n\n"
            f"Retrieved Filing Chunks:\n{context}"
        )
        result = await self._structured_llm.ainvoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        if not isinstance(result, LLMExtractionOutput):
            return LLMExtractionOutput.model_validate(result)
        return result