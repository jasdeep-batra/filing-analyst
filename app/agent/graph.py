from typing import Any, Protocol
from uuid import UUID

from langgraph.graph import END, START, StateGraph

from app.agent.llm import CalculationPlan, ExtractorProtocol, LLMExtractionOutput
from app.agent.math_tools import (
    compute_bps_change,
    compute_margin_pct,
    compute_pct_change,
    compute_ratio,
)
from app.agent.state import AgentState
from app.ingestion.models import ChunkType
from app.retrieval.models import RetrievedChunk
from app.schemas.report import (
    ComputedMetric,
    ExtractedMetric,
    ExtractionStatus,
    FilingAnalysisReport,
    ScaleUnit,
)


class RetrieverProtocol(Protocol):
    """Contract shared by HybridRetriever and fast unit-test fakes."""

    async def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 25,
        document_id: UUID | None = None,
        chunk_type: ChunkType | None = None,
    ) -> list[RetrievedChunk]: ...


def _metric_ref(metric: ExtractedMetric) -> str:
    return f"{metric.metric_name} ({metric.period})"


def _failed_computed_metric(
    plan: CalculationPlan,
    *,
    unit: ScaleUnit,
    inputs_used: list[str],
    note: str,
) -> ComputedMetric:
    return ComputedMetric(
        metric_name=plan.metric_name,
        status=ExtractionStatus.NOT_FOUND,
        value=None,
        unit=unit,
        formula=f"{plan.operation} skipped",
        inputs_used=inputs_used,
        note=note,
    )


def _target_scale_unit(operation: str) -> ScaleUnit:
    if operation in ("pct_change", "margin_pct"):
        return ScaleUnit.PERCENT
    if operation == "ratio":
        return ScaleUnit.RATIO
    return ScaleUnit.EXACT


def _execute_calculation(
    plan: CalculationPlan,
    metrics: list[ExtractedMetric],
) -> tuple[ComputedMetric, str | None]:
    """Run one requested calculation deterministically with unit/scale guards."""
    unit = _target_scale_unit(plan.operation)

    if plan.primary_index >= len(metrics) or plan.secondary_index >= len(metrics):
        msg = (
            f"Skipped '{plan.metric_name}': calculation indexes "
            f"({plan.primary_index}, {plan.secondary_index}) out of range."
        )
        return _failed_computed_metric(plan, unit=unit, inputs_used=[], note=msg), msg

    primary = metrics[plan.primary_index]
    secondary = metrics[plan.secondary_index]
    inputs_used = [_metric_ref(primary), _metric_ref(secondary)]

    if (
        primary.status != ExtractionStatus.FOUND
        or secondary.status != ExtractionStatus.FOUND
        or primary.raw_value is None
        or secondary.raw_value is None
    ):
        msg = (
            f"Skipped '{plan.metric_name}': required input missing "
            f"({inputs_used[0]}={primary.status.value}, "
            f"{inputs_used[1]}={secondary.status.value})."
        )
        return (
            _failed_computed_metric(
                plan, unit=unit, inputs_used=inputs_used, note=msg
            ),
            msg,
        )

    if plan.operation == "bps_change":
        if primary.scale != ScaleUnit.PERCENT or secondary.scale != ScaleUnit.PERCENT:
            msg = (
                f"Skipped '{plan.metric_name}': bps_change requires both inputs "
                f"in 'percent' scale, got {primary.scale} and {secondary.scale}."
            )
            return (
                _failed_computed_metric(
                    plan, unit=unit, inputs_used=inputs_used, note=msg
                ),
                msg,
            )
    elif primary.scale != secondary.scale:
        msg = (
            f"Skipped '{plan.metric_name}': scale mismatch between "
            f"{inputs_used[0]} ({primary.scale}) and "
            f"{inputs_used[1]} ({secondary.scale})."
        )
        return (
            _failed_computed_metric(
                plan, unit=unit, inputs_used=inputs_used, note=msg
            ),
            msg,
        )

    primary_str = str(primary.raw_value)
    secondary_str = str(secondary.raw_value)

    try:
        if plan.operation == "pct_change":
            res = compute_pct_change(
                current=primary_str,
                prior=secondary_str,
                metric_name=plan.metric_name,
            )
            note = None
        elif plan.operation == "margin_pct":
            res = compute_margin_pct(
                numerator=primary_str,
                revenue=secondary_str,
                metric_name=plan.metric_name,
            )
            note = None
        elif plan.operation == "bps_change":
            res = compute_bps_change(
                current_pct=primary_str,
                prior_pct=secondary_str,
                metric_name=plan.metric_name,
            )
            note = "Value expressed in basis points (bps)."
        else:
            res = compute_ratio(
                numerator=primary_str,
                denominator=secondary_str,
                metric_name=plan.metric_name,
            )
            note = None
    except ValueError as exc:
        msg = f"Skipped '{plan.metric_name}': {exc}"
        return (
            _failed_computed_metric(
                plan, unit=unit, inputs_used=inputs_used, note=msg
            ),
            msg,
        )

    return (
        ComputedMetric(
            metric_name=res.metric_name,
            status=ExtractionStatus.FOUND,
            value=res.value,
            unit=unit,
            formula=res.formula,
            inputs_used=inputs_used,
            note=note,
        ),
        None,
    )


def build_analysis_graph(
    *,
    retriever: RetrieverProtocol,
    extractor: ExtractorProtocol,
    model_used: str,
) -> Any:
    """Compile the bounded 4-station LangGraph pipeline."""

    async def retrieve_node(state: AgentState) -> dict[str, Any]:
        top_k = state.get("top_k", 5)
        chunks = await retriever.search(
            state["question"],
            top_k=top_k,
            candidate_k=max(25, top_k * 3),
            document_id=state["document_id"],
        )
        return {"chunks": chunks}

    async def extract_node(state: AgentState) -> dict[str, Any]:
        chunks = state.get("chunks", [])
        if not chunks:
            return {
                "extraction": LLMExtractionOutput(
                    extracted_metrics=[],
                    calculations=[],
                    summary=(
                        "No relevant chunks were retrieved for this question "
                        "from the selected filing."
                    ),
                    warnings=["Retrieval returned 0 chunks; skipped LLM call."],
                )
            }

        extraction = await extractor.extract(
            question=state["question"],
            company_name=state["company_name"],
            filing_type=state["filing_type"],
            chunks=chunks,
        )
        return {"extraction": extraction}

    async def compute_math_node(state: AgentState) -> dict[str, Any]:
        extraction = state["extraction"]
        computed: list[ComputedMetric] = []
        warnings: list[str] = []

        for plan in extraction.calculations:
            metric, warn = _execute_calculation(plan, extraction.extracted_metrics)
            computed.append(metric)
            if warn:
                warnings.append(warn)

        return {"computed_metrics": computed, "math_warnings": warnings}

    async def report_node(state: AgentState) -> dict[str, Any]:
        chunks = state.get("chunks", [])
        extraction = state["extraction"]
        retrieved_pages = {chunk.page_number for chunk in chunks}

        all_warnings = list(extraction.warnings)
        all_warnings.extend(state.get("math_warnings", []))

        for metric in extraction.extracted_metrics:
            if (
                metric.status == ExtractionStatus.FOUND
                and metric.citation is not None
                and metric.citation.page_number not in retrieved_pages
            ):
                all_warnings.append(
                    f"Citation audit warning: '{metric.metric_name}' cites "
                    f"page {metric.citation.page_number}, which was not among "
                    f"retrieved pages {sorted(retrieved_pages)}."
                )

        report = FilingAnalysisReport(
            document_id=str(state["document_id"]),
            company_name=state["company_name"],
            filing_type=state["filing_type"],
            extracted_metrics=extraction.extracted_metrics,
            computed_metrics=state.get("computed_metrics", []),
            summary=extraction.summary,
            warnings=all_warnings,
            model_used=model_used,
        )
        return {"report": report}

    builder = StateGraph(AgentState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("extract", extract_node)
    builder.add_node("compute_math", compute_math_node)
    builder.add_node("report", report_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "extract")
    builder.add_edge("extract", "compute_math")
    builder.add_edge("compute_math", "report")
    builder.add_edge("report", END)

    return builder.compile()