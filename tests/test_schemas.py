from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.schemas.report import (
    Citation,
    ComputedMetric,
    ExtractedMetric,
    ExtractionStatus,
    FilingAnalysisReport,
    ScaleUnit,
)


def test_found_metric_with_citation_succeeds() -> None:
    metric = ExtractedMetric(
        metric_name="revenue",
        period="FY26 Q2",
        status=ExtractionStatus.FOUND,
        raw_value=1250.5,
        scale=ScaleUnit.MILLIONS,
        currency="USD",
        citation=Citation(
            page_number=4,
            exact_quote="Total net revenues were $1,250.5 million for the quarter.",
            section="Income Statement",
        ),
    )
    report = FilingAnalysisReport(
        document_id="doc-001",
        company_name="Example Corp",
        filing_type="10-Q",
        extracted_metrics=[metric],
        computed_metrics=[
            ComputedMetric(
                metric_name="revenue_yoy_growth_pct",
                status=ExtractionStatus.FOUND,
                value=Decimal("12.4"),
                unit=ScaleUnit.PERCENT,
                formula="(current - prior) / prior * 100",
                inputs_used=["revenue FY26 Q2", "revenue FY25 Q2"],
            )
        ],
        summary="Quarterly revenue was $1,250.5 million (page 4).",
        model_used="test-mock",
    )
    assert report.extracted_metrics[0].citation is not None
    assert report.extracted_metrics[0].citation.page_number == 4


def test_found_metric_without_citation_is_rejected() -> None:
    with pytest.raises(ValidationError, match="citation"):
        ExtractedMetric(
            metric_name="revenue",
            period="FY26 Q2",
            status=ExtractionStatus.FOUND,
            raw_value=1250.5,
            scale=ScaleUnit.MILLIONS,
            currency="USD",
        )


def test_not_found_metric_cannot_carry_a_number() -> None:
    with pytest.raises(ValidationError, match="raw_value must be None"):
        ExtractedMetric(
            metric_name="ebitda",
            period="FY26 Q2",
            status=ExtractionStatus.NOT_FOUND,
            raw_value=500.0,
        )