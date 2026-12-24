from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ExtractionStatus(StrEnum):
    """Explicit lookup outcome so the pipeline abstains instead of guessing."""

    FOUND = "found"
    NOT_FOUND = "not_found"
    AMBIGUOUS = "ambiguous"


class ScaleUnit(StrEnum):
    """Unit scale printed in tables (covers US SEC and Indian NSE/BSE filings)."""

    EXACT = "exact"
    THOUSANDS = "thousands"
    MILLIONS = "millions"
    BILLIONS = "billions"
    LAKHS = "lakhs"
    CRORES = "crores"
    PERCENT = "percent"
    RATIO = "ratio"


class StrictSchema(BaseModel):
    """Shared base contract: reject extra keys and keep objects immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Citation(StrictSchema):
    """Verbatim source anchor inside the parsed PDF."""

    page_number: int = Field(..., ge=1, description="1-based page number in the PDF.")
    exact_quote: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Verbatim row or sentence supporting the extracted number.",
    )
    section: str | None = Field(
        default=None,
        description="Optional table/heading, e.g. 'Consolidated Income Statement'.",
    )


class ExtractedMetric(StrictSchema):
    """Raw figure extracted by the LLM—no calculated margins or growth rates."""

    metric_name: str = Field(..., min_length=1, description="e.g. 'revenue'.")
    period: str = Field(..., min_length=1, description="e.g. 'FY26 Q2'.")
    status: ExtractionStatus
    raw_value: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Uncomputed value as printed; must be None unless status='found'.",
    )
    scale: ScaleUnit | None = Field(
        default=None,
        description="Scale from table header or footnote (e.g. 'millions', 'crores').",
    )
    currency: str | None = Field(
        default=None,
        pattern=r"^[A-Z]{3}$",
        description="ISO-4217 currency code (e.g. 'USD', 'INR'), if monetary.",
    )
    citation: Citation | None = Field(
        default=None,
        description="Required whenever status is 'found'.",
    )
    reason: str | None = Field(
        default=None,
        description="Short note when status is 'not_found' or 'ambiguous'.",
    )

    @model_validator(mode="after")
    def enforce_grounding_invariant(self) -> "ExtractedMetric":
        if self.status == ExtractionStatus.FOUND:
            if self.raw_value is None:
                raise ValueError("raw_value is required when status is 'found'.")
            if self.scale is None:
                raise ValueError("scale is required when status is 'found'.")
            if self.citation is None:
                raise ValueError(
                    "citation (page_number + exact_quote) is required when "
                    "status is 'found'."
                )
        elif self.raw_value is not None:
            raise ValueError(
                f"raw_value must be None when status is '{self.status}'."
            )
        return self


class ComputedMetric(StrictSchema):
    """Derived figure calculated strictly by deterministic Python (Decimal math)."""

    metric_name: str = Field(..., min_length=1)
    status: ExtractionStatus
    value: Decimal | None = None
    unit: ScaleUnit
    formula: str = Field(..., min_length=1, description="Exact formula audit trail.")
    inputs_used: list[str] = Field(default_factory=list)
    note: str | None = None

    @model_validator(mode="after")
    def enforce_value_matches_status(self) -> "ComputedMetric":
        if self.status == ExtractionStatus.FOUND and self.value is None:
            raise ValueError("ComputedMetric value is required when status is 'found'.")
        if self.status != ExtractionStatus.FOUND and self.value is not None:
            raise ValueError(
                f"ComputedMetric value must be None when status is '{self.status}'."
            )
        return self


class FilingAnalysisReport(StrictSchema):
    """Top-level API response returned after extraction and deterministic math."""

    document_id: str = Field(..., min_length=1)
    company_name: str = Field(..., min_length=1)
    filing_type: str = Field(..., min_length=1, description="e.g. '10-Q', '10-K'.")
    extracted_metrics: list[ExtractedMetric]
    computed_metrics: list[ComputedMetric] = Field(default_factory=list)
    summary: str = Field(..., min_length=1)
    warnings: list[str] = Field(default_factory=list)
    model_used: str = Field(..., min_length=1)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))