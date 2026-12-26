from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

type NumericInput = Decimal | int | str

HUNDRED = Decimal("100")


@dataclass(frozen=True, slots=True)
class MathResult:
    """Deterministic financial calculation output with an audit trail."""

    metric_name: str
    value: Decimal
    unit: str
    formula: str


def to_decimal(value: NumericInput) -> Decimal:
    """Parse an exact base-10 Decimal while rejecting bools, floats, and NaN."""
    if isinstance(value, bool):
        raise TypeError("Boolean values are not valid financial numbers.")
    if isinstance(value, float):
        raise TypeError("Pass str, int, or Decimal instead of binary float.")

    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        if not cleaned:
            raise ValueError("Financial number string cannot be empty.")
        try:
            parsed = Decimal(cleaned)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid financial number: {value!r}") from exc
    elif isinstance(value, Decimal | int):
        parsed = Decimal(value)
    else:
        raise TypeError(f"Unsupported numeric input type: {type(value).__name__}")

    if not parsed.is_finite():
        raise ValueError(f"Financial number must be finite, got: {value!r}")
    return parsed


def round_decimal(value: Decimal, *, places: int = 2) -> Decimal:
    """Round a Decimal to fixed decimal places using financial ROUND_HALF_UP."""
    if places < 0:
        raise ValueError("places must be >= 0.")
    quantum = Decimal(1).scaleb(-places)
    return value.quantize(quantum, rounding=ROUND_HALF_UP)


def compute_pct_change(
    *,
    current: NumericInput,
    prior: NumericInput,
    metric_name: str = "pct_change",
    places: int = 2,
) -> MathResult:
    """Compute percentage growth/decline using abs(prior) for sign safety."""
    cur = to_decimal(current)
    prev = to_decimal(prior)
    if prev == 0:
        raise ValueError("Cannot compute percentage change when prior is zero.")

    raw_pct = ((cur - prev) / abs(prev)) * HUNDRED
    rounded = round_decimal(raw_pct, places=places)
    formula = f"(({cur} - {prev}) / abs({prev})) * 100 = {rounded}%"
    return MathResult(
        metric_name=metric_name,
        value=rounded,
        unit="%",
        formula=formula,
    )


def compute_margin_pct(
    *,
    numerator: NumericInput,
    revenue: NumericInput,
    metric_name: str = "margin_pct",
    places: int = 2,
) -> MathResult:
    """Compute a profitability margin percentage (e.g., gross or net margin)."""
    num = to_decimal(numerator)
    rev = to_decimal(revenue)
    if rev <= 0:
        raise ValueError("Revenue must be greater than zero to compute margin.")

    raw_pct = (num / rev) * HUNDRED
    rounded = round_decimal(raw_pct, places=places)
    formula = f"({num} / {rev}) * 100 = {rounded}%"
    return MathResult(
        metric_name=metric_name,
        value=rounded,
        unit="%",
        formula=formula,
    )


def compute_bps_change(
    *,
    current_pct: NumericInput,
    prior_pct: NumericInput,
    metric_name: str = "bps_change",
    places: int = 2,
) -> MathResult:
    """Compute change between two percentages in basis points (1% = 100 bps)."""
    cur = to_decimal(current_pct)
    prev = to_decimal(prior_pct)
    raw_bps = (cur - prev) * HUNDRED
    rounded = round_decimal(raw_bps, places=places)
    formula = f"({cur}% - {prev}%) * 100 = {rounded} bps"
    return MathResult(
        metric_name=metric_name,
        value=rounded,
        unit="bps",
        formula=formula,
    )


def compute_ratio(
    *,
    numerator: NumericInput,
    denominator: NumericInput,
    metric_name: str = "ratio",
    places: int = 2,
) -> MathResult:
    """Compute a financial multiple/ratio (e.g., Debt-to-Equity, Current Ratio)."""
    num = to_decimal(numerator)
    den = to_decimal(denominator)
    if den == 0:
        raise ValueError("Cannot compute ratio when denominator is zero.")

    raw_ratio = num / den
    rounded = round_decimal(raw_ratio, places=places)
    formula = f"{num} / {den} = {rounded}x"
    return MathResult(
        metric_name=metric_name,
        value=rounded,
        unit="x",
        formula=formula,
    )