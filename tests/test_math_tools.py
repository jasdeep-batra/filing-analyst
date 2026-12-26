from decimal import Decimal

import pytest

from app.agent.math_tools import (
    compute_bps_change,
    compute_margin_pct,
    compute_pct_change,
    compute_ratio,
    round_decimal,
    to_decimal,
)


def test_to_decimal_parses_formatted_strings_and_rejects_floats() -> None:
    assert to_decimal("35,082.50") == Decimal("35082.50")
    assert to_decimal(100) == Decimal("100")

    with pytest.raises(TypeError, match="binary float"):
        to_decimal(35.08)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="Boolean"):
        to_decimal(True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="finite"):
        to_decimal("NaN")


def test_round_decimal_uses_financial_half_up() -> None:
    # Banker's rounding (ROUND_HALF_EVEN) would round 2.345 to 2.34.
    assert round_decimal(Decimal("2.345"), places=2) == Decimal("2.35")
    assert round_decimal(Decimal("-2.345"), places=2) == Decimal("-2.35")


def test_compute_pct_change_standard_and_turnaround() -> None:
    yoy = compute_pct_change(
        current="35,082",
        prior="18,120",
        metric_name="revenue_yoy_growth",
    )
    assert yoy.value == Decimal("93.61")
    assert yoy.unit == "%"
    assert "35082" in yoy.formula

    turnaround = compute_pct_change(current="50", prior="-100")
    assert turnaround.value == Decimal("150.00")


def test_compute_pct_change_rejects_zero_prior() -> None:
    with pytest.raises(ValueError, match="prior is zero"):
        compute_pct_change(current="100", prior="0")


def test_compute_margin_pct_and_zero_revenue_guard() -> None:
    margin = compute_margin_pct(
        numerator="26,156",
        revenue="35,082",
        metric_name="gross_margin",
    )
    assert margin.value == Decimal("74.56")
    assert margin.unit == "%"

    with pytest.raises(ValueError, match="greater than zero"):
        compute_margin_pct(numerator="10", revenue="0")


def test_compute_bps_change_and_ratio() -> None:
    bps = compute_bps_change(current_pct="74.56", prior_pct="73.95")
    assert bps.value == Decimal("61.00")
    assert bps.unit == "bps"

    ratio = compute_ratio(numerator="8460", denominator="65900")
    assert ratio.value == Decimal("0.13")
    assert ratio.unit == "x"

    with pytest.raises(ValueError, match="denominator is zero"):
        compute_ratio(numerator="10", denominator="0")