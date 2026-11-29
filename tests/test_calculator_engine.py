import pytest

from src.core.calculator_engine import (
    calculate_commission,
    calculate_pnl,
    calculate_position_size,
    calculate_spread_cost,
)
from src.core.instrument_specs import InstrumentRegistry


def test_xauusd_manual_position_sizing_and_pnl():
    reg = InstrumentRegistry()
    xau = reg.get("XAUUSD")

    # Manual check:
    # Account = $10,000, risk = 1% ($100), Entry = 2650.00, SL = 2645.00 -> Stop = $5.00 (50 pips).
    # 1.00 lot (100 oz) * $5.00 = $500 risk per lot -> $100 / $500 = 0.20 lots.
    sizing = calculate_position_size(
        spec=xau,
        account_equity=10_000.0,
        entry_price=2650.0,
        stop_loss=2645.0,
        risk_mode="percent",
        risk_value=1.0,
    )
    assert sizing.lots == pytest.approx(0.20)
    assert sizing.actual_risk_amount == pytest.approx(100.0)
    assert sizing.stop_distance_pips == pytest.approx(50.0)

    # TP = 2665.00 (+$15.00 -> +150 pips = 3R).
    # Gross = 15.00 * 100 * 0.20 = $300.00.
    # Commission $6/lot * 0.20 = $1.20 -> Net = $298.80, R = 2.988.
    comm = calculate_commission(6.0, sizing.lots)
    pnl = calculate_pnl(
        spec=xau,
        direction="long",
        entry_price=2650.0,
        exit_price=2665.0,
        lots=sizing.lots,
        commission=comm,
        initial_risk=sizing.actual_risk_amount,
    )
    assert pnl.gross_pnl == pytest.approx(300.0)
    assert pnl.commission == pytest.approx(1.20)
    assert pnl.net_pnl == pytest.approx(298.80)
    assert pnl.pips == pytest.approx(150.0)
    assert pnl.r_multiple == pytest.approx(2.988)


def test_usdjpy_manual_spot_fx_sizing_and_pnl():
    reg = InstrumentRegistry()
    jpy = reg.get("USDJPY")

    # Account = $10,000, risk = $100, Entry = 150.000, SL = 149.500 (50 pips = 0.50 JPY).
    # 1.00 lot = 100,000 USD -> 0.50 JPY move = 50,000 JPY / 150.00 = $333.3333 per lot.
    # $100 / $333.3333 = 0.30 lots exact.
    sizing = calculate_position_size(
        spec=jpy,
        account_equity=10_000.0,
        entry_price=150.0,
        stop_loss=149.5,
        risk_mode="fixed_usd",
        risk_value=100.0,
    )
    assert sizing.lots == pytest.approx(0.30)
    assert sizing.actual_risk_amount == pytest.approx(100.0)

    # Exit at 151.000 (+1.00 JPY = +100 pips) on 0.30 lots -> +30,000 JPY / 151.00 = $198.675497
    pnl = calculate_pnl(
        spec=jpy,
        direction="long",
        entry_price=150.0,
        exit_price=151.0,
        lots=0.30,
        commission=0.0,
    )
    assert pnl.gross_pnl == pytest.approx(30_000.0 / 151.0)
    assert calculate_spread_cost(jpy, 0.5, 1.0, price=150.0) == pytest.approx(500.0 / 150.0)
