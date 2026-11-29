import pandas as pd
import pytest

from src.core.calculators.advanced_calcs import (
    monte_carlo_simulator,
    portfolio_correlation_matrix_calc,
    position_sizing_comparison,
    risk_of_ruin_simulation,
)
from src.core.calculators.market_calcs import (
    atr_stop_loss_calc,
    commission_calc,
    currency_conversion_calc,
    forex_pip_calc,
    leverage_calc,
    margin_calc,
    session_time_converter_calc,
    spread_cost_calc,
    swap_calc,
    trading_cost_calc,
    volatility_calc,
    xauusd_point_tick_calc,
)
from src.core.calculators.performance_calcs import (
    average_rr_calc,
    cagr_and_equity_growth_calc,
    max_consecutive_wins_losses_calc,
    profit_factor_calc,
    recovery_factor_calc,
    required_win_rate_calc,
    sharpe_sortino_calc,
    trade_expectancy_calc,
    win_rate_calc,
)
from src.core.calculators.prop_firm_calcs import (
    consistency_rule_calc,
    daily_drawdown_calc,
    max_prop_lot_size_calc,
    overall_drawdown_calc,
    payout_and_split_calc,
    profit_target_and_progress_calc,
    remaining_loss_allowance_calc,
)
from src.core.calculators.risk_calcs import (
    compounding_calc,
    consecutive_loss_calc,
    correlation_adjusted_exposure_calc,
    daily_loss_calc,
    max_drawdown_calc,
    max_open_exposure_calc,
    monetary_risk_calc,
    optimal_risk_comparison_calc,
    recovery_after_drawdown_calc,
    risk_of_ruin_calc,
    risk_percentage_calc,
)
from src.core.calculators.trade_planning import (
    average_entry_price_calc,
    breakeven_calc,
    partial_profit_calc,
    pip_distance_calc,
    pip_value_calc,
    position_size_calc,
    profit_loss_calc,
    risk_to_reward_calc,
    stop_loss_calc,
    take_profit_calc,
    trailing_stop_calc,
)
from src.core.instrument_specs import InstrumentRegistry


def test_trade_planning_calculators():
    reg = InstrumentRegistry()
    xau = reg.get("XAUUSD")
    eur = reg.get("EURUSD")

    assert risk_to_reward_calc(xau, "long", 2650.0, 2645.0, 2665.0).primary_value == pytest.approx(3.0)
    assert position_size_calc(xau, 10000.0, 2650.0, 2645.0, "percent", 1.0).primary_value == pytest.approx(0.20)
    assert pip_value_calc(eur, lots=0.5).primary_value == pytest.approx(5.0)
    assert pip_distance_calc(xau, 2650.0, 2655.0).primary_value == pytest.approx(50.0)
    assert profit_loss_calc(xau, "long", 2650.0, 2660.0, 0.20, commission=1.2).primary_value == pytest.approx(198.80)
    # 0.20 lots XAUUSD -> $2/pip -> $100 risk = 50 pips ($5.00) -> SL = 2645.00
    assert stop_loss_calc(xau, "long", 2650.0, 0.20, 100.0).primary_value == pytest.approx(2645.0)
    assert take_profit_calc(xau, "long", 2650.0, 0.20, 300.0).primary_value == pytest.approx(2665.0)
    # 1.00 lot EURUSD, comm $7 ($0.7 pips) + spread 0.3 pips = 1.0 pip -> 1.10010
    assert breakeven_calc(eur, "long", 1.10000, 1.0, commission_per_lot=7.0, spread_pips=0.3).primary_value == pytest.approx(1.10010)
    assert trailing_stop_calc(eur, "long", 1.1000, 1.1050, 20.0, 1.0980).primary_value == pytest.approx(1.1030)
    assert partial_profit_calc(xau, "long", 2600.0, 2590.0, 1.0, 50.0, 2610.0, 2630.0, 0.0).primary_value == pytest.approx(2000.0)
    assert average_entry_price_calc(xau, [(2600.0, 0.5), (2610.0, 0.5)]).primary_value == pytest.approx(2605.0)


def test_risk_management_calculators():
    reg = InstrumentRegistry()
    assert risk_percentage_calc(10000.0, 150.0).primary_value == pytest.approx(1.5)
    assert monetary_risk_calc(10000.0, 1.5).primary_value == pytest.approx(150.0)
    assert daily_loss_calc(10000.0, 5.0, -100.0, -50.0).primary_value == pytest.approx(350.0)
    assert max_drawdown_calc([10000, 11000, 9900, 10500]).primary_value == pytest.approx(10.0)
    assert recovery_after_drawdown_calc(50.0).primary_value == pytest.approx(100.0)

    cl = consecutive_loss_calc(10000.0, 1.0, 5, win_rate_pct=50.0, sample_trades=50)
    assert cl.details["remaining_equity"] == pytest.approx(10000.0 * (0.99 ** 5), rel=1e-3)
    assert 0.0 < cl.details["streak_probability_pct"] < 100.0

    ror = risk_of_ruin_calc(win_rate_pct=50.0, avg_rr=2.0, risk_pct_per_trade=1.0, ruin_drawdown_pct=50.0)
    assert ror.primary_value < 1.0
    assert compounding_calc(10000.0, 10.0, 2).primary_value == pytest.approx(12100.0)

    specs = {"EURUSD": reg.get("EURUSD"), "GBPUSD": reg.get("GBPUSD")}
    exp = max_open_exposure_calc(
        10000.0,
        [
            {"symbol": "EURUSD", "lots": 1.0, "entry_price": 1.1000, "stop_loss": 1.0980},
            {"symbol": "GBPUSD", "lots": 1.0, "entry_price": 1.2500, "stop_loss": 1.2480},
        ],
        specs,
    )
    assert exp.details["open_risk_usd"] == pytest.approx(400.0)
    # Perfectly correlated two $100 positions -> sqrt(100^2 + 100^2 + 2*100*100*1) = $200
    assert correlation_adjusted_exposure_calc([100.0, 100.0], [[1.0, 1.0], [1.0, 1.0]], 10000.0).primary_value == pytest.approx(200.0)
    # Uncorrelated -> sqrt(2) * 100 = $141.42
    assert correlation_adjusted_exposure_calc([100.0, 100.0], [[1.0, 0.0], [0.0, 1.0]], 10000.0).primary_value == pytest.approx(141.42, abs=0.02)
    # Kelly: W=0.5, RR=2 -> Full Kelly = 0.5 - 0.5/2 = 25%, Half Kelly = 12.5%
    assert optimal_risk_comparison_calc(50.0, 2.0).primary_value == pytest.approx(12.5)


def test_prop_firm_and_performance_calculators():
    reg = InstrumentRegistry()
    eur = reg.get("EURUSD")

    d = daily_drawdown_calc(100000.0, 100000.0, 5.0, 98000.0)
    assert d.primary_value == pytest.approx(3000.0)
    ov_stat = overall_drawdown_calc(100000.0, 10.0, 98000.0, peak_equity=104000.0, trailing=False)
    ov_trail = overall_drawdown_calc(100000.0, 10.0, 98000.0, peak_equity=104000.0, trailing=True)
    assert ov_stat.primary_value == pytest.approx(8000.0)
    assert ov_trail.primary_value == pytest.approx(4000.0)
    assert remaining_loss_allowance_calc(3000.0, 4000.0).primary_value == pytest.approx(3000.0)
    assert profit_target_and_progress_calc(100000.0, 8.0, 104000.0, 10).primary_value == pytest.approx(50.0)
    assert consistency_rule_calc([1000.0, 1000.0, 2000.0], max_single_day_share_pct=40.0).details["compliant"] is False
    assert payout_and_split_calc(10000.0, profit_split_pct=80.0).primary_value == pytest.approx(8000.0)
    assert max_prop_lot_size_calc(eur, 3000.0, 20.0, 100000.0, 1.1000, prop_leverage=30).primary_value > 0

    assert win_rate_calc(45, 100).primary_value == pytest.approx(45.0)
    assert average_rr_calc(200.0, 100.0).primary_value == pytest.approx(2.0)
    assert trade_expectancy_calc(50.0, 200.0, 100.0).primary_value == pytest.approx(50.0)
    assert profit_factor_calc(5000.0, 2500.0).primary_value == pytest.approx(2.0)
    assert required_win_rate_calc(3.0).primary_value == pytest.approx(25.0)
    assert sharpe_sortino_calc([1.0, 2.0, -0.5, 1.5]).details["sharpe_ratio"] > 0
    assert recovery_factor_calc(3000.0, 1000.0).primary_value == pytest.approx(3.0)
    assert max_consecutive_wins_losses_calc([10, 20, -5, -5, -5, 10]).details["max_consecutive_losses"] == 3
    assert cagr_and_equity_growth_calc(10000.0, 12100.0, 2.0).primary_value == pytest.approx(10.0)


def test_market_and_advanced_calculators():
    reg = InstrumentRegistry()
    xau = reg.get("XAUUSD")
    eur = reg.get("EURUSD")
    rates = {"EURUSD": 1.10, "USDJPY": 150.0}

    assert forex_pip_calc(eur, 1.1000, 1.1010, lots=1.0).details["monetary_value"] == pytest.approx(100.0)
    assert xauusd_point_tick_calc(xau, 1.0, lots=1.0).primary_value == pytest.approx(100.0)
    assert spread_cost_calc(eur, 1.0, 1.0).primary_value == pytest.approx(10.0)
    assert commission_calc(7.0, 2.0).primary_value == pytest.approx(14.0)
    assert swap_calc(eur, 1.0, -5.0, 2, triple_swap_wednesday=False).primary_value == pytest.approx(-10.0)
    assert margin_calc(eur, 1.0, 1.10, 100).primary_value == pytest.approx(1100.0)
    assert leverage_calc(10000.0, 100000.0).primary_value == pytest.approx(10.0)
    # 110 USD -> EUR at EURUSD=1.10 = 100 EUR
    assert currency_conversion_calc(110.0, "USD", "EUR", rates).primary_value == pytest.approx(100.0)
    assert atr_stop_loss_calc(xau, "long", 2650.0, 10.0, 1.5).primary_value == pytest.approx(2635.0)
    assert volatility_calc(xau, [2600.0, 2620.0, 2610.0, 2630.0]).primary_value > 0
    # Winter EST 13:30 UTC -> 08:30 EST in NY
    assert "08:30 EST" in session_time_converter_calc("2025-01-15T13:30:00", "UTC").primary_value
    assert trading_cost_calc(eur, 1.0, 0.5, 7.0, 0.2).primary_value == pytest.approx(14.0)

    mc = monte_carlo_simulator([-1.0, 2.0, -1.0, 3.0], 10000.0, 1.0, n_trades=50, n_simulations=200, seed=7)
    assert mc.details["median_final"] > 0
    ror_sim = risk_of_ruin_simulation(50.0, 2.0, 1.0, 10.0, 10.0, n_simulations=200, seed=7)
    assert 0.0 <= ror_sim.primary_value <= 100.0
    ps = position_sizing_comparison([-1.0, 2.0, 2.0, -1.0], 10000.0, 1.0, 100.0, 50.0, 2.0)
    assert len(ps.details["comparison"]) == 3

    df_ret = pd.DataFrame({"XAUUSD": [0.01, -0.005, 0.02, -0.01], "EURUSD": [0.005, -0.002, 0.01, -0.004]})
    corr = portfolio_correlation_matrix_calc(df_ret)
    assert corr.details["dataframe"].loc["XAUUSD", "EURUSD"] > 0.9
