import pytest

from src.core.instrument_specs import InstrumentRegistry


def test_supported_instruments_priority_order():
    reg = InstrumentRegistry()
    symbols = reg.list_symbols()
    assert symbols == [
        "XAUUSD",
        "EURUSD",
        "GBPUSD",
        "USDJPY",
        "USDCHF",
        "USDCAD",
        "AUDUSD",
        "NZDUSD",
    ]


def test_xauusd_pip_point_tick_values():
    reg = InstrumentRegistry()
    xau = reg.get("XAUUSD")
    # 100 oz * 0.1 pip = $10/pip; 100 oz * 0.01 point = $1/point; 100 oz * 0.001 tick = $0.10/tick
    assert xau.pip_value_per_lot() == pytest.approx(10.0)
    assert xau.point_value_per_lot() == pytest.approx(1.0)
    assert xau.tick_value_per_lot() == pytest.approx(0.10)
    # 12.50 price move on 0.25 lots = 12.50 * 100 * 0.25 = $312.50
    assert xau.value_per_price_move(12.50, lots=0.25) == pytest.approx(312.50)


def test_usdjpy_quote_currency_conversion():
    reg = InstrumentRegistry()
    jpy = reg.get("USDJPY")
    # At USDJPY = 150.00, 1 pip (0.01) on 1.00 lot (100,000) = 1,000 JPY / 150 = $6.6667
    assert jpy.pip_value_per_lot(price=150.0) == pytest.approx(1000.0 / 150.0)
    with pytest.raises(ValueError):
        jpy.pip_value_per_lot(price=None)


def test_account_currency_conversion():
    reg = InstrumentRegistry()
    eur = reg.get("EURUSD")
    # EURUSD pip = $10 USD; if account is EUR and EURUSD = 1.25 -> $10 / 1.25 = €8.00
    assert eur.pip_value_per_lot(account_currency="EUR", fx_rates={"EURUSD": 1.25}) == pytest.approx(8.0)


def test_broker_profile_overrides():
    reg = InstrumentRegistry()
    raw = reg.get("EURUSD", broker_profile="Raw Spread ECN")
    std = reg.get("EURUSD", broker_profile="Standard No-Commission")
    assert raw.default_spread_pips < std.default_spread_pips
    assert std.default_commission_per_lot == 0.0


def test_rejects_non_forex_gold_symbols():
    reg = InstrumentRegistry()
    with pytest.raises(KeyError):
        reg.get("BTCUSD")
