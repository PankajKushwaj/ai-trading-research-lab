import pandas as pd
import pytest

from src.data.data_validator import clean_ohlcv, validate_ohlcv


def _make_sample_h1():
    ts = pd.date_range("2025-01-06 00:00:00", periods=5, freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": [2600.0, 2601.0, 2602.0, 2603.0, 2604.0],
            "high": [2605.0, 2606.0, 2607.0, 2608.0, 2609.0],
            "low": [2598.0, 2599.0, 2600.0, 2601.0, 2602.0],
            "close": [2601.0, 2602.0, 2603.0, 2604.0, 2605.0],
            "volume": [10.0, 12.0, 11.0, 15.0, 9.0],
        }
    )


def test_validator_clean_dataset():
    df = _make_sample_h1()
    report = validate_ohlcv(df, symbol="XAUUSD", timeframe="h1", price_side="BID")
    assert report.quality_status == "CLEAN"
    assert report.invalid_rows == 0
    assert report.duplicate_timestamps == 0
    assert report.invalid_ohlc_rows == 0
    assert any("BID" in w for w in report.warnings)


def test_validator_detects_duplicates_out_of_order_and_bad_ohlc():
    df = _make_sample_h1()
    # Corrupt bar 1 (high < low), duplicate timestamp at bar 2, out-of-order at bar 4
    df.loc[1, "high"] = 2590.0
    df.loc[2, "timestamp"] = df.loc[1, "timestamp"]
    df.loc[4, "timestamp"] = pd.Timestamp("2025-01-05 23:00:00", tz="UTC")

    report = validate_ohlcv(df, symbol="XAUUSD", timeframe="h1")
    assert report.quality_status == "ISSUES"
    assert report.invalid_ohlc_rows == 1
    assert report.duplicate_timestamps == 1
    assert report.out_of_order_rows == 1

    cleaned = clean_ohlcv(df)
    # Corrupt bar 1 is dropped first, leaving 4 valid unique-timestamp rows sorted ascending
    assert len(cleaned) == 4
    assert cleaned["timestamp"].is_monotonic_increasing

    # Verify duplicate removal when both rows have valid OHLC
    df_dup = _make_sample_h1()
    df_dup.loc[2, "timestamp"] = df_dup.loc[1, "timestamp"]
    assert len(clean_ohlcv(df_dup)) == 4


def test_validator_never_fabricates_missing_candles():
    df = _make_sample_h1().drop(index=2).reset_index(drop=True)  # 2h mid-week gap
    report = validate_ohlcv(df, symbol="EURUSD", timeframe="h1")
    assert report.unexpected_gaps == 1
    assert report.quality_status == "WARNING"
    cleaned = clean_ohlcv(df)
    assert len(cleaned) == 4  # Still 4 rows, no synthetic candle inserted
