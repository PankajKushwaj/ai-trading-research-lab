import pandas as pd

from src.data.timeframe_manager import (
    compute_previous_period_levels,
    synchronize_higher_timeframe,
    tag_trading_sessions,
)


def test_synchronize_higher_timeframe_has_no_lookahead():
    # M15 bars inside 10:00-11:15 UTC
    ltf = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-03-10 10:00", periods=6, freq="15min", tz="UTC"),
            "open": [1.0] * 6,
            "high": [1.1] * 6,
            "low": [0.9] * 6,
            "close": [1.05] * 6,
            "volume": [10.0] * 6,
        }
    )
    # H1 bars: 09:00 (closes 10:00), 10:00 (closes 11:00)
    htf = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2025-03-10 09:00", "2025-03-10 10:00"], utc=True),
            "open": [1.00, 1.20],
            "high": [1.10, 1.30],
            "low": [0.95, 1.15],
            "close": [1.08, 1.28],
            "volume": [100.0, 200.0],
        }
    )
    merged = synchronize_higher_timeframe(ltf, htf, htf_timeframe="h1")
    # At 10:00, 10:15, 10:30, 10:45 -> must ONLY see the 09:00 H1 bar (close=1.08), NOT 10:00 H1 bar!
    assert merged.loc[0, "h1_close"] == 1.08
    assert merged.loc[3, "h1_close"] == 1.08
    # At 11:00 -> 10:00 H1 bar is now closed and visible (close=1.28)
    assert merged.loc[4, "h1_close"] == 1.28


def test_ny_close_rollover_eliminates_sunday_partial_pdh_artifact():
    # Sunday 2025-01-05 22:00 UTC (17:00 ET -> Monday trading day) vs Monday 10:00 UTC vs Tuesday 10:00 UTC
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2025-01-03 14:00", "2025-01-05 22:00", "2025-01-06 10:00", "2025-01-07 10:00"],
                utc=True,
            ),
            "open": [2640.0, 2650.0, 2655.0, 2660.0],
            "high": [2665.0, 2652.0, 2670.0, 2675.0],
            "low": [2635.0, 2649.0, 2645.0, 2658.0],
            "close": [2651.0, 2651.0, 2662.0, 2672.0],
            "volume": [50.0, 1.0, 40.0, 45.0],
        }
    )
    res = compute_previous_period_levels(df, rollover="ny_close")
    # Both Sunday 22:00 UTC and Monday 10:00 UTC belong to Monday trading day -> PDH = Friday's 2665.0
    assert res.loc[1, "pdh"] == 2665.0
    assert res.loc[2, "pdh"] == 2665.0
    # Tuesday 10:00 UTC sees Monday's combined high 2670.0
    assert res.loc[3, "pdh"] == 2670.0


def test_dst_aware_session_tagging():
    # Winter (Jan): NY 08:00 EST = 13:00 UTC, London 08:00 GMT = 08:00 UTC -> 14:00 UTC is Overlap
    # Summer (Jul): NY 08:00 EDT = 12:00 UTC, London 08:00 BST = 07:00 UTC -> 12:30 UTC is Overlap
    ts = pd.Series(pd.to_datetime(["2025-01-15 14:00", "2025-07-15 12:30", "2025-01-15 03:00"], utc=True))
    tagged = tag_trading_sessions(ts)
    assert tagged.loc[0, "primary_session"] == "London-NY Overlap"
    assert tagged.loc[1, "primary_session"] == "London-NY Overlap"
    assert tagged.loc[2, "primary_session"] == "Tokyo"
