from pathlib import Path

from src.data.data_loader import DukascopyFetcher, load_ohlcv_csv


def test_dukascopy_fetcher_resolves_all_priority_instruments_and_intervals(tmp_path: Path):
    fetcher = DukascopyFetcher(
        raw_dir=tmp_path / "raw",
        cache_dir=tmp_path / "cache",
        readonly_dir=tmp_path / "readonly",
    )
    for sym in ("XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD"):
        resolved = fetcher.resolve_instrument(sym)
        assert isinstance(resolved, str) and len(resolved) > 0

    for tf in ("m1", "m5", "m15", "m30", "h1", "h4", "d1"):
        val, unit = fetcher.resolve_interval(tf)
        assert val > 0
        assert unit is not None


def test_dukascopy_fetcher_deduplicates_readonly_and_raw(tmp_path: Path):
    ro = tmp_path / "ro"
    raw = tmp_path / "raw"
    ro.mkdir()
    raw.mkdir()
    existing_file = ro / "XAUUSD_h1_20161019_20261020.csv"
    existing_file.write_text("Date,Open,High,Low,Close,Volume\n", encoding="utf-8")

    fetcher = DukascopyFetcher(raw_dir=raw, cache_dir=tmp_path / "cache", readonly_dir=ro)
    matches = fetcher.existing_dataset_files("XAUUSD", "h1")
    assert matches == [existing_file]


def test_load_ohlcv_csv_supports_timezone_conversion_and_bid_ask(tmp_path: Path):
    csv_path = tmp_path / "custom.csv"
    csv_path.write_text(
        "Date,Time,Open,High,Low,Close,Volume,AskOpen,AskHigh,AskLow,AskClose\n"
        "2025-01-06,09:00:00,1.0300,1.0320,1.0290,1.0310,50,1.0302,1.0322,1.0292,1.0312\n",
        encoding="utf-8",
    )
    df, side = load_ohlcv_csv(csv_path, source_timezone="America/New_York")
    assert side == "BID_ASK"
    assert "ask_close" in df.columns
    # 09:00 EST in Jan = 14:00 UTC
    assert df["timestamp"].iloc[0].hour == 14
