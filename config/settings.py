from __future__ import annotations

from pathlib import Path

APP_NAME = "AI Trading Research Lab"
APP_VERSION = "1.0.0"

# Application root (all new artifacts live here)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Read-only external sources (NEVER modify, delete, or overwrite)
READONLY_XAUUSD_DATA_DIR = Path(r"D:\desktop\BACKTESTING\duka\data")
READONLY_LEGACY_PROJECT_DIR = Path(r"D:\desktop\GoldBacktest")

# Application data directories inside E:\trade back
DATA_STORE_DIR = PROJECT_ROOT / "data_store"
RAW_DUKA_DATA_DIR = DATA_STORE_DIR / "raw" / "dukascopy"
RAW_DUKA_CACHE_DIR = DATA_STORE_DIR / "raw" / "cache"
CLEANED_DATA_DIR = DATA_STORE_DIR / "cleaned"
DB_PATH = DATA_STORE_DIR / "research.db"

CONFIG_DIR = PROJECT_ROOT / "config"
INSTRUMENTS_CONFIG_PATH = CONFIG_DIR / "instruments.json"
STRATEGIES_DIR = PROJECT_ROOT / "strategies"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

SUPPORTED_INSTRUMENTS: tuple[str, ...] = (
    "XAUUSD",
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "USDCHF",
    "USDCAD",
    "AUDUSD",
    "NZDUSD",
)

SUPPORTED_TIMEFRAMES: tuple[str, ...] = (
    "m1",
    "m5",
    "m15",
    "m30",
    "h1",
    "h4",
    "d1",
)

TIMEFRAME_MINUTES: dict[str, int] = {
    "m1": 1,
    "m5": 5,
    "m15": 15,
    "m30": 30,
    "h1": 60,
    "h4": 240,
    "d1": 1440,
}

# Official mandatory brand colors
THEME: dict[str, str] = {
    "primary_fuchsia": "#D8125B",
    "dark_grey": "#2C2E39",
    "secondary_grey": "#454753",
    "white": "#FFFFFF",
    "profit_green": "#16A34A",
    "loss_red": "#EF4444",
    "muted_text": "#B8BAC6",
    "border_grey": "#565866",
}

DEFAULT_ACCOUNT_CURRENCY = "USD"
DEFAULT_EXECUTION_ASSUMPTIONS: dict[str, object] = {
    "price_side": "BID",
    "bid_only_disclosure": (
        "Dukascopy CSV feeds contain BID-side OHLC only. Ask prices are modeled "
        "using configurable spread assumptions (Ask = Bid + Spread)."
    ),
    "ambiguous_bar_assumption": "conservative_sl_first_unless_ltf_available",
    "default_slippage_points": 0.0,
}


def ensure_app_directories() -> None:
    """Create required application directories inside PROJECT_ROOT only."""
    for path in (
        DATA_STORE_DIR,
        RAW_DUKA_DATA_DIR,
        RAW_DUKA_CACHE_DIR,
        CLEANED_DATA_DIR,
        STRATEGIES_DIR,
        REPORTS_DIR,
        LOGS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
