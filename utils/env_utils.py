# utils/env_utils.py
import os
from datetime import datetime


def _env_bool(name: str, default: str = "0") -> bool:
    """Environment helper for 0/1 toggles."""

    return (os.getenv(name, default) or default) == "1"


# globaler Timestamp für einen gesamten Programmlauf
RUN_TIMESTAMP = datetime.now().strftime("%Y_%m_%d_%H%M")
# RUN_TIMESTAMP="2025_12_15_1910"

FRED_API_KEY = os.getenv("FRED_API_KEY")
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.2")
OPENAI_TEMPERATURE_RAW = os.getenv("OPENAI_TEMPERATURE", "0.2")
OPENAI_TIMEOUT_RAW = os.getenv("OPENAI_TIMEOUT_SECONDS", "120")
OPENAI_REASONING_EFFORT = os.getenv("OPENAI_REASONING_EFFORT", "high")

# Finnhub / FRED feature toggles & options
ENABLE_FINNHUB = _env_bool("ENABLE_FINNHUB", "1")
ENABLE_FRED = _env_bool("ENABLE_FRED", "1")
FINNHUB_NEWS_LIMIT = int(os.getenv("FINNHUB_NEWS_LIMIT", "10"))
FINNHUB_CAL_DAYS_RAW = os.getenv("FINNHUB_CAL_DAYS", "7")
ENABLE_FINNHUB_FX = _env_bool("ENABLE_FINNHUB_FX", "0")
FINNHUB_PATTERN_SYMBOL = os.getenv("FINNHUB_PATTERN_SYMBOL", "BINANCE:BTCUSDT")
FINNHUB_PATTERN_RESOLUTION = os.getenv("FINNHUB_PATTERN_RESOLUTION")
FINNHUB_PATTERN_RESOLUTIONS_RAW = os.getenv("FINNHUB_PATTERN_RESOLUTIONS")

# Markt / Candles
CANDLE_INTERVAL = os.getenv("CANDLE_INTERVAL", "1d")  # Default 1 Tag
CANDLE_COUNT = int(os.getenv("CANDLE_COUNT", 100))  # Default 100 Kerzen
CCXT_EXCHANGE = os.getenv("CCXT_EXCHANGE", "binance")
SYMBOL = os.getenv("SYMBOL", "BTC/USDT")
SYMBOL_FUTURES_CCXT = os.getenv("SYMBOL_FUTURES_CCXT", "BTC/USDT:USDT")
FNG_DAYS = int(os.getenv("FNG_DAYS", 100))
REPORT_DIR = os.getenv("REPORT_DIR", "reports")

LIQ_TF = os.getenv("LIQ_TF", "4h")
LIQ_LOOKBACK_DAYS = int(os.getenv("LIQ_LOOKBACK_DAYS", 21))

# AI behaviour toggles
MACRO_AI_INCLUDE_SERIES = _env_bool("MACRO_AI_INCLUDE_SERIES", "0")
FNG_INTERPRETATION_MODEL = os.getenv("FNG_INTERPRETATION_MODEL")

# robust parsen
try:
    OPENAI_TEMPERATURE = float(OPENAI_TEMPERATURE_RAW)
except ValueError:
    OPENAI_TEMPERATURE = 0.2

try:
    OPENAI_TIMEOUT_SECONDS = float(OPENAI_TIMEOUT_RAW)
except ValueError:
    OPENAI_TIMEOUT_SECONDS = 120.0

try:
    FINNHUB_CAL_DAYS = int(FINNHUB_CAL_DAYS_RAW)
except ValueError:
    FINNHUB_CAL_DAYS = 7

# -------------------------------------------------
# Timeframe → Minuten (global, konsistent)
# -------------------------------------------------
TF_TO_MINUTES = {
    "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "2h": 120, "4h": 240,
    "6h": 360, "12h": 720,
    "1d": 1440,
}


def tf_to_minutes(tf: str) -> int:
    tf = tf.strip()
    if tf not in TF_TO_MINUTES:
        raise ValueError(f"Unsupported timeframe: {tf}")
    return TF_TO_MINUTES[tf]


def bars_from_days(days: int, timeframe: str) -> int:
    minutes = tf_to_minutes(timeframe)
    return int((days * 1440) / minutes)
