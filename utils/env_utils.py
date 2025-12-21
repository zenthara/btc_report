# utils/env_utils.py
import os
from datetime import datetime


# globaler Timestamp für einen gesamten Programmlauf
RUN_TIMESTAMP = datetime.now().strftime("%Y_%m_%d_%H%M")
# RUN_TIMESTAMP="2025_12_15_1910"

FRED_API_KEY = os.getenv("FRED_API_KEY")
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_TEMPERATURE_RAW = os.getenv("OPENAI_TEMPERATURE", "0.3")
OPENAI_TIMEOUT_RAW = os.getenv("OPENAI_TIMEOUT_SECONDS", "30")
OPENAI_REASONING_EFFORT= os.getenv("OPENAI_REASONING_EFFORT", "high")

# robust parsen
try:
    OPENAI_TEMPERATURE = float(OPENAI_TEMPERATURE_RAW)
except ValueError:
    OPENAI_TEMPERATURE = 0.3

try:
    OPENAI_TIMEOUT_SECONDS = float(OPENAI_TIMEOUT_RAW)
except ValueError:
    OPENAI_TIMEOUT_SECONDS = 15.0

CANDLE_INTERVAL = os.getenv("CANDLE_INTERVAL", "1d")  # Default 1 Tag
CANDLE_COUNT = int(os.getenv("CANDLE_COUNT", 100))  # Default 100 Kerzen
SYMBOL = os.getenv("SYMBOL", "BTC/USDT")
FNG_DAYS = int(os.getenv("FNG_DAYS", 365))

LIQ_TF = os.getenv("LIQ_TF", "2h")
LIQ_LOOKBACK_DAYS = int(os.getenv("LIQ_LOOKBACK_DAYS", 7))

# TAAPI.io (optional Chart-Pattern-/S&R-Service)
ENABLE_TAAPI = os.getenv("ENABLE_TAAPI", "0")
# TAAPI nennt den Key selbst "secret"; wir akzeptieren beide Env-Namen.
TAAPI_API_KEY = os.getenv("TAAPI_API_KEY") or os.getenv("TAAPI_SECRET")
TAAPI_BASE_URL = os.getenv("TAAPI_BASE_URL", "https://api.taapi.io")
TAAPI_EXCHANGE = os.getenv("TAAPI_EXCHANGE", "binance")
TAAPI_PATTERN_ENDPOINT = os.getenv("TAAPI_PATTERN_ENDPOINT")
TAAPI_SUPPORT_RESISTANCE_ENDPOINT = os.getenv("TAAPI_SUPPORT_RESISTANCE_ENDPOINT")
# Comma-separated list of TAAPI pattern endpoints (e.g., "breakaway,engulfing,...")
TAAPI_PATTERNS = os.getenv(
    "TAAPI_PATTERNS",
    "breakaway,engulfing,hammer,shootingstar,doji",
)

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
