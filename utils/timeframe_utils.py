from __future__ import annotations

import re
from typing import Iterable

import pandas as pd

from utils.env_utils import CANDLE_INTERVAL, CANDLE_COUNT


def tf_to_minutes(tf: str) -> int:
    """
    Converts timeframe strings like '5m','15m','1h','4h','8h','12h','1d' to minutes.
    """
    m = re.fullmatch(r"(\d+)([mhd])", tf.strip().lower())
    if not m:
        raise ValueError(f"Invalid timeframe: {tf}")
    n = int(m.group(1))
    unit = m.group(2)
    if unit == "m":
        return n
    if unit == "h":
        return n * 60
    if unit == "d":
        return n * 1440
    raise ValueError(f"Invalid timeframe unit in: {tf}")


def nearest_supported_timeframe(requested: str, supported: Iterable[str]) -> str:
    """
    Picks the nearest supported timeframe <= requested.
    If none is <= requested, returns the smallest supported timeframe.
    """
    req = tf_to_minutes(requested)
    sup = sorted([(s, tf_to_minutes(s)) for s in supported], key=lambda x: x[1])

    if not sup:
        raise ValueError("supported timeframes list is empty")

    candidates = [s for s, mins in sup if mins <= req]
    return candidates[-1] if candidates else sup[0][0]



def align_series_daily_and_clip(
    df: pd.DataFrame,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    value_col: str = "value",
    method: str = "ffill",
) -> pd.Series:
    """
    Converts df(timestamp, value_col) into a daily Series and clips to [start, end] (UTC).
    Suitable for FRED-like macro series (daily/weekly irregularities).

    method:
      - "ffill": forward-fill after daily resample
      - "asfreq": keep NaNs for missing days
    """
    if df is None or df.empty:
        return pd.Series(dtype="float64")

    tmp = df.copy()

    if "timestamp" not in tmp.columns:
        raise ValueError("align_series_daily_and_clip: df must contain a 'timestamp' column")

    tmp["timestamp"] = pd.to_datetime(tmp["timestamp"], utc=True, errors="coerce")
    tmp = tmp.dropna(subset=["timestamp"])

    if value_col not in tmp.columns:
        raise ValueError(f"align_series_daily_and_clip: df must contain '{value_col}' column")

    s = tmp.set_index("timestamp").sort_index()[value_col]

    # Ensure numeric
    s = pd.to_numeric(s, errors="coerce").dropna()

    # Daily grid
    if method == "ffill":
        s = s.resample("D").ffill()
    elif method == "asfreq":
        s = s.resample("D").asfreq()
    else:
        raise ValueError("align_series_daily_and_clip: method must be 'ffill' or 'asfreq'")

    # Clip window
    start = pd.Timestamp(start).tz_convert("UTC") if pd.Timestamp(start).tzinfo else pd.Timestamp(start).tz_localize("UTC")
    end = pd.Timestamp(end).tz_convert("UTC") if pd.Timestamp(end).tzinfo else pd.Timestamp(end).tz_localize("UTC")

    return s.loc[(s.index >= start) & (s.index <= end)]


def get_analysis_window_from_btc(
    btc_df: pd.DataFrame,
    *,
    buffer_days: int = 0,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """
    Derives (start,end) window in UTC from btc_df['timestamp'].
    buffer_days extends start backwards to support shifts/rolling calcs.
    """
    if btc_df is None or btc_df.empty:
        raise ValueError("get_analysis_window_from_btc: btc_df is empty")

    ts = pd.to_datetime(btc_df["timestamp"], utc=True, errors="coerce").dropna()
    if ts.empty:
        raise ValueError("get_analysis_window_from_btc: btc_df['timestamp'] invalid/empty")

    start = ts.iloc[0] - pd.Timedelta(days=int(buffer_days))
    end = ts.iloc[-1]
    return pd.Timestamp(start), pd.Timestamp(end)

