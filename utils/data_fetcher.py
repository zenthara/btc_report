import json
import os
import time
from datetime import datetime, timezone
import math
from typing import Optional
import ccxt
import pandas as pd
import requests

from utils.env_utils import (
    SYMBOL,
    CANDLE_INTERVAL,
    CANDLE_COUNT,
    FNG_DAYS,
    ENABLE_TAAPI,
    TAAPI_API_KEY,
    TAAPI_BASE_URL,
    TAAPI_EXCHANGE,
    TAAPI_PATTERN_ENDPOINT,
    TAAPI_SUPPORT_RESISTANCE_ENDPOINT,
    TAAPI_PATTERNS,
)
from utils.timeframe_utils import tf_to_minutes

FINNHUB_BASE = "https://finnhub.io/api/v1"
FINNHUB_TOKEN_ENV = "FINNHUB_API_KEY"
FRED_BASE = "https://api.stlouisfed.org/fred"
FRED_API_KEY_ENV = "FRED_API_KEY"
FNG_API_URL = "https://api.alternative.me/fng/"


# -----------------------------
# TAAPI.io helper
# -----------------------------
_TAAPI_RATE_LIMIT_SECONDS = 15
_last_taapi_call_monotonic: float | None = None


def _mask_taapi_secret(text: str | None) -> str | None:
    if not text:
        return text
    if not TAAPI_API_KEY:
        return text
    if TAAPI_API_KEY in text:
        masked = (TAAPI_API_KEY[:6] + "…") if len(TAAPI_API_KEY) > 6 else "***"
        return text.replace(TAAPI_API_KEY, masked)
    return text


def _enforce_taapi_rate_limit() -> float:
    """Ensure we do not exceed 1 TAAPI request per 15 seconds."""

    global _last_taapi_call_monotonic

    waited = 0.0
    now = time.monotonic()

    if _last_taapi_call_monotonic is not None:
        elapsed = now - _last_taapi_call_monotonic
        remaining = _TAAPI_RATE_LIMIT_SECONDS - elapsed
        if remaining > 0:
            time.sleep(remaining)
            waited = remaining
            now = time.monotonic()

    _last_taapi_call_monotonic = now
    return waited


def fetch_taapi_bulk(
    indicators: list[dict],
    *,
    symbol: str | None = None,
    interval: str | None = None,
    exchange: str | None = None,
):
    """
    Sendet einen einzelnen Bulk-Request an TAAPI.io (1 Request pro 15 Sekunden,
    bis zu 20 Berechnungen). Der Request folgt der Dokumentation und übergibt
    die "construct"-Liste als JSON-String im GET-Query.
    """

    if not TAAPI_API_KEY:
        raise ValueError("TAAPI_API_KEY (oder TAAPI_SECRET) fehlt; Env setzen, um TAAPI.io zu nutzen")

    if not indicators:
        raise ValueError("Es muss mindestens ein Indicator für den Bulk-Call angegeben werden")

    default_exchange = exchange or TAAPI_EXCHANGE
    default_symbol = symbol or SYMBOL
    default_interval = interval or CANDLE_INTERVAL

    indicator_entries: list[dict] = []
    for item in indicators:
        if "indicator" not in item:
            raise ValueError("Jedes Bulk-Konstrukt benötigt einen 'indicator'-Schlüssel")

        entry = {
            "indicator": item["indicator"],
            "id": item.get("id") or item.get("indicator"),
        }
        params = item.get("params") or item.get("parameters")
        if isinstance(params, dict):
            entry.update(params)
        indicator_entries.append(entry)

    construct_payload = [
        {
            "exchange": default_exchange,
            "symbol": default_symbol,
            "interval": default_interval,
            "indicators": indicator_entries,
        }
    ]

    url = f"{TAAPI_BASE_URL.rstrip('/')}/bulk"
    waited_seconds = _enforce_taapi_rate_limit()

    masked_secret = (TAAPI_API_KEY[:6] + "…") if len(TAAPI_API_KEY) > 6 else TAAPI_API_KEY
    construct_json = json.dumps(construct_payload)
    print(
        "[TAAPI] Bulk-Request vorbereiten:",
        f"URL={url}",
        f"secret={masked_secret}",
        f"exchange={default_exchange}",
        f"symbol={default_symbol}",
        f"interval={default_interval}",
        f"indicators={[entry.get('indicator') for entry in indicator_entries]}",
        f"construct={construct_json}",
        f"warte={waited_seconds:.2f}s",
    )

    response = requests.post(
        url,
        json={"secret": TAAPI_API_KEY, "construct": construct_payload},
        timeout=30,
    )
    print(
        "[TAAPI] Antwort erhalten:",
        f"Status={response.status_code}",
        f"Methode={response.request.method}",
        f"URL={_mask_taapi_secret(response.url)}",
    )
    print("[TAAPI] Response-Body (gekürzt):", response.text[:500])
    response.raise_for_status()

    payload = response.json()
    meta = {
        "_meta": {
            "endpoint": "bulk",
            "http_method": response.request.method,
            "request_url": response.url,
            "request_url_masked": _mask_taapi_secret(response.url),
            "response_status": response.status_code,
            "response_text_preview": response.text[:500],
            "rate_limit_wait_seconds": waited_seconds,
            "requested_indicators": [entry.get("indicator") for entry in indicator_entries],
            "symbol": default_symbol,
            "interval": default_interval,
            "exchange": default_exchange,
        }
    }

    if isinstance(payload, dict):
        payload.update(meta)
        payload.setdefault("data", payload.get("value"))
        return payload
    return {"data": payload, **meta}


def _parse_taapi_patterns_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [p.strip() for p in raw.split(",") if p.strip()]


def fetch_taapi_pattern_recognition(
    *, symbol: str | None = None, interval: str | None = None
):
    """
    Holt mehrere Pattern-Erkennungen in **einem** Bulk-Request (max. 20 Berechnungen)
    und reduziert so die Anzahl der API-Calls auf 1 pro 15 Sekunden.
    """

    patterns_from_env = _parse_taapi_patterns_list(TAAPI_PATTERNS)
    patterns: list[str] = patterns_from_env or ["breakaway"]

    # Allow a single endpoint override to replace the first pattern
    if TAAPI_PATTERN_ENDPOINT:
        patterns = [TAAPI_PATTERN_ENDPOINT]

    constructs = [{"indicator": slug, "id": slug} for slug in patterns]

    response = fetch_taapi_bulk(
        constructs,
        symbol=symbol,
        interval=interval,
    )

    data_list = response.get("data") if isinstance(response, dict) else None
    pattern_payloads: list[dict] = []

    if isinstance(data_list, list):
        for entry in data_list:
            if not isinstance(entry, dict):
                continue
            slug = entry.get("id") or entry.get("indicator")
            if slug not in patterns:
                continue
            annotated = entry.copy()
            annotated.setdefault("_meta", {})
            annotated["_meta"].update(
                {
                    "pattern": slug,
                    "symbol": symbol or SYMBOL,
                    "interval": interval or CANDLE_INTERVAL,
                    "exchange": TAAPI_EXCHANGE,
                }
            )
            annotated.setdefault("pattern", slug)
            pattern_payloads.append(annotated)

    return {
        "patterns": pattern_payloads,
        "errors": response.get("errors") if isinstance(response, dict) else {},
        "_meta": {
            "requested_patterns": patterns,
            "symbol": symbol or SYMBOL,
            "interval": interval or CANDLE_INTERVAL,
            "exchange": TAAPI_EXCHANGE,
            "rate_limit_wait_seconds": response.get("_meta", {}).get("rate_limit_wait_seconds") if isinstance(response, dict) else None,
            "http_method": response.get("_meta", {}).get("http_method") if isinstance(response, dict) else None,
        },
    }


def fetch_taapi_support_resistance(
    *, symbol: str | None = None, interval: str | None = None
):
    """
    Holt Support/Resistance über das Pivot-Points-Endpoint (GET) und loggt
    die vollständige Anfrage/Antwort (mit maskiertem Secret).
    """

    endpoint = TAAPI_SUPPORT_RESISTANCE_ENDPOINT or "pivotpoints"
    default_exchange = TAAPI_EXCHANGE
    default_symbol = symbol or SYMBOL
    default_interval = interval or CANDLE_INTERVAL

    if not TAAPI_API_KEY:
        raise ValueError("TAAPI_API_KEY (oder TAAPI_SECRET) fehlt; Env setzen, um TAAPI.io zu nutzen")

    url = f"{TAAPI_BASE_URL.rstrip('/')}/{endpoint}"
    params = {
        "secret": TAAPI_API_KEY,
        "exchange": default_exchange,
        "symbol": default_symbol,
        "interval": default_interval,
    }

    waited_seconds = _enforce_taapi_rate_limit()
    masked_secret = (TAAPI_API_KEY[:6] + "…") if len(TAAPI_API_KEY) > 6 else TAAPI_API_KEY
    print(
        "[TAAPI][S/R] Request vorbereiten:",
        f"URL={url}",
        f"secret={masked_secret}",
        f"exchange={default_exchange}",
        f"symbol={default_symbol}",
        f"interval={default_interval}",
        f"warte={waited_seconds:.2f}s",
    )

    response = requests.get(url, params=params, timeout=30)
    masked_url = _mask_taapi_secret(response.url)
    print(
        "[TAAPI][S/R] Antwort erhalten:",
        f"Status={response.status_code}",
        f"Methode={response.request.method}",
        f"URL={masked_url}",
    )
    print("[TAAPI][S/R] Response-Body (gekürzt):", response.text[:500])
    response.raise_for_status()

    payload = response.json()
    annotated = payload if isinstance(payload, dict) else {"result": payload}
    annotated.setdefault("_meta", {})
    annotated["_meta"].update(
        {
            "endpoint": endpoint,
            "http_method": response.request.method,
            "request_url": response.url,
            "request_url_masked": masked_url,
            "response_status": response.status_code,
            "response_text_preview": response.text[:500],
            "rate_limit_wait_seconds": waited_seconds,
            "symbol": default_symbol,
            "interval": default_interval,
            "exchange": default_exchange,
        }
    )

    return annotated


def fetch_taapi_pattern_and_sr_bulk(
    *, symbol: str | None = None, interval: str | None = None
):
    """
    Holt Pattern-Erkennung **und** Pivot-Point-Support/Resistance in einem einzigen
    Bulk-Request, um das Free-Plan-Limit (1 Request pro 15s, bis zu 20 Kalkulationen)
    strikt einzuhalten.
    """

    patterns_from_env = _parse_taapi_patterns_list(TAAPI_PATTERNS)
    patterns: list[str] = patterns_from_env or ["breakaway"]
    if TAAPI_PATTERN_ENDPOINT:
        patterns = [TAAPI_PATTERN_ENDPOINT]

    sr_endpoint = TAAPI_SUPPORT_RESISTANCE_ENDPOINT or "pivotpoints"

    constructs = [{"indicator": slug, "id": slug} for slug in patterns]
    constructs.append({"indicator": sr_endpoint, "id": sr_endpoint})

    response = fetch_taapi_bulk(
        constructs,
        symbol=symbol,
        interval=interval,
    )

    response_meta = response.get("_meta", {}) if isinstance(response, dict) else {}
    print(
        "[TAAPI][S/R] Bulk-Response (raw):",
        f"status={response_meta.get('response_status')}",
        f"url={_mask_taapi_secret(response_meta.get('request_url'))}",
        f"text_preview={response_meta.get('response_text_preview')}",
    )

    data_list = response.get("data") if isinstance(response, dict) else None
    pattern_payloads: list[dict] = []
    sr_payload: dict | None = None

    if isinstance(data_list, list):
        for entry in data_list:
            if not isinstance(entry, dict):
                continue
            slug = entry.get("id") or entry.get("indicator")
            if slug == sr_endpoint:
                sr_payload = entry.copy()
                sr_payload.setdefault("_meta", {})
                sr_payload["_meta"].update(
                    {
                        "endpoint": sr_endpoint,
                        "symbol": symbol or SYMBOL,
                        "interval": interval or CANDLE_INTERVAL,
                        "exchange": TAAPI_EXCHANGE,
                    }
                )
                print(
                    "[TAAPI][S/R] Bulk-Antwort verarbeitet:",
                    f"endpoint={sr_endpoint}",
                    f"keys={list(sr_payload.keys())}",
                    f"meta={sr_payload.get('_meta')}",
                )
                continue

            if slug not in patterns:
                continue

            annotated = entry.copy()
            annotated.setdefault("_meta", {})
            annotated["_meta"].update(
                {
                    "pattern": slug,
                    "symbol": symbol or SYMBOL,
                    "interval": interval or CANDLE_INTERVAL,
                    "exchange": TAAPI_EXCHANGE,
                }
            )
            annotated.setdefault("pattern", slug)
            pattern_payloads.append(annotated)

        # Fallback: falls der SR-Eintrag kein ID-Feld hat, nutze Positions-Index
        if sr_payload is None and len(data_list) > len(patterns):
            sr_entry = data_list[len(patterns)]
            if isinstance(sr_entry, dict):
                sr_payload = sr_entry.copy()
            else:
                sr_payload = {"value": sr_entry}
            sr_payload.setdefault("_meta", {})
            sr_payload["_meta"].update(
                {
                    "endpoint": sr_endpoint,
                    "symbol": symbol or SYMBOL,
                    "interval": interval or CANDLE_INTERVAL,
                    "exchange": TAAPI_EXCHANGE,
                }
            )
            print(
                "[TAAPI][S/R] Bulk-Fallback genutzt:",
                f"endpoint={sr_endpoint}",
                f"keys={list(sr_payload.keys())}",
                f"meta={sr_payload.get('_meta')}",
            )

    if sr_payload is None:
        print(
            "[TAAPI][S/R] Keine S/R-Daten im Bulk-Response gefunden:",
            f"endpoint={sr_endpoint}",
            f"raw_keys={(list(response.keys()) if isinstance(response, dict) else type(response))}",
        )

    return {
        "patterns": {
            "patterns": pattern_payloads,
            "errors": response.get("errors") if isinstance(response, dict) else {},
            "_meta": {
                "requested_patterns": patterns,
                "symbol": symbol or SYMBOL,
                "interval": interval or CANDLE_INTERVAL,
                "exchange": TAAPI_EXCHANGE,
                "rate_limit_wait_seconds": response.get("_meta", {}).get("rate_limit_wait_seconds") if isinstance(response, dict) else None,
                "http_method": response.get("_meta", {}).get("http_method") if isinstance(response, dict) else None,
            },
        },
        "support_resistance": sr_payload,
        "raw_response": response,
    }

# -----------------------------
# Existing: BTC price + FNG
# -----------------------------
def fetch_btc_price(
        *,
        symbol: str | None = None,
        timeframe: str | None = None,
        limit: int | None = None,
) -> pd.DataFrame:
    """
    Holt historische BTC-Daten von Binance (Spot) via ccxt.

    - Rückwärtskompatibel:
        Ohne Parameter nutzt es SYMBOL, CANDLE_INTERVAL, CANDLE_COUNT.
    - Optional:
        symbol/timeframe/limit überschreiben die Defaults.

    Returns DataFrame columns:
      ["timestamp"(datetime UTC), "open","high","low","close","volume"]
    """
    sym = symbol or SYMBOL
    tf = timeframe or CANDLE_INTERVAL
    lim = int(limit) if limit is not None else int(CANDLE_COUNT)

    exchange = ccxt.binance()
    ohlcv = exchange.fetch_ohlcv(sym, timeframe=tf, limit=lim)

    df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)

    # Metadaten für Debug/AI
    df.attrs["symbol"] = sym
    df.attrs["timeframe"] = tf
    df.attrs["limit"] = lim
    df.attrs["source"] = "ccxt.binance.fetch_ohlcv"

    return df
def fetch_btc_futures_ohlcv(
    *,
    symbol: str | None = None,
    timeframe: str | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """
    Holt historische BTC-Perpetual Futures OHLCV (Binance USDT-M) via ccxt.

    Defaults:
      - symbol: "BTC/USDT:USDT"
      - timeframe: CANDLE_INTERVAL
      - limit: CANDLE_COUNT

    Returns DataFrame columns:
      ["timestamp"(datetime UTC), "open","high","low","close","volume"]
    """
    sym = symbol or os.getenv("SYMBOL_FUTURES_CCXT", "BTC/USDT:USDT")
    tf = timeframe or CANDLE_INTERVAL
    lim = int(limit) if limit is not None else int(CANDLE_COUNT)

    exchange = ccxt.binanceusdm()
    ohlcv = exchange.fetch_ohlcv(sym, timeframe=tf, limit=lim)

    df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)

    df.attrs["symbol"] = sym
    df.attrs["timeframe"] = tf
    df.attrs["limit"] = lim
    df.attrs["source"] = "ccxt.binanceusdm.fetch_ohlcv"

    return df

def _dt_to_ms(ts: pd.Timestamp) -> int:
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return int(ts.value // 1_000_000)

def fetch_all_data() -> dict:
    data = {}

    data["btc_price"] = fetch_btc_price()
    data["fng"] = fetch_fng_data(limit=FNG_DAYS)

    symbol_futures = SYMBOL.replace("/", "")

    price_df = data["btc_price"].copy()
    price_df["timestamp"] = pd.to_datetime(price_df["timestamp"], utc=True)
    start_ts = price_df["timestamp"].iloc[0] - pd.Timedelta(days=3)
    end_ts = price_df["timestamp"].iloc[-1] + pd.Timedelta(days=3)
    start_ms = _dt_to_ms(pd.Timestamp(start_ts))
    end_ms = _dt_to_ms(pd.Timestamp(end_ts))

    data["funding_rate"] = fetch_binance_funding_rate_paged(
        symbol=symbol_futures,
        start_time_ms=start_ms,
        end_time_ms=end_ms,
        limit=1000,
    )

    oi_period = nearest_supported_timeframe(CANDLE_INTERVAL, ALLOWED_OI_PERIODS)
    data["open_interest"] = fetch_binance_open_interest_hist(symbol_futures, period=oi_period, limit=CANDLE_COUNT)
    data["open_interest"].attrs["source_period"] = oi_period

    # -----------------------------
    # TAAPI.io (optional Pattern/S&R)
    # -----------------------------
    if ENABLE_TAAPI == "1" and TAAPI_API_KEY:
        try:
            pattern_payload = fetch_taapi_pattern_recognition()
            if pattern_payload:
                data["taapi_pattern_recognition"] = pattern_payload
                if isinstance(pattern_payload, dict) and pattern_payload.get("errors"):
                    data["taapi_pattern_recognition_error"] = "; ".join(
                        f"{k}: {v}" for k, v in pattern_payload["errors"].items()
                    )
        except Exception as e:
            data["taapi_pattern_recognition_error"] = str(e)

        try:
            sr_payload = fetch_taapi_support_resistance()
            if sr_payload:
                data["taapi_support_resistance"] = sr_payload
        except Exception as e:
            data["taapi_support_resistance_error"] = str(e)

    # -----------------------------
    # Finnhub (News + Macro)
    # -----------------------------
    if os.getenv("ENABLE_FINNHUB", "1") == "1":
        try:
            data["finnhub_news_crypto"] = fetch_finnhub_crypto_news(
                limit=int(os.getenv("FINNHUB_NEWS_LIMIT", "10"))
            )
        except Exception as e:
            data["finnhub_news_crypto"] = []
            data["finnhub_news_crypto_error"] = str(e)

    if os.getenv("ENABLE_FRED", "1") == "1":
        try:
            data["us_m2"] = fetch_us_m2_wm2ns()
        except Exception as e:
            data["us_m2"] = pd.DataFrame(columns=["timestamp", "value"])
            data["us_m2_error"] = str(e)

        # Existing: Yield curve series
        try:
            data["fred_dgs2"] = fetch_fred_dgs2()
        except Exception as e:
            data["fred_dgs2"] = pd.DataFrame(columns=["timestamp", "value"])
            data["fred_dgs2_error"] = str(e)

        try:
            data["fred_dgs10"] = fetch_fred_dgs10()
        except Exception as e:
            data["fred_dgs10"] = pd.DataFrame(columns=["timestamp", "value"])
            data["fred_dgs10_error"] = str(e)

        # Existing: Fed balance sheet
        try:
            data["fred_walcl"] = fetch_fred_walcl()
        except Exception as e:
            data["fred_walcl"] = pd.DataFrame(columns=["timestamp", "value"])
            data["fred_walcl_error"] = str(e)

        # NEW: Real yields + inflation expectations
        try:
            data["fred_dfii10"] = fetch_fred_dfii10()
        except Exception as e:
            data["fred_dfii10"] = pd.DataFrame(columns=["timestamp", "value"])
            data["fred_dfii10_error"] = str(e)

        try:
            data["fred_t10yie"] = fetch_fred_t10yie()
        except Exception as e:
            data["fred_t10yie"] = pd.DataFrame(columns=["timestamp", "value"])
            data["fred_t10yie_error"] = str(e)

        # NEW: USD broad index + VIX
        try:
            data["fred_dtwexbgs"] = fetch_fred_dtwexbgs()
        except Exception as e:
            data["fred_dtwexbgs"] = pd.DataFrame(columns=["timestamp", "value"])
            data["fred_dtwexbgs_error"] = str(e)

        try:
            data["fred_vixcls"] = fetch_fred_vixcls()
        except Exception as e:
            data["fred_vixcls"] = pd.DataFrame(columns=["timestamp", "value"])
            data["fred_vixcls_error"] = str(e)

    return data


def fetch_fred_dgs2() -> pd.DataFrame:
    df = fetch_fred_series("DGS2")
    df.attrs["name"] = "US 2Y Treasury (DGS2)"
    return df

def fetch_fred_dgs10() -> pd.DataFrame:
    df = fetch_fred_series("DGS10")
    df.attrs["name"] = "US 10Y Treasury (DGS10)"
    return df

def fetch_fred_walcl() -> pd.DataFrame:
    df = fetch_fred_series("WALCL")
    df.attrs["name"] = "Fed Total Assets (WALCL)"
    return df



def fetch_fng_data(limit: int = 365) -> pd.DataFrame:
    """
    Holt Fear & Greed Index Daten von alternative.me.
    Gibt DataFrame: timestamp (UTC), value, classification
    """
    params = {"limit": limit, "format": "json"}
    resp = requests.get(FNG_API_URL, params=params, timeout=10)
    resp.raise_for_status()
    raw = resp.json()["data"]

    records = []
    for item in raw:
        ts = datetime.fromtimestamp(int(item["timestamp"]), tz=timezone.utc)
        records.append({
            "timestamp": ts,
            "value": float(item["value"]),
            "classification": item["value_classification"]
        })

    df = pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)
    return df


# -----------------------------
# Binance USD-M Futures: Funding + Open Interest
# -----------------------------
BINANCE_FAPI_BASE = "https://fapi.binance.com"
BINANCE_FAPI_FUNDING = "/fapi/v1/fundingRate"

BINANCE_FAPI_OI_HIST = "/futures/data/openInterestHist"

ALLOWED_OI_PERIODS = ["5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d"]


def nearest_supported_timeframe(requested: str, supported: list[str]) -> str:
    """
    Picks nearest supported timeframe <= requested.
    If none <= requested, uses smallest supported.
    """
    req = tf_to_minutes(requested)
    sup = sorted([(s, tf_to_minutes(s)) for s in supported], key=lambda x: x[1])
    candidates = [s for s, mins in sup if mins <= req]
    return candidates[-1] if candidates else sup[0][0]


def _finnhub_get_json(
    path: str,
    params: dict | None = None,
    timeout: int = 15,
    *,
    allow_403: bool = False,
):
    token = os.getenv(FINNHUB_TOKEN_ENV)
    if not token:
        raise RuntimeError(f"Missing {FINNHUB_TOKEN_ENV} in environment/.env")

    url = FINNHUB_BASE + path
    q = dict(params or {})
    headers = {"X-Finnhub-Token": token}

    resp = requests.get(url, params=q, headers=headers, timeout=timeout)

    # --- Soft handling for plan-restricted endpoints ---
    if resp.status_code == 403 and allow_403:
        # Return empty structure so the module can skip gracefully
        return {"_error": "403_forbidden", "_endpoint": path, "_details": resp.text}

    if resp.status_code >= 400:
        raise RuntimeError(f"Finnhub HTTP {resp.status_code}: {resp.text}")

    resp.raise_for_status()
    return resp.json()



def fetch_finnhub_crypto_news(limit: int = 10) -> list[dict]:
    # Market News category=crypto :contentReference[oaicite:1]{index=1}
    raw = _finnhub_get_json("/news", params={"category": "crypto"}, timeout=15)
    out = []
    for x in (raw or [])[:limit]:
        out.append({
            "datetime": x.get("datetime"),   # unix seconds
            "headline": x.get("headline"),
            "source": x.get("source"),
            "summary": x.get("summary"),
            "url": x.get("url"),
        })
    return out


def fetch_finnhub_economic_calendar(days_ahead: int = 7) -> list[dict]:
    now = datetime.now(timezone.utc)
    frm = now.date().isoformat()
    to = (now + pd.Timedelta(days=days_ahead)).date().isoformat()

    raw = _finnhub_get_json(
        "/calendar/economic",
        params={"from": frm, "to": to},
        timeout=20,
        allow_403=True,
    )

    # If blocked, return empty list (and optionally log)
    if isinstance(raw, dict) and raw.get("_error") == "403_forbidden":
        return []

    cal = raw.get("economicCalendar", []) if isinstance(raw, dict) else []
    out = []
    for e in cal:
        out.append({
            "time": e.get("time"),
            "country": e.get("country"),
            "event": e.get("event"),
            "impact": e.get("impact"),
            "actual": e.get("actual"),
            "estimate": e.get("estimate"),
            "previous": e.get("prev"),
            "unit": e.get("unit"),
        })
    return out


def fetch_finnhub_us_yield_curve() -> dict:
    # Bond Yield Curve (US) :contentReference[oaicite:3]{index=3}
    return _finnhub_get_json("/bond/yield-curve", params={"code": "US"}, timeout=20)


def fetch_finnhub_fx_rates(base: str = "USD") -> dict:
    # Forex Rates :contentReference[oaicite:4]{index=4}
    return _finnhub_get_json("/forex/rates", params={"base": base}, timeout=20)



def fetch_binance_funding_rate(
        symbol: str,
        start_time_ms: Optional[int] = None,
        end_time_ms: Optional[int] = None,
        limit: int = 1000,
) -> pd.DataFrame:
    """
    Funding Rate history for USD-M futures.
    Returns DataFrame columns:
      - timestamp (UTC)
      - fundingRate (float)
    """
    params = {"symbol": symbol, "limit": limit}
    if start_time_ms is not None:
        params["startTime"] = start_time_ms
    if end_time_ms is not None:
        params["endTime"] = end_time_ms

    url = BINANCE_FAPI_BASE + BINANCE_FAPI_FUNDING
    raw = _http_get_json(url, params=params, timeout=15)

    records = []
    for it in raw:
        ts = datetime.fromtimestamp(int(it["fundingTime"]) / 1000, tz=timezone.utc)
        records.append({"timestamp": ts, "fundingRate": float(it["fundingRate"])})

    df = pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)
    return df

def fetch_binance_funding_rate_paged(
    symbol: str,
    start_time_ms: int,
    end_time_ms: int,
    limit: int = 1000,
) -> pd.DataFrame:
    """
    Paginates Binance USD-M fundingRate endpoint using startTime/endTime.
    Merges all pages, sorts, dedupes.

    Requires existing function:
      fetch_binance_funding_rate(symbol, start_time_ms, end_time_ms, limit)

    Returns DataFrame columns:
      - timestamp (UTC)
      - fundingRate (float)
    """
    all_parts: list[pd.DataFrame] = []
    cursor = start_time_ms
    safety = 0

    while cursor < end_time_ms:
        safety += 1
        if safety > 50:
            # protects from infinite loops if API behaves unexpectedly
            break

        df = fetch_binance_funding_rate(
            symbol=symbol,
            start_time_ms=cursor,
            end_time_ms=end_time_ms,
            limit=limit,
        )

        if df is None or df.empty:
            break

        all_parts.append(df)

        # advance cursor to last timestamp + 1ms
        last_ts = pd.to_datetime(df["timestamp"].iloc[-1], utc=True)
        last_ms = _dt_to_ms(last_ts)
        next_cursor = last_ms + 1

        # if we cannot advance, break to avoid loop
        if next_cursor <= cursor:
            break
        cursor = next_cursor

        # if returned less than limit, likely reached the end
        if len(df) < limit:
            break

    if not all_parts:
        return pd.DataFrame(columns=["timestamp", "fundingRate"])

    out = pd.concat(all_parts, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out = out.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return out

def fetch_binance_open_interest_hist(symbol: str, period: str, limit: int = 500) -> pd.DataFrame:
    """
    Open Interest Statistics for USD-M futures.

    period must be one of:
      "5m","15m","30m","1h","2h","4h","6h","12h","1d"

    Returns DataFrame columns:
      - timestamp (UTC)
      - sumOpenInterest (float)
      - sumOpenInterestValue (float, optional)
    """
    if period not in ALLOWED_OI_PERIODS:
        raise ValueError(f"Invalid period='{period}'. Allowed: {ALLOWED_OI_PERIODS}")

    params = {"symbol": symbol, "period": period, "limit": limit}
    url = BINANCE_FAPI_BASE + BINANCE_FAPI_OI_HIST

    raw = _http_get_json(url, params=params, timeout=15)

    records = []
    for it in raw:
        ts = datetime.fromtimestamp(int(it["timestamp"]) / 1000, tz=timezone.utc)
        rec = {"timestamp": ts, "sumOpenInterest": float(it["sumOpenInterest"])}
        if "sumOpenInterestValue" in it and it["sumOpenInterestValue"] is not None:
            rec["sumOpenInterestValue"] = float(it["sumOpenInterestValue"])
        records.append(rec)

    df = pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)
    # wichtig: Quelle festhalten (für SqueezeModule Notes + AI report)
    df.attrs["source_period"] = period
    return df


def fetch_open_interest_auto(symbol: str, target_interval: str, limit: int) -> pd.DataFrame:
    """
    Fetches open interest using the nearest supported period <= target_interval.
    """
    period = nearest_supported_timeframe(target_interval, ALLOWED_OI_PERIODS)
    df = fetch_binance_open_interest_hist(symbol, period=period, limit=limit)
    # df.attrs["source_period"] already set to period
    return df

def _http_get_json(url: str, params: dict, timeout: int = 15):
    resp = requests.get(url, params=params, timeout=timeout)
    if resp.status_code >= 400:
        # wichtig: echte Binance Fehlermeldung sichtbar machen
        raise RuntimeError(f"Binance HTTP {resp.status_code}: {resp.text}")
    resp.raise_for_status()
    return resp.json()

def _estimate_funding_limit(target_interval: str, target_count: int) -> int:
    """
    Funding endpoint returns ~8h cadence. We estimate how many funding entries
    we need to cover target_count candles of target_interval.

    Example:
      target_interval=1d, count=100 => ~300 funding events
      target_interval=1h, count=200 => ~25 funding events (but we still load a minimum)
    """
    target_minutes = tf_to_minutes(target_interval)
    total_minutes = target_minutes * target_count
    # funding every 480 minutes
    needed = int(math.ceil(total_minutes / 480.0)) + 10
    return max(100, min(1000, needed))  # clamp to API limit

def fetch_fred_series(series_id: str) -> pd.DataFrame:
    """
    Fetch a FRED series and return DataFrame with:
      - date (UTC naive date -> converted to UTC midnight timestamp)
      - value (float, NaN for '.')
    """
    raw = _fred_get_json("/series/observations", params={"series_id": series_id}, timeout=20)
    obs = raw.get("observations", [])

    records = []
    for it in obs:
        date_str = it.get("date")
        val_str = it.get("value")
        if not date_str:
            continue
        ts = pd.to_datetime(date_str, utc=True)  # midnight UTC
        try:
            val = float(val_str) if val_str not in (None, ".", "") else float("nan")
        except Exception:
            val = float("nan")
        records.append({"timestamp": ts, "value": val})

    df = pd.DataFrame(records).dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df.attrs["series_id"] = series_id
    df.attrs["source"] = "FRED"
    return df


def fetch_us_m2_wm2ns() -> pd.DataFrame:
    """
    US M2 weekly, not seasonally adjusted (WM2NS).
    Returns DF columns: timestamp, value
    """
    df = fetch_fred_series("WM2NS")
    df.attrs["name"] = "US M2 (WM2NS)"
    return df


def _fred_get_json(path: str, params: dict, timeout: int = 20) -> dict:
    api_key = os.getenv(FRED_API_KEY_ENV)
    if not api_key:
        raise RuntimeError(f"Missing {FRED_API_KEY_ENV} in environment/.env")

    url = FRED_BASE + path
    q = dict(params)
    q["api_key"] = api_key
    q["file_type"] = "json"

    resp = requests.get(url, params=q, timeout=timeout)
    if resp.status_code >= 400:
        raise RuntimeError(f"FRED HTTP {resp.status_code}: {resp.text}")
    resp.raise_for_status()
    return resp.json()

def fetch_fred_dfii10() -> pd.DataFrame:
    """
    10-Year Treasury Inflation-Indexed Security, Constant Maturity (Real Yield), Percent.
    FRED series: DFII10
    """
    df = fetch_fred_series("DFII10")
    df.attrs["name"] = "US 10Y Real Yield (DFII10)"
    return df


def fetch_fred_t10yie() -> pd.DataFrame:
    """
    10-Year Breakeven Inflation Rate, Percent.
    FRED series: T10YIE
    """
    df = fetch_fred_series("T10YIE")
    df.attrs["name"] = "US 10Y Breakeven Inflation (T10YIE)"
    return df


def fetch_fred_dtwexbgs() -> pd.DataFrame:
    """
    Trade Weighted U.S. Dollar Index: Broad, Goods and Services (Index).
    FRED series: DTWEXBGS
    """
    df = fetch_fred_series("DTWEXBGS")
    df.attrs["name"] = "USD Broad Index (DTWEXBGS)"
    return df


def fetch_fred_vixcls() -> pd.DataFrame:
    """
    CBOE Volatility Index: VIX (close), Index.
    FRED series: VIXCLS
    """
    df = fetch_fred_series("VIXCLS")
    df.attrs["name"] = "VIX (VIXCLS)"
    return df
