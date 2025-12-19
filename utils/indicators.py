from __future__ import annotations
import pandas as pd
import numpy as np


def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Berechnet den Relative Strength Index (RSI)
    """
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(0)


def calculate_macd(series: pd.Series, fast_period: int = 12, slow_period: int = 26, signal_period: int = 9):
    """
    Berechnet MACD und MACD Signal Line
    """
    ema_fast = series.ewm(span=fast_period, adjust=False).mean()
    ema_slow = series.ewm(span=slow_period, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal_period, adjust=False).mean()
    return macd, macd_signal


def calculate_atr(df: pd.DataFrame, period: int = 14):
    """
    Berechnet den Average True Range (ATR).
    Voraussetzung: df enthält Spalten: high, low, close
    """
    df = df.copy()

    df["previous_close"] = df["close"].shift(1)

    df["tr1"] = df["high"] - df["low"]
    df["tr2"] = (df["high"] - df["previous_close"]).abs()
    df["tr3"] = (df["low"] - df["previous_close"]).abs()

    df["true_range"] = df[["tr1", "tr2", "tr3"]].max(axis=1)
    df["ATR"] = df["true_range"].rolling(window=period).mean()

    return df["ATR"]


def _gaussian(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return np.zeros_like(x, dtype=float)
    z = (x - mu) / sigma
    return np.exp(-0.5 * z * z)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Requires columns: high, low, close
    Returns ATR series (same length).
    """
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    return atr

def compute_liquidation_confidence_score(
    levels: np.ndarray,
    long_risk: np.ndarray,
    short_risk: np.ndarray,
    *,
    top_k: int = 6,
    min_mass: float = 2.5,          # minimal integrated mass (after normalization scale) – heuristic
    min_peak: float = 0.35,         # minimal peak intensity to consider signal
    smoothness_penalty: float = 0.35,  # weight of roughness penalty
    oi_series: pd.Series | None = None, # optional: aligned OI value series over the same lookback window
) -> dict:
    """
    Returns dict:
      {
        "confidence": float [0..1],
        "components": {...},
        "notes": [...]
      }

    Assumes long_risk/short_risk are normalized to [0..1] (as in compute_liquidation_risk_map).
    """

    def _safe(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=float)
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        return a

    levels = _safe(levels)
    L = _safe(long_risk)
    S = _safe(short_risk)

    if levels.size == 0 or L.size == 0 or S.size == 0:
        return {"confidence": 0.0, "components": {"reason": "empty_inputs"}, "notes": ["empty risk map"]}

    # Integrated mass (area under curve)
    long_mass = float(np.trapz(L, levels))
    short_mass = float(np.trapz(S, levels))
    total_mass = long_mass + short_mass

    # Peak metrics
    long_peak = float(L.max()) if L.size else 0.0
    short_peak = float(S.max()) if S.size else 0.0
    peak_max = max(long_peak, short_peak)

    # Peak dominance: top_k mean vs overall mean
    def _peak_dominance(r: np.ndarray) -> float:
        if r.size == 0:
            return 0.0
        k = max(1, min(int(top_k), r.size))
        top_mean = float(np.sort(r)[-k:].mean())
        base_mean = float(r.mean()) + 1e-9
        ratio = top_mean / base_mean
        # map ratio to [0..1] with saturation; ratio ~1 => 0, ratio >= ~3 => ~1
        return float(np.clip((ratio - 1.0) / 2.0, 0.0, 1.0))

    dom_long = _peak_dominance(L)
    dom_short = _peak_dominance(S)
    peak_dominance = max(dom_long, dom_short)

    # Concentration: share of mass in top_k bins
    def _concentration(r: np.ndarray, lvl: np.ndarray) -> float:
        if r.size == 0:
            return 0.0
        k = max(1, min(int(top_k), r.size))
        idx = np.argsort(r)[-k:]
        # approximate mass share as sum of top bins / sum all bins
        share = float(r[idx].sum() / (float(r.sum()) + 1e-9))
        # map: 0.1 -> low, 0.35 -> good, 0.6 -> very good
        return float(np.clip((share - 0.10) / 0.50, 0.0, 1.0))

    conc_long = _concentration(L, levels)
    conc_short = _concentration(S, levels)
    concentration = max(conc_long, conc_short)

    # Smoothness: penalize rough curves (high second derivative energy)
    def _roughness(r: np.ndarray) -> float:
        if r.size < 5:
            return 0.0
        d2 = np.diff(r, n=2)
        energy = float(np.mean(d2 * d2))
        # map energy to [0..1] penalty; energy ~0 => 0, energy >= ~0.01 => ~1 (tunable)
        return float(np.clip(energy / 0.01, 0.0, 1.0))

    rough = max(_roughness(L), _roughness(S))
    smoothness_score = 1.0 - rough  # higher is better

    # Data support: OI dynamism (optional)
    oi_support = 0.5
    if oi_series is not None and len(oi_series) >= 10:
        o = pd.to_numeric(oi_series, errors="coerce").ffill().fillna(0.0)
        doi = o.diff().abs().fillna(0.0)
        # normalized dynamism: mean(|dOI|) / mean(OI)
        denom = float(o.mean()) + 1e-9
        dyn = float(doi.mean() / denom)
        # map dyn: 0.000 -> 0, 0.002 -> ok, 0.006 -> strong
        oi_support = float(np.clip((dyn - 0.0005) / 0.006, 0.0, 1.0))

    # Mass + peak gating (hard constraints -> soft penalty)
    mass_score = float(np.clip((total_mass - min_mass) / (min_mass * 2.0), 0.0, 1.0))
    peak_score = float(np.clip((peak_max - min_peak) / (1.0 - min_peak + 1e-9), 0.0, 1.0))

    # Combine
    # Emphasis: need mass + peak; dominance/concentration improve; smoothness & oi support stabilize
    base = (0.35 * mass_score + 0.25 * peak_score + 0.20 * peak_dominance + 0.20 * concentration)
    stability = (1.0 - smoothness_penalty) + smoothness_penalty * smoothness_score
    confidence = base * stability * (0.65 + 0.35 * oi_support)

    confidence = float(np.clip(confidence, 0.0, 1.0))

    notes = []
    if peak_max < min_peak:
        notes.append("peak intensity below threshold (weak signal)")
    if total_mass < min_mass:
        notes.append("risk mass below threshold (sparse signal)")
    if rough > 0.7:
        notes.append("risk curve is rough (noisy peaks)")
    if oi_support < 0.2:
        notes.append("open interest dynamics weak (low positioning evidence)")

    return {
        "confidence": confidence,
        "components": {
            "total_mass": round(total_mass, 4),
            "peak_max": round(peak_max, 4),
            "mass_score": round(mass_score, 4),
            "peak_score": round(peak_score, 4),
            "peak_dominance": round(peak_dominance, 4),
            "concentration": round(concentration, 4),
            "smoothness_score": round(smoothness_score, 4),
            "oi_support": round(float(oi_support), 4),
        },
        "notes": notes[:4],
    }


def compute_liquidation_risk_map(
        price_df: pd.DataFrame,
        open_interest_df: pd.DataFrame,
        funding_df: pd.DataFrame | None,
        *,
        lookback_bars: int = 300,
        level_span_pct: float = 0.15,  # +/- 15% around current price
        n_levels: int = 420,
        leverage_buckets: tuple[int, ...] = (5, 10, 20, 50),
        atr_period: int = 14,
        entry_sigma_atr_mult: float = 1.2,
        liq_sigma_atr_mult: float = 0.8,  # meta only
        oi_weight_power: float = 1.0,
        vol_weight_power: float = 0.5,
        smooth_ema_span: int = 7,
) -> dict:
    """
    Build an ex-ante liquidation risk intensity curve over price levels.

    REQUIRED INPUT SCHEMAS:
      price_df columns:
        ["timestamp"(ms or datetime), "open","high","low","close","volume"]

      open_interest_df columns:
        ["timestamp"(datetime), "sumOpenInterest", optional "sumOpenInterestValue"]

      funding_df columns (optional):
        ["timestamp"(ms or datetime), "fundingRate"]
    """
    meta: dict = {}

    # ------------------------------------------------------------------
    # 1) PRICE DATA (BTC OHLCV)
    # ------------------------------------------------------------------
    for c in ["timestamp", "high", "low", "close", "volume"]:
        if c not in price_df.columns:
            raise ValueError(f"price_df missing column '{c}'")

    pdf = price_df.tail(lookback_bars).copy().reset_index(drop=True)

    # normalize timestamp → datetime UTC
    if not pd.api.types.is_datetime64_any_dtype(pdf["timestamp"]):
        pdf["timestamp"] = pd.to_datetime(pdf["timestamp"], unit="ms", utc=True)

    if pdf.empty:
        return {
            "levels": np.array([]),
            "long_risk": np.array([]),
            "short_risk": np.array([]),
            "meta": {"reason": "empty_price_df"},
        }

    current_price = float(pdf["close"].iloc[-1])

    # ------------------------------------------------------------------
    # 2) OPEN INTEREST (UTC datetime already)
    # ------------------------------------------------------------------
    if open_interest_df is None or open_interest_df.empty:
        raise ValueError("open_interest_df missing or empty")

    if "timestamp" not in open_interest_df.columns or "sumOpenInterest" not in open_interest_df.columns:
        raise ValueError("open_interest_df must contain ['timestamp','sumOpenInterest']")

    oidf = open_interest_df.copy().sort_values("timestamp")

    if not pd.api.types.is_datetime64_any_dtype(oidf["timestamp"]):
        raise ValueError("open_interest_df.timestamp must be datetime (UTC)")

    # Prefer USD notional if available (much better proxy)
    oi_value_col = "sumOpenInterestValue" if "sumOpenInterestValue" in oidf.columns else "sumOpenInterest"

    # merge_asof on datetime
    merged_oi = pd.merge_asof(
        pdf[["timestamp"]],
        oidf[["timestamp", oi_value_col]],
        on="timestamp",
        direction="backward",
    )

    oi_series = merged_oi[oi_value_col].astype(float).ffill().fillna(0.0)
    d_oi = oi_series.diff().abs().fillna(0.0)

    # ------------------------------------------------------------------
    # 3) FUNDING RATE (bias only)
    # ------------------------------------------------------------------
    funding_bias = 0.0
    if funding_df is not None and not funding_df.empty:
        if "timestamp" not in funding_df.columns or "fundingRate" not in funding_df.columns:
            raise ValueError("funding_df must contain ['timestamp','fundingRate']")

        fdf = funding_df.copy()
        if not pd.api.types.is_datetime64_any_dtype(fdf["timestamp"]):
            fdf["timestamp"] = pd.to_datetime(fdf["timestamp"], unit="ms", utc=True)

        fdf = fdf.sort_values("timestamp")
        f_last = fdf.loc[fdf["timestamp"] <= pdf["timestamp"].iloc[-1], "fundingRate"]
        if not f_last.empty:
            funding_bias = float(f_last.iloc[-1])

    # scale funding into bounded crowd-bias
    bias_scaled = max(-0.6, min(0.6, funding_bias * 50.0))
    long_bias_factor = 1.0 + max(0.0, bias_scaled)
    short_bias_factor = 1.0 + max(0.0, -bias_scaled)

    # ------------------------------------------------------------------
    # 4) VOLATILITY PROXY (ATR)
    # ------------------------------------------------------------------
    atr = compute_atr(pdf, period=atr_period)
    atr_last = float(atr.iloc[-1]) if not atr.empty else max(1.0, current_price * 0.002)

    entry_sigma = atr_last * entry_sigma_atr_mult
    liq_sigma = atr_last * liq_sigma_atr_mult  # meta only

    # ------------------------------------------------------------------
    # 5) PRICE LEVEL GRID
    # ------------------------------------------------------------------
    low = current_price * (1.0 - level_span_pct)
    high = current_price * (1.0 + level_span_pct)
    levels = np.linspace(low, high, int(n_levels))
    span = high - low

    # ------------------------------------------------------------------
    # 6) ENTRY WEIGHTS (Position build-up proxy) – granular & robust
    # ------------------------------------------------------------------
    vol = pdf["volume"].astype(float).fillna(0.0)

    # Bei 2h/7d (~84 Bars) ist rolling(50) sehr träge.
    # Granularer Ansatz: dynamisches Fenster + EWMA-Alternative.
    n = len(pdf)

    # Fensterwahl: ca. 15–25% der Daten, begrenzt
    win = int(max(10, min(24, round(n * 0.20))))  # z.B. 84*0.2 ~ 17
    eps = 1e-9

    # Option: EWMA ist meist stabiler als rolling mean, reagiert schneller auf Regimewechsel
    use_ewm = True

    if use_ewm:
        span = max(8, min(30, win))  # EWM-Span in einem sinnvollen Bereich
        vol_base = vol.ewm(span=span, adjust=False, min_periods=1).mean()
        doi_base = d_oi.ewm(span=span, adjust=False, min_periods=1).mean()
    else:
        vol_base = vol.rolling(win, min_periods=1).mean()
        doi_base = d_oi.rolling(win, min_periods=1).mean()

    # Verhältnis-Normalisierung (dimensionslos)
    vol_n = (vol / (vol_base + eps))
    doi_n = (d_oi / (doi_base + eps))

    # Soft-Cap statt hartem clip(0,5): erhält Struktur, begrenzt aber Ausreißer
    #   cap = 10 ist bewusst größer als 5 -> erlaubt Differenzierung im mittleren Bereich
    cap = 10.0
    vol_n = vol_n.clip(lower=0.0, upper=cap)
    doi_n = doi_n.clip(lower=0.0, upper=cap)

    # Optionale Kompression (sehr hilfreich): sqrt reduziert Dominanz extremer Spikes
    # Dadurch entstehen häufiger "nahe" Zonen, statt dass alles in ein entferntes Band wandert.
    vol_n = np.sqrt(vol_n)
    doi_n = np.sqrt(doi_n)

    weights = (doi_n ** oi_weight_power) * (vol_n ** vol_weight_power)
    weights = weights.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    # Wenn Summe 0 -> neutrales Gewicht
    if float(weights.sum()) <= 0.0:
        weights[:] = 1.0

    closes = pdf["close"].astype(float).to_numpy()

    w = weights.to_numpy()

    # ------------------------------------------------------------------
    # 7) LIQUIDATION RISK ACCUMULATION
    # ------------------------------------------------------------------
    long_risk = np.zeros_like(levels)
    short_risk = np.zeros_like(levels)

    def price_to_idx(p: np.ndarray) -> np.ndarray:
        return np.clip(((p - low) / span * (len(levels) - 1)).astype(int), 0, len(levels) - 1)

    for close_i, wi in zip(closes, w):
        if wi <= 0:
            continue

        # Entry density um den Entry/Close (proxy für Position build-up)
        entry_density = _gaussian(levels, close_i, entry_sigma) * wi
        if entry_density.sum() <= 0:
            continue

        for lev in leverage_buckets:
            if lev <= 1:
                continue

            # WICHTIG: liquidation levels vom Entry (close_i), nicht von levels ableiten
            liq_long = close_i * (1.0 - 1.0 / lev)
            liq_short = close_i * (1.0 + 1.0 / lev)

            idx_long = price_to_idx(np.array([liq_long], dtype=float))[0]
            idx_short = price_to_idx(np.array([liq_short], dtype=float))[0]

            # Entry density "schiebt" Masse auf den Liquidationspreis
            # (du kannst optional lev-Scaling später verändern)
            sigma_liq = max(0.0025 * close_i, entry_sigma * 0.8)  # ca. 0.25% vom Preis oder entry_sigma
            liq_density_long = _gaussian(levels, liq_long, sigma_liq) * float(entry_density.sum())
            liq_density_short = _gaussian(levels, liq_short, sigma_liq) * float(entry_density.sum())

            long_risk += liq_density_long * long_bias_factor / lev
            short_risk += liq_density_short * short_bias_factor / lev

    # ------------------------------------------------------------------
    # 8) NEAR-SPOT WEIGHTING (Daily relevance emphasis) – granular
    #     (WICHTIG: erst nach der Befüllung anwenden)
    # ------------------------------------------------------------------
    dist_pct = np.abs(levels - current_price) / (current_price + 1e-9)
    near_scale = 0.035  # 3.5% (Daily)
    floor = 0.15
    near_w = floor + (1.0 - floor) * np.exp(-dist_pct / near_scale)

    long_risk *= near_w
    short_risk *= near_w

    # Debug: wie viel Masse liegt innerhalb +/-2%, +/-5%, +/-10%?
    dist = np.abs(levels - current_price) / (current_price + 1e-9)

    def _mass(r: np.ndarray):
        tot = float(r.sum()) + 1e-9
        m2 = float(r[dist <= 0.02].sum()) / tot
        m5 = float(r[dist <= 0.05].sum()) / tot
        m10 = float(r[dist <= 0.10].sum()) / tot
        return m2, m5, m10

    m2L, m5L, m10L = _mass(long_risk)
    m2S, m5S, m10S = _mass(short_risk)
    print("LIQ MASS long  (<=2/5/10%):", m2L, m5L, m10L)
    print("LIQ MASS short (<=2/5/10%):", m2S, m5S, m10S)

    # ------------------------------------------------------------------
    # 8b) LIQUIDITY CONSUMPTION (path-based, uses candle high/low)
    #     Idee: Wenn ein Level im Lookback bereits "gesweept" wurde,
    #     sinkt seine Relevanz und baut sich mit der Zeit wieder auf.
    # ------------------------------------------------------------------
    highs = pdf["high"].astype(float).to_numpy()
    lows = pdf["low"].astype(float).to_numpy()

    # Parameter (gute Defaults für 2h/7d)
    consumption_strength = 0.65  # wie stark 1 Sweep die Zone reduziert
    recency_half_life_bars = 18  # ~36h bei 2h Candles; je kleiner, desto schneller "vergisst" das Modell
    min_floor = 0.15  # Zone verschwindet nicht komplett (Residual)

    # Precompute: pro Level -> letzter Sweep-Barindex + Touchcount
    # Short: swept wenn high >= level
    # Long: swept wenn low <= level

    short_last = np.full(len(levels), -1, dtype=int)
    long_last = np.full(len(levels), -1, dtype=int)
    short_touches = np.zeros(len(levels), dtype=int)
    long_touches = np.zeros(len(levels), dtype=int)

    # Naiv O(N_levels * N_bars) ist bei 1200*84 ok.
    # Wenn du später 5000 Levels willst, optimieren wir das mit Sort/scan.
    for j, lvl in enumerate(levels):
        s_idx = np.where(highs >= lvl)[0]
        if s_idx.size > 0:
            short_last[j] = int(s_idx[-1])
            short_touches[j] = int(s_idx.size)

        l_idx = np.where(lows <= lvl)[0]
        if l_idx.size > 0:
            long_last[j] = int(l_idx[-1])
            long_touches[j] = int(l_idx.size)

    # Recency decay: je älter der letzte Sweep, desto weniger Abbau (Rebuild)
    # age = Bars seit letztem Sweep; nie gesweept => age = +inf -> factor=1
    n_bars = len(pdf)

    def _recency_factor(last_idx: np.ndarray) -> np.ndarray:
        age = np.where(last_idx >= 0, (n_bars - 1) - last_idx, 10 ** 9).astype(float)
        # half-life -> exp(-ln2 * age / half_life)
        return np.exp(-np.log(2.0) * (age / (recency_half_life_bars + 1e-9)))

    short_rec = _recency_factor(short_last)
    long_rec = _recency_factor(long_last)

    # Touch decay: mehr Sweeps => stärkerer Abbau
    # exp(-strength * touches) -> bei touches=0 => 1.0
    short_touch_decay = np.exp(-consumption_strength * short_touches.astype(float))
    long_touch_decay = np.exp(-consumption_strength * long_touches.astype(float))

    # Gesamter Consumption-Faktor:
    # - wenn kürzlich gesweept: recency nahe 1 -> decay wirkt stark
    # - wenn lange her: recency klein -> decay wirkt kaum (Zone "rebuild")
    short_consumption = min_floor + (1.0 - min_floor) * (1.0 - short_rec * (1.0 - short_touch_decay))
    long_consumption = min_floor + (1.0 - min_floor) * (1.0 - long_rec * (1.0 - long_touch_decay))

    short_risk *= short_consumption
    long_risk *= long_consumption

    # optional: Debug-Metriken in attrs/meta schreiben
    meta["consumption"] = {
        "mode": "path_based_highlow",
        "strength": float(consumption_strength),
        "half_life_bars": int(recency_half_life_bars),
        "min_floor": float(min_floor),
        "short_touched_share": float((short_touches > 0).mean()),
        "long_touched_share": float((long_touches > 0).mean()),
    }

    # ------------------------------------------------------------------
    # 9) SMOOTH + NORMALIZE
    # ------------------------------------------------------------------
    long_s = pd.Series(long_risk).ewm(span=smooth_ema_span, adjust=False).mean().to_numpy()
    short_s = pd.Series(short_risk).ewm(span=smooth_ema_span, adjust=False).mean().to_numpy()

    def _norm(a: np.ndarray) -> np.ndarray:
        m = float(a.max())
        return a if m <= 0 else a / m

    long_n = _norm(long_s)
    short_n = _norm(short_s)

    # ------------------------------------------------------------------
    # 9) RETURN
    # ------------------------------------------------------------------
    meta.update({
        "current_price": current_price,
        "atr_last": atr_last,
        "entry_sigma": entry_sigma,
        "liq_sigma": liq_sigma,
        "funding_bias": funding_bias,
        "bias_scaled": bias_scaled,
        "oi_source_period": open_interest_df.attrs.get("source_period"),
        "level_span_pct": level_span_pct,
        "n_levels": n_levels,
        "lookback_bars": lookback_bars,
        "leverage_buckets": list(leverage_buckets),
    })
    return {
        "levels": levels,
        "long_risk": long_n,
        "short_risk": short_n,
        "meta": meta,
        "internal": {
            "oi_series": oi_series,  # pd.Series aligned to price window timestamps
        }
    }



def extract_risk_peaks(levels: np.ndarray, risk: np.ndarray, top_n: int = 8, min_sep_pct: float = 0.004) -> list[dict]:
    """
    Extract peak zones from a risk curve:
      - greedy peak pick
      - enforce minimum separation in price space
    Returns: [{price, intensity}]
    """
    if levels.size == 0 or risk.size == 0:
        return []

    # Candidate indices sorted by intensity desc
    idxs = np.argsort(risk)[::-1]
    selected = []
    min_sep = float(levels[-1] - levels[0]) * min_sep_pct  # separation in absolute price terms

    for i in idxs:
        p = float(levels[i])
        v = float(risk[i])
        if v <= 0:
            break

        if all(abs(p - s["price"]) >= min_sep for s in selected):
            selected.append({"price": p, "intensity": v})
            if len(selected) >= top_n:
                break

    # sort by price for readability
    return sorted(selected, key=lambda x: x["price"])

