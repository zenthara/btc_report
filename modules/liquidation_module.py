from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
from modules.ModuleReport import ModuleReport
from utils.env_utils import bars_from_days, LIQ_LOOKBACK_DAYS, LIQ_TF, SYMBOL
from utils.report_utils import save_html_report, save_fig_png
from utils.indicators import (
    compute_liquidation_risk_map,
    extract_risk_peaks,
    compute_liquidation_confidence_score,
)
from utils.ai_utils import generate_liquidation_interpretation

# wir nutzen bestehende Fetcher – keine neuen utils nötig
from utils.data_fetcher import (
    fetch_binance_open_interest_hist,
    fetch_binance_funding_rate,
    fetch_btc_price, fetch_btc_futures_ohlcv,
)


@dataclass
class LiquidationModuleConfig:
    liq_price_timeframe: str = "2h"
    liq_oi_period: str = "2h"
    lookback_days: int = 7

    # enger + granularer
    level_span_pct: float = 0.08  # statt 0.15
    n_levels: int = 1200  # statt 420

    leverage_buckets: tuple[int, ...] = (5, 8, 10, 12, 15, 20, 25, 33, 50, 75, 100)

    peaks_top_n: int = 10  # mehr Peaks, danach im Report begrenzen
    peaks_min_sep_pct: float = 0.010  # statt 0.02 (näher beieinander erlauben)

    line_max_width: int = 7
    line_min_width: int = 1


class LiquidationModule(ModuleReport):
    """
    LiquidationModule mit eigenen Daten:
    - lädt modul-spezifische BTC-Candles (ideal: 2h, 7 Tage)
    - lädt modul-spezifisches Open Interest (2h, 7 Tage)
    - lädt Funding (limit-basiert; wird zeitlich gematcht)

    User-Report: Deutsch, 1 Block, Chart PNG im selben Ordner wie HTML.
    AI-Report: kompakt + AI-Interpretation (JSON) + token-armer Short-Text.
    """

    def __init__(self, data: dict, cfg: LiquidationModuleConfig | None = None):
        super().__init__(data)
        self.cfg = cfg or LiquidationModuleConfig()

    # -----------------------------
    # Modul-spezifischer Datenload
    # -----------------------------

    def _get_symbol_futures(self) -> str:
        # Best effort: benutze vorhandene project keys, sonst ENV
        sym = self.data.get("symbol_futures") or self.data.get("symbol") or self.data.get("futures_symbol")
        if sym:
            return str(sym)

        # falls du env_utils nutzt
        try:
            from utils.env_utils import SYMBOL_FUTURES  # type: ignore
            return str(SYMBOL_FUTURES)
        except Exception:
            # konservativer Default
            return "BTCUSDT"

    def _ensure_liq_data(self) -> None:
        """
        Lädt modul-spezifische Daten (Futures-first):
          - Futures OHLCV (Binance USDT-M Perp) für Preis/Levels
          - Open Interest (USDT-M Futures)
          - Funding (USDT-M Futures)
        """
        from utils.env_utils import LIQ_TF, LIQ_LOOKBACK_DAYS, bars_from_days as _bars_from_days

        tf = LIQ_TF
        days = LIQ_LOOKBACK_DAYS
        bars = _bars_from_days(days, tf)

        # Futures Symbol für OI/Funding bleibt "BTCUSDT" (REST)
        symbol_fut_rest = self._get_symbol_futures()  # z.B. "BTCUSDT"

        # 1) Futures OHLCV (ccxt USDT-M)
        df_price = fetch_btc_futures_ohlcv(
            symbol=os.getenv("SYMBOL_FUTURES_CCXT", "BTC/USDT:USDT"),
            timeframe=tf,
            limit=bars,
        )
        if df_price is None or len(df_price) == 0:
            raise ValueError("fetch_btc_futures_ohlcv returned empty data for LiquidationModule")

        df_price = df_price.sort_values("timestamp").tail(bars).reset_index(drop=True)
        self.data["btc_price_liq"] = df_price

        # 2) Open Interest (REST, period muss Binance-Period sein -> 4h ist erlaubt)
        df_oi = fetch_binance_open_interest_hist(
            symbol=symbol_fut_rest,
            period=tf,
            limit=bars,
        )
        if df_oi is None or len(df_oi) == 0:
            raise ValueError("fetch_binance_open_interest_hist returned empty data for LiquidationModule")

        df_oi = df_oi.sort_values("timestamp").tail(bars).reset_index(drop=True)
        self.data["open_interest_liq"] = df_oi

        # 3) Funding (Event-basiert)
        df_f = fetch_binance_funding_rate(symbol_fut_rest, limit=800)
        if df_f is None or len(df_f) == 0:
            raise ValueError("fetch_binance_funding_rate returned empty data for LiquidationModule")

        df_f = df_f.sort_values("timestamp").reset_index(drop=True)
        # grob auf Preisfenster schneiden
        try:
            t_min = df_price["timestamp"].iloc[0]
            df_f = df_f[df_f["timestamp"] >= t_min].reset_index(drop=True)
        except Exception:
            pass

        self.data["funding_rate_liq"] = df_f

    def _get_price_df(self) -> pd.DataFrame:
        self._ensure_liq_data()
        df = self.data.get("btc_price_liq")
        if df is None or len(df) == 0:
            raise ValueError("btc_price_liq missing/empty (LiquidationModule data load failed)")

        required = {"timestamp", "open", "high", "low", "close", "volume"}
        if not required.issubset(set(df.columns)):
            raise ValueError(f"btc_price_liq hat falsche Spalten. Missing={sorted(required - set(df.columns))}")
        return df.copy()

    def _get_oi_df(self) -> pd.DataFrame:
        self._ensure_liq_data()
        df = self.data.get("open_interest_liq")
        if df is None or len(df) == 0:
            raise ValueError("open_interest_liq missing/empty")
        if "timestamp" not in df.columns or "sumOpenInterest" not in df.columns:
            raise ValueError("open_interest_liq muss ['timestamp','sumOpenInterest'] enthalten")
        return df.copy()

    def _get_funding_df(self) -> pd.DataFrame | None:
        self._ensure_liq_data()
        df = self.data.get("funding_rate_liq")
        if df is None or len(df) == 0:
            return None
        if "timestamp" not in df.columns or "fundingRate" not in df.columns:
            raise ValueError("funding_rate_liq muss ['timestamp','fundingRate'] enthalten")
        return df.copy()

    # -----------------------------
    # AI Report
    # -----------------------------
    def generate_ai_report(self) -> dict:
        tf = LIQ_TF
        days = LIQ_LOOKBACK_DAYS
        bars = bars_from_days(days, tf)

        price_df = self._get_price_df()
        oi_df = self._get_oi_df()
        funding_df = self._get_funding_df()

        rm = compute_liquidation_risk_map(
            price_df=price_df,
            open_interest_df=oi_df,
            funding_df=funding_df,
            lookback_bars=min(len(price_df), bars),
            level_span_pct=self.cfg.level_span_pct,
            n_levels=self.cfg.n_levels,
            leverage_buckets=self.cfg.leverage_buckets,
        )

        levels = rm["levels"]
        long_risk = rm["long_risk"]
        short_risk = rm["short_risk"]
        meta = rm.get("meta", {}) or {}
        cp = float(meta.get("current_price", float(price_df["close"].iloc[-1])))

        above_mask = levels >= cp
        below_mask = levels < cp

        short_peaks = extract_risk_peaks(
            levels[above_mask], short_risk[above_mask],
            top_n=self.cfg.peaks_top_n, min_sep_pct=self.cfg.peaks_min_sep_pct
        )
        long_peaks = extract_risk_peaks(
            levels[below_mask], long_risk[below_mask],
            top_n=self.cfg.peaks_top_n, min_sep_pct=self.cfg.peaks_min_sep_pct
        )

        # ----------------------------------------------------------
        # Risk mass diagnostics (sanity metrics)
        # ----------------------------------------------------------
        dist = np.abs(levels - cp) / (cp + 1e-9)

        def _mass(r: np.ndarray) -> dict:
            tot = float(r.sum()) + 1e-9
            return {
                "within_2pct": float(r[dist <= 0.02].sum()) / tot,
                "within_5pct": float(r[dist <= 0.05].sum()) / tot,
                "within_10pct": float(r[dist <= 0.10].sum()) / tot,
            }

        mass_long = _mass(long_risk)
        mass_short = _mass(short_risk)

        # ----------------------------------------------------------
        # Imbalance
        # ----------------------------------------------------------
        short_mass = float(np.trapz(short_risk[above_mask], levels[above_mask])) if above_mask.any() else 0.0
        long_mass = float(np.trapz(long_risk[below_mask], levels[below_mask])) if below_mask.any() else 0.0
        denom = short_mass + long_mass + 1e-9
        imbalance = (short_mass - long_mass) / denom

        if imbalance > 0.15:
            dominant = "short_liquidations_above"
            regime_hint = "short_squeeze_prone"
        elif imbalance < -0.15:
            dominant = "long_liquidations_below"
            regime_hint = "long_squeeze_prone"
        else:
            dominant = "balanced"
            regime_hint = "mixed"

        # ----------------------------------------------------------
        # Confidence
        # ----------------------------------------------------------
        oi_series = rm.get("internal", {}).get("oi_series") if isinstance(rm, dict) else None
        conf = compute_liquidation_confidence_score(
            levels=levels,
            long_risk=long_risk,
            short_risk=short_risk,
            oi_series=oi_series,
        )
        confidence = float(conf.get("confidence", 0.0))
        confidence_notes = (conf.get("notes", []) or [])[:3]

        # ----------------------------------------------------------
        # Nearest zone helpers
        # ----------------------------------------------------------
        def _nearest_zone_price(zones: list[dict], above: bool) -> float | None:
            if not zones:
                return None
            if above:
                cand = [z for z in zones if float(z["price"]) >= cp]
                if not cand:
                    return None
                return float(min(cand, key=lambda z: float(z["price"]) - cp)["price"])
            else:
                cand = [z for z in zones if float(z["price"]) < cp]
                if not cand:
                    return None
                return float(max(cand, key=lambda z: float(z["price"]))["price"])

        def _pct(p: float | None) -> float | None:
            if p is None or cp <= 0:
                return None
            return 100.0 * (p - cp) / cp

        nearest_short_price = _nearest_zone_price(short_peaks, above=True)
        nearest_long_price = _nearest_zone_price(long_peaks, above=False)
        nearest_short_pct = _pct(nearest_short_price)
        nearest_long_pct = _pct(nearest_long_price)

        # ----------------------------------------------------------
        # Peak clustering into "bands"
        # ----------------------------------------------------------
        def _cluster_peaks(peaks: list[dict], cluster_sep_pct: float, direction: str) -> list[dict]:
            if not peaks:
                return []

            pts = sorted(
                [{"price": float(p["price"]), "intensity": float(p["intensity"])} for p in peaks],
                key=lambda x: x["price"]
            )

            bands: list[list[dict]] = []
            cur: list[dict] = [pts[0]]

            for p in pts[1:]:
                prev = cur[-1]["price"]
                if abs(p["price"] - prev) / (prev + 1e-9) <= cluster_sep_pct:
                    cur.append(p)
                else:
                    bands.append(cur)
                    cur = [p]
            bands.append(cur)

            out = []
            for b in bands:
                total = float(sum(x["intensity"] for x in b)) + 1e-12
                center = float(sum(x["price"] * x["intensity"] for x in b) / total)
                low = float(min(x["price"] for x in b))
                high = float(max(x["price"] for x in b))
                out.append({
                    "direction": direction,
                    "center": round(center, 2),
                    "low": round(low, 2),
                    "high": round(high, 2),
                    "count": int(len(b)),
                    "total_intensity": round(float(total), 4),
                })

            out.sort(key=lambda x: float(x["total_intensity"]), reverse=True)
            return out

        cluster_sep_pct = 0.002
        short_bands = _cluster_peaks(short_peaks[:12], cluster_sep_pct, "short")
        long_bands = _cluster_peaks(long_peaks[:12], cluster_sep_pct, "long")

        # ----------------------------------------------------------
        # Band sweep status from candle highs/lows
        # ----------------------------------------------------------
        hi_max = float(price_df["high"].astype(float).max())
        lo_min = float(price_df["low"].astype(float).min())

        def _band_status(b: dict, direction: str) -> dict:
            lo = float(b.get("low"))
            hi = float(b.get("high"))
            if direction == "short":
                swept = hi_max >= lo
            else:
                swept = lo_min <= hi
            return {
                "center": b.get("center"),
                "low": b.get("low"),
                "high": b.get("high"),
                "total_intensity": b.get("total_intensity"),
                "status": "swept" if swept else "active",
            }

        short_bands_status = [_band_status(b, "short") for b in short_bands[:6]]
        long_bands_status = [_band_status(b, "long") for b in long_bands[:6]]

        # ----------------------------------------------------------
        # LLM interpretation input (compact but sufficient)
        # ----------------------------------------------------------
        values_for_llm = {
            "aktueller_preis": round(cp, 2),
            "dominantes_risiko": dominant,
            "imbalance_score": round(float(imbalance), 4),
            "confidence": round(confidence, 4),
            "confidence_notes": confidence_notes,
            "funding_bias": round(float(meta.get("funding_bias", 0.0)), 8),
            "oi_source_period": meta.get("oi_source_period"),
            "naechste_short_zone_pct": None if nearest_short_pct is None else round(float(nearest_short_pct), 3),
            "naechste_long_zone_pct": None if nearest_long_pct is None else round(float(nearest_long_pct), 3),
            "naechste_short_zone_preis": None if nearest_short_price is None else round(float(nearest_short_price), 2),
            "naechste_long_zone_preis": None if nearest_long_price is None else round(float(nearest_long_price), 2),
            "risk_mass_long_within_5pct": round(float(mass_long["within_5pct"]), 4),
            "risk_mass_short_within_5pct": round(float(mass_short["within_5pct"]), 4),
            "short_bands_top": short_bands[:4],
            "long_bands_top": long_bands[:4],
        }

        interpretation = generate_liquidation_interpretation(values_for_llm)
        plausibel_txt = "plausibel" if interpretation.get("plausibel", True) else "fraglich"
        interpretation_text_short = (
            f"{plausibel_txt}; regime={interpretation.get('regime', '')}; "
            f"conf={confidence:.2f}; imb={imbalance:.2f}; "
            f"nearS={None if nearest_short_pct is None else round(nearest_short_pct, 2)}%; "
            f"nearL={None if nearest_long_pct is None else round(nearest_long_pct, 2)}%; "
            f"fazit={str(interpretation.get('fazit', ''))[:200]}"
        )

        # ----------------------------------------------------------
        # Konventionskonformer Report (ohne Legacy / ohne Top-Level Spiegel)
        # ----------------------------------------------------------
        report = {
            "module_meta": {
                "name": "LiquidationModule",
                "version": "1.0",
                "generated_at": pd.Timestamp.utcnow().isoformat(),
                "timeframe": f"{days}d @ {tf}",
                "data_quality": {
                    "source": "binance_usdt_perp",
                    "outlier_flag": False,
                    "missing_ratio": None,
                },
            },

            "facts": [
                {"key": "close_last", "value": round(cp, 2), "unit": "USD"},
                {"key": "funding_bias", "value": round(float(meta.get("funding_bias", 0.0)), 8)},
                {"key": "oi_source_period", "value": meta.get("oi_source_period")},
            ],

            "features": [
                {"key": "liq_imbalance_score", "value": round(float(imbalance), 4)},
                {"key": "risk_mass_long_within_2pct", "value": round(float(mass_long["within_2pct"]), 6)},
                {"key": "risk_mass_long_within_5pct", "value": round(float(mass_long["within_5pct"]), 6)},
                {"key": "risk_mass_long_within_10pct", "value": round(float(mass_long["within_10pct"]), 6)},
                {"key": "risk_mass_short_within_2pct", "value": round(float(mass_short["within_2pct"]), 6)},
                {"key": "risk_mass_short_within_5pct", "value": round(float(mass_short["within_5pct"]), 6)},
                {"key": "risk_mass_short_within_10pct", "value": round(float(mass_short["within_10pct"]), 6)},

                # User-Report braucht "nearest_zones" als Struktur (wie vorher)
                {
                    "key": "nearest_zones",
                    "value": {
                        "short_price": None if nearest_short_price is None else round(float(nearest_short_price), 2),
                        "short_pct": None if nearest_short_pct is None else round(float(nearest_short_pct), 4),
                        "long_price": None if nearest_long_price is None else round(float(nearest_long_price), 2),
                        "long_pct": None if nearest_long_pct is None else round(float(nearest_long_pct), 4),
                    },
                },

                # Chart braucht Bänder (low/high) – das ist ein Feature, keine Redundanz
                {
                    "key": "liquidation_bands",
                    "value": {
                        "short": short_bands[:6],
                        "long": long_bands[:6],
                    },
                    "window": f"{days}d",
                    "method": "cluster_peaks",
                },
            ],

            "signals": [
                {
                    "key": "dominant_liquidation_side",
                    "value": dominant,
                    "confidence": round(float(confidence), 4),
                    "rationale_de": "Vergleich der integrierten Risikomasse oberhalb vs. unterhalb des Spotpreises.",
                },
                {"key": "squeeze_regime_hint", "value": regime_hint},
                {
                    "key": "band_status",
                    "value": {
                        "short": short_bands_status,
                        "long": long_bands_status,
                    },
                },
            ],

            "text": {
                "summary_de": interpretation_text_short,
                "interpretation_de": interpretation,  # Dict (wie vorher)
            },

            "raw": {
                "data_scope": {
                    "liq_price_timeframe": tf,
                    "liq_oi_period": tf,
                    "lookback_days": days,
                    "bars": bars,
                },
                "confidence_notes": confidence_notes,
                "meta": {
                    "lookback_bars": int(meta.get("lookback_bars", min(len(price_df), bars))),
                    "level_span_pct": float(meta.get("level_span_pct", self.cfg.level_span_pct)),
                    "leverage_buckets": meta.get("leverage_buckets", list(self.cfg.leverage_buckets)),
                    "consumption": meta.get("consumption"),
                },
                "high_risk_zones_raw": {
                    "short": [{"price": round(float(z["price"]), 2), "intensity": round(float(z["intensity"]), 4)} for z
                              in short_peaks[:8]],
                    "long": [{"price": round(float(z["price"]), 2), "intensity": round(float(z["intensity"]), 4)} for z
                             in long_peaks[:8]],
                },
            },
        }

        return report

    # -----------------------------
    # User Report (DE, 1 Block, PNG neben HTML)
    # -----------------------------

    def generate_user_report(self) -> str:
        """
        User-Report (DE), 1 Block:
        - Candlestick
        - Liquidations-BÄNDER als Rechtecke (Heatmap-ähnlich)
        - Wenn Band im Lookback bereits per High/Low gesweept wurde: weniger Opacity
        """
        tf = LIQ_TF
        days = LIQ_LOOKBACK_DAYS
        bars = bars_from_days(days, tf)

        price_df = self._get_price_df().tail(bars).reset_index(drop=True)
        print(
            "LIQ FINAL WINDOW:",
            tf, days, bars,
            "| from", price_df["timestamp"].iloc[0],
            "to", price_df["timestamp"].iloc[-1],
        )

        ai = self.generate_ai_report()

        # -----------------------------
        # Konforme Access-Helper
        # -----------------------------
        def _get_fact(key: str, default=None):
            return next((f.get("value") for f in ai.get("facts", []) if f.get("key") == key), default)

        def _get_feature(key: str, default=None):
            return next((f.get("value") for f in ai.get("features", []) if f.get("key") == key), default)

        def _get_signal(key: str, default=None):
            return next((s for s in ai.get("signals", []) if s.get("key") == key), default)

        cp = float(_get_fact("close_last"))
        bands = _get_feature("liquidation_bands") or {}
        short_bands = (bands.get("short") or [])[:3]
        long_bands = (bands.get("long") or [])[:3]

        nearest = _get_feature("nearest_zones") or {}
        interp = ai.get("text", {}).get("interpretation_de", {}) or {}

        dominant_sig = _get_signal("dominant_liquidation_side") or {}
        dominant_risk = dominant_sig.get("value")
        confidence = dominant_sig.get("confidence")

        squeeze_hint_sig = _get_signal("squeeze_regime_hint") or {}
        regime_hint = squeeze_hint_sig.get("value")

        # Risiko-Masse (für HTML)
        risk_mass = {
            "long": {
                "within_2pct": _get_feature("risk_mass_long_within_2pct", "n/a"),
                "within_5pct": _get_feature("risk_mass_long_within_5pct", "n/a"),
                "within_10pct": _get_feature("risk_mass_long_within_10pct", "n/a"),
            },
            "short": {
                "within_2pct": _get_feature("risk_mass_short_within_2pct", "n/a"),
                "within_5pct": _get_feature("risk_mass_short_within_5pct", "n/a"),
                "within_10pct": _get_feature("risk_mass_short_within_10pct", "n/a"),
            },
        }

        # Meta-Facts (für HTML)
        meta = {
            "funding_bias": _get_fact("funding_bias"),
            "oi_source_period": _get_fact("oi_source_period"),
            "regime_hint": regime_hint,
        }

        scope = (ai.get("raw", {}) or {}).get("data_scope", {}) or {}

        # Zeitachse
        if not pd.api.types.is_datetime64_any_dtype(price_df["timestamp"]):
            t = pd.to_datetime(price_df["timestamp"], unit="ms", utc=True)
        else:
            t = price_df["timestamp"]

        hi_max = float(price_df["high"].astype(float).max())
        lo_min = float(price_df["low"].astype(float).min())

        x0 = t.iloc[0]
        x1 = t.iloc[-1]

        # Candles
        fig = go.Figure(
            data=[
                go.Candlestick(
                    x=t,
                    open=price_df["open"],
                    high=price_df["high"],
                    low=price_df["low"],
                    close=price_df["close"],
                    name="BTC",
                )
            ]
        )

        # --- Band-Layer ---
        def _band_opacity(base: float, swept: bool) -> float:
            return base * (0.18 if swept else 1.0)

        def _is_swept_short(b: dict) -> bool:
            low = float(b.get("low", 0.0))
            return hi_max >= low

        def _is_swept_long(b: dict) -> bool:
            high = float(b.get("high", 0.0))
            return lo_min <= high

        base_op = 0.45

        for b in short_bands:
            swept = _is_swept_short(b)
            y0 = float(b["low"])
            y1 = float(b["high"])
            fig.add_shape(
                type="rect",
                x0=x0, x1=x1,
                y0=y0, y1=y1,
                fillcolor=f"rgba(220,50,50,{_band_opacity(base_op, swept)})",
                line=dict(width=0),
                layer="above",
            )

        for b in long_bands:
            swept = _is_swept_long(b)
            y0 = float(b["low"])
            y1 = float(b["high"])
            fig.add_shape(
                type="rect",
                x0=x0, x1=x1,
                y0=y0, y1=y1,
                fillcolor=f"rgba(50,160,80,{_band_opacity(base_op, swept)})",
                line=dict(width=0),
                layer="above",
            )

        # Spot-Linie
        fig.add_shape(
            type="line",
            x0=x0, x1=x1,
            y0=cp, y1=cp,
            line=dict(color="rgba(120,120,120,0.7)", width=1, dash="dot"),
            layer="above",
        )

        fig.update_layout(
            title="BTC Futures – Modellierte Liquidations-Risiko-Zonen (Bänder)",
            xaxis_title="Zeit",
            yaxis_title="Preis",
            height=650,
            margin=dict(l=40, r=20, t=60, b=40),
            showlegend=False,
        )

        chart_path = save_fig_png(fig, "liquidation_risk_bands", "reports/user_reports/")

        # -----------------------------
        # HTML Text (wie vorher, nur Datenquellen konform)
        # -----------------------------
        def _fmt_price(x: float | None) -> str:
            if x is None:
                return "n/a"
            return f"{float(x):,.0f}".replace(",", "'")

        def _fmt_pct(x: float | None) -> str:
            if x is None:
                return "n/a"
            return f"{float(x):.2f}%"

        def _band_line(b: dict, swept: bool) -> str:
            c = _fmt_price(b.get("center"))
            lo = _fmt_price(b.get("low"))
            hi = _fmt_price(b.get("high"))
            try:
                pct = 100.0 * (float(b.get("center")) - cp) / (cp + 1e-9)
                pct_s = _fmt_pct(pct)
            except Exception:
                pct_s = "n/a"
            status = "bereits gesweept (abgeschwächt)" if swept else "aktiv"
            return f"<li><b>{c}</b> (Band: {lo}–{hi}, Abstand: {pct_s}, Status: {status})</li>"

        short_html = "<ul>" + "".join([_band_line(b, _is_swept_short(b)) for b in
                                       short_bands]) + "</ul>" if short_bands else "<p>Keine klaren Short-Bänder.</p>"
        long_html = "<ul>" + "".join([_band_line(b, _is_swept_long(b)) for b in
                                      long_bands]) + "</ul>" if long_bands else "<p>Keine klaren Long-Bänder.</p>"

        plausibel = "Ja" if interp.get("plausibel", True) else "Eher nein"
        plausi_gruende = interp.get("plausibilitaet_gruende", []) or []
        hinweise = interp.get("hinweise", []) or []

        plausi_html = "<ul>" + "".join([f"<li>{g}</li>" for g in plausi_gruende[
                                                                 :3]]) + "</ul>" if plausi_gruende else "<p>Keine spezifischen Einwände.</p>"
        hinweise_html = "<ul>" + "".join(
            [f"<li>{h}</li>" for h in hinweise[:4]]) + "</ul>" if hinweise else "<p>Keine zusätzlichen Hinweise.</p>"

        rm_long = risk_mass.get("long", {}) or {}
        rm_short = risk_mass.get("short", {}) or {}

        text_html = f"""
        <div>
          <p>
            <b>Legende:</b> Rote Bänder oberhalb = geschätzte Short-Liquidations-Cluster, grüne Bänder unterhalb = geschätzte Long-Liquidations-Cluster.
            Wenn ein Band im Lookback-Fenster bereits per Candle-High/Low berührt/überschritten wurde, wird es als <b>gesweept</b> markiert und visuell abgeschwächt.
            Das ist ein <b>Modell</b> (ex-ante), keine exakten Liquidationsdaten.
          </p>

          <h3>Datenfenster (modul-spezifisch)</h3>
            <ul>
              <li><b>Preis-Timeframe:</b> {scope.get("liq_price_timeframe", tf)}</li>
              <li><b>OI-Periode:</b> {scope.get("liq_oi_period", tf)}</li>
              <li><b>Lookback:</b> {scope.get("lookback_days", days)} Tage ({scope.get("bars", bars)} Bars)</li>
            </ul>

          <h3>Kennzahlen</h3>
          <ul>
            <li><b>Aktueller Preis:</b> {_fmt_price(cp)}</li>
            <li><b>Dominantes Risiko:</b> {dominant_risk}</li>
            <li><b>Imbalance-Score:</b> {_get_feature("liq_imbalance_score")}</li>
            <li><b>Confidence:</b> {confidence}</li>
            <li><b>Funding (letzter Wert):</b> {meta.get("funding_bias")}</li>
            <li><b>OI-Quelle/Periode:</b> {meta.get("oi_source_period")}</li>
          </ul>

          <h3>Sanity-Check: Risikomasse nahe am Spot</h3>
          <ul>
            <li><b>Long-Risk innerhalb ±2% / ±5% / ±10%:</b>
                {rm_long.get("within_2pct", "n/a")} / {rm_long.get("within_5pct", "n/a")} / {rm_long.get("within_10pct", "n/a")}
            </li>
            <li><b>Short-Risk innerhalb ±2% / ±5% / ±10%:</b>
                {rm_short.get("within_2pct", "n/a")} / {rm_short.get("within_5pct", "n/a")} / {rm_short.get("within_10pct", "n/a")}
            </li>
          </ul>

          <h3>Nächste Zonen (Bänder)</h3>
          <p><b>Nächste Short-Zone:</b> {_fmt_price(nearest.get("short_price"))} ({_fmt_pct(nearest.get("short_pct"))})</p>
          <p><b>Nächste Long-Zone:</b> {_fmt_price(nearest.get("long_price"))} ({_fmt_pct(nearest.get("long_pct"))})</p>

          <h4>Short-Bänder (oben)</h4>
          {short_html}

          <h4>Long-Bänder (unten)</h4>
          {long_html}

          <h3>AI-Interpretation (Plausibilitätscheck)</h3>
          <p><b>Plausibel?</b> {plausibel}</p>
          {plausi_html}
          <p><b>Regime:</b> {interp.get("regime", "")}</p>
          <p><b>Fazit:</b> {interp.get("fazit", "")}</p>

          <h4>Hinweise</h4>
          {hinweise_html}
        </div>
        """.strip()

        chart_texts = [{
            "title": "Liquidations-Risiko (modelliert)",
            "chart_path": chart_path,
            "text": text_html,
        }]

        return save_html_report("LiquidationModule", chart_texts)



