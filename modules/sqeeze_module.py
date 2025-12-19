from __future__ import annotations

from typing import Any, Dict, List, Tuple
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from modules.ModuleReport import ModuleReport
from utils.env_utils import SYMBOL, CANDLE_INTERVAL
from utils.report_utils import save_html_report, timestamped_filename
from utils.ai_utils import generate_chart_interpretation
from utils.timeframe_utils import tf_to_minutes


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SqueezeScores:
    short_score: int
    long_score: int
    dominant: str       # "short_squeeze" | "long_squeeze" | "neutral"
    confidence: str     # "low" | "medium" | "high"
    drivers: List[str]


# ---------------------------------------------------------------------------
# Module
# ---------------------------------------------------------------------------

class SqueezeModule(ModuleReport):

    MODULE_NAME = "SqueezeModule"

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------

    def generate_user_report(self) -> str:
        symbol = SYMBOL

        # Wichtig: zuerst AI-Report erzeugen (cached), damit die Interpretation identisch ist
        ai_report = self.generate_ai_report()
        ai_text = ai_report.get("text", {}).get("interpretation_de", "")

        price_df, funding_df, oi_df = self._get_inputs()

        merged = self._align_to_interval(
            price_df=price_df,
            funding_df=funding_df,
            oi_df=oi_df,
            interval=CANDLE_INTERVAL,
        )

        # chart shows full price window (e.g. 100 days)
        chart_df = merged

        # analysis window limited by OI/Funding availability
        analysis_df = self._trim_to_common_start(
            merged, cols=["close", "funding", "oi"]
        )

        # Deterministische Werte für die bestehenden HTML-Blöcke (wie vorher)
        metrics = self._compute_metrics(analysis_df) if not analysis_df.empty else {
            "close": float(chart_df["close"].iloc[-1]) if len(chart_df) else float("nan"),
            "ret_3u": float("nan"),
            "ret_7u": float("nan"),
            "funding_last": float("nan"),
            "funding_7u_mean": float("nan"),
            "funding_z_14u": float("nan"),
            "oi_last": float("nan"),
            "oi_7u_chg": float("nan"),
            "oi_z_14u": float("nan"),
            "realized_vol_7u": float("nan"),
        }
        scores = self._score(metrics) if not analysis_df.empty else SqueezeScores(
            short_score=50, long_score=50, dominant="neutral", confidence="low", drivers=[]
        )

        output_dir = "reports/user_reports"
        chart_paths = self._save_charts_png(
            chart_df, symbol=symbol, interval=CANDLE_INTERVAL, output_dir=output_dir
        )

        dominant_pill = self._dominant_pill(scores.dominant)

        chart_texts = [
            {
                "title": f"{symbol} Price ({CANDLE_INTERVAL})",
                "chart_path": chart_paths["price"],
                "text": self._price_text_html(metrics, scores, dominant_pill),
            },
            {
                "title": f"Funding Rate ({CANDLE_INTERVAL})",
                "chart_path": chart_paths["funding"],
                "text": self._funding_text_html(metrics, chart_df),
            },
            {
                "title": f"Open Interest ({CANDLE_INTERVAL})",
                "chart_path": chart_paths["oi"],
                "text": self._oi_text_html(metrics, chart_df),
            },
            {
                "title": "AI Interpretation (Squeeze Risk)",
                "chart_path": chart_paths["price"],
                "text": f"""
    <div class="interpretation-block">
      <h3>Interpretation</h3>
      <p>{ai_text}</p>
    </div>
    """,
            },
        ]

        return save_html_report(self.MODULE_NAME, chart_texts, output_dir)

    def generate_ai_report(self) -> dict:
        """
        Konventionskonformer AI-Report für SqueezeModule.
        Liefert facts/features/signals/text (Interpretation) + raw Debug.
        Cached, damit generate_user_report() + spätere generate_ai_report()-Calls
        keinen doppelten AI-Call auslösen.
        """
        # Cache: falls bereits erzeugt (z.B. weil generate_user_report zuerst lief)
        if getattr(self, "_ai_report_cache", None) is not None:
            return self._ai_report_cache  # type: ignore[attr-defined]

        symbol = SYMBOL

        price_df, funding_df, oi_df = self._get_inputs()
        merged = self._align_to_interval(
            price_df=price_df,
            funding_df=funding_df,
            oi_df=oi_df,
            interval=CANDLE_INTERVAL,
        )

        chart_df = merged

        analysis_df = self._trim_to_common_start(
            merged, cols=["close", "funding", "oi"]
        )
        if analysis_df.empty:
            report = {
                "module_meta": {
                    "name": self.MODULE_NAME,
                    "version": "1.0",
                    "generated_at": pd.Timestamp.utcnow().isoformat(),
                    "timeframe": CANDLE_INTERVAL,
                    "data_quality": {"source": "internal_merge", "missing_ratio": 1.0},
                },
                "text": {"summary_de": "Keine ausreichende Datenüberlappung für Squeeze-Analyse."},
                "error": "no_common_data_window",
            }
            self._ai_report_cache = report  # type: ignore[attr-defined]
            return report

        metrics = self._compute_metrics(analysis_df)
        scores = self._score(metrics)

        # Payload für LLM (token-sparsam, wie bisher)
        ai_values = self._build_ai_values_payload(
            symbol, metrics, scores, analysis_df
        )
        ai_values["coverage"] = self._coverage_info(chart_df)
        ai_values["chart_window"] = {
            "start": chart_df.index.min().isoformat(),
            "end": chart_df.index.max().isoformat(),
            "n_points": int(len(chart_df)),
        }
        ai_values["analysis_window"] = {
            "start": analysis_df.index.min().isoformat(),
            "end": analysis_df.index.max().isoformat(),
            "n_points": int(len(analysis_df)),
        }

        chart_type = f"SQUEEZE_{symbol.replace('/', '')}_{CANDLE_INTERVAL}"
        ai_text = generate_chart_interpretation(chart_type, ai_values)

        # Deterministische Kurz-Zusammenfassung
        if scores.dominant == "short_squeeze":
            summary_de = f"Erhöhtes Short-Squeeze-Risiko (Score {scores.short_score}/100, Confidence {scores.confidence})."
        elif scores.dominant == "long_squeeze":
            summary_de = f"Erhöhtes Long-Squeeze-Risiko (Score {scores.long_score}/100, Confidence {scores.confidence})."
        else:
            summary_de = f"Keine klare Dominanz (Long {scores.long_score}/100, Short {scores.short_score}/100, Confidence {scores.confidence})."

        # Konventionskonformer Report
        report = {
            "module_meta": {
                "name": self.MODULE_NAME,
                "version": "1.0",
                "generated_at": pd.Timestamp.utcnow().isoformat(),
                "timeframe": CANDLE_INTERVAL,
                "data_quality": {
                    "source": "btc_price + funding_rate + open_interest",
                    "missing_ratio": float(merged.isna().mean().mean()),
                    "outlier_flag": False,
                },
            },

            # Rohwerte / Snapshot
            "facts": [
                {"key": "close_last", "value": self._safe_float(metrics.get("close")), "unit": "USD"},
                {"key": "funding_last", "value": self._safe_float(metrics.get("funding_last")), "unit": "rate"},
                {"key": "oi_last", "value": self._safe_float(metrics.get("oi_last")), "unit": "contracts"},
            ],

            # deterministische Kennzahlen (vergleichbar)
            "features": [
                {"key": "return_3u", "value": self._safe_float(metrics.get("ret_3u")), "unit": "ratio", "window": "3u",
                 "method": "simple_return"},
                {"key": "return_7u", "value": self._safe_float(metrics.get("ret_7u")), "unit": "ratio", "window": "7u",
                 "method": "simple_return"},

                {"key": "funding_7u_mean", "value": self._safe_float(metrics.get("funding_7u_mean")), "unit": "rate",
                 "window": "7u", "method": "mean"},
                {"key": "funding_z_14u", "value": self._safe_float(metrics.get("funding_z_14u")), "unit": "zscore",
                 "window": "14u", "method": "zscore"},

                {"key": "oi_7u_chg", "value": self._safe_float(metrics.get("oi_7u_chg")), "unit": "ratio",
                 "window": "7u", "method": "pct_change"},
                {"key": "oi_z_14u", "value": self._safe_float(metrics.get("oi_z_14u")), "unit": "zscore",
                 "window": "14u", "method": "zscore(pct_change(oi))"},

                {"key": "vol_7u", "value": self._safe_float(metrics.get("realized_vol_7u")), "unit": "stdev",
                 "window": "7u", "method": "std(returns)"},
            ],

            # semantische Signale / Flags
            "signals": [
                {
                    "key": "squeeze_dominant",
                    "value": scores.dominant,  # short_squeeze | long_squeeze | neutral
                    "confidence": None,
                    "rationale_de": "Score-Heuristik aus Funding-ZScore, OI-ZScore und Leverage-Indizien.",
                },
                {"key": "squeeze_confidence", "value": scores.confidence},
                {"key": "squeeze_prob_long", "value": int(scores.long_score), "unit": "score_0_100"},
                {"key": "squeeze_prob_short", "value": int(scores.short_score), "unit": "score_0_100"},
                {"key": "squeeze_drivers", "value": (scores.drivers or [])[:6]},
            ],

            # Text: kurze Summary + AI-Interpretation
            "text": {
                "summary_de": summary_de,
                "interpretation_de": ai_text,
                "bullets_de": (scores.drivers or [])[:6],
            },

            # raw: Fenster/Coverage/Resolution – hilfreich für UI/Debug, optional
            "raw": {
                "symbol": symbol,
                "interval": CANDLE_INTERVAL,
                "chart_window": {
                    "start": chart_df.index.min().isoformat(),
                    "end": chart_df.index.max().isoformat(),
                    "n_points": int(len(chart_df)),
                },
                "analysis_window": {
                    "start": analysis_df.index.min().isoformat(),
                    "end": analysis_df.index.max().isoformat(),
                    "n_points": int(len(analysis_df)),
                },
                "data_resolution": {
                    "oi_source_period": analysis_df.attrs.get("oi_source_period"),
                    "funding_upsampled": bool(analysis_df.attrs.get("funding_upsampled", False)),
                },
                "coverage": ai_values.get("coverage"),
                "key_metrics": metrics,
                "scores": {
                    "long": scores.long_score,
                    "short": scores.short_score,
                    "dominant": scores.dominant,
                    "confidence": scores.confidence,
                    "drivers": (scores.drivers or [])[:10],
                },
            },
        }

        self._ai_report_cache = report  # type: ignore[attr-defined]
        return report

    # ---------------------------------------------------------------------
    # Input handling
    # ---------------------------------------------------------------------

    def _get_inputs(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        price_df = self.data.get("btc_price")
        funding_df = self.data.get("funding_rate")
        oi_df = self.data.get("open_interest")

        if price_df is None or funding_df is None or oi_df is None:
            raise ValueError("Missing required data for SqueezeModule")

        return price_df, funding_df, oi_df

    # ---------------------------------------------------------------------
    # Alignment
    # ---------------------------------------------------------------------

    def _align_to_interval(
        self,
        price_df: pd.DataFrame,
        funding_df: pd.DataFrame,
        oi_df: pd.DataFrame,
        interval: str,
    ) -> pd.DataFrame:

        price = self._ensure_dt_index(price_df)
        funding = self._ensure_dt_index(funding_df)
        oi = self._ensure_dt_index(oi_df)

        target_index = price["close"].resample(interval).last().dropna().index

        price_r = price["close"].resample(interval).last().reindex(target_index)

        upsample_funding = tf_to_minutes(interval) < tf_to_minutes("8h")
        if upsample_funding:
            funding_r = funding["fundingRate"].resample(interval).ffill()
        else:
            funding_r = funding["fundingRate"].resample(interval).mean()
        funding_r = funding_r.reindex(target_index)

        oi_r = oi["sumOpenInterest"].resample(interval).last().reindex(target_index)

        merged = pd.DataFrame(
            {"close": price_r, "funding": funding_r, "oi": oi_r},
            index=target_index,
        )

        merged.attrs["funding_upsampled"] = upsample_funding
        merged.attrs["oi_source_period"] = oi_df.attrs.get("source_period")

        return merged

    def _ensure_dt_index(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if not isinstance(df.index, pd.DatetimeIndex):
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.set_index("timestamp")
        return df.sort_index()

    def _trim_to_common_start(self, df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        starts = [df[c].first_valid_index() for c in cols]
        starts = [s for s in starts if s is not None]
        return df.loc[max(starts):].copy()

    def _coverage_info(self, chart_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Computes coverage starts for funding/oi relative to chart window.
        """

        def first_valid(col: str):
            idx = chart_df[col].first_valid_index()
            return idx.isoformat() if idx is not None else None

        start = chart_df.index.min().isoformat()
        end = chart_df.index.max().isoformat()

        return {
            "chart_start": start,
            "chart_end": end,
            "funding_start": first_valid("funding"),
            "oi_start": first_valid("oi"),
            "funding_upsampled": bool(chart_df.attrs.get("funding_upsampled", False)),
            "oi_source_period": chart_df.attrs.get("oi_source_period"),
        }

    # ---------------------------------------------------------------------
    # Metrics & Scoring
    # ---------------------------------------------------------------------

    def _compute_metrics(self, df: pd.DataFrame) -> Dict[str, float]:
        close = df["close"]
        funding = df["funding"]
        oi = df["oi"]

        returns = close.pct_change()

        return {
            "close": float(close.iloc[-1]),
            "ret_3u": float(close.pct_change(3).iloc[-1]),
            "ret_7u": float(close.pct_change(7).iloc[-1]),
            "funding_last": float(funding.iloc[-1]),
            "funding_7u_mean": float(funding.tail(7).mean()),
            "funding_z_14u": self._zscore(funding, 14),
            "oi_last": float(oi.iloc[-1]),
            "oi_7u_chg": float(oi.pct_change(7).iloc[-1]),
            "oi_z_14u": self._zscore(oi.pct_change(), 14),
            "realized_vol_7u": float(returns.tail(7).std()),
        }

    def _zscore(self, s: pd.Series, window: int) -> float:
        s = s.dropna()
        if len(s) < window:
            return float("nan")
        w = s.tail(window)
        return float((w.iloc[-1] - w.mean()) / w.std())

    def _score(self, m: Dict[str, float]) -> SqueezeScores:
        short = 50
        long = 50
        drivers = []

        if m["funding_z_14u"] < -1:
            short += 15
            drivers.append("Negative Funding → Short-Crowding")
        if m["funding_z_14u"] > 1:
            long += 15
            drivers.append("Positive Funding → Long-Crowding")
        if m["oi_z_14u"] > 1:
            short += 10
            long += 10
            drivers.append("High OI → Elevated leverage")

        dominant = "neutral"
        if short - long > 10:
            dominant = "short_squeeze"
        elif long - short > 10:
            dominant = "long_squeeze"

        confidence = "low"
        if max(short, long) > 65:
            confidence = "medium"
        if max(short, long) > 75:
            confidence = "high"

        return SqueezeScores(short, long, dominant, confidence, drivers)

    # ---------------------------------------------------------------------
    # Charts
    # ---------------------------------------------------------------------
    def _build_ai_values_payload(
            self,
            symbol: str,
            metrics: Dict[str, float],
            scores: SqueezeScores,
            analysis_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Token-sparsame Struktur für generate_chart_interpretation().
        Wichtig: KEINE Zeitreihen/Arrays, nur Kennzahlen + kurze Meta.
        """
        return {
            "symbol": symbol,
            "interval": CANDLE_INTERVAL,
            "data_resolution": {
                "oi_source_period": analysis_df.attrs.get("oi_source_period"),
                "funding_upsampled": bool(analysis_df.attrs.get("funding_upsampled", False)),
            },
            "chart_window_note": "Chart may be longer than derivatives data coverage; metrics computed on analysis_window.",
            "dominant_signal": scores.dominant,
            "confidence": scores.confidence,
            "squeeze_probabilities": {
                "long": scores.long_score,  # 0..100
                "short": scores.short_score,  # 0..100
                "dominant": scores.dominant,
                "confidence": scores.confidence,
            },
            "key_metrics": {
                **metrics,
                "long_squeeze_probability": scores.long_score,
                "short_squeeze_probability": scores.short_score,
            },
            "metrics": {
                "close": self._safe_float(metrics.get("close")),
                "ret_3u_pct": self._safe_float(metrics.get("ret_3u") * 100),
                "ret_7u_pct": self._safe_float(metrics.get("ret_7u") * 100),

                "funding_last": self._safe_float(metrics.get("funding_last")),
                "funding_7u_mean": self._safe_float(metrics.get("funding_7u_mean")),
                "funding_z_14u": self._safe_float(metrics.get("funding_z_14u")),

                "oi_last": self._safe_float(metrics.get("oi_last")),
                "oi_7u_chg_pct": self._safe_float(metrics.get("oi_7u_chg") * 100),
                "oi_z_14u": self._safe_float(metrics.get("oi_z_14u")),

                # Volatility indicator (your ai_utils prompt expects one if present)
                "realized_vol_7u": self._safe_float(metrics.get("realized_vol_7u")),
            },
            "drivers": scores.drivers[:4],
        }

    def _safe_float(self, x: Any) -> float | None:
        try:
            if x is None:
                return None
            xf = float(x)
            if np.isnan(xf):
                return None
            return xf
        except Exception:
            return None

    def _fmt(self, x: Any) -> str:
        try:
            if x is None:
                return "n/a"
            xf = float(x)
            if np.isnan(xf):
                return "n/a"
            if abs(xf) >= 1000:
                return f"{xf:,.0f}"
            if abs(xf) >= 10:
                return f"{xf:.2f}"
            return f"{xf:.4f}"
        except Exception:
            return "n/a"

    def _save_charts_png(self, df: pd.DataFrame, symbol: str, interval: str, output_dir: str) -> Dict[str, str]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        paths = {}
        for col, name in [("close", "price"), ("funding", "funding"), ("oi", "oi")]:
            path = timestamped_filename(
                f"{self.MODULE_NAME}_{name}_{interval}", "png", str(out)
            )
            self._plot_series(df.index, df[col], f"{symbol} {name}", path)
            paths[name] = path

        return paths

    def _plot_series(self, x, y, title, path):
        fig = plt.figure(figsize=(10, 3.2), dpi=140)
        ax = fig.add_subplot(111)
        ax.plot(x, y)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(x.min(), x.max())
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)

    # ---------------------------------------------------------------------
    # HTML blocks
    # ---------------------------------------------------------------------

    def _dominant_pill(self, dominant: str) -> str:
        if dominant == "short_squeeze":
            return '<span class="pill pill-danger">Short Squeeze</span>'
        if dominant == "long_squeeze":
            return '<span class="pill pill-danger">Long Squeeze</span>'
        return '<span class="pill">Neutral</span>'

    def _price_text_html(self, m, s, pill) -> str:
        # Anzeige als "Wahrscheinlichkeit" im Sinne eures Scores 0..100
        long_pill = '<span class="pill pill-danger">Long Squeeze Risk</span>' if s.dominant == "long_squeeze" else '<span class="pill">Long</span>'
        short_pill = '<span class="pill pill-danger">Short Squeeze Risk</span>' if s.dominant == "short_squeeze" else '<span class="pill">Short</span>'

        return f"""
    <div class="key-metrics-card">
      <h3>Signal Overview</h3>
      <table class="key-metrics-table">
        <tr><th>Dominant</th><td>{pill}</td></tr>
        <tr><th>Confidence</th><td><span class="pill">{s.confidence}</span></td></tr>
        <tr><th>Long Squeeze Probability</th><td>{long_pill} <strong>{s.long_score}/100</strong></td></tr>
        <tr><th>Short Squeeze Probability</th><td>{short_pill} <strong>{s.short_score}/100</strong></td></tr>
        <tr><th>Return (3 units)</th><td>{m['ret_3u'] * 100:.2f}%</td></tr>
        <tr><th>Return (7 units)</th><td>{m['ret_7u'] * 100:.2f}%</td></tr>
      </table>
    </div>
    <p>Die Werte sind Score-basierte Wahrscheinlichkeitsindikatoren (0–100) aus Funding, Open Interest und kurzfristigem Preis-Trigger.</p>
    """

    def _funding_text_html(self, m: Dict[str, float], merged: pd.DataFrame) -> str:
        upsampled = bool(merged.attrs.get("funding_upsampled", False))
        cov = self._coverage_info(merged)

        notes = []
        if upsampled:
            notes.append(
                "<p><span class=\"pill\">Hinweis</span> Funding wurde auf das Zielintervall hochgesampelt (ffill), "
                "da Funding nativ im ~8h-Rhythmus vorliegt.</p>"
            )

        # Coverage note (no fake data)
        notes.append(
            f"<p><span class=\"pill\">Coverage</span> "
            f"Chart: {cov['chart_start']} → {cov['chart_end']} | "
            f"Funding ab: {cov['funding_start'] or 'n/a'}</p>"
        )

        return f"""
    <p>
    Funding Rates spiegeln die laufenden Finanzierungskosten zwischen Long- und Short-Positionen wider.
    Stark positive Werte deuten auf Long-Crowding hin, stark negative Werte auf Short-Crowding.
    </p>
    {''.join(notes)}
    <div class="key-metrics-card">
      <h3>Funding – Kerndaten</h3>
      <table class="key-metrics-table">
        <tr><th>Letzter Wert</th><td>{self._fmt(m.get("funding_last"))}</td></tr>
        <tr><th>Durchschnitt (7 Einheiten)</th><td>{self._fmt(m.get("funding_7u_mean"))}</td></tr>
        <tr><th>Z-Score (14 Einheiten)</th><td>{self._fmt(m.get("funding_z_14u"))}</td></tr>
      </table>
    </div>
    """

    def _funding_text_html(self, m: Dict[str, float], merged: pd.DataFrame) -> str:
        upsampled = bool(merged.attrs.get("funding_upsampled", False))
        cov = self._coverage_info(merged)

        notes = []
        if upsampled:
            notes.append(
                "<p><span class=\"pill\">Hinweis</span> Funding wurde auf das Zielintervall hochgesampelt (ffill), "
                "da Funding nativ im ~8h-Rhythmus vorliegt.</p>"
            )

        # Coverage note (no fake data)
        notes.append(
            f"<p><span class=\"pill\">Coverage</span> "
            f"Chart: {cov['chart_start']} → {cov['chart_end']} | "
            f"Funding ab: {cov['funding_start'] or 'n/a'}</p>"
        )

        return f"""
    <p>
    Funding Rates spiegeln die laufenden Finanzierungskosten zwischen Long- und Short-Positionen wider.
    Stark positive Werte deuten auf Long-Crowding hin, stark negative Werte auf Short-Crowding.
    </p>
    {''.join(notes)}
    <div class="key-metrics-card">
      <h3>Funding – Kerndaten</h3>
      <table class="key-metrics-table">
        <tr><th>Letzter Wert</th><td>{self._fmt(m.get("funding_last"))}</td></tr>
        <tr><th>Durchschnitt (7 Einheiten)</th><td>{self._fmt(m.get("funding_7u_mean"))}</td></tr>
        <tr><th>Z-Score (14 Einheiten)</th><td>{self._fmt(m.get("funding_z_14u"))}</td></tr>
      </table>
    </div>
    """

    def _oi_text_html(self, m: Dict[str, float], merged: pd.DataFrame) -> str:
        src = merged.attrs.get("oi_source_period")
        cov = self._coverage_info(merged)

        notes = []
        if src and src != CANDLE_INTERVAL:
            notes.append(
                f"<p><span class=\"pill\">Quelle</span> "
                f"Open Interest wurde mit Period={src} geladen und auf {CANDLE_INTERVAL} resampled.</p>"
            )

        notes.append(
            f"<p><span class=\"pill\">Coverage</span> "
            f"Chart: {cov['chart_start']} → {cov['chart_end']} | "
            f"OI ab: {cov['oi_start'] or 'n/a'} (Binance OI-Hist typ. ~30 Tage)</p>"
        )

        return f"""
    <p>
    Open Interest misst das gesamte gebundene Kapital in offenen Futures-Positionen.
    Ein Anstieg signalisiert zunehmenden Leverage und erhöht – bei einseitiger Positionierung –
    das Risiko von Liquidations-Kaskaden.
    </p>
    {''.join(notes)}
    <div class="key-metrics-card">
      <h3>Open Interest – Kerndaten</h3>
      <table class="key-metrics-table">
        <tr><th>Letzter Wert</th><td>{self._fmt(m.get("oi_last"))}</td></tr>
        <tr><th>Veränderung (7 Einheiten)</th><td>{self._fmt(m.get("oi_7u_chg") * 100)}%</td></tr>
        <tr><th>Z-Score (14 Einheiten, ΔOI)</th><td>{self._fmt(m.get("oi_z_14u"))}</td></tr>
      </table>
    </div>
    """

