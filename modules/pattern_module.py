import matplotlib.pyplot as plt
import pandas as pd

from modules.ModuleReport import ModuleReport
from utils.env_utils import CANDLE_INTERVAL, CANDLE_COUNT
from utils.report_utils import save_fig_png, save_html_report


def _to_timestamp(value) -> pd.Timestamp | None:
    """Versucht einen Timestamp aus verschiedenen Feldern zu extrahieren."""
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        return value.tz_convert("UTC") if value.tzinfo else value.tz_localize("UTC")
    try:
        # Epoch Sekunden
        return pd.to_datetime(int(value), unit="s", utc=True)
    except Exception:
        try:
            return pd.to_datetime(value, utc=True)
        except Exception:
            return None


def _extract_signal_direction(sig: dict) -> str:
    direction = str(sig.get("signal") or sig.get("direction") or sig.get("trend") or "").lower()
    if "bull" in direction or "up" in direction:
        return "bullish"
    if "bear" in direction or "down" in direction:
        return "bearish"
    return direction or "neutral"


class PatternModule(ModuleReport):
    """Zeigt Finnhub Chart-Pattern im BTC-Chart und liefert AI-Interpretation."""

    def __init__(self, data: dict):
        super().__init__(data)
        self.price_df: pd.DataFrame = data.get("btc_price", pd.DataFrame())
        self.patterns: dict = data.get("finnhub_patterns", {}) or {}

    # -------------------------
    # User Report
    # -------------------------
    def generate_user_report(self) -> str:
        if self.price_df is None or self.price_df.empty:
            print("No price data for PatternModule")
            return ""

        signals = self._normalized_signals()
        meta = self.patterns.get("meta", {}) if isinstance(self.patterns, dict) else {}
        subset = self.price_df.tail(CANDLE_COUNT).copy()
        subset["timestamp"] = pd.to_datetime(subset["timestamp"], utc=True)

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(subset["timestamp"], subset["close"], label="Close")
        ax.set_title("BTC mit Finnhub-Pattern-Signalen")
        ax.grid(True)

        # Scatter Marker für Pattern-Zeitpunkte
        colors = {"bullish": "green", "bearish": "red", "neutral": "blue"}
        for sig in signals:
            ts = sig.get("timestamp")
            if ts is None:
                continue
            if ts < subset["timestamp"].iloc[0] or ts > subset["timestamp"].iloc[-1]:
                continue
            nearest_idx = (subset["timestamp"] - ts).abs().idxmin()
            y = subset.loc[nearest_idx, "close"]
            direction = sig.get("direction", "neutral")
            ax.scatter(ts, y, color=colors.get(direction, "blue"), marker="o", s=60, alpha=0.8)
            ax.text(ts, y, sig.get("pattern", ""), fontsize=8, rotation=30)

        chart_path = save_fig_png(fig, "pattern_chart", "reports/user_reports/")

        table_rows = []
        for sig in signals:
            ts = sig.get("timestamp")
            ts_str = ts.strftime("%Y-%m-%d %H:%M") if isinstance(ts, pd.Timestamp) else "n/a"
            table_rows.append(
                f"<tr><td>{sig.get('pattern','')}</td><td>{sig.get('direction','')}</td><td>{ts_str}</td><td>{sig.get('probability','')}</td></tr>"
            )

        if not table_rows:
            error_hint = ""
            if meta.get("error") == "403_forbidden":
                detail = meta.get("error_detail") or "Zugriff verweigert"
                attempted = ", ".join(meta.get("attempted_resolutions") or [])
                error_hint = (
                    f"Finnhub 403 (kein Zugriff) – bitte FINNHUB_API_KEY/Plan prüfen. "
                    f"Details: {detail}. Versuchte Resolutions: {attempted}"
                )
            table_rows.append(
                f"<tr><td colspan='4'>Keine Pattern gefunden. {error_hint}</td></tr>"
            )

        table_html = f"""
        <table class='table'>
          <thead><tr><th>Pattern</th><th>Signal</th><th>Zeitpunkt</th><th>Wahrscheinlichkeit</th></tr></thead>
          <tbody>{''.join(table_rows)}</tbody>
        </table>
        """

        chart_texts = [
            {
                "title": "BTC Chart mit Pattern-Overlays",
                "chart_path": chart_path,
                "text": table_html,
            }
        ]

        html_path = save_html_report("PatternModule", chart_texts)
        print(f"User report saved: {html_path}")
        return html_path

    # -------------------------
    # AI Report
    # -------------------------
    def generate_ai_report(self) -> dict:
        signals = self._normalized_signals()
        meta = self.patterns.get("meta", {})

        bullish = [s for s in signals if s.get("direction") == "bullish"]
        bearish = [s for s in signals if s.get("direction") == "bearish"]

        short_bias = self._bias_text(bullish, bearish, horizon="short")
        mid_bias = self._bias_text(bullish, bearish, horizon="mid")
        long_bias = self._bias_text(bullish, bearish, horizon="long")

        if not signals and meta.get("error") == "403_forbidden":
            summary_text = (
                "Keine Pattern verfügbar: Finnhub meldet 403 (kein Zugriff). "
                "Bitte FINNHUB_API_KEY bzw. den gebuchten Finnhub-Plan prüfen."
            )
        else:
            summary_text = (
                f"{len(signals)} erkannte Pattern (Bullish: {len(bullish)}, Bearish: {len(bearish)}). "
                "Kurzfristig dominieren "
                + ("bullische" if len(bullish) >= len(bearish) else "bärische")
                + " Signale; mittel- und langfristig ist die Aussagekraft begrenzt und sollte mit Preis- und Makrodaten abgeglichen werden."
            )

        features = [
            {"name": "pattern_total", "value": len(signals)},
            {"name": "pattern_bullish", "value": len(bullish)},
            {"name": "pattern_bearish", "value": len(bearish)},
            {"name": "resolution", "value": meta.get("resolution", CANDLE_INTERVAL)},
        ]

        if meta.get("error"):
            features.append({"name": "pattern_error", "value": meta.get("error")})

        ai_report = {
            "module_meta": {"name": "PatternModule", "source": meta.get("source", "finnhub"), "symbol": meta.get("symbol")},
            "facts": features,
            "features": features,
            "signals": signals,
            "text": {
                "summary": summary_text,
                "short_term": short_bias,
                "mid_term": mid_bias,
                "long_term": long_bias,
            },
        }

        return ai_report

    # -------------------------
    # Helpers
    # -------------------------
    def _normalized_signals(self) -> list[dict]:
        raw_signals = []
        raw_points = []
        if isinstance(self.patterns, dict):
            raw_signals = self.patterns.get("signals") or self.patterns.get("patterns") or []
            raw_points = self.patterns.get("points") or []
        elif isinstance(self.patterns, list):
            raw_signals = self.patterns

        # Finnhub liefert häufig nur "points"; daraus generieren wir robuste Signale
        if (not raw_signals) and raw_points:
            raw_signals = self._signals_from_points(raw_points)

        norm: list[dict] = []
        for sig in raw_signals:
            if not isinstance(sig, dict):
                continue
            ts = _to_timestamp(sig.get("t") or sig.get("time") or sig.get("timestamp"))
            norm.append(
                {
                    "pattern": sig.get("patternname") or sig.get("pattern") or sig.get("name"),
                    "direction": _extract_signal_direction(sig),
                    "probability": sig.get("probability") or sig.get("confidence") or sig.get("score"),
                    "timestamp": ts,
                }
            )
        return norm

    def _signals_from_points(self, points: list[dict]) -> list[dict]:
        """Aggregiert Finnhub-Points in ein einfaches Signallayout (ein Eintrag pro Pattern)."""

        latest: dict[tuple[str | None, str], dict] = {}
        for pt in points:
            if not isinstance(pt, dict):
                continue
            pattern = pt.get("patternname") or pt.get("patterntype") or pt.get("pattern")
            direction = _extract_signal_direction(
                {
                    "signal": pt.get("patterngroup")
                    or pt.get("patternsubtype")
                    or pt.get("patterntype")
                    or pattern,
                }
            )
            ts = _to_timestamp(pt.get("t") or pt.get("time") or pt.get("timestamp"))
            key = (pattern, direction)
            current = latest.get(key)
            if current is None or (
                ts is not None
                and isinstance(current.get("timestamp"), pd.Timestamp)
                and ts > current["timestamp"]
            ):
                latest[key] = {
                    "pattern": pattern,
                    "direction": direction,
                    "probability": pt.get("probability") or pt.get("score"),
                    "timestamp": ts,
                }

        return list(latest.values())

    def _bias_text(self, bullish: list[dict], bearish: list[dict], *, horizon: str) -> str:
        if not bullish and not bearish:
            return "Keine verwertbaren Pattern-Signale." if horizon == "short" else "Kein Musterfundament; auf Preis und Makro achten."

        if len(bullish) > len(bearish):
            direction = "bullish"
        elif len(bullish) < len(bearish):
            direction = "bearish"
        else:
            direction = "neutral"

        templates = {
            "short": {
                "bullish": "Kurzfristig überwiegen bullische Pattern; Pullbacks können als Long-Chancen dienen, enges Risikomanagement nötig.",
                "bearish": "Kurzfristig überwiegen bärische Pattern; Rückläufe könnten Short-Gelegenheiten eröffnen, Stops eng setzen.",
                "neutral": "Kurzfristig kein klarer Pattern-Bias; Bestätigung über Momentum/Volumen abwarten.",
            },
            "mid": {
                "bullish": "Mittelfristig liefern die Pattern einen leichten Aufwärtsbias, aber Makro und Trend sollten bestätigen.",
                "bearish": "Mittelfristig überwiegen bärische Signale; nur in Trendrichtung agieren und Absicherung einplanen.",
                "neutral": "Mittelfristig neutral; ohne neue Pattern oder Trendbestätigung bleibt Cash oder Hedging sinnvoll.",
            },
            "long": {
                "bullish": "Langfristig sind Pattern weniger belastbar; positive Struktur kann als Ergänzung zu Fundamentaldaten dienen.",
                "bearish": "Langfristig deuten Pattern eher auf Gegenwind hin; Portfoliogewichte konservativ halten.",
                "neutral": "Langfristig liefern Pattern keine klare Aussage; strategische Allokation unverändert lassen.",
            },
        }
        return templates.get(horizon, {}).get(direction, "")

