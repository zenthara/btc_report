# modules/fng_module.py
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, Optional
from datetime import datetime, timedelta

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path  # kannst du ggf. noch für anderes nutzen
from dataclasses import dataclass
from typing import Any, Dict
from datetime import datetime, timedelta

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from modules.ModuleReport import ModuleReport as BaseModuleReport
from utils.data_fetcher import fetch_fng_data
from utils.report_utils import save_html_report, timestamped_filename, save_fig_png
from utils import ai_utils

# Wichtig: NUR die Klasse importieren, nicht das Modul
from modules.ModuleReport import ModuleReport as BaseModuleReport
from utils import ai_utils
from utils.data_fetcher import fetch_fng_data
from utils.env_utils import FNG_DAYS

BASE_DIR = Path(__file__).resolve().parents[1]
USER_REPORTS_DIR = BASE_DIR / "reports" / "user_reports"
USER_REPORTS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class FNGMetrics:
    as_of: datetime
    current_value: float
    current_classification: str
    change_7d: float
    change_30d: float
    avg_7d: float
    avg_30d: float
    min_30d: float
    max_30d: float
    short_term_trend: str
    regime: str


class FNGModule(BaseModuleReport):
    """
    Modul für Fear & Greed Index.
    - User-Report: HTML mit Chart + Text
    - AI-Report: kompaktes Dict ohne Bilder
    """

    def __init__(self, data: Dict[str, Any], lookback_days: int = FNG_DAYS):
        super().__init__(data)
        self.lookback_days = lookback_days

        # Voller Datensatz (z. B. 365 Tage)
        self.df_full = self._get_or_fetch_fng_data_full()

        # Ausschnitt nur für den Chart (lookback_days)
        self.df = self._get_chart_df(self.df_full)

        # Kennzahlen auf Basis des vollen Datensatzes
        self.metrics = self._compute_metrics()

        self._ai_report_cache: Optional[Dict[str, Any]] = None

    # -------------------------------------------------------------------------
    # Daten
    # -------------------------------------------------------------------------
    def _get_or_fetch_fng_data_full(self) -> pd.DataFrame:
        if "fng" in self.data and isinstance(self.data["fng"], pd.DataFrame):
            df = self.data["fng"].copy()
        else:
            df = fetch_fng_data(limit=365)
            self.data["fng"] = df

        if not isinstance(df.index, pd.DatetimeIndex):
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.set_index("timestamp")

        df = df.sort_index()
        df["value"] = df["value"].astype(float)

        # NEU: tägliche Reihe bauen, damit 7/30 Tage exakt sind
        df_daily = df.resample("D").ffill()

        return df_daily

    def _get_chart_df(self, df_full: pd.DataFrame) -> pd.DataFrame:
        """
        Schneidet Daten nur für den Chart auf lookback_days zurück.
        Metrics werden immer auf df_full berechnet.
        """
        if df_full.empty:
            return df_full

        end = df_full.index.max()
        start = end - timedelta(days=self.lookback_days)
        return df_full.loc[df_full.index >= start].copy()

    # -------------------------------------------------------------------------
    # Metrics
    # -------------------------------------------------------------------------
    def _compute_metrics(self) -> FNGMetrics:
        df = self.df_full.copy()  # bereits resample("D").ffill() in _get_or_fetch_fng_data_full
        if df.empty:
            ...

        df = df.sort_index()
        as_of = df.index.max()
        current_value = float(df.loc[as_of, "value"])
        current_class = str(df.iloc[-1].get("classification", "unknown"))

        # Index des letzten Tages
        last_pos = len(df) - 1

        # ---- Änderungen wie im Chart ----
        # 7 days: Chart zeigt 7 Punkte, frühester ist 6 Tage vor as_of
        if last_pos >= 6:
            value_7d_ago = float(df["value"].iloc[last_pos - 6])
        else:
            value_7d_ago = float(df["value"].iloc[0])

        # 1 month: Chart zeigt 30 Punkte, frühester ist 29 Tage vor as_of
        if last_pos >= 29:
            value_30d_ago = float(df["value"].iloc[last_pos - 29])
        else:
            value_30d_ago = float(df["value"].iloc[0])

        change_7d = current_value - value_7d_ago
        change_30d = current_value - value_30d_ago

        # ---- Fenster für Durchschnitt / Min / Max wie gehabt ----
        last_7d = df.iloc[max(0, last_pos - 6): last_pos + 1]
        last_30d = df.iloc[max(0, last_pos - 29): last_pos + 1]

        avg_7d = float(last_7d["value"].mean()) if not last_7d.empty else float("nan")
        avg_30d = float(last_30d["value"].mean()) if not last_30d.empty else float("nan")

        min_30d = float(last_30d["value"].min()) if not last_30d.empty else float("nan")
        max_30d = float(last_30d["value"].max()) if not last_30d.empty else float("nan")

        # Trend-Heuristik weiter auf Basis change_7d
        threshold = 5.0
        if change_7d > threshold:
            short_term_trend = "up"
        elif change_7d < -threshold:
            short_term_trend = "down"
        else:
            short_term_trend = "sideways"

        regime = self._classification_to_regime(
            classification=current_class,
            value=current_value,
        )

        return FNGMetrics(
            as_of=as_of.to_pydatetime(),
            current_value=current_value,
            current_classification=current_class,
            change_7d=change_7d,
            change_30d=change_30d,
            avg_7d=avg_7d,
            avg_30d=avg_30d,
            min_30d=min_30d,
            max_30d=max_30d,
            short_term_trend=short_term_trend,
            regime=regime,
        )

    @staticmethod
    def _classification_to_regime(classification: str, value: float) -> str:
        """
        Mappt aktuelle Stimmung auf Regime-Label.
        """
        if classification:
            c = classification.lower()
            if "extreme fear" in c:
                return "extreme_fear"
            if "fear" in c:
                return "fear"
            if "extreme greed" in c:
                return "extreme_greed"
            if "greed" in c:
                return "greed"
            if "neutral" in c:
                return "neutral"

        # Fallback über numerischen Wert
        if value <= 25:
            return "extreme_fear"
        if value <= 45:
            return "fear"
        if value < 55:
            return "neutral"
        if value < 75:
            return "greed"
        return "extreme_greed"

    # -------------------------------------------------------------------------
    # User Report
    # -------------------------------------------------------------------------
    def generate_user_report(self, period: int = None) -> str:
        """
        Erstellt den User-Report über die zentrale report_utils.save_html_report().
        - Chart wird als PNG in reports/user_reports gespeichert.
        - HTML wird ebenfalls dort gespeichert.
        - Interpretationstext kommt aus einem AI-Call (ai_utils.generate_fng_interpretation).
        Gibt den Pfad zur erzeugten HTML-Datei zurück.
        """


        # 2) Chart rendern
        chart_path = self._create_chart()

        # 3) AI-Interpretation erzeugen (auf Basis des kompakten AI-Reports)
        interpretation_text = self._generate_ai_interpretation_text()

        # 4) chart_texts-Struktur für save_html_report
        chart_texts = [
            {
                "title": f"Bitcoin Fear & Greed Index (letzte {self.lookback_days} Tage)",
                "chart_path": chart_path,  # exakt derselbe Pfad wie beim Speichern
                "text": interpretation_text,
            }
        ]

        # 5) HTML-Report zentral erzeugen
        html_path = save_html_report(
            module_name="FNGModule",
            chart_texts=chart_texts,
            output_dir="reports/user_reports",
        )

        return html_path

    def _create_chart(self) -> str:
        """
        Matplotlib-Chart des Fear & Greed Index über lookback_days.
        Speichert die PNG-Datei unter chart_path.
        """
        df = self.df.copy()
        if df.empty:
            return None


        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(df.index, df["value"], label="Fear & Greed Index")

        m = self.metrics

        # aktuelle Linie
        ax.axhline(m.current_value, linestyle="--", alpha=0.3)

        ax.set_title("Bitcoin Fear & Greed Index")
        ax.set_ylabel("Index (0–100)")

        # grobe Bereiche (optional)
        ax.axhspan(0, 25, alpha=0.1)  # Extreme Fear
        ax.axhspan(25, 45, alpha=0.05)  # Fear
        ax.axhspan(55, 75, alpha=0.05)  # Greed
        ax.axhspan(75, 100, alpha=0.1)  # Extreme Greed

        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        fig.autofmt_xdate()

        ax.set_ylim(0, 100)
        ax.grid(True, linestyle="--", alpha=0.3)

        fig.tight_layout()
        return save_fig_png(fig, "fng_chart", "reports/user_reports/")

    # -------------------------------------------------------------------------
    # AI Report
    # -------------------------------------------------------------------------
    def generate_ai_report(self) -> Dict[str, Any]:
        """
        AI-Report gemäß AI-Friendly Modul-Konvention.
        Enthält dieselben Informationen wie zuvor, jedoch strukturiert
        in facts / features / signals / text.
        """

        if self._ai_report_cache is not None:
            return self._ai_report_cache

        m = self.metrics
        generated_at = datetime.utcnow().isoformat() + "Z"

        # -------------------------------------------------------------
        # Kurz-Summary (deterministisch, token-sparsam)
        # -------------------------------------------------------------
        if m.short_term_trend == "up":
            summary_de = (
                f"Der Fear-&-Greed-Index ist in den letzten 7 Tagen gestiegen "
                f"und liegt aktuell bei {m.current_value:.0f} Punkten "
                f"({m.current_classification})."
            )
        elif m.short_term_trend == "down":
            summary_de = (
                f"Der Fear-&-Greed-Index ist in den letzten 7 Tagen gefallen "
                f"und liegt aktuell bei {m.current_value:.0f} Punkten "
                f"({m.current_classification})."
            )
        else:
            summary_de = (
                f"Der Fear-&-Greed-Index bewegt sich seitwärts "
                f"und liegt aktuell bei {m.current_value:.0f} Punkten "
                f"({m.current_classification})."
            )

        # -------------------------------------------------------------
        # Basis-Report (ohne Interpretation, damit AI-Call sauber ist)
        # -------------------------------------------------------------
        base_report: Dict[str, Any] = {
            "module_meta": {
                "name": "FNGModule",
                "version": "1.0",
                "generated_at": generated_at,
                "timeframe": "daily",
                "data_quality": {
                    "freshness_sec": None,
                    "missing_ratio": None,
                    "outlier_flag": False,
                    "source": "alternative.me/fng",
                },
            },
            "facts": [
                {
                    "key": "fng_current_value",
                    "value": round(m.current_value, 1),
                    "unit": "index",
                    "as_of": m.as_of.isoformat(),
                },
                {
                    "key": "fng_classification",
                    "value": m.current_classification,
                },
            ],
            "features": [
                {
                    "key": "fng_change_7d",
                    "value": round(m.change_7d, 1),
                    "unit": "points",
                    "window": "7d",
                    "method": "difference",
                },
                {
                    "key": "fng_change_30d",
                    "value": round(m.change_30d, 1),
                    "unit": "points",
                    "window": "30d",
                    "method": "difference",
                },
                {
                    "key": "fng_avg_7d",
                    "value": round(m.avg_7d, 1) if pd.notna(m.avg_7d) else None,
                    "unit": "index",
                    "window": "7d",
                    "method": "mean",
                },
                {
                    "key": "fng_avg_30d",
                    "value": round(m.avg_30d, 1) if pd.notna(m.avg_30d) else None,
                    "unit": "index",
                    "window": "30d",
                    "method": "mean",
                },
                {
                    "key": "fng_min_30d",
                    "value": round(m.min_30d, 1) if pd.notna(m.min_30d) else None,
                    "unit": "index",
                    "window": "30d",
                    "method": "min",
                },
                {
                    "key": "fng_max_30d",
                    "value": round(m.max_30d, 1) if pd.notna(m.max_30d) else None,
                    "unit": "index",
                    "window": "30d",
                    "method": "max",
                },
            ],
            "signals": [
                {
                    "key": "sentiment_regime",
                    "value": m.regime,
                    "rationale_de": "Ableitung aus Klassifikation und numerischem Indexwert.",
                },
                {
                    "key": "short_term_trend",
                    "value": m.short_term_trend,
                    "rationale_de": "Heuristik basierend auf Veränderung des Index über 7 Tage.",
                },
            ],
            "text": {
                "summary_de": summary_de,
            },
        }

        # -------------------------------------------------------------
        # Ausführliche AI-Interpretation (einmalig)
        # -------------------------------------------------------------
        interpretation_text = ai_utils.generate_fng_interpretation(base_report)
        base_report["text"]["interpretation_de"] = interpretation_text

        self._ai_report_cache = base_report
        return base_report

    # -------------------------------------------------------------------------
    # AI-Interpretation für User-Report
    # -------------------------------------------------------------------------
    def _generate_ai_interpretation_text(self) -> str:
        """
        Gibt gestylten HTML-Block mit:
        - Kerndaten (visuell hervorgehoben)
        - AI-Interpretation mit Titel
        zurück.
        """
        m = self.metrics
        ai_report = self.generate_ai_report()
        ai_text_raw = ai_report.get("text", {}).get("interpretation_de", "")
        summary = ai_report.get("text", {}).get("summary_de", "")

        # Regime-Badge (Farbe je nach Zustand)
        regime_class = "pill"
        if m.regime in ("extreme_fear", "extreme_greed"):
            regime_class += " pill-danger" if "fear" in m.regime else " pill-success"
        elif m.regime in ("fear", "greed"):
            regime_class += " pill"

        regime_label = m.regime.replace("_", " ").title()

        key_metrics_html = f"""
        <div class="key-metrics-card">
            <h3>Kerndaten des Fear-&-Greed Index</h3>
            <table class="key-metrics-table">
                <tr>
                    <th>Stand</th>
                    <td>{m.as_of.strftime('%Y-%m-%d %H:%M UTC')}</td>
                </tr>
                <tr>
                    <th>Aktueller Wert</th>
                    <td><strong>{m.current_value:.0f}</strong> ({m.current_classification})</td>
                </tr>
                <tr>
                    <th>Regime</th>
                    <td><span class="{regime_class}">{regime_label}</span></td>
                </tr>
                <tr>
                    <th>Änderung 7 Tage</th>
                    <td>{m.change_7d:+.1f} Punkte</td>
                </tr>
                <tr>
                    <th>Änderung 30 Tage</th>
                    <td>{m.change_30d:+.1f} Punkte</td>
                </tr>
                <tr>
                    <th>Durchschnitt 7 Tage</th>
                    <td>{m.avg_7d:.1f}</td>
                </tr>
                <tr>
                    <th>Durchschnitt 30 Tage</th>
                    <td>{m.avg_30d:.1f}</td>
                </tr>
                <tr>
                    <th>Min / Max (30 Tage)</th>
                    <td>{m.min_30d:.1f} / {m.max_30d:.1f}</td>
                </tr>
            </table>
        </div>
        """

        paragraphs = [
            f"<p>{line.strip()}</p>"
            for line in ai_text_raw.splitlines()
            if line.strip()
        ]
        interpretation_html = f"""
        <div class="interpretation-block">
            <h3>Interpretation des Marktstimmungsbildes</h3>
            {''.join(paragraphs)}
        </div>
        """

        return key_metrics_html + interpretation_html
