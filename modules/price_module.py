import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from modules.ModuleReport import ModuleReport
from utils.ai_utils import generate_chart_interpretation
from utils.env_utils import CANDLE_COUNT, CANDLE_INTERVAL
from utils.indicators import calculate_rsi, calculate_macd, calculate_atr
from utils.report_utils import save_html_report, timestamped_filename, save_ai_report_entry, save_fig_png


class PriceModule(ModuleReport):
    def __init__(self, data: dict):
        super().__init__(data)
        self.df = self.data.get('btc_price', pd.DataFrame())

    def generate_user_report(self) -> str:
        if self.df is None or self.df.empty:
            print("No BTC data available for PriceModule.")
            return ""

        os.makedirs("reports/user_reports", exist_ok=True)

        # -------------------------------------------------------------
        # 1) Zeitraum wählen (einheitlich für alle Charts/Indikatoren)
        # -------------------------------------------------------------
        subset_df = self.df.tail(CANDLE_COUNT).copy()

        # -------------------------------------------------------------
        # 2) Indikatoren berechnen
        # -------------------------------------------------------------
        subset_df["RSI"] = calculate_rsi(subset_df["close"])
        subset_df["MACD"], subset_df["MACD_signal"] = calculate_macd(subset_df["close"])

        if all(col in subset_df.columns for col in ["high", "low", "close"]):
            subset_df["ATR14"] = calculate_atr(subset_df, period=14)
        else:
            print("Warnung: 'high', 'low' oder 'close' fehlen – ATR kann nicht berechnet werden.")
            subset_df["ATR14"] = None

        # -------------------------------------------------------------
        # 3) Letzte Werte für Titel
        # -------------------------------------------------------------
        last_close = float(subset_df["close"].iloc[-1])
        last_rsi = float(subset_df["RSI"].iloc[-1])
        last_macd = float(subset_df["MACD"].iloc[-1])
        last_macd_signal = float(subset_df["MACD_signal"].iloc[-1])

        last_atr = None
        if "ATR14" in subset_df.columns and subset_df["ATR14"] is not None and subset_df["ATR14"].notna().any():
            last_atr = float(subset_df["ATR14"].iloc[-1])

        # -------------------------------------------------------------
        # 4) CHART: Preis
        # -------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(subset_df["timestamp"], subset_df["close"])
        ax.set_title(f"BTC Price (last: {last_close:,.2f} USD)")
        ax.grid(True)

        price_chart_path = save_fig_png(fig, "price_chart", "reports/user_reports/")

        price_values = {
            "first": float(subset_df["close"].iloc[0]),
            "last": last_close,
            "high": float(subset_df["close"].max()),
            "low": float(subset_df["close"].min()),
            "atr_14": last_atr,
            "atr_period": 14,
        }
        price_text = generate_chart_interpretation("BTC Price", price_values)

        # -------------------------------------------------------------
        # 5) CHART: RSI
        # -------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(subset_df["timestamp"], subset_df["RSI"])
        ax.axhline(70, linestyle="--", color="red")
        ax.axhline(30, linestyle="--", color="green")
        ax.set_title(f"RSI (14) (last: {last_rsi:.2f})")
        ax.grid(True)

        rsi_chart_path= save_fig_png(fig, "rsi_chart", "reports/user_reports/")

        rsi_values = {
            "min": float(subset_df["RSI"].min()),
            "max": float(subset_df["RSI"].max()),
            "last": last_rsi,
        }
        rsi_text = generate_chart_interpretation("RSI", rsi_values)

        # -------------------------------------------------------------
        # 6) CHART: MACD
        # -------------------------------------------------------------
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(subset_df["timestamp"], subset_df["MACD"], label="MACD")
        ax.plot(subset_df["timestamp"], subset_df["MACD_signal"], label="Signal")
        ax.set_title(f"MACD (last: {last_macd:.2f}, signal: {last_macd_signal:.2f})")
        ax.legend()
        ax.grid(True)

        macd_chart_path = save_fig_png(fig, "macd_chart", "reports/user_reports/")

        macd_values = {
            "macd_min": float(subset_df["MACD"].min()),
            "macd_max": float(subset_df["MACD"].max()),
            "macd_last": last_macd,
            "signal_last": last_macd_signal,
        }
        macd_text = generate_chart_interpretation("MACD", macd_values)

        # -------------------------------------------------------------
        # 7) CHART: ATR(14) als eigener Indikator
        # -------------------------------------------------------------
        # Wenn ATR nicht berechenbar ist, trotzdem einen sinnvollen Text liefern
        if last_atr is not None:
            fig, ax = plt.subplots(figsize=(12, 4))
            ax.plot(subset_df["timestamp"], subset_df["ATR14"])
            ax.set_title(f"ATR (14) (last: {last_atr:,.2f} USD)")
            ax.grid(True)

            atr_chart_path = save_fig_png(fig, "atr14_chart", "reports/user_reports/")

            atr_values = {
                "atr_period": 14,
                "atr_last": last_atr,
                "atr_min": float(subset_df["ATR14"].min()),
                "atr_max": float(subset_df["ATR14"].max()),
            }
            atr_text = generate_chart_interpretation("ATR", atr_values)
        else:
            atr_chart_path = None
            atr_text = "ATR(14) konnte nicht berechnet werden, da 'high'/'low' in den Candles fehlen."

        # -------------------------------------------------------------
        # 8) HTML Report generieren (Titel → EIN Chart → Text)
        # -------------------------------------------------------------
        chart_texts = [
            {"title": f"BTC Price (last: {last_close:,.2f} USD)", "chart_path": price_chart_path, "text": price_text},
            {"title": f"RSI (14) (last: {last_rsi:.2f})", "chart_path": rsi_chart_path, "text": rsi_text},
            {"title": f"MACD (last: {last_macd:.2f}, signal: {last_macd_signal:.2f})", "chart_path": macd_chart_path,
             "text": macd_text},
        ]

        if atr_chart_path is not None:
            chart_texts.append(
                {"title": f"ATR (14) (last: {last_atr:,.2f} USD)", "chart_path": atr_chart_path, "text": atr_text}
            )
        else:
            chart_texts.append(
                {"title": "ATR (14)", "chart_path": macd_chart_path, "text": atr_text}
                # Dummy chart; besser: optional weglassen
            )

        html_path = save_html_report(module_name="PriceModule", chart_texts=chart_texts)
        print(f"User report saved: {html_path}")
        return html_path

    # --- Zusatzhelfer für Trend ---
    def _calculate_trend(self):
        start = self.df["close"].iloc[0]
        end = self.df["close"].iloc[-1]

        pct = (end - start) / start * 100

        if pct > 2:
            return "bullish"
        elif pct < -2:
            return "bearish"
        else:
            return "sideways"

    def generate_ai_report(self, period: int | None = None) -> dict:
        """
        AI-Report (JSON) für PriceModule gemäß AI-Friendly Modul-Konvention.
        Enthält dieselben Informationen wie der User-Report, jedoch strukturiert
        als facts / features / signals / text.
        """

        if self.df is None or self.df.empty:
            module_report = {"module_meta": {"name": "PriceModule"}, "error": "no_data"}
            save_ai_report_entry("PriceModule", module_report)
            return module_report

        if period is None:
            period = CANDLE_COUNT

        # -------------------------------------------------------------
        # 1) Zeitraum & Vorbereitung
        # -------------------------------------------------------------
        subset_df = self.df.tail(period).copy()

        if not pd.api.types.is_datetime64_any_dtype(subset_df["timestamp"]):
            subset_df["timestamp"] = pd.to_datetime(subset_df["timestamp"], errors="coerce")

        subset_df = subset_df.dropna(subset=["timestamp"])
        if subset_df.empty:
            module_report = {"module_meta": {"name": "PriceModule"}, "error": "no_valid_timestamps"}
            save_ai_report_entry("PriceModule", module_report)
            return module_report

        # -------------------------------------------------------------
        # 2) Indikatoren (identisch zum User-Report)
        # -------------------------------------------------------------
        subset_df["RSI"] = calculate_rsi(subset_df["close"])
        subset_df["MACD"], subset_df["MACD_signal"] = calculate_macd(subset_df["close"])

        atr_available = all(col in subset_df.columns for col in ["high", "low", "close"])
        if atr_available:
            subset_df["ATR14"] = calculate_atr(subset_df, period=14)
        else:
            subset_df["ATR14"] = np.nan

        # -------------------------------------------------------------
        # 3) Letzte Werte (Facts)
        # -------------------------------------------------------------
        last_close = float(subset_df["close"].iloc[-1])
        last_rsi = float(subset_df["RSI"].iloc[-1])
        last_macd = float(subset_df["MACD"].iloc[-1])
        last_macd_signal = float(subset_df["MACD_signal"].iloc[-1])

        last_atr = (
            float(subset_df["ATR14"].iloc[-1])
            if subset_df["ATR14"].notna().any()
            else None
        )

        # -------------------------------------------------------------
        # 4) AI-Texte (bereits vorhanden → wiederverwenden)
        # -------------------------------------------------------------
        price_text = generate_chart_interpretation(
            "BTC Price",
            {
                "first": float(subset_df["close"].iloc[0]),
                "last": last_close,
                "high": float(subset_df["close"].max()),
                "low": float(subset_df["close"].min()),
                "atr_14": last_atr,
                "atr_period": 14,
            },
        )

        rsi_text = generate_chart_interpretation(
            "RSI",
            {
                "min": float(subset_df["RSI"].min()),
                "max": float(subset_df["RSI"].max()),
                "last": last_rsi,
            },
        )

        macd_text = generate_chart_interpretation(
            "MACD",
            {
                "macd_min": float(subset_df["MACD"].min()),
                "macd_max": float(subset_df["MACD"].max()),
                "macd_last": last_macd,
                "signal_last": last_macd_signal,
            },
        )

        atr_text = (
            generate_chart_interpretation(
                "ATR",
                {
                    "atr_period": 14,
                    "atr_last": last_atr,
                    "atr_min": float(subset_df["ATR14"].min()),
                    "atr_max": float(subset_df["ATR14"].max()),
                },
            )
            if last_atr is not None
            else "ATR(14) nicht verfügbar (high/low fehlen oder NaN)."
        )

        # -------------------------------------------------------------
        # 5) Report nach Konvention
        # -------------------------------------------------------------
        module_report = {
            "module_meta": {
                "name": "PriceModule",
                "version": "1.0",
                "generated_at": pd.Timestamp.utcnow().isoformat(),
                "timeframe": f"{len(subset_df)} x {CANDLE_INTERVAL}",
                "data_quality": {
                    "freshness_sec": None,
                    "missing_ratio": float(subset_df.isna().mean().mean()),
                    "outlier_flag": False,
                    "source": "btc_price",
                },
            },
            "facts": [
                {"key": "close_last", "value": last_close, "unit": "USD"},
                {"key": "rsi_14_last", "value": last_rsi, "unit": "index"},
                {"key": "macd_last", "value": last_macd},
                {"key": "macd_signal_last", "value": last_macd_signal},
                {"key": "atr_14_last", "value": last_atr, "unit": "USD"},
            ],
            "features": [
                {
                    "key": "range_period_pct",
                    "value": round(
                        (subset_df["close"].max() - subset_df["close"].min())
                        / subset_df["close"].min()
                        * 100,
                        2,
                    ),
                    "unit": "percent",
                    "window": f"{len(subset_df)} candles",
                    "method": "high_low_range",
                }
            ],
            "signals": [
                {
                    "key": "trend_simple",
                    "value": self._calculate_trend(),
                    "rationale_de": "Einfacher Preisvergleich zwischen Periodenstart und -ende.",
                }
            ],
            "text": {
                "summary_de": (
                    f"BTC handelt aktuell bei {last_close:,.0f} USD. "
                    f"RSI bei {last_rsi:.1f}, MACD {'über' if last_macd > last_macd_signal else 'unter'} Signal."
                ),
                "bullets_de": [
                    price_text,
                    rsi_text,
                    macd_text,
                    atr_text,
                ],
            },
        }

        save_ai_report_entry("PriceModule", module_report)
        return module_report

