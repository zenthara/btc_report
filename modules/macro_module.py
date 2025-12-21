from __future__ import annotations
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from modules.ModuleReport import ModuleReport
from utils.data_fetcher import fetch_btc_price
from utils.plot_utils import plot_overview_and_zoom_single, should_use_overview, plot_overview_and_zoom_two_lines, \
    plot_overview_and_zoom_dual_axis
from utils.report_utils import save_html_report, save_fig_png, format_ai_text_html
from utils.ai_utils import summarize_liquidity_m2_btc, summarize_crypto_news_headlines, summarize_fed_balance_sheet, \
    summarize_yield_curve_btc, summarize_macro_scorecard_de, summarize_real_yields_btc, summarize_usd_btc, \
    summarize_vix_btc
from utils.timeframe_utils import get_analysis_window_from_btc, align_series_daily_and_clip

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.ai_utils import (
    summarize_liquidity_m2_btc,
    summarize_crypto_news_headlines,
    summarize_fed_balance_sheet,
    summarize_yield_curve_btc,
)
from utils.timeframe_utils import get_analysis_window_from_btc, align_series_daily_and_clip
from utils.plot_utils import should_use_overview
from utils.env_utils import MACRO_AI_INCLUDE_SERIES


class MacroModule(ModuleReport):
    MODULE_NAME = "MacroModule"

    # ------------------------------------------------------------------
    # AI REPORT (Refactor: Dual-window metrics, no bulky series by default)
    # ------------------------------------------------------------------
    def generate_ai_report(self) -> Dict[str, Any]:
        """
        Konventionskonformer AI-Report für MacroModule.
        - Einheitliches JSON (module_meta / facts / features / signals / text / links / raw)
        - Cached, um doppelte AI-Calls innerhalb eines Runs zu vermeiden
        - macro_scorecard bleibt zusätzlich als Top-Level-Key aus Kompatibilitätsgründen
          (User-Report nutzt aktuell ai_tmp.get("macro_scorecard")).
        """
        # Cache: falls generate_user_report() schon generate_ai_report() getriggert hat
        if getattr(self, "_ai_report_cache", None) is not None:
            return self._ai_report_cache  # type: ignore[attr-defined]

        include_series = MACRO_AI_INCLUDE_SERIES

        generated_at = pd.Timestamp.utcnow().isoformat()
        report: Dict[str, Any] = {
            "module_meta": {
                "name": self.MODULE_NAME,
                "version": "1.0",
                "generated_at": generated_at,
                "timeframe": "mixed",  # tägliche/weekly Makroserien + News
                "data_quality": {
                    "source": "finnhub + FRED + internal",
                    "missing_ratio": None,
                    "outlier_flag": False,
                },
            },
            "facts": [],
            "features": [],
            "signals": [],
            "text": {},
            "links": {},
            "raw": {},
        }

        # -------------------------------------------------
        # NEWS (kurz + Links)
        # -------------------------------------------------
        news = (self.data.get("finnhub_news_crypto") or [])[:10]
        headlines_compact = [self._headline_compact(n) for n in news]
        try:
            ai_news = summarize_crypto_news_headlines(
                headlines=headlines_compact,
                max_words=110,
            )
        except Exception as e:
            ai_news = f"News-Zusammenfassung nicht verfügbar: {str(e)}"

        report["raw"]["news_top"] = [{
            "ts": n.get("datetime"),
            "headline": n.get("headline"),
            "source": n.get("source"),
            "url": n.get("url"),
        } for n in news]

        report["text"]["news_summary_de"] = ai_news
        report["links"]["news_urls"] = [n.get("url") for n in news if n.get("url")]

        # -------------------------------------------------
        # Common: BTC window
        # -------------------------------------------------
        btc_df = self.data.get("btc_price")
        if btc_df is None or btc_df.empty:
            # Konventionskonformer Fehlerreport
            report["text"]["summary_de"] = "Makro-Report nicht verfügbar: BTC-Preisdaten fehlen."
            report["raw"]["status"] = "missing_data"
            report["raw"]["btc_error"] = "btc_price empty"
            self._ai_report_cache = report  # type: ignore[attr-defined]
            return report

        window_start, window_end = get_analysis_window_from_btc(btc_df, buffer_days=0)
        report["raw"]["app_window"] = {
            "start": window_start.strftime("%Y-%m-%d"),
            "end": window_end.strftime("%Y-%m-%d"),
        }

        # Fact: BTC last close (aus btc_price)
        try:
            tmp = btc_df.copy()
            tmp["timestamp"] = pd.to_datetime(tmp["timestamp"], utc=True, errors="coerce")
            tmp = tmp.dropna(subset=["timestamp"]).sort_values("timestamp")
            btc_last = float(tmp["close"].iloc[-1])
            report["facts"].append({"key": "close_last", "value": btc_last, "unit": "USD"})
        except Exception:
            pass

        # -------------------------------------------------
        # Blocks (wie bisher berechnet, aber in raw + konventionell verdichtet)
        # -------------------------------------------------
        m2_block = self._build_m2_liquidity_block(
            window_start=window_start,
            window_end=window_end,
            include_series=include_series,
        )
        yc_block = self._build_yield_curve_block(
            window_start=window_start,
            window_end=window_end,
            include_series=include_series,
        )
        walcl_block = self._build_walcl_block(
            window_start=window_start,
            window_end=window_end,
            include_series=include_series,
        )
        ry_block = self._build_real_yields_block(
            window_start=window_start,
            window_end=window_end,
            include_series=include_series,
        )
        usd_block = self._build_usd_risk_block(
            window_start=window_start,
            window_end=window_end,
            include_series=include_series,
        )

        report["raw"]["m2_liquidity"] = m2_block
        report["raw"]["yield_curve"] = yc_block
        report["raw"]["fed_balance_sheet"] = walcl_block
        report["raw"]["real_yields"] = ry_block
        report["raw"]["usd_risk"] = usd_block

        # -------------------------------------------------
        # Extract regimes + key metrics into features/signals/facts
        # -------------------------------------------------
        def _get_app(block: Dict[str, Any]) -> Dict[str, Any]:
            return (block or {}).get("app_window") or {}

        # --- Liquidity / M2 ---
        m2_app = _get_app(m2_block)
        m2_metrics = m2_app.get("metrics") or {}
        m2_regime = m2_app.get("regime")

        if m2_regime:
            report["signals"].append({
                "key": "macro_liquidity_regime",
                "value": str(m2_regime),
                "rationale_de": "Regime aus M2 (shifted) Kennzahlen im App-Window.",
            })

        if isinstance(m2_metrics, dict) and m2_metrics:
            # Features
            for k, unit in [
                ("m2_yoy_pct", "pct"),
                ("m2_3m_annualized_pct", "pct"),
                ("corr_180d_btc_vs_m2_shift", "corr"),
            ]:
                v = m2_metrics.get(k)
                if v is not None and (not (isinstance(v, float) and np.isnan(v))):
                    report["features"].append({
                        "key": k,
                        "value": float(v),
                        "unit": unit,
                        "window": "app_window",
                        "method": "computed",
                    })

        # --- Yield curve ---
        yc_app = _get_app(yc_block)
        yc_metrics = yc_app.get("metrics") or {}
        yc_regime = yc_app.get("regime")
        if yc_regime:
            report["signals"].append({"key": "macro_yield_curve_regime", "value": str(yc_regime)})

        if isinstance(yc_metrics, dict) and yc_metrics.get("status") == "ok":
            # Facts/features
            for k, unit in [
                ("dgs2", "pct"),
                ("dgs10", "pct"),
                ("spread_2s10s", "pct_points"),
                ("spread_3m_change", "pct_points"),
            ]:
                v = yc_metrics.get(k)
                if v is not None and (not (isinstance(v, float) and np.isnan(v))):
                    key_name = {
                        "spread_2s10s": "yield_curve_spread_2s10s",
                        "spread_3m_change": "yield_curve_spread_change_3m",
                    }.get(k, k)
                    report["features"].append({
                        "key": key_name,
                        "value": float(v),
                        "unit": unit,
                        "window": "app_window",
                        "method": "computed",
                    })

        # --- Fed balance sheet (WALCL) ---
        walcl_app = _get_app(walcl_block)
        walcl_metrics = walcl_app.get("metrics") or {}
        walcl_regime = walcl_app.get("regime")
        if walcl_regime:
            report["signals"].append({"key": "macro_fed_balance_sheet_trend", "value": str(walcl_regime)})

        if isinstance(walcl_metrics, dict) and walcl_metrics.get("status") == "ok":
            for k, unit in [
                ("last_walcl", "usd_millions"),
                ("change_13w_pct", "pct"),
                ("change_52w_pct", "pct"),
            ]:
                v = walcl_metrics.get(k)
                if v is not None and (not (isinstance(v, float) and np.isnan(v))):
                    report["features"].append({
                        "key": f"walcl_{k}",
                        "value": float(v),
                        "unit": unit,
                        "window": "app_or_provider",
                        "method": "computed",
                    })

        # --- Real yields (DFII10) ---
        ry_app = _get_app(ry_block)
        ry_metrics = ry_app.get("metrics") or {}
        ry_regime = ry_app.get("regime")
        if ry_regime:
            report["signals"].append({"key": "macro_real_yields_regime", "value": str(ry_regime)})

        if isinstance(ry_metrics, dict) and ry_metrics.get("status") == "ok":
            for k, unit in [
                ("real_yield_last", "pct"),
                ("real_yield_change_3m", "pct_points"),
                ("real_yield_change_6m", "pct_points"),
            ]:
                v = ry_metrics.get(k)
                if v is not None and (not (isinstance(v, float) and np.isnan(v))):
                    report["features"].append({
                        "key": k,
                        "value": float(v),
                        "unit": unit,
                        "window": "app_window",
                        "method": "computed",
                    })

        # --- USD + VIX ---
        usd_app = _get_app(usd_block)
        usd_reg = usd_app.get("usd_risk_regime")
        if usd_reg:
            report["signals"].append({"key": "macro_usd_risk_regime", "value": str(usd_reg)})

        usd_m = usd_app.get("usd_metrics") or {}
        vix_m = usd_app.get("vix_metrics") or {}

        if isinstance(usd_m, dict) and usd_m.get("status") == "ok":
            if usd_m.get("usd_last") is not None:
                report["facts"].append({"key": "usd_last", "value": float(usd_m["usd_last"]), "unit": "index"})
            if usd_m.get("usd_change_3m_pct") is not None:
                report["features"].append({
                    "key": "usd_change_3m_pct",
                    "value": float(usd_m["usd_change_3m_pct"]),
                    "unit": "pct",
                    "window": "app_window",
                    "method": "pct_change",
                })

        if isinstance(vix_m, dict) and vix_m.get("status") == "ok":
            if vix_m.get("vix_last") is not None:
                report["facts"].append({"key": "vix_last", "value": float(vix_m["vix_last"]), "unit": "index"})
            if vix_m.get("vix_change_3m_pct") is not None:
                report["features"].append({
                    "key": "vix_change_3m_pct",
                    "value": float(vix_m["vix_change_3m_pct"]),
                    "unit": "pct",
                    "window": "app_window",
                    "method": "pct_change",
                })
            if vix_m.get("risk_regime") is not None:
                report["signals"].append({"key": "macro_risk_regime_vix", "value": str(vix_m["risk_regime"])})

        # -------------------------------------------------
        # Macro scorecard (agent-relevant)
        # -------------------------------------------------
        macro_scorecard = self._build_macro_scorecard({
            "m2_liquidity": m2_block,
            "yield_curve": yc_block,
            "fed_balance_sheet": walcl_block,
            "real_yields": ry_block,
            "usd_risk": usd_block,
        })

        # Optional AI interpretation for scorecard (DE)
        try:
            if macro_scorecard.get("status") == "ok":
                macro_scorecard["ai_interpretation_de"] = summarize_macro_scorecard_de(
                    macro_scorecard, max_words=220
                )
        except Exception as e:
            macro_scorecard["ai_interpretation_de"] = f"Makro-Zusammenfassung nicht verfügbar: {str(e)}"

        # Signals from scorecard
        if macro_scorecard.get("status") == "ok":
            report["signals"].append({
                "key": "macro_bias",
                "value": macro_scorecard.get("macro_bias"),
                "confidence": float(macro_scorecard.get("confidence", 0.0)),
                "rationale_de": "Aggregiertes Makro-Bias aus Liquidity, Real Yields, USD/Risk, Yield Curve, WALCL.",
            })
            report["signals"].append({
                "key": "macro_drivers",
                "value": (macro_scorecard.get("drivers") or [])[:8],
            })
            report["signals"].append({
                "key": "macro_headwinds",
                "value": (macro_scorecard.get("headwinds") or [])[:8],
            })

            report["text"]["summary_de"] = macro_scorecard.get("ai_interpretation_de") or ""
            report["text"]["bullets_de"] = (macro_scorecard.get("watch_items") or [])[:8]
        else:
            report["text"]["summary_de"] = "Makro-Scorecard nicht verfügbar (insufficient_data)."

        report["raw"]["macro_scorecard"] = macro_scorecard

        # Status
        report["raw"]["status"] = "ok"

        # Cache setzen
        self._ai_report_cache = report  # type: ignore[attr-defined]
        return report

    # ------------------------------------------------------------------
    # BLOCK BUILDERS
    # ------------------------------------------------------------------

    def _compute_real_yield_metrics(self, ry: pd.Series) -> Dict[str, Any]:
        s = ry.dropna()
        if len(s) < 20:
            return {"status": "insufficient_data"}

        last = float(s.iloc[-1])

        # ~3 months trading days
        chg_3m = None
        if len(s) > 63:
            chg_3m = float(s.iloc[-1] - s.iloc[-64])

        # ~6 months trading days
        chg_6m = None
        if len(s) > 126:
            chg_6m = float(s.iloc[-1] - s.iloc[-127])

        regime = "neutral"
        if chg_3m is not None:
            if chg_3m <= -0.25:
                regime = "tailwind"
            elif chg_3m >= 0.25:
                regime = "headwind"

        return {
            "status": "ok",
            "real_yield_last": last,
            "real_yield_change_3m": chg_3m,
            "real_yield_change_6m": chg_6m,
            "regime": regime,
        }

    def _compute_usd_metrics(self, usd: pd.Series) -> Dict[str, Any]:
        s = usd.dropna()
        if len(s) < 20:
            return {"status": "insufficient_data"}

        last = float(s.iloc[-1])
        chg_3m_pct = None
        if len(s) > 63:
            chg_3m_pct = float((s.iloc[-1] / s.iloc[-64] - 1.0) * 100.0)

        trend = "flat"
        if chg_3m_pct is not None:
            if chg_3m_pct > 1.0:
                trend = "strengthening (headwind)"
            elif chg_3m_pct < -1.0:
                trend = "weakening (tailwind)"

        return {
            "status": "ok",
            "usd_last": last,
            "usd_change_3m_pct": chg_3m_pct,
            "trend": trend,
        }

    def _compute_vix_metrics(self, vix: pd.Series) -> Dict[str, Any]:
        s = vix.dropna()
        if len(s) < 20:
            return {"status": "insufficient_data"}

        last = float(s.iloc[-1])
        chg_3m_pct = None
        if len(s) > 63:
            chg_3m_pct = float((s.iloc[-1] / s.iloc[-64] - 1.0) * 100.0)

        regime = "neutral"
        # Simple, explainable heuristic:
        # - VIX > 20 and rising => risk-off
        # - VIX falling materially => risk-on bias
        if chg_3m_pct is not None:
            if last > 20.0 and chg_3m_pct > 10.0:
                regime = "risk_off"
            elif chg_3m_pct < -10.0:
                regime = "risk_on"

        return {
            "status": "ok",
            "vix_last": last,
            "vix_change_3m_pct": chg_3m_pct,
            "risk_regime": regime,
        }


    def _build_m2_liquidity_block(
            self,
            *,
            window_start: pd.Timestamp,
            window_end: pd.Timestamp,
            include_series: bool,
    ) -> Dict[str, Any]:
        btc_df = self.data.get("btc_price")
        m2_df = self.data.get("us_m2")

        if btc_df is None or btc_df.empty or m2_df is None or m2_df.empty:
            return {
                "status": "missing_data",
                "error": self.data.get("us_m2_error"),
            }

        # BTC daily (for both windows)
        btc = btc_df.copy()
        btc["timestamp"] = pd.to_datetime(btc["timestamp"], utc=True)
        btc_close_d = (
            btc.set_index("timestamp")["close"]
            .sort_index()
            .resample("D").last()
            .dropna()
        )

        # M2 daily (ffill) + shift 70d
        m2 = m2_df.copy()
        m2["timestamp"] = pd.to_datetime(m2["timestamp"], utc=True, errors="coerce")
        m2 = m2.dropna(subset=["timestamp"]).sort_values("timestamp")
        provider_start = m2["timestamp"].iloc[0]
        provider_end = m2["timestamp"].iloc[-1]

        # App window metrics (use buffer for stable rolling calc)
        start_buf = window_start - pd.Timedelta(days=260)
        end_buf = window_end

        m2_d_buf = align_series_daily_and_clip(
            m2, start=start_buf, end=end_buf, value_col="value", method="ffill"
        )
        m2_shift_buf = m2_d_buf.shift(70)

        btc_buf = self._clip_index(btc_close_d, start_buf, end_buf)
        df_buf = pd.DataFrame({"btc": btc_buf, "m2_shift": m2_shift_buf}).dropna()

        app_metrics = self._compute_liquidity_metrics(df_buf, m2_d_buf, m2_shift_buf)
        app_ai = summarize_liquidity_m2_btc(values=app_metrics, max_words=90)

        block: Dict[str, Any] = {
            "delay_days": 70,
            "app_window": {
                "range": [window_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                "metrics": app_metrics,
                "regime": app_metrics.get("liquidity_regime"),
                "ai_interpretation": app_ai,
            },
        }

        # Provider/Overview window (capped to max 5y, if applicable)
        # Use provider span from M2 series; overview only if it adds value vs. app window
        if should_use_overview(
                provider_start=provider_start,
                provider_end=provider_end,
                window_start=window_start,
                window_end=window_end,
                ratio_threshold=1.2,
        ):
            over_start = max(provider_start, window_end - pd.Timedelta(days=365 * 5))
            over_end = window_end

            # buffer for shift/rolling
            over_start_buf = over_start - pd.Timedelta(days=260)

            m2_d_over = align_series_daily_and_clip(
                m2, start=over_start_buf, end=over_end, value_col="value", method="ffill"
            )
            m2_shift_over = m2_d_over.shift(70)
            btc_over = self._clip_index(btc_close_d, over_start_buf, over_end)
            df_over = pd.DataFrame({"btc": btc_over, "m2_shift": m2_shift_over}).dropna()

            prov_metrics = self._compute_liquidity_metrics(df_over, m2_d_over, m2_shift_over)
            prov_ai = summarize_liquidity_m2_btc(values=prov_metrics, max_words=70)

            provider_payload = {
                "range": [over_start.strftime("%Y-%m-%d"), over_end.strftime("%Y-%m-%d")],
                "metrics": prov_metrics,
                "regime": prov_metrics.get("liquidity_regime"),
                "ai_interpretation": prov_ai,
            }

            if include_series:
                # very small: last 12 weekly points
                df_w = df_over.resample("W-FRI").last().dropna()
                provider_payload["series"] = {
                    "btc_close_weekly_12": self._series_to_list(df_w["btc"], max_points=12),
                    "m2_shifted_weekly_12": self._series_to_list(df_w["m2_shift"], max_points=12),
                }

            block["provider_window"] = provider_payload
        else:
            block["provider_window"] = {"status": "not_applicable"}

        if include_series:
            df_w_app = df_buf.resample("W-FRI").last().dropna()
            block["app_window"]["series"] = {
                "btc_close_weekly_12": self._series_to_list(df_w_app["btc"], max_points=12),
                "m2_shifted_weekly_12": self._series_to_list(df_w_app["m2_shift"], max_points=12),
            }

        return block

    def _build_yield_curve_block(
            self,
            *,
            window_start: pd.Timestamp,
            window_end: pd.Timestamp,
            include_series: bool,
    ) -> Dict[str, Any]:
        from utils.ai_utils import summarize_yield_curve_btc

        dgs2_df = self.data.get("fred_dgs2")
        dgs10_df = self.data.get("fred_dgs10")

        if dgs2_df is None or dgs2_df.empty or dgs10_df is None or dgs10_df.empty:
            return {
                "status": "missing_data",
                "error": self.data.get("fred_dgs2_error") or self.data.get("fred_dgs10_error"),
            }

        dgs2 = dgs2_df.copy()
        dgs10 = dgs10_df.copy()
        dgs2["timestamp"] = pd.to_datetime(dgs2["timestamp"], utc=True, errors="coerce")
        dgs10["timestamp"] = pd.to_datetime(dgs10["timestamp"], utc=True, errors="coerce")
        dgs2 = dgs2.dropna(subset=["timestamp"]).sort_values("timestamp")
        dgs10 = dgs10.dropna(subset=["timestamp"]).sort_values("timestamp")

        provider_start = max(dgs2["timestamp"].iloc[0], dgs10["timestamp"].iloc[0])
        provider_end = min(dgs2["timestamp"].iloc[-1], dgs10["timestamp"].iloc[-1])

        # --- App window ---
        s2_app = align_series_daily_and_clip(dgs2, start=window_start, end=window_end, value_col="value",
                                             method="ffill")
        s10_app = align_series_daily_and_clip(dgs10, start=window_start, end=window_end, value_col="value",
                                              method="ffill")

        m_app = self._compute_yield_curve_metrics(s2_app, s10_app)

        txt_app = summarize_yield_curve_btc(
            values={
                "window": [window_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                "metrics": m_app,
            },
            max_words=130,
        )

        out: Dict[str, Any] = {
            "app_window": {
                "range": [window_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                "metrics": m_app,
                "regime": m_app.get("regime"),
                "ai_interpretation": txt_app,
            }
        }

        # --- Provider / overview ---
        if should_use_overview(
                provider_start=provider_start,
                provider_end=provider_end,
                window_start=window_start,
                window_end=window_end,
                ratio_threshold=1.2,
        ):
            over_start = max(provider_start, window_end - pd.Timedelta(days=365 * 5))

            s2_over = align_series_daily_and_clip(dgs2, start=over_start, end=window_end, value_col="value",
                                                  method="ffill")
            s10_over = align_series_daily_and_clip(dgs10, start=over_start, end=window_end, value_col="value",
                                                   method="ffill")

            m_over = self._compute_yield_curve_metrics(s2_over, s10_over)

            txt_over = summarize_yield_curve_btc(
                values={
                    "window": [over_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                    "metrics": m_over,
                },
                max_words=110,
            )

            out["provider_window"] = {
                "range": [over_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                "metrics": m_over,
                "regime": m_over.get("regime"),
                "ai_interpretation": txt_over,
            }
        else:
            out["provider_window"] = {"status": "not_applicable"}

        return out

    def _build_walcl_block(
            self,
            *,
            window_start: pd.Timestamp,
            window_end: pd.Timestamp,
            include_series: bool,
    ) -> Dict[str, Any]:
        walcl_df = self.data.get("fred_walcl")
        if walcl_df is None or walcl_df.empty:
            return {
                "status": "missing_data",
                "error": self.data.get("fred_walcl_error"),
            }

        walcl_tmp = walcl_df.copy()
        walcl_tmp["timestamp"] = pd.to_datetime(walcl_tmp["timestamp"], utc=True, errors="coerce")
        walcl_tmp = walcl_tmp.dropna(subset=["timestamp"]).sort_values("timestamp")

        provider_start = walcl_tmp["timestamp"].iloc[0]
        provider_end = walcl_tmp["timestamp"].iloc[-1]

        # Weekly series (best for WALCL)
        walcl_w = walcl_tmp.set_index("timestamp")["value"].dropna().resample("W-FRI").last().dropna()

        # App window (clip)
        walcl_app = self._clip_index(walcl_w, window_start, window_end)
        app_metrics = self._compute_walcl_metrics(walcl_w)  # metrics should use full; but label still valid
        # If you want strictly app-based metrics, we can compute from walcl_app;
        # for now keep stable metrics from full weekly series.
        app_ai = summarize_fed_balance_sheet(values=app_metrics, max_words=80)

        block: Dict[str, Any] = {
            "app_window": {
                "range": [window_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                "metrics": app_metrics,
                "regime": app_metrics.get("trend"),
                "ai_interpretation": app_ai,
            }
        }

        if include_series:
            block["app_window"]["series"] = {
                "walcl_weekly_12": self._series_to_list(walcl_app, max_points=12),
                "walcl_weekly_pct_change_12": self._series_to_list(walcl_app.pct_change().mul(100.0), max_points=12),
            }

        # Provider window if overview makes sense
        if should_use_overview(
                provider_start=provider_start,
                provider_end=provider_end,
                window_start=window_start,
                window_end=window_end,
                ratio_threshold=1.2,
        ):
            over_start = max(provider_start, window_end - pd.Timedelta(days=365 * 5))
            over_end = window_end

            walcl_over = self._clip_index(walcl_w, over_start, over_end)
            prov_metrics = self._compute_walcl_metrics(walcl_over)
            prov_ai = summarize_fed_balance_sheet(values=prov_metrics, max_words=60)

            payload = {
                "range": [over_start.strftime("%Y-%m-%d"), over_end.strftime("%Y-%m-%d")],
                "metrics": prov_metrics,
                "regime": prov_metrics.get("trend"),
                "ai_interpretation": prov_ai,
            }

            if include_series:
                payload["series"] = {
                    "walcl_weekly_12": self._series_to_list(walcl_over, max_points=12),
                    "walcl_weekly_pct_change_12": self._series_to_list(walcl_over.pct_change().mul(100.0),
                                                                       max_points=12),
                }

            block["provider_window"] = payload
        else:
            block["provider_window"] = {"status": "not_applicable"}

        return block

    def _build_real_yields_block(self, *, window_start: pd.Timestamp, window_end: pd.Timestamp, include_series: bool) -> \
    Dict[str, Any]:
        dfii10_df = self.data.get("fred_dfii10")
        if dfii10_df is None or dfii10_df.empty:
            return {"status": "missing_data", "error": self.data.get("fred_dfii10_error")}

        dfii = dfii10_df.copy()
        dfii["timestamp"] = pd.to_datetime(dfii["timestamp"], utc=True, errors="coerce")
        dfii = dfii.dropna(subset=["timestamp"]).sort_values("timestamp")
        provider_start = dfii["timestamp"].iloc[0]
        provider_end = dfii["timestamp"].iloc[-1]

        # app window
        ry_app = align_series_daily_and_clip(dfii, start=window_start, end=window_end, value_col="value",
                                             method="ffill")
        m_app = self._compute_real_yield_metrics(ry_app)
        txt_app = self._summarize_real_yields_overlay(m_app)

        out = {
            "app_window": {
                "range": [window_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                "metrics": m_app,
                "regime": m_app.get("regime"),
                "ai_interpretation": txt_app,
            }
        }

        if should_use_overview(provider_start=provider_start, provider_end=provider_end, window_start=window_start,
                               window_end=window_end, ratio_threshold=1.2):
            over_start = max(provider_start, window_end - pd.Timedelta(days=365 * 5))
            ry_over = align_series_daily_and_clip(dfii, start=over_start, end=window_end, value_col="value",
                                                  method="ffill")
            m_over = self._compute_real_yield_metrics(ry_over)
            txt_over = self._summarize_real_yields_overlay(m_over)

            payload = {
                "range": [over_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                "metrics": m_over,
                "regime": m_over.get("regime"),
                "ai_interpretation": txt_over,
            }

            if include_series:
                w = ry_over.resample("W-FRI").last().dropna()
                payload["series"] = {"dfii10_weekly_12": self._series_to_list(w, max_points=12)}

            out["provider_window"] = payload
        else:
            out["provider_window"] = {"status": "not_applicable"}

        if include_series:
            w = ry_app.resample("W-FRI").last().dropna()
            out["app_window"]["series"] = {"dfii10_weekly_12": self._series_to_list(w, max_points=12)}

        return out

    def _build_usd_risk_block(
            self,
            *,
            window_start: pd.Timestamp,
            window_end: pd.Timestamp,
            include_series: bool,
    ) -> Dict[str, Any]:
        from utils.ai_utils import summarize_usd_btc, summarize_vix_btc

        usd_df = self.data.get("fred_dtwexbgs")
        vix_df = self.data.get("fred_vixcls")

        if usd_df is None or usd_df.empty:
            return {"status": "missing_data", "error": self.data.get("fred_dtwexbgs_error")}
        if vix_df is None or vix_df.empty:
            return {"status": "missing_data", "error": self.data.get("fred_vixcls_error")}

        usd = usd_df.copy()
        usd["timestamp"] = pd.to_datetime(usd["timestamp"], utc=True, errors="coerce")
        usd = usd.dropna(subset=["timestamp"]).sort_values("timestamp")

        vix = vix_df.copy()
        vix["timestamp"] = pd.to_datetime(vix["timestamp"], utc=True, errors="coerce")
        vix = vix.dropna(subset=["timestamp"]).sort_values("timestamp")

        provider_start = max(usd["timestamp"].iloc[0], vix["timestamp"].iloc[0])
        provider_end = min(usd["timestamp"].iloc[-1], vix["timestamp"].iloc[-1])

        # --- App window ---
        usd_app = align_series_daily_and_clip(
            usd, start=window_start, end=window_end, value_col="value", method="ffill"
        )
        vix_app = align_series_daily_and_clip(
            vix, start=window_start, end=window_end, value_col="value", method="ffill"
        )

        usd_m = self._compute_usd_metrics(usd_app)
        vix_m = self._compute_vix_metrics(vix_app)

        txt_app = (
                summarize_usd_btc(
                    values={"window": [window_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                            "metrics": usd_m},
                    max_words=90,
                )
                + " "
                + summarize_vix_btc(
            values={"window": [window_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")], "metrics": vix_m},
            max_words=90,
        )
        )

        out: Dict[str, Any] = {
            "app_window": {
                "range": [window_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                "usd_metrics": usd_m,
                "vix_metrics": vix_m,
                "ai_interpretation": txt_app,
            }
        }

        # --- Provider / overview ---
        if should_use_overview(
                provider_start=provider_start,
                provider_end=provider_end,
                window_start=window_start,
                window_end=window_end,
                ratio_threshold=1.2,
        ):
            over_start = max(provider_start, window_end - pd.Timedelta(days=365 * 5))

            usd_over = align_series_daily_and_clip(
                usd, start=over_start, end=window_end, value_col="value", method="ffill"
            )
            vix_over = align_series_daily_and_clip(
                vix, start=over_start, end=window_end, value_col="value", method="ffill"
            )

            usd_m_over = self._compute_usd_metrics(usd_over)
            vix_m_over = self._compute_vix_metrics(vix_over)

            txt_over = (
                    summarize_usd_btc(
                        values={"window": [over_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                                "metrics": usd_m_over},
                        max_words=80,
                    )
                    + " "
                    + summarize_vix_btc(
                values={"window": [over_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                        "metrics": vix_m_over},
                max_words=80,
            )
            )

            out["provider_window"] = {
                "range": [over_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                "usd_metrics": usd_m_over,
                "vix_metrics": vix_m_over,
                "ai_interpretation": txt_over,
            }
        else:
            out["provider_window"] = {"status": "not_applicable"}

        return out

    def _build_real_yields_block(
            self,
            *,
            window_start: pd.Timestamp,
            window_end: pd.Timestamp,
            include_series: bool,
    ) -> Dict[str, Any]:
        from utils.ai_utils import summarize_real_yields_btc

        dfii10_df = self.data.get("fred_dfii10")
        if dfii10_df is None or dfii10_df.empty:
            return {"status": "missing_data", "error": self.data.get("fred_dfii10_error")}

        dfii = dfii10_df.copy()
        dfii["timestamp"] = pd.to_datetime(dfii["timestamp"], utc=True, errors="coerce")
        dfii = dfii.dropna(subset=["timestamp"]).sort_values("timestamp")

        provider_start = dfii["timestamp"].iloc[0]
        provider_end = dfii["timestamp"].iloc[-1]

        # --- App window ---
        ry_app = align_series_daily_and_clip(
            dfii, start=window_start, end=window_end, value_col="value", method="ffill"
        )
        m_app = self._compute_real_yield_metrics(ry_app)

        txt_app = summarize_real_yields_btc(
            values={
                "window": [window_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                "metrics": m_app,
            },
            max_words=140,
        )

        out: Dict[str, Any] = {
            "app_window": {
                "range": [window_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                "metrics": m_app,
                "regime": m_app.get("regime"),
                "ai_interpretation": txt_app,
            }
        }

        # --- Provider / overview ---
        if should_use_overview(
                provider_start=provider_start,
                provider_end=provider_end,
                window_start=window_start,
                window_end=window_end,
                ratio_threshold=1.2,
        ):
            over_start = max(provider_start, window_end - pd.Timedelta(days=365 * 5))

            ry_over = align_series_daily_and_clip(
                dfii, start=over_start, end=window_end, value_col="value", method="ffill"
            )
            m_over = self._compute_real_yield_metrics(ry_over)

            txt_over = summarize_real_yields_btc(
                values={
                    "window": [over_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                    "metrics": m_over,
                },
                max_words=120,
            )

            payload = {
                "range": [over_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                "metrics": m_over,
                "regime": m_over.get("regime"),
                "ai_interpretation": txt_over,
            }

            if include_series:
                w = ry_over.resample("W-FRI").last().dropna()
                payload["series"] = {
                    "dfii10_weekly_12": self._series_to_list(w, max_points=12)
                }

            out["provider_window"] = payload
        else:
            out["provider_window"] = {"status": "not_applicable"}

        return out

    def generate_user_report(self) -> str:
        chart_texts: List[Dict[str, str]] = []

        # =================================================
        # 0) MACRO SUMMARY (Scorecard -> DE AI Summary)
        # =================================================
        try:
            # Wir bauen eine Scorecard aus den bereits verfügbaren Block-Outs.
            # Dafür nutzen wir den AI-Report-Builder lokal (ohne Serien).
            include_series = False

            # Falls du bereits generate_ai_report() refaktoriert hast und es schnell ist:
            ai_tmp = self.generate_ai_report()
            scorecard = ai_tmp.get("raw")["macro_scorecard"]

            if scorecard and scorecard.get("status") == "ok":
                ai_macro_summary = summarize_macro_scorecard_de(scorecard, max_words=120)
                fig_summary = self._stub_fig("Macro Summary (AI)")
                chart_path_summary = save_fig_png(fig_summary, base_name="macro_summary", output_dir="reports/user_reports")

                chart_texts.append({
                    "title": "Macro Summary",
                    "chart_path": chart_path_summary,
                    "text": format_ai_text_html(ai_macro_summary, title="AI Interpretation"),
                })
        except Exception as e:
            # Optional: still show a small note in the user report without breaking generation
            fig_summary = self._stub_fig("Macro Summary nicht verfügbar")
            chart_path_summary = save_fig_png(fig_summary, base_name="macro_summary", output_dir="reports/user_reports")
            chart_texts.append({
                "title": "Macro Summary",
                "chart_path": chart_path_summary,
                "text": f"<p><b>Macro Summary nicht verfügbar:</b> {str(e)}</p>",
            })


        # =================================================
        # A) NEWS BLOCK (Headlines + AI Interpretation)
        # =================================================
        news = (self.data.get("finnhub_news_crypto") or [])[:10]

        fig_news = self._plot_news_sources(news)
        chart_path_news = save_fig_png(fig_news, base_name="macro_news_sources", output_dir="reports/user_reports")

        ai_news = summarize_crypto_news_headlines(
            headlines=[self._headline_compact(n) for n in news],
            max_words=140,
        )

        html_news = self._render_user_html(news=news, ai_summary=ai_news)

        chart_texts.append({
            "title": "Crypto News (24h)",
            "chart_path": chart_path_news,
            "text": html_news,
        })

        # =================================================
        # B) M2 BLOCK (US M2 shifted 10w vs BTC) – optional
        # =================================================
        m2_df = self.data.get("us_m2")
        btc_df_app = self.data.get("btc_price")

        if m2_df is not None and not m2_df.empty and btc_df_app is not None and not btc_df_app.empty:
            window_start, window_end = get_analysis_window_from_btc(btc_df_app, buffer_days=0)

            # BTC zoom uses app data (100d)
            btc_zoom = (
                btc_df_app.assign(timestamp=lambda x: pd.to_datetime(x["timestamp"], utc=True))
                .set_index("timestamp")["close"]
                .resample("D").last().dropna()
                .loc[window_start:window_end]
            )

            # M2: need buffer for shift calc internally (but for user plot we want aligned)
            # For plotting we do not need huge buffer; we can compute shift on a larger span though
            start_buf = window_start - pd.Timedelta(days=260)
            end_buf = window_end

            m2_daily = align_series_daily_and_clip(m2_df, start=start_buf, end=end_buf, value_col="value",
                                                   method="ffill")
            m2_shift = m2_daily.shift(70)

            # Zoom df (strict app window)
            df_zoom = pd.DataFrame({
                "btc": btc_zoom,
                "m2_shift_tril": (m2_shift.loc[window_start:window_end] / 1000.0),
            }).dropna()

            # Metrics computed on buffered alignment (more stable)
            btc_buf = (
                btc_df_app.assign(timestamp=lambda x: pd.to_datetime(x["timestamp"], utc=True))
                .set_index("timestamp")["close"]
                .resample("D").last().dropna()
                .loc[start_buf:end_buf]
            )
            df_buf = pd.DataFrame({"btc": btc_buf, "m2_shift": m2_shift.loc[start_buf:end_buf]}).dropna()
            metrics = self._compute_liquidity_metrics(df_buf, m2_daily, m2_shift)
            ai_m2 = summarize_liquidity_m2_btc(values=metrics, max_words=140)

            # Overview needs longer BTC; fetch extra just for macro overview
            btc_over_df = fetch_btc_price(timeframe="1d", limit=2000)
            btc_over = (
                btc_over_df.assign(timestamp=lambda x: pd.to_datetime(x["timestamp"], utc=True))
                .set_index("timestamp")["close"]
                .resample("D").last().dropna()
            )

            # Overview range: max 5y if possible
            over_start = max(btc_over.index.min(), window_end - pd.Timedelta(days=365 * 5))
            btc_over = btc_over.loc[over_start:window_end]

            # M2 for overview: align to same over range (+ shift)
            m2_over_daily = align_series_daily_and_clip(m2_df, start=over_start - pd.Timedelta(days=260),
                                                        end=window_end, value_col="value", method="ffill")
            m2_over_shift = (m2_over_daily.shift(70) / 1000.0).loc[over_start:window_end]

            df_over = pd.DataFrame({
                "btc": btc_over,
                "m2_shift_tril": m2_over_shift,
            }).dropna()

            badge = f"Liquidity Regime: {metrics.get('liquidity_regime', 'neutral').upper()} (delay 10w)"

            fig = plot_overview_and_zoom_dual_axis(
                df_over=df_over,
                df_zoom=df_zoom,
                left_col="btc",
                right_col="m2_shift_tril",
                left_label="BTC Close",
                right_label="US M2 shifted +10w",
                left_ylabel="BTC (USD)",
                right_ylabel="US M2 (Trillion USD)",
                window_start=window_start,
                window_end=window_end,
                title_over="BTC vs US M2 Liquidity (10w delay) – Overview (max 5y)",
                title_zoom="BTC vs US M2 Liquidity (10w delay) – App Window",
                badge_text=badge,
            )

            chart_path = save_fig_png(fig, base_name="macro_m2_vs_btc_overview_zoom", output_dir="reports/user_reports")

            chart_texts.append({
                "title": "US M2 Liquidity vs BTC (10w delay)",
                "chart_path": chart_path,
                "text": format_ai_text_html(ai_m2, title="AI Interpretation"),
            })

        # --- Yield Curve block ---
        dgs2_df = self.data.get("fred_dgs2")
        dgs10_df = self.data.get("fred_dgs10")

        if dgs2_df is not None and not dgs2_df.empty and dgs10_df is not None and not dgs10_df.empty:
            window_start, window_end = get_analysis_window_from_btc(self.data["btc_price"], buffer_days=0)

            dgs2_full = dgs2_df.copy()
            dgs10_full = dgs10_df.copy()
            dgs2_full["timestamp"] = pd.to_datetime(dgs2_full["timestamp"], utc=True, errors="coerce")
            dgs10_full["timestamp"] = pd.to_datetime(dgs10_full["timestamp"], utc=True, errors="coerce")
            dgs2_full = dgs2_full.dropna(subset=["timestamp"]).sort_values("timestamp")
            dgs10_full = dgs10_full.dropna(subset=["timestamp"]).sort_values("timestamp")

            provider_start = max(dgs2_full["timestamp"].iloc[0], dgs10_full["timestamp"].iloc[0])
            provider_end = min(dgs2_full["timestamp"].iloc[-1], dgs10_full["timestamp"].iloc[-1])

            # Zoom (App Window)
            s2_zoom = align_series_daily_and_clip(dgs2_full, start=window_start, end=window_end, value_col="value",
                                                  method="ffill")
            s10_zoom = align_series_daily_and_clip(dgs10_full, start=window_start, end=window_end, value_col="value",
                                                   method="ffill")
            df_zoom = pd.DataFrame({"dgs2": s2_zoom, "dgs10": s10_zoom}).dropna()

            # Metrics + AI (Regime aus Zoom ausreichend; optional später aus Overview)
            yc_metrics = self._compute_yield_curve_metrics(df_zoom["dgs2"], df_zoom["dgs10"])
            ai_yc = summarize_yield_curve_btc(values=yc_metrics, max_words=130)

            if should_use_overview(
                    provider_start=provider_start,
                    provider_end=provider_end,
                    window_start=window_start,
                    window_end=window_end,
                    ratio_threshold=1.2,
            ):
                over_start = max(provider_start, window_end - pd.Timedelta(days=365 * 5))

                s2_over = align_series_daily_and_clip(dgs2_full, start=over_start, end=window_end, value_col="value",
                                                      method="ffill")
                s10_over = align_series_daily_and_clip(dgs10_full, start=over_start, end=window_end, value_col="value",
                                                       method="ffill")
                df_over = pd.DataFrame({"dgs2": s2_over, "dgs10": s10_over}).dropna()

                fig = plot_overview_and_zoom_two_lines(
                    df_over=df_over,
                    df_zoom=df_zoom,
                    col1="dgs2",
                    col2="dgs10",
                    label1="US 2Y (DGS2)",
                    label2="US 10Y (DGS10)",
                    window_start=window_start,
                    window_end=window_end,
                    title_over="Yield Curve (2Y vs 10Y) – Overview (max 5y)",
                    title_zoom="Yield Curve (2Y vs 10Y) – App Window",
                    ylabel="Yield (%)",
                    regime_text=f"Regime: {yc_metrics.get('regime', 'n/a')}",
                )
            else:
                # Fallback: only zoom
                fig = plt.figure(figsize=(9, 4.2))
                plt.plot(df_zoom.index, df_zoom["dgs2"], color="tab:orange", label="US 2Y (DGS2)", linewidth=2.0)
                plt.plot(df_zoom.index, df_zoom["dgs10"], color="tab:blue", label="US 10Y (DGS10)", linewidth=2.0)
                plt.title("Yield Curve (2Y vs 10Y) – App Window")
                plt.ylabel("Yield (%)")
                plt.grid(True, alpha=0.3)
                plt.legend(loc="upper left", frameon=False)
                plt.tight_layout()

            chart_path = save_fig_png(fig, base_name="macro_yield_curve_2y_10y", output_dir="reports/user_reports")

            chart_texts.append({
                "title": "Yield Curve (FRED: 2Y vs 10Y)",
                "chart_path": chart_path,
                "text": format_ai_text_html(ai_yc, title="AI Interpretation"),
            })

        # --- Fed Balance Sheet block ---
        walcl_df = self.data.get("fred_walcl")

        if walcl_df is not None and not walcl_df.empty:
            # App window aus BTC ableiten (100d)
            window_start, window_end = get_analysis_window_from_btc(self.data["btc_price"], buffer_days=0)

            # WALCL als daily series (ffill) über Provider-Historie (keine harten Clip-Grenzen hier)
            walcl_tmp = walcl_df.copy()
            walcl_tmp["timestamp"] = pd.to_datetime(walcl_tmp["timestamp"], utc=True, errors="coerce")
            walcl_tmp = walcl_tmp.dropna(subset=["timestamp"]).sort_values("timestamp")

            provider_start = walcl_tmp["timestamp"].iloc[0]
            provider_end = walcl_tmp["timestamp"].iloc[-1]

            # Zoom = exakt App-Window (daily ffill + clip)
            walcl_zoom = align_series_daily_and_clip(
                walcl_tmp,
                start=window_start,
                end=window_end,
                value_col="value",
                method="ffill",
            )

            # Overview: begrenze auf max. 5 Jahre zurück (sonst wird’s unlesbar)
            if should_use_overview(
                    provider_start=provider_start,
                    provider_end=provider_end,
                    window_start=window_start,
                    window_end=window_end,
                    ratio_threshold=1.2,
            ):
                over_start = max(provider_start, window_end - pd.Timedelta(days=365 * 5))
                walcl_over = align_series_daily_and_clip(
                    walcl_tmp,
                    start=over_start,
                    end=window_end,
                    value_col="value",
                    method="ffill",
                )

                # Optional: in Trillions USD skalieren (lesbarer)
                walcl_over_plot = walcl_over / 1000.0
                walcl_zoom_plot = walcl_zoom / 1000.0
                ylabel = "Trillion USD"

                fig = plot_overview_and_zoom_single(
                    series_over=walcl_over_plot,
                    series_zoom=walcl_zoom_plot,
                    window_start=window_start,
                    window_end=window_end,
                    title_over="Fed Balance Sheet (WALCL) – Overview (max 5y)",
                    title_zoom="Fed Balance Sheet (WALCL) – App Window",
                    ylabel=ylabel,
                )
            else:
                # Fallback: nur Zoom-Chart
                fig = plt.figure(figsize=(9, 4.2))
                plt.plot(walcl_zoom.index, (walcl_zoom / 1000.0).values)
                plt.title("Fed Balance Sheet (WALCL) – App Window")
                plt.ylabel("Trillion USD")
                plt.grid(True, alpha=0.3)
                plt.tight_layout()

            chart_path = save_fig_png(fig, base_name="macro_fed_walcl", output_dir="reports/user_reports")

            # (dein AI-Text bleibt wie gehabt)
            walcl_series_weekly = (
                walcl_tmp.set_index("timestamp")["value"].dropna().resample("W-FRI").last().dropna()
            )
            walcl_metrics = self._compute_walcl_metrics(walcl_series_weekly)
            ai_text = summarize_fed_balance_sheet(values=walcl_metrics, max_words=130)

            chart_texts.append({
                "title": "Fed Balance Sheet (FRED: WALCL)",
                "chart_path": chart_path,
                "text": format_ai_text_html(ai_text, title="AI Interpretation"),
            })

            # --- Real Yields block (DFII10) + BTC overlay ---
            dfii10_df = self.data.get("fred_dfii10")

            if dfii10_df is not None and not dfii10_df.empty:
                window_start, window_end = get_analysis_window_from_btc(self.data["btc_price"], buffer_days=0)

                # Provider range
                dfii_tmp = dfii10_df.copy()
                dfii_tmp["timestamp"] = pd.to_datetime(dfii_tmp["timestamp"], utc=True, errors="coerce")
                dfii_tmp = dfii_tmp.dropna(subset=["timestamp"]).sort_values("timestamp")
                provider_start = dfii_tmp["timestamp"].iloc[0]
                provider_end = dfii_tmp["timestamp"].iloc[-1]

                # BTC zoom (app window)
                btc_df_app = self.data.get("btc_price")
                btc_zoom = (
                    btc_df_app.assign(timestamp=lambda x: pd.to_datetime(x["timestamp"], utc=True))
                    .set_index("timestamp")["close"]
                    .resample("D").last().dropna()
                    .loc[window_start:window_end]
                )

                # DFII10 zoom
                dfii_zoom = align_series_daily_and_clip(
                    dfii_tmp,
                    start=window_start,
                    end=window_end,
                    value_col="value",
                    method="ffill",
                )

                df_zoom = pd.DataFrame({
                    "btc": btc_zoom,
                    "dfii10": dfii_zoom,
                }).dropna()

                # Overview: fetch longer BTC daily (max 5y)
                btc_over_df = fetch_btc_price(timeframe="1d", limit=2000)
                btc_over = (
                    btc_over_df.assign(timestamp=lambda x: pd.to_datetime(x["timestamp"], utc=True))
                    .set_index("timestamp")["close"]
                    .resample("D").last().dropna()
                )
                over_start = max(btc_over.index.min(), window_end - pd.Timedelta(days=365 * 5))
                btc_over = btc_over.loc[over_start:window_end]

                # DFII10 overview aligned to same
                dfii_over = align_series_daily_and_clip(
                    dfii_tmp,
                    start=over_start,
                    end=window_end,
                    value_col="value",
                    method="ffill",
                )

                df_over = pd.DataFrame({
                    "btc": btc_over,
                    "dfii10": dfii_over,
                }).dropna()

                # Metrics + AI
                ry_metrics = self._compute_real_yield_metrics(df_zoom["dfii10"])

                ry_payload = {
                    "window": [window_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                    "metrics": ry_metrics,
                }
                ai_ry = summarize_real_yields_btc(values=ry_payload, max_words=150)

                badge = f"Real Yield Regime: {ry_metrics.get('regime', 'n/a').upper()}"

                fig = plot_overview_and_zoom_dual_axis(
                    df_over=df_over,
                    df_zoom=df_zoom,
                    left_col="btc",
                    right_col="dfii10",
                    left_label="BTC Close",
                    right_label="10Y Real Yield (DFII10)",
                    left_ylabel="BTC (USD)",
                    right_ylabel="Real Yield (%)",
                    window_start=window_start,
                    window_end=window_end,
                    title_over="BTC vs US 10Y Real Yield (DFII10) – Overview (max 5y)",
                    title_zoom="BTC vs US 10Y Real Yield (DFII10) – App Window",
                    badge_text=badge,
                )

                chart_path = save_fig_png(fig, base_name="macro_btc_vs_real_yield_dfii10",
                                          output_dir="reports/user_reports")

                chart_texts.append({
                    "title": "BTC vs Real Yields (FRED: DFII10)",
                    "chart_path": chart_path,
                    "text": format_ai_text_html(ai_ry, title="AI Interpretation"),
                })

            # --- USD Broad Index (DTWEXBGS) block ---
            usd_df = self.data.get("fred_dtwexbgs")
            if usd_df is not None and not usd_df.empty:
                window_start, window_end = get_analysis_window_from_btc(self.data["btc_price"], buffer_days=0)

                usd_tmp = usd_df.copy()
                usd_tmp["timestamp"] = pd.to_datetime(usd_tmp["timestamp"], utc=True, errors="coerce")
                usd_tmp = usd_tmp.dropna(subset=["timestamp"]).sort_values("timestamp")

                provider_start = usd_tmp["timestamp"].iloc[0]
                provider_end = usd_tmp["timestamp"].iloc[-1]

                usd_zoom = align_series_daily_and_clip(
                    usd_tmp, start=window_start, end=window_end, value_col="value", method="ffill"
                )

                if should_use_overview(
                        provider_start=provider_start,
                        provider_end=provider_end,
                        window_start=window_start,
                        window_end=window_end,
                        ratio_threshold=1.2,
                ):
                    over_start = max(provider_start, window_end - pd.Timedelta(days=365 * 5))
                    usd_over = align_series_daily_and_clip(
                        usd_tmp, start=over_start, end=window_end, value_col="value", method="ffill"
                    )
                    fig = plot_overview_and_zoom_single(
                        series_over=usd_over,
                        series_zoom=usd_zoom,
                        window_start=window_start,
                        window_end=window_end,
                        title_over="USD Broad Index (DTWEXBGS) – Overview (max 5y)",
                        title_zoom="USD Broad Index (DTWEXBGS) – App Window",
                        ylabel="Index",
                    )
                else:
                    fig = plt.figure(figsize=(9, 4.2))
                    plt.plot(usd_zoom.index, usd_zoom.values)
                    plt.title("USD Broad Index (DTWEXBGS) – App Window")
                    plt.ylabel("Index")
                    plt.grid(True, alpha=0.3)
                    plt.tight_layout()

                chart_path = save_fig_png(fig, base_name="macro_usd_broad_dtwexbgs", output_dir="reports/user_reports")

                usd_metrics = self._compute_usd_metrics(usd_zoom)

                usd_payload = {
                    "window": [window_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                    "metrics": usd_metrics,
                }
                ai_usd = summarize_usd_btc(values=usd_payload, max_words=150)

                chart_texts.append({
                    "title": "USD Broad Index (FRED: DTWEXBGS)",
                    "chart_path": chart_path,
                    "text": format_ai_text_html(ai_usd, title="AI Interpretation"),
                })

            # --- VIX block (VIXCLS) ---
            vix_df = self.data.get("fred_vixcls")
            if vix_df is not None and not vix_df.empty:
                window_start, window_end = get_analysis_window_from_btc(self.data["btc_price"], buffer_days=0)

                vix_tmp = vix_df.copy()
                vix_tmp["timestamp"] = pd.to_datetime(vix_tmp["timestamp"], utc=True, errors="coerce")
                vix_tmp = vix_tmp.dropna(subset=["timestamp"]).sort_values("timestamp")

                provider_start = vix_tmp["timestamp"].iloc[0]
                provider_end = vix_tmp["timestamp"].iloc[-1]

                vix_zoom = align_series_daily_and_clip(
                    vix_tmp, start=window_start, end=window_end, value_col="value", method="ffill"
                )

                if should_use_overview(
                        provider_start=provider_start,
                        provider_end=provider_end,
                        window_start=window_start,
                        window_end=window_end,
                        ratio_threshold=1.2,
                ):
                    over_start = max(provider_start, window_end - pd.Timedelta(days=365 * 5))
                    vix_over = align_series_daily_and_clip(
                        vix_tmp, start=over_start, end=window_end, value_col="value", method="ffill"
                    )
                    fig = plot_overview_and_zoom_single(
                        series_over=vix_over,
                        series_zoom=vix_zoom,
                        window_start=window_start,
                        window_end=window_end,
                        title_over="VIX (VIXCLS) – Overview (max 5y)",
                        title_zoom="VIX (VIXCLS) – App Window",
                        ylabel="Index",
                    )
                else:
                    fig = plt.figure(figsize=(9, 4.2))
                    plt.plot(vix_zoom.index, vix_zoom.values)
                    plt.title("VIX (VIXCLS) – App Window")
                    plt.ylabel("Index")
                    plt.grid(True, alpha=0.3)
                    plt.tight_layout()

                chart_path = save_fig_png(fig, base_name="macro_vix_vixcls", output_dir="reports/user_reports")

                vix_metrics = self._compute_vix_metrics(vix_zoom)

                vix_payload = {
                    "window": [window_start.strftime("%Y-%m-%d"), window_end.strftime("%Y-%m-%d")],
                    "metrics": vix_metrics,
                }
                ai_vix = summarize_vix_btc(values=vix_payload, max_words=150)

                chart_texts.append({
                    "title": "Volatility / Risk Proxy (FRED: VIXCLS)",
                    "chart_path": chart_path,
                    "text": format_ai_text_html(ai_vix, title="AI Interpretation"),
                })

        return save_html_report(self.MODULE_NAME, chart_texts, output_dir="reports/user_reports")

    # -------------------------
    # Helpers
    # -------------------------

    def _series_to_list(self, s: pd.Series, max_points: int = 80):
        s = s.dropna()
        if len(s) > max_points:
            s = s.iloc[-max_points:]
        return [[idx.strftime("%Y-%m-%d"), float(val)] for idx, val in s.items()]

    def _clip_index(self, s: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
        return s.loc[(s.index >= start) & (s.index <= end)]

    def _headline_compact(self, n: dict) -> dict:
        return {
            "headline": (n.get("headline") or "").strip(),
            "source": (n.get("source") or "").strip(),
            "url": n.get("url") or "",
            "ts": n.get("datetime"),
        }

    def _plot_m2_vs_btc(self, df_norm: pd.DataFrame):
        fig = plt.figure(figsize=(9, 4.5))
        plt.plot(df_norm.index, df_norm["btc_idx"], label="BTC (Index)")
        plt.plot(df_norm.index, df_norm["m2_idx"], label="US M2 shifted +10w (Index)")
        plt.title("BTC vs US M2 Liquidity (10-week delay, indexed)")
        plt.xlabel("Date")
        plt.ylabel("Index (Start=100)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        return fig

    def _compute_liquidity_metrics(self, df: pd.DataFrame, m2_d: pd.Series, m2_d_shift: pd.Series) -> Dict[str, Any]:
        # YoY change on M2 (approx 365d)
        m2_yoy = None
        if len(m2_d) > 400:
            m2_yoy = float((m2_d.iloc[-1] / m2_d.iloc[-366] - 1.0) * 100.0)

        # 3M annualized change (approx 91d)
        m2_3m_ann = None
        if len(m2_d) > 120:
            chg = (m2_d.iloc[-1] / m2_d.iloc[-92] - 1.0)
            m2_3m_ann = float(((1.0 + chg) ** (365.0 / 91.0) - 1.0) * 100.0)

        # Correlation of daily returns (BTC) vs daily change in shifted M2 over 180d
        corr_180 = None
        if len(df) > 220:
            r_btc = np.log(df["btc"]).diff()
            r_m2 = np.log(df["m2_shift"]).diff()
            tmp = pd.DataFrame({"r_btc": r_btc, "r_m2": r_m2}).dropna()
            if len(tmp) > 180:
                corr_180 = float(tmp["r_btc"].tail(180).corr(tmp["r_m2"].tail(180)))

        # Regime label heuristic
        regime = "neutral"
        if m2_3m_ann is not None:
            if m2_3m_ann > 3.0:
                regime = "expanding"
            elif m2_3m_ann < 0.0:
                regime = "contracting"

        return {
            "m2_yoy_pct": m2_yoy,
            "m2_3m_annualized_pct": m2_3m_ann,
            "corr_180d_btc_vs_m2_shift": corr_180,
            "liquidity_regime": regime,
            "delay_assumption_days": 70,
            "last_btc_close": float(df["btc"].iloc[-1]),
            "last_m2_shift_value": float(df["m2_shift"].iloc[-1]),
        }

    def _stub_fig(self, text: str):
        fig = plt.figure(figsize=(8, 1.6))
        plt.axis("off")
        plt.text(0.01, 0.6, text, fontsize=12)
        return fig

    def _render_user_html(self, news: List[dict], ai_summary: str) -> str:
        if not news:
            err = self.data.get("finnhub_news_crypto_error")
            if err:
                return f"<p><b>News nicht verfügbar:</b> {err}</p>"
            return "<p>Keine News verfügbar.</p>"

        lis = ""
        for n in news:
            headline = (n.get("headline") or "").strip()
            source = (n.get("source") or "").strip()
            url = n.get("url") or ""

            if url:
                lis += (
                    f"<li><b>{headline}</b> "
                    f"<span class='muted'>({source})</span> – "
                    f"<a href='{url}' target='_blank'>link</a></li>"
                )
            else:
                lis += f"<li><b>{headline}</b> <span class='muted'>({source})</span></li>"

        return (
            "<div class='text-block'>"
            "<p><b>Headlines</b></p>"
            f"<ul>{lis}</ul>"
            "<hr/>"
            "<p><b>AI Interpretation</b></p>"
            f"<p>{ai_summary}</p>"
            "</div>"
        )

    def _plot_m2_vs_btc_dual_axis(self, df: pd.DataFrame, regime: str):
        fig, ax1 = plt.subplots(figsize=(9, 4.5))

        btc_color = "tab:orange"
        m2_color = "tab:blue"

        l1, = ax1.plot(df.index, df["btc"], color=btc_color, label="BTC Close (USD)", linewidth=2.0)
        ax1.set_ylabel("BTC (USD)", color=btc_color)
        ax1.tick_params(axis="y", labelcolor=btc_color)
        ax1.set_xlabel("Date")
        ax1.set_title("BTC vs US M2 Liquidity (10-week delay)")
        ax1.grid(True, alpha=0.3)

        ax2 = ax1.twinx()
        l2, = ax2.plot(df.index, df["m2_shift"] / 1000.0, color=m2_color, label="US M2 shifted +10w", linewidth=2.0)
        ax2.set_ylabel("US M2 (Trillion USD)", color=m2_color)
        ax2.tick_params(axis="y", labelcolor=m2_color)

        # --- Regime badge ---
        regime_norm = (regime or "neutral").lower().strip()
        if regime_norm == "expanding":
            badge_text = "Liquidity Regime: EXPANDING (Tailwind)"
            badge_face = "#e6f4ea"  # light green
            badge_edge = "#34a853"  # green
        elif regime_norm == "contracting":
            badge_text = "Liquidity Regime: CONTRACTING (Headwind)"
            badge_face = "#fce8e6"  # light red
            badge_edge = "#ea4335"  # red
        else:
            badge_text = "Liquidity Regime: NEUTRAL"
            badge_face = "#fff4e5"  # light yellow
            badge_edge = "#fbbc04"  # yellow

        ax1.text(
            0.01, 0.98,
            badge_text,
            transform=ax1.transAxes,
            va="top", ha="left",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_face, edgecolor=badge_edge, alpha=0.95),
        )

        ax1.legend(handles=[l1, l2], loc="upper left", frameon=False)
        fig.tight_layout()
        return fig

    from collections import Counter

    def _plot_news_sources(self, news: list[dict]):
        # Count by source
        sources = [(n.get("source") or "unknown").strip() for n in news if (n.get("headline") or "").strip()]
        c = Counter(sources)
        top = c.most_common(8)

        labels = [k for k, _ in top] or ["no data"]
        values = [v for _, v in top] or [0]

        fig = plt.figure(figsize=(9, 3.8))
        plt.bar(labels, values)
        plt.title("Crypto News – Top Sources (last batch)")
        plt.ylabel("Headlines count")
        plt.xticks(rotation=25, ha="right")
        plt.grid(True, axis="y", alpha=0.25)
        plt.tight_layout()
        return fig

    def _compute_yield_curve_metrics(self, dgs2: pd.Series, dgs10: pd.Series) -> dict:
        # Align + dropna
        df = pd.DataFrame({"dgs2": dgs2, "dgs10": dgs10}).dropna()
        if df.empty:
            return {"status": "empty"}

        spread = df["dgs10"] - df["dgs2"]

        # 3M slope of spread (rough)
        spread_3m = None
        if len(spread) > 65:
            spread_3m = float(spread.iloc[-1] - spread.iloc[-66])

        last2 = float(df["dgs2"].iloc[-1])
        last10 = float(df["dgs10"].iloc[-1])
        last_spread = float(spread.iloc[-1])

        # Regime label heuristic
        if last_spread < -0.25:
            regime = "deep inversion (risk-off)"
        elif last_spread < 0:
            regime = "inversion (risk-off bias)"
        elif last_spread < 0.25:
            regime = "flat (neutral)"
        else:
            regime = "steepening (risk-on bias)"

        return {
            "status": "ok",
            "dgs2": last2,
            "dgs10": last10,
            "spread_2s10s": last_spread,
            "spread_3m_change": spread_3m,
            "regime": regime,
        }

    def _plot_yield_curve_timeseries(self, df: pd.DataFrame, regime: str):
        fig, ax = plt.subplots(figsize=(9, 4.2))

        c2 = "tab:orange"
        c10 = "tab:blue"

        ax.plot(df.index, df["dgs2"], color=c2, label="US 2Y (DGS2)", linewidth=2.0)
        ax.plot(df.index, df["dgs10"], color=c10, label="US 10Y (DGS10)", linewidth=2.0)

        ax.set_title("US Treasury Yields (2Y vs 10Y)")
        ax.set_xlabel("Date")
        ax.set_ylabel("Yield (%)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", frameon=False)

        # Badge
        badge_face = "#fff4e5"
        badge_edge = "#fbbc04"
        if "risk-off" in (regime or "").lower():
            badge_face, badge_edge = "#fce8e6", "#ea4335"
        elif "risk-on" in (regime or "").lower():
            badge_face, badge_edge = "#e6f4ea", "#34a853"

        ax.text(
            0.01, 0.98,
            f"Regime: {regime}",
            transform=ax.transAxes,
            va="top", ha="left",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_face, edgecolor=badge_edge, alpha=0.95),
        )

        fig.tight_layout()
        return fig

    def _compute_walcl_metrics(self, walcl: pd.Series) -> dict:
        s = walcl.dropna()
        if len(s) < 10:
            return {"status": "insufficient_data"}

        # 13-week change (approx 3 months if weekly)
        chg_13w = None
        if len(s) > 13:
            chg_13w = float((s.iloc[-1] / s.iloc[-14] - 1.0) * 100.0)

        # 52-week change
        chg_52w = None
        if len(s) > 52:
            chg_52w = float((s.iloc[-1] / s.iloc[-53] - 1.0) * 100.0)

        trend = "flat"
        if chg_13w is not None:
            if chg_13w > 0.5:
                trend = "expanding (liquidity tailwind)"
            elif chg_13w < -0.5:
                trend = "contracting (liquidity headwind)"

        return {
            "status": "ok",
            "last_walcl": float(s.iloc[-1]),
            "change_13w_pct": chg_13w,
            "change_52w_pct": chg_52w,
            "trend": trend,
        }

    def _plot_walcl(self, s: pd.Series, trend: str):
        fig, ax = plt.subplots(figsize=(9, 4.2))

        c = "tab:blue"
        ax.plot(s.index, s / 1000.0, color=c, label="Fed Total Assets (WALCL)", linewidth=2.0)

        ax.set_title("Fed Balance Sheet (WALCL)")
        ax.set_xlabel("Date")
        ax.set_ylabel("Trillion USD")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", frameon=False)

        badge_face, badge_edge = "#fff4e5", "#fbbc04"
        if "headwind" in (trend or "").lower() or "contracting" in (trend or "").lower():
            badge_face, badge_edge = "#fce8e6", "#ea4335"
        elif "tailwind" in (trend or "").lower() or "expanding" in (trend or "").lower():
            badge_face, badge_edge = "#e6f4ea", "#34a853"

        ax.text(
            0.01, 0.98,
            f"Trend: {trend}",
            transform=ax.transAxes,
            va="top", ha="left",
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_face, edgecolor=badge_edge, alpha=0.95),
        )

        fig.tight_layout()
        return fig

    def _build_macro_scorecard(self, report: Dict[str, Any]) -> Dict[str, Any]:
        """
        Builds a compact macro scorecard for agent usage.
        """
        liq = report.get("m2_liquidity", {})
        ry = report.get("real_yields", {})
        usd = report.get("usd_risk", {})
        yc = report.get("yield_curve", {})
        walcl = report.get("fed_balance_sheet", {})

        s_liq, liq_tag = self._score_liquidity(liq)
        s_ry, ry_tag = self._score_real_yields(ry)
        s_usd, usd_tag = self._score_usd_risk(usd)
        s_yc, yc_tag = self._score_yield_curve(yc)
        s_walcl, walcl_tag = self._score_walcl(walcl)

        scores = {
            "liquidity": s_liq,
            "real_yields": s_ry,
            "usd_risk": s_usd,
            "yield_curve": s_yc,
            "fed_balance_sheet": s_walcl,
        }

        weights = {
            "liquidity": 0.30,
            "real_yields": 0.25,
            "usd_risk": 0.20,
            "yield_curve": 0.15,
            "fed_balance_sheet": 0.10,
        }

        weighted = 0.0
        wsum = 0.0
        for k, v in scores.items():
            if v is None:
                continue
            weighted += weights.get(k, 0.0) * float(v)
            wsum += weights.get(k, 0.0)

        if wsum <= 0.0:
            return {
                "status": "insufficient_data",
                "macro_bias": "neutral",
                "confidence": 0.30,
                "scores": scores,
                "facts": [],
                "features": [],
                "signals": [],
            }

        agg = weighted / wsum
        macro_bias = self._macro_bias_from_score(agg)
        confidence = self._confidence_from_scores(scores)
        confidence = self._apply_provider_confirmation(confidence, liq, ry, usd, yc, walcl)

        facts = self._facts_compact(liq, ry, usd, yc, walcl)
        facts.extend(self._facts_numeric_snapshots(report))

        features = []
        features.extend(self._features_real_yields(report))
        features.extend(self._features_usd(report))
        features.extend(self._features_vix(report))
        features.extend(self._features_yield_curve(report))
        features.extend(self._features_walcl(report))
        features = [f for f in features if f.get("value") is not None]

        signals = self._signals_from_regimes(report)

        return {
            "status": "ok",
            "macro_bias": macro_bias,
            "confidence": float(max(0.10, min(0.90, confidence))),
            "scores": scores,
            "facts": facts,
            "features": features,
            "signals": signals,
        }

    def _facts_numeric_snapshots(self, report: Dict[str, Any]) -> List[Dict[str, Any]]:
        facts = []

        try:
            btc_df = self.data.get("btc_price")
            if btc_df is not None and not btc_df.empty:
                facts.append({
                    "key": "close_last",
                    "value": float(btc_df["close"].iloc[-1]),
                    "unit": "USD",
                })
        except Exception:
            pass

        usd = (report.get("usd_risk") or {}).get("app_window") or {}
        if usd.get("usd_metrics", {}).get("usd_last") is not None:
            facts.append({
                "key": "usd_last",
                "value": float(usd["usd_metrics"]["usd_last"]),
                "unit": "index",
            })

        if usd.get("vix_metrics", {}).get("vix_last") is not None:
            facts.append({
                "key": "vix_last",
                "value": float(usd["vix_metrics"]["vix_last"]),
                "unit": "index",
            })

        ry = (report.get("real_yields") or {}).get("app_window") or {}
        if ry.get("metrics", {}).get("real_yield_last") is not None:
            facts.append({
                "key": "real_yield_10y_last",
                "value": float(ry["metrics"]["real_yield_last"]),
                "unit": "percent",
            })

        yc = (report.get("yield_curve") or {}).get("app_window") or {}
        if yc.get("metrics", {}).get("spread_2s10s") is not None:
            facts.append({
                "key": "yield_spread_2s10s_last",
                "value": float(yc["metrics"]["spread_2s10s"]),
                "unit": "percent",
            })

        walcl = (report.get("fed_balance_sheet") or {}).get("app_window") or {}
        if walcl.get("metrics", {}).get("last_walcl") is not None:
            facts.append({
                "key": "walcl_last",
                "value": float(walcl["metrics"]["last_walcl"]),
                "unit": "billion_usd",
            })

        return facts

    def _features_real_yields(self, report: Dict[str, Any]) -> List[Dict[str, Any]]:
        m = ((report.get("real_yields") or {}).get("app_window") or {}).get("metrics") or {}
        return [
            {
                "key": "real_yield_change_3m",
                "value": m.get("real_yield_change_3m"),
                "unit": "pp",
                "window": "3m",
            },
            {
                "key": "real_yield_change_6m",
                "value": m.get("real_yield_change_6m"),
                "unit": "pp",
                "window": "6m",
            },
        ]

    def _features_usd(self, report: Dict[str, Any]) -> List[Dict[str, Any]]:
        m = ((report.get("usd_risk") or {}).get("app_window") or {}).get("usd_metrics") or {}
        return [{
            "key": "usd_change_3m_pct",
            "value": m.get("usd_change_3m_pct"),
            "unit": "percent",
            "window": "3m",
        }]

    def _features_vix(self, report: Dict[str, Any]) -> List[Dict[str, Any]]:
        m = ((report.get("usd_risk") or {}).get("app_window") or {}).get("vix_metrics") or {}
        return [{
            "key": "vix_change_3m_pct",
            "value": m.get("vix_change_3m_pct"),
            "unit": "percent",
            "window": "3m",
        }]

    def _features_yield_curve(self, report: Dict[str, Any]) -> List[Dict[str, Any]]:
        m = ((report.get("yield_curve") or {}).get("app_window") or {}).get("metrics") or {}
        return [{
            "key": "yield_spread_2s10s_change_3m",
            "value": m.get("spread_3m_change"),
            "unit": "pp",
            "window": "3m",
        }]

    def _features_walcl(self, report: Dict[str, Any]) -> List[Dict[str, Any]]:
        m = ((report.get("fed_balance_sheet") or {}).get("app_window") or {}).get("metrics") or {}
        return [
            {
                "key": "walcl_change_13w_pct",
                "value": m.get("change_13w_pct"),
                "unit": "percent",
                "window": "13w",
            },
            {
                "key": "walcl_change_52w_pct",
                "value": m.get("change_52w_pct"),
                "unit": "percent",
                "window": "52w",
            },
        ]

    def _signals_from_regimes(self, report: Dict[str, Any]) -> List[Dict[str, Any]]:
        signals = []

        def add(key, value, rationale):
            if value:
                signals.append({
                    "key": key,
                    "value": value,
                    "confidence": 0.6,
                    "rationale_de": rationale,
                })

        add("liquidity_regime",
            ((report.get("m2_liquidity") or {}).get("app_window") or {}).get("regime"),
            "M2-Liquiditätsimpuls (shifted) im App-Fenster")

        add("real_yields_regime",
            ((report.get("real_yields") or {}).get("app_window") or {}).get("regime"),
            "Trend aus 3M-Änderung der 10Y Real Yields")

        add("usd_trend",
            ((report.get("usd_risk") or {}).get("app_window") or {}).get("usd_metrics", {}).get("trend"),
            "3M-Trend des USD Broad Index")

        add("risk_regime",
            ((report.get("usd_risk") or {}).get("app_window") or {}).get("vix_metrics", {}).get("risk_regime"),
            "VIX-Level + 3M-Veränderung")

        add("yield_curve_regime",
            ((report.get("yield_curve") or {}).get("app_window") or {}).get("regime"),
            "2s10s-Spread (Inversion / Steepening)")

        add("fed_balance_sheet_trend",
            ((report.get("fed_balance_sheet") or {}).get("app_window") or {}).get("regime"),
            "13W-Impuls der Fed-Bilanz (WALCL)")

        return signals

    def _macro_bias_from_score(self, score: float) -> str:
        if score >= 0.70:
            return "bullish"
        if score >= 0.58:
            return "moderately_bullish"
        if score >= 0.42:
            return "neutral"
        if score >= 0.30:
            return "moderately_bearish"
        return "bearish"

    def _confidence_from_scores(self, scores: Dict[str, Optional[float]]) -> float:
        vals = [v for v in scores.values() if isinstance(v, (int, float))]
        if len(vals) < 2:
            return 0.35
        # Higher dispersion => lower confidence
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / max(1, (len(vals) - 1))
        std = var ** 0.5
        # Map std to confidence (heuristic)
        conf = 0.80 - 0.90 * std  # std~0.2 => conf~0.62
        # Penalize missing blocks
        missing = 5 - len(vals)
        conf -= 0.05 * missing
        return float(max(0.20, min(0.90, conf)))

    def _apply_provider_confirmation(
        self,
        confidence: float,
        liq: Dict[str, Any],
        ry: Dict[str, Any],
        usd: Dict[str, Any],
        yc: Dict[str, Any],
        walcl: Dict[str, Any],
    ) -> float:
        """
        If provider_window exists and agrees with app regime => small boost.
        If contradicts => small penalty.
        """
        adj = 0.0
        for block, get_app, get_prov in [
            (liq, lambda b: (b.get("app_window") or {}).get("regime"), lambda b: (b.get("provider_window") or {}).get("regime")),
            (ry, lambda b: (b.get("app_window") or {}).get("regime"), lambda b: (b.get("provider_window") or {}).get("regime")),
            (usd, lambda b: (b.get("app_window") or {}).get("usd_risk_regime"), lambda b: (b.get("provider_window") or {}).get("usd_risk_regime")),
            (yc, lambda b: (b.get("app_window") or {}).get("regime"), lambda b: (b.get("provider_window") or {}).get("regime")),
            (walcl, lambda b: (b.get("app_window") or {}).get("regime"), lambda b: (b.get("provider_window") or {}).get("regime")),
        ]:
            prov = block.get("provider_window") or {}
            if prov.get("status") == "not_applicable":
                continue
            a = get_app(block)
            p = get_prov(block)
            if not a or not p:
                continue
            if str(a).strip().lower() == str(p).strip().lower():
                adj += 0.02
            else:
                adj -= 0.03
        return float(confidence + adj)

    # ------------------------------------------------------------------
    # Individual block scoring (0..1) + tags
    # ------------------------------------------------------------------

    def _score_liquidity(self, liq: Dict[str, Any]) -> Tuple[Optional[float], Optional[str]]:
        app = liq.get("app_window") or {}
        if not app or app.get("metrics") is None:
            return None, None
        regime = (app.get("regime") or "").lower()
        # From your existing heuristics: expanding / contracting / neutral
        if "expanding" in regime:
            return 0.75, "liquidity_tailwind"
        if "contracting" in regime:
            return 0.25, "liquidity_headwind"
        return 0.50, "liquidity_neutral"

    def _score_real_yields(self, ry: Dict[str, Any]) -> Tuple[Optional[float], Optional[str]]:
        app = ry.get("app_window") or {}
        if not app or app.get("metrics") is None:
            return None, None
        regime = (app.get("regime") or "").lower()
        if regime == "tailwind":
            return 0.70, "real_yields_tailwind"
        if regime == "headwind":
            return 0.30, "real_yields_headwind"
        return 0.50, "real_yields_neutral"

    def _score_usd_risk(self, usd: Dict[str, Any]) -> Tuple[Optional[float], Optional[str]]:
        app = usd.get("app_window") or {}
        if not app:
            return None, None
        reg = (app.get("usd_risk_regime") or "").lower()
        # Prefer explicit combos when available
        if reg == "usd_tailwind_risk_on":
            return 0.70, "usd_tailwind"
        if reg == "usd_headwind_risk_off":
            return 0.30, "usd_headwind"
        # Otherwise infer from sub-metrics
        usd_m = app.get("usd_metrics") or {}
        vix_m = app.get("vix_metrics") or {}
        trend = (usd_m.get("trend") or "").lower()
        risk = (vix_m.get("risk_regime") or "").lower()

        score = 0.50
        tag = "usd_risk_mixed"
        if "weakening" in trend:
            score += 0.08
            tag = "usd_tailwind"
        elif "strengthening" in trend:
            score -= 0.08
            tag = "usd_headwind"

        if risk == "risk_on":
            score += 0.06
        elif risk == "risk_off":
            score -= 0.10

        return float(max(0.10, min(0.90, score))), tag

    def _score_yield_curve(self, yc: Dict[str, Any]) -> Tuple[Optional[float], Optional[str]]:
        app = yc.get("app_window") or {}
        if not app or app.get("metrics") is None:
            return None, None
        regime = (app.get("regime") or "").lower()
        # Your labels: deep inversion / inversion / flat / steepening
        if "deep inversion" in regime:
            return 0.25, "yield_curve_bearish"
        if "inversion" in regime:
            return 0.35, "yield_curve_bearish"
        if "steepening" in regime:
            return 0.55, "yield_curve_bullish"
        if "flat" in regime:
            return 0.50, "yield_curve_neutral"
        return 0.50, "yield_curve_neutral"

    def _score_walcl(self, walcl: Dict[str, Any]) -> Tuple[Optional[float], Optional[str]]:
        app = walcl.get("app_window") or {}
        if not app or app.get("metrics") is None:
            return None, None
        reg = (app.get("regime") or "").lower()
        # Your WALCL trend strings: "expanding (liquidity tailwind)" / "contracting (liquidity headwind)" / "flat"
        if "expanding" in reg or "tailwind" in reg:
            return 0.65, "fed_balance_sheet_tailwind"
        if "contracting" in reg or "headwind" in reg:
            return 0.35, "fed_balance_sheet_headwind"
        return 0.50, "fed_balance_sheet_neutral"

    def _watch_items_from_tags(self, tags: List[Optional[str]]) -> List[str]:
        items: List[str] = []
        t = " ".join([x for x in tags if x])
        if "real_yields_headwind" in t:
            items.append("Real yields rising")
        if "usd_headwind" in t:
            items.append("USD strengthening")
        if "liquidity_headwind" in t:
            items.append("Liquidity impulse rollover")
        # Always include volatility as a generic watch item (high value, low noise)
        items.append("VIX spike / risk-off shock")
        # Deduplicate while preserving order
        seen = set()
        out = []
        for x in items:
            if x not in seen:
                out.append(x)
                seen.add(x)
        return out

    def _facts_compact(
        self,
        liq: Dict[str, Any],
        ry: Dict[str, Any],
        usd: Dict[str, Any],
        yc: Dict[str, Any],
        walcl: Dict[str, Any],
    ) -> List[str]:
        facts: List[str] = []

        def add(name: str, block: Dict[str, Any], key: str = "regime"):
            app = block.get("app_window") or {}
            val = app.get(key)
            if val:
                facts.append(f"{name}(app): {val}")

        add("Liquidity", liq, "regime")
        add("RealYields", ry, "regime")
        add("USD/Risk", usd, "usd_risk_regime")
        add("YieldCurve", yc, "regime")
        add("WALCL", walcl, "regime")

        return facts

