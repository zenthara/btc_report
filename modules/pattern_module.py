import pandas as pd

from modules.ModuleReport import ModuleReport
from utils.env_utils import CANDLE_INTERVAL
from utils.report_utils import save_html_report, save_ai_report_entry


class PatternModule(ModuleReport):
    def __init__(self, data: dict):
        super().__init__(data)
        self.patterns = data.get("taapi_pattern_recognition")
        self.support_resistance = data.get("taapi_support_resistance")
        self.price_df = data.get("btc_price", pd.DataFrame())

    def _format_patterns(self) -> list[str]:
        if not self.patterns:
            return []

        entries = []
        raw_patterns = []

        if isinstance(self.patterns, dict):
            if isinstance(self.patterns.get("data"), list):
                raw_patterns = self.patterns.get("data")
            elif isinstance(self.patterns.get("value"), list):
                raw_patterns = self.patterns.get("value")
            else:
                raw_patterns = [self.patterns]
        elif isinstance(self.patterns, list):
            raw_patterns = self.patterns

        for entry in raw_patterns:
            if not isinstance(entry, dict):
                continue
            name = entry.get("pattern") or entry.get("name") or entry.get("result") or "Unbekanntes Pattern"
            score = entry.get("score") or entry.get("confidence") or entry.get("value")
            trend = entry.get("trend") or entry.get("direction")

            parts = [str(name)]
            if trend:
                parts.append(f"({trend})")
            if score is not None:
                parts.append(f"Score: {score}")
            entries.append(" ".join(parts))

        return entries

    def _format_support_resistance(self) -> dict:
        levels = {"support": [], "resistance": []}
        if not self.support_resistance:
            return levels

        raw_levels = []
        if isinstance(self.support_resistance, dict):
            if isinstance(self.support_resistance.get("levels"), list):
                raw_levels = self.support_resistance.get("levels")
            elif isinstance(self.support_resistance.get("value"), list):
                raw_levels = self.support_resistance.get("value")
            else:
                raw_levels = [self.support_resistance]
        elif isinstance(self.support_resistance, list):
            raw_levels = self.support_resistance

        for level in raw_levels:
            if not isinstance(level, dict):
                continue
            level_type = str(level.get("type", "")).lower()
            price = level.get("value") or level.get("price")
            touches = level.get("touches") or level.get("count")

            if level_type.startswith("res"):
                bucket = "resistance"
            elif level_type.startswith("sup"):
                bucket = "support"
            else:
                continue

            if price is not None:
                label = f"{price:,.2f} (Touches: {touches})" if touches is not None else f"{price:,.2f}"
                levels[bucket].append(label)

        return levels

    def generate_user_report(self) -> str:
        pattern_lines = self._format_patterns()
        sr_levels = self._format_support_resistance()

        if not pattern_lines and not any(sr_levels.values()):
            print("No TAAPI data available for PatternModule.")
            return ""

        bullet_patterns = "<ul>" + "".join(f"<li>{p}</li>" for p in pattern_lines) + "</ul>" if pattern_lines else "<p class='small'>Keine Pattern gemeldet.</p>"
        support_html = "<ul>" + "".join(f"<li>{lvl}</li>" for lvl in sr_levels["support"]) + "</ul>" if sr_levels["support"] else "<p class='small'>Keine Supports geliefert.</p>"
        resistance_html = "<ul>" + "".join(f"<li>{lvl}</li>" for lvl in sr_levels["resistance"]) + "</ul>" if sr_levels["resistance"] else "<p class='small'>Keine Resistances geliefert.</p>"

        chart_texts = [
            {
                "title": "TAAPI Pattern Recognition",
                "text": bullet_patterns,
                "chart_path": None,
            },
            {
                "title": "Support/Resistance (TAAPI)",
                "text": f"<h4>Support</h4>{support_html}<h4>Resistance</h4>{resistance_html}",
                "chart_path": None,
            },
        ]

        html_path = save_html_report("PatternModule", chart_texts)
        print(f"User report saved: {html_path}")
        return html_path

    def generate_ai_report(self) -> dict:
        pattern_lines = self._format_patterns()
        sr_levels = self._format_support_resistance()

        module_report = {
            "module_meta": {
                "name": "PatternModule",
                "version": "1.0",
                "generated_at": pd.Timestamp.utcnow().isoformat(),
                "timeframe": CANDLE_INTERVAL,
                "data_quality": {
                    "has_patterns": bool(pattern_lines),
                    "has_support_resistance": any(sr_levels.values()),
                },
            },
            "facts": [],
            "features": [],
            "signals": [],
            "text": {},
        }

        if pattern_lines:
            module_report["facts"].append({"key": "patterns", "value": pattern_lines})
            module_report["text"]["patterns_de"] = " | ".join(pattern_lines)
        if any(sr_levels.values()):
            module_report["facts"].append({"key": "support_levels", "value": sr_levels.get("support")})
            module_report["facts"].append({"key": "resistance_levels", "value": sr_levels.get("resistance")})
            module_report["text"]["sr_de"] = (
                f"Support-Zonen: {', '.join(sr_levels.get('support', []))} | "
                f"Resistance-Zonen: {', '.join(sr_levels.get('resistance', []))}"
            )

        save_ai_report_entry("PatternModule", module_report)
        return module_report
