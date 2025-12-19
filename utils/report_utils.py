from __future__ import annotations

import html
import json

from matplotlib import pyplot as plt

from utils.env_utils import RUN_TIMESTAMP
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

# path: /report_util.py

from typing import Any, Dict, List
import html

def _pill(label: str, kind: str | None = None) -> str:
    cls = "pill"
    if kind == "danger":
        cls += " pill-danger"
    elif kind == "success":
        cls += " pill-success"
    return f"<span class='{cls}'>{html.escape(label)}</span>"
from typing import Any, Dict, List, Optional
import html as _html

# save_html_report ist bei dir bereits in report_utils.py vorhanden
# from utils.report_utils import save_html_report  # nicht nötig, wenn gleiche Datei


def esc(x: object) -> str:
    """HTML-escaping, None-safe."""
    return _html.escape("" if x is None else str(x))


def pill(label: object, kind: Optional[str] = None) -> str:
    cls = "pill"
    if kind == "danger":
        cls += " pill-danger"
    elif kind == "success":
        cls += " pill-success"
    return f"<span class='{cls}'>{esc(label)}</span>"


def classify_regime(label: str) -> Optional[str]:
    l = (label or "").lower()
    if any(k in l for k in ["bull", "risk-on", "uptrend", "expanding"]):
        return "success"
    if any(k in l for k in ["bear", "risk-off", "downtrend", "contracting"]):
        return "danger"
    return None


def classify_direction(direction: str) -> Optional[str]:
    d = (direction or "").lower()
    if "long" in d:
        return "success"
    if "short" in d:
        return "danger"
    return None


def classify_risk(risk: str) -> Optional[str]:
    r = (risk or "").lower()
    if r in {"high", "severe"}:
        return "danger"
    if r in {"low"}:
        return "success"
    return None


def save_agent_html_report(
        module_name: str,
        agent_output: Dict[str, Any],
        output_dir: str = "reports/user_reports",
) -> str:
    """
    Erstellt und speichert den User-HTML-Report für den AI-Agenten.

    - Gleiches Naming-Schema wie andere Module:
      <Module>_report_<RUN_TIMESTAMP>.html
    - Reine Darstellung
    - KEINE Logik / KEIN Rechnen
    - Nutzt save_html_report(), daher chart_texts als List[dict]
    """

    chart_texts: List[dict] = []

    # -------------------------
    # Market Regime (Key Metrics Card)
    # -------------------------
    mr = agent_output.get("market_regime") or {}
    mr_label = str(mr.get("label", "n/a"))
    mr_conf = mr.get("confidence", "n/a")
    mr_kind = classify_regime(mr_label)

    mr_html = f"""
    <div class="key-metrics-card">
      <h3>Regime & Confidence</h3>
      <table class="key-metrics-table">
        <tr><th>Market Regime</th><td>{pill(mr_label, mr_kind)}</td></tr>
        <tr><th>Confidence</th><td class="mono">{esc(mr_conf)}</td></tr>
      </table>
    </div>
    """

    chart_texts.append({
        "title": "Market Regime",
        "text": mr_html,
        "chart_path": None,
    })

    # -------------------------
    # Key Drivers (Interpretation Block)
    # -------------------------
    drivers = agent_output.get("key_drivers") or []
    driver_items: List[str] = []
    for d in drivers:
        if isinstance(d, dict):
            txt = str(d.get("driver", "")).strip()
        else:
            txt = str(d).strip()
        if txt:
            driver_items.append(f"<li>{esc(txt)}</li>")

    drivers_html = f"""
    <div class="interpretation-block">
      <h3>Was bewegt den Markt?</h3>
      {("<ul>" + "".join(driver_items) + "</ul>") if driver_items else "<p class='small'>Keine Driver angegeben.</p>"}
    </div>
    """

    chart_texts.append({
        "title": "Key Drivers",
        "text": drivers_html,
        "chart_path": None,
    })

    # -------------------------
    # Trading Plan (Bias + Setups Tabelle + optional Cards)
    # -------------------------
    tp = agent_output.get("trading_plan") or {}
    bias = (tp.get("bias") or {}).get("label", "n/a")
    bias_conf = (tp.get("bias") or {}).get("confidence", "n/a")
    bias_kind = classify_direction(str(bias))

    setups = tp.get("setups") or []

    # Tabelle
    rows: List[str] = []
    for s in setups:
        if not isinstance(s, dict):
            continue
        name = str(s.get("name", "")).strip()
        direction = str(s.get("direction", "")).strip()
        entry = str(s.get("entry", "")).strip()
        invalidation = str(s.get("invalidation", "")).strip()
        risk = str(s.get("risk", "")).strip()
        idea = str(s.get("idea", "")).strip()

        dir_kind = classify_direction(direction)
        risk_kind = classify_risk(risk)

        rows.append(
            f"<tr>"
            f"<td><b>{esc(name)}</b></td>"
            f"<td>{pill(direction or 'n/a', dir_kind)}</td>"
            f"<td class='mono'>{esc(entry)}</td>"
            f"<td class='mono'>{esc(invalidation)}</td>"
            f"<td>{pill(risk or 'n/a', risk_kind)}</td>"
            f"<td class='small'>{esc(idea)}</td>"
            f"</tr>"
        )

    if not rows:
        rows.append("<tr><td colspan='6' class='small'>Kein Setup vorhanden</td></tr>")

    no_trade = tp.get("no_trade_conditions") or []

    trading_html = f"""
    <div class="key-metrics-card">
      <h3>Trading Bias</h3>
      <table class="key-metrics-table">
        <tr><th>Bias</th><td>{pill(bias, bias_kind)}</td></tr>
        <tr><th>Confidence</th><td class="mono">{esc(bias_conf)}</td></tr>
      </table>
    </div>

    <div class="interpretation-block">
      <h3>Trade-Setups (Tabelle)</h3>
      <table class="table">
        <thead>
          <tr>
            <th>Setup</th>
            <th>Richtung</th>
            <th>Entry</th>
            <th>Invalidation</th>
            <th>Risiko</th>
            <th>Idee</th>
          </tr>
        </thead>
        <tbody>
          {''.join(rows)}
        </tbody>
      </table>

      {(
        "<details><summary>No-Trade Conditions</summary><ul>"
        + "".join(f"<li>{esc(x)}</li>" for x in no_trade)
        + "</ul></details>"
      ) if no_trade else ""}
    </div>
    """

    # Optional: Cards (bessere Lesbarkeit)
    cards: List[str] = []
    for s in setups:
        if not isinstance(s, dict):
            continue
        name = str(s.get("name", "")).strip()
        if not name:
            continue

        direction = str(s.get("direction", "n/a")).strip()
        risk = str(s.get("risk", "n/a")).strip()
        idea = str(s.get("idea", "")).strip()
        entry = str(s.get("entry", "")).strip()
        invalidation = str(s.get("invalidation", "")).strip()

        dir_kind = classify_direction(direction)
        risk_kind = classify_risk(risk)

        cards.append(f"""
        <div class="setup-card">
          <div class="setup-header">
            <h3 class="setup-title">{esc(name)}</h3>
            {pill(direction, dir_kind)}
            {pill(risk, risk_kind)}
          </div>
          <div class="kv">
            <div class="k">Entry</div><div class="v mono">{esc(entry)}</div>
            <div class="k">Invalidation</div><div class="v mono">{esc(invalidation)}</div>
            <div class="k">Idee</div><div class="v">{esc(idea)}</div>
          </div>
        </div>
        """)

    if cards:
        trading_html += f"""
        <div class="interpretation-block">
          <h3>Trade-Setups (Cards)</h3>
          <div class="setup-grid">
            {''.join(cards)}
          </div>
        </div>
        """

    chart_texts.append({
        "title": "Trading Plan",
        "text": trading_html,
        "chart_path": None,
    })

    # -------------------------
    # Investing Overlay
    # -------------------------
    inv = agent_output.get("investing_overlay") or {}
    stance = str(inv.get("stance", "n/a"))
    actions = inv.get("actions") or []
    hedges = inv.get("hedges") or []

    actions_html = (
        "<ul>" + "".join(f"<li>{esc(a)}</li>" for a in actions) + "</ul>"
        if actions else "<p class='small'>n/a</p>"
    )
    hedges_html = (
        "<ul>" + "".join(f"<li>{esc(h)}</li>" for h in hedges) + "</ul>"
        if hedges else "<p class='small'>n/a</p>"
    )

    investing_html = f"""
    <div class="interpretation-block">
      <h3>Stance</h3>
      <p>{esc(stance)}</p>
    </div>

    <div class="interpretation-block">
      <h3>Actions</h3>
      {actions_html}
    </div>

    <div class="interpretation-block">
      <h3>Hedges</h3>
      {hedges_html}
    </div>
    """

    chart_texts.append({
        "title": "Investing Overlay",
        "text": investing_html,
        "chart_path": None,
    })

    # -------------------------
    # Risks
    # -------------------------
    risks = agent_output.get("risks") or []
    risk_items: List[str] = []
    for r in risks:
        if isinstance(r, dict):
            txt = str(r.get("risk", "")).strip()
            sev = str(r.get("severity", "")).strip()
        else:
            txt = str(r).strip()
            sev = ""
        if not txt:
            continue
        sev_kind = classify_risk(sev)
        sev_pill = f" {pill(sev, sev_kind)}" if sev else ""
        risk_items.append(f"<li>{esc(txt)}{sev_pill}</li>")

    risks_html = f"""
    <div class="interpretation-block">
      <h3>Risiko-Check</h3>
      {("<ul>" + "".join(risk_items) + "</ul>") if risk_items else "<p class='small'>n/a</p>"}
    </div>
    """

    chart_texts.append({
        "title": "Risks",
        "text": risks_html,
        "chart_path": None,
    })

    # -------------------------
    # Unknowns
    # -------------------------
    unknowns = agent_output.get("unknowns") or []
    unk_items: List[str] = []
    for u in unknowns:
        if isinstance(u, dict):
            txt = str(u.get("unknown", "")).strip()
        else:
            txt = str(u).strip()
        if txt:
            unk_items.append(f"<li>{esc(txt)}</li>")

    unknowns_html = f"""
    <div class="interpretation-block">
      <h3>Unknowns / Unsicherheiten</h3>
      {("<ul>" + "".join(unk_items) + "</ul>") if unk_items else "<p class='small'>n/a</p>"}
    </div>
    """

    chart_texts.append({
        "title": "Unknowns",
        "text": unknowns_html,
        "chart_path": None,
    })

    return save_html_report(
        module_name=module_name,
        chart_texts=chart_texts,
        output_dir=output_dir,
    )



def save_html_report(module_name: str, chart_texts: list, output_dir="reports/user_reports") -> str:
    """
    Speichert einen HTML-Report.

    Dateiname muss Dashboard-RegEx matchen:
      <Module>_report_<RUN_TIMESTAMP>.html

    Styling kommt aus styles.css im selben Ordner (wird vom dashboard_builder kopiert).
    """
    os.makedirs(output_dir, exist_ok=True)

    out_path = Path(output_dir) / f"{module_name}_report_{RUN_TIMESTAMP}.html"

    blocks_html: List[str] = []
    for block in chart_texts:
        if not isinstance(block, dict):
            continue

        title = str(block.get("title", module_name))
        text = block.get("text", "")
        chart_path = block.get("chart_path", None)

        if text is None:
            text = ""
        # text darf HTML enthalten (z.B. format_ai_text_html), daher nicht global escapen
        text = str(text)

        img_html = ""
        if chart_path:
            try:
                image_filename = Path(chart_path).name
                img_html = f"""
                <div class="chart-wrapper">
                    <img src="{image_filename}" alt="{html.escape(title)}">
                </div>
                """
            except Exception:
                img_html = ""

        blocks_html.append(
            f"""
            <div class="module-block">
                <h2>{html.escape(title)}</h2>
                {img_html}
                <div class="text-block">{text}</div>
            </div>
            """
        )

    html_doc = f"""<!doctype html>
<html lang="de">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(module_name)} Report</title>
  <link rel="stylesheet" href="styles.css">
</head>
<body>
  <div class="container">
    <h1>{html.escape(module_name)} Report</h1>
    <div class="subtitle">RUN_TIMESTAMP: {RUN_TIMESTAMP}</div>
    {''.join(blocks_html)}
  </div>
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")
    return str(out_path)


def save_ai_report_entry(
        module_name: str,
        module_report: dict,
        ai_reports_dir: str = "reports/ai_reports",
) -> str:
    """
    Speichert/merged den AI-Report eines Moduls in eine timestamped JSON-Datei.

    - Dateiname z. B.: daily_ai_report_2025_12_11_1830.json
      (Timestamp kommt aus RUN_TIMESTAMP via timestamped_filename)
    - Struktur:
      {
        "timestamp": "<RUN_TIMESTAMP>",
        "generated_at": "<UTC ISO>",
        "<ModuleName>": { ... },
        ...
      }

    Wenn die Datei für diesen RUN_TIMESTAMP bereits existiert, wird sie geladen
    und der Eintrag für module_name aktualisiert/überschrieben.
    """

    ai_dir = Path(ai_reports_dir)
    ai_dir.mkdir(parents=True, exist_ok=True)

    # Dateipfad mit globalem RUN_TIMESTAMP
    json_path_str = timestamped_filename(
        base_name="daily_ai_report",
        extension="json",
        folder=str(ai_dir),
    )
    json_path = Path(json_path_str)

    # bestehenden Inhalt laden (falls vorhanden)
    if json_path.exists():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = {}
    else:
        data = {}

    # Modul-Eintrag aktualisieren
    data[module_name] = module_report

    # Metadaten aktualisieren
    data["timestamp"] = RUN_TIMESTAMP
    data["generated_at"] = datetime.utcnow().isoformat() + "Z"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return str(json_path)


def load_ai_report(
        *,
        ai_reports_dir: str = "reports/ai_reports",
        run_timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Lädt den AI-Report für einen Programmlauf (RUN_TIMESTAMP).

    - Erwartet dieselbe Datei, die save_ai_report_entry() nutzt:
      daily_ai_report_<RUN_TIMESTAMP>.json
    - Gibt das vollständige JSON-Dokument zurück
    - Wirft KEINE Exception bei Nicht-Existenz → gibt leeres Dict zurück

    Typischer Use-Case:
    - Step 5 (AI-Agent) konsumiert alle Modul-AI-Reports eines Runs
    """

    ts = run_timestamp or RUN_TIMESTAMP

    filename = f"daily_ai_report_{ts}.json"
    path = os.path.join(ai_reports_dir, filename)

    if not os.path.exists(path):
        return {}

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        # bewusst defensiv: Agent soll nicht crashen
        return {
            "_error": "failed_to_load_ai_report",
            "_exception": str(e),
            "_path": path,
        }


def save_fig_png(fig, base_name: str, output_dir: str = "reports/user_reports") -> str:
    path = timestamped_filename(base_name=base_name, extension="png", folder=output_dir)
    try:
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)
    except:
        fig.write_image(path, scale=2)

    return path


def timestamped_filename(base_name: str, extension: str = "png", folder: str = "") -> str:
    """
    Erzeugt Dateinamen wie:
        base_name_2025_12_12_1015.png

    Der Timestamp ist pro Programmlauf global (RUN_TIMESTAMP),
    sodass alle Dateien eines Laufs denselben Zeitstempel tragen.
    """
    filename = f"{base_name}_{RUN_TIMESTAMP}.{extension}"

    folder_path = Path(folder) if folder else Path(".")
    folder_path.mkdir(parents=True, exist_ok=True)

    return str(folder_path / filename)


def save_matplotlib_figure(fig, base_name: str, output_dir: str = "reports/user_reports") -> str:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    path = timestamped_filename(base_name=base_name, extension="png", folder=str(out_dir))
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def format_ai_text_html(
        text: str,
        *,
        title: str = "AI Interpretation",
        wrap_block: bool = True,
) -> str:
    """
    Convert plain AI text into HTML using existing CSS blocks.
    - Recognizes headings like 'Gesamturteil:' (line ending with ':')
    - Recognizes bullets starting with '- '
    - Converts paragraphs separated by blank lines
    - Escapes content for safety

    Returns HTML string (may include <div class="interpretation-block"> ... </div>)
    """
    if not text:
        inner = "<p>Keine Interpretation verfügbar.</p>"
        return f'<div class="interpretation-block"><h3>{html.escape(title)}</h3>{inner}</div>' if wrap_block else inner

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    parts: list[str] = []
    in_list = False

    def close_list():
        nonlocal in_list
        if in_list:
            parts.append("</ul>")
            in_list = False

    for raw in lines:
        line = raw.strip()

        # Blank line => paragraph break / close list
        if not line:
            close_list()
            continue

        # Heading heuristic: single line ending with ":" and not a bullet
        if line.endswith(":") and not line.startswith("- "):
            close_list()
            heading = html.escape(line[:-1])
            parts.append(f"<p><b>{heading}</b></p>")
            continue

        # Bullet
        if line.startswith("- "):
            if not in_list:
                parts.append("<ul>")
                in_list = True
            item = html.escape(line[2:].strip())
            parts.append(f"<li>{item}</li>")
            continue

        # Normal paragraph line
        close_list()
        parts.append(f"<p>{html.escape(line)}</p>")

    close_list()

    inner = "\n".join(parts) if parts else "<p>Keine Interpretation verfügbar.</p>"

    if wrap_block:
        return f'<div class="interpretation-block"><h3>{html.escape(title)}</h3>{inner}</div>'
    return inner
