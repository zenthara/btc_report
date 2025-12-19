# file: utils/dashboard_builder.py

import re
import json
from pathlib import Path
from collections import defaultdict
from datetime import datetime
import shutil


REPORT_DIR = Path("reports/user_reports")
OUTPUT_FILE = REPORT_DIR / "index.html"
ASSETS_CSS = Path("assets/styles.css")
TARGET_CSS = REPORT_DIR / "styles.css"

FILENAME_RE = re.compile(
    r'(?P<module>[A-Za-z0-9]+)_report_(?P<stamp>\d{4}_\d{2}_\d{2}_\d{4})\.html'
)

def scan_reports():
    """
    Scannt reports/user_reports und gruppiert HTML-Reports nach Timestamp.
    Rückgabeformat:
    {
      "2025_12_11_1712": {
          "FNGModule": "FNGModule_report_2025_12_11_1712.html",
          "PriceModule": "PriceModule_report_2025_12_11_1712.html"
      },
      ...
    }
    """
    reports = defaultdict(dict)

    for path in REPORT_DIR.glob("*_report_*.html"):
        m = FILENAME_RE.match(path.name)
        if not m:
            continue
        module = m.group("module")
        stamp = m.group("stamp")
        reports[stamp][module] = path.name

    return reports

def human_label_for_stamp(stamp: str) -> str:
    """
    '2025_12_11_1712' -> '2025-12-11 17:12'
    """
    dt = datetime.strptime(stamp, "%Y_%m_%d_%H%M")
    return dt.strftime("%Y-%m-%d %H:%M")

def ensure_stylesheet():
    """
    Ensures that reports/user_reports/styles.css exists.
    Source of truth: assets/styles.css
    """
    if not ASSETS_CSS.exists():
        print(f"WARNING: CSS source missing: {ASSETS_CSS}")
        return

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(ASSETS_CSS, TARGET_CSS)
        # Optional: keep file mtime as copyfile does; good enough.
        print(f"CSS copied: {ASSETS_CSS} -> {TARGET_CSS}")
    except Exception as e:
        print(f"WARNING: failed to copy CSS: {e}")


def build_dashboard_structure():
    """
    Baut eine strukturierte Liste aus den gescannten Reports:
    [
      {
        "stamp": "2025_12_11_1712",
        "label": "2025-12-11 17:12",
        "modules": {
            "FNGModule": "FNGModule_report_2025_12_11_1712.html",
            "PriceModule": "PriceModule_report_2025_12_11_1712.html"
        }
      },
      ...
    ]
    sortiert nach Datum absteigend (neuestes zuerst).
    """
    raw = scan_reports()
    items = []
    for stamp, modules in raw.items():
        items.append({
            "stamp": stamp,
            "label": human_label_for_stamp(stamp),
            "modules": modules
        })

    # nach Timestamp absteigend sortieren
    items.sort(key=lambda x: x["stamp"], reverse=True)
    return items

def generate_index_html():
    ensure_stylesheet()

    reports = build_dashboard_structure()

    # Für die Einbettung in JS:
    reports_json = json.dumps(reports, indent=2)

    html = f"""<!DOCTYPE html>
<html lang="de">
<head>
    <meta charset="UTF-8">
    <title>Daily Bitcoin Reports</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 0;
            display: flex;
            height: 100vh;
        }}
        .sidebar {{
            width: 260px;
            background: #f5f5f5;
            border-right: 1px solid #ddd;
            padding: 16px;
            box-sizing: border-box;
        }}
        .content {{
            flex: 1;
            display: flex;
            flex-direction: column;
        }}
        h1 {{
            font-size: 18px;
            margin-top: 0;
        }}
        select {{
            width: 100%;
            padding: 6px;
            margin-bottom: 16px;
            box-sizing: border-box;
        }}
        .modules {{
            list-style: none;
            padding: 0;
            margin: 0;
        }}
        .modules li {{
            margin-bottom: 4px;
        }}
        .modules button {{
            width: 100%;
            padding: 6px;
            text-align: left;
            border: none;
            background: #e0e0e0;
            cursor: pointer;
            border-radius: 4px;
        }}
        .modules button.active {{
            background: #c0c0c0;
            font-weight: bold;
        }}
        .modules button:hover {{
            background: #d0d0d0;
        }}
        iframe {{
            border: none;
            flex: 1;
            width: 100%;
        }}
        .no-report {{
            padding: 16px;
        }}
    </style>
</head>
<body>
<div class="sidebar">
    <h1>Daily Bitcoin Reports</h1>
    <label for="reportSelect">Report auswählen:</label>
    <select id="reportSelect"></select>
    <h2>Module</h2>
    <ul class="modules" id="moduleMenu"></ul>
</div>
<div class="content">
    <iframe id="reportFrame" src=""></iframe>
    <div id="emptyMessage" class="no-report" style="display: none;">
        Keine Reports gefunden.
    </div>
</div>

<script>
    const reports = {reports_json};

    function initDashboard() {{
        const select = document.getElementById('reportSelect');
        const moduleMenu = document.getElementById('moduleMenu');
        const frame = document.getElementById('reportFrame');
        const empty = document.getElementById('emptyMessage');

        if (!reports || reports.length === 0) {{
            frame.style.display = 'none';
            empty.style.display = 'block';
            return;
        }}

        // Dropdown mit Reports füllen
        reports.forEach((r, idx) => {{
            const opt = document.createElement('option');
            opt.value = idx;
            opt.textContent = r.label + ' (' + r.stamp + ')';
            select.appendChild(opt);
        }});

        function loadReport(reportIndex) {{
            const report = reports[reportIndex];
            // Module-Menu leeren
            moduleMenu.innerHTML = '';

            const moduleEntries = Object.entries(report.modules);
            if (moduleEntries.length === 0) {{
                frame.src = '';
                return;
            }}

            moduleEntries.forEach(([moduleName, filename], idx) => {{
                const li = document.createElement('li');
                const btn = document.createElement('button');
                btn.textContent = moduleName;
                btn.addEventListener('click', () => {{
                    // active Klasse setzen
                    Array.from(moduleMenu.querySelectorAll('button')).forEach(b => b.classList.remove('active'));
                    btn.classList.add('active');
                    frame.src = filename;
                }});
                if (idx === 0) {{
                    // erstes Modul direkt laden
                    btn.classList.add('active');
                    frame.src = filename;
                }}
                li.appendChild(btn);
                moduleMenu.appendChild(li);
            }});
        }}

        // Event: Report-Wechsel
        select.addEventListener('change', (e) => {{
            const idx = parseInt(e.target.value, 10);
            if (!isNaN(idx)) {{
                loadReport(idx);
            }}
        }});

        // Standard: ersten Report laden
        select.value = 0;
        loadReport(0);
    }}

    document.addEventListener('DOMContentLoaded', initDashboard);
</script>
</body>
</html>
"""

    OUTPUT_FILE.write_text(html, encoding="utf-8")
    print(f"Dashboard HTML geschrieben nach: {OUTPUT_FILE}")
