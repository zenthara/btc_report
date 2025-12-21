# BTC Report Dashboard

Ein Python-Projekt, das täglich einen umfassenden Bitcoin-Marktbericht erzeugt. Es kombiniert Preis- und Futures-Daten, Makroindikatoren sowie Nachrichten und erstellt daraus Nutzer- und KI-Reports inklusive HTML-Dashboard.

## Features
- **Datenbeschaffung**: Holt BTC-Spot- und Futures-Candles über `ccxt`, Funding Rates und Open Interest von Binance sowie Fear & Greed Index, Finnhub-Krypto-News und FRED-Makrodaten.
- **Analyse-Module**:
  - `PriceModule`: Berechnet RSI, MACD, ATR und erstellt Preis-/Indikator-Charts sowie AI-Berichte.
  - `LiquidationModule`: Aggregiert Liquidationen, Funding Rate und Open Interest, liefert Visualisierungen und KI-Insights.
  - `SqueezeModule`: Erkennt mögliche Short/Long-Squeezes aus Funding/Open-Interest/Preisrelationen.
  - `PatternModule`: Bindet TAAPI.io für Chart-Pattern- und Support-/Resistance-Signale ein (optional via `ENABLE_TAAPI`).
  - `MacroModule`: Bezieht M2, Fed-Balance-Sheet und Zinsstrukturkurve, erstellt Diagramme und narrative Zusammenfassungen.
  - `FNGModule`: Analysiert den Fear & Greed Index historisch und für den aktuellen Tag.
- **Report-Pipeline**: Erzeugt pro Modul Nutzerreports (HTML + PNG-Charts), strukturiert AI-Reports (JSON) und kombiniert alle Ergebnisse über `agent.facade.run_ai_agent` zu einer Gesamtübersicht.
- **Dashboard**: Baut eine Startseite aus den gesammelten Reports (unter `reports/`) mittels `utils/dashboard_builder.generate_index_html`.

## Projektstruktur
- `main.py` – Einstiegspunkt; lädt Daten, führt alle Module aus, speichert AI-/User-Reports und generiert das Dashboard.
- `modules/` – Implementierung der einzelnen Analyse-Module wie Preis, Liquidationen, Makro, FNG und Squeeze.
- `utils/` – Hilfsfunktionen für Datenabruf (`data_fetcher`), Indikatoren (`indicators`), Reporting (`report_utils`, `dashboard_builder`), OpenAI-Aufrufe (`ai_utils`) und Umgebungsparameter (`env_utils`).
- `agent/` – KI-Agent-Pipeline, die die modul-spezifischen AI-Reports zusammenführt und ein Gesamtfazit erzeugt.
- `assets/` – Statische Ressourcen für HTML-Reports (z. B. CSS/JS).

## Voraussetzungen
- Python 3.11+
- Abhängigkeiten aus `requirements.txt`: `pip install -r requirements.txt`
- API-Keys als Umgebungsvariablen:
  - `OPENAI_API_KEY` (optional `OPENAI_MODEL`, `OPENAI_TEMPERATURE`, `OPENAI_TIMEOUT_SECONDS`)
  - `FINNHUB_API_KEY` (für Krypto-News)
  - `FRED_API_KEY` (für Makrodaten)
- `TAAPI_API_KEY` (optional; aktiviert mit `ENABLE_TAAPI=1` für PatternModule; synonym `TAAPI_SECRET`, ein einzelner Token – kein separates Secret)
- `TAAPI_PATTERNS` (optional, kommasepariert) legt fest, welche Pattern-Indikatoren in einem Bulk-Call angefragt werden; Default: `breakaway,engulfing,hammer,shootingstar,doji`.
- Für Support/Resistance/Trend wird im selben Bulk-Call `pivotpoints` verwendet; Override per `TAAPI_SUPPORT_RESISTANCE_ENDPOINT` möglich.
- Falls der Provider andere Slugs verwendet, können `TAAPI_PATTERN_ENDPOINT` (einzelner Override) und `TAAPI_SUPPORT_RESISTANCE_ENDPOINT` die Standard-Endpunkte überschreiben.
- Free-Plan-Hinweis: 1 Request pro 15 Sekunden (bis zu 20 Berechnungen via Bulk). Der Code schickt genau **einen** Bulk-Request für Pattern + S/R und wartet davor 15 Sekunden; bei langen Pattern-Listen bleibt es bei einem Request. Der Bulk-Call nutzt `GET https://api.taapi.io/bulk?secret=...&construct=[...]`, wobei `construct` eine JSON-codierte Liste enthält, z. B. `[{"exchange":"binance","symbol":"BTC/USDT","interval":"1h","indicators":[{"indicator":"breakaway","id":"breakaway"}, {"indicator":"pivotpoints","id":"pivotpoints"}]}]`.
- Konfigurierbare Parameter via `.env` oder Umgebung:
  - Markt: `SYMBOL` (Default `BTC/USDT`), `CANDLE_INTERVAL` (Default `1d`), `CANDLE_COUNT`
  - Liquidationen: `LIQ_TF` (Default `2h`), `LIQ_LOOKBACK_DAYS`
  - Fear & Greed: `FNG_DAYS`
  - Feature-Switches: `ENABLE_FINNHUB`, `ENABLE_FRED`

## Nutzung
1. `.env` mit API-Keys und gewünschten Parametern anlegen.
2. Abhängigkeiten installieren: `pip install -r requirements.txt`
3. Pipeline starten: `python main.py`
4. Ergebnisse finden sich unter `reports/`: Modul-spezifische HTML/PNG-Dateien sowie die generierte `index.html`-Übersicht.

## Hinweis zu Datenquellen
Die Anwendung greift live auf Börsen- und Finanz-APIs zu. Stelle sicher, dass API-Schlüssel gültig sind und eventuelle Rate Limits berücksichtigt werden. Bei deaktivierten APIs (mittels Feature-Switch) werden entsprechende Daten übersprungen oder Platzhalter erzeugt.
