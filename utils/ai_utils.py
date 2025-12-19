from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Dict, Any, Tuple, List

from openai import (
    OpenAI,
    BadRequestError,
    APIError,
    APIConnectionError,
    RateLimitError,
)

from utils.env_utils import (
    OPENAI_API_KEY,
    OPENAI_MODEL,
    OPENAI_TEMPERATURE,
    OPENAI_TIMEOUT_SECONDS, RUN_TIMESTAMP, OPENAI_REASONING_EFFORT,
)

# ---------------------------------------------------------------------------
# OpenAI Client
# ---------------------------------------------------------------------------

client: OpenAI | None = None
import os

print("OPENAI_API_KEY set:", bool(os.getenv("OPENAI_API_KEY")))

if OPENAI_API_KEY:
    client = OpenAI(
        api_key=OPENAI_API_KEY,
        timeout=OPENAI_TIMEOUT_SECONDS,
    )


def _is_gpt5(model: str) -> bool:
    m = (model or "").lower()
    return m.startswith("gpt-5")


def _chat_completion(
        prompt: str,
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 400,
        response_format: dict | None = None,
        reasoning_effort: str | None = None,
) -> str:
    """
    Zentraler Wrapper für Chat Completions mit robustem Fehlerhandling.
    - GPT-5 kompatibel: max_completion_tokens + reasoning_effort
    - temperature nur bei reasoning_effort == "none"
    - Retry bei leerem Output (typisch bei Reasoning-Budget)
    """

    if not OPENAI_API_KEY or client is None:
        return "AI-Analyse nicht verfügbar: Kein OPENAI_API_KEY gesetzt."

    effective_model = model or OPENAI_MODEL
    if not effective_model:
        return "AI-Analyse nicht verfügbar: Kein OpenAI-Model konfiguriert."

    # Messages: "developer" bevorzugt
    messages: list[Dict[str, str]] = []
    if system:
        messages.append({"role": "developer", "content": system})
    messages.append({"role": "user", "content": prompt})

    kwargs: Dict[str, Any] = {
        "model": effective_model,
        "messages": messages,
    }

    # -------------------------
    # Parameter je Modellfamilie
    # -------------------------
    if _is_gpt5(effective_model):
        # GPT-5: max_tokens -> max_completion_tokens
        kwargs["max_completion_tokens"] = max_tokens

        # reasoning_effort: Parameter > env_utils Default
        reff = reasoning_effort if reasoning_effort is not None else OPENAI_REASONING_EFFORT
        if reff:
            kwargs["reasoning_effort"] = reff

        # temperature nur wenn reasoning_effort == "none"
        if OPENAI_TEMPERATURE is not None and kwargs.get("reasoning_effort") == "none":
            kwargs["temperature"] = OPENAI_TEMPERATURE
    else:
        # GPT-4o & Co: klassisch
        kwargs["max_tokens"] = max_tokens
        if OPENAI_TEMPERATURE is not None:
            kwargs["temperature"] = OPENAI_TEMPERATURE

    if response_format is not None:
        kwargs["response_format"] = response_format

    # -------------------------
    # Helper: Call + Content extrahieren
    # -------------------------
    def _do_call(call_kwargs: Dict[str, Any]) -> tuple[str | None, str | None]:
        r = client.chat.completions.create(
            **call_kwargs,
            timeout=int(OPENAI_TIMEOUT_SECONDS),
        )
        c0 = r.choices[0]
        m0 = c0.message
        content0 = getattr(m0, "content", None)
        finish0 = getattr(c0, "finish_reason", None)
        return content0, finish0

    # -------------------------
    # 1) Primary Call + BadRequest Retries
    # -------------------------
    try:
        content, finish_reason = _do_call(kwargs)

    except BadRequestError as e:
        msg = str(e).lower()

        # Retry A: temperature raus
        if "temperature" in msg and "temperature" in kwargs:
            try:
                kwargs.pop("temperature", None)
                content, finish_reason = _do_call(kwargs)
            except Exception as e2:  # noqa: BLE001
                raise RuntimeError(f"BadRequest after retry: {e2}") from e2


        # Retry B: response_format raus
        elif "response_format" in msg and "response_format" in kwargs:
            try:
                kwargs.pop("response_format", None)
                content, finish_reason = _do_call(kwargs)
            except Exception as e2:  # noqa: BLE001
                raise RuntimeError(f"BadRequest after retry: {e2}") from e2


        # Retry C: max_tokens -> max_completion_tokens
        elif "max_tokens" in msg and "max_tokens" in kwargs:
            try:
                v = kwargs.pop("max_tokens")
                kwargs["max_completion_tokens"] = v
                content, finish_reason = _do_call(kwargs)
            except Exception as e2:  # noqa: BLE001
                raise RuntimeError(f"BadRequest after retry: {e2}") from e2


    except (APIConnectionError, RateLimitError, APIError) as e:
        raise RuntimeError(f"API/Network error: {e}") from e

    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Unknown error: {e}") from e


    # -------------------------
    # 2) Retry bei leerem Content (Reasoning-Budget / 0 Output Tokens)
    # -------------------------
    if not content or not str(content).strip():
        if _is_gpt5(effective_model):
            retry_kwargs = dict(kwargs)

            # Budget hoch, damit Output sicher Platz hat
            if "max_completion_tokens" in retry_kwargs:
                retry_kwargs["max_completion_tokens"] = max(
                    900, int(retry_kwargs["max_completion_tokens"]) * 3
                )
            else:
                retry_kwargs["max_completion_tokens"] = 900

            # Reasoning aus (für kurze Texte sehr stabil)
            retry_kwargs["reasoning_effort"] = "none"

            # temperature jetzt erlaubt (optional)
            if OPENAI_TEMPERATURE is not None:
                retry_kwargs["temperature"] = OPENAI_TEMPERATURE

            try:
                content2, _finish2 = _do_call(retry_kwargs)
                if content2 and str(content2).strip():
                    return str(content2).strip()
            except Exception:
                pass

        raise RuntimeError(f"Empty model output (finish_reason={finish_reason})")


    return str(content).strip()


def _fallback_text(chart_type: str, values: dict, reason: str) -> str:
    """
    Fallback-Text, wenn AI-Call nicht möglich ist.
    """
    summary_parts = [f"{k}={v}" for k, v in values.items()]
    summary_str = ", ".join(summary_parts)
    return (
        f"Automatische AI-Analyse für {chart_type} war nicht verfügbar "
        f"({reason}). Basisdaten: {summary_str}"
    )


# ---------------------------------------------------------------------------
# FNG Interpretation (Fear & Greed)
# ---------------------------------------------------------------------------


_FNG_INTERPRETATION_CACHE: dict[tuple[str, str], str] = {}


def generate_fng_interpretation(
        fng_ai_report: Dict[str, Any],
        model: str | None = None,
) -> str:
    """
    Erzeugt eine ausführliche, deutschsprachige Interpretation des Fear-&-Greed-Moduls.
    Nutzt den kompakten AI-Report des FNGModule als Input.
    """

    # Optionales, modulspezifisches Modell aus ENV, sonst Global-Default
    if model is None:
        model = os.getenv("FNG_INTERPRETATION_MODEL", OPENAI_MODEL or "")

    # Cache-Key: nur RUN_TIMESTAMP + Modell
    cache_key = (RUN_TIMESTAMP, model)

    cached = _FNG_INTERPRETATION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # Kein Cache-Hit: neu berechnen
    if not OPENAI_API_KEY or client is None:
        # Fallback: Knappe „dumme“ Interpretation aus den gelieferten Zahlen
        current = fng_ai_report.get("current", {})
        changes = fng_ai_report.get("changes", {})
        avg = fng_ai_report.get("averages", {})

        text = (
            "AI-Interpretation nicht verfügbar. Kurzfassung aus Rohdaten: "
            f"Aktueller FNG-Wert: {current.get('value', '?')} "
            f"({current.get('classification', '?')}, Regime: {current.get('regime', '?')}). "
            f"Änderung 7 Tage: {changes.get('change_7d', '?')} Punkte, "
            f"Änderung 30 Tage: {changes.get('change_30d', '?')} Punkte. "
            f"Durchschnitt 7 Tage: {avg.get('avg_7d', '?')}, "
            f"Durchschnitt 30 Tage: {avg.get('avg_30d', '?')}."
        )
        _FNG_INTERPRETATION_CACHE[cache_key] = text
        return text

    prompt = f"""
Du bist ein professioneller Bitcoin-Marktanalyst.
Analysiere die folgenden Kennzahlen des Bitcoin Fear-&-Greed-Index und formuliere
eine Interpretation auf DEUTSCH.

Daten (JSON):
{fng_ai_report}

Erzeuge einen gut lesbaren Text mit folgenden Anforderungen:

1. Gehe auf drei Zeithorizonte ein:
   - kurzfristig (letzte Tage / letzte Woche),
   - mittelfristig (ca. letzter Monat),
   - langfristig (über den gesamten sichtbaren Zeitraum im Chart, soweit aus den Kennzahlen ableitbar).
2. Erkläre klar, ob das aktuelle Sentiment eher von Angst oder Gier geprägt ist und
   wie stark die Abweichung von den Durchschnitten und Extremen der letzten 30 Tage ist.
3. Weise auf mögliche Implikationen für Momentum und Mean-Reversion hin
   (z.B. „extreme Angst könnte mittelfristig zu Erholung führen“, ohne konkrete Trading-Empfehlung).
4. Schreibe sachlich, ohne Emojis, ohne Bullet-Points.
5. Länge: ungefähr 180–250 Wörter.
6. Kein Disclaimer, keine Anrede, keine Zusammenfassung des Prompts – nur den Analyse-Text.
"""

    system_msg = "Du bist ein erfahrener, nüchterner Krypto-Marktanalyst."

    text = _chat_completion(
        prompt=prompt,
        system=system_msg,
        model=model,
        max_tokens=350,
    )

    _FNG_INTERPRETATION_CACHE[cache_key] = text
    return text


# ---------------------------------------------------------------------------
# Generische Chart-Interpretation
# ---------------------------------------------------------------------------


_CHART_INTERPRETATION_CACHE: dict[tuple[str, str], str] = {}


def generate_chart_interpretation(chart_type: str, values: dict) -> str:
    """
    Erstellt eine kurze, sachliche Chart-Interpretation auf Basis der übergebenen Werte.
    Nutzt die Chat Completions API mit robustem Fallback.

    Cache-Key: (RUN_TIMESTAMP, chart_type)
    values werden für den Text verwendet, aber gehen nicht in den Cache-Key ein.
    """

    cache_key = (RUN_TIMESTAMP, chart_type)
    cached = _CHART_INTERPRETATION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # Kein Cache-Hit: neu berechnen
    if not OPENAI_API_KEY or client is None:
        text = _fallback_text(chart_type, values, "Kein OPENAI_API_KEY gesetzt")
        _CHART_INTERPRETATION_CACHE[cache_key] = text
        return text

    prompt = f"""
Du bist ein professioneller Finanzmarktanalyst.
Erstelle eine präzise, datengetriebene Analyse für den folgenden Chart.

Chart-Typ: {chart_type}
Daten (nicht interpretieren, sondern ausschließlich nutzen):
{values}

Anforderungen:
1. Länge: 3–5 Sätze.
2. Keine konkreten Handels-Empfehlungen.
3. Sehr sachlich und analytisch.
4. Verwende ausschließlich die im Datensatz enthaltenen Volatilitätsindikatoren.

Spezifische Anweisungen:
- Wenn ein Volatilitätsindikator vorhanden ist (z. B. ATR, Standardabweichung, realized_vol):
    * Nenne den Indikator explizit.
    * Erkläre ihn in 1 kurzem Satz (z. B. „ATR misst die durchschnittliche Handelsspanne...“).
    * Interpretiere den konkreten Wert (z. B. „ATR(14) von 350 USD zeigt erhöhte Intraday-Schwankungen“).
    * Berechne die Volatilität nicht selbst (z. B. nicht „High minus Low“).

- Bei Preischarts:
    * Trend qualitativ benennen (aufwärts / abwärts / seitwärts).
    * Trendstärke anhand der übergebenen Werte beschreiben.

- Bei RSI:
    * RSI-Bereich benennen.
    * Interpretationslogik anwenden (neutrale Zone / überkauft / überverkauft).

- Bei MACD:
    * MACD-Lage vs. Signallinie interpretieren (bullisch / bärisch).

- Generelle Indikatoren (ATR, RSI, MACD):
    * Kurze Definition, aktuellen Wert, Interpretation in Bezug auf Trend oder Volatilität.
"""

    text = _chat_completion(
        prompt=prompt,
        system="Du bist ein erfahrener, nüchterner Finanzmarktanalyst.",
        max_tokens=320,
    )

    # Falls _chat_completion schon eine Fehlermeldung liefert, nicht doppelt wrappen
    if text.startswith("AI-Analyse nicht verfügbar"):
        text = _fallback_text(chart_type, values, text)

    _CHART_INTERPRETATION_CACHE[cache_key] = text
    return text


def generate_liquidation_interpretation(values: dict) -> dict:
    chart_type = "liquidation_risk"
    cache_key = (RUN_TIMESTAMP, chart_type)
    cached = _CHART_INTERPRETATION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    def _fallback(reason: str) -> dict:
        cp = values.get("aktueller_preis")
        conf = values.get("confidence")
        imb = values.get("imbalance_score")
        return {
            "plausibel": False if (conf is not None and float(conf) < 0.35) else True,
            "plausibilitaet_gruende": [
                                          f"AI-Analyse nicht verfügbar ({reason}). Interpretation per Heuristik.",
                                          "Die Zonen sind modellbasiert (ex-ante) und können bei Datenlücken oder ungewöhnlicher Marktstruktur verzerrt sein.",
                                      ][:3],
            "regime": "Gemischt/unklar",
            "fazit": f"Modellierte Liquidationszonen um den aktuellen Preis {cp}. Confidence={conf}, Imbalance={imb}.",
            "hinweise": [
                            "Zonen sind als Risiko-Cluster zu verstehen, nicht als exakte Liquidationslevels.",
                            "Bei niedriger Confidence sollte das Signal im Gesamtreport geringer gewichtet werden.",
                        ][:4],
        }

    def _strip_code_fences(s: str) -> str:
        s = (s or "").strip()
        if s.startswith("```"):
            s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
            s = re.sub(r"\s*```$", "", s)
        return s.strip()

    def _sanitize_json_like(s: str) -> str:
        s = _strip_code_fences(s)

        # normalize smart quotes
        s = s.replace("“", '"').replace("”", '"').replace("„", '"').replace("’", "'").replace("‘", "'")

        # remove trailing commas before } or ]
        s = re.sub(r",\s*([}\]])", r"\1", s)

        return s

    def _extract_json_object_text(s: str) -> str:
        """
        Extrahiert den ersten JSON-Objekt-Block aus beliebigem Text.
        """
        s = _strip_code_fences(s)

        start = s.find("{")
        if start == -1:
            raise ValueError("Kein JSON-Objekt im Output gefunden (kein '{').")

        decoder = json.JSONDecoder()
        # raw_decode erwartet JSON direkt am String-Anfang -> wir schneiden ab start
        obj, end = decoder.raw_decode(s[start:])
        if not isinstance(obj, dict):
            raise ValueError("JSON geparst, aber kein Objekt (dict).")
        # return exakt den Bereich, den decoder konsumiert hat
        return s[start:start + end]

    if not OPENAI_API_KEY or client is None:
        out = _fallback("Kein OPENAI_API_KEY gesetzt")
        _CHART_INTERPRETATION_CACHE[cache_key] = out
        return out

    prompt = f"""
Du bist ein professioneller Finanzmarktanalyst (nüchtern, datengetrieben).
Interpretiere modellierte Liquidations-Risiko-Zonen (ex-ante) für BTC-Futures.

Daten (ausschließlich nutzen):
{values}

Gib ausschließlich ein JSON-Objekt zurück mit Keys:
plausibel (bool), plausibilitaet_gruende (max 3), regime (string), fazit (max 400 Zeichen), hinweise (max 4).
Keine Code-Fences.
""".strip()

    # optional: falls du response_format integriert hast
    try:
        text = _chat_completion(
            prompt=prompt,
            system="Du bist ein erfahrener, nüchterner Finanzmarktanalyst.",
            max_tokens=260,
            response_format={"type": "json_object"},
        )
    except TypeError:
        text = _chat_completion(
            prompt=prompt,
            system="Du bist ein erfahrener, nüchterner Finanzmarktanalyst.",
            max_tokens=260,
        )

    raw = str(text) if text is not None else ""

    # Parse-Versuch 1: raw_decode direkt
    try:
        json_text = _extract_json_object_text(raw)
        out = json.loads(json_text)

    except Exception:
        # Parse-Versuch 2: sanitize + raw_decode + loads
        try:
            cleaned = _sanitize_json_like(raw)
            json_text = _extract_json_object_text(cleaned)
            out = json.loads(json_text)
        except Exception as e2:
            out = _fallback(str(e2))

    # normalize
    out.setdefault("plausibel", True)
    out.setdefault("plausibilitaet_gruende", [])
    out.setdefault("regime", "")
    out.setdefault("fazit", "")
    out.setdefault("hinweise", [])

    out["plausibilitaet_gruende"] = list(out["plausibilitaet_gruende"])[:3]
    out["hinweise"] = list(out["hinweise"])[:4]
    out["fazit"] = str(out["fazit"])[:400]

    _CHART_INTERPRETATION_CACHE[cache_key] = out
    return out


_NEWS_INTERPRETATION_CACHE: Dict[Tuple[str, str], str] = {}


def summarize_crypto_news_headlines(
        *,
        headlines: List[Dict[str, Any]],
        max_words: int = 120,
) -> str:
    """
    Erstellt eine kurze, sachliche AI-Interpretation auf Basis von Crypto-News-HEADLINES.

    Cache-Key: (RUN_TIMESTAMP, "crypto_news")
    Headlines beeinflussen den Text, aber NICHT den Cache-Key
    (analog zu generate_chart_interpretation()).
    """

    cache_key = (RUN_TIMESTAMP, "crypto_news")
    cached = _NEWS_INTERPRETATION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if not headlines:
        result = "Keine relevanten Crypto-News verfügbar; keine Interpretation möglich."
        _NEWS_INTERPRETATION_CACHE[cache_key] = result
        return result

    # -----------------------------
    # Headlines kompakt aufbereiten
    # -----------------------------
    lines: list[str] = []
    for i, h in enumerate(headlines[:10], start=1):
        title = (h.get("headline") or "").strip()
        source = (h.get("source") or "").strip()
        if title:
            if source:
                lines.append(f"{i}. {title} ({source})")
            else:
                lines.append(f"{i}. {title}")

    if not lines:
        result = "Keine verwertbaren Headlines vorhanden."
        _NEWS_INTERPRETATION_CACHE[cache_key] = result
        return result

    prompt = f"""
Du bist ein professioneller Krypto-Marktanalyst.

Nutze AUSSCHLIESSLICH die folgenden News-HEADLINES.
Keine externen Informationen. Keine Einzelartikel-Zusammenfassungen.

Aufgabe:
- 1 Satz: dominantes Markt-Narrativ / Stimmung
- 2–3 Sätze: wichtigste Treiber (z. B. Regulation, ETF/Institutionen, Security/Hacks, Makro)
- Optional: 2 kurze Bullet-Points mit Risiken oder Volatilitätskatalysatoren

Regeln:
- Keine Aufzählung der Headlines
- Keine Zitate
- Kein Disclaimer
- Maximal {max_words} Wörter
- Klare, nüchterne Analystensprache

HEADLINES:
{chr(10).join(lines)}
""".strip()

    system = (
        "Du analysierst Markt-Narrative für einen täglichen Bitcoin-Report. "
        "Fokus: Klarheit, Kürze, Relevanz für Trader."
    )

    result = _chat_completion(
        prompt=prompt,
        system=system,
        max_tokens=max(200, int(max_words * 1.6)),
    )

    # Cache schreiben (auch Fehlermeldungen!)
    _NEWS_INTERPRETATION_CACHE[cache_key] = result
    return result


_MACRO_LIQUIDITY_CACHE: Dict[Tuple[str, str], str] = {}


def summarize_liquidity_m2_btc(
        *,
        values: dict,
        max_words: int = 140,
) -> str:
    """
    AI-Interpretation für Macro Liquidity Panel (US M2 shifted 10w vs BTC).
    Cache-Key: (RUN_TIMESTAMP, "macro_liquidity_m2")
    """
    cache_key = (RUN_TIMESTAMP, "macro_liquidity_m2")
    cached = _MACRO_LIQUIDITY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # values bleibt aus Cache-Key raus (wie bei dir)
    prompt = f"""
Erstelle eine kurze, sachliche Interpretation für einen täglichen Bitcoin-Report.
Kontext: US M2 (WM2NS) wird mit 10-Wochen-Verzögerung gegen BTC verglichen.

Daten (kompakt):
{values}

Aufgabe:
- 1 Satz: Liquidity-Regime (expanding/contracting/neutral)
- 2–3 Sätze: Implikation für BTC (Tailwind/Headwind) + Hinweis zum Delay
- Optional: 2 Bulletpoints mit Risiken (z.B. Datenlag, Regimewechsel)

Regeln:
- Maximal {max_words} Wörter
- Keine langen Erklärungen, keine Disclaimer
""".strip()

    system = "Du bist Makro-Analyst für einen täglichen Bitcoin-Marktbericht. Kurz, klar, handlungsrelevant."

    result = _chat_completion(
        prompt=prompt,
        system=system,
        max_tokens=max(220, int(max_words * 1.8)),
    )

    _MACRO_LIQUIDITY_CACHE[cache_key] = result
    return result


_YIELD_CURVE_CACHE: Dict[Tuple[str, str], str] = {}


def summarize_yield_curve_btc(*, values: dict, max_words: int = 130) -> str:
    cache_key = (RUN_TIMESTAMP, "yield_curve")
    cached = _YIELD_CURVE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    prompt = f"""
Erstelle eine kurze, sachliche Interpretation für einen täglichen BTC-Report.
Kontext: US 2Y/10Y Treasury Yields und 2s10s Spread (Financial Conditions Proxy).

Daten:
{values}

Aufgabe:
- 1 Satz: Regime (inverted/flat/steepening) + Bias (risk-off/neutral/risk-on)
- 2–3 Sätze: Implikation für BTC (Headwind/Tailwind), inkl. Hinweis: keine Kausalität, aber nützlicher Proxy
- Optional: 2 Bulletpoints für Event-/Volatilitätsrisiken

Max {max_words} Wörter. Keine langen Erklärungen, keine Disclaimer.
""".strip()

    system = "Du bist Makro-Analyst für einen täglichen Bitcoin-Marktbericht. Kurz, klar, handlungsrelevant."
    result = _chat_completion(prompt=prompt, system=system, max_tokens=max(220, int(max_words * 1.8)))

    _YIELD_CURVE_CACHE[cache_key] = result
    return result


_FED_BALANCE_SHEET_CACHE: Dict[Tuple[str, str], str] = {}


def summarize_fed_balance_sheet(*, values: dict, max_words: int = 130) -> str:
    cache_key = (RUN_TIMESTAMP, "fed_balance_sheet")
    cached = _FED_BALANCE_SHEET_CACHE.get(cache_key)
    if cached is not None:
        return cached

    prompt = f"""
Erstelle eine kurze, sachliche Interpretation für einen täglichen BTC-Report.
Kontext: Fed Total Assets (WALCL) als QE/QT Proxy (Liquidity Impulse).

Daten:
{values}

Aufgabe:
- 1 Satz: Trend (expanding/contracting/flat) + Liquidity Bias für risk assets
- 2–3 Sätze: Implikation für BTC (Tailwind/Headwind), inkl. Hinweis auf Lag/Transmission
- Optional: 2 Bulletpoints: Risiken (Policy shifts, data lag)

Max {max_words} Wörter. Keine langen Erklärungen, keine Disclaimer.
""".strip()

    system = "Du bist Makro-Analyst für einen täglichen Bitcoin-Marktbericht. Kurz, klar, handlungsrelevant."
    result = _chat_completion(prompt=prompt, system=system, max_tokens=max(220, int(max_words * 1.8)))

    _FED_BALANCE_SHEET_CACHE[cache_key] = result
    return result


def summarize_macro_scorecard_de(scorecard: dict, max_words: int = 220) -> str:
    """
    Deutschsprachige, strukturierte Makro-Zusammenfassung (Text-only),
    inkl. BTC-Ausblick short/mid/long term.
    """
    if not scorecard or scorecard.get("status") != "ok":
        return "Makro-Scorecard nicht verfügbar (unzureichende Daten)."

    payload = {
        "macro_bias": scorecard.get("macro_bias"),
        "confidence": scorecard.get("confidence"),
        "scores": scorecard.get("scores", {}),
        "drivers": (scorecard.get("drivers", [])[:5]),
        "headwinds": (scorecard.get("headwinds", [])[:5]),
        "watch_items": (scorecard.get("watch_items", [])[:6]),
        "facts": (scorecard.get("facts", [])[:8]),
    }

    system = (
        "Du bist ein präziser Makro-Analyst mit Fokus auf Bitcoin.\n"
        "Antworte ausschließlich auf Deutsch.\n"
        "Schreibe kompakt, kausal und ohne Floskeln."
    )

    prompt = (
        "Erstelle eine fundierte Makro-Zusammenfassung für einen täglichen Bitcoin-Report.\n"
        f"Maximal {max_words} Wörter.\n\n"
        "FORMAT (zwingend, Text-only, genau diese Überschriften verwenden):\n"
        "Gesamturteil:\n"
        "- 2–3 Sätze: Bias + Confidence + wichtigste Begründung.\n\n"
        "Mechanik:\n"
        "- 3–5 Sätze: erkläre kausal, wie Liquidität, Realzinsen/Renditen, USD/Risikoappetit auf BTC wirken.\n"
        "- Keine Wiederholung von Labels ohne Erklärung.\n\n"
        "BTC-Ausblick:\n"
        "- Kurzfristig (Tage–Wochen): 2 Sätze.\n"
        "- Mittelfristig (Wochen–Monate): 2 Sätze.\n"
        "- Langfristig (Monate+): 1–2 Sätze.\n\n"
        "Invalidation / Watch Items:\n"
        "- 3 Bulletpoints: welche Entwicklungen würden das Bild kippen oder verstärken.\n\n"
        "REGELN:\n"
        "- Keine Tabellen.\n"
        "- Keine Disclaimer.\n"
        "- Keine Links.\n"
        "- Keine Rohdaten-Listen; nutze sie nur für Begründungen.\n\n"
        f"Scorecard-Daten (JSON): {payload}"
    )

    # Tokens: grobe Heuristik (Deutsch ~1.2–1.5 Tokens/Wort). + Puffer
    max_tokens = int(max_words * 1.6) + 80

    return _chat_completion(
        prompt,
        system=system,
        max_tokens=max_tokens,
    )


def _extract_first_json_object(text: str) -> Dict[str, Any]:
    """
    Robust fallback: findet das erste top-level JSON-Objekt { ... } via Klammer-Zähler.
    Funktioniert auch, wenn das Modell vor/nach dem JSON Text ausgibt.
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("empty response")

    # Direktes JSON?
    if text.startswith("{") and text.endswith("}"):
        return json.loads(text)

    start = text.find("{")
    if start < 0:
        raise ValueError("no '{' found")

    depth = 0
    in_str = False
    escape = False

    for i in range(start, len(text)):
        ch = text[i]

        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue

        # not in string
        if ch == '"':
            in_str = True
            continue

        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start: i + 1]
                return json.loads(candidate)

    raise ValueError("unterminated JSON object")


_JSON_CACHE: Dict[Tuple[str, str, str], Dict[str, Any]] = {}


def call_llm_json(
        *,
        prompt: str,
        system: str | None = None,
        model: str | None = OPENAI_MODEL,
        max_tokens: int = 2000,
        reasoning_effort: str | None = OPENAI_REASONING_EFFORT,
        json_schema: dict | None = None,
        cache_key: tuple[str, str, str] | None = None,
) -> Dict[str, Any]:
    if cache_key and cache_key in _JSON_CACHE:
        return _JSON_CACHE[cache_key]

    def _call_with_format(fmt: dict | None, *, reff: str | None) -> str:
        return _chat_completion(
            prompt,
            system=system,
            model=model,
            max_tokens=max_tokens,
            response_format=fmt,
            reasoning_effort=reff,
        )

    # 1) Prefer structured outputs if schema provided
    print("\n=== LLM CALL ===")
    print("model:", model)
    print("reasoning_effort:", reasoning_effort)
    print("max_tokens:", max_tokens)
    print("json_schema:", bool(json_schema))

    fmt_schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "btc_overview_agent_output",
            "strict": True,
            "schema": json_schema,
        },
    }

    raw: str

    print("\n=== LLM CALL (before _chat_completion) ===")
    print("response_format:", fmt_schema if json_schema else {"type": "json_object"})

    try:
        if json_schema:
            fmt_schema = {
                "type": "json_schema",
                "json_schema": {
                    "name": "btc_overview_agent_output",
                    "strict": True,
                    "schema": json_schema,
                },
            }
            try:
                raw = _call_with_format(fmt_schema, reff=reasoning_effort)
            except Exception:
                # 2. Versuch: reasoning runter, Budget hoch (für JSON stabiler)
                raw = _call_with_format(fmt_schema, reff="none")
        else:
            try:
                raw = _call_with_format({"type": "json_object"}, reff=reasoning_effort)
            except Exception:
                raw = _call_with_format({"type": "json_object"}, reff="none")

    except Exception as e:
        print("\n=== LLM CALL EXCEPTION (FATAL) ===")
        print("exception:", repr(e))
        raise

    print("\n=== LLM RAW OUTPUT ===")
    print("type(raw):", type(raw))
    print("len(raw):", len(raw) if raw is not None else None)
    print("starts_with:", repr(raw[:80]) if raw else None)
    print("contains '{':", "{" in raw if raw else None)

    # 2) Parse
    try:
        obj = json.loads(raw)
        out = obj if isinstance(obj, dict) else {"value": obj}
        print("json.loads: OK")
    except Exception as e1:
        print("json.loads: FAILED:", e1)
        try:
            out = _extract_first_json_object(raw)
            print("_extract_first_json_object: OK")
        except Exception as e2:
            print("_extract_first_json_object: FAILED:", e2)
            print("RAW WAS:\n", raw)
            raise

    if cache_key:
        _JSON_CACHE[cache_key] = out
    return out


def _safe_snippet(s: str, n: int = 800) -> str:
    s = (s or "")
    return s[:n] + ("…<truncated>" if len(s) > n else "")


def _sha256(s: str) -> str:
    return hashlib.sha256((s or "").encode("utf-8")).hexdigest()


_REAL_YIELDS_CACHE: Dict[Tuple[str, str], str] = {}


def summarize_real_yields_btc(*, values: dict, max_words: int = 130) -> str:
    cache_key = (RUN_TIMESTAMP, "real_yields")
    cached = _REAL_YIELDS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    prompt = f"""
Erstelle eine kurze, sachliche Interpretation für einen täglichen BTC-Report.
Kontext: 10Y Real Yield (DFII10) als Diskontsatz- und Makro-Liquiditätsfaktor.

Daten:
{values}

Aufgabe:
- 1 Satz: Aktuelles Regime (tailwind/headwind/neutral)
- 2–3 Sätze: Implikation für BTC (Bewertung, Risk Appetite, Liquidity)
- Optional: 1–2 Watch Items (Yield Spike, Policy Shift)

Max {max_words} Wörter. Keine langen Erklärungen, keine Disclaimer.
""".strip()

    system = "Du bist Makro-Analyst für einen täglichen Bitcoin-Marktbericht. Kurz, klar, handlungsrelevant."
    result = _chat_completion(
        prompt=prompt,
        system=system,
        max_tokens=max(220, int(max_words * 1.8)),
    )

    _REAL_YIELDS_CACHE[cache_key] = result
    return result


_USD_INDEX_CACHE: Dict[Tuple[str, str], str] = {}


def summarize_usd_btc(*, values: dict, max_words: int = 130) -> str:
    cache_key = (RUN_TIMESTAMP, "usd_index")
    cached = _USD_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached

    prompt = f"""
Erstelle eine kurze, sachliche Interpretation für einen täglichen BTC-Report.
Kontext: USD Broad Index (DTWEXBGS) als globaler Liquidity- und Risk-Faktor.

Daten:
{values}

Aufgabe:
- 1 Satz: USD-Trend (strengthening/weakening/flat)
- 2–3 Sätze: Implikation für BTC (Headwind/Tailwind, Risk Appetite)
- Optional: 1–2 Watch Items (FX Stress, Carry Unwind)

Max {max_words} Wörter. Keine langen Erklärungen, keine Disclaimer.
""".strip()

    system = "Du bist Makro-Analyst für einen täglichen Bitcoin-Marktbericht. Kurz, klar, handlungsrelevant."
    result = _chat_completion(
        prompt=prompt,
        system=system,
        max_tokens=max(220, int(max_words * 1.8)),
    )

    _USD_INDEX_CACHE[cache_key] = result
    return result


_VIX_CACHE: Dict[Tuple[str, str], str] = {}


def summarize_vix_btc(*, values: dict, max_words: int = 130) -> str:
    cache_key = (RUN_TIMESTAMP, "vix")
    cached = _VIX_CACHE.get(cache_key)
    if cached is not None:
        return cached

    prompt = f"""
Erstelle eine kurze, sachliche Interpretation für einen täglichen BTC-Report.
Kontext: VIX als Risk-Off / Volatility Proxy für globale Märkte.

Daten:
{values}

Aufgabe:
- 1 Satz: Risk-Regime (risk-on / risk-off / neutral)
- 2–3 Sätze: Bedeutung für BTC (Volatility, Liquidationsrisiko)
- Optional: 1–2 Watch Items (Vol-Spike, Event Risk)

Max {max_words} Wörter. Keine langen Erklärungen, keine Disclaimer.
""".strip()

    system = "Du bist Makro-Analyst für einen täglichen Bitcoin-Marktbericht. Kurz, klar, handlungsrelevant."
    result = _chat_completion(
        prompt=prompt,
        system=system,
        max_tokens=max(220, int(max_words * 1.8)),
    )

    _VIX_CACHE[cache_key] = result
    return result
