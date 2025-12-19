# path: /agent/nodes/synthesis.py

from agent.state import AgentState
from utils.ai_utils import call_llm_json


def synthesis_node(state: AgentState) -> AgentState:
    inventory = state["inventory"]
    conflicts = state.get("conflicts", [])

    system = (
        "Du bist ein professioneller AI-Marktanalyst für Bitcoin.\n"
        "Regeln:\n"
        "- Arbeite ausschließlich mit den gelieferten Modulen\n"
        "- Keine Rechnungen, keine Indikator-Logik\n"
        "- Jede Kernaussage braucht Evidence-Pfade\n"
        "- Deutsch\n"
    )

    prompt = f"""
MODULE-INVENTAR:
{inventory}

KONSISTENZKONFLIKTE:
{conflicts}

AUFGABE:
1. Bestimme Marktregime (Label + Confidence)
2. Identifiziere zentrale Treiber
3. Benenne Unsicherheiten

OUTPUT:
JSON mit:
- market_regime
- key_drivers
- risks
- unknowns

WICHTIG:
Antworte AUSSCHLIESSLICH mit validem JSON.
Kein erklärender Text, kein Markdown, keine Einleitung.
"""

    json_schema = {
        "type": "object",
        "required": ["market_regime", "key_drivers", "risks", "unknowns"],
    }

    print("\n=== SYNTHESIS NODE ===")
    print("inventory timestamp:", inventory.get("timestamp"))

    synthesis = call_llm_json(
        system=system,
        prompt=prompt,
        json_schema=json_schema,
        reasoning_effort="medium",
        max_tokens=3000,
        # 🔑 WICHTIG: stabiler Cache-Key verhindert leere Replays
        cache_key=("agent", "synthesis", inventory.get("timestamp", "na")),
    )

    print("synthesis keys:", synthesis.keys() if isinstance(synthesis, dict) else type(synthesis))

    # if not synthesis or not isinstance(synthesis, dict):
    #     synthesis = {
    #         "market_regime": {
    #             "label": "unknown",
    #             "confidence": 0.0,
    #             "note": "LLM lieferte keinen validen JSON-Output"
    #         },
    #         "key_drivers": [],
    #         "risks": [{
    #             "risk": "Leerer oder ungültiger LLM-Output",
    #             "severity": "high"
    #         }],
    #         "unknowns": [{
    #             "unknown": "LLM response parsing failed"
    #         }],
    #     }

    return {
        **state,
        "synthesis": synthesis,
    }
