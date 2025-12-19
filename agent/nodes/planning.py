# path: /agent/nodes/planning.py

from agent.state import AgentState
from utils.ai_utils import call_llm_json


from typing import Dict, Any
from utils.ai_utils import call_llm_json


def planning_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Erstellt Trading- & Investing-Pläne auf Basis der Synthese.
    KEINE Berechnungen, KEINE Signalerzeugung – nur Struktur & Priorisierung.
    """

    synthesis = state.get("synthesis", {})
    inventory = state.get("inventory", {})

    system = (
        "Du bist ein professioneller Trading- & Investing-Analyst für Bitcoin. "
        "Du erstellst strukturierte Pläne auf Basis vorliegender Analysen. "
        "Keine Berechnungen, keine neuen Daten, keine Indikatoren."
    )

    prompt = f"""
Gegeben ist eine Markt-Synthese eines BTC-Daily-Reports.

SYNTHESIS (JSON):
{synthesis}

AUFGABE:
- Erstelle einen klaren Trading-Plan (kurzfristig).
- Erstelle ein Investing-Overlay (mittel-/langfristig).
- Verwende ausschließlich Informationen aus der Synthese.
- Keine neuen Annahmen ohne Kennzeichnung.
- Antworte AUSSCHLIESSLICH mit validem JSON.
- Kein Text außerhalb des JSON.

OUTPUT-STRUKTUR:
{{
  "trading_plan": {{
    "bias": {{
      "label": "long|short|neutral",
      "confidence": 0.0
    }},
    "setups": [
      {{
        "name": "string",
        "direction": "long|short",
        "entry": "string",
        "invalidation": "string",
        "risk": "low|medium|high",
        "idea": "string"
      }}
    ],
    "no_trade_conditions": ["string"]
  }},
  "investing_overlay": {{
    "stance": "string",
    "actions": ["string"],
    "hedges": ["string"]
  }}
}}
"""

    json_schema = {
        "type": "object",
        "required": ["trading_plan", "investing_overlay"],
        "properties": {
            "trading_plan": {"type": "object"},
            "investing_overlay": {"type": "object"},
        },
    }

    plan = call_llm_json(
        system=system,
        prompt=prompt,
        json_schema=json_schema,
        reasoning_effort="medium",
        max_tokens=3000,
        cache_key=("agent", "planning", inventory.get("timestamp", "na")),
    )
    return {
        **state,
        "planning": plan,
    }

