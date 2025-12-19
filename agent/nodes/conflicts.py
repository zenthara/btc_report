# path: /agent/nodes/conflicts.py

from agent.state import AgentState


def conflicts_node(state: AgentState) -> AgentState:
    inventory = state["inventory"]
    signals = []

    for mod, data in inventory["modules"].items():
        for i, s in enumerate(data.get("signals", [])):
            if isinstance(s, dict) and "key" in s:
                signals.append({
                    "module": mod,
                    "key": s["key"],
                    "value": s.get("value"),
                    "path": f"$.{mod}.signals[{i}]",
                })

    bullish = []
    bearish = []

    for s in signals:
        v = str(s["value"]).lower()
        if v in ("bullish", "risk_on", "short_squeeze"):
            bullish.append(s)
        if v in ("bearish", "risk_off", "long_squeeze"):
            bearish.append(s)

    conflicts = []
    if bullish and bearish:
        conflicts.append({
            "type": "direction_conflict",
            "description": "Gleichzeitig bullische und bärische Signale aus unterschiedlichen Modulen.",
            "bullish": bullish,
            "bearish": bearish,
            "impact": "Bias reduzieren / Wait bevorzugen.",
        })

    return {
        **state,
        "conflicts": conflicts,
    }
