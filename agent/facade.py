# path: /agent/facade.py
from agent.graph import build_agent_graph
def run_ai_agent(report: dict) -> dict:
    graph = build_agent_graph()
    state = graph.invoke({"report": report})

    # Wenn du bereits einen Final-Node hast, der agent_output setzt:
    if isinstance(state, dict) and "agent_output" in state:
        return state["agent_output"]

    # Fallback: häufig sind synthesis/planning getrennt
    synthesis = state.get("synthesis", {}) if isinstance(state, dict) else {}
    planning = state.get("planning", {}) if isinstance(state, dict) else {}

    # Minimaler Merge in den stabilen Output-Vertrag
    merged = {}
    merged.update(synthesis if isinstance(synthesis, dict) else {})
    merged.update(planning if isinstance(planning, dict) else {})
    return merged
