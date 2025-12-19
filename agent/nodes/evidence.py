# path: /agent/nodes/evidence.py

from agent.state import AgentState
from agent.jsonpath_min import resolve


def _filter_evidence(obj, report):
    if isinstance(obj, dict):
        if "evidence" in obj and isinstance(obj["evidence"], list):
            obj["evidence"] = [
                p for p in obj["evidence"]
                if resolve(p, report).exists
            ]
        for v in obj.values():
            _filter_evidence(v, report)
    elif isinstance(obj, list):
        for v in obj:
            _filter_evidence(v, report)


def evidence_node(state: AgentState) -> AgentState:
    synthesis = state["synthesis"]
    planning = state["planning"]

    output = {
        **synthesis,
        **planning,
    }

    _filter_evidence(output, state["report"])

    return {
        **state,
        "output": output,
    }
