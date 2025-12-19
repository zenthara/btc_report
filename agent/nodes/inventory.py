# path: /agent/nodes/inventory.py

from agent.state import AgentState


def inventory_node(state: AgentState) -> AgentState:
    report = state["report"]
    modules = {}

    for name, payload in report.items():
        if not isinstance(payload, dict):
            continue
        if not any(k in payload for k in ("facts", "features", "signals")):
            continue

        modules[name] = {
            "module_meta": payload.get("module_meta"),
            "facts": payload.get("facts", []),
            "features": payload.get("features", []),
            "signals": payload.get("signals", []),
            "text": payload.get("text"),
        }

    return {
        **state,
        "inventory": {
            "modules": modules,
            "module_names": list(modules.keys()),
            "timestamp": report.get("timestamp"),
            "generated_at": report.get("generated_at"),
        },
    }
