# path: /agent/state.py

from typing import TypedDict, Dict, Any, List


class AgentState(TypedDict, total=False):
    # input
    report: Dict[str, Any]

    # pipeline artifacts
    inventory: Dict[str, Any]
    conflicts: List[Dict[str, Any]]

    # llm drafts
    synthesis: Dict[str, Any]
    planning: Dict[str, Any]

    # final
    output: Dict[str, Any]
