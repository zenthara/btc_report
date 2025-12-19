# path: /agent/graph.py

from langgraph.graph import StateGraph, END
from agent.state import AgentState

from agent.nodes.inventory import inventory_node
from agent.nodes.conflicts import conflicts_node
from agent.nodes.synthesis import synthesis_node
from agent.nodes.planning import planning_node
from agent.nodes.evidence import evidence_node


def build_agent_graph():
    g = StateGraph(AgentState)

    g.add_node("inventory", inventory_node)
    g.add_node("conflicts", conflicts_node)
    g.add_node("synthesis", synthesis_node)
    g.add_node("planning", planning_node)
    g.add_node("evidence", evidence_node)

    g.set_entry_point("inventory")
    g.add_edge("inventory", "conflicts")
    g.add_edge("conflicts", "synthesis")
    g.add_edge("synthesis", "planning")
    g.add_edge("planning", "evidence")
    g.add_edge("evidence", END)

    return g.compile()
