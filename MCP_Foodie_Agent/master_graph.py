"""Master graph wiring. Subgraphs are compiled and added as nodes."""
from cofiguration.applogging import get_logger

from langgraph.graph import StateGraph, END
from typing import Annotated, Any, Literal
from state import MasterState, foodie_agent_state
from master_nodes import (
    input_guardrail_node,
    reformulator_node,
    extract_preferences_node,
    orchestrator_node,
    reject_node,
    answer_aggregator_node,
    output_guardrail_node,
    tone_node,
)
from subgraphs.discovery_subgraph import build_discovery_subgraph
from subgraphs.rag_subgraph import build_rag_subgraph

log = get_logger(__name__)
def _route_after_input_guard(state: foodie_agent_state,) -> str:
    # return "reformulator" if state.get("is_safe_input") else "reject"
    if state.get("guardrail_status") == "allowed":
        log.info(f"{state.get('guardrail_reason')}")
        return "route_preferences"
        # return "reformulator"
    return "route_reject"
def _route_after_orchestrator(state: foodie_agent_state,) -> Literal["discovery_subgraph", "rag_subgraph", "aggregator"]:
  if state.get("use_discovery", True):
    return "discovery_subgraph"
  if state.get("use_rag", True):
    return "rag_subgraph"
  return "aggregator"

def _route_after_discovery(state: foodie_agent_state,) -> Literal["rag_subgraph", "aggregator"]:
  if state.get("use_rag", True):
    return "rag_subgraph"
  return "aggregator"

def build_master_graph(checkpointer=None):
    g = StateGraph(foodie_agent_state)

    # Master nodes
    g.add_node("input_guardrail", input_guardrail_node)
    g.add_node("reformulator", reformulator_node)
    g.add_node("preferences", extract_preferences_node)
    g.add_node("orchestrator", orchestrator_node)
    g.add_node("reject", reject_node)
    g.add_node("aggregator", answer_aggregator_node)
    g.add_node("output_guardrail", output_guardrail_node)
    g.add_node("tone", tone_node)

    # Compiled subgraphs as nodes
    g.add_node("discovery_subgraph", build_discovery_subgraph())
    g.add_node("rag_subgraph", build_rag_subgraph())

    # Wiring — sequential execution (parallel fan-out requires LangGraph >=0.3)
    g.set_entry_point("input_guardrail")
    g.add_conditional_edges(
        "input_guardrail",
        _route_after_input_guard,
        #{"reformulator": "reformulator", "reject": "reject"},
        {"route_preferences": "preferences", "route_reject": "reject"},

    )
    g.add_edge("reject", END)
    # g.add_edge("reformulator", "orchestrator")
    g.add_edge("preferences", "orchestrator")

    g.add_conditional_edges(
        "orchestrator",
        _route_after_orchestrator,
        {
            "discovery_subgraph": "discovery_subgraph",
            "rag_subgraph": "rag_subgraph",
            "aggregator": "aggregator",
        },
    )
    g.add_conditional_edges(
        "discovery_subgraph",
        _route_after_discovery,
        {
            "rag_subgraph": "rag_subgraph",
            "aggregator": "aggregator",
        },
    )

    # g.add_edge("orchestrator", "discovery_subgraph")
    # g.add_edge("discovery_subgraph", "rag_subgraph")
    g.add_edge("rag_subgraph", "aggregator")
    g.add_edge("aggregator", "output_guardrail")
    g.add_edge("output_guardrail", "tone")
    g.add_edge("tone", END)

    return g.compile(checkpointer=checkpointer)
