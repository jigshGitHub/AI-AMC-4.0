"""Master graph wiring. Subgraphs are compiled and added as nodes."""
from cofiguration.applogging import get_logger

from langgraph.graph import StateGraph, END
from typing import Literal
from state import foodie_agent_state
from master_nodes import (
    input_guardrail_node,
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

def _route_after_input_guard(state: foodie_agent_state,) -> Literal["route_preferences", "route_reject"]:
    status = str(state.get("guardrail_status") or "").strip().lower()
    route = "route_preferences" if status == "allowed" else "route_reject"
    print(f"[ROUTE: after_input_guard] status={status!r} -> {route}", flush=True)
    return route

def _route_after_orchestrator(state: foodie_agent_state,) -> list[str]:
  """Fans out to discovery_subgraph and rag_subgraph in parallel when both are enabled."""
  targets: list[str] = []
  if state.get("use_discovery", True):
    targets.append("discovery_subgraph")
  if state.get("use_rag", True):
    targets.append("rag_subgraph")

  chosen = targets or ["aggregator"]
  print(f"[ROUTE: after_orchestrator] -> {chosen}", flush=True)

  return chosen

def build_master_graph(checkpointer=None):
    g = StateGraph(foodie_agent_state)

    # Master nodes
    g.add_node("input_guardrail", input_guardrail_node)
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
    # Preferences -> Orchestrator -> Parallel Fan-Out
    g.add_edge("preferences", "orchestrator")
    g.add_conditional_edges(
        "orchestrator",
        _route_after_orchestrator,
        [
            "discovery_subgraph",
            "rag_subgraph",
            "aggregator",
        ],
    )
    # Fan-In: Both subgraphs converge into aggregator (LangGraph waits for all active branches)
    g.add_edge("discovery_subgraph", "aggregator")
    g.add_edge("rag_subgraph", "aggregator")

    # Final synthesis, output check & tone polish
    g.add_edge("aggregator", "output_guardrail")
    g.add_edge("output_guardrail", "tone")
    g.add_edge("tone", END)

    return g.compile(checkpointer=checkpointer)
