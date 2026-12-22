"""Discovery subgraph: agentic guardrail → MCP tool exec → search eval (with retry)."""
from __future__ import annotations

from datetime import datetime
from typing import Literal
from cofiguration.applogging import get_logger
from cofiguration.langchain_framework import get_llm
from config import MAX_RETRIES_PER_SUBGRAPH, SEARCH_EVAL_THRESHOLD
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph
from mcp_clients.duckduckgo_client import search as mcp_search
from state import foodie_agent_state
from MCP_Foodie_Agent.guardrails.models.orchestrator_plan import discovery_relevance_score, discovery_output

logger = get_logger(__name__)

DISCOVERY_EVAL_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You evaluate how relevant web search results are to a user's dining"
        " request. Score from 0.0 to 1.0 based on whether the results match"
        " the requested location, cuisine/dish, and dietary constraints.",
    ),
    (
        "human",
        "User Query: {user_query}\n"
        "Target Criteria: Location={location}, Dishes={dishes},"
        " Cuisines={cuisines}, Dietary={dietary}\n\n"
        "Search Results:\n{results}",
    ),
])

def mcp_tool_execution_node(state: foodie_agent_state) -> dict:
    """Builds a clean search query from extracted preferences and invokes DuckDuckGo MCP."""
    cuisines = " ".join(state.get("preferred_cuisines") or [])
    dishes = " ".join(state.get("craved_dishes") or [])
    dietary = " ".join(state.get("dietary_restrictions") or [])
    location = state.get("user_location") or ""
    retry = state.get("discovery_retry_count", 0)
    current_year = datetime.now().year

    # Prioritize specific dish + dietary + cuisine; broaden on retry by dropping year/strict terms
    subject = " ".join(filter(None, [dietary, dishes or cuisines])) or "restaurants"
    if retry == 0:
        query = f"best {subject} {location} reviews {current_year}".strip()
    else:
        # Broaden query on retry (drop specific dish/year, search broader cuisine + location)
        broad_subject = " ".join(filter(None, [dietary, cuisines or dishes])) or "food"
        query = f"top {broad_subject} restaurants {location}".strip()

    try:
        logger.info(f"mcp_tool_execution_node (attempt {retry + 1}) query: {query}")
        results = mcp_search(query, max_results=5, location=location or None, cuisine_or_dish=(dishes or cuisines) or None,)
    except Exception as e:
        logger.error(f"MCP search failed: {e}")
        results = [{"error": f"MCP call failed: {e}"}]

    return {"discovery_results": results}

def search_evaluation_node(state: foodie_agent_state) -> dict:
    """Evaluates search relevance using Pydantic structured output."""
    results = state.get("discovery_results", [])
    if not results or (len(results) == 1 and "error" in results[0]):
        return {"discovery_score": 0.0}

    chain = DISCOVERY_EVAL_PROMPT | get_llm().with_structured_output(
        discovery_relevance_score
    )
    try:
        eval_res: discovery_relevance_score = chain.invoke({
            "user_query": state.get("user_query", ""),
            "location": state.get("user_location") or "Any",
            "dishes": ", ".join(state.get("craved_dishes") or []) or "Any",
            "cuisines": ", ".join(state.get("preferred_cuisines") or []) or "Any",
            "dietary": ", ".join(state.get("dietary_restrictions") or []) or "None",
            "results": str(results)[:2500],
        })
        logger.info(
            f"discovery_eval score={eval_res.score} | reason={eval_res.reason}"
        )
        return {"discovery_score": eval_res.score}
    except Exception as e:
        logger.warning(f"discovery_eval fallback due to error: {e}")
    return {"discovery_score": 0.5}

def _route_after_eval(state: foodie_agent_state,) -> Literal["retry_prep", END]:
    score = state.get("discovery_score", 0.0)
    retries = state.get("discovery_retry_count", 0)
    if score < SEARCH_EVAL_THRESHOLD and retries < MAX_RETRIES_PER_SUBGRAPH:
        return "retry_prep"
    return END

def retry_prep_node(state: foodie_agent_state) -> dict:
    return {
        "discovery_retry_count": state.get("discovery_retry_count", 0) + 1,
        "discovery_results": [],
    }

def build_discovery_subgraph():
    sg = StateGraph(foodie_agent_state, output_schema=discovery_output)
    sg.add_node("mcp_tool_execution", mcp_tool_execution_node)
    sg.add_node("search_evaluation", search_evaluation_node)
    sg.add_node("retry_prep", retry_prep_node)

    sg.set_entry_point("mcp_tool_execution")
    sg.add_edge("mcp_tool_execution", "search_evaluation")
    sg.add_conditional_edges(
        "search_evaluation",
        _route_after_eval,
        {"retry_prep": "retry_prep", END: END},
    )
    sg.add_edge("retry_prep", "mcp_tool_execution")

    return sg.compile()

