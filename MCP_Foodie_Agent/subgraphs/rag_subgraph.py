"""RAG subgraph: agentic guardrail → retrieval → search eval → answer eval."""
from __future__ import annotations

from typing import Literal
from cofiguration.applogging import get_logger
from cofiguration.langchain_framework import get_llm
from config import MAX_RETRIES_PER_SUBGRAPH, RAG_TOP_K, SEARCH_EVAL_THRESHOLD
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field
from rag.chroma_store import retrieve
from state import foodie_agent_state
from MCP_Foodie_Agent.guardrails.models.orchestrator_plan import rag_relevance_score,rag_output

logger = get_logger(__name__)


RAG_EVAL_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Score the relevance (0.0 to 1.0) of the retrieved knowledge-base"
        " chunks to the culinary, ingredient, or dietary aspects of the"
        " user's request. Note: This knowledge base provides culinary and"
        " dietary facts—do NOT penalize chunks for omitting specific"
        " restaurant names or addresses.",
    ),
    (
        "human",
        "User Query: {user_query}\n\nRetrieved Chunks:\n{chunks}",
    ),
])

RAG_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Using ONLY the provided context, write 2-3 concise sentences covering"
        " the cuisine, dish, and dietary details relevant to the user's"
        " request. If the context does not contain relevant details, state"
        " that explicitly.",
    ),
    (
        "human",
        "Context:\n{context}\n\nUser Question: {user_query}\n\nAnswer:",
    ),
])

def retrieval_node(state: foodie_agent_state) -> dict:
  """Retrieves ChromaDB chunks using extracted preferences, broadening query on retries."""
  retry = state.get("rag_retry_count", 0)
  cuisines = " ".join(state.get("preferred_cuisines") or [])
  dishes = " ".join(state.get("craved_dishes") or [])
  dietary = " ".join(state.get("dietary_restrictions") or [])

  if retry == 0:
    # Attempt 1: Specific combination of dish, cuisine, and dietary needs
    query = (
        " ".join(filter(None, [dishes, cuisines, dietary])).strip()
        or state.get("user_query", "")
    )
  else:
    # Attempt 2+: Broaden to the raw user query or broader cuisine category so ChromaDB returns different hits
    query = state.get("user_query", "") or cuisines or "cuisine dietary guide"

  logger.info(f"rag_subgraph.retrieval_node (attempt {retry + 1}) query: {query}")
  chunks = retrieve(query, k=RAG_TOP_K + retry)  # Fetch slightly wider k on retry
  return {"rag_context": "\n\n---\n\n".join(chunks)}

def search_evaluation_node(state: foodie_agent_state) -> dict:
  ctx = state.get("rag_context", "")
  if not ctx:
    return {"rag_score": 0.0}

  chain = RAG_EVAL_PROMPT | get_llm().with_structured_output(rag_relevance_score)
  try:
    eval_res: rag_relevance_score = chain.invoke({
        "user_query": state.get("user_query", ""),
        "chunks": ctx[:2500],
    })
    logger.info(
        f"rag_eval score={eval_res.score} | reason={eval_res.reason}"
    )
    return {"rag_score": eval_res.score}
  except Exception as e:
    logger.warning(f"rag_eval fallback due to error: {e}")
    return {"rag_score": 0.5}

def answer_evaluation_node(state: foodie_agent_state) -> dict:
  ctx = state.get("rag_context", "")
  if not ctx:
    return {"rag_answer": "(no relevant cuisine info found)"}

  chain = RAG_ANSWER_PROMPT | get_llm()
  resp = chain.invoke({
      "context": ctx,
      "user_query": state.get("user_query", ""),
  })
  return {"rag_answer": resp.content.strip()}

def _route_after_search_eval(
    state: foodie_agent_state,
) -> Literal["retry_prep", "answer_evaluation"]:
  score = state.get("rag_score", 0.0)
  retries = state.get("rag_retry_count", 0)
  if score < SEARCH_EVAL_THRESHOLD and retries < MAX_RETRIES_PER_SUBGRAPH:
    return "retry_prep"
  return "answer_evaluation"

def retry_prep_node(state: foodie_agent_state) -> dict:
  return {
      "rag_retry_count": state.get("rag_retry_count", 0) + 1,
      "rag_context": "",
  }

def build_rag_subgraph():
  sg = StateGraph(foodie_agent_state, output_schema=rag_output)
  sg.add_node("retrieval", retrieval_node)
  sg.add_node("search_evaluation", search_evaluation_node)
  sg.add_node("answer_evaluation", answer_evaluation_node)
  sg.add_node("retry_prep", retry_prep_node)

  sg.set_entry_point("retrieval")
  sg.add_edge("retrieval", "search_evaluation")
  sg.add_conditional_edges(
      "search_evaluation",
      _route_after_search_eval,
      {"retry_prep": "retry_prep", "answer_evaluation": "answer_evaluation"},
  )
  sg.add_edge("retry_prep", "retrieval")
  sg.add_edge("answer_evaluation", END)

  return sg.compile()

# import json
# from langgraph.graph import StateGraph, END

# from state import MasterState
# from guardrails.agentic_guard import check_for_rag
# from rag.chroma_store import retrieve
# from llm import llm
# from cofiguration.langchain_framework import get_llm
# from config import (
#     SEARCH_EVAL_THRESHOLD,
#     MAX_RETRIES_PER_SUBGRAPH,
#     RAG_TOP_K,
# )


# def agentic_guardrail_node(state: MasterState) -> dict:
#     sq = state.get("structured_query", {})
#     is_safe, reason = check_for_rag(sq)
#     if not is_safe:
#         return {
#             "rag_context": "",
#             "rag_score": 0.0,
#             "rag_answer": f"(rag blocked: {reason})",
#         }
#     # Guardrail passed — return a no-op update (LangGraph requires at least one key)
#     return {"rag_retry_count": state.get("rag_retry_count", 0)}


# def retrieval_node(state: MasterState) -> dict:
#     if state.get("rag_answer", "").startswith("(rag blocked"):
#         return {"rag_context": ""}  # blocked — propagate empty context forward
#     sq = state.get("structured_query", {})
#     cuisine = sq.get("cuisine") or ""
#     dietary = sq.get("dietary") or ""
#     query = f"{cuisine} {dietary}".strip() or state.get("user_query", "")
#     chunks = retrieve(query, k=RAG_TOP_K)
#     return {"rag_context": "\n\n---\n\n".join(chunks)}


# def search_evaluation_node(state: MasterState) -> dict:
#     ctx = state.get("rag_context", "")
#     if not ctx:
#         return {"rag_score": 0.0}
#     prompt = f"""Score the relevance (0.0 to 1.0) of these retrieved knowledge-base
# chunks to the user's restaurant intent.

# User query: {state.get("user_query", "")}
# Chunks (first 2000 chars): {ctx[:2000]}

# JSON only: {{"score": 0.0-1.0, "reason": "..."}}"""
#     resp = get_llm().invoke(prompt).content.strip()
#     resp = resp.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
#     try:
#         data = json.loads(resp)
#         return {"rag_score": float(data.get("score", 0.5))}
#     except Exception:
#         return {"rag_score": 0.5}


# def answer_evaluation_node(state: MasterState) -> dict:
#     ctx = state.get("rag_context", "")
#     if not ctx:
#         return {"rag_answer": "(no relevant cuisine info found)"}
#     prompt = f"""Using ONLY the context below, write 2-3 sentences covering the
# cuisine and dietary aspects relevant to the user's question.
# If the context is insufficient, say so explicitly.

# Context:
# {ctx}

# User question: {state.get("user_query", "")}

# Answer:"""
#     return {"rag_answer": get_llm().invoke(prompt).content.strip()}


# def _route_after_search_eval(state: MasterState) -> str:
#     score = state.get("rag_score", 0.0)
#     retries = state.get("rag_retry_count", 0)
#     if score < SEARCH_EVAL_THRESHOLD and retries < MAX_RETRIES_PER_SUBGRAPH:
#         return "retry"
#     return "answer_eval"


# def retry_prep_node(state: MasterState) -> dict:
#     return {
#         "rag_retry_count": state.get("rag_retry_count", 0) + 1,
#         "rag_context": "",
#     }


# def build_rag_subgraph():
#     sg = StateGraph(MasterState)
#     sg.add_node("agentic_guardrail", agentic_guardrail_node)
#     sg.add_node("retrieval", retrieval_node)
#     sg.add_node("search_evaluation", search_evaluation_node)
#     sg.add_node("answer_evaluation", answer_evaluation_node)
#     sg.add_node("retry_prep", retry_prep_node)

#     sg.set_entry_point("agentic_guardrail")
#     sg.add_edge("agentic_guardrail", "retrieval")
#     sg.add_edge("retrieval", "search_evaluation")
#     sg.add_conditional_edges(
#         "search_evaluation",
#         _route_after_search_eval,
#         {"retry": "retry_prep", "answer_eval": "answer_evaluation"},
#     )
#     sg.add_edge("retry_prep", "retrieval")
#     sg.add_edge("answer_evaluation", END)

#     return sg.compile()
