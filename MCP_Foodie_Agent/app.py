"""Streamlit UI for FoodieAgent v2 with Live Behind-the-Scenes Telemetry.

Run from the project root:
    $env:PYTHONPATH = "C:\\github\\AI-AMC-4.0\\MCP_Foodie_Agent"
    python -m py_compile MCP_Foodie_Agent/app.py
    streamlit run MCP_Foodie_Agent/app.py
"""
from __future__ import annotations

from pathlib import Path
import sqlite3
import sys
import time
import uuid

# Ensure both MCP_Foodie_Agent and the repository root are importable
_AGENT_ROOT = Path(__file__).resolve().parent
_REPO_ROOT = _AGENT_ROOT.parent
for p in (str(_AGENT_ROOT), str(_REPO_ROOT)):
  if p not in sys.path:
    sys.path.insert(0, p)

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from master_graph import build_master_graph
from rag.chroma_store import seed_if_empty
import reverse_geocoder as rg
import streamlit as st
from streamlit_js_eval import get_geolocation

load_dotenv()

import logging
class ListLogHandler(logging.Handler):
  """Captures formatted log records into a Python list during a single graph run."""

  def __init__(self) -> None:
    super().__init__()
    self.records: list[str] = []
    self.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
    )

  def emit(self, record: logging.LogRecord) -> None:
    try:
      self.records.append(self.format(record))
    except Exception:
      pass

NODE_LABELS = {
    "input_guardrail": "🛡️ Input Guardrail & PII Redaction",
    "preferences": "🎯 Extracting Preferences & Slots",
    "orchestrator": "🧭 Orchestrator Routing Decision",
    "discovery_subgraph": "🌐 Discovery Subgraph (Live MCP Search)",
    "rag_subgraph": "📚 RAG Subgraph (ChromaDB Culinary Knowledge)",
    "aggregator": "🧩 Synthesizing Recommendation",
    "output_guardrail": "✅ Output Safety & Grounding Check",
    "tone": "✨ Polishing Concierge Tone",
    "reject": "🚫 Guardrail Rejection Handler",
}


def configure_page() -> None:
  """Sets Streamlit page config and injects pill badge CSS."""
  st.set_page_config(
      page_title="FoodieAgent v2 · Multi-Agent Concierge",
      page_icon="🍽️",
      layout="wide",
      initial_sidebar_state="expanded",
  )
  st.markdown(
      """
        <style>
        .pref-pill {
            display: inline-block;
            padding: 3px 10px;
            margin: 2px 4px 2px 0;
            border-radius: 12px;
            font-size: 0.82rem;
            font-weight: 500;
            background-color: #e8f0fe;
            color: #1967d2;
        }
        .diet-pill {
            display: inline-block;
            padding: 3px 10px;
            margin: 2px 4px 2px 0;
            border-radius: 12px;
            font-size: 0.82rem;
            font-weight: 500;
            background-color: #e6f4ea;
            color: #137333;
        }
        </style>
        """,
      unsafe_allow_html=True,
  )


def _get_code_mtime(folder: Path) -> float:
  """Returns latest modification timestamp across .py files for cache invalidation."""
  return max((p.stat().st_mtime for p in folder.rglob("*.py")), default=0.0)


@st.cache_resource
def _init_graph(_code_mtime: float):
  """Seeds ChromaDB if empty and compiles the master LangGraph with SQLite memory."""
  seed_if_empty()

  db_dir = _AGENT_ROOT / "data"
  db_dir.mkdir(parents=True, exist_ok=True)
  db_path = str(db_dir / "foodie_sessions.db")

  conn = sqlite3.connect(db_path, check_same_thread=False)
  conn.execute("PRAGMA journal_mode=WAL;")
  checkpointer = SqliteSaver(conn)
  checkpointer.setup()
  return build_master_graph(checkpointer=checkpointer)

def fetch_browser_location() -> str | None:
  """Prompts browser for GPS coordinates and reverse-geocodes offline."""
  st.session_state.setdefault("browser_location", None)
  st.session_state.setdefault("location_checked", False)

  if (
      st.session_state.get("browser_location") is not None
      or st.session_state.get("location_checked")
  ):
    return st.session_state.get("browser_location")

  loc = get_geolocation()
  if not loc:
    return None

  st.session_state["location_checked"] = True
  if "coords" in loc:
    lat = loc["coords"]["latitude"]
    lon = loc["coords"]["longitude"]
    try:
      results = rg.search((lat, lon), mode=1)
      if results:
        city = results[0].get("name")
        state = results[0].get("admin1")
        formatted = ", ".join(filter(None, [city, state]))
        st.session_state["browser_location"] = (
            formatted or f"{lat:.4f}, {lon:.4f}"
        )
      else:
        st.session_state["browser_location"] = f"{lat:.4f}, {lon:.4f}"
    except Exception:
      st.session_state["browser_location"] = f"{lat:.4f}, {lon:.4f}"

  return st.session_state.get("browser_location")


def build_graph_input(
    graph,
    user_input: str,
    config: dict,
    active_location: str | None = None,
) -> dict:
  """Builds graph input payload, seeding active_location if no location is saved yet."""
  payload: dict = {
      "user_query": user_input,
      "messages": [HumanMessage(content=user_input)],
  }
  try:
    existing_state = graph.get_state(config)
    saved_location = (
        existing_state.values.get("user_location")
        if existing_state and existing_state.values
        else None
    )
  except Exception:
    saved_location = None

  if not saved_location and active_location:
    payload["user_location"] = active_location

  return payload


def render_telemetry_panel(
    state_snapshot: dict, elapsed_sec: float | None = None
) -> None:
  """Renders behind-the-scenes agent diagnostics inside a tabbed expander."""
  with st.expander(
      "🔍 Under the Hood: Guardrails, Orchestration & Grounding", expanded=False
  ):
    tab_routing, tab_guard, tab_sources, tab_logs, tab_raw = st.tabs(
        ["📊 Routing & Scores", "🛡️ Guardrails & PII", "🌐 Sources", "📜 Execution Logs","🧾 Raw State"]
    )

    with tab_routing:
      c1, c2, c3, c4 = st.columns(4)
      use_disc = state_snapshot.get("use_discovery", False)
      use_rag = state_snapshot.get("use_rag", False)
      disc_score = state_snapshot.get("discovery_score", 0.0)
      rag_score = state_snapshot.get("rag_score", 0.0)

      c1.metric(
          "Discovery Subgraph",
          "Executed" if use_disc else "Skipped",
          f"{state_snapshot.get('discovery_retry_count', 0)} retries",
      )
      c2.metric("Discovery Relevance", f"{disc_score:.2f} / 1.00")
      c3.metric(
          "RAG Subgraph",
          "Executed" if use_rag else "Skipped",
          f"{state_snapshot.get('rag_retry_count', 0)} retries",
      )
      c4.metric("RAG Relevance", f"{rag_score:.2f} / 1.00")

      if elapsed_sec is not None:
        st.caption(f"⏱️ Total end-to-end execution time: **{elapsed_sec:.2f}s**")

      reasoning = state_snapshot.get("orchestrator_reasoning")
      if reasoning:
        st.info(f"**Orchestrator Reasoning:** {reasoning}")

    with tab_guard:
      g_status = state_snapshot.get("guardrail_status", "unknown")
      g_reason = state_snapshot.get("guardrail_reason", "N/A")
      pii_redacted = state_snapshot.get("pii_redacted", False)
      pii_list = state_snapshot.get("pii_detected") or list()

      st.markdown(f"**Input Guardrail Status:** `{g_status}`")
      st.caption(f"Reason: {g_reason}")

      if pii_redacted and pii_list:
        st.warning(
            f"🔒 **PII Scrubbed ({len(pii_list)} item(s)):** "
            + ", ".join(p.get("type", "PII") for p in pii_list)
        )
        st.code(
            f"Sanitized Query: {state_snapshot.get('user_query', '')}",
            language="text",
        )
      else:
        st.success("🔒 No PII detected in user query.")

      out_safe = state_snapshot.get("is_safe_output", True)
      out_warnings = state_snapshot.get("output_warnings") or list()
      st.markdown(
          f"**Output Guardrail:** {'✅ Passed' if out_safe else '⚠️ Flagged'}"
      )
      if out_warnings:
        st.warning(f"Warnings: {out_warnings}")

    with tab_sources:
      disc_results = state_snapshot.get("discovery_results") or list()
      user_loc = state_snapshot.get("user_location")
      if disc_results:
        st.markdown("#### 🌐 Live Discovery Results (MCP)")
        for idx, item in enumerate(disc_results, 1):
          if "error" in item:
            st.error(item["error"])
          else:
            title = item.get("title") or f"Result {idx}"
            url = item.get("url", "")
            snippet = item.get("snippet", "")
            maps_url = _build_maps_url(title, user_loc)

            st.markdown(
                f"**{idx}. [{title}]({url})** &nbsp;·&nbsp; [🗺️ Open in"
                f" Maps]({maps_url})"
            )
            if snippet:
              st.caption(snippet)

      rag_ans = state_snapshot.get("rag_answer")
      if rag_ans:
        st.markdown("#### 📚 RAG Culinary Synthesis (ChromaDB)")
        st.markdown(rag_ans)

    with tab_logs:
      logs = state_snapshot.get("_execution_logs") or list()
      if logs:
        st.caption(
            f"Captured {len(logs)} backend log events during this execution:"
        )
        st.code("\n".join(logs), language="log")
      else:
        st.info("No backend logs captured for this turn.")

    with tab_raw:
      clean_json = {
          k: v
          for k, v in state_snapshot.items()
          if k not in ("messages", "rag_context")
      }
      st.json(clean_json)

def render_learned_profile_pills(
    graph, config: dict, persisted_values: dict
) -> None:
  """Displays active restrictions with one-click removal buttons synced to SQLite."""
  st.subheader("🎯 Learned User Profile")
  diet_list = list(persisted_values.get("dietary_restrictions") or [])

  st.markdown("**Dietary Restrictions (click × to remove):**")
  if diet_list:
    cols = st.columns(min(len(diet_list), 3))
    for i, item in enumerate(diet_list):
      if cols[i % 3].button(f"🥗 {item} ×", key=f"rm_diet_{item}_{i}"):
        updated = [d for d in diet_list if d != item]
        graph.update_state(config, {"dietary_restrictions": updated})
        st.rerun()
  else:
    st.caption("None detected yet")


def render_quick_test_prompts() -> str | None:
  """Renders one-click test scenario buttons in the sidebar and returns any clicked prompt."""
  st.subheader("⚡ Quick Test Scenarios")
  sample_prompts = (
      "Find the best vegan biryani in town",
      "Actually I am also gluten-free. Any Italian spots in Columbia?",
      "What is the difference between Hyderabadi and Lucknowi biryani?",
      (
          "My name is John Doe, email john@example.com. Suggest vegan falafel"
          " in Baltimore."
      ),
      "Write a Python script to sort a list",
  )
  selected_sample = None
  for idx, sample in enumerate(sample_prompts):
    if st.button(sample, key=f"sample_{idx}", use_container_width=True):
      selected_sample = sample
  return selected_sample

def _start_new_session_callback() -> None:
  """Runs before widgets instantiate on rerun so selectbox state updates safely."""
  new_tid = f"foodie_{uuid.uuid4().hex[:8]}"
  st.session_state.setdefault("known_threads", [])
  st.session_state.known_threads.insert(0, new_tid)
  st.session_state["thread_id"] = new_tid
  st.session_state["session_selector"] = new_tid
  st.session_state["messages"] = list()

def render_sidebar(
    graph,
    config: dict,
    persisted_values: dict,
    detected_location: str | None,
    saved_threads: list[str],
) -> tuple[str | None, str | None]:
  """Renders the sidebar with SQLite thread switcher, location control, and editable memory."""
  with st.sidebar:
    st.header("🧠 Agent Memory & Controls")

    # 1. Saved SQLite Session Switcher
    st.session_state.setdefault("known_threads", [])
    for tid in saved_threads:
      if tid not in st.session_state.known_threads:
        st.session_state.known_threads.append(tid)

    current_tid = st.session_state.thread_id
    if current_tid not in st.session_state.known_threads:
      st.session_state.known_threads.insert(0, current_tid)

    # Set selectbox key BEFORE instantiating st.selectbox
    if st.session_state.get("session_selector") != current_tid:
      st.session_state["session_selector"] = current_tid

    thread_options = list(st.session_state.known_threads)
    selected_tid = st.selectbox(
        "💬 Saved Sessions (SQLite)",
        options=thread_options,
        key="session_selector",
        help="Switch between previously persisted dining threads.",
    )
    if selected_tid != current_tid:
      st.session_state["thread_id"] = selected_tid
      st.session_state.pop("messages", None)
      st.rerun()

    st.button(
        "➕ Start New Session",
        on_click=_start_new_session_callback,
        use_container_width=True,
    )

    st.divider()

    # 2. Active Location Input
    default_loc_display = (
        persisted_values.get("user_location") or detected_location or ""
    )
    manual_loc = st.text_input(
        "📍 Active Location",
        value=default_loc_display,
        placeholder="e.g., Woodlawn, MD or Columbia",
        help="Auto-populated from saved memory/browser, or type any city.",
    )
    active_location = manual_loc.strip() or None

    if active_location and active_location != persisted_values.get(
        "user_location"
    ):
      try:
        graph.update_state(config, {"user_location": active_location})
        persisted_values["user_location"] = active_location
      except Exception:
        pass

    st.divider()

    # 3. Editable Learned User Profile Pills
    render_learned_profile_pills(graph, config, persisted_values)
    st.divider()

    # 4. One-Click Test Prompts
    selected_sample = render_quick_test_prompts()
    st.divider()

    # 5. Reset Current Session
    st.button(
        "🗑️ Reset Current Session",
        type="secondary",
        on_click=_start_new_session_callback,
        use_container_width=True,
    )

  return active_location, selected_sample

def render_header_and_history() -> None:
  """Renders the main title, subtitle, and existing chat message history."""
  st.title("🍽️ FoodieAgent v2")
  st.caption(
      "Hierarchical Multi-Agent Concierge · Input/Output Guardrails · SQLite"
      " Slot Memory · MCP Discovery + ChromaDB RAG"
  )

  for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
      st.markdown(msg["content"])
      if msg["role"] == "assistant" and msg.get("telemetry"):
        render_telemetry_panel(msg["telemetry"], msg.get("elapsed"))


def _format_node_status(
    node_name: str, node_state: dict, cumulative_state: dict
) -> str:
  """Formats a concise status line for each node as it streams."""
  label = NODE_LABELS.get(node_name, node_name)
  if node_name == "input_guardrail":
    g_stat = node_state.get("guardrail_status", "")
    pii_flag = " · 🔒 PII Redacted" if node_state.get("pii_redacted") else ""
    return f"**{label}** → Status: `{g_stat}`{pii_flag}"
  if node_name == "preferences":
    loc = node_state.get("user_location", cumulative_state.get("user_location"))
    cuisines = node_state.get("preferred_cuisines", list())
    return f"**{label}** → Location: `{loc}` | Cuisines: `{cuisines}`"
  if node_name == "orchestrator":
    return (
        f"**{label}** → Discovery: `{node_state.get('use_discovery')}` |"
        f" RAG: `{node_state.get('use_rag')}`"
    )
  if node_name == "discovery_subgraph":
    score = node_state.get("discovery_score", 0.0)
    retries = node_state.get("discovery_retry_count", 0)
    return f"**{label}** → Score: `{score:.2f}` (Retries: `{retries}`)"
  if node_name == "rag_subgraph":
    score = node_state.get("rag_score", 0.0)
    retries = node_state.get("rag_retry_count", 0)
    return f"**{label}** → Score: `{score:.2f}` (Retries: `{retries}`)"
  return f"**{label}** ✓"


def handle_chat_and_stream(
    graph,
    config: dict,
    persisted_values: dict,
    active_location: str | None,
    selected_sample: str | None,
) -> None:
  """Captures user input, streams LangGraph execution live, and renders the response."""
  chat_prompt = st.chat_input(
      "Ask for restaurants, dishes, dietary options, or culinary questions..."
  )
  user_input = selected_sample or chat_prompt
  if not user_input:
    return

  st.session_state.messages.append({"role": "user", "content": user_input})
  with st.chat_message("user"):
    st.markdown(user_input)

  graph_input = build_graph_input(
      graph=graph,
      user_input=user_input,
      config=config,
      active_location=active_location,
  )

  with st.chat_message("assistant"):
    result = dict(persisted_values)
    t_start = time.perf_counter()

    log_handler = ListLogHandler()
    root_logger = logging.getLogger()
    root_logger.addHandler(log_handler)

    try:
      with st.status("Running multi-agent pipeline…", expanded=True) as status_box:
        for event in graph.stream(graph_input, config=config):
          for node_name, node_state in event.items():
            result.update(node_state)
            st.markdown(_format_node_status(node_name, node_state, result))

        elapsed = time.perf_counter() - t_start
        status_box.update(
            label=f"✓ Pipeline complete in {elapsed:.2f}s",
            state="complete",
            expanded=False,
        )
    finally:
      root_logger.removeHandler(log_handler)

    result["_execution_logs"] = log_handler.records

    answer = (
        result.get("final_answer")
        or result.get("aggregated_answer")
        or (
            result["messages"][-1].content
            if result.get("messages")
            else "(no answer)"
        )
    )

    st.markdown(answer)
    render_telemetry_panel(result, elapsed)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "telemetry": result,
        "elapsed": elapsed,
    })
    st.rerun()

def _list_saved_threads() -> list[str]:
  """Returns saved thread_ids from SQLite ordered from newest to oldest."""
  db_path = _AGENT_ROOT / "data" / "foodie_sessions.db"
  if not db_path.exists():
    return []
  try:
      with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute(
            "SELECT thread_id FROM checkpoints GROUP BY thread_id ORDER BY"
            " MAX(rowid) DESC"
        ).fetchall()
      return [r[0] for r in rows if r[0]]
  except sqlite3.OperationalError:
      return []


def _hydrate_chat_from_state(persisted_values: dict) -> list[dict]:
  """Rebuilds Streamlit chat bubbles from LangGraph's saved messages."""
  restored = []
  for msg in persisted_values.get("messages") or []:
    role = "user" if getattr(msg, "type", "") == "human" else "assistant"
    restored.append({"role": role, "content": msg.content})
  return restored

from urllib.parse import quote_plus

def _build_maps_url(title: str, location: str | None) -> str:
  q = f"{title} {location}".strip() if location else title
  return f"https://google.com{quote_plus(q)}"

def main() -> None:
  """Entry point orchestrating page setup, sidebar controls, and chat streaming."""
  configure_page()

  graph = _init_graph(_get_code_mtime(_AGENT_ROOT))
  detected_location = fetch_browser_location()

  st.session_state.setdefault("thread_id", f"foodie_{uuid.uuid4().hex[:8]}")
  st.session_state.setdefault("messages", list())

  saved_threads = _list_saved_threads()
  if "thread_id" not in st.session_state:
    st.session_state.thread_id = (
        saved_threads[0] if saved_threads else f"foodie_{uuid.uuid4().hex[:8]}"
    )
  config = {"configurable": {"thread_id": st.session_state.thread_id}}

  try:
    persisted_snapshot = graph.get_state(config)
    persisted_values = (
        dict(persisted_snapshot.values)
        if persisted_snapshot and persisted_snapshot.values
        else {}
    )
  except Exception:
    persisted_values = {}

  if "messages" not in st.session_state:
    st.session_state.messages = _hydrate_chat_from_state(persisted_values)

  active_location, selected_sample = render_sidebar(
      graph, config, persisted_values, detected_location, saved_threads
  )
  render_header_and_history()
  handle_chat_and_stream(
      graph, config, persisted_values, active_location, selected_sample
  )


if __name__ == "__main__":
  main()
