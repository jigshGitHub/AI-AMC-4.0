"""Streamlit UI for FoodieAgent v2.

Run from the project root:
$env:PYTHONPATH="."
streamlit run MCP_Foodie_agent/app.py
"""
import sys
import sqlite3
from pathlib import Path
import uuid
# Ensure the project root is on sys.path for flat imports (config, llm, state, etc.)
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st
import os
import requests
from dotenv import load_dotenv

from rag.chroma_store import seed_if_empty
from master_graph import build_master_graph
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import HumanMessage
from streamlit_js_eval import get_geolocation
from cofiguration.applogging import get_logger
import reverse_geocoder as rg

load_dotenv()
log = get_logger(__name__)

st.set_page_config(page_title="FoodieAgent v2", page_icon="🍽️", layout="wide")
st.title("🍽️ FoodieAgent v2")
st.caption(
    "Hierarchical multi-agent system  ·  Master graph + 2 compiled subgraphs  ·  "
    "Real MCP protocol (DuckDuckGo over stdio)  ·  Full guardrail stack"
)

def fetch_browser_location() -> str | None:
    """Prompts browser for GPS coordinates (if enabled) and reverse-geocodes to 'City, State'."""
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
            # # Option:1 with Proxy client, tested but not working
            # from core import get_authenticated_clients
            # custom_sync_client, custom_async_client = get_authenticated_clients(
            #     proxy_url= str(os.getenv("PROXY_URL")),
            #     timeout=45.0
            # )
            # resp = custom_sync_client.get(
            #     "https://openstreetmap.org", params={"lat": lat, "lon": lon, "format": "json"}, headers={"User-Agent": "FoodieAgent_v2/1.0"}, timeout=5,
            # )

            # # Option 2: Without proxy, need to test
            # resp = requests.get(
            #     "https://openstreetmap.org",
            #     params={"lat": lat, "lon": lon, "format": "json"},
            #     headers={"User-Agent": "FoodieAgent_v2/1.0"},
            #     timeout=5,
            # )

            # resp.raise_for_status()

            # addr = resp.json().get("address", {})
            # city = (
            #     addr.get("city")
            #     or addr.get("town")
            #     or addr.get("suburb")
            #     or addr.get("county")
            # )
            # state = addr.get("state")
            # postcode = addr.get("postcode")

            # formatted = ", ".join(filter(None, [city, state, postcode]))
            # log.info(f"app.fetch_browser_location.formatted{formatted}")
            # if formatted:
            #     st.session_state["browser_location"] = (
            #         formatted or f"{lat:.4f}, {lon:.4f}"
            #     )

            # # Option 3
            # # mode=1 runs single-threaded in the main process, whereas the default mode=2
            # # spawns Python multiprocessing workers—which can cause spawn loops inside Streamlit on Windows.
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

        except Exception as e:
            log.error(f"app.fetch_browser_location.error:{e}")
            st.session_state["browser_location"] = f"{lat:.4f}, {lon:.4f}"
            log.info(f"app.fetch_browser_location.session_state['browser_location']:{lat:.4f}, {lon:.4f}")

    return st.session_state["browser_location"]

def build_graph_input(graph, user_input: str, config: dict, browser_location: str | None = None) -> dict:
    """Builds the graph input payload, seeding browser_location as default if no user_location is saved yet."""
    payload: dict = {
        "user_query": user_input,
        "messages": [HumanMessage(content=user_input)],
    }

    # Check if this thread already has a saved user_location in SQLite
    try:
        existing_state = graph.get_state(config)
        saved_location = (
            existing_state.values.get("user_location")
            if existing_state and existing_state.values
            else None
        )
        log.info(f"app.build_graph_input.saved_location:{saved_location}")
    except Exception:
        saved_location = None

    if not saved_location and browser_location:
        payload["user_location"] = browser_location

    log.info(f"app.build_graph_input.payload['user_location']:{payload['user_location']}")

    return payload

def _get_code_mtime(folder: Path) -> float:
    """Return the latest modification timestamp of any .py file in the folder."""
    return max(
        (p.stat().st_mtime for p in folder.rglob("*.py")),
        default=0.0,
    )

def get_sql_checkpointer()->SqliteSaver:
    # Set up SQLite checkpointer for cross-turn state persistence
    db_dir = Path("data")
    db_dir.mkdir(parents=True, exist_ok=True)
    db_path = str(db_dir / "foodie_sessions.db")

    # # Option 1: Create the SQLite connection (auto-creates foodie_sessions.db if missing)
    # conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    # # Optional: Enable Write-Ahead Logging (WAL) for better concurrent read/write performance
    # conn.execute("PRAGMA journal_mode=WAL;")

    # Option 1: If you don't need to inspect the .db file after the test finishes, pass ":memory:" to sqlite3.connect.
    # It gives you full multi-turn thread_id persistence during the script run and automatically vanishes when the process exits:
    conn = sqlite3.connect(":memory:", check_same_thread=False)

    # Initialize the checkpointer (auto-creates checkpoints & writes tables on first run)
    checkpointer = SqliteSaver(conn)
    return checkpointer

@st.cache_resource
def _init(_code_mtime: float):
    seed_if_empty()
    checkpointer  = get_sql_checkpointer()
    return build_master_graph(checkpointer)

graph = _init(_get_code_mtime(_PROJECT_ROOT))
detected_location = fetch_browser_location()

if "thread_id" not in st.session_state:
  st.session_state.thread_id = f"foodie_{uuid.uuid4().hex[:8]}"

if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar: Location status & session controls
with st.sidebar:
  st.subheader("📍 Location & Session")
  if detected_location:
    st.success(f"Default Location: **{detected_location}**")
  else:
    st.info("Browser location disabled or awaiting permission.")

  st.caption(f"Session ID: `{st.session_state.thread_id}`")
  if st.button("Reset Conversation"):
    st.session_state.thread_id = f"foodie_{uuid.uuid4().hex[:8]}"
    st.session_state.messages = []
    st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if user_input := st.chat_input("e.g. 'Best biryani in Mumbai under 500'  ·  'Veg South Indian in Bangalore'"):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    graph_input = build_graph_input( graph=graph, user_input=user_input,  config=config,  browser_location=detected_location)
    with st.chat_message("assistant"):
        # with st.status("Running multi-agent pipeline…", expanded=True) as status:
        #     trace_lines = []
        #     for event in graph.stream({"user_query": user_input}):
        #         for node_name, node_state in event.items():
        #             trace_lines.append(
        #                 f"**▸ {node_name}** → `{list(node_state.keys())}`"
        #             )
        #             st.markdown(trace_lines[-1])
        #     status.update(label="✓ Pipeline complete", state="complete")

        # result = graph.invoke({"user_query": user_input})
        result = {}
        with st.status("Running multi-agent pipeline…", expanded=True) as status:
            # for event in graph.stream({"user_query": user_input}):
            for event in graph.stream(graph_input, config=config):
                for node_name, node_state in event.items():
                    result.update(node_state)
                    st.markdown(f"**▸ {node_name}** → `{list(node_state.keys())}`")
            status.update(label="✓ Pipeline complete", state="complete")

        answer = (
            result.get("final_answer")
            or result.get("aggregated_answer")
            or (
                result["messages"][-1].content
                if result.get("messages")
                else "(no answer)"
            )
        )

        st.markdown("### Recommendation")
        st.markdown(answer)

        with st.expander("🧠 Full state (discovery score, RAG score, guardrail results)"):
            st.json({k: v for k, v in result.items() if k != "user_query"})

        st.session_state.messages.append({"role": "assistant", "content": answer})
