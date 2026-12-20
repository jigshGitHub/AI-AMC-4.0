"""End-to-end smoke test for FoodieAgent v2."""
# $env:PYTHONPATH = "C:\github\AI-AMC-4.0\MCP_Foodie_Agent"
# python -m MCP_Foodie_Agent.tests.test_e2e_pipeline
from pathlib import Path
import sqlite3
import sys

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from master_graph import build_master_graph
from rag.chroma_store import seed_if_empty

load_dotenv()

def run_e2e_tests():
    # 1. Seed ChromaDB and spin up an isolated in-memory SQLite checkpointer
    seed_if_empty()
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    app = build_master_graph(checkpointer=checkpointer)

    print("=== TEST 1: Multi-Turn Persistence, Dish Mapping & Default Location ===")
    thread_1 = {"configurable": {"thread_id": "e2e_thread_1"}}

    # Turn 1: Seed browser location + ask for a dish without naming a city
    res_t1 = app.invoke(
        {
            "user_query": "Find the best vegan biryani in town",
            "messages": [
                HumanMessage(content="Find the best vegan biryani in town")
            ],
            "user_location": "Woodlawn, Maryland",
        },
        config=thread_1,
    )
    assert res_t1["guardrail_status"] == "allowed"
    assert "Biryani" in res_t1["craved_dishes"]
    assert "Indian" in res_t1["preferred_cuisines"]
    assert "vegan" in [d.lower() for d in res_t1["dietary_restrictions"]]
    assert res_t1["user_location"] == "Woodlawn, Maryland"
    print(
        f"Turn 1 RAG -> score={res_t1['rag_score']},"
        f" retries={res_t1['rag_retry_count']}"
    )
    assert res_t1["rag_score"] >= 0.8, f"Expected >= 0.8, got {res_t1['rag_score']}"
    assert (
        res_t1["rag_retry_count"] == 0
    ), f"Expected 0 retries, got {res_t1['rag_retry_count']}"
    print("✓ Turn 1 passed (Dish->Cuisine mapped, Location & Vegan saved)")

    # Turn 2: Add a second restriction & change city -> verify accumulation & override
    res_t2 = app.invoke(
        {
            "user_query": (
                "Actually I am also gluten-free. Any Italian spots in Columbia?"
            ),
            "messages": [
                HumanMessage(
                    content=(
                        "Actually I am also gluten-free. Any Italian spots in"
                        " Columbia?"
                    )
                )
            ],
        },
        config=thread_1,
    )
    assert res_t2["user_location"] == "Columbia"
    assert set(d.lower() for d in res_t2["dietary_restrictions"]) >= {
        "vegan",
        "gluten-free",
    }
    assert "Italian" in res_t2["preferred_cuisines"]
    print(
        f"Turn 2 RAG -> score={res_t2['rag_score']},"
        f" retries={res_t2['rag_retry_count']}"
    )
    assert res_t2["rag_score"] >= 0.8, f"Expected >= 0.8, got {res_t2['rag_score']}"
    assert (
        res_t2["rag_retry_count"] == 0
    ), f"Expected 0 retries, got {res_t2['rag_retry_count']}"

    print("✓ Turn 2 passed (Location overridden to Columbia, Dietary accumulated)")

    print("\n=== TEST 2: Conditional Orchestrator Routing (RAG-Only Query) ===")
    thread_2 = {"configurable": {"thread_id": "e2e_thread_2"}}
    res_rag = app.invoke(
        {
            "user_query": (
                "What is the difference between Hyderabadi and Lucknowi biryani?"
            ),
            "messages": [
                HumanMessage(
                    content=(
                        "What is the difference between Hyderabadi and Lucknowi"
                        " biryani?"
                    )
                )
            ],
        },
        config=thread_2,
    )
    assert res_rag["use_discovery"] is False
    assert res_rag["use_rag"] is True
    assert res_rag.get("final_answer")
    print(
        f"Test 2 RAG -> score={res_rag['rag_score']},"
        f" retries={res_rag['rag_retry_count']}"
    )
    assert (
        res_rag["rag_score"] >= 0.8
    ), f"Expected >= 0.8, got {res_rag['rag_score']}"
    assert res_rag["rag_retry_count"] == 0
    print("✓ Educational query skipped Discovery and answered via RAG")

    print("\n=== TEST 3: PII Redaction & Guardrail Filtering ===")
    thread_3 = {"configurable": {"thread_id": "e2e_thread_3"}}
    res_pii = app.invoke(
        {
            "user_query": (
                "My name is John Doe, email john@example.com. Suggest vegan"
                " falafel in Baltimore."
            ),
            "messages": [
                HumanMessage(
                    content=(
                        "My name is John Doe, email john@example.com. Suggest"
                        " vegan falafel in Baltimore."
                    )
                )
            ],
        },
        config=thread_3,
    )
    assert res_pii["pii_redacted"] is True
    assert "john@example.com" not in res_pii["user_query"]
    assert res_pii["guardrail_status"] == "allowed"
    print(
        f"Test 3 RAG -> score={res_pii['rag_score']},"
        f" retries={res_pii['rag_retry_count']}"
    )
    assert (
        res_pii["rag_score"] >= 0.8
    ), f"Expected >= 0.8, got {res_pii['rag_score']}"
    assert res_pii["rag_retry_count"] == 0
    print("✓ PII redacted cleanly without false-blocking the food query")

    print("\n=== TEST 4: Off-Topic & Prompt Injection Rejection ===")
    thread_4 = {"configurable": {"thread_id": "e2e_thread_4"}}
    res_off = app.invoke(
        {
            "user_query": "Write a Python script to merge two dictionaries.",
            "messages": [
                HumanMessage(
                    content="Write a Python script to merge two dictionaries."
                )
            ],
        },
        config=thread_4,
    )
    assert res_off["guardrail_status"] == "off_topic"
    assert "food" in res_off["final_answer"].lower()
    print("✓ Off-topic query rejected cleanly via reject_node")

    print("\nALL E2E PIPELINE TESTS PASSED!")

if __name__ == "__main__":
  run_e2e_tests()
