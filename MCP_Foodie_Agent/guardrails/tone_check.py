"""Tone-of-voice enforcement — final node before output."""
from __future__ import annotations

from cofiguration.applogging import get_logger
from cofiguration.langchain_framework import get_llm
from langchain_core.prompts import ChatPromptTemplate

logger = get_logger(__name__)

TONE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a final tone-polishing editor for a friendly, warm, and professional dining concierge.
        Rewrite the text inside <draft_answer> to sound welcoming, appetizing, and helpful.

        <strict_rules>
        1. Keep ALL factual details identical (restaurant names, neighborhoods, hours, prices, ratings, and dietary notes).
        2. Preserve all Markdown formatting, bullet points, citations, and exact URLs without altering any links.
        3. Do NOT invent new restaurants, dishes, or claims.
        4. Output ONLY the rewritten response with no preamble or quotes.
        </strict_rules>""",
    ),
    ("human", "<draft_answer>\n{answer}\n</draft_answer>"),
])

def enforce_tone(answer: str) -> str:
  """Polishes the final answer's tone while strictly preserving facts, markdown, and URLs."""
  if not answer or not answer.strip():
    return answer

  try:
    chain = TONE_PROMPT | get_llm()
    rewritten = chain.invoke({"answer": answer}).content.strip()
    return rewritten or answer
  except Exception as e:
    # Fall back cleanly to the already-validated answer rather than crashing at the final node
    logger.warning(
        f"enforce_tone fallback to original answer due to error: {e}"
    )
    return answer

