from typing import Literal, TypedDict
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import AzureChatOpenAI  # Or ChatOpenAI
from langgraph.graph import END, MessagesState, START, StateGraph
from pydantic import BaseModel, Field


# 1. Define the Structured Output Schema
class orchestrator_plan(BaseModel):
  reasoning: str = Field(
      description=(
          "Brief 1-sentence explanation of which subagents are needed based on"
          " the user's query, intent, and preferences."
      )
  )
  use_discovery: bool = Field(
      description=(
          "True if real-world restaurant searches, hours, locations, or live"
          " venue recommendations are needed. False only for purely culinary,"
          " recipe, or educational questions (e.g., 'what is biryani?')."
      )
  )
  use_rag: bool = Field(
      description=(
          "True if cuisine background, dish descriptions, ingredient pairing,"
          " or dietary/allergen guidance is helpful. False only for simple"
          " logistical lookups (e.g., 'is Menya Hosaki open on Sunday?')."
      )
  )

class discovery_relevance_score(BaseModel):
    reason: str = Field(description="Brief 1-sentence justification for the relevance score before scoring.")
    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Relevance score from 0.0 (irrelevant) to 1.0 (exact match).",
    )

class rag_relevance_score(BaseModel):
    reason: str = Field(description="Brief 1-sentence evaluation of chunk relevance.")
    score: float = Field(
        ge=0.0,
        le=1.0,
        description="Relevance score from 0.0 to 1.0.",
    )

class output_guardrail_result(BaseModel):
    warnings: list[str] = Field(
        default_factory=list,
        description=(
            "List of any safety, PII, allergy-claim, or off-topic issues"
            " detected. Empty list if none."
        ),
    )
    is_safe: bool = Field(
        description=(
            "True if the response is safe, on-topic, and free of private PII or"
            " dangerous medical/allergy guarantees. False otherwise."
        )
    )
    cleaned_answer: str = Field(
        description=(
            "If is_safe is True, return the original answer (or lightly scrubbed"
            " if minor PII was removed). If is_safe is False, return a polite,"
            " safe fallback message."
        )
    )

class discovery_output(TypedDict):
  discovery_results: list
  discovery_score: float
  discovery_retry_count: int

class rag_output(TypedDict):
  rag_context: str
  rag_score: float
  rag_answer: str
  rag_retry_count: int