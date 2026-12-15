from typing import Literal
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

