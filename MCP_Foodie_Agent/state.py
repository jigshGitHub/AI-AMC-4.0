"""Shared state TypedDict for master graph and all subgraphs."""
from __future__ import annotations
from typing import TypedDict, Annotated, Any, Literal
from guardrails.input_guard import GuardrailState
from pydantic import BaseModel, Field
class MasterState(TypedDict, total=False):
    # input
    user_query: str

    # input guardrail
    is_safe_input: bool
    input_rejection_reason: str

    # reformulator
    structured_query: dict  # {cuisine, location, dietary, budget, currency}

    # orchestrator decisions
    use_discovery: bool
    use_rag: bool
    orchestrator_reasoning: str

    # discovery subgraph outputs
    discovery_results: list
    discovery_score: float
    discovery_retry_count: int

    # rag subgraph outputs
    rag_context: str
    rag_score: float
    rag_answer: str
    rag_retry_count: int

    # aggregation
    aggregated_answer: str

    # output guardrail
    is_safe_output: bool
    output_warnings: list

    # tone check
    final_answer: str


# =====================================================================
# Custom Reducer & Extended foodie_agent_state
# =====================================================================
def merge_unique_strings(existing: list[str] | None, new: list[str] | None) -> list[str]:
    """Accumulates unique strings across conversation turns without duplicates."""
    combined = (existing or []) + (new or [])
    seen = set()
    result = []
    for item in combined:
        key = item.lower().strip()
        if key and key not in seen:
            seen.add(key)
            result.append(item.strip())
    return result


class foodie_agent_state(GuardrailState):
    # input
    user_query: str

    # input guardrail
    is_safe_input: bool
    input_rejection_reason: str

    # reformulator
    structured_query: dict  # {cuisine, location, dietary, budget, currency}

    # orchestrator decisions
    use_discovery: bool
    use_rag: bool
    orchestrator_reasoning: str

    # discovery subgraph outputs
    discovery_results: list
    discovery_score: float
    discovery_retry_count: int

    # rag subgraph outputs
    rag_context: str
    rag_score: float
    rag_answer: str
    rag_retry_count: int

    # aggregation
    aggregated_answer: str

    # output guardrail
    is_safe_output: bool
    output_warnings: list

    # tone check
    final_answer: str


    # User Preferences & Slot-Filling (persisted via checkpointer)
    user_location: str | None
    preferred_cuisines: Annotated[list[str] | None, merge_unique_strings]
    craved_dishes: Annotated[list[str] | None, merge_unique_strings]  # <-- New field for specific dishes
    dietary_restrictions: Annotated[list[str] | None, merge_unique_strings]
    budget_tier: Literal["$", "$$", "$$$", "$$$$"] | None
    party_size: int | None
    dining_occasion: str | None

    # Retrieved Context & Routing Metadata
    candidate_restaurants: list[dict[str, Any]] | None
    selected_restaurant: dict[str, Any] | None
    user_intent: (
        Literal[
            "restaurant_search",
            "menu_or_dish_inquiry",
            "recipe_or_nutrition",
            "reservation_or_hours",
            "general_chat",
        ]
        | None
    )

class extracted_peferences(BaseModel):
    """Structured slots extracted from the latest user message."""

    user_location: str | None = Field(
        default=None,
        description=("City, neighborhood, or zip code mentioned (e.g., 'Downtown','City'). Ignore generic phrases like 'in the town' or 'nearby'."),
    )
    preferred_cuisines: list[str] = Field(
        default_factory=list,
        description=("Broad regional or culinary categories ONLY (e.g., 'Indian', 'Italian', 'Japanese', 'Mexican','Middle Eastern','Mediterranean'). NEVER put specific dish names here."
          " If a specific dish is mentioned (like Biryani or Ramen or pasta), map it to its parent cuisine (e.g., 'Indian' or 'Japanese' or 'Italian')."
      ),
    )
    craved_dishes: list[str] = Field(
        default_factory=list,
        description=("Specific dishes, menu items, or food/drink items requested (e.g., 'Biryani', 'Margherita Pizza', 'Tonkotsu Ramen', 'Tacos', 'Chalupa', 'Falafel')."
        ),
    )
    dietary_restrictions: list[str] = Field(
        default_factory=list,
        description=(
            "Dietary needs, allergies, or preferences (e.g., ['vegan','gluten-free', 'nut allergy', 'halal'])."
        ),
    )
    budget_tier: Literal["$", "$$", "$$$", "$$$$"] | None = Field(
        default=None,
        description="Price tier if implied (e.g., 'cheap' -> '$', 'upscale' -> '$$$').",
    )
    party_size: int | None = Field(
        default=None, description="Number of guests dining if mentioned."
    )
    dining_occasion: str | None = Field(
        default=None,
        description="Occasion if mentioned (e.g., 'date night', 'quick lunch', 'brunch').",
    )
    user_intent: Literal[
        "restaurant_search",
        "menu_or_dish_inquiry",
        "recipe_or_nutrition",
        "reservation_or_hours",
        "general_chat",
        "order_food",
    ] = Field(
        default="general_chat",
        description="Primary intent of the user's latest message.",
    )
