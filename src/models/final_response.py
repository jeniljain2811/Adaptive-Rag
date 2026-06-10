"""
Final response model.
"""

from pydantic import BaseModel, Field


class FinalResponse(BaseModel):
    """Model for generating the final direct answer."""

    answer: str = Field(
        description="The direct, final answer to the user's question. MUST NOT contain options, multiple choices, or raw JSON."
    )
