"""
Pydantic models for request/response validation.

Pydantic models define the shape of data coming in (requests) and going out
(responses). FastAPI uses these to:
- Validate incoming JSON automatically
- Generate API documentation
- Serialize responses to JSON
"""

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """What the user sends to the /ask endpoint."""

    question: str = Field(
        ...,  # "..." means this field is required
        min_length=1,
        max_length=2000,
        description="The question to ask the research assistant.",
        examples=["What is RAG in AI?"],
    )


class TokenUsage(BaseModel):
    """Tracks how many tokens were used - important for cost awareness."""

    prompt_tokens: int = Field(description="Tokens used by the prompt (input).")
    completion_tokens: int = Field(description="Tokens used by the answer (output).")
    total_tokens: int = Field(description="Total tokens used.")


class AskResponse(BaseModel):
    """What the /ask endpoint returns."""

    answer: str = Field(description="The assistant's answer.")
    confidence: str = Field(description="Confidence level: high, medium, or low.")
    model: str = Field(description="Which LLM model generated this answer.")
    usage: TokenUsage = Field(description="Token usage for this request.")


class IngestResponse(BaseModel):
    """What the /ingest endpoint returns after indexing documents."""

    documents: int = Field(description="Number of documents loaded.")
    chunks: int = Field(description="Number of chunks created.")
    strategy: str = Field(description="Chunking strategy used.")
