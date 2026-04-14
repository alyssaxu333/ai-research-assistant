"""
Application configuration.

Uses pydantic-settings to load config from environment variables.
Create a .env file (copy from .env.example) with your API key.
"""

from typing import Literal

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """App settings loaded from environment variables or .env file."""

    # Which LLM provider to use: "openai" or "anthropic".
    llm_provider: Literal["openai", "anthropic"] = "openai"

    openai_api_key: str = ""
    anthropic_api_key: str = ""

    # Model to use for answering questions.
    # OpenAI: "gpt-4o-mini" (cheap/fast) or "gpt-4o" (better quality)
    # Anthropic: "claude-sonnet-4-20250514" (balanced) or "claude-haiku-4-20250414" (cheap/fast)
    model: str = "gpt-4o-mini"

    # Controls randomness: 0 = deterministic, 1 = creative.
    temperature: float = 0.2

    # Maximum tokens the model can generate in its response.
    max_tokens: int = 1024

    model_config = {"env_file": ".env"}


# Single settings instance used across the app.
settings = Settings()
