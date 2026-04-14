"""
Application configuration.

Uses pydantic-settings to load config from environment variables.
Create a .env file (copy from .env.example) with your API key.
"""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """App settings loaded from environment variables or .env file."""

    openai_api_key: str = ""

    # Model to use for answering questions.
    # "gpt-4o-mini" is cheap and fast - good for development.
    # Switch to "gpt-4o" for better quality answers.
    model: str = "gpt-4o-mini"

    # Controls randomness: 0 = deterministic, 1 = creative.
    temperature: float = 0.2

    # Maximum tokens the model can generate in its response.
    max_tokens: int = 1024

    model_config = {"env_file": ".env"}


# Single settings instance used across the app.
settings = Settings()
