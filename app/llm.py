"""
LLM client - handles communication with OpenAI or Anthropic APIs.

This module wraps the LLM APIs so the rest of the app doesn't need to
know the details of how we talk to the LLM. Switch providers by setting
LLM_PROVIDER in your .env file.
"""

import re

import anthropic
from openai import OpenAI

from app.config import settings
from app.models import AskResponse, TokenUsage
from app.prompts import SYSTEM_PROMPT, build_messages


def _parse_confidence(text: str) -> str:
    """
    Extract the confidence level from the LLM's response text.

    We asked the LLM to include "Confidence: high/medium/low" in its answer.
    This function finds that and extracts it.
    """
    match = re.search(r"confidence:\s*(high|medium|low)", text, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return "unknown"


def _ask_openai(messages: list[dict]) -> AskResponse:
    """Send a question to OpenAI and return a structured response."""
    client = OpenAI(api_key=settings.openai_api_key)

    response = client.chat.completions.create(
        model=settings.model,
        messages=messages,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
    )

    answer_text = response.choices[0].message.content
    usage = TokenUsage(
        prompt_tokens=response.usage.prompt_tokens,
        completion_tokens=response.usage.completion_tokens,
        total_tokens=response.usage.total_tokens,
    )

    return AskResponse(
        answer=answer_text,
        confidence=_parse_confidence(answer_text),
        model=response.model,
        usage=usage,
    )


def _ask_anthropic(messages: list[dict]) -> AskResponse:
    """
    Send a question to Anthropic and return a structured response.

    Anthropic's API is slightly different from OpenAI's:
    - System prompt goes in a separate "system" parameter, not in messages
    - Messages list should only contain user/assistant turns
    - Token usage fields have different names
    """
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    # Anthropic wants the system prompt separate, not in the messages list.
    # Filter it out and pass only user/assistant messages.
    non_system_messages = [m for m in messages if m["role"] != "system"]

    response = client.messages.create(
        model=settings.model,
        system=SYSTEM_PROMPT,
        messages=non_system_messages,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
    )

    answer_text = response.content[0].text
    usage = TokenUsage(
        prompt_tokens=response.usage.input_tokens,
        completion_tokens=response.usage.output_tokens,
        total_tokens=response.usage.input_tokens + response.usage.output_tokens,
    )

    return AskResponse(
        answer=answer_text,
        confidence=_parse_confidence(answer_text),
        model=response.model,
        usage=usage,
    )


def ask(question: str) -> AskResponse:
    """
    Send a question to the configured LLM provider and return a structured response.

    Which provider is used depends on LLM_PROVIDER in your .env file.
    Set it to "openai" or "anthropic".

    Args:
        question: The user's question.

    Returns:
        AskResponse with the answer, confidence, model, and token usage.
    """
    messages = build_messages(question)

    if settings.llm_provider == "anthropic":
        return _ask_anthropic(messages)
    return _ask_openai(messages)
