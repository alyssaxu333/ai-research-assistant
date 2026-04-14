"""
LLM client - handles communication with the OpenAI API.

This module wraps the OpenAI API so the rest of the app doesn't need to
know the details of how we talk to the LLM.
"""

import re

from openai import OpenAI

from app.config import settings
from app.models import AskResponse, TokenUsage
from app.prompts import build_messages


def _parse_confidence(text: str) -> str:
    """
    Extract the confidence level from the LLM's response text.

    We asked the LLM to include "Confidence: high/medium/low" in its answer.
    This function finds that and extracts it.
    """
    # Look for "confidence: high" (or medium/low) anywhere in the text,
    # case-insensitive. re.IGNORECASE makes it match "Confidence" and "confidence".
    match = re.search(r"confidence:\s*(high|medium|low)", text, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    return "unknown"


def ask(question: str) -> AskResponse:
    """
    Send a question to the LLM and return a structured response.

    Steps:
    1. Build the prompt messages (system + few-shot examples + question)
    2. Call the OpenAI API
    3. Parse the response into our structured format

    Args:
        question: The user's question.

    Returns:
        AskResponse with the answer, confidence, model, and token usage.

    Raises:
        openai.APIError: If the OpenAI API returns an error.
    """
    # Build the messages list (system prompt + examples + user question)
    messages = build_messages(question)

    # Create an OpenAI client. It reads OPENAI_API_KEY from the settings.
    client = OpenAI(api_key=settings.openai_api_key)

    # Call the API. This sends the messages to the LLM and waits for a response.
    response = client.chat.completions.create(
        model=settings.model,
        messages=messages,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
    )

    # Extract the answer text from the response.
    # response.choices is a list - we take the first (and usually only) choice.
    answer_text = response.choices[0].message.content

    # Parse confidence from the answer text
    confidence = _parse_confidence(answer_text)

    # Build token usage info for cost tracking
    usage = TokenUsage(
        prompt_tokens=response.usage.prompt_tokens,
        completion_tokens=response.usage.completion_tokens,
        total_tokens=response.usage.total_tokens,
    )

    return AskResponse(
        answer=answer_text,
        confidence=confidence,
        model=response.model,
        usage=usage,
    )
