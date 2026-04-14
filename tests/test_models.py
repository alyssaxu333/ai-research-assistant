"""Tests for Pydantic models (request/response validation)."""

import pytest
from pydantic import ValidationError

from app.models import AskRequest, AskResponse, TokenUsage


def test_ask_request_valid():
    """A normal question should work fine."""
    req = AskRequest(question="What is AI?")
    assert req.question == "What is AI?"


def test_ask_request_empty_string_rejected():
    """Empty questions should be rejected."""
    with pytest.raises(ValidationError):
        AskRequest(question="")


def test_ask_request_missing_question_rejected():
    """Missing question field should be rejected."""
    with pytest.raises(ValidationError):
        AskRequest()


def test_ask_response_serialization():
    """Response should serialize to the expected JSON structure."""
    response = AskResponse(
        answer="AI is artificial intelligence.",
        confidence="high",
        model="gpt-4o-mini",
        usage=TokenUsage(
            prompt_tokens=50,
            completion_tokens=20,
            total_tokens=70,
        ),
    )
    data = response.model_dump()
    assert data["answer"] == "AI is artificial intelligence."
    assert data["confidence"] == "high"
    assert data["usage"]["total_tokens"] == 70
