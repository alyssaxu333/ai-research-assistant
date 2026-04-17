"""Tests for the API endpoints.

Uses FastAPI's TestClient which lets us test HTTP requests without
starting an actual server.
"""

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.models import AskResponse, TokenUsage

client = TestClient(app)


def test_health_check():
    """GET /health should return OK."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "indexed_chunks" in data


def test_ask_endpoint_returns_structured_response():
    """POST /ask should return a structured response from the LLM."""
    # We "mock" the LLM call so tests don't need a real API key.
    # This replaces the real ask() function with a fake one that returns
    # a predictable response.
    mock_response = AskResponse(
        answer="RAG stands for Retrieval-Augmented Generation.\n\nConfidence: high",
        confidence="high",
        model="gpt-4o-mini",
        usage=TokenUsage(
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
        ),
    )

    # patch() temporarily replaces app.main.ask with our mock
    with patch("app.main.ask", return_value=mock_response):
        response = client.post("/ask", json={"question": "What is RAG?"})

    assert response.status_code == 200
    data = response.json()
    assert "RAG" in data["answer"]
    assert data["confidence"] == "high"
    assert data["usage"]["total_tokens"] == 150


def test_ask_endpoint_rejects_empty_question():
    """POST /ask with empty question should return 422 validation error."""
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422


def test_ask_endpoint_rejects_missing_body():
    """POST /ask with no body should return 422."""
    response = client.post("/ask")
    assert response.status_code == 422


def test_ask_endpoint_works_with_anthropic_provider():
    """POST /ask should work the same regardless of which provider is configured."""
    mock_response = AskResponse(
        answer="RAG is a technique for grounding LLM outputs.\n\nConfidence: high",
        confidence="high",
        model="claude-sonnet-4-20250514",
        usage=TokenUsage(
            prompt_tokens=120,
            completion_tokens=60,
            total_tokens=180,
        ),
    )

    with patch("app.main.ask", return_value=mock_response):
        response = client.post("/ask", json={"question": "What is RAG?"})

    assert response.status_code == 200
    data = response.json()
    assert "claude" in data["model"]
    assert data["usage"]["total_tokens"] == 180
