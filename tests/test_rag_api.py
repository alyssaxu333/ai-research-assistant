"""Tests for the RAG API endpoints."""

from unittest.mock import patch, MagicMock

from fastapi.testclient import TestClient

from app.main import app
from app.models import AskResponse, TokenUsage

client = TestClient(app)


def test_ask_without_rag_still_works():
    """POST /ask without use_rag should work like Phase 1."""
    mock_response = AskResponse(
        answer="RAG is retrieval augmented generation.\n\nConfidence: high",
        confidence="high",
        model="gpt-4o-mini",
        usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
    )
    with patch("app.main.ask", return_value=mock_response):
        response = client.post("/ask", json={"question": "What is RAG?"})
    assert response.status_code == 200


def test_ask_with_rag_before_ingest_returns_error():
    """POST /ask?use_rag=true should fail if /ingest hasn't been called."""
    import app.main
    app.main.rag_pipeline = None

    response = client.post(
        "/ask?use_rag=true",
        json={"question": "What is RAG?"},
    )
    assert response.status_code == 400
    assert "ingest" in response.json()["detail"].lower()


def test_ingest_missing_directory():
    """POST /ingest with a bad directory should return 404."""
    response = client.post("/ingest?docs_dir=nonexistent")
    assert response.status_code == 404
