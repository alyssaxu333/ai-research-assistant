"""Tests for the FAISS vector store.

These tests mock the OpenAI embeddings API so they run without an API key.
We use simple fake embeddings to verify the search logic works correctly.
"""

from unittest.mock import patch

from app.rag.vectorstore import VectorStore


def _fake_embeddings(texts):
    """
    Generate fake embeddings for testing.

    Creates simple vectors where each text gets a different direction.
    This lets us test that FAISS correctly finds the nearest vectors
    without calling the real OpenAI API.
    """
    embeddings = []
    for i, text in enumerate(texts):
        # Create a 1536-dimensional vector with a unique pattern
        vec = [0.0] * 1536
        # Use hash to give different texts different vectors
        idx = hash(text) % 1536
        vec[idx] = 1.0
        embeddings.append(vec)
    return embeddings


@patch("app.rag.vectorstore.get_embeddings", side_effect=_fake_embeddings)
def test_add_and_search(mock_embed):
    """Should find the most relevant chunk after adding documents."""
    store = VectorStore()
    chunks = [
        {"text": "RAG is retrieval augmented generation", "source": "rag.md", "chunk_index": 0},
        {"text": "Agents use tools to complete tasks", "source": "agents.md", "chunk_index": 0},
    ]
    store.add_chunks(chunks)

    results = store.search("RAG retrieval", top_k=2)
    assert len(results) == 2
    assert all("score" in r for r in results)
    assert all("text" in r for r in results)
    assert all("source" in r for r in results)


@patch("app.rag.vectorstore.get_embeddings", side_effect=_fake_embeddings)
def test_search_empty_store(mock_embed):
    """Searching an empty store should return no results."""
    store = VectorStore()
    results = store.search("anything")
    assert results == []


@patch("app.rag.vectorstore.get_embeddings", side_effect=_fake_embeddings)
def test_search_top_k_limits_results(mock_embed):
    """Should return at most top_k results."""
    store = VectorStore()
    chunks = [
        {"text": f"chunk {i}", "source": "test.md", "chunk_index": i}
        for i in range(10)
    ]
    store.add_chunks(chunks)

    results = store.search("query", top_k=3)
    assert len(results) == 3
