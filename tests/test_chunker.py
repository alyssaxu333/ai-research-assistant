"""Tests for document chunking."""

from app.rag.chunker import chunk_document, chunk_fixed_size, chunk_semantic


def test_fixed_size_basic():
    """Should split text into chunks of the specified size."""
    text = "a" * 1000
    chunks = chunk_fixed_size(text, chunk_size=300, overlap=50)
    assert len(chunks) == 4
    assert all(len(c) <= 300 for c in chunks)


def test_fixed_size_overlap():
    """Chunks should overlap - the end of one chunk appears at the start of the next."""
    text = "abcdefghijklmnopqrstuvwxyz"
    chunks = chunk_fixed_size(text, chunk_size=10, overlap=3)
    # Second chunk should start with the last 3 chars of the first chunk
    assert chunks[0][-3:] == chunks[1][:3]


def test_fixed_size_empty_text():
    """Empty text should return no chunks."""
    assert chunk_fixed_size("") == []
    assert chunk_fixed_size("   ") == []


def test_semantic_splits_on_headings():
    """Should split on markdown headings."""
    text = "# Title\n\nIntro paragraph.\n\n## Section 1\n\nContent one.\n\n## Section 2\n\nContent two."
    # Use a small max_chunk_size to force splitting on this short text
    chunks = chunk_semantic(text, max_chunk_size=50)
    assert len(chunks) >= 2


def test_semantic_empty_text():
    """Empty text should return no chunks."""
    assert chunk_semantic("") == []


def test_semantic_respects_max_size():
    """No chunk should exceed max_chunk_size."""
    text = "word " * 500  # 2500 chars
    chunks = chunk_semantic(text, max_chunk_size=300)
    assert all(len(c) <= 300 for c in chunks)


def test_chunk_document_adds_metadata():
    """chunk_document should add source and chunk_index to each chunk."""
    doc = {"content": "# Test\n\nSome content here.\n\n## More\n\nMore content.", "source": "test.md"}
    chunks = chunk_document(doc, strategy="semantic")
    for i, chunk in enumerate(chunks):
        assert chunk["source"] == "test.md"
        assert chunk["chunk_index"] == i
        assert "text" in chunk


def test_chunk_document_fixed_strategy():
    """Should use fixed-size chunking when strategy is 'fixed'."""
    doc = {"content": "a" * 1000, "source": "test.md"}
    chunks = chunk_document(doc, strategy="fixed", chunk_size=300, overlap=50)
    assert len(chunks) == 4
