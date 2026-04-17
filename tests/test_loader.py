"""Tests for document loading."""

import pytest

from app.rag.loader import load_documents, load_markdown


def test_load_documents_finds_all_markdown_files():
    """Should load all .md files from the docs directory."""
    docs = load_documents("docs")
    assert len(docs) >= 4
    sources = [d["source"] for d in docs]
    assert "rag.md" in sources
    assert "agents.md" in sources


def test_load_documents_returns_content_and_source():
    """Each document should have content and source keys."""
    docs = load_documents("docs")
    for doc in docs:
        assert "content" in doc
        assert "source" in doc
        assert len(doc["content"]) > 0


def test_load_documents_missing_directory():
    """Should raise FileNotFoundError for a missing directory."""
    with pytest.raises(FileNotFoundError):
        load_documents("nonexistent_directory")


def test_load_markdown_reads_content(tmp_path):
    """Should read the full content of a markdown file."""
    md_file = tmp_path / "test.md"
    md_file.write_text("# Hello\n\nThis is a test.")
    doc = load_markdown(md_file)
    assert doc["content"] == "# Hello\n\nThis is a test."
    assert doc["source"] == "test.md"
