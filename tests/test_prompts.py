"""Tests for prompt building logic."""

from app.prompts import build_messages


def test_build_messages_includes_system_prompt():
    """The first message should always be the system prompt."""
    messages = build_messages("What is AI?")
    assert messages[0]["role"] == "system"
    assert "research assistant" in messages[0]["content"].lower()


def test_build_messages_includes_user_question():
    """The last message should be the user's question."""
    messages = build_messages("What is RAG?")
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"] == "What is RAG?"


def test_build_messages_includes_few_shot_examples():
    """Few-shot examples should be between system prompt and user question."""
    messages = build_messages("test question")
    # system + at least 2 few-shot messages + user = at least 4
    assert len(messages) >= 4
    # Check that few-shot examples alternate user/assistant
    assert messages[1]["role"] == "user"
    assert messages[2]["role"] == "assistant"
