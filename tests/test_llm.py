"""Tests for the LLM client logic."""

from app.llm import _parse_confidence


def test_parse_confidence_high():
    assert _parse_confidence("Some answer.\n\nConfidence: high") == "high"


def test_parse_confidence_medium():
    assert _parse_confidence("Answer here.\nConfidence: medium") == "medium"


def test_parse_confidence_low():
    assert _parse_confidence("Confidence: low\nMore text") == "low"


def test_parse_confidence_case_insensitive():
    assert _parse_confidence("CONFIDENCE: HIGH") == "high"


def test_parse_confidence_missing():
    assert _parse_confidence("No confidence mentioned here.") == "unknown"
