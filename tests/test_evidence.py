import pytest
from app.models.research import SearchResult
from app.prompts import format_evidence

def test_format_evidence():
    results = [
        SearchResult(
            id="S1",
            title="First Article",
            url="https://example.com/first",
            content="First article content.",
            score=0.95,
            source_domain="example.com",
        ),
        SearchResult(
            id="S2",
            title="Second Article",
            url="https://example.com/second",
            content="Second article content.",
            score=0.87,
            source_domain="example.com",
        ),
    ]

    evidence = format_evidence(results)

    assert "[S1]" in evidence
    assert "[S2]" in evidence

    assert "Title: First Article" in evidence
    assert "Content:\nFirst article content." in evidence

    assert "Title: Second Article" in evidence
    assert "Content:\nSecond article content." in evidence

    assert "https://example.com/first" in evidence
    assert "https://example.com/second" in evidence

    assert "0.95" not in evidence
    assert "0.87" not in evidence
