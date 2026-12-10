import pytest

from app.exports import NoNetworkURLFetcher, render_html, render_markdown, render_pdf
from app.models.requests import ResearchResponse
from app.models.research import SearchResult


def make_report(text="# CRISPR\n\nCRISPR edits genes. [S1]", verified=True):
    return ResearchResponse(
        query="What is CRISPR?",
        report=text,
        verified=verified,
        revision_attempts=0,
        issues=[],
        sources=[
            SearchResult(
                id="S1",
                title="CRISPR Basics",
                url="https://example.com/crispr",
                content="CRISPR content.",
                score=0.9,
                source_domain="example.com",
            )
        ],
    )


def test_markdown_includes_report_and_sources():
    markdown = render_markdown(make_report())

    assert "CRISPR edits genes. [S1]" in markdown
    assert "## Sources" in markdown
    assert "**[S1]** CRISPR Basics" in markdown
    assert "https://example.com/crispr" in markdown


def test_markdown_warns_only_when_unverified():
    assert "did not pass automated verification" in render_markdown(make_report(verified=False))
    assert "did not pass automated verification" not in render_markdown(make_report(verified=True))


def test_html_escapes_raw_html_from_llm():
    html = render_html(make_report(text="Hello <script>alert(1)</script>"))

    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_pdf_fetcher_blocks_every_url():
    with pytest.raises(ValueError):
        NoNetworkURLFetcher().fetch("http://169.254.169.254/latest/meta-data/")


def test_render_pdf_survives_injected_image():
    pdf = render_pdf(make_report(text="![x](http://169.254.169.254/latest/meta-data/)"))

    assert pdf.startswith(b"%PDF-")

def test_render_html_supports_markdown_tables():
    report = ResearchResponse(
        query="Compare A and B",
        report="| Metric | A | B |\n|---|---|---|\n| Speed | Fast | Slow |",
        verified=True,
        revision_attempts=0,
        issues=[],
        sources=[],
    )

    html = render_html(report)

    assert "<table>" in html
    assert "<th>Metric</th>" in html
    assert "| Metric |" not in html