from markdown_it import MarkdownIt
from weasyprint import HTML
from weasyprint.urls import URLFetcher

from app.models.requests import ResearchResponse

_markdown = MarkdownIt("commonmark", {"html": False}).enable("table")

PDF_STYLES = """
@page { size: A4; margin: 2cm; }
body { font-family: sans-serif; font-size: 11pt; line-height: 1.5; color: #222; }
h1 { font-size: 20pt; margin-bottom: 0.5em; }
h2 { font-size: 14pt; margin-top: 1.5em; }
blockquote { border-left: 3px solid #c0392b; margin: 1em 0; padding-left: 1em; color: #c0392b; }
a { color: #1a56db; word-break: break-all; }
table { width: 100%; border-collapse: collapse; margin: 1.5em 0; font-size: 10pt; page-break-inside: auto; }
tr { page-break-inside: avoid; page-break-after: auto; }
thead { display: table-header-group; }
th, td { border: 1px solid #d1d5db; padding: 8px 10px; text-align: left; }
th { background-color: #f3f4f6; font-weight: bold; color: #111; }
tr:nth-child(even) td { background-color: #f9fafb; }
"""


class NoNetworkURLFetcher(URLFetcher):
    def fetch(self, url, headers=None):
        raise ValueError(f"External resource blocked: {url}")


def render_markdown(report: ResearchResponse) -> str:
    lines = []
    if not report.verified:
        lines += [
            "> **Warning:** this report did not pass automated verification.",
            "",
        ]
    lines += [report.report.strip(), "", "## Sources", ""]
    for source in report.sources:
        lines.append(f"- **[{source.id}]** {source.title} — <{source.url}>")
    return "\n".join(lines) + "\n"


def render_html(report: ResearchResponse) -> str:
    body = _markdown.render(render_markdown(report))
    return (
        "<!doctype html>\n"
        '<html><head><meta charset="utf-8">'
        f"<style>{PDF_STYLES}</style></head>"
        f"<body>{body}</body></html>"
    )


def render_pdf(report: ResearchResponse) -> bytes:
    return HTML(
        string=render_html(report),
        url_fetcher=NoNetworkURLFetcher(),
    ).write_pdf()