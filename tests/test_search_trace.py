from app.models.research import SearchResult
from app.services.search import to_trace_documents


def test_to_trace_documents_uses_langsmith_document_shape():
    results = [
        SearchResult(
            id="S1",
            title="CRISPR overview",
            url="https://example.org/crispr",
            content="CRISPR-Cas9 is a genome-editing tool.",
            score=0.91,
            source_domain="example.org",
        )
    ]

    traced = to_trace_documents(results)

    assert traced == {
        "documents": [
            {
                "page_content": "CRISPR-Cas9 is a genome-editing tool.",
                "type": "Document",
                "metadata": {
                    "id": "S1",
                    "title": "CRISPR overview",
                    "url": "https://example.org/crispr",
                    "score": 0.91,
                    "source_domain": "example.org",
                },
            }
        ]
    }