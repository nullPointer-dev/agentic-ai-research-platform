from app.models.research import SearchResult


def format_evidence(results: list[SearchResult]) -> str:
    return "\n\n".join(
        f"[{result.id}]\n"
        f"Title: {result.title}\n"
        f"Source: {result.source_domain}\n"
        f"URL: {result.url}\n"
        f"Content:\n{result.content}"
        for result in results
    )