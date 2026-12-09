import os
from urllib.parse import urlparse
from tavily import AsyncTavilyClient
from app.models.research import SearchResult
from dotenv import load_dotenv
from langsmith import traceable

load_dotenv()

def to_trace_documents(results: list[SearchResult]) -> dict:
    return {
        "documents": [
            {
                "page_content": result.content,
                "type": "Document",
                "metadata": {
                    "id": result.id,
                    "title": result.title,
                    "url": result.url,
                    "score": result.score,
                    "source_domain": result.source_domain,
                },
            }
            for result in results
        ]
    }

class SearchService:
    def __init__(self) -> None:
        self.client = AsyncTavilyClient(
            api_key=os.environ["TAVILY_API_KEY"],
        )

    @traceable(
        run_type="retriever",
        name="tavily_search",
        process_outputs=to_trace_documents,
    )
    async def search(self, query: str) -> list[SearchResult]:
        response = await self.client.search(
            query=query,
            max_results=5,
        )
        return [
            SearchResult(
                id=f"S{index}",
                title=result["title"],
                url=result["url"],
                content=result["content"],
                score=result["score"],
                published_date=result.get("published_date"),
                source_domain=urlparse(result["url"]).netloc,
            ) for index, result in enumerate(response["results"], start=1)
        ]