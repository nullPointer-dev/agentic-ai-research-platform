import asyncio
import json
from pathlib import Path

from app.services.search import SearchService

QUERY = (
    "What is CRISPR-Cas9, how does it work, "
    "and what are its main applications?"
)

OUTPUT_PATH = Path("tests/fixtures/crispr_search_results.json")


async def main() -> None:
    search_service = SearchService()
    results = await search_service.search(QUERY)

    if not results:
        raise RuntimeError("Search returned no results; fixture not saved.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    fixture = {
        "query": QUERY,
        "search_results": [
            result.model_dump(mode="json")
            for result in results
        ],
    }

    OUTPUT_PATH.write_text(
        json.dumps(fixture, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Saved {len(results)} results to {OUTPUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
