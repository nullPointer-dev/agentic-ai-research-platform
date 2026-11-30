import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from app.agents.summarize import SummarizeAgent
from app.agents.verify import VerifyAgent
from app.agents.write import WriteAgent
from app.graph.research import build_research_graph
from app.llm import LLMService
from app.models.research import SearchResult
from app.services.search import SearchService


ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = ROOT / "tests/fixtures/crispr_search_results.json"
OUTPUT_DIR = ROOT / "benchmark_results"

MODELS = [
    "cohere/north-mini-code:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
]


class FixtureSearchAgent:
    """Return saved evidence instead of making another Tavily request."""

    def __init__(self, results: list[SearchResult]):
        self.results = results

    async def run(self, state) -> dict:
        return {"search_results": self.results}


async def benchmark_model(
    model_name: str,
    query: str,
    search_results: list[SearchResult],
) -> dict:
    os.environ["LLM_MODEL"] = model_name

    llm = LLMService()

    graph = build_research_graph(
        FixtureSearchAgent(search_results),
        SummarizeAgent(llm),
        WriteAgent(llm),
        VerifyAgent(llm),
    )

    started = time.perf_counter()

    try:
        result = await graph.ainvoke({"query": query})
        elapsed = time.perf_counter() - started

        verification = result["verification"]

        return {
            "model": model_name,
            "success": True,
            "elapsed_seconds": round(elapsed, 2),
            "revision_attempts": result.get("revision_attempts", 0),
            "verification_passed": verification.passed,
            "verification_issue_count": len(verification.issues),
            "verification": verification.model_dump(mode="json"),
            "draft": result["draft"].text,
        }

    except Exception as exc:
        elapsed = time.perf_counter() - started

        return {
            "model": model_name,
            "success": False,
            "elapsed_seconds": round(elapsed, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }


async def main() -> None:
    if not os.getenv("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY is not configured")

    if not FIXTURE_PATH.exists():
        raise FileNotFoundError(
            f"Evidence fixture not found: {FIXTURE_PATH}"
        )

    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    query = fixture["query"]
    search_results = [
        SearchResult.model_validate(item)
        for item in fixture["search_results"]
    ]

    if not search_results:
        raise ValueError("Evidence fixture contains no search results")

    print(f"Query: {query}")
    print(f"Fixed evidence: {len(search_results)} results")
    print(f"Models: {len(MODELS)}")
    print()

    benchmark_results = []

    for model_name in MODELS:
        print(f"Benchmarking {model_name} ...")

        result = await benchmark_model(
            model_name,
            query,
            search_results,
        )
        benchmark_results.append(result)

        if result["success"]:
            print(
                f"  Time: {result['elapsed_seconds']}s | "
                f"Revisions: {result['revision_attempts']} | "
                f"Verified: {result['verification_passed']} | "
                f"Issues: {result['verification_issue_count']}"
            )
        else:
            print(f"  Failed: {result['error']}")

        print()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_path = OUTPUT_DIR / f"benchmark_{timestamp}.json"

    report = {
        "query": query,
        "fixture": str(FIXTURE_PATH.relative_to(ROOT)),
        "evidence_count": len(search_results),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "results": benchmark_results,
    }

    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Benchmark report saved to: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
