#fault injection to check revision attempts and behavior

import asyncio
import json
from pathlib import Path

from app.agents.summarize import SummarizeAgent
from app.agents.verify import VerifyAgent
from app.agents.write import WriteAgent
from app.graph.research import build_research_graph
from app.llm import LLMService
from app.models.research import Draft, ResearchState, SearchResult

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/crispr_search_results.json"
PLANTED_CLAIM = "CRISPR-Cas9 was first discovered in 1953 by Watson and Crick [S1]."


class FixtureSearchAgent:
    def __init__(self, results: list[SearchResult]):
        self.results = results

    async def run(self, state: ResearchState) -> dict:
        return {"search_results": self.results}


class SabotagedWriteAgent(WriteAgent):
    async def run(self, state: ResearchState) -> dict:
        result = await super().run(state)
        sabotaged = f"{result['draft'].text}\n\n{PLANTED_CLAIM}"
        return {"draft": Draft(text=sabotaged)}


async def main() -> None:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    results = [SearchResult.model_validate(item) for item in fixture["search_results"]]

    llm = LLMService()
    graph = build_research_graph(
        FixtureSearchAgent(results),
        SummarizeAgent(llm),
        SabotagedWriteAgent(llm),
        VerifyAgent(llm),
    )

    result = await graph.ainvoke(
        ResearchState(query=fixture["query"]),
        config={"run_name": "revision-demo", "tags": ["fault-injection"]},
    )
    state = ResearchState.model_validate(result)

    print(f"verified:  {state.verification.passed}")
    print(f"revisions: {state.revision_attempts}")
    print(f"planted claim survived: {'1953' in state.draft.text}")


if __name__ == "__main__":
    asyncio.run(main())