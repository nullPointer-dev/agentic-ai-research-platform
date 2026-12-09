import pytest
from app.llm import LLMOutputError
from app.agents.write import WriteAgent
from app.models.research import Draft
from app.agents.search import SearchAgent
from app.models.research import VerificationResult
from app.graph.research import build_research_graph
from app.models.research import ResearchState, SearchResult, Summary


class FakeSearchAgent:
    async def run(self, state: ResearchState) -> dict:
        return {
            "search_results": [
                SearchResult(
                    id="S1",
                    title="Test Research",
                    url="https://example.com/research",
                    content="This is test research content.",
                    score=0.95,
                    source_domain="example.com",
                )
            ]
        }

class FakeSummarizeAgent:
    async def run(self, state: ResearchState) -> dict:
        return {
            "summary": Summary(
                text="This is a test summary.",
                source_ids=["S1"],
            )
        }
    
class FakeWriteAgent:
    def __init__(self):
        self.revision_count = 0

    async def run(self, state: ResearchState) -> dict:
        assert state.summary is not None
        return {
            "draft": Draft(
                text="CRISPR is a genome-editing technology. [S1]"
            )
        }

    async def revise(self, state: ResearchState) -> dict:
        assert state.draft is not None
        self.revision_count += 1

        return {
            "draft": Draft(
                text=f"Revised draft {self.revision_count}. [S1]"
            ),
            "revision_attempts": state.revision_attempts + 1,
        }


class FakeVerifyAgent:
    def __init__(self, fail_times: int = 0):
        self.fail_times = fail_times
        self.call_count = 0

    async def run(self, state: ResearchState) -> dict:
        assert state.draft is not None
        self.call_count += 1

        passed = self.call_count > self.fail_times

        return {
            "verification": VerificationResult(
                passed=passed,
                issues=[] if passed else [],
                feedback="" if passed else "Draft needs revision.",
            )
        }
    
@pytest.mark.anyio
async def test_research_graph():
    writer = FakeWriteAgent()
    verifier = FakeVerifyAgent(fail_times=0)

    graph = build_research_graph(
        FakeSearchAgent(),
        FakeSummarizeAgent(),
        writer,
        verifier,
    )

    result = await graph.ainvoke(
        ResearchState(query="What is CRISPR?")
    )

    assert result["query"] == "What is CRISPR?"
    assert len(result["search_results"]) == 1
    assert result["summary"].text == "This is a test summary."
    assert result["draft"].text == "CRISPR is a genome-editing technology. [S1]"
    assert result["verification"].passed is True
    assert result["revision_attempts"] == 0
    assert writer.revision_count == 0
    assert verifier.call_count == 1

@pytest.mark.anyio
async def test_research_graph_revises_then_passes():
    writer = FakeWriteAgent()
    verifier = FakeVerifyAgent(fail_times=1)

    graph = build_research_graph(
        FakeSearchAgent(),
        FakeSummarizeAgent(),
        writer,
        verifier,
    )

    result = await graph.ainvoke(
        ResearchState(query="What is CRISPR?")
    )

    assert result["verification"].passed is True
    assert result["revision_attempts"] == 1
    assert writer.revision_count == 1
    assert verifier.call_count == 2


@pytest.mark.anyio
async def test_research_graph_stops_after_two_revisions():
    writer = FakeWriteAgent()
    verifier = FakeVerifyAgent(fail_times=10)

    graph = build_research_graph(
        FakeSearchAgent(),
        FakeSummarizeAgent(),
        writer,
        verifier,
    )

    result = await graph.ainvoke(
        ResearchState(query="What is CRISPR?")
    )

    assert result["verification"].passed is False
    assert result["revision_attempts"] == 2
    assert writer.revision_count == 2
    assert verifier.call_count == 3

class FailingReviseWriteAgent(FakeWriteAgent):
    async def revise(self, state: ResearchState) -> dict:
        raise LLMOutputError("LLM returned no text output: status=incomplete")


@pytest.mark.anyio
async def test_research_graph_keeps_last_draft_when_revision_fails():
    verifier = FakeVerifyAgent(fail_times=10)

    graph = build_research_graph(
        FakeSearchAgent(),
        FakeSummarizeAgent(),
        FailingReviseWriteAgent(),
        verifier,
    )

    result = await graph.ainvoke(ResearchState(query="What is CRISPR?"))
    state = ResearchState.model_validate(result)

    assert state.revision_failed is True
    assert state.draft.text == "CRISPR is a genome-editing technology. [S1]"
    assert state.verification.passed is False
    assert state.revision_attempts == 0
    assert verifier.call_count == 1


class BuggyReviseWriteAgent(FakeWriteAgent):
    async def revise(self, state: ResearchState) -> dict:
        raise ValueError("Cannot revise without an existing draft")


@pytest.mark.anyio
async def test_research_graph_does_not_hide_programming_errors():
    graph = build_research_graph(
        FakeSearchAgent(),
        FakeSummarizeAgent(),
        BuggyReviseWriteAgent(),
        FakeVerifyAgent(fail_times=10),
    )

    with pytest.raises(ValueError, match="without an existing draft"):
        await graph.ainvoke(ResearchState(query="What is CRISPR?"))