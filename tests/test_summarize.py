import pytest
from app.agents.summarize import SummarizeAgent
from app.models.research import SearchResult, ResearchState
from app.prompts import format_evidence
from app.llm import LLMOutputError

VALID_SUMMARY = """
{
    "text": "CRISPR is a genome-editing technology.",
    "source_ids": ["S1", "S2"]
}
"""


class FakeLLMService:
    def __init__(self, response: str = VALID_SUMMARY):
        self.response = response
        self.received_prompt = None

    async def generate(self, prompt: str, response_format=None) -> str:
        self.received_prompt = prompt
        return self.response

@pytest.mark.anyio
async def test_summarize_agent():
    llm_service = FakeLLMService()
    agent = SummarizeAgent(llm_service)

    state = ResearchState(
        query="What is CRISPR?",
        search_results=[
            SearchResult(
                id="S1",
                title="First Article",
                url="https://example.com/first",
                content="CRISPR is a genome-editing technology.",
                score=0.95,
                source_domain="example.com",
            ),
            SearchResult(
                id="S2",
                title="Second Article",
                url="https://example.com/second",
                content="CRISPR can target specific DNA sequences.",
                score=0.87,
                source_domain="example.com",
            ),
        ],
    )

    result = await agent.run(state)

    assert result["summary"].text == (
        "CRISPR is a genome-editing technology."
    )

    assert result["summary"].source_ids == ["S1", "S2"]

    assert "What is CRISPR?" in llm_service.received_prompt
    assert "[S1]" in llm_service.received_prompt
    assert "[S2]" in llm_service.received_prompt

    assert "First Article" in llm_service.received_prompt
    assert "Second Article" in llm_service.received_prompt

    assert "0.95" not in llm_service.received_prompt
    assert "0.87" not in llm_service.received_prompt

@pytest.mark.anyio
async def test_summarize_agent_rejects_empty_json_object():
    agent = SummarizeAgent(FakeLLMService("{}"))
    state = ResearchState(query="What is CRISPR?")

    with pytest.raises(LLMOutputError, match="does not match Summary"):
        await agent.run(state)