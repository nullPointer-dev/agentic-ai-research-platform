from app.llm import LLMOutputError
import pytest

from app.agents.write import WriteAgent
from app.models.research import (
    Draft,
    ResearchState,
    Summary,
    VerificationIssue,
    VerificationResult,
    SearchResult,
)


class FakeLLMService:
    def __init__(self, response=None):
        self.received_prompt = None
        self.call_count = 0
        self.response = (response if response is not None else (
            "## CRISPR\n\n"
            "CRISPR-Cas9 is a genome-editing technology. [S1] "
            "It uses a guide RNA to direct the Cas9 enzyme to a "
            "specific DNA sequence. The enzyme cuts the target DNA, "
            "allowing researchers to modify genetic material. "
            "This technology is used in biomedical research and "
            "the study of gene function."
        ))

    async def generate(self, prompt: str) -> str:
        self.received_prompt = prompt
        self.call_count += 1
        return self.response


def make_revision_state(
    *,
    draft="The original draft contains an unsupported claim. [S1]",
    verification=True,
):
    state = ResearchState(
        query="What is CRISPR?",
        search_results=[
            SearchResult(
                id="S1",
                title="CRISPR-Cas9 overview",
                url="https://example.com/crispr",
                content=(
                    "CRISPR-Cas9 uses a guide RNA to direct "
                    "Cas9 to a target DNA sequence."
                ),
                score=0.95,
                source_domain="example.com",
            )
        ],
        summary=Summary(
            text="CRISPR-Cas9 is a genome-editing technology.",
            source_ids=["S1"],
        ),
        draft=Draft(text=draft) if draft is not None else None,
        verification=(
            VerificationResult(
                passed=False,
                issues=[
                    VerificationIssue(
                        category="unsupported_claim",
                        description=(
                            "The draft claims CRISPR cures all genetic diseases."
                        ),
                        source_ids=["S1"],
                    )
                ],
                feedback=(
                    "Remove unsupported claims and restrict the report "
                    "to facts supported by the retrieved evidence."
                ),
            )
            if verification
            else None
        ),
    )
    return state


@pytest.mark.anyio
async def test_write_agent():
    llm_service = FakeLLMService()
    agent = WriteAgent(llm_service)

    state = ResearchState(
        query="What is CRISPR?",
        summary=Summary(
            text="CRISPR-Cas9 is a genome-editing technology.",
            source_ids=["S1"],
        ),
    )

    result = await agent.run(state)

    assert result["draft"].text.startswith("## CRISPR")
    assert "[S1]" in result["draft"].text

    assert "What is CRISPR?" in llm_service.received_prompt
    assert "genome-editing technology" in llm_service.received_prompt
    assert "S1" in llm_service.received_prompt

    assert llm_service.call_count == 1

@pytest.mark.anyio
async def test_write_agent_requires_summary():
    agent = WriteAgent(FakeLLMService())
    state = ResearchState(query="What is CRISPR?")

    with pytest.raises(ValueError, match="without a summary"):
        await agent.run(state)

@pytest.mark.anyio
async def test_write_agent_rejects_safety_message():
    llm = FakeLLMService("User Safety: safe")
    agent = WriteAgent(llm)

    state = ResearchState(
        query="What is CRISPR?",
        summary=Summary(
            text="CRISPR-Cas9 is a genome-editing technology.",
            source_ids=["S1"],
        ),
    )

    with pytest.raises(LLMOutputError, match="safety message"):
        await agent.run(state)


@pytest.mark.anyio
async def test_revise_creates_draft_and_increments_attempts():
    llm = FakeLLMService(
        "## Revised CRISPR Report\n\n"
        "CRISPR-Cas9 uses a guide RNA to direct Cas9 to a target "
        "DNA sequence. [S1] Researchers use this technology to study "
        "gene function and investigate genetic mechanisms."
    )
    agent = WriteAgent(llm)
    state = make_revision_state()

    result = await agent.revise(state)

    assert isinstance(result["draft"], Draft)
    assert result["draft"].text.startswith("## Revised CRISPR Report")
    assert result["draft"].text != state.draft.text
    assert result["revision_attempts"] == 1
    assert state.revision_attempts == 0
    assert llm.call_count == 1


@pytest.mark.anyio
async def test_revise_prompt_includes_draft_feedback_issues_and_evidence():
    llm = FakeLLMService(
        "## Revised Report\n\n"
        "CRISPR-Cas9 is a genome-editing technology that uses a guide RNA "
        "to direct the Cas9 enzyme to a specific DNA sequence. [S1] "
        "The enzyme cuts the target DNA, allowing researchers to modify "
        "genetic material. Researchers also use this technology to study "
        "gene function and investigate genetic mechanisms. [S1]"
    )
    agent = WriteAgent(llm)
    state = make_revision_state()

    await agent.revise(state)

    prompt = llm.received_prompt

    assert state.draft.text in prompt
    assert state.verification.feedback in prompt
    assert "unsupported_claim" in prompt
    assert "cures all genetic diseases" in prompt
    assert "CRISPR-Cas9 overview" in prompt
    assert "https://example.com/crispr" in prompt
    assert "guide RNA" in prompt
    assert "[S1]" in prompt


@pytest.mark.anyio
async def test_revise_requires_existing_draft():
    agent = WriteAgent(FakeLLMService())
    state = make_revision_state(draft=None)

    with pytest.raises(ValueError, match="without an existing draft"):
        await agent.revise(state)


@pytest.mark.anyio
async def test_revise_requires_verification_result():
    agent = WriteAgent(FakeLLMService())
    state = make_revision_state(verification=False)

    with pytest.raises(ValueError, match="without verification feedback"):
        await agent.revise(state)


@pytest.mark.anyio
async def test_revise_rejects_empty_response():
    agent = WriteAgent(FakeLLMService(""))

    with pytest.raises(LLMOutputError, match="empty revised draft"):
        await agent.revise(make_revision_state())


@pytest.mark.anyio
async def test_revise_rejects_incomplete_response():
    agent = WriteAgent(FakeLLMService("CRISPR is useful."))

    with pytest.raises(LLMOutputError, match="incomplete revised draft"):
        await agent.revise(make_revision_state())
