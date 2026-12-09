import pytest
from fastapi.testclient import TestClient
import openai
import httpx
from app.dependencies import get_research_graph
from app.main import app
from app.models.research import Draft, SearchResult, VerificationResult
from app.llm import LLMOutputError

class FakeGraph:
    def __init__(self):
        self.received_state = None
        self.received_config = None

    async def ainvoke(self, state, config=None):
        self.received_state = state
        self.received_config = config
        return {
            "query": state.query,
            "search_results": [
                SearchResult(
                    id="S1",
                    title="Test",
                    url="https://example.com",
                    content="Test content",
                    score=0.9,
                    source_domain="example.com",
                )
            ],
            "draft": Draft(text="CRISPR is a genome-editing tool. [S1]"),
            "verification": VerificationResult(passed=True),
            # note: no "revision_attempts" key, just like the real graph
        }

class DegradedGraph(FakeGraph):
    async def ainvoke(self, state, config=None):
        result = await super().ainvoke(state, config)
        result["verification"] = VerificationResult(passed=False, feedback="Fix citations.")
        result["revision_failed"] = True
        return result

@pytest.fixture
def api():
    fake = FakeGraph()
    app.dependency_overrides[get_research_graph] = lambda: fake
    yield TestClient(app), fake
    app.dependency_overrides.clear()


def test_research_returns_report(api):
    client, fake = api

    response = client.post("/research", json={"query": "What is CRISPR?"})

    assert response.status_code == 200
    body = response.json()
    assert body["report"] == "CRISPR is a genome-editing tool. [S1]"
    assert body["verified"] is True
    assert body["revision_attempts"] == 0
    assert body["sources"][0]["id"] == "S1"
    assert fake.received_state.query == "What is CRISPR?"
    assert fake.received_config["run_name"] == "research"
    assert "api" in fake.received_config["tags"]


def test_research_rejects_too_short_query(api):
    client, _ = api

    response = client.post("/research", json={"query": "hi"})

    assert response.status_code == 422

class FailingGraph:
    async def ainvoke(self, state, config=None):
        raise openai.APIConnectionError(
            request=httpx.Request("POST", "https://openrouter.ai/api/v1/responses")
        )


def test_research_returns_502_when_llm_provider_fails():
    app.dependency_overrides[get_research_graph] = lambda: FailingGraph()
    try:
        client = TestClient(app)
        response = client.post("/research", json={"query": "What is CRISPR?"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 502
    assert "openrouter" not in response.text.lower()

def test_research_exports_markdown(api):
    client, _ = api

    response = client.post("/research?format=markdown", json={"query": "What is CRISPR?"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    assert "## Sources" in response.text


def test_research_exports_pdf(api):
    client, _ = api

    response = client.post("/research?format=pdf", json={"query": "What is CRISPR?"})

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert "attachment" in response.headers["content-disposition"]
    assert response.content.startswith(b"%PDF-")


def test_research_rejects_unknown_format(api):
    client, _ = api
    response = client.post("/research?format=docx", json={"query": "What is CRISPR?"})
    assert response.status_code == 422

def test_research_returns_last_draft_with_warning_when_revision_fails():
    app.dependency_overrides[get_research_graph] = lambda: DegradedGraph()
    try:
        response = TestClient(app).post("/research", json={"query": "What is CRISPR?"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["verified"] is False
    assert body["report"] == "CRISPR is a genome-editing tool. [S1]"
    assert len(body["warnings"]) == 1


class UnusableOutputGraph:
    async def ainvoke(self, state, config=None):
        raise LLMOutputError("LLM returned no text output: status=incomplete")


def test_research_returns_502_when_llm_output_is_unusable():
    app.dependency_overrides[get_research_graph] = lambda: UnusableOutputGraph()
    try:
        response = TestClient(app).post("/research", json={"query": "What is CRISPR?"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 502
    assert "incomplete" not in response.text