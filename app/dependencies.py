from functools import lru_cache

from app.agents.search import SearchAgent
from app.agents.summarize import SummarizeAgent
from app.agents.verify import VerifyAgent
from app.agents.write import WriteAgent
from app.graph.research import build_research_graph
from app.llm import LLMService
from app.services.search import SearchService

llm_service = LLMService()


def get_llm_service() -> LLMService:
    return llm_service


@lru_cache
def get_research_graph():
    llm = LLMService()
    return build_research_graph(
        SearchAgent(SearchService()),
        SummarizeAgent(llm),
        WriteAgent(llm),
        VerifyAgent(llm),
    )