import openai
import logging
from langgraph.graph import END, START, StateGraph
from app.agents.search import SearchAgent
from app.agents.summarize import SummarizeAgent
from app.agents.verify import VerifyAgent
from app.agents.write import WriteAgent
from app.models.research import ResearchState
from app.llm import LLMOutputError

logger = logging.getLogger(__name__)

MAX_REVISIONS = 2
RECOVERABLE_LLM_ERRORS = (openai.APIError, LLMOutputError)


def build_research_graph(
    search_agent: SearchAgent,
    summarize_agent: SummarizeAgent,
    write_agent: WriteAgent,
    verify_agent: VerifyAgent,
):
    builder = StateGraph(ResearchState)

    async def search_node(state: ResearchState) -> dict:
        logger.info("Running search node: query=%s", state.query)
        result = await search_agent.run(state)
        logger.info(
            "Search completed: results=%d",
            len(result["search_results"]),
        )
        return result

    async def summarize_node(state: ResearchState) -> dict:
        logger.info(
            "Running summarize node: results=%d",
            len(state.search_results),
        )
        result = await summarize_agent.run(state)
        logger.info("Summarize node completed")
        return result

    async def write_node(state: ResearchState) -> dict:
        logger.info("Running write node")
        result = await write_agent.run(state)
        logger.info("Write node completed")
        return result

    async def verify_node(state: ResearchState) -> dict:
        logger.info(
            "Running verify node: revision_attempts=%d",
            state.revision_attempts,
        )
        result = await verify_agent.run(state)
        verification = result["verification"]

        logger.info(
            "Verification completed: passed=%s, issues=%d",
            verification.passed,
            len(verification.issues),
        )
        return result

    async def revise_node(state: ResearchState) -> dict:
        logger.info(
            "Running revise node: attempt=%d",
            state.revision_attempts + 1,
        )
        try:
            result = await write_agent.revise(state)
        except RECOVERABLE_LLM_ERRORS:
            logger.exception(
                "Revision failed; keeping the previous draft: attempt=%d",
                state.revision_attempts + 1,
            )
            return {"revision_failed": True}

        logger.info("Revision completed")
        return result

    def route_after_verify(state: ResearchState) -> str:
        if state.verification is None:
            raise ValueError("Verification result is missing")

        verification = state.verification

        if verification.passed:
            logger.info(
                "Research pipeline completed: passed=true revisions=%d issues=%d",
                state.revision_attempts,
                len(verification.issues),
            )
            return "end"

        if state.revision_attempts < MAX_REVISIONS:
            logger.info(
                "Research verification failed: revisions=%d issues=%d; retrying",
                state.revision_attempts,
                len(verification.issues),
            )
            return "revise"

        logger.warning(
            "Research pipeline exhausted revisions: passed=false "
            "revisions=%d issues=%d",
            state.revision_attempts,
            len(verification.issues),
        )
        return "end"

    def route_after_revise(state: ResearchState) -> str:
        if state.revision_failed:
            return "end"
        return "verify"

    builder.add_node("search", search_node)
    builder.add_node("summarize", summarize_node)
    builder.add_node("write", write_node)
    builder.add_node("verify", verify_node)
    builder.add_node("revise", revise_node)
    builder.add_edge(START, "search")
    builder.add_edge("search", "summarize")
    builder.add_edge("summarize", "write")
    builder.add_edge("write", "verify")

    builder.add_conditional_edges(
        "verify",
        route_after_verify,
        {
            "revise": "revise",
            "end": END,
        },
    )

    builder.add_conditional_edges(
        "revise",
        route_after_revise,
        {
            "verify": "verify",
            "end": END,
        },
    )

    return builder.compile()