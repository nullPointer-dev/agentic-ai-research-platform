import logging
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
import openai
from app.models.research import ResearchState
from app.models.requests import AskRequest, ResearchRequest, ResearchResponse
from app.dependencies import get_llm_service, get_research_graph
from app.llm import LLMService

logger = logging.getLogger(__name__)
app = FastAPI()


@app.get("/")
async def root():
    return {
        "message": "Agentic AI Research",
        "status": "running",
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
    }


@app.post("/ask")
async def ask(request: AskRequest, llm: LLMService = Depends(get_llm_service)):
    response = await llm.generate(request.prompt)
    return {
        "response": response,
    }

@app.post("/research", response_model=ResearchResponse)
async def research(
    request: ResearchRequest,
    graph=Depends(get_research_graph),
):
    result = await graph.ainvoke(ResearchState(query=request.query))
    state = ResearchState.model_validate(result)

    if state.draft is None or state.verification is None:
        raise HTTPException(
            status_code=500,
            detail="Research pipeline did not produce a report",
        )

    return ResearchResponse(
        query=state.query,
        report=state.draft.text,
        verified=state.verification.passed,
        revision_attempts=state.revision_attempts,
        issues=state.verification.issues,
        sources=state.search_results,
    )

@app.exception_handler(openai.APIError)
async def handle_llm_provider_error(request: Request, exc: openai.APIError):
    logger.exception("LLM provider error on %s", request.url.path)
    return JSONResponse(
        status_code=502,
        content={"detail": "The language model provider failed. Please try again later."},
    )