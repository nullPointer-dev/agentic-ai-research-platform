import logging
from typing import Literal

import openai
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from app.dependencies import get_llm_service, get_research_graph
from app.exports import render_markdown, render_pdf
from app.llm import LLMService, LLMOutputError
from app.models.requests import AskRequest, ResearchRequest, ResearchResponse
from app.models.research import ResearchState

ExportFormat = Literal["json", "markdown", "pdf"]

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
    output_format: ExportFormat = Query("json", alias="format"),
    graph=Depends(get_research_graph),
):
    result = await graph.ainvoke(
        ResearchState(query=request.query),
        config={
            "run_name": "research",
            "tags": ["api"],
            "metadata": {"output_format": output_format},
        },
    )
    state = ResearchState.model_validate(result)

    if state.draft is None or state.verification is None:
        raise HTTPException(
            status_code=500,
            detail="Research pipeline did not produce a report",
        )
    warnings = []
    if state.revision_failed:
        warnings.append(
            "A revision step failed, so this is the last draft that was produced. "
            "It did not pass verification; see issues."
        )
    report = ResearchResponse(
        query=state.query,
        report=state.draft.text,
        verified=state.verification.passed,
        revision_attempts=state.revision_attempts,
        issues=state.verification.issues,
        sources=state.search_results,
        warnings=warnings,
    )

    if output_format == "markdown":
        return Response(
            content=render_markdown(report),
            media_type="text/markdown; charset=utf-8",
        )

    if output_format == "pdf":
        pdf = await run_in_threadpool(render_pdf, report)
        return Response(
            content=pdf,
            media_type="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="research-report.pdf"'},
        )

    return report

@app.exception_handler(openai.APIError)
@app.exception_handler(LLMOutputError)
async def handle_llm_provider_error(request: Request, exc: openai.APIError):
    logger.exception("LLM provider error on %s", request.url.path)
    return JSONResponse(
        status_code=502,
        content={"detail": "The language model provider failed. Please try again later."},
    )