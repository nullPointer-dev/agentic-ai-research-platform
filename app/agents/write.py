
from app.llm import LLMService
from app.models.research import Draft, ResearchState


class WriteAgent:
    def __init__(self, llm_service: LLMService) -> None:
        self.llm_service = llm_service

    async def run(self, state: ResearchState) -> dict:
        if state.summary is None:
            raise ValueError("Cannot write a report without a summary")

        evidence_sections = []

        for result in state.search_results:
            evidence_sections.append(
                f"[{result.id}]\n"
                f"Title: {result.title}\n"
                f"Source: {result.source_domain}\n"
                f"URL: {result.url}\n"
                f"Content:\n{result.content}"
            )

        evidence = "\n\n".join(evidence_sections)

        prompt = f"""
You are the writing stage of a research pipeline.

Research question:
{state.query}

Synthesized findings:
{state.summary.text}

Source IDs referenced by the synthesis:
{", ".join(state.summary.source_ids)}

Retrieved source evidence:
{evidence}

Write a coherent research report that directly answers the research question.

Requirements:
- Use the synthesized findings to organize the report.
- Treat the retrieved source evidence as the authority for factual claims.
- Cite each substantive factual claim with the source ID that directly
  supports it, using the format [S1].
- Match citations to the actual content of each source. Do not assign
  citations merely because a source ID appeared in the summary.
- Use only source IDs present in the retrieved source evidence.
- Do not introduce factual claims that cannot be supported by the
  retrieved evidence.
- If the evidence is insufficient, omit the claim or state the limitation.
- Do not invent facts, URLs, or citations.
- Preserve uncertainty and avoid overstating the evidence.
- Use clear headings where helpful.
- Return only the report text, without commentary about these instructions.
""".strip()

        response = await self.llm_service.generate(prompt)

        draft = Draft(text=response.strip())

        if not draft.text:
            raise ValueError("LLM returned an empty draft")

        if draft.text.lower() == "user safety: safe":
            raise ValueError(
                "LLM returned a safety message instead of a draft"
            )

        if len(draft.text.split()) < 30:
            raise ValueError("LLM returned an incomplete draft")

        return {"draft": draft}
