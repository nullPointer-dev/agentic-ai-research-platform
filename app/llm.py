import os
from typing import Any
from dotenv import load_dotenv
from openai import AsyncOpenAI
from langsmith.wrappers import wrap_openai

import logging
logger = logging.getLogger(__name__)

load_dotenv()

class LLMOutputError(Exception):
    """The model responded, but its output is unusable."""

class LLMService:
    def __init__(self) -> None:
        self.client = wrap_openai(
            AsyncOpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
            )
        )

    async def generate(
        self, 
        prompt: str, 
        response_format: dict[str, Any] | None = None,
    ) -> str:
        request: dict[str, Any] = {
            "model": os.environ["LLM_MODEL"],
            "input": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        }
        if response_format is not None:
            request["text"] = {"format": response_format}

        response = await self.client.responses.create(**request)

        logger.info(
            "LLM response: model=%s status=%s",
            response.model,
            response.status,
        )

        usage = response.usage
        if usage is not None:
            input_details = getattr(usage, "input_tokens_details", None)
            output_details = getattr(usage, "output_tokens_details", None)

            logger.info(
                "LLM usage: input_tokens=%s output_tokens=%s "
                "cached_tokens=%s reasoning_tokens=%s",
                usage.input_tokens,
                usage.output_tokens,
                getattr(input_details, "cached_tokens", None),
                getattr(output_details, "reasoning_tokens", None),
            )

        output_text = response.output_text
        if not output_text or not output_text.strip():
            logger.error(
                "LLM returned no text: model=%s status=%s "
                "incomplete_details=%r output=%r",
                os.environ["LLM_MODEL"],
                response.status,
                response.incomplete_details,
                response.output,
            )
            raise LLMOutputError(
                f"LLM returned no text output: status={response.status} "
                f"reason={getattr(response.incomplete_details, 'reason', None)}"
            )
        return output_text