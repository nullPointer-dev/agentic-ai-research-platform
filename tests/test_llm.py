from types import SimpleNamespace

import pytest

from app.llm import LLMOutputError, LLMService


class TruncatedResponses:
    async def create(self, **kwargs):
        return SimpleNamespace(
            model="tiny-reasoning-model",
            status="incomplete",
            incomplete_details=SimpleNamespace(reason="max_output_tokens"),
            usage=None,
            output=[],
            output_text="",
        )


@pytest.mark.anyio
async def test_generate_raises_llm_output_error_when_output_is_truncated():
    service = LLMService()
    service.client = SimpleNamespace(responses=TruncatedResponses())

    with pytest.raises(LLMOutputError, match="reason=max_output_tokens"):
        await service.generate("What is CRISPR?")