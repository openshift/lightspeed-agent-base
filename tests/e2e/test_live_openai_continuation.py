"""Live OpenAI checkpoint resume through the public chat executor."""

import asyncio
import os
from contextlib import aclosing
from pathlib import Path
from typing import Any

import pytest

from lightspeed_agent_core.execution_types import (
    ContinuationRequestedEvent,
    ContinuationResponse,
    DeepAgentsFilesystemPolicy,
    ProviderQueryOptions,
    ResultEvent,
)
from lightspeed_agent_core.executor import AgentExecutor
from lightspeed_agent_core.interaction.pending_response import (
    InMemoryPendingResponseStore,
    ResponseSetResult,
)
from lightspeed_agent_core.providers.model_router import ResolvedModelRoute


@pytest.mark.asyncio
async def test_openai_continue_resumes_after_tool(
    route: ResolvedModelRoute,
    filesystem: DeepAgentsFilesystemPolicy,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if route.route != "openai" or os.getenv("E2E_SCENARIO") not in (None, "openai-agents"):
        pytest.skip("Checkpoint resume is covered on the direct OpenAI lane")

    import deepagents
    from langchain_core.tools import tool

    calls = 0

    @tool
    async def lookup_checkpoint_value() -> str:
        """Return the value needed to answer the checkpoint question."""
        nonlocal calls
        calls += 1
        return "CHECKPOINT_731"

    create_agent = deepagents.create_deep_agent

    def create_with_fixture(**kwargs: Any) -> Any:
        return create_agent(**{**kwargs, "tools": [lookup_checkpoint_value]})

    monkeypatch.setattr(deepagents, "create_deep_agent", create_with_fixture)
    executor = AgentExecutor(
        mode="chat",
        model_route=route,
        filesystem=filesystem,
        continuation_store=InMemoryPendingResponseStore[ContinuationResponse](),
    )
    request = ProviderQueryOptions(
        prompt="Look up the checkpoint value and return exactly the tool's value.",
        system_prompt="Call lookup_checkpoint_value once, then reply with its result only.",
        cwd=str(tmp_path),
        max_turns=3,
        owner_id="live-checkpoint-owner",
        tool_output_inspection_enabled=False,
    )
    pauses = 0
    terminal: list[ResultEvent] = []
    async with asyncio.timeout(90), aclosing(executor.streaming_query(request=request)) as stream:
        async for event in stream:
            if isinstance(event, ContinuationRequestedEvent):
                pauses += 1
                assert pauses == 1
                assert calls == 1
                assert (
                    executor.submit_interaction_response(
                        request_id=event.request_id,
                        owner_id="live-checkpoint-owner",
                        response=ContinuationResponse.CONTINUE,
                    )
                    == ResponseSetResult.APPLIED
                )
            elif isinstance(event, ResultEvent):
                terminal.append(event)

    assert pauses == 1
    assert calls == 1
    assert len(terminal) == 1
    assert terminal[0].text.strip() == "CHECKPOINT_731"
    assert not terminal[0].step_limit_recovered
