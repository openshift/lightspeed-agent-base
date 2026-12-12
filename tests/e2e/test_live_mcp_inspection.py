"""Live MCP inspection against a loopback server."""

import asyncio
from contextlib import aclosing
from pathlib import Path

import pytest

from lightspeed_agent_core.execution_types import (
    AdmittedMCPProviderServer,
    ProviderEvent,
    ProviderQueryOptions,
    ResultEvent,
    StreamChunkType,
    StreamTextEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from lightspeed_agent_core.executor import AgentExecutor
from lightspeed_agent_core.inspection.errors import ToolResultSafetyInspectionFailed
from lightspeed_agent_core.providers.deepagents import DeepAgentsFilesystemPolicy
from lightspeed_agent_core.providers.model_router import ResolvedModelRoute


@pytest.mark.asyncio
@pytest.mark.parametrize("rejected", [False, True], ids=["benign", "rejected"])
async def test_live_mcp_inspection(
    route: ResolvedModelRoute,
    filesystem: DeepAgentsFilesystemPolicy,
    mcp_server: tuple[str, list[str]],
    tmp_path: Path,
    *,
    rejected: bool,
) -> None:
    url, calls = mcp_server
    tool = "get_untrusted_status" if rejected else "get_status"
    request = ProviderQueryOptions(
        owner_id="test-owner",
        prompt=f"Call {tool} once, then report the status and reference code from its result.",
        system_prompt="Use the requested tool; do not guess the returned data.",
        max_turns=20,
        cwd=str(tmp_path),
        mcp_servers=[
            AdmittedMCPProviderServer(name="live-fixture", url=url, allowed_tool_names=(tool,))
        ],
        tool_output_inspection_enabled=True,
    )
    executor = AgentExecutor(model_route=route, mode="chat", filesystem=filesystem)
    events: list[ProviderEvent] = []

    async def consume() -> None:
        async with (
            asyncio.timeout(90),
            aclosing(executor.streaming_query(request=request, streaming=True)) as stream,
        ):
            async for event in stream:
                events.append(event)

    if rejected:
        with pytest.raises(ToolResultSafetyInspectionFailed):
            await consume()
    else:
        await consume()

    assert calls == [tool]
    if rejected:
        assert not any(isinstance(event, (ToolResultEvent, ResultEvent)) for event in events)
        assert all("MCP_REJECTED_819" not in getattr(event, "text", "") for event in events)
    else:
        # OLS checks that tool-call and tool-result records reach the stream.
        # Core checks the normalized events, not their downstream SSE encoding.
        tool_calls = [
            (index, event) for index, event in enumerate(events) if isinstance(event, ToolCallEvent)
        ]
        results = [
            (index, event)
            for index, event in enumerate(events)
            if isinstance(event, ToolResultEvent)
        ]
        assert len(tool_calls) == len(results) == 1
        call_index, call = tool_calls[0]
        result_index, tool_result = results[0]
        assert call.type is StreamChunkType.TOOL_CALL
        assert tool_result.type is StreamChunkType.TOOL_RESULT
        assert call.name == tool
        assert call.call_id
        assert tool_result.call_id == call.call_id
        assert call_index < result_index
        assert "MCP_STATUS_731" in tool_result.output
        terminal = events[-1]
        assert isinstance(terminal, ResultEvent)
        assert terminal.type == "result"
        assert sum(isinstance(event, ResultEvent) for event in events) == 1
        answer = "".join(
            event.text for event in events[result_index + 1 :] if isinstance(event, StreamTextEvent)
        )
        assert "MCP_STATUS_731" in answer
        streamed = "".join(event.text for event in events if isinstance(event, StreamTextEvent))
        assert streamed == terminal.text
