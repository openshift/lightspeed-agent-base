"""Live provider smoke tests through the public core executor, without a host."""

import asyncio
import json
from contextlib import aclosing
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from jsonschema import Draft202012Validator, validate

from lightspeed_agent_core.execution_types import (
    ProviderQueryOptions,
    ResultEvent,
    StreamTextEvent,
    ToolCallEvent,
    ToolResultEvent,
)
from lightspeed_agent_core.executor import AgentExecutor
from lightspeed_agent_core.providers.deepagents import DeepAgentsFilesystemPolicy
from lightspeed_agent_core.providers.model_router import ResolvedModelRoute


@pytest.mark.asyncio
async def test_chat_streams_real_model_response(
    route: ResolvedModelRoute, filesystem: DeepAgentsFilesystemPolicy, tmp_path: Path
) -> None:
    executor = AgentExecutor(model_route=route, mode="chat", filesystem=filesystem)
    request = ProviderQueryOptions(
        owner_id="test-owner",
        prompt="Reply with exactly CORE_CHAT_OK and nothing else.",
        system_prompt="Follow the requested output format. Do not use tools.",
        max_turns=20,
        cwd=str(tmp_path),
    )
    async with (
        asyncio.timeout(90),
        aclosing(executor.streaming_query(request=request, streaming=True)) as stream,
    ):
        events = [event async for event in stream]
    assert not any(isinstance(event, (ToolCallEvent, ToolResultEvent)) for event in events)
    terminal = events[-1]
    assert isinstance(terminal, ResultEvent)
    assert terminal.type == "result"
    assert sum(isinstance(event, ResultEvent) for event in events) == 1
    deltas = [event.text for event in events[:-1] if isinstance(event, StreamTextEvent)]
    assert all(event.type == "text" for event in events if isinstance(event, StreamTextEvent))
    assert deltas
    assert "".join(deltas).strip() == terminal.text.strip() == "CORE_CHAT_OK"
    assert terminal.input_tokens
    assert terminal.output_tokens


@pytest.mark.asyncio
async def test_batch_converts_schema_and_shapes_plain_text_draft(
    route: ResolvedModelRoute, filesystem: DeepAgentsFilesystemPolicy, tmp_path: Path
) -> None:
    translate_schema = (
        Mock(wraps=route.translate_output_schema) if route.translate_output_schema else None
    )
    executor = AgentExecutor(
        model_route=replace(route, translate_output_schema=translate_schema),
        mode="batch",
        filesystem=filesystem,
    )
    schema = {
        "type": "object",
        "properties": {
            "checks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "count": {"type": "integer"},
                        "passed": {"type": "boolean"},
                    },
                    "required": ["name", "count", "passed"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["checks"],
        "additionalProperties": False,
    }
    request = ProviderQueryOptions(
        prompt='In one sentence, say that the check "ready_probe_731" passed with count 3.',
        system_prompt="Report the requested facts accurately.",
        max_turns=20,
        cwd=str(tmp_path),
        output_schema=schema,
        tool_output_inspection_enabled=False,
    )
    drafts = []

    def observe(event: object) -> None:
        if isinstance(event, StreamTextEvent):
            drafts.append(event.text)

    # This live check covers both the draft and the separate formatting call.
    async with asyncio.timeout(240):
        terminal = await executor.batch_query(request=request, on_event=observe)
    assert drafts
    try:
        draft = json.loads("".join(drafts))
    except json.JSONDecodeError:
        pass
    else:
        assert not Draft202012Validator(schema).is_valid(draft), "Draft bypassed shaping"
    if translate_schema is not None:
        translate_schema.assert_called_once()
    output = json.loads(terminal.text)
    validate(instance=output, schema=schema)
    assert output == {"checks": [{"name": "ready_probe_731", "count": 3, "passed": True}]}
    assert terminal.input_tokens
    assert terminal.output_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize("pair_count", [2, 12], ids=["short-history", "long-history"])
async def test_openai_history_compaction(
    route: ResolvedModelRoute,
    filesystem: DeepAgentsFilesystemPolicy,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    pair_count: int,
) -> None:
    from deepagents.middleware import summarization

    from lightspeed_agent_core.execution_types import (
        HistoryCompressionEndEvent,
        HistoryCompressionStartEvent,
    )

    if route.route != "openai":
        pytest.skip("Live history compaction is covered on the direct OpenAI route")

    # Use the real DeepAgents trigger with a small message threshold to keep CI cheap.
    original_defaults = summarization.compute_summarization_defaults

    def defaults(model):
        return {**original_defaults(model), "trigger": ("messages", 20), "keep": ("messages", 5)}

    monkeypatch.setattr(summarization, "compute_summarization_defaults", defaults)
    history = tuple((f"What is record {i}?", f"Record {i} is archived.") for i in range(pair_count))
    executor = AgentExecutor(model_route=route, mode="chat", filesystem=filesystem)
    request = ProviderQueryOptions(
        owner_id="test-owner",
        prompt="Reply with exactly CORE_COMPACTION_OK and nothing else.",
        system_prompt="Follow the requested output format. Do not use tools.",
        max_turns=20,
        cwd=str(tmp_path),
        history=history,
    )
    async with asyncio.timeout(120), aclosing(executor.streaming_query(request=request)) as stream:
        events = [event async for event in stream]

    terminal = events[-1]
    assert isinstance(terminal, ResultEvent)
    assert terminal.text.strip() == "CORE_COMPACTION_OK"
    compression = [
        event
        for event in events
        if isinstance(event, (HistoryCompressionStartEvent, HistoryCompressionEndEvent))
    ]
    if pair_count == 2:
        assert terminal.compacted_history == history
        assert not compression
    else:
        assert terminal.compacted_history
        assert len(terminal.compacted_history) < len(history)
        assert terminal.compacted_history[-2:] == history[-2:]
        assert [event.type for event in compression] == [
            "history_compression_start",
            "history_compression_end",
        ]
        assert [event.status for event in compression] == ["started", "completed"]
        end = compression[-1]
        assert isinstance(end, HistoryCompressionEndEvent)
        assert end.duration_ms >= 0
