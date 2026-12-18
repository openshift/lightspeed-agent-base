"""Offline contract tests for the shared execution collector."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing
from pathlib import Path
from typing import Any
from unittest.mock import ANY, AsyncMock, Mock

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from lightspeed_agent_core.execution_types import (
    ExecutionMode,
    ProviderEvent,
    ProviderQueryOptions,
    ResultEvent,
    StreamTextEvent,
    TextDeltaEvent,
)
from lightspeed_agent_core.executor import AgentExecutor
from lightspeed_agent_core.providers.model_config import ResolvedModelFamily
from tests.helpers import TEST_FILESYSTEM, make_model_route


@pytest.mark.parametrize("mode", ["batch", "chat"])
def test_constructor_routes_without_mode_and_forwards_policy(
    monkeypatch: pytest.MonkeyPatch, mode: ExecutionMode
) -> None:
    family = ResolvedModelFamily("openai", (), hosting="openai", model="test-model")
    model_factory = Mock()
    route = make_model_route(model_factory)
    resolver = Mock(return_value=route)
    provider_constructor = Mock()
    monkeypatch.setattr("lightspeed_agent_core.executor.resolve_model_route", resolver)
    monkeypatch.setattr("lightspeed_agent_core.executor.DeepAgentsProvider", provider_constructor)

    AgentExecutor(
        model_family=family,
        mode=mode,
        filesystem=TEST_FILESYSTEM,
        tool_output_redaction_enabled=False,
    )

    resolver.assert_called_once_with(model_family=family)
    provider_constructor.assert_called_once_with(
        model_route=route,
        max_input_tokens=None,
        mode=mode,
        filesystem=TEST_FILESYSTEM,
        tool_output_redaction_enabled=False,
        approval_type="never",
        approval_timeout_seconds=600,
        approval_store=None,
        continuation_store=ANY,
        continuation_timeout_seconds=600,
    )
    model_factory.assert_not_called()


@pytest.mark.asyncio
async def test_validated_route_reuses_provider_stream(
    monkeypatch: pytest.MonkeyPatch, query: ProviderQueryOptions
) -> None:
    result = ResultEvent(text="answer")

    async def stream() -> AsyncGenerator[ProviderEvent, None]:
        yield TextDeltaEvent(text="answer")
        yield result

    route = make_model_route(Mock())
    provider = Mock(name="underlying provider", captures_native_tool_spans=True)
    provider.query.return_value = stream()
    constructor = Mock(return_value=provider)
    resolver = Mock(side_effect=AssertionError("route was already validated"))
    monkeypatch.setattr("lightspeed_agent_core.executor.DeepAgentsProvider", constructor)
    monkeypatch.setattr("lightspeed_agent_core.executor.resolve_model_route", resolver)

    executor = AgentExecutor(model_route=route, mode="batch", filesystem=TEST_FILESYSTEM)

    assert executor.captures_native_tool_spans is True
    assert [event async for event in executor.streaming_query(request=query)][-1] is result
    constructor.assert_called_once_with(
        model_route=route,
        max_input_tokens=None,
        mode="batch",
        filesystem=TEST_FILESYSTEM,
        tool_output_redaction_enabled=True,
        approval_type="never",
        approval_timeout_seconds=600,
        approval_store=None,
        continuation_store=ANY,
        continuation_timeout_seconds=600,
    )
    resolver.assert_not_called()
    provider.query.assert_called_once_with(options=query, streaming=True, checkpointer=ANY)


def test_executor_rejects_invalid_mode() -> None:
    route = make_model_route(Mock())
    with pytest.raises(ValueError, match="Unsupported execution mode"):
        AgentExecutor(model_route=route, mode="typo", filesystem=TEST_FILESYSTEM)  # type: ignore[arg-type]


class FakeExecutor(AgentExecutor):
    """Supply a scripted event stream without constructing a provider or model."""

    def __init__(self, events: list[ProviderEvent], error: Exception | None = None) -> None:
        self.events = events
        self.error = error

    async def streaming_query(
        self, *, request: ProviderQueryOptions, streaming: bool = True
    ) -> AsyncGenerator[ProviderEvent, None]:
        assert streaming is False
        self.request = request
        for event in self.events:
            yield event
        if self.error is not None:
            raise self.error


@pytest.fixture
def query() -> ProviderQueryOptions:
    return ProviderQueryOptions(
        prompt="query", system_prompt="", max_turns=1, cwd=".", owner_id="test-owner"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
async def test_streaming_query_preserves_public_discriminators(
    monkeypatch: pytest.MonkeyPatch, query: ProviderQueryOptions, *, streaming: bool
) -> None:
    from lightspeed_agent_core.execution_types import TextDeltaEvent, ThinkingDeltaEvent

    result = ResultEvent(text="answer")
    closed = False

    async def provider_stream() -> AsyncGenerator[ProviderEvent, None]:
        nonlocal closed
        try:
            yield TextDeltaEvent(text="answer")
            yield ThinkingDeltaEvent(thinking="reasoning")
            yield result
        finally:
            closed = True

    provider = Mock()
    provider.query.side_effect = lambda **_: provider_stream()
    monkeypatch.setattr(
        "lightspeed_agent_core.executor.DeepAgentsProvider", Mock(return_value=provider)
    )
    executor = AgentExecutor(
        model_family=ResolvedModelFamily("openai", (), hosting="openai", model="test-model"),
        mode="chat",
        filesystem=TEST_FILESYSTEM,
    )

    async with aclosing(executor.streaming_query(request=query, streaming=streaming)) as stream:
        text, thinking, terminal = await anext(stream), await anext(stream), await anext(stream)
        assert text.type == "text"
        assert text.text == "answer"
        assert thinking.type == "reasoning"
        assert thinking.thinking == "reasoning"
        assert terminal is result
        assert not closed
    assert closed
    from langgraph.checkpoint.memory import InMemorySaver

    provider.query.assert_called_once_with(
        options=query, streaming=streaming, checkpointer=ANY if streaming else None
    )
    if streaming:
        assert isinstance(provider.query.call_args.kwargs["checkpointer"], InMemorySaver)


@pytest.mark.asyncio
async def test_batch_returns_stream_result_unchanged(query: ProviderQueryOptions) -> None:
    result = ResultEvent(
        text="answer",
        input_tokens=7,
        output_tokens=3,
        step_limit_recovered=True,
        compacted_history=(("earlier query", "summary"),),
    )
    executor = FakeExecutor([TextDeltaEvent(text="answer"), result])
    # Identity ensures the collector preserves all terminal metadata, not just text.
    assert await executor.batch_query(request=query) is result
    assert executor.request is query


@pytest.mark.asyncio
async def test_batch_propagates_stream_error(query: ProviderQueryOptions) -> None:
    error = RuntimeError("step limit reached")
    executor = FakeExecutor([TextDeltaEvent(text="partial")], error)
    with pytest.raises(RuntimeError) as raised:
        await executor.batch_query(request=query)
    assert raised.value is error


@pytest.mark.asyncio
async def test_batch_requires_terminal_result(query: ProviderQueryOptions) -> None:
    executor = FakeExecutor([TextDeltaEvent(text="partial")])
    with pytest.raises(RuntimeError, match="without a terminal result"):
        await executor.batch_query(request=query)


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [False, True], ids=["complete", "disconnect"])
async def test_chat_streams_before_completion_and_closes_model_client(
    tmp_path: Path, *, disconnect: bool
) -> None:
    release_model = asyncio.Event()
    client = Mock(aclose=AsyncMock())

    class PausedChatModel(FakeListChatModel):
        def bind_tools(self, *_args: Any, **_kwargs: Any) -> Any:
            return self

        async def _astream(
            self, *_args: Any, **_kwargs: Any
        ) -> AsyncGenerator[ChatGenerationChunk, None]:
            yield ChatGenerationChunk(message=AIMessageChunk(content="Hello"))
            await release_model.wait()
            yield ChatGenerationChunk(message=AIMessageChunk(content=" world"))

    model = PausedChatModel(responses=["unused"])
    model.__dict__["_async_client"] = client
    executor = AgentExecutor(
        model_route=make_model_route(Mock(return_value=model)),
        mode="chat",
        filesystem=TEST_FILESYSTEM,
    )
    request = ProviderQueryOptions(
        owner_id="test-owner",
        prompt="Say hello",
        system_prompt="Be brief.",
        cwd=str(tmp_path),
        max_turns=20,
        tool_output_inspection_enabled=False,
    )

    async with asyncio.timeout(5), aclosing(executor.streaming_query(request=request)) as stream:
        async for event in stream:
            if isinstance(event, StreamTextEvent):
                assert event.text == "Hello"
                client.aclose.assert_not_awaited()
                break
            assert not isinstance(event, ResultEvent), "Expected text before the terminal result"
        else:
            pytest.fail("Chat did not stream text while the model was paused")

        if not disconnect:
            release_model.set()
            remaining = [event async for event in stream]
            assert [event.text for event in remaining if isinstance(event, StreamTextEvent)] == [
                " world"
            ]
            assert isinstance(remaining[-1], ResultEvent)
            assert remaining[-1].text == "Hello world"
            assert sum(isinstance(event, ResultEvent) for event in remaining) == 1

    client.aclose.assert_awaited_once_with()


@pytest.mark.parametrize(
    ("window", "output_limit", "input_limit"),
    [(2000, None, 2000), (None, 100, None), (2000, 100, 1900)],
)
def test_optional_token_overrides(
    monkeypatch: pytest.MonkeyPatch,
    window: int | None,
    output_limit: int | None,
    input_limit: int | None,
) -> None:
    provider = Mock()
    monkeypatch.setattr("lightspeed_agent_core.executor.DeepAgentsProvider", provider)
    route = make_model_route(Mock())
    original = route.model_parameters.max_output_tokens
    AgentExecutor(
        mode="chat",
        filesystem=TEST_FILESYSTEM,
        model_route=route,
        context_window=window,
        max_output_tokens=output_limit,
    )
    kwargs = provider.call_args.kwargs
    assert kwargs["max_input_tokens"] == input_limit
    assert kwargs["model_route"].model_parameters.max_output_tokens == (output_limit or original)
    assert route.model_parameters.max_output_tokens == original


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"context_window": 0}, "context_window must be a positive integer"),
        ({"max_output_tokens": -1}, "max_output_tokens must be a positive integer"),
        (
            {"context_window": 100, "max_output_tokens": 100},
            "max_output_tokens must be less than context_window",
        ),
        (
            {"context_window": 100, "max_output_tokens": 200},
            "max_output_tokens must be less than context_window",
        ),
    ],
)
def test_invalid_token_overrides(kwargs: dict[str, int], message: str) -> None:
    route = make_model_route(Mock())
    with pytest.raises(ValueError, match=message):
        AgentExecutor(mode="chat", filesystem=TEST_FILESYSTEM, model_route=route, **kwargs)


# Deprecated max_input_tokens: delete these tests with the parameter.
@pytest.mark.parametrize("output_limit", [None, 100])
def test_deprecated_max_input_tokens_is_passed_unchanged(
    monkeypatch: pytest.MonkeyPatch, output_limit: int | None
) -> None:
    provider = Mock()
    monkeypatch.setattr("lightspeed_agent_core.executor.DeepAgentsProvider", provider)
    with pytest.warns(DeprecationWarning, match="pass context_window instead"):
        AgentExecutor(
            mode="chat",
            filesystem=TEST_FILESYSTEM,
            model_route=make_model_route(Mock()),
            max_input_tokens=2000,
            max_output_tokens=output_limit,
        )
    assert provider.call_args.kwargs["max_input_tokens"] == 2000


def test_deprecated_max_input_tokens_rejects_context_window() -> None:
    with pytest.raises(ValueError, match="Pass context_window or max_input_tokens, not both"):
        AgentExecutor(
            mode="chat",
            filesystem=TEST_FILESYSTEM,
            model_route=make_model_route(Mock()),
            context_window=4000,
            max_input_tokens=2000,
        )
