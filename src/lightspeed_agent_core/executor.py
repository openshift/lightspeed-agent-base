"""Public execution interface for the shared DeepAgents core."""

from __future__ import annotations

import warnings
from contextlib import aclosing
from dataclasses import replace
from typing import TYPE_CHECKING

from lightspeed_agent_core.execution_types import ChatExecutionConfig as ChatExecutionConfig
from lightspeed_agent_core.execution_types import ContinuationResponse as ContinuationResponse
from lightspeed_agent_core.execution_types import ExecutionMode as ExecutionMode
from lightspeed_agent_core.execution_types import (
    ResultEvent,
    StreamReasoningEvent,
    StreamTextEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
)
from lightspeed_agent_core.execution_types import ToolApprovalResponse as ToolApprovalResponse
from lightspeed_agent_core.interaction.pending_response import (
    InMemoryPendingResponseStore,
    ResponseSetResult,
)
from lightspeed_agent_core.interaction.tool_approval import ApprovalType
from lightspeed_agent_core.providers.deepagents import DeepAgentsProvider
from lightspeed_agent_core.providers.model_router import resolve_model_route

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable

    from lightspeed_agent_core.execution_types import (
        DeepAgentsFilesystemPolicy,
        ProviderEvent,
        ProviderQueryOptions,
    )
    from lightspeed_agent_core.interaction.pending_response import PendingResponseStore
    from lightspeed_agent_core.providers.model_config import ResolvedModelFamily
    from lightspeed_agent_core.providers.model_router import ResolvedModelRoute


class MissingResultError(RuntimeError):
    """The provider stream ended without a terminal result."""


class AgentExecutor:
    """Execute agent requests independently of chat and batch transports."""

    def __init__(
        self,
        *,
        mode: ExecutionMode,
        filesystem: DeepAgentsFilesystemPolicy,
        model_family: ResolvedModelFamily | None = None,
        model_route: ResolvedModelRoute | None = None,
        context_window: int | None = None,
        max_input_tokens: int | None = None,
        max_output_tokens: int | None = None,
        tool_output_redaction_enabled: bool = True,
        chat_config: ChatExecutionConfig | None = None,
        approval_store: PendingResponseStore[bool] | None = None,
        continuation_store: PendingResponseStore[ContinuationResponse] | None = None,
    ) -> None:
        """Configure execution from a model family or a host-validated route."""
        if model_route is None:
            if model_family is None:
                raise ValueError("Provide either model_family or model_route")
            model_route = resolve_model_route(model_family=model_family)
        elif model_family is not None:
            raise ValueError("Provide either model_family or model_route, not both")

        for name, limit in (
            ("context_window", context_window),
            ("max_input_tokens", max_input_tokens),
            ("max_output_tokens", max_output_tokens),
        ):
            if limit is not None and (type(limit) is not int or limit <= 0):
                raise ValueError(f"{name} must be a positive integer")
        # Deprecated: remove this block and the max_input_tokens parameter once
        # hosts pass context_window.
        if max_input_tokens is not None:
            if context_window is not None:
                raise ValueError("Pass context_window or max_input_tokens, not both")
            warnings.warn(
                "max_input_tokens is deprecated; pass context_window instead",
                DeprecationWarning,
                stacklevel=2,
            )
        if context_window is not None:
            if max_output_tokens is not None and max_output_tokens >= context_window:
                raise ValueError("max_output_tokens must be less than context_window")
            max_input_tokens = context_window - (max_output_tokens or 0)
        if max_output_tokens is not None:
            model_route = replace(
                model_route,
                model_parameters=replace(
                    model_route.model_parameters, max_output_tokens=max_output_tokens
                ),
            )

        # Capture setup policy separately from the per-call chat mode.
        # The host shares this store across the chat run and the reply endpoint.
        self._approval_store = approval_store
        self._continuation_store = (
            continuation_store if continuation_store is not None else InMemoryPendingResponseStore()
        )
        self._provider = DeepAgentsProvider(
            model_route=model_route,
            max_input_tokens=max_input_tokens,
            mode=mode,
            filesystem=filesystem,
            tool_output_redaction_enabled=tool_output_redaction_enabled,
            approval_type=chat_config.approval_type if chat_config else ApprovalType.NEVER,
            approval_timeout_seconds=chat_config.approval_timeout_seconds if chat_config else 600,
            approval_store=approval_store,
            continuation_store=self._continuation_store,
            continuation_timeout_seconds=chat_config.continuation_timeout_seconds
            if chat_config
            else 600,
        )
        self.captures_native_tool_spans = self._provider.captures_native_tool_spans

    def submit_interaction_response(
        self,
        *,
        request_id: str,
        owner_id: str,
        response: ToolApprovalResponse | ContinuationResponse,
    ) -> ResponseSetResult:
        """Submit a decision using the host-authenticated owner ID."""
        # Separate stores prevent a response from resolving the other workflow.
        if isinstance(response, ToolApprovalResponse) and self._approval_store is not None:
            return self._approval_store.resolve(
                request_id=request_id,
                owner_id=owner_id,
                response=response is ToolApprovalResponse.APPROVE,
            )
        if isinstance(response, ContinuationResponse):
            return self._continuation_store.resolve(
                request_id=request_id, owner_id=owner_id, response=response
            )
        return ResponseSetResult.NOT_FOUND

    async def streaming_query(
        self, *, request: ProviderQueryOptions, streaming: bool = True
    ) -> AsyncGenerator[ProviderEvent, None]:
        """Stream events with the public event discriminators."""
        from langgraph.checkpoint.memory import InMemorySaver

        if streaming and not request.owner_id:
            raise ValueError("Streaming queries require an owner_id")

        checkpointer = InMemorySaver() if streaming else None
        async with aclosing(
            self._provider.query(options=request, streaming=streaming, checkpointer=checkpointer)
        ) as stream:
            async for event in stream:
                if isinstance(event, ThinkingDeltaEvent):
                    yield StreamReasoningEvent(thinking=event.thinking)
                elif isinstance(event, TextDeltaEvent):
                    yield StreamTextEvent(text=event.text)
                else:
                    yield event

    async def batch_query(
        self,
        *,
        request: ProviderQueryOptions,
        on_event: Callable[[ProviderEvent], None] | None = None,
    ) -> ResultEvent:
        """Collect the terminal result and optionally report each event in order."""
        result = None
        async with aclosing(self.streaming_query(request=request, streaming=False)) as stream:
            async for event in stream:
                if on_event is not None:
                    on_event(event)
                if isinstance(event, ResultEvent):
                    result = event
        if result is None:
            raise MissingResultError("Agent stream ended without a terminal result")
        return result
