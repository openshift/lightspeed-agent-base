"""Generation spans and usage callbacks for the DeepAgents provider."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping
from contextlib import suppress
from typing import TYPE_CHECKING, Any
from uuid import UUID

from opentelemetry.context import Context
from opentelemetry.trace import Span, SpanKind, StatusCode

from lightspeed_agent_core.execution_types import (
    DeepAgentsFilesystemPolicy as DeepAgentsFilesystemPolicy,
)
from lightspeed_agent_core.execution_types import (
    ToolResultEvent,
    stringify,
)
from lightspeed_agent_core.providers.token_usage import (
    InvocationUsage,
    MainCallSnapshot,
    message_from_response,
    model_name_from_message,
    peak_input_tokens_from_main_calls,
    reasoning_tokens_from_usage,
    tool_tokens_from_main_calls,
)
from lightspeed_agent_core.telemetry.audit import _set_tool_payload
from lightspeed_agent_core.telemetry.metrics import tool_duration
from lightspeed_agent_core.telemetry.tracing import (
    get_tracer,
    set_json_span_attribute,
    span_correlation,
    start_generation_span,
)

if TYPE_CHECKING:
    from lightspeed_agent_core.providers.model_router import ResolvedModelRoute

logger = logging.getLogger("lightspeed_agentic.providers.deepagents")


def _content_block_value(block: Any, name: str) -> Any:
    if isinstance(block, Mapping):
        return block.get(name)
    return getattr(block, name, None)


def _generation_parts(message: Any, *, partial: bool = False) -> list[dict[str, Any]]:
    """Map observed chat content blocks to ordered GenAI output parts."""
    content_blocks = getattr(message, "content_blocks", None)
    parts: list[dict[str, Any]] = []
    for block in content_blocks or []:
        block_type = _content_block_value(block, "type")
        if block_type == "text":
            text = _content_block_value(block, "text")
            if text is not None:
                parts.append({"type": "text", "content": text})
        elif block_type == "reasoning":
            reasoning = _content_block_value(block, "reasoning")
            if reasoning is not None:
                parts.append({"type": "reasoning", "content": reasoning})
        elif block_type == "non_standard":
            # ChatAnthropicVertex lacks the provider tag used by LangChain's
            # standard translator. Retain its observed native thinking text.
            native = _content_block_value(block, "value")
            if _content_block_value(native, "type") == "thinking":
                thinking = _content_block_value(native, "thinking")
                if thinking is not None:
                    parts.append({"type": "reasoning", "content": thinking})
        elif block_type == "tool_call":
            part: dict[str, Any] = {"type": "tool_call"}
            for source, target in (("id", "id"), ("name", "name"), ("args", "arguments")):
                value = _content_block_value(block, source)
                if value is not None and (target != "id" or value != ""):
                    part[target] = value
            parts.append(part)
        elif block_type == "tool_call_chunk":
            part = {"type": "tool_call_chunk"}
            for key in ("id", "name", "args", "index"):
                value = _content_block_value(block, key)
                if value is not None:
                    part[key] = value
            parts.append(part)

    content = getattr(message, "content", None)
    if not content_blocks and isinstance(content, str):
        parts.append({"type": "text", "content": content})
    # Some streamed reasoning responses expose complete calls only in tool_calls.
    recorded_ids = {part.get("id") for part in parts if part["type"] == "tool_call"}
    for call in () if partial else getattr(message, "tool_calls", None) or []:
        call_id = _content_block_value(call, "id")
        name = _content_block_value(call, "name")
        arguments = _content_block_value(call, "args")
        if call_id and call_id not in recorded_ids and name and isinstance(arguments, dict):
            parts.append({"type": "tool_call", "id": call_id, "name": name, "arguments": arguments})
            recorded_ids.add(call_id)
    return parts


def _generation_metadata_value(
    generations: list[tuple[Any, Any]],
    *keys: str,
    llm_output: Any = None,
) -> Any:
    for generation, message in generations:
        for metadata in (
            getattr(message, "response_metadata", None),
            getattr(generation, "generation_info", None),
        ):
            if isinstance(metadata, Mapping):
                for key in keys:
                    value = metadata.get(key)
                    if value is not None:
                        return value
    if isinstance(llm_output, Mapping):
        for key in keys:
            value = llm_output.get(key)
            if value is not None:
                return value
    return None


def _is_error_metadata_only(message: Any) -> bool:
    metadata = getattr(message, "response_metadata", None)
    return (
        isinstance(metadata, Mapping)
        and any(key in metadata for key in ("body", "headers", "status_code", "request_id"))
        and getattr(message, "content", None) == ""
        and not getattr(message, "content_blocks", None)
        and not getattr(message, "tool_calls", None)
    )


def _record_generation_result(
    span: Span,
    response: Any,
    *,
    partial: bool = False,
) -> None:
    """Record only output, metadata, and usage exposed by this SDK result."""
    generations: list[tuple[Any, Any]] = []
    llm_output = getattr(response, "llm_output", None)
    output_messages: list[dict[str, Any]] = []
    for prompt_index, choices in enumerate(getattr(response, "generations", None) or []):
        if partial and prompt_index > 0:
            break
        for generation in choices:
            message = getattr(generation, "message", None)
            if message is not None and not (partial and _is_error_metadata_only(message)):
                generations.append((generation, message))
                output_messages.append(
                    {"role": "assistant", "parts": _generation_parts(message, partial=partial)}
                )

    if output_messages:
        set_json_span_attribute(span, "gen_ai.output.messages", output_messages)

    for attribute, keys in (
        ("gen_ai.response.model", ("model", "model_name")),
        ("gen_ai.response.id", ("id", "response_id")),
    ):
        value = _generation_metadata_value(
            generations,
            *keys,
            llm_output=llm_output,
        )
        if value is not None:
            span.set_attribute(attribute, value)

    finish_reasons: list[str] = []
    for generation, message in generations:
        reason = _generation_metadata_value([(generation, message)], "stop_reason", "finish_reason")
        if reason is not None:
            finish_reasons.append(str(reason))
    if not finish_reasons:
        reason = _generation_metadata_value(
            [],
            "stop_reason",
            "finish_reason",
            llm_output=llm_output,
        )
        if reason is not None:
            finish_reasons.append(str(reason))
    if finish_reasons:
        span.set_attribute("gen_ai.response.finish_reasons", finish_reasons)

    usage_attributes = (
        ("input_tokens", "gen_ai.usage.input_tokens"),
        ("output_tokens", "gen_ai.usage.output_tokens"),
    )
    for key, attribute in usage_attributes:
        for _generation, message in generations:
            usage = getattr(message, "usage_metadata", None)
            if isinstance(usage, Mapping) and (value := usage.get(key)) is not None:
                span.set_attribute(attribute, value)
                break

    for _generation, message in generations:
        usage = getattr(message, "usage_metadata", None)
        details = usage.get("output_token_details") if isinstance(usage, Mapping) else None
        if isinstance(details, Mapping) and (value := details.get("reasoning")) is not None:
            span.set_attribute("gen_ai.usage.reasoning.output_tokens", value)
            break


def _usage_log_fields(usage: Any) -> tuple[Any, Any, Any]:
    """Input, output and reasoning fields; unknown values are never zero-filled."""
    if not isinstance(usage, Mapping):
        return ("not_reported", "not_reported", "not_reported")
    reasoning = reasoning_tokens_from_usage(usage)
    return (
        int(usage.get("input_tokens", 0) or 0),
        int(usage.get("output_tokens", 0) or 0),
        "not_reported" if reasoning is None else reasoning,
    )


def _create_generation_callback(
    model_route: ResolvedModelRoute,
    parent_context: Context,
    *,
    main_name: str | None,
    usage: InvocationUsage | None = None,
) -> Any:
    """Capture model generations and redacted tool executions."""
    from langchain_core.callbacks import AsyncCallbackHandler

    class AuxiliaryCallCounter(AsyncCallbackHandler):
        async def on_chat_model_start(self, serialized: Any, messages: Any, **kwargs: Any) -> None:
            del serialized, messages
            counter.record_model_start(kwargs["run_id"], main=False)

    class GenerationCallback(AsyncCallbackHandler):
        auxiliary_counter: AuxiliaryCallCounter

        def __init__(self) -> None:
            super().__init__()
            self._spans: dict[UUID, Span] = {}
            self._tool_spans: dict[UUID, tuple[Span, float, str, str | None]] = {}
            self._parent_context = parent_context
            self._model = model_route.model
            self._provider = model_route.telemetry_provider
            self._main_name = main_name
            self.main_model_calls = 0
            self.auxiliary_model_calls = 0
            self._counted_model_starts: set[UUID] = set()
            self._owner_loop: asyncio.AbstractEventLoop | None = None
            # Synchronous construction defers binding to the first model start.
            with suppress(RuntimeError):
                self._owner_loop = asyncio.get_running_loop()
            self._usage = usage or InvocationUsage(route_model=model_route.model)
            self._pending_main_messages: dict[UUID, tuple[Any, ...]] = {}

        @property
        def main_calls(self) -> list[MainCallSnapshot]:
            """Main-agent call snapshots retained on the invocation collector."""
            return self._usage.main_calls

        @property
        def tool_tokens(self) -> int | None:
            """Estimated input tokens from appended tool results (includes skills)."""
            return tool_tokens_from_main_calls(self.main_calls)

        @property
        def peak_input_tokens(self) -> int | None:
            """Largest single main-agent call input, ``None`` without main calls."""
            return peak_input_tokens_from_main_calls(self.main_calls)

        def _is_main_call(self, tags: list[str], metadata: dict[str, Any]) -> bool:
            return (
                metadata.get("lc_agent_name") == self._main_name
                and "nostream" not in tags
                and "stop_finalization" not in tags
                and metadata.get("lc_source") != "summarization"
            )

        def _logs_turn(self, tags: list[str], metadata: dict[str, Any]) -> bool:
            """Structured-output shaping contributes totals but is not a main turn."""
            return self._is_main_call(tags, metadata) and "structured_output" not in tags

        def _record_main_call(self, messages: tuple[Any, ...], response: Any) -> None:
            message = message_from_response(response)
            usage = getattr(message, "usage_metadata", None)
            model = model_name_from_message(message, self._model)
            input_tokens, output_tokens, reasoning = _usage_log_fields(usage)
            logger.info(
                "[provider:usage] input_tokens=%s output_tokens=%s reasoning_tokens=%s model=%s",
                input_tokens,
                output_tokens,
                reasoning,
                model,
            )
            if isinstance(usage, Mapping):
                self._usage.record_main_call(messages, response)

        def record_model_start(self, run_id: UUID, *, main: bool) -> None:
            current_loop = asyncio.get_running_loop()
            if self._owner_loop is None:
                self._owner_loop = current_loop
            elif current_loop is not self._owner_loop:
                self._owner_loop.call_soon_threadsafe(
                    lambda: self.record_model_start(run_id, main=main)
                )
                return
            if run_id in self._counted_model_starts:
                return
            self._counted_model_starts.add(run_id)
            if main:
                self.main_model_calls += 1
            else:
                self.auxiliary_model_calls += 1

        async def on_chat_model_start(
            self,
            serialized: dict[str, Any],
            messages: list[list[Any]],
            *,
            run_id: UUID,
            parent_run_id: UUID | None = None,
            tags: list[str] | None = None,
            metadata: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> None:
            del serialized, parent_run_id, kwargs
            tags = tags or []
            metadata = metadata or {}
            is_main = self._is_main_call(tags, metadata)
            is_turn = self._logs_turn(tags, metadata)
            self.record_model_start(run_id, main=is_turn)
            if is_turn and messages:
                self._pending_main_messages[run_id] = tuple(messages[0])
            span = start_generation_span(
                "chat",
                self._model,
                self._provider,
                parent_context=self._parent_context,
                auxiliary=not is_main,
            )
            self._spans[run_id] = span

        last_main_reply_text = ""

        async def on_llm_end(
            self,
            response: Any,
            *,
            run_id: UUID,
            **kwargs: Any,
        ) -> None:
            del kwargs
            messages = self._pending_main_messages.pop(run_id, None)
            if messages is not None:
                self._record_main_call(messages, response)
                message = message_from_response(response)
                text = getattr(message, "text", "")
                if isinstance(text, str) and text.strip():
                    self.last_main_reply_text = text[:16000]
            span = self._spans.pop(run_id, None)
            if span is None:
                return
            try:
                _record_generation_result(span, response)
            finally:
                span.end()

        async def on_llm_error(
            self,
            error: BaseException,
            *,
            run_id: UUID,
            **kwargs: Any,
        ) -> None:
            from langchain_core.outputs import LLMResult

            messages = self._pending_main_messages.pop(run_id, None)
            span = self._spans.pop(run_id, None)
            response = kwargs.get("response")
            if messages is not None:
                message = message_from_response(response)
                message_usage = getattr(message, "usage_metadata", None)
                input_tokens, output_tokens, reasoning = _usage_log_fields(message_usage)
                logger.info(
                    "[provider:usage] input_tokens=%s output_tokens=%s reasoning_tokens=%s "
                    "model=%s partial=true error_type=%s",
                    input_tokens,
                    output_tokens,
                    reasoning,
                    model_name_from_message(message, self._model),
                    type(error).__name__,
                )
                if isinstance(message_usage, Mapping):
                    self._usage.on_llm_error(error, run_id=run_id, response=response)
            if span is None:
                return
            try:
                if isinstance(response, LLMResult):
                    _record_generation_result(span, response, partial=True)
            finally:
                try:
                    span.set_attribute("error.type", type(error).__name__)
                    span.set_status(StatusCode.ERROR)
                finally:
                    span.end()

        async def on_tool_start(
            self,
            serialized: dict[str, Any],
            input_str: str,
            *,
            run_id: UUID,
            inputs: dict[str, Any] | None = None,
            tool_call_id: str | None = None,
            **kwargs: Any,
        ) -> None:
            del kwargs
            name = serialized.get("name") or "unknown"
            attributes = {
                **span_correlation(self._parent_context),
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": name,
                "gen_ai.tool.type": "function",
                "gen_ai.provider.name": self._provider,
            }
            if tool_call_id:
                attributes["gen_ai.tool.call.id"] = tool_call_id
            span = get_tracer().start_span(
                f"execute_tool {name}",
                kind=SpanKind.INTERNAL,
                context=self._parent_context,
                attributes=attributes,
            )
            _set_tool_payload(
                span,
                "gen_ai.tool.call.arguments",
                stringify(inputs) if inputs is not None else input_str,
            )
            self._tool_spans[run_id] = (span, time.monotonic(), name, tool_call_id)

        async def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
            # The middleware hands off the sanitized ToolMessage after this callback.
            del output, run_id, kwargs

        async def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
            del kwargs
            if isinstance(error, asyncio.CancelledError):
                # Invocation cleanup closes unfinished tools without duration evidence.
                return
            entry = self._tool_spans.pop(run_id, None)
            if entry is None:
                return
            span, start, name, _call_id = entry
            try:
                span.set_attribute("error.type", type(error).__name__)
                span.set_status(StatusCode.ERROR)
                tool_duration.labels(gen_ai_tool_name=name).observe(time.monotonic() - start)
            finally:
                span.end()

        def record_tool_result(self, tool_name: str, result: ToolResultEvent) -> None:
            matches = [
                (run_id, entry)
                for run_id, entry in self._tool_spans.items()
                if entry[2] == tool_name
                and (entry[3] == result.call_id if result.call_id else True)
            ]
            if len(matches) != 1:
                return
            run_id, (span, start, name, _call_id) = matches[0]
            self._tool_spans.pop(run_id)
            try:
                _set_tool_payload(span, "gen_ai.tool.call.result", result.output)
                if result.redacted:
                    span.set_attribute("lightspeed.tool_output.redacted", True)
                    span.set_attribute(
                        "lightspeed.tool_output.redacted_count", result.redacted_count
                    )
                    set_json_span_attribute(
                        span,
                        "lightspeed.tool_output.redaction_counts",
                        result.redaction_counts,
                    )
                if result.error_type:
                    span.set_attribute("error.type", result.error_type)
                    span.set_status(StatusCode.ERROR)
                tool_duration.labels(gen_ai_tool_name=name).observe(time.monotonic() - start)
            finally:
                span.end()

        def close_open(self, error_type: str) -> None:
            while self._tool_spans:
                _run_id, (span, _start, _name, _call_id) = self._tool_spans.popitem()
                span.set_attribute("error.type", "missing_tool_result")
                span.set_status(StatusCode.ERROR)
                span.end()
            while self._spans:
                _run_id, span = self._spans.popitem()
                span.set_attribute("error.type", error_type)
                span.set_status(StatusCode.ERROR)
                span.end()

    counter = GenerationCallback()
    counter.auxiliary_counter = AuxiliaryCallCounter()
    return counter
