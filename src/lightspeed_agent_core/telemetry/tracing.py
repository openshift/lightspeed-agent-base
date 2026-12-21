"""Span helpers that use the host process's OpenTelemetry provider."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.context import Context, create_key, get_value, set_value
from opentelemetry.trace import Span, SpanKind
from opentelemetry.util.types import AttributeValue

_TRACER_NAME = "lightspeed_agentic"
AUXILIARY_GENERATION_ATTRIBUTE = "lightspeed.generation.auxiliary"
_CORRELATION_KEY = create_key("lightspeed.span.correlation")
_AUXILIARY_ALIAS_KEY = create_key("lightspeed.generation.auxiliary_alias")


def with_span_correlation(
    context: Context,
    attributes: Mapping[str, AttributeValue],
    *,
    auxiliary_generation_alias: str | None = None,
) -> Context:
    """Supply host-selected correlation without copying parent span attributes."""
    context = set_value(_CORRELATION_KEY, dict(attributes), context)
    return set_value(_AUXILIARY_ALIAS_KEY, auxiliary_generation_alias, context)


def span_correlation(context: Context | None) -> dict[str, AttributeValue]:
    """Return a copy of explicitly scoped host attributes."""
    attributes = get_value(_CORRELATION_KEY, context)
    return dict(attributes) if isinstance(attributes, dict) else {}


def get_tracer() -> trace.Tracer:
    """Get a tracer instance for creating spans."""
    return trace.get_tracer(_TRACER_NAME)


@contextmanager
def observe_invocation(
    model: str,
    *,
    parent_context: Context | None = None,
    correlation: Mapping[str, AttributeValue] | None = None,
    auxiliary_generation_alias: str | None = None,
    prompt: str | None = None,
    system_prompt: str | None = None,
    output_json: bool = False,
) -> Iterator[tuple[Span, Context]]:
    """Manage an invocation span without making it current in the caller.

    Hosts activate the returned context while running the agent. Hosts own
    error and export policy.

    Service calls this from ``agent_stream._observed_query_events`` for both
    streaming and batch execution. It inherits ``request.lifecycle`` and
    passes the conversation ID without capturing content.

    Sandbox calls this from ``run_agent.observe_batch``. It passes the
    operator trace context, run ID, phase, prompt, and system instructions.
    Sandbox records terminal output separately with ``record_invocation_output``.
    """
    attributes: dict[str, AttributeValue] = {
        **(correlation or {}),
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.request.model": model,
    }
    if output_json:
        attributes["gen_ai.output.type"] = "json"
    span = get_tracer().start_span(
        "invoke_agent", kind=SpanKind.INTERNAL, context=parent_context, attributes=attributes
    )
    try:
        invocation_context = with_span_correlation(
            trace.set_span_in_context(span, parent_context),
            correlation or {},
            auxiliary_generation_alias=auxiliary_generation_alias,
        )
        if prompt is not None:
            set_json_span_attribute(
                span,
                "gen_ai.input.messages",
                [{"role": "user", "parts": [{"type": "text", "content": prompt}]}],
            )
        if system_prompt is not None:
            set_json_span_attribute(
                span, "gen_ai.system_instructions", [{"type": "text", "content": system_prompt}]
            )
        yield span, invocation_context
    finally:
        span.end()


def record_invocation_output(span: Span, text: str) -> None:
    """Record terminal agent output when the host permits content capture."""
    set_json_span_attribute(
        span,
        "gen_ai.output.messages",
        [{"role": "assistant", "parts": [{"type": "text", "content": text}]}],
    )


def record_invocation_usage(
    span: Span,
    *,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    reasoning_tokens: int | None = None,
) -> None:
    """Set reported aggregate usage, omitting unreported counters."""
    if not span.is_recording():
        return
    for key, value in (
        ("gen_ai.usage.input_tokens", input_tokens),
        ("gen_ai.usage.output_tokens", output_tokens),
        ("gen_ai.usage.reasoning.output_tokens", reasoning_tokens),
    ):
        if value is not None:
            span.set_attribute(key, value)


def start_generation_span(
    operation: str,
    model: str,
    provider: str,
    *,
    parent_context: Context,
    auxiliary: bool = False,
) -> Span:
    """Start a model generation without changing the active SDK/log context."""
    attributes: dict[str, AttributeValue] = {
        **span_correlation(parent_context),
        "gen_ai.operation.name": operation,
        "gen_ai.request.model": model,
        "gen_ai.provider.name": provider,
    }
    if auxiliary:
        attributes[AUXILIARY_GENERATION_ATTRIBUTE] = True
        alias = get_value(_AUXILIARY_ALIAS_KEY, parent_context)
        if isinstance(alias, str) and alias:
            attributes.setdefault(alias, True)
    return get_tracer().start_span(
        f"{operation} {model}",
        kind=SpanKind.CLIENT,
        context=parent_context,
        attributes=attributes,
    )


def set_json_span_attribute(span: Span, name: str, value: object) -> None:
    """Set a span attribute to compact UTF-8-safe JSON when recording."""
    if span.is_recording():
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        span.set_attribute(
            name,
            encoded.encode("utf-8", errors="backslashreplace").decode("utf-8"),
        )
