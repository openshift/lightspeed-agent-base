"""Test the GenAI invocation span shared by chat and batch hosts."""

import json
from typing import Any

import pytest
from opentelemetry import context, trace
from opentelemetry.trace import SpanKind

from lightspeed_agent_core.telemetry import tracing


def test_observe_invocation_preserves_parent_and_child_correlation(span_exporter: Any) -> None:
    """A host parent's trace and supplied IDs reach the SDK generation."""
    tracer = trace.get_tracer(__name__)
    with (
        tracer.start_as_current_span("host") as host,
        tracing.observe_invocation(
            "model", correlation={"gen_ai.conversation.id": "conversation"}
        ) as (invocation, invocation_context),
    ):
        assert trace.get_current_span() is host
        child = tracing.start_generation_span(
            "chat", "model", "openai", parent_context=invocation_context
        )
        child.end()
        tracing.record_invocation_usage(invocation, input_tokens=0, output_tokens=6)

    generation, agent, parent = span_exporter.get_finished_spans()
    assert agent.name == "invoke_agent"
    assert agent.kind is SpanKind.INTERNAL
    assert agent.parent == parent.context
    assert generation.parent == agent.context
    assert generation.attributes["gen_ai.conversation.id"] == "conversation"
    assert agent.attributes == {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.request.model": "model",
        "gen_ai.conversation.id": "conversation",
        "gen_ai.usage.input_tokens": 0,
        "gen_ai.usage.output_tokens": 6,
    }


def test_observe_invocation_records_opted_in_content(span_exporter: Any) -> None:
    """Explicit empty content is not missing on a schema-shaped invocation."""
    tracer = trace.get_tracer(__name__)
    with tracer.start_span("operator") as operator:
        parent = trace.set_span_in_context(operator, context.Context())
        with tracing.observe_invocation(
            "model",
            parent_context=parent,
            prompt="question",
            system_prompt="",
            output_json=True,
        ) as (invocation, _):
            tracing.record_invocation_output(invocation, "")

    agent, operator_span = span_exporter.get_finished_spans()
    assert agent.parent == operator_span.context
    assert agent.attributes["gen_ai.output.type"] == "json"
    assert json.loads(agent.attributes["gen_ai.input.messages"]) == [
        {"role": "user", "parts": [{"type": "text", "content": "question"}]}
    ]
    assert json.loads(agent.attributes["gen_ai.system_instructions"]) == [
        {"type": "text", "content": ""}
    ]
    assert json.loads(agent.attributes["gen_ai.output.messages"]) == [
        {"role": "assistant", "parts": [{"type": "text", "content": ""}]}
    ]


def test_observe_invocation_ends_on_error_without_recording_exception(span_exporter: Any) -> None:
    """Caller errors still close the span without exposing an exception payload."""
    with pytest.raises(RuntimeError, match="failure"), tracing.observe_invocation("model"):
        raise RuntimeError("failure")

    (agent,) = span_exporter.get_finished_spans()
    assert not agent.events
