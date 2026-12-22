"""Shared query inputs, normalized events, and execution errors."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from lightspeed_agent_core.interaction.tool_approval import ApprovalType

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool

    from lightspeed_agent_core.providers.token_usage import InvocationUsage


class StreamChunkType(StrEnum):
    """Supported streamed chunk types for query responses."""

    TEXT = "text"
    TOOL_CALL = "tool_call"
    CONTINUATION_REQUIRED = "continuation_required"
    APPROVAL_REQUIRED = "approval_required"
    TOOL_RESULT = "tool_result"
    SKILL_SELECTED = "skill_selected"
    SKILL_LOAD_STARTED = "skill_load_started"
    HISTORY_COMPRESSION_START = "history_compression_start"
    HISTORY_COMPRESSION_END = "history_compression_end"
    END = "end"
    REASONING = "reasoning"


ExecutionMode = Literal["batch", "chat"]

MAX_TOOL_RETURN_CHARS = 32_000


def stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    if hasattr(value, "model_dump"):
        return json.dumps(value.model_dump(exclude_none=True))
    return json.dumps(value) if value is not None else ""


@dataclass(frozen=True)
class DeepAgentsFilesystemPolicy:
    """Host filesystem paths and subprocess environment policy for a provider."""

    startup_input_dir: Path
    artifacts_dir: Path
    inherit_shell_env: bool
    allow_host_tools: bool = True
    skills_dir: Path | None = None


@dataclass(frozen=True)
class ResolvedMCPHeader:
    name: str
    value: str


@dataclass(frozen=True)
class AdmittedMCPProviderServer:
    """Resolved MCP connection and the exact tool names the host has admitted.

    The host resolves credentials and admission policy before invoking core.
    """

    name: str
    url: str
    timeout: float = 60
    headers: tuple[ResolvedMCPHeader, ...] = ()
    allowed_tool_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class StreamTextEvent:
    type: Literal[StreamChunkType.TEXT] = field(default=StreamChunkType.TEXT, init=False)
    text: str = ""


@dataclass(frozen=True)
class StreamReasoningEvent:
    type: Literal[StreamChunkType.REASONING] = field(default=StreamChunkType.REASONING, init=False)
    thinking: str = ""


@dataclass(frozen=True)
class TextDeltaEvent:
    type: Literal["text_delta"] = field(default="text_delta", init=False)
    text: str = ""


@dataclass(frozen=True)
class ThinkingDeltaEvent:
    type: Literal["thinking_delta"] = field(default="thinking_delta", init=False)
    thinking: str = ""


@dataclass(frozen=True)
class ContentBlockStopEvent:
    type: Literal["content_block_stop"] = field(default="content_block_stop", init=False)


@dataclass(frozen=True)
class ToolCallEvent:
    type: Literal[StreamChunkType.TOOL_CALL] = field(default=StreamChunkType.TOOL_CALL, init=False)
    name: str = ""
    input: str = ""
    call_id: str = ""
    trace_input: str | None = None


@dataclass(frozen=True)
class ToolResultEvent:
    type: Literal[StreamChunkType.TOOL_RESULT] = field(
        default=StreamChunkType.TOOL_RESULT, init=False
    )
    output: str = ""
    call_id: str = ""
    error_type: str | None = None
    redacted: bool = False
    redacted_count: int = 0
    redaction_counts: dict[str, int] = field(default_factory=dict)
    # Preserve sanitized content blocks for chat hosts that render structured
    # tool output. Keep output as the existing flattened representation.
    content_blocks: list[str | dict[Any, Any]] | None = field(default=None, kw_only=True)


class RHOKPCitation(TypedDict):
    """A documentation reference independent of the host response model."""

    text: str
    doc_url: str
    doc_title: str


@dataclass(frozen=True)
class ResultEvent:
    """Terminal successful result, including usage and partial-result status."""

    type: Literal["result"] = field(default="result", init=False)
    text: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    tool_tokens: int | None = None
    peak_input_tokens: int | None = None
    response_model: str = ""
    # Main-agent model calls; excludes auxiliary calls and transport retry attempts.
    main_model_calls: int = field(default=0, kw_only=True)
    auxiliary_model_calls: int = field(default=0, kw_only=True)
    step_limit_recovered: bool = False
    referenced_documents: tuple[RHOKPCitation, ...] = field(default=(), kw_only=True)
    # Retrieved chunks included in the initial prompt, with any shortening applied.
    used_rag: list[RagChunk] = field(default_factory=list, kw_only=True)
    # Replacement prior (query, result) pairs after successful chat compaction.
    # None means leave stored history unchanged (including on fallback or in batch).
    # Does not include the current turn, which the caller appends once.
    compacted_history: list[tuple[str, str]] | None = None
    # Temporary suffix used for this request only; [] means all prior turns were omitted.
    truncated_history: list[tuple[str, str]] | None = field(default=None, kw_only=True)


@dataclass(frozen=True, kw_only=True)
class ApprovalRequestedEvent:
    """Ask the host to obtain a decision before a chat tool executes."""

    type: Literal[StreamChunkType.APPROVAL_REQUIRED] = field(
        default=StreamChunkType.APPROVAL_REQUIRED, init=False
    )
    approval_id: str
    call_id: str
    tool_name: str
    tool_description: str
    tool_args: dict[str, object]
    tool_annotation: dict[str, object]


@dataclass(frozen=True, kw_only=True)
class SkillLoadStartedEvent:
    """The agent started reading a registered skill's instructions."""

    type: Literal[StreamChunkType.SKILL_LOAD_STARTED] = field(
        default=StreamChunkType.SKILL_LOAD_STARTED, init=False
    )
    name: str
    call_id: str


@dataclass(frozen=True, kw_only=True)
class SkillSelectedEvent:
    """Report a skill selected for chat, including whether it was skipped."""

    type: Literal[StreamChunkType.SKILL_SELECTED] = field(
        default=StreamChunkType.SKILL_SELECTED, init=False
    )
    name: str
    confidence: float
    skipped: bool = False
    reason: str | None = None


@dataclass(frozen=True, kw_only=True)
class HistoryCompressionStartEvent:
    """Report the start of chat history compression."""

    type: Literal[StreamChunkType.HISTORY_COMPRESSION_START] = field(
        default=StreamChunkType.HISTORY_COMPRESSION_START, init=False
    )
    status: Literal["started"] = field(default="started", init=False)


@dataclass(frozen=True, kw_only=True)
class HistoryCompressionEndEvent:
    """Report completed chat history compression."""

    type: Literal[StreamChunkType.HISTORY_COMPRESSION_END] = field(
        default=StreamChunkType.HISTORY_COMPRESSION_END, init=False
    )
    status: Literal["completed"] = field(default="completed", init=False)
    duration_ms: float


@dataclass(frozen=True, kw_only=True)
class ChatExecutionConfig:
    """Host-supplied chat settings fixed for the executor's lifetime."""

    approval_type: ApprovalType = ApprovalType.NEVER
    approval_timeout_seconds: float = 600
    continuation_timeout_seconds: float = 600


class ToolApprovalResponse(StrEnum):
    """User decision for a pending tool approval."""

    APPROVE = "approve"
    REJECT = "reject"


class ContinuationResponse(StrEnum):
    """User decision for a paused chat execution."""

    CONTINUE = "continue"
    STOP = "stop"


@dataclass(frozen=True, kw_only=True)
class ContinuationRequestedEvent:
    """Ask whether to stop or grant another step allowance."""

    request_id: str
    type: Literal[StreamChunkType.CONTINUATION_REQUIRED] = field(
        default=StreamChunkType.CONTINUATION_REQUIRED, init=False
    )


ProviderEvent = (
    TextDeltaEvent
    | ThinkingDeltaEvent
    | StreamTextEvent
    | StreamReasoningEvent
    | ContentBlockStopEvent
    | ToolCallEvent
    | ToolResultEvent
    | ApprovalRequestedEvent
    | ContinuationRequestedEvent
    | SkillLoadStartedEvent
    | SkillSelectedEvent
    | HistoryCompressionStartEvent
    | HistoryCompressionEndEvent
    | ResultEvent
)


@dataclass(frozen=True)
class RagChunk:
    """Retrieved text and optional source metadata."""

    text: str
    doc_url: str | None = None
    doc_title: str | None = None


@dataclass
class ProviderQueryOptions:
    """Caller-prepared execution input; an output schema requests final shaping."""

    prompt: str
    history: list[tuple[str, str]] | None = field(default=None, kw_only=True)
    # Retrieved context, highest priority first; lower-priority chunks may be dropped to fit.
    rag: list[RagChunk] | None = field(default=None, kw_only=True)
    owner_id: str | None = field(default=None, kw_only=True)
    system_prompt: str
    max_turns: int
    cwd: str
    output_schema: dict[str, Any] | None = None
    mcp_servers: list[AdmittedMCPProviderServer] = field(default_factory=list)
    # Trusted host configuration only; never populate from client input.
    tools: list[BaseTool] = field(default_factory=list, kw_only=True)
    trusted_mcp_tools: list[str] = field(default_factory=list, kw_only=True)
    reasoning_config: dict[str, Any] | None = None
    tool_output_inspection_enabled: bool = True
    # Absolute time.monotonic() deadline used to bound tool-result inspection.
    deadline: float | None = None
    # Invocation usage collector; the provider creates one when None.
    usage: InvocationUsage | None = None


class MCPInitializationError(RuntimeError):
    """Payload-free operational failure while materializing admitted MCP tools."""

    def __init__(self, *, server_names: tuple[str, ...], error_type: str) -> None:
        super().__init__("MCP initialization failed.")
        self.server_names = server_names
        self.error_type = error_type


class MCPToolNameCollisionError(RuntimeError):
    """Payload-free rejection of an ambiguous admitted MCP tool namespace."""

    def __init__(self, *, tool_name: str, server_names: tuple[str, str]) -> None:
        super().__init__("MCP tool name collision.")
        self.tool_name = tool_name
        self.server_names = server_names


class ToolExecutionError(RuntimeError):
    """Payload-free operational failure raised at the SDK tool-handler boundary."""

    def __init__(self, *, tool_name: str, error_type: str) -> None:
        super().__init__("tool execution failed.")
        self.tool_name = tool_name
        self.error_type = error_type


class AgentProvider(ABC):
    """Provider lifecycle and normalized event stream, independent of host transport."""

    # Native capture must not be duplicated by the normalized-event audit fallback.
    captures_native_tool_spans = False

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def query(
        self, options: ProviderQueryOptions, *, streaming: bool = True
    ) -> AsyncIterator[ProviderEvent]: ...

    async def aclose(self) -> None:
        """Release provider-owned async resources, if any."""
        return None
