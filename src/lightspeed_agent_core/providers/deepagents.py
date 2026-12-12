"""DeepAgents provider — wraps langchain-ai/deepagents for a resolved chat model.

Uses create_deep_agent() with LocalShellBackend for shell + filesystem access,
native skills loading, and v3 event streaming for event mapping.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from opentelemetry import context as otel_context

from lightspeed_agent_core.execution_types import (
    MAX_TOOL_RETURN_CHARS,
    AgentProvider,
    ApprovalRequestedEvent,
    ContentBlockStopEvent,
    ContinuationRequestedEvent,
    ContinuationResponse,
    ExecutionMode,
    HistoryCompressionEndEvent,
    HistoryCompressionStartEvent,
    MCPInitializationError,
    MCPToolNameCollisionError,
    ProviderEvent,
    ProviderQueryOptions,
    ResultEvent,
    RHOKPCitation,
    SkillLoadStartedEvent,
    StreamChunkType,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolCallEvent,
    ToolResultEvent,
    stringify,
)
from lightspeed_agent_core.execution_types import (
    DeepAgentsFilesystemPolicy as DeepAgentsFilesystemPolicy,
)
from lightspeed_agent_core.interaction.tool_approval import (
    ApprovalType,
    ToolApprovalDecision,
    check_tool_approval,
)
from lightspeed_agent_core.providers.deepagents_finalization import (
    _close_model_clients,
    _finalize_stopped_chat,
    _json_schema_to_pydantic,
    _shape_structured_output,
    _validate_structured_output,
)
from lightspeed_agent_core.providers.deepagents_telemetry import (
    _create_generation_callback,
)
from lightspeed_agent_core.providers.deepagents_telemetry import (
    _generation_parts as _generation_parts,
)
from lightspeed_agent_core.providers.token_usage import (
    InvocationUsage,
    summarize_usage,
)
from lightspeed_agent_core.redaction.engine import CompiledRuleSet

if TYPE_CHECKING:
    from lightspeed_agent_core.interaction.pending_response import PendingResponseStore
    from lightspeed_agent_core.providers.model_router import ResolvedModelRoute

# Harness SDK imports (deepagents, langchain-*, MCP) stay inside functions.
# Model construction and hosting configuration belong to the supplied model route.

logger = logging.getLogger("lightspeed_agentic.providers.deepagents")


def _skill_instruction_paths(root: str) -> dict[str, str]:
    """Map configured virtual instruction paths to skill names."""
    return {
        f"/skills/{child.name}/SKILL.md": child.name
        for child in Path(root).iterdir()
        if child.is_dir() and (child / "SKILL.md").is_file()
    }


def _has_skills(cwd: str) -> bool:
    """Return True when at least one subdirectory of *cwd* contains a SKILL.md.

    Matches host discovery used by DeepAgents SkillsMiddleware:
    immediate children of the skills root only. Empty subdirectories
    do not count as skills.
    """
    try:
        for entry in os.listdir(cwd):
            child = os.path.join(cwd, entry)
            if os.path.isdir(child) and os.path.isfile(os.path.join(child, "SKILL.md")):
                return True
    except OSError:
        pass
    return False


def _startup_input_isolation(input_dir: str) -> tuple[str, Any, list[Any]]:
    """Return a route and deny rules that keep startup inputs out of file tools.

    The host consumes these files before execution. DeepAgents only allows
    permissions with an execution backend when every rule is scoped to a
    CompositeBackend route, so the directory is
    routed to an empty backend and then denied. ``**`` does not match dot-named
    entries, so ``..*`` patterns cover kubelet's hidden ConfigMap directories
    (``..data``, ``..<timestamp>``) that hold the real files.
    """
    from deepagents.backends import StateBackend
    from deepagents.middleware.filesystem import FilesystemPermission

    prefix = f"{input_dir.rstrip('/')}/"
    empty = StateBackend()
    rule = FilesystemPermission(
        operations=["read", "write"],
        paths=[prefix, f"{prefix}**", f"{prefix}..*", f"{prefix}..*/**"],
        mode="deny",
    )
    return prefix, empty, [rule]


def _tool_call_events(msg: Any) -> list[ProviderEvent]:
    """Map complete parsed tool calls to provider events."""
    return [
        ToolCallEvent(
            name=tc.get("name", ""),
            input=json.dumps(tc.get("args", {})),
            call_id=tc.get("id", ""),
        )
        for tc in msg.tool_calls or []
    ]


def _process_ai_message(
    msg: Any,
    *,
    include_tool_calls: bool = True,
) -> tuple[list[ProviderEvent], str]:
    """Map one AIMessage chunk to provider events and text."""
    events: list[ProviderEvent] = _tool_call_events(msg) if include_tool_calls else []
    text_delta = ""

    for block in getattr(msg, "content_blocks", []):
        btype = block["type"] if isinstance(block, dict) else getattr(block, "type", "")
        if btype == "reasoning":
            reasoning = (
                block.get("reasoning", "")
                if isinstance(block, dict)
                else getattr(block, "reasoning", "")
            )
            if reasoning:
                events.append(ThinkingDeltaEvent(thinking=reasoning))
        elif btype == "text":
            text = block.get("text", "") if isinstance(block, dict) else getattr(block, "text", "")
            if text:
                events.append(TextDeltaEvent(text=text))
                text_delta += text

    if not getattr(msg, "content_blocks", None) and msg.content:
        content = msg.content if isinstance(msg.content, str) else stringify(msg.content)
        if content and not msg.tool_calls:
            events.append(TextDeltaEvent(text=content))
            text_delta += content

    if any(event.type == "thinking_delta" for event in events) and (
        msg.type != "AIMessageChunk" or getattr(msg, "chunk_position", None) == "last"
    ):
        events.append(ContentBlockStopEvent())

    return events, text_delta


class DeepAgentsProvider(AgentProvider):
    captures_native_tool_spans = True

    def __init__(
        self,
        *,
        model_route: ResolvedModelRoute,
        mode: ExecutionMode,
        filesystem: DeepAgentsFilesystemPolicy,
        tool_output_redaction_enabled: bool = True,
        approval_type: ApprovalType = ApprovalType.NEVER,
        approval_timeout_seconds: float = 600,
        max_input_tokens: int | None = None,
        continuation_timeout_seconds: float = 600,
        continuation_store: PendingResponseStore[ContinuationResponse] | None = None,
        approval_store: PendingResponseStore[bool] | None = None,
    ) -> None:
        if mode not in ("chat", "batch"):
            raise ValueError(f"Unsupported execution mode: {mode!r}")
        self._model_route = model_route
        self._max_input_tokens = max_input_tokens
        self._mode = mode
        self._approval_type = approval_type
        self._approval_timeout_seconds = approval_timeout_seconds
        self._continuation_timeout_seconds = continuation_timeout_seconds
        self._continuation_store = continuation_store
        self._approval_store = approval_store
        self._filesystem = filesystem
        self._redaction_rules: CompiledRuleSet | None
        if tool_output_redaction_enabled:
            from lightspeed_agent_core.redaction.rulesets.mcp import MCP_RULES

            self._redaction_rules = MCP_RULES.compile()
        else:
            self._redaction_rules = None

    @property
    def name(self) -> str:
        return "deepagents"

    async def query(
        self,
        options: ProviderQueryOptions,
        *,
        streaming: bool = True,
        checkpointer: Any | None = None,
    ) -> AsyncGenerator[ProviderEvent, None]:
        # Per-run input for the chat approval middleware; batch does not use it.
        if self._mode == "chat" and options.output_schema is not None:
            raise ValueError("Chat mode does not accept an output schema")
        if self._mode == "batch" and options.history:
            raise ValueError("Batch mode does not accept conversation history")
        parent_context = otel_context.get_current()

        from deepagents import create_deep_agent
        from deepagents.backends import (
            CompositeBackend,
            FilesystemBackend,
            LocalShellBackend,
            StateBackend,
        )
        from langgraph.errors import GraphRecursionError

        from lightspeed_agent_core.inspection.tool_data import _wrap_tool_output
        from lightspeed_agent_core.redaction.engine import Redactor

        citations: dict[str, RHOKPCitation] = {}
        evidence: deque[str] = deque(maxlen=16)
        dropped_evidence = 0
        stop_requested = False
        call_targets: dict[str, dict[str, str]] = {}
        recovered = False

        def remember_target(event: ProviderEvent) -> None:
            if (
                not isinstance(event, ToolCallEvent)
                or not event.call_id
                or self._redaction_rules is None
            ):
                return
            arguments = json.loads(event.input)
            # Do not retain arbitrary argument values (e.g. credentials or shell commands).
            target = {
                key: Redactor.redact(value, self._redaction_rules).text[:256]
                for key in ("namespace", "name", "resource", "kind", "file_path")
                if isinstance(value := arguments.get(key), str)
            }
            if len(call_targets) >= 32:
                del call_targets[next(iter(call_targets))]
            call_targets[event.call_id] = target

        def retain_citations(event: ToolResultEvent, artifact: Any) -> None:
            if (
                self._mode != "chat"
                or event.error_type is not None
                or not isinstance(artifact, dict)
            ):
                return
            documents = artifact.get("referenced_documents")
            if not isinstance(documents, list):
                return
            for document in documents:
                if not isinstance(document, dict):
                    continue
                url, title = document.get("doc_url"), document.get("doc_title")
                if not isinstance(url, str) or not url or not isinstance(title, str):
                    continue
                if self._redaction_rules is not None:
                    url = Redactor.redact(url, self._redaction_rules).text
                    title = Redactor.redact(title, self._redaction_rules).text
                citations.setdefault(url, RHOKPCitation(text="", doc_url=url, doc_title=title))

        def retain_evidence(tool_name: str, event: ToolResultEvent) -> None:
            nonlocal dropped_evidence
            target = call_targets.pop(event.call_id, {})
            if event.error_type is None:
                if len(evidence) == evidence.maxlen:
                    dropped_evidence += 1
                evidence.append(
                    _wrap_tool_output(
                        {
                            "call_id": event.call_id,
                            "target": target,
                            "result": event.output[:4000],
                            "truncated": len(event.output) > 4000,
                        },
                        tool_name,
                    )
                )

        from lightspeed_agent_core.inspection.errors import ToolResultSafetyInspectionFailed

        try:
            from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT

            from lightspeed_agent_core.inspection.summarization import (
                create_tool_data_summarization_middleware,
            )
            from lightspeed_agent_core.inspection.tool_data import TOOL_DATA_TRUST_INSTRUCTION
            from lightspeed_agent_core.providers.tool_result_middleware import (
                ToolResultInspectionMiddleware,
                tool_result_signature,
            )
        except Exception as exc:
            raise ToolResultSafetyInspectionFailed() from exc

        classifier_model: Any | None = None
        inspector_callback: Any | None = None
        generation_callback: Any | None = None

        logger.debug(
            "Starting deepagents query route=%s model=%s cwd=%s max_turns=%s",
            self._model_route.route,
            self._model_route.model,
            options.cwd,
            options.max_turns,
        )

        # Reject known schema/capability errors before constructing clients or
        # letting the graph execute tools. Keep the original schema for validation.
        schema_model: Any | None = None
        prepared_schema: Any | None = None
        if self._mode == "batch" and options.output_schema:
            schema_model = (
                _json_schema_to_pydantic(options.output_schema)
                if isinstance(options.output_schema, dict)
                and self._model_route.structured_output_schema_mode == "pydantic"
                else options.output_schema
            )
            prepared_schema = schema_model
            if self._model_route.translate_output_schema is not None:
                prepared_schema = self._model_route.translate_output_schema(schema_model)

        chat_model = self._model_route.create_model(
            self._model_route.model_parameters, options.reasoning_config
        )
        try:
            if self._max_input_tokens is not None:
                chat_model.profile = {
                    **(chat_model.profile or {}),
                    "max_input_tokens": self._max_input_tokens,
                }
            skills_root = None
            input_permissions: list[Any] = []
            backend: CompositeBackend | StateBackend
            if self._filesystem.allow_host_tools:
                local_backend = LocalShellBackend(
                    root_dir=options.cwd,
                    virtual_mode=False,
                    inherit_env=self._filesystem.inherit_shell_env,
                    max_output_bytes=MAX_TOOL_RETURN_CHARS,
                )
                skills_root = str(local_backend.cwd)
                # SDK-native skills layout: the skills root is a virtual CompositeBackend
                # route, so file tools advertise /skills/<name>/... while the SDK's
                # FilesystemMiddleware injects the virtual-to-host path mapping that the
                # shell needs (deepagents #3050/#3762 pattern). The default backend keeps
                # physical paths for general work; artifacts stay in the agent home.
                skills_backend = FilesystemBackend(root_dir=skills_root, virtual_mode=True)
                input_route, input_backend, input_permissions = _startup_input_isolation(
                    str(self._filesystem.startup_input_dir)
                )
                backend = CompositeBackend(
                    default=local_backend,
                    routes={"/skills/": skills_backend, input_route: input_backend},
                    artifacts_root=str(self._filesystem.artifacts_dir),
                )
            else:
                # No host filesystem or subprocess tools in credential-bearing runners.
                backend = StateBackend()

            instruction = TOOL_DATA_TRUST_INSTRUCTION.strip()
            subagent_spec = {**GENERAL_PURPOSE_SUBAGENT}
            subagent_system_prompt = subagent_spec.get("system_prompt") or ""
            subagent_spec["system_prompt"] = (
                f"{subagent_system_prompt}\n{instruction}"
                if subagent_system_prompt
                else instruction
            )
            effective_system_prompt = f"{options.system_prompt}\n{instruction}"
            agent_kwargs: dict[str, Any] = {
                "model": chat_model,
                "backend": backend,
                "system_prompt": effective_system_prompt,
                "permissions": input_permissions,
            }

            if options.tool_output_inspection_enabled:
                try:
                    from lightspeed_agent_core.inspection.chunking import Utf8ByteCodec
                    from lightspeed_agent_core.inspection.client import LangChainClassifierClient
                    from lightspeed_agent_core.inspection.inspector import (
                        inspect_tool_result as run_inspection,
                    )

                    anthropic_route = self._model_route.route in {
                        "anthropic",
                        "vertex/anthropic",
                        "bedrock/anthropic",
                    }
                    classifier_model = self._model_route.create_model(
                        self._model_route.model_parameters, None
                    )
                    # nostream hides graph events, not SDK transport streaming.
                    classifier_model.disable_streaming = True
                    if self._model_route.create_classifier_client is not None:
                        classifier_client = self._model_route.create_classifier_client(
                            classifier_model
                        )
                    else:
                        classifier_client = LangChainClassifierClient(
                            classifier_model,
                            method="json_schema" if anthropic_route else "function_calling",
                            native_json_schema=self._model_route.route == "vertex/anthropic",
                        )
                    model_profile = getattr(classifier_model, "profile", None) or {}
                    context_window_tokens = (
                        model_profile.get("max_input_tokens")
                        or model_profile.get("max_context_size")
                        or 100_000
                    )

                    async def inspect_tool_result_callback(
                        tool_name: str,
                        result_type: str,
                        value: Any,
                        tool_call_id: str,
                    ) -> Any:
                        return await run_inspection(
                            classifier_client,
                            tool_name=tool_name,
                            result_type=result_type,
                            value=value,
                            codec=Utf8ByteCodec(),
                            tool_call_id=tool_call_id or None,
                            context_window_tokens=context_window_tokens,
                            instruction_tokens=512,
                            deadline=options.deadline,
                            provider=self._model_route.telemetry_provider,
                            model=self._model_route.model,
                        )

                    inspector_callback = inspect_tool_result_callback
                except Exception as exc:
                    raise ToolResultSafetyInspectionFailed() from exc

            usage = (
                options.usage
                if options.usage is not None
                else InvocationUsage(route_model=self._model_route.model)
            )
            generation_callback = _create_generation_callback(
                self._model_route,
                parent_context,
                main_name=agent_kwargs.get("name"),
                usage=usage,
            )
            tool_results_by_signature: dict[tuple[str, str, str, str], deque[ToolResultEvent]] = (
                defaultdict(deque)
            )

            def retain_tool_result(message: Any, event: ToolResultEvent) -> None:
                signature = tool_result_signature(
                    message.name or "",
                    "error" if message.status == "error" else "result",
                    message.tool_call_id or "",
                    message.content,
                )
                tool_results_by_signature[signature].append(event)
                generation_callback.record_tool_result(message.name or "", event)

            def notify_accepted_results(messages: Sequence[Any]) -> None:
                from langgraph.config import get_stream_writer

                signatures = {
                    tool_result_signature(
                        message.name or "",
                        "error" if message.status == "error" else "result",
                        message.tool_call_id or "",
                        message.content,
                    )
                    for message in messages
                }
                get_stream_writer()({"lightspeed.accepted_tool_results": signatures})

            trusted_tool_names = frozenset(options.trusted_mcp_tools)
            unresolved_trusted_tools = set(trusted_tool_names)
            inspection_middleware = ToolResultInspectionMiddleware(
                inspector_callback,
                on_accepted=(notify_accepted_results if inspector_callback is not None else None),
                redaction_rules=self._redaction_rules,
                on_tool_result=retain_tool_result,
                trusted_tool_names=trusted_tool_names,
            )
            compacted_history = options.history if self._mode == "chat" else None
            summarization_middleware = create_tool_data_summarization_middleware(
                chat_model, backend
            )
            agent_kwargs["middleware"] = [inspection_middleware, summarization_middleware]
            subagent_middleware = [
                inspection_middleware,
                create_tool_data_summarization_middleware(chat_model, backend),
            ]
            subagent_spec["middleware"] = subagent_middleware
            if self._mode == "chat":
                from langchain.agents.middleware import wrap_tool_call
                from langgraph.config import get_stream_writer

                @wrap_tool_call
                async def approve_tool(request: Any, handler: Any) -> Any:
                    call = request.tool_call
                    tool = request.tool
                    metadata = getattr(tool, "metadata", None) or {}
                    annotation = metadata.get("annotations", metadata)
                    decision = check_tool_approval(
                        streaming=streaming,
                        approval_type=self._approval_type,
                        tool_annotation=metadata,
                    )
                    if decision is ToolApprovalDecision.ALLOW:
                        return await handler(request)

                    store = self._approval_store
                    if (
                        decision is ToolApprovalDecision.REQUIRE_APPROVAL
                        and store is not None
                        and options.owner_id
                    ):
                        approval_id = str(uuid4())
                        store.register(request_id=approval_id, owner_id=options.owner_id)
                        try:
                            logger.info("Tool approval requested for approval_id=%s", approval_id)
                            get_stream_writer()(
                                ApprovalRequestedEvent(
                                    approval_id=approval_id,
                                    call_id=call["id"],
                                    tool_name=call["name"],
                                    tool_description=getattr(tool, "description", ""),
                                    tool_args=call["args"],
                                    tool_annotation=annotation
                                    if isinstance(annotation, dict)
                                    else {},
                                )
                            )
                            approved = await store.wait(
                                request_id=approval_id,
                                timeout_seconds=self._approval_timeout_seconds,
                            )
                        except TimeoutError:
                            logger.warning(
                                "Approval decision timed out for approval_id=%s after %s seconds",
                                approval_id,
                                self._approval_timeout_seconds,
                            )
                            approved = False
                        except KeyError:
                            logger.error(
                                "Pending approval not found for approval_id=%s", approval_id
                            )
                            raise
                        except Exception:
                            logger.error("Unexpected error handling approval_id=%s", approval_id)
                            raise
                        else:
                            logger.info(
                                "Tool approval decision for approval_id=%s: %s",
                                approval_id,
                                "approved" if approved is True else "rejected",
                            )
                        finally:
                            store.discard(request_id=approval_id)
                        if approved is True:
                            return await handler(request)
                    elif decision is ToolApprovalDecision.REQUIRE_APPROVAL:
                        logger.warning(
                            "Tool approval unavailable: missing pending approval store or owner"
                        )
                    from langchain_core.messages import ToolMessage

                    return ToolMessage(
                        content="Tool execution was not approved.",
                        tool_call_id=call["id"],
                        name=call["name"],
                        status="error",
                    )

                agent_kwargs["middleware"].append(approve_tool)
                subagent_middleware.append(approve_tool)
            agent_kwargs["subagents"] = [subagent_spec]
            if skills_root is not None and _has_skills(skills_root):
                agent_kwargs["skills"] = ["/skills/"]
                if self._mode == "chat":
                    from langchain.agents.middleware import wrap_tool_call
                    from langgraph.config import get_stream_writer

                    skill_paths = _skill_instruction_paths(skills_root)

                    @wrap_tool_call
                    async def report_skill_load(request: Any, handler: Any) -> Any:
                        call = request.tool_call
                        path = call["args"].get("file_path")
                        if call["name"] == "read_file" and isinstance(path, str):
                            skill = skill_paths.get(path)
                            if skill is not None:
                                get_stream_writer()(
                                    SkillLoadStartedEvent(name=skill, call_id=call.get("id") or "")
                                )
                        return await handler(request)

                    agent_kwargs["middleware"].append(report_skill_load)
                    subagent_middleware.append(report_skill_load)

            tools: list[Any] = []
            tool_owners: dict[str, str] = {}
            for tool in options.tools:
                if tool.name in tool_owners:
                    raise ValueError(f"Duplicate host tool name: {tool.name}")
                tool_owners[tool.name] = "host-supplied tools"
                tools.append(tool)
                unresolved_trusted_tools.discard(tool.name)
            if options.mcp_servers:
                if unresolved_trusted_tools and len(
                    {server.name for server in options.mcp_servers}
                ) != len(options.mcp_servers):
                    raise ValueError("Trusted MCP tools require unique server names")
                from langchain_mcp_adapters.client import MultiServerMCPClient

                from lightspeed_agent_core.connectivity.tls import create_async_http_client

                try:
                    client = MultiServerMCPClient(
                        {
                            server.name: {  # type: ignore[misc]
                                "transport": "http",
                                "url": server.url,
                                "headers": {h.name: h.value for h in server.headers},
                                "timeout": server.timeout,
                                "httpx_client_factory": create_async_http_client,
                            }
                            for server in options.mcp_servers
                        }
                    )
                except Exception as exc:
                    raise MCPInitializationError(
                        server_names=tuple(server.name for server in options.mcp_servers),
                        error_type=type(exc).__name__,
                    ) from None
                for server in options.mcp_servers:
                    allowed_tool_names = set(server.allowed_tool_names)
                    try:
                        server_tools = await client.get_tools(server_name=server.name)
                    except Exception as exc:
                        raise MCPInitializationError(
                            server_names=(server.name,), error_type=type(exc).__name__
                        ) from None
                    for tool in server_tools:
                        if tool.name not in allowed_tool_names:
                            continue
                        if tool.name in tool_owners:
                            raise MCPToolNameCollisionError(
                                tool_name=tool.name,
                                server_names=(tool_owners[tool.name], server.name),
                            )
                        tool_owners[tool.name] = server.name
                        tools.append(tool)
                        unresolved_trusted_tools.discard(tool.name)

            if unresolved_trusted_tools:
                raise ValueError("Trusted MCP tool name did not resolve to an admitted tool")
            if tools:
                agent_kwargs["tools"] = tools

            if checkpointer is not None:
                agent_kwargs["checkpointer"] = checkpointer
            agent = create_deep_agent(**agent_kwargs)

            thread_id = f"ls-{uuid.uuid4().hex[:12]}"
            stream_config: dict[str, Any] = {
                "configurable": {"thread_id": thread_id},
                "recursion_limit": options.max_turns,
            }
            stream_config["callbacks"] = [generation_callback, usage]
            result_text = ""
            thinking_active = False
            pending_tool_results: list[tuple[str, str, str, Any, ToolResultEvent, Any]] = []
            pending_tool_call_chunk: Any | None = None
            prompt = options.prompt
            if options.history:
                from langchain_core.messages import (
                    AIMessage,
                    HumanMessage,
                    SystemMessage,
                    get_buffer_string,
                )

                prior = [
                    message
                    for user, assistant in options.history
                    for message in (HumanMessage(content=user), AIMessage(content=assistant))
                ]
                message_cutoff = summarization_middleware.history_cutoff(
                    [*prior, HumanMessage(content=prompt)],
                    SystemMessage(content=effective_system_prompt),
                )
                # Round forward to a whole prior turn without including the current question.
                cutoff = min(len(options.history), (message_cutoff + 1) // 2)
                selected_history = options.history
                if cutoff > 0:
                    started = time.perf_counter()
                    yield HistoryCompressionStartEvent()
                    summary_text = await summarization_middleware.summarize_prior_history(
                        prior[: 2 * cutoff], config={"callbacks": [usage]}
                    )
                    selected_history = options.history[cutoff:]
                    if summary_text:
                        selected_history = (
                            ("Conversation summary", summary_text),
                            *selected_history,
                        )
                        compacted_history = selected_history
                    elif not selected_history:
                        selected_history = options.history[-1:]
                    yield HistoryCompressionEndEvent(
                        duration_ms=round((time.perf_counter() - started) * 1000, 2)
                    )
                transcript = get_buffer_string(
                    [
                        message
                        for user, assistant in selected_history
                        for message in (HumanMessage(content=user), AIMessage(content=assistant))
                    ],
                    human_prefix="User",
                    ai_prefix="Assistant",
                )
                prompt = f"Conversation history:\n{transcript}\n\nCurrent question:\n{prompt}"
            input_state = {"messages": [{"role": "user", "content": prompt}]}

            def flush_pending_tool_calls() -> list[ProviderEvent]:
                nonlocal pending_tool_call_chunk
                if pending_tool_call_chunk is None:
                    return []
                events = _tool_call_events(pending_tool_call_chunk)
                for event in events:
                    remember_target(event)
                pending_tool_call_chunk = None
                return events

            async def stream_graph() -> AsyncGenerator[tuple[str, Any], None]:
                nonlocal stop_requested
                graph_input: dict[str, Any] | None = input_state
                while True:
                    try:
                        async with aclosing(
                            cast(Any, agent).astream(
                                graph_input,
                                config=stream_config,
                                stream_mode=["messages", "custom"],
                            )
                        ) as graph:
                            async for item in graph:
                                yield item
                        return
                    except GraphRecursionError:
                        store = self._continuation_store
                        owner_id = options.owner_id
                        if not streaming or store is None:
                            raise
                        owner_id = cast(str, owner_id)  # Validated by the streaming executor.
                        request_id = str(uuid4())
                        store.register(request_id=request_id, owner_id=owner_id)
                        try:
                            yield "custom", ContinuationRequestedEvent(request_id=request_id)
                            try:
                                decision = await store.wait(
                                    request_id=request_id,
                                    timeout_seconds=self._continuation_timeout_seconds,
                                )
                            except TimeoutError:
                                decision = ContinuationResponse.STOP
                            if decision != ContinuationResponse.CONTINUE:
                                stop_requested = True
                                return
                            graph_input = None
                        finally:
                            store.discard(request_id=request_id)

            graph_stream = stream_graph()
            async with aclosing(graph_stream):
                async for stream_kind, data in graph_stream:
                    if stream_kind == "custom":
                        if isinstance(
                            data,
                            (
                                SkillLoadStartedEvent,
                                ApprovalRequestedEvent,
                                ContinuationRequestedEvent,
                            ),
                        ):
                            yield data
                            continue
                        if (
                            not isinstance(data, dict)
                            or "lightspeed.accepted_tool_results" not in data
                        ):
                            continue
                        # One-shot boundary acknowledgement, never a reusable trust grant.
                        accepted = data["lightspeed.accepted_tool_results"]
                        released: list[tuple[str, ToolResultEvent, Any]] = []
                        remaining = []
                        for pending in pending_tool_results:
                            if tool_result_signature(*pending[:4]) in accepted:
                                released.append((pending[0], pending[4], pending[5]))
                            else:
                                remaining.append(pending)
                        pending_tool_results = remaining
                        for tool_name, pending_event, artifact in released:
                            retain_citations(pending_event, artifact)
                            retain_evidence(tool_name, pending_event)
                            yield pending_event
                        continue

                    msg, _stream_metadata = data
                    if _stream_metadata.get("lc_source") == "summarization":
                        continue
                    if msg.type in ("ai", "AIMessageChunk"):
                        if pending_tool_results:
                            raise ToolResultSafetyInspectionFailed()

                        include_tool_calls = msg.type != "AIMessageChunk"
                        if msg.type == "AIMessageChunk":
                            is_last_chunk = getattr(msg, "chunk_position", None) == "last"
                            tool_call_chunks = getattr(msg, "tool_call_chunks", []) or []
                            if tool_call_chunks or (
                                pending_tool_call_chunk is not None and is_last_chunk
                            ):
                                current_tool_call_chunk = type(msg)(
                                    content="",
                                    tool_call_chunks=tool_call_chunks,
                                    chunk_position="last" if is_last_chunk else None,
                                )
                                pending_tool_call_chunk = (
                                    current_tool_call_chunk
                                    if pending_tool_call_chunk is None
                                    else pending_tool_call_chunk + current_tool_call_chunk
                                )
                            if is_last_chunk:
                                for event in flush_pending_tool_calls():
                                    yield event
                        elif pending_tool_call_chunk is not None:
                            if getattr(msg, "tool_calls", None):
                                pending_tool_call_chunk = None
                            else:
                                for event in flush_pending_tool_calls():
                                    yield event

                        events, text_delta = _process_ai_message(
                            msg,
                            include_tool_calls=include_tool_calls,
                        )
                        for provider_event in events:
                            remember_target(provider_event)
                            if thinking_active and provider_event.type == "text_delta":
                                if self._mode == "batch":
                                    yield ContentBlockStopEvent()
                                thinking_active = False
                            if self._mode == "batch" or not isinstance(
                                provider_event, ContentBlockStopEvent
                            ):
                                yield provider_event
                            if provider_event.type == "thinking_delta":
                                thinking_active = True
                            elif provider_event.type in (
                                "content_block_stop",
                                StreamChunkType.TOOL_CALL,
                            ):
                                thinking_active = False
                        if (
                            msg.type == "AIMessageChunk"
                            and getattr(msg, "chunk_position", None) == "last"
                            and thinking_active
                        ):
                            if self._mode == "batch":
                                yield ContentBlockStopEvent()
                            thinking_active = False
                        result_text += text_delta

                    elif msg.type in ("tool", "ToolMessageChunk"):
                        for event in flush_pending_tool_calls():
                            yield event
                        tool_name = getattr(msg, "name", "") or ""
                        result_type = (
                            "error" if getattr(msg, "status", "success") == "error" else "result"
                        )
                        call_id = getattr(msg, "tool_call_id", "") or ""
                        signature = tool_result_signature(
                            tool_name, result_type, call_id, msg.content
                        )
                        retained = tool_results_by_signature.get(signature)
                        if not retained:
                            # Synthetic ToolMessages are not tool-call results and are outside
                            # the redaction/audit contract.
                            continue
                        tool_result_event = retained.popleft()
                        if not retained:
                            tool_results_by_signature.pop(signature, None)
                        if not options.tool_output_inspection_enabled:
                            retain_citations(tool_result_event, msg.artifact)
                            retain_evidence(tool_name, tool_result_event)
                            yield tool_result_event
                        else:
                            pending_tool_results.append(
                                (
                                    tool_name,
                                    result_type,
                                    call_id,
                                    msg.content,
                                    tool_result_event,
                                    msg.artifact,
                                )
                            )
            if stop_requested:
                # Pending inspection results are not in the accepted evidence buffer.
                result_text = await _finalize_stopped_chat(
                    chat_model,
                    options=options,
                    partial=generation_callback.last_main_reply_text,
                    evidence=evidence,
                    generation_callback=generation_callback,
                    usage=usage,
                )
                if result_text:
                    yield TextDeltaEvent(text=result_text)
                recovered = True
            else:
                if pending_tool_results:
                    raise ToolResultSafetyInspectionFailed()
                for event in flush_pending_tool_calls():
                    yield event
        except BaseException as exc:
            if generation_callback is not None and not isinstance(exc, GeneratorExit):
                generation_callback.close_open(type(exc).__name__)
            if not isinstance(exc, GraphRecursionError) or generation_callback is None:
                raise
            partial = generation_callback.last_main_reply_text
            if schema_model is None or not (partial or evidence) or pending_tool_results:
                raise
            else:
                recovery_parts = [partial, *evidence]
                if dropped_evidence:
                    logger.info(
                        "Step-limit recovery dropped %d older tool results", dropped_evidence
                    )
                    recovery_parts.append(
                        f"The evidence buffer omitted {dropped_evidence} older tool results."
                    )
                try:
                    structured = await _shape_structured_output(
                        self._model_route,
                        schema_model,
                        options.system_prompt,
                        options.prompt,
                        "\n\n".join(recovery_parts),
                        generation_callback,
                        prepared_schema=prepared_schema,
                        usage=usage,
                        recovering=True,
                    )
                    result_text = stringify(structured)
                    _validate_structured_output(json.loads(result_text), options.output_schema)
                except Exception as recovery_error:
                    logger.warning("Step-limit recovery failed (%s)", type(recovery_error).__name__)
                    raise exc from None
                recovered = True
        finally:
            if generation_callback is not None:
                generation_callback.close_open("generation_interrupted")
            await _close_model_clients(chat_model)
            if classifier_model is not None:
                await _close_model_clients(classifier_model)

        if schema_model is not None and not recovered:
            structured = await _shape_structured_output(
                self._model_route,
                schema_model,
                options.system_prompt,
                options.prompt,
                result_text,
                generation_callback,
                prepared_schema=prepared_schema,
                usage=usage,
            )
            result_text = stringify(structured)

        summary = summarize_usage(usage, usage.main_calls, self._model_route.model)
        yield ResultEvent(
            text=result_text,
            referenced_documents=tuple(citations.values()),
            step_limit_recovered=recovered,
            input_tokens=summary.input_tokens,
            output_tokens=summary.output_tokens,
            reasoning_tokens=summary.reasoning_tokens,
            tool_tokens=summary.tool_tokens,
            peak_input_tokens=summary.peak_input_tokens,
            response_model=summary.model,
            compacted_history=compacted_history,
        )
