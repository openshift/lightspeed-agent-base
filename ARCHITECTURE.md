# Architecture

See the [unified execution core spec](.ai/spec/what/unified-execution-core.md)
for the target library contract.

## System context

Lightspeed Agent Base is a Python library, not a service. Its distribution is
`lightspeed-agent-base`; callers import `lightspeed_agent_core`. The library
shares DeepAgents execution across chat and batch hosts without importing the
host applications.

Hosts own authentication, credential provisioning, request history and storage,
transport, and publication. The sandbox also owns Kubernetes startup, MCP
server discovery and admission, and Result CR publication. The core accepts
admitted MCP connections and explicit filesystem and shell-environment policy;
it does not decide which connections or privileges to grant.

## Internal architecture

| Module | Responsibility |
|---|---|
| `executor.py`, `execution_types.py` | Public executor, request options, and typed events |
| `providers/deepagents.py` | DeepAgents graph, SDK event mapping, tools, and final output shaping |
| `providers/model_router.py`, `providers/models/` | Resolve provider routes and construct SDK models |
| `providers/token_usage.py` | Collect and summarize model usage |
| `inspection/`, `redaction/` | Inspect and redact tool results before model use |
| `connectivity/` | TLS/client construction and generic secret reading |
| `telemetry/` | Audit, metrics, tracing helpers, and correlation |

## Execution flow

1. The host constructs `AgentExecutor` with a model family or a resolved model
   route, an execution mode, and a filesystem policy.
2. The host supplies `ProviderQueryOptions` with the prompt, system instructions,
   limits, and any admitted MCP connections. Model construction happens during
   query execution rather than executor construction.
3. The provider runs the graph and emits text, reasoning, tool, and terminal
   events. Chat rejects an output schema; batch can shape and validate the final
   response against a non-empty schema.
4. `streaming_query()` returns the async generator directly. A caller that stops
   early must close it. `batch_query()` consumes and closes its own stream,
   optionally notifies the host of each event, and returns the terminal
   `ResultEvent`. It raises `MissingResultError` if the stream ends without one.
5. The host maps the events or result to its own protocol. Core streaming events
   are not an HTTP SSE wire format.

Execution mode and consumption style are independent: mode governs schema
behavior, while the executor method controls how the caller receives events.

## Invocation tracing

Service and Sandbox use `telemetry.tracing.observe_invocation` to create and
close the GenAI `invoke_agent` span. The helper returns a context that each host
activates while running the agent. Base generation, tool, and inspection spans
use the active invocation and its explicit correlation attributes. Both hosts
use Base to record aggregate usage. Hosts own the parent context, exporter
setup, and whether to pass prompt, instructions, or terminal output to Base.

## RHOKP documentation search

`providers/rhokp_mcp.py` wraps an already-admitted RHOKP search tool. The host supplies the cluster version, optional ROSA product, and maximum result count. Base sends the product and major/minor version filters, preserves the `search` tool name, adds the `docs_url` alias, and returns deduplicated citation records in the `referenced_documents` artifact. Base does not discover or authenticate the RHOKP endpoint for this adapter.

For OLS cutover, the host wraps the admitted RHOKP search tool and passes the wrapped LangChain tool in `ProviderQueryOptions.tools`. Base registers host-supplied tools together with tools discovered through `mcp_servers` and rejects duplicate names. Do not also register the raw RHOKP search tool. Passing only its server through `mcp_servers` does not apply the RHOKP filters or produce citations.

For MCP-derived tools supplied by the host or discovered through `ProviderQueryOptions.mcp_servers`, the host can set `trusted_mcp_tools=["search"]` to skip tool-result inspection for an approved search tool. This is trusted host configuration, not a client option or an admission grant. Names must resolve to admitted MCP tools and be unique in the run. Redaction and model-facing result wrapping still apply. Leave the list empty for ordinary MCP tools.

The OLS runtime cutover will consume the published adapter, map citation records to `RagChunk`, preserve OLS first-party registration metadata, and remove the service's in-tree copy. OLS retains its HTTP and SSE contract. Sandbox may reuse the adapter without bringing in OLS dependencies.

## Chat approval host integration

Configure `AgentExecutor` with `ChatExecutionConfig` and a host-owned `PendingResponseStore[bool]` shared with the reply handler. Pass the authenticated caller's ID as `ProviderQueryOptions.owner_id`. The stream defaults to interactive chat; pass `streaming=False` for non-interactive chat so only explicitly read-only tools can run. Batch bypasses the chat policy.

When Base yields `ApprovalRequestedEvent`, the host delivers the prompt without waiting for the stream to finish. Submit the decision separately with `submit_interaction_response(request_id=event.approval_id, owner_id=authenticated_owner_id, response=...)`, using `ToolApprovalResponse.APPROVE` or `REJECT`. `APPLIED` acknowledges submission, not approval. Close the stream if the caller disconnects. The in-memory store is local to one process and event loop; cross-replica replies require routing to the owning process or another store implementation.

Base omits internal `ContentBlockStopEvent` markers from chat streams. `ResultEvent` is the terminal event for a successfully completed chat stream. The OLS adapter consumes `ResultEvent` and emits OLS's existing stream `end` event. It maps `ResultEvent.referenced_documents` to `end.data.referenced_documents` for JSON clients and to the existing references footer for text clients. It does not forward a separate `result` event or attach citations to client-facing `tool_result` events. A failed or cancelled stream does not imply successful completion.

On successful batch and streaming requests, `ResultEvent.main_model_calls` counts main-agent model starts. `auxiliary_model_calls` counts other model starts, including subagents, summarization, tool-result inspection, structured-output formatting, and finalization. Neither counts graph steps or hidden transport retries. These per-request counts are independent of provider-reported token usage and do not change quota accounting.

For non-streaming chat, the OLS adapter maps `ResultEvent.text` to the existing JSON `response` field. Convert each record in `ResultEvent.referenced_documents` to an OLS `RagChunk` using its `text`, `doc_url`, and `doc_title` fields, merge those chunks with any references OLS already collected, and use `ReferencedDocument.from_rag_chunks()` to produce the existing JSON `referenced_documents` field. Do not serialize the Base event itself.

OLS retains the existing HTTP/SSE contract. Its adapter and shared inspection quota gate are chat cutover work, not prerequisites for using Base in batch. See the [execution spec](.ai/spec/what/unified-execution-core.md#chat-tool-approval-ols-5059) for approval and inspection invariants.

## Token budgeting and usage reporting

| Concern | Existing OLS execution | Shared Base execution |
| --- | --- | --- |
| Context budgeting | The service tracks categories such as prompt, RAG, history, skills, tool definitions, and tool results and uses those budgets during prompt preparation and tool rounds. | The host still prepares request inputs; DeepAgents manages in-run context, eviction, and summarization. Base does not recreate OLS's per-category budgeting. |
| Usage reporting | OLS passes a `GenericTokenCounter` through execution, receives its counter in `END`, and uses it for client usage reporting and quota debit. | Base collects provider-reported usage through `InvocationUsage` and returns input, output, and reasoning usage in `ResultEvent`. It also reports a main-agent peak-input count and a tool-input estimate when available. Skill reads are included in the tool estimate, not metered separately. No reported usage is not the same as zero usage. |
| Quota and auxiliary calls | The service owns the limiter and quota response. | Base's terminal totals are not a pre-dispatch quota gate. Do not assume they cover every auxiliary call: inspection uses a separate client path and does not currently report through `InvocationUsage`. Per-call usage and the host-supplied gate are tracked in [OLS-5061](https://redhat.atlassian.net/browse/OLS-5061). |

During service cutover, adapt Base usage to the existing OLS response and accounting contract. Do not reconstruct OLS's internal budget categories from the Base estimates or count the tool estimate as additional provider-reported input usage.

## Conversation history and compaction

For models whose profile provides `max_input_tokens`, Base triggers proactive summarization at 50% of that limit and retains recent messages up to roughly 10% of the limit. When no such profile limit is available, DeepAgents defaults to a 170,000 estimated-token trigger and keeps the last six messages. These are summarization settings, not hard input limits.

Hosts can pass optional, keyword-only positive integers to `AgentExecutor`:

- `context_window` is the model’s total context window. Base passes the full window to DeepAgents as the profile limit. DeepAgents reserves the effective output cap once and applies its native headroom. The profile limit also drives the 50% compaction trigger and roughly 10% recent-message retention. If omitted, Base leaves the model profile unchanged.
- `max_output_tokens` overrides the model route’s output cap. If omitted, the route’s existing setting is unchanged. If `context_window` is configured, the effective output cap must be smaller than it. Base rejects an incompatible explicit cap at executor construction and an incompatible inherited cap at the first model-call boundary, before generation.

During the OLS cutover, pass the configured context window and response limit; Base reserves the response capacity. These are constructor options, not `LLMProvider` CR fields. When a window is supplied and host tools are available, Base reserves half the input allowance (context window minus effective output cap) for later tool activity in the initial prompt. Tool schemas themselves are counted with the required prompt.

In chat mode, pass prior user/assistant pairs in `ProviderQueryOptions.history` and the current user turn separately in `prompt`. Base fits the required prompt, optional `ProviderQueryOptions.rag`, and prior history in that order. With a known limit, it counts the assembled system instructions and tool schemas before fitting. With no usable limit, it preserves the native unprofiled compaction defaults and does not proactively trim RAG. `ResultEvent.used_rag` reports the chunks included in the initial model prompt, including any partial final chunk. Batch mode rejects nonempty history. With neither history nor RAG, Base passes the current prompt unchanged. The terminal `ResultEvent.compacted_history` is `None` unless compaction produced a replacement: a summary plus retained prior pairs, excluding the current turn. The current answer is in `ResultEvent.text`; internal summary output does not stream as answer text. The host persists the returned prior history and records the current turn separately.

`streaming_query()` yields `history_compression_start` (`status: started`) before summarization and `history_compression_end` (`status: completed`, `duration_ms`) after Base selects the history for the prompt. `batch_query()` reports the same events via `on_event` and returns the same terminal result contract. For proactive summarization, retry transient errors up to three attempts with a 20-second timeout per attempt. If no summary is available or it does not fit, use the newest complete turns that fit (or no history) for this invocation and leave stored prior history unchanged. Emit the normal completion event when fallback history is ready. Only the initial main-model precheck uses the public history compaction contract. Later in-run compaction and reactive overflow recovery stay internal: it does not emit public compaction events or replace returned prior history. No compaction emits neither event; an aborted compaction without fallback emits no completion. OLS maps the typed events to its existing SSE payloads.

The existing live OpenAI CI lane checks unchanged short history, compacted long history, and ordered start/end events. Offline tests cover both executor APIs, including summary failure followed by a tool round.

## Stop and Continue

For streaming chat, the executor creates a request-scoped in-memory checkpointer. The executor also creates a continuation store by default. Submit replies through the same executor or supply a shared `continuation_store`. Streaming queries require `ProviderQueryOptions.owner_id`, which OLS sets from the authenticated caller. At a graph step limit, Base yields `ContinuationRequestedEvent` (`continuation_required`) with a fresh `request_id`. Submit `ContinuationResponse.STOP` or `ContinuationResponse.CONTINUE` via `submit_interaction_response()` using that ID and the authenticated owner.

Continue resumes the checkpoint from its pending step with a fresh step allowance, without resending the prompt or replaying completed tool calls. The caller can Continue again at a later limit. Stop or expiry (`ChatExecutionConfig.continuation_timeout_seconds`, default 600 seconds) makes one model call without tools using the partial reply and accepted tool evidence. Base emits the final answer as a `StreamTextEvent` before the terminal `ResultEvent`; OLS forwards the text and maps the terminal metadata to `end`. Closing the stream discards the pending decision without finalizing. Checkpoints are not durable; non-streaming runs keep their existing step-limit recovery.

## Distribution

The core is developed and released independently of its hosts. Releases are
explicit, versioned source distributions published to PyPI. Consumers
adopt a release on their own schedule by pinning its HTTPS URL and SHA-256;
merging a core change does not update either host. See
[Versioning and releases](AGENTS.md#versioning-and-releases) for the procedure.

## Provider adapter design

Routing and SDK construction live outside the DeepAgents adapter. The adapter
uses the resolved route and translates SDK output into the shared event model.
Provider SDKs are loaded lazily so callers can install only the extras they need.
The OpenAI-compatible tool-result classifier requests an explicit non-strict
JSON Schema response and validates the completed JSON text. This avoids forcing
a tool call on served models that can repeat its arguments until cutoff.
Native OpenAI and Bedrock Mantle use the OpenAI Responses API; compatible
endpoints such as vLLM use Chat Completions. A LiteLLM proxy is an endpoint for
existing OpenAI-compatible or Anthropic routes, not a separate provider mode.

On the OpenAI-compatible route, reasoning retained from streamed Chat
Completions is replayed as `reasoning_content` on the matching assistant
messages. Harmony models such as gpt-oss need that history across tool calls.
