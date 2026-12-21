# Unified Execution Core

Core-owned requirements extracted from the [OLS-4671 specification](https://github.com/openshift/ols/pull/136). This is a target contract, not a claim that all chat cutover capabilities are implemented. See [ARCHITECTURE.md](../../../ARCHITECTURE.md) for the library layout and current execution interface.

## Library boundary

- Chat and batch share a DeepAgents execution engine. The distribution is `lightspeed-agent-base`; the Python import is `lightspeed_agent_core`.
- The core does not depend on either host and does not implement HTTP, SSE, Kubernetes publication, quota policy, or conversation persistence. Hosts supply model configuration, filesystem policy, and admitted MCP connections.
- Use the existing sandbox implementation for shared execution concerns. Features used by only one host must remain host-owned or opt-in and disabled by default. Batch does not enable approval, turn-limit pauses, or tool retries.

## Extraction and verification

[OLS-5055](https://redhat.atlassian.net/browse/OLS-5055) extracts the sandbox
DeepAgents implementation without changing provider routing, tool behavior,
inspection, normalized events, usage accounting, or tracing. Existing offline
sandbox tests that exercise the extracted behavior belong in the core suite.
They must pass in standalone core CI without provider credentials or network
access during test execution. Cite the core CI result as extraction evidence;
a local test run does not replace it.

## Execution and routing

- `AgentExecutor` takes a model family or a resolved route. One router owns provider selection and model construction. Provider SDKs use optional extras; unsupported or unavailable routes must fail clearly. Retrieval dependencies do not belong in the core.
- Execution mode is independent of how the caller consumes results. Chat rejects output schemas; batch can shape and validate final output against a non-empty schema. The batch shaping prompt must populate fields only from the agent run output: it must never invent placeholder entries, must return a required object or array with no data as an empty object or empty array when the schema permits it instead of fabricating entries, and must omit a list entry whose required fields are empty rather than return a hedged entry. Entry-level normalization of model hedging (for example dropping rules that violate the consumer's schema) stays host-owned.
- `streaming_query()` emits typed events incrementally. `batch_query()` consumes and closes the same stream and returns its terminal result, or raises if none arrives. A streaming caller that stops early closes its stream. Cancellation releases query-scoped resources.
- The target chat profile uses a request-scoped in-memory backend with no shell or host filesystem access and excludes `execute`, `write_file`, and `edit_file`. Batch retains its existing filesystem and tool policy. Neither profile requires persisted DeepAgents threads or checkpoints.

## Context management

| Resolved model profile | Proactive compaction trigger | Recent messages retained verbatim |
| --- | --- | --- |
| Provides an integer `max_input_tokens` | 50% of `max_input_tokens` | Up to approximately 10% of `max_input_tokens` |
| No integer `max_input_tokens` | 170,000 estimated tokens | Last six messages |

These are compaction defaults, not hard input limits. `AgentExecutor` accepts optional positive `context_window` and `max_output_tokens` (ADR 0056 in openshift/ols). Base rejects an explicit `max_output_tokens >= context_window` at construction. If the inherited effective output cap is at least the configured window, Base raises a configuration `ValueError` at the first model-call boundary before generation; it does not clamp the cap. The full configured window takes precedence over the model profile; DeepAgents reserves the effective output cap once. `max_output_tokens` replaces the route’s output cap. Each omitted value leaves the corresponding model default intact. The `LLMProvider` CR does not expose overrides for these thresholds.

- Use DeepAgents’ built-in eviction and summarization within a run, with the SDK defaults. The caller supplies the context window if no model profile provides it. Do not port OLS's in-run token-budget logic or duplicate offload storage in core. This does not replace host quota enforcement: per-call quota gating is not implemented and remains open under OLS-5061.
- A successful `ResultEvent` reports per-request `main_model_calls` and `auxiliary_model_calls` in both batch and streaming. Each observed model start counts once: main-agent calls count as main; subagent, summarization, inspection, structured-output, and finalization calls count as auxiliary. Counts do not depend on token metadata and exclude graph steps and hidden transport retries. Token totals are unchanged.

- [OLS-5060](https://redhat.atlassian.net/browse/OLS-5060): In chat mode, pass prior user/assistant pairs in `ProviderQueryOptions.history` and the current user turn in `prompt`. Before the first model call, Base fits required input, optional RAG, and history in that order against the effective limit, if known. With configured window and host tools, the initial ceiling also reserves half the input allowance (context window minus effective output cap) for later tool activity. `ResultEvent.used_rag` reports the RAG actually included in the initial prompt. Batch mode rejects nonempty history. With neither history nor RAG, pass `prompt` through unchanged. Both executor APIs return replacement prior history in `ResultEvent.compacted_history` only after successful compaction: a summary plus retained prior pairs. `None` means leave stored history unchanged. Keep the current turn out of that field and internal summary text out of the answer. Emit `history_compression_start` (`status: started`) before the summary model call, and `history_compression_end` (`status: completed`, `duration_ms`) after the precheck selects summarized or fallback history. For proactive summarization, retry transient errors up to three attempts with a 20-second timeout per attempt. If no summary is available or it does not fit, use the newest complete turns that fit (or no history) for this invocation and leave stored prior history unchanged. Emit the normal completion event when fallback history is ready. Only the initial main-model precheck uses the public history compaction contract. Later in-run compaction and reactive overflow recovery stay internal: it does not emit public compaction events or replace returned prior history. Emit neither event if compaction does not run, and no completion event if compaction aborts without preparing fallback history. DeepAgents handles recognized provider context-overflow errors internally and attempts recovery with a smaller request. If it exhausts overflow recovery, Base propagates LangChain’s `ContextOverflowError` without renaming it. Other errors during recovery can propagate as-is. The host owns history preparation and maps Base events and exceptions to its API.

## Tool safety and telemetry

- Inspect model-visible tool results and errors before they reach the model or are evicted to the backend. A rejected result stops the run; no later agent or shaping call runs. Do not emit pending or rejected tool output as result events or retract results already accepted and emitted.
- Preserve sandbox wrapping, redaction, and inspection diagnostics. Preserve the distinction between model-visible results and redaction-sanitized native tool-span evidence, subject to the applicable audit policy.
- Report token usage for all model calls, including auxiliary calls such as summarization and inspection. Preserve GenAI tracing and correlation. Export configuration, wire formatting, and quota policy remain host responsibilities.
- Tool approval has its own timeout. An MCP tool that requires approval runs only after approval and uses the MCP connection’s configured timeout. Tool-result inspection runs after execution and has no timeout of its own; it honors an optional caller-supplied deadline. There is no shared timer to pause during approval.

## Chat tool approval (OLS-5059)

- Approval is a pre-tool execution policy in Base. Streaming chat supports `always`, `tool_annotations` (exempt only a literal `readOnlyHint: true`), and `never`. Non-streaming chat permits only explicitly read-only tools and never creates a pending approval. Batch bypasses chat approval entirely.
- Base registers an owner-bound pending request before emitting `approval_required` and waits inside the live tool call, without a durable LangGraph interrupt. Only an affirmative response permits execution. Denial and expiry block the current call. Clear pending state on decision, timeout, cancellation, or failed publication.
- OLS integration is a separate cutover step. The service supplies the trusted approval configuration and authenticated owner ID, maps the Base event to its existing SSE name and payload, and forwards authenticated replies to the same store via `submit_interaction_response()`. Map applied, absent or wrong-owner, and already-resolved submissions to the existing HTTP outcomes. The in-memory store requires request and reply to reach the same process and event loop.
- CI evidence must cover scripted streaming strategies, a submitted approval or rejection, timeout and pending-state cleanup, non-streaming denial, and batch bypass. A mixed parallel-tool test must verify that inspection rejection stops the run before any further agent or finalization call, without releasing rejected or pending results or retracting already-emitted accepted results.

## RHOKP adapter (OLS-5126)

- Base owns the reusable RHOKP search adapter and focused tests without importing either host. The adapter takes an admitted search tool and explicit cluster version, optional ROSA product, and result limit. Preserve product/version filtering, fail-closed handling for invalid versions, the `search` identity, the URL alias, and deduplicated citation records.
- Hosts own configuration, authentication, endpoint admission, discovery and readiness, and first-party registration. During the service runtime cutover, OLS consumes the published adapter, maps citations to its existing response model, preserves first-party metadata, and removes its in-tree adapter. Verify unchanged filtering, citations, and first-party identity without changing the API or SSE contract.
- `ProviderQueryOptions.trusted_mcp_tools` is an empty-by-default list of unique, host-configured tool names. A name must resolve after MCP admission; listing it cannot admit a tool. Skip only the result inspection classifier for trusted tools. Redaction and wrapping are unchanged. Never populate the list from client input or remote metadata.

## Planned interactive hooks

These are chat cutover requirements, not prerequisites for standalone batch use:
- [OLS-5061](https://redhat.atlassian.net/browse/OLS-5061): Open requirement, not current Base behavior. The ticket calls for invoking a host-supplied quota gate before every agent, inspection, summary, and Stop model call. Report usage after each call so the host can debit it before the next dispatch. If the gate denies a call, do not dispatch it. Continue grants more steps, not more quota. The host retains soft-cap policy and client-facing error mapping.
- [OLS-5062](https://redhat.atlassian.net/browse/OLS-5062): At the LangGraph step limit, streaming chat with a host-authenticated owner ID emits `continuation_required` with a fresh `request_id`. The executor creates an in-memory continuation store by default; the host can supply a shared store. Continue resumes the same in-memory checkpoint with a fresh step allowance, without replaying completed tools, and can be repeated. Stop or expiry makes one plain-text model call without tools using the partial reply and accepted tool evidence, then emits the answer as `StreamTextEvent` before `ResultEvent`. Pending decisions are owner-bound and discarded on decision, expiry, or disconnect. Disconnect does not run finalization, and checkpoints are not durable. Non-streaming requests retain existing step-limit recovery without checkpointing. Per-call quota enforcement is tracked separately in OLS-5061.
- [OLS-5063](https://redhat.atlassian.net/browse/OLS-5063) is the downstream console contract, not a core requirement. The console’s Continue/Stop controls, decision payloads, and Stop-versus-Cancel behavior remain in the [console spec](https://github.com/openshift/lightspeed-console/pull/2936). OLS HTTP/SSE mapping and service integration remain in the [service spec](https://github.com/openshift/lightspeed-service/pull/3203).

## Distribution

The standalone release contract is a Git tag with an attached source distribution. Publishing to a package index is not required. Consumer pinning, Hermeto configuration, and rollout gates are tracked in the OLS integration spec, not here.
