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

## Distribution

The core is developed and released independently of its hosts. Releases are
explicit, versioned source distributions attached to GitHub releases. Consumers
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
