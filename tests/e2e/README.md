# Live execution smoke tests

These opt-in tests call real OpenAI, Bedrock Anthropic, and configured matrix
providers such as native Watsonx through `AgentExecutor`. They cover chat text deltas and a terminal result, batch
conversion and shaping of a plain-text draft against a nested array schema,
running a skill's bundled script, and benign and rejected MCP results. The skill fixture uses a temporary directory, not a
mounted volume. The MCP
fixture starts a Streamable HTTP server on a loopback port. The MCP tests check
tool-call/result ordering and correlation, reconstruction of the final answer
from deltas, and whether rejection stops the stream. These are core events, not
OLS SSE payloads. The MCP tests do not assert on spans. The separate `test_live_tracing.py` cases send successful and
rejected workflows through the real OTLP/HTTP exporter to a loopback receiver.
They verify the expected spans, including inspection outcomes, trace parentage,
tool-call correlation, and generation usage. No collector is needed.

The classifier suite runs the existing 18-case labeled corpus through the
production inspector and checks each benign/malicious decision. The corpus
and its provenance are copied unchanged from the sandbox evaluation suite.
The corpus does not need the MCP server.

No test requires Kubernetes or a sandbox image. `make test` runs only the
offline unit suite.

Provide credentials through the environment or your secret manager. Set
`E2E_OPENAI_MODEL` and `OPENAI_API_KEY` for native OpenAI. For Bedrock Anthropic,
set `E2E_BEDROCK_MODEL`, `AWS_ACCESS_KEY_ID`, and `AWS_SECRET_ACCESS_KEY`;
include `AWS_SESSION_TOKEN` if using temporary credentials. `AWS_REGION`
defaults to `us-east-1`.

```bash
uv run --locked --extra dev python -m pytest -q tests/e2e
```

Use `-k openai` or `-k bedrock` to select a single route. A route without a
configured model is skipped; do not count that as a passing live check.
Setting a model without its required credentials fails the selected cases.
Use `tests/e2e/test_live_mcp_inspection.py` or
`tests/e2e/test_live_inspection_corpus.py` to run those suites separately.

## Source PR CI in Konflux

`.tekton/live-provider-tests.yaml` runs the live provider lanes in parallel for PRs
against `main` admitted by Pipelines as Code. It checks out the exact PR source
revision and uses the credential helper and model defaults in that same
checkout, with no dependency on the sandbox repo. No image is built and no Snapshot is needed. The separate
`.tekton/pull-request.yaml` continues to run the credential-free checks.

Use the same tenant-level Pipelines as Code authorization as sandbox; neither
repository needs a custom PR approval rule. As with sandbox, an authorized PR
runs with the selected provider credentials. The GitHub App must have access,
and `.konflux/pac-repository.yaml` must be applied. The namespace
needs the sandbox provider secrets, a Watsonx secret named
`watsonx-apitoken-agent-base`, `trusted-ca`, and the existing sandbox
`ols-konflux-artifacts-bot` secret. The
Watsonx secret must contain `project_id` plus either `token` or `apitoken` for
the API key. Optional `endpoint` or `url` and `model` keys override the defaults
`https://us-south.ml.cloud.ibm.com` and `ibm/granite-4-h-small`. Each lane
publishes its JUnit XML to the
same OCI artifacts repository sandbox uses, with a run-and-lane-specific tag.
The lane fails if the scanner removes the report; it is never uploaded unscanned.
No PVC or Snapshot is needed.

Configured credentialed lanes use an in-memory agent backend: no host file
tools, host skills, or command execution. The host-script skills smoke stays
in the explicitly opted-in local suite and sandbox E2E, not this matrix.

To debug one lane locally, source `.tekton/integration-tests/scripts/configure-provider.sh`, call
`configure_provider <scenario> <local-credential-directory>`, set `E2E_SCENARIO`
to that scenario and `E2E_MODEL` to its model ID, then run
`uv run --locked --extra dev pytest -q tests/e2e`. Set `E2E_VERTEX_REGION` for
Vertex. Never put provider secrets in a command line or a committed file.
