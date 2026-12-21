"""Offline checks for the credentialed core matrix and test configuration."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from lightspeed_agent_core.providers.model_router import resolve_model_route
from tests.e2e.provider_config import scenario_family

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        ("anthropic-vertex-deepagents", "vertex/anthropic"),
        ("anthropic-bedrock-deepagents", "bedrock/anthropic"),
        ("gemini-vertex-adk", "vertex/google"),
        ("openai-agents", "openai"),
        ("anthropic-deepagents", "anthropic"),
        ("azure-openai-agents", "azure"),
        ("vllm-openai-compatible", "openai-compatible"),
        ("openai-bedrock-mantle", "bedrock/mantle"),
        ("watsonx-deepagents", "watsonx"),
    ],
)
def test_scenario_resolves_core_route(scenario: str, expected: str, tmp_path: Path) -> None:
    token = tmp_path / "token"
    token.write_text("synthetic", encoding="utf-8")
    model = "openai.gpt-6-luna" if expected == "bedrock/mantle" else "synthetic-model"
    env = {
        "E2E_MODEL": model,
        "OPENAI_PROVIDER_KEY_PATH": str(token),
        "OPENAI_BASE_URL": "https://example.test/v1",
        "ANTHROPIC_API_KEY": "synthetic",
        "AWS_REGION": "us-east-1",
        "AWS_ACCESS_KEY_ID": "synthetic",
        "AWS_SECRET_ACCESS_KEY": "synthetic",
        "GOOGLE_CLOUD_PROJECT": "synthetic-project",
        "ANTHROPIC_VERTEX_PROJECT_ID": "synthetic-project",
        "E2E_VERTEX_REGION": "global",
        "GOOGLE_APPLICATION_CREDENTIALS": str(token),
        "AZURE_CLIENT_ID": "synthetic",
        "AZURE_CLIENT_SECRET": "synthetic",
        "AZURE_TENANT_ID": "synthetic",
        "AZURE_OPENAI_ENDPOINT": "https://example.test/",
        "LIGHTSPEED_PROVIDER_API_VERSION": "2025-04-01-preview",
        "WATSONX_PROVIDER_KEY_PATH": str(token),
        "WATSONX_URL": "https://us-south.ml.cloud.ibm.com",
        "WATSONX_PROJECT_ID": "synthetic-project",
    }
    route = resolve_model_route(model_family=scenario_family(scenario, env))
    assert route.route == expected
    assert route.model == model


@pytest.mark.parametrize(
    ("env", "setting"),
    [({}, "E2E_MODEL"), ({"E2E_MODEL": "example"}, "OPENAI_PROVIDER_KEY_PATH")],
)
def test_configured_route_requires_model_and_credentials(env: dict, setting: str) -> None:
    with pytest.raises(ValueError, match=setting):
        scenario_family("openai-agents", env)


@pytest.mark.parametrize(
    ("report", "passes"),
    [
        (None, False),
        ("<invalid", False),
        ("<testsuite/>", False),
        ("<testsuite><testcase><skipped/></testcase></testsuite>", False),
        (
            "<testsuites><testsuite><testcase/><testcase><skipped/></testcase></testsuite></testsuites>",
            True,
        ),
    ],
    ids=["missing", "invalid", "empty", "all-skipped", "executed"],
)
def test_live_lane_requires_an_executed_test(
    tmp_path: Path, report: str | None, passes: bool
) -> None:
    path = tmp_path / "junit.xml"
    if report is not None:
        path.write_text(report, encoding="utf-8")
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-c",
            (ROOT / ".tekton/integration-tests/scripts/run-live-lane.sh")
            .read_text()
            .split("<<'CHECK_LIVE_REPORT'\n")[1]
            .rsplit("CHECK_LIVE_REPORT", 1)[0],
            str(path),
        ],
        capture_output=True,
        check=False,
    )
    assert (result.returncode == 0) is passes


@pytest.mark.parametrize("token_file", ["token", "apitoken"])
def test_watsonx_credential_helper_exports_native_route_settings(
    tmp_path: Path, token_file: str
) -> None:
    credentials = tmp_path / "credentials"
    credentials.mkdir()
    (credentials / token_file).write_text("synthetic-token\n", encoding="utf-8")
    (credentials / "project_id").write_text("synthetic-project\n", encoding="utf-8")
    script = ROOT / ".tekton/integration-tests/scripts/configure-provider.sh"

    result = subprocess.run(  # noqa: S603
        [
            "/bin/bash",
            "-c",
            (
                f"set -e; source {script}; configure_provider watsonx-deepagents {credentials}; "
                'printf \'%s\\n\' "$WATSONX_PROVIDER_KEY_PATH" "$WATSONX_URL" '
                '"$WATSONX_PROJECT_ID" "$WATSONX_MODEL"'
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        str(credentials / token_file),
        "https://us-south.ml.cloud.ibm.com",
        "synthetic-project",
        "ibm/granite-4-h-small",
    ]


def test_source_pr_matrix_matches_sandbox_lanes() -> None:
    run = yaml.safe_load((ROOT / ".tekton/live-provider-tests.yaml").read_text())
    annotations = run["metadata"]["annotations"]
    assert annotations["pipelinesascode.tekton.dev/on-cel-expression"] == (
        'event == "pull_request" && target_branch == "main"'
    )
    tasks = run["spec"]["pipelineSpec"]["tasks"]
    assert len(tasks) == 11
    assert {task["name"] for task in tasks} == {
        "vertex-claude",
        "bedrock",
        "bedrock-sts",
        "vertex-gemini",
        "openai",
        "anthropic",
        "azure",
        "azure-entra",
        "vllm",
        "mantle",
        "watsonx",
    }
    for task in tasks:
        assert "runAfter" not in task
        params = {p["name"]: p["value"] for p in task["params"]}
        assert params["report-name"] == task["name"]
        spec = task["taskSpec"]
        step, upload, verify_report, check_status = spec["steps"]
        assert verify_report["name"] == "verify-report-survived-upload"
        assert upload["name"] == "push-artifacts"
        assert check_status["name"] == "fail-if-any-step-failed"
        env = {e["name"]: e["value"] for e in step["env"]}
        assert env["CORE_URL"] == "{{ source_url }}"
        assert env["CORE_REVISION"] == "{{ revision }}"
        assert spec["volumes"][0]["secret"]["secretName"] == "$(params.credential-secret)"
        if task["name"] == "watsonx":
            assert params["credential-secret"] == "watsonx-apitoken-agent-base"
        assert "run-live-lane.sh" in step["script"]
        assert "SNAPSHOT" not in step["script"]
        assert "openshift/lightspeed-agentic-sandbox" not in step["script"]


@pytest.mark.parametrize("present", [False, True], ids=["removed-by-scanner", "retained"])
def test_uploaded_report_must_survive_scanning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, present: bool
) -> None:
    run = yaml.safe_load((ROOT / ".tekton/live-provider-tests.yaml").read_text())
    step = run["spec"]["pipelineSpec"]["tasks"][0]["taskSpec"]["steps"][2]
    monkeypatch.setenv("REPORT_NAME", "openai")
    if present:
        (tmp_path / "openai.xml").write_text("<testsuite/>", encoding="utf-8")
    script = step["script"].replace("/workspace/konflux-artifacts", str(tmp_path))
    result = subprocess.run(
        ["/bin/bash", "-s"],
        input=script,
        text=True,
        capture_output=True,
        check=False,
    )
    assert (result.returncode == 0) is present
