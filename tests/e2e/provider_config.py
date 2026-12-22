"""Translate the sandbox runner's provider environment into a core route."""

from collections.abc import Mapping
from pathlib import Path

from lightspeed_agent_core.providers import model_config as config


def scenario_family(scenario: str, env: Mapping[str, str]) -> config.ResolvedModelFamily:
    def required(name: str) -> str:
        value = env.get(name)
        if not value:
            raise ValueError(f"{name} is required for {scenario}")
        return value

    model = required("E2E_MODEL")
    match scenario:
        case "openai-agents" | "vllm-openai-compatible":
            path = Path(required("OPENAI_PROVIDER_KEY_PATH"))
            key = path.read_text(encoding="utf-8").strip()
            if not key:
                raise ValueError("OpenAI credential file is empty")
            return config.ResolvedModelFamily(
                "openai",
                (),
                hosting="openai",
                model=model,
                api_key=key,
                base_url=required("OPENAI_BASE_URL") if scenario.startswith("vllm-") else None,
            )
        case "anthropic-deepagents":
            return config.ResolvedModelFamily(
                "anthropic",
                (),
                hosting="anthropic",
                model=model,
                credentials=config.AnthropicCredentialSource(api_key=required("ANTHROPIC_API_KEY")),
            )
        case "watsonx-deepagents":
            path = Path(required("WATSONX_PROVIDER_KEY_PATH"))
            key = path.read_text(encoding="utf-8").strip()
            if not key:
                raise ValueError("Watsonx credential file is empty")
            return config.ResolvedModelFamily(
                "watsonx",
                (),
                hosting="watsonx",
                model=model,
                base_url=required("WATSONX_URL"),
                provider=config.WatsonxProviderParameters(
                    project_id=required("WATSONX_PROJECT_ID")
                ),
                credentials=config.WatsonxCredentialSource(api_key=key),
            )
        case "anthropic-bedrock-deepagents" | "openai-bedrock-mantle":
            return config.ResolvedModelFamily(
                "anthropic",  # The Bedrock router dispatches openai.* model IDs to Mantle.
                (),
                hosting="bedrock",
                model=model,
                provider=config.BedrockProviderParameters(region=required("AWS_REGION")),
                credentials=config.BedrockCredentialSource(
                    access_key_id=required("AWS_ACCESS_KEY_ID"),
                    secret_access_key=required("AWS_SECRET_ACCESS_KEY"),
                    session_token=env.get("AWS_SESSION_TOKEN"),
                    role_arn=env.get("role_arn"),
                ),
            )
        case "anthropic-vertex-deepagents" | "gemini-vertex-adk":
            gemini = scenario == "gemini-vertex-adk"
            return config.ResolvedModelFamily(
                "google" if gemini else "anthropic",
                (),
                hosting="vertex",
                model=model,
                provider=config.VertexProviderParameters(
                    project=required(
                        "GOOGLE_CLOUD_PROJECT" if gemini else "ANTHROPIC_VERTEX_PROJECT_ID"
                    ),
                    region=required("E2E_VERTEX_REGION"),
                ),
                credentials=config.VertexCredentialSource(
                    credentials_file=Path(required("GOOGLE_APPLICATION_CREDENTIALS")),
                ),
            )
        case "azure-openai-agents":
            azure_credentials: config.AzureCredentialSource
            if env.get("AZURE_OPENAI_API_KEY"):
                azure_credentials = config.AzureApiKeyCredentialSource(
                    api_key=required("AZURE_OPENAI_API_KEY"),
                )
            else:
                azure_credentials = config.AzureEntraCredentialSource(
                    tenant_id=required("AZURE_TENANT_ID"),
                    client_id=required("AZURE_CLIENT_ID"),
                    client_secret=required("AZURE_CLIENT_SECRET"),
                )
            return config.ResolvedModelFamily(
                "openai",
                (),
                hosting="azure",
                model=model,
                base_url=required("AZURE_OPENAI_ENDPOINT"),
                provider=config.AzureProviderParameters(
                    api_version=required("LIGHTSPEED_PROVIDER_API_VERSION")
                ),
                credentials=azure_credentials,
            )
        case _:
            raise ValueError(f"Unsupported E2E scenario: {scenario}")
