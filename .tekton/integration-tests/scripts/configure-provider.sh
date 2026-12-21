#!/usr/bin/env bash
# Source and call configure_provider <sandbox scenario> [credential-directory].
configure_provider() {
    CRED_DIR="${2:-/var/run/credentials}"
    CRED_PATH="${CRED_DIR}/token"

    # --- Set up provider credentials on the test runner host ---
    case "${1:?Provider is required}" in
      anthropic-vertex-deepagents)
        if [ ! -f "${CRED_PATH}" ]; then
            echo "error: credential file not found at ${CRED_PATH}" >&2
            return 1
        fi
        export GOOGLE_PROVIDER_CREDENTIALS_PATH="${CRED_PATH}"
        mkdir -p "${HOME}/.config/gcloud"
        cp "${CRED_PATH}" "${HOME}/.config/gcloud/application_default_credentials.json"
        export GOOGLE_APPLICATION_CREDENTIALS="${CRED_PATH}"
        export CLAUDE_CODE_USE_VERTEX=1
        ANTHROPIC_VERTEX_PROJECT_ID=$(python3 -c "import json; print(json.load(open('${CRED_PATH}'))['project_id'])")
        export ANTHROPIC_VERTEX_PROJECT_ID
        ;;
      anthropic-bedrock-deepagents|openai-bedrock-mantle)
        if [ ! -f "${CRED_DIR}/aws_access_key_id" ] || [ ! -f "${CRED_DIR}/aws_secret_access_key" ]; then
            echo "error: bedrock credentials not found under ${CRED_DIR}" >&2
            return 1
        fi
        export AWS_ACCESS_KEY_ID
        AWS_ACCESS_KEY_ID="$(tr -d '[:space:]' < "${CRED_DIR}/aws_access_key_id")"
        export AWS_SECRET_ACCESS_KEY
        AWS_SECRET_ACCESS_KEY="$(tr -d '[:space:]' < "${CRED_DIR}/aws_secret_access_key")"
        if [ -f "${CRED_DIR}/role_arn" ]; then
            export role_arn
            role_arn="$(tr -d '[:space:]' < "${CRED_DIR}/role_arn")"
        fi
        if [ "${CREDENTIAL_SECRET:-}" = "bedrock-role-apitoken" ] && [ -z "${role_arn:-}" ]; then
            echo "error: bedrock-role-apitoken requires role_arn for STS coverage" >&2
            return 1
        fi
        export CLAUDE_CODE_USE_BEDROCK=1
        export AWS_REGION="${AWS_REGION:-us-east-1}"
        ;;
      gemini-vertex-adk)
        if [ ! -f "${CRED_PATH}" ]; then
            echo "error: credential file not found at ${CRED_PATH}" >&2
            return 1
        fi
        export GOOGLE_PROVIDER_CREDENTIALS_PATH="${CRED_PATH}"
        mkdir -p "${HOME}/.config/gcloud"
        cp "${CRED_PATH}" "${HOME}/.config/gcloud/application_default_credentials.json"
        export GOOGLE_APPLICATION_CREDENTIALS="${CRED_PATH}"
        GOOGLE_CLOUD_PROJECT=$(python3 -c "import json; print(json.load(open('${CRED_PATH}'))['project_id'])")
        export GOOGLE_CLOUD_PROJECT
        ;;
      vllm-openai-compatible)
        for key in token endpoint model; do
            if [[ ! -s "${CRED_DIR}/${key}" ]]; then
                echo "error: missing vLLM credential setting: ${key}" >&2
                return 1
            fi
        done
        export OPENAI_PROVIDER_KEY_PATH="${CRED_PATH}"
        OPENAI_BASE_URL=$(<"${CRED_DIR}/endpoint")
        OPENAI_MODEL=$(<"${CRED_DIR}/model")
        : "${OPENAI_BASE_URL:?Missing vLLM endpoint}" "${OPENAI_MODEL:?Missing vLLM model}"
        export OPENAI_BASE_URL OPENAI_MODEL
        unset OPENAI_API_KEY
        ;;
      openai-agents|litellm-openai-compatible)
        if [ ! -f "${CRED_PATH}" ]; then
            echo "error: credential file not found at ${CRED_PATH}" >&2
            return 1
        fi
        export OPENAI_PROVIDER_KEY_PATH="${CRED_PATH}"
        ;;
      anthropic-deepagents)
        if [ ! -f "${CRED_DIR}/apitoken" ]; then
            echo "error: anthropic-apitoken not found at ${CRED_DIR}/apitoken" >&2
            return 1
        fi
        export ANTHROPIC_API_KEY
        ANTHROPIC_API_KEY="$(tr -d '[:space:]' < "${CRED_DIR}/apitoken")"
        ;;
      watsonx-deepagents)
        if [[ -s "${CRED_DIR}/token" ]]; then
            WATSONX_PROVIDER_KEY_PATH="${CRED_DIR}/token"
        elif [[ -s "${CRED_DIR}/apitoken" ]]; then
            WATSONX_PROVIDER_KEY_PATH="${CRED_DIR}/apitoken"
        else
            echo "error: missing Watsonx credential setting: token or apitoken" >&2
            return 1
        fi
        if [[ ! -s "${CRED_DIR}/project_id" ]]; then
            echo "error: missing Watsonx credential setting: project_id" >&2
            return 1
        fi
        if [[ -s "${CRED_DIR}/endpoint" ]]; then
            WATSONX_URL="$(tr -d '[:space:]' < "${CRED_DIR}/endpoint")"
        elif [[ -s "${CRED_DIR}/url" ]]; then
            WATSONX_URL="$(tr -d '[:space:]' < "${CRED_DIR}/url")"
        fi
        if [[ -s "${CRED_DIR}/model" ]]; then
            WATSONX_MODEL="$(tr -d '[:space:]' < "${CRED_DIR}/model")"
        fi
        export WATSONX_PROVIDER_KEY_PATH
        WATSONX_URL="${WATSONX_URL:-https://us-south.ml.cloud.ibm.com}"
        WATSONX_PROJECT_ID="$(tr -d '[:space:]' < "${CRED_DIR}/project_id")"
        WATSONX_MODEL="${WATSONX_MODEL:-ibm/granite-4-h-small}"
        : "${WATSONX_URL:?Missing Watsonx endpoint}" "${WATSONX_PROJECT_ID:?Missing Watsonx project ID}" "${WATSONX_MODEL:?Missing Watsonx model}"
        export WATSONX_URL WATSONX_PROJECT_ID WATSONX_MODEL
        ;;
      azure-openai-agents)
        if [ -f "${CRED_PATH}" ]; then
            # azure-openai secret (key: token) — API key mode
            export AZURE_OPENAI_API_KEY
            AZURE_OPENAI_API_KEY="$(tr -d '[:space:]' < "${CRED_PATH}")"
        elif [ -f "${CRED_DIR}/client_id" ] && [ -f "${CRED_DIR}/client_secret" ] && [ -f "${CRED_DIR}/tenant_id" ]; then
            # azure-openai secret (keys: client_id, client_secret, tenant_id) — Entra ID mode
            export AZURE_CLIENT_ID AZURE_CLIENT_SECRET AZURE_TENANT_ID
            AZURE_CLIENT_ID="$(tr -d '[:space:]' < "${CRED_DIR}/client_id")"
            AZURE_CLIENT_SECRET="$(tr -d '[:space:]' < "${CRED_DIR}/client_secret")"
            AZURE_TENANT_ID="$(tr -d '[:space:]' < "${CRED_DIR}/tenant_id")"
        else
            echo "error: no Azure credentials found under ${CRED_DIR}" >&2
            echo "  Mount azure-openai secret with key 'token' (API key) or keys 'client_id', 'client_secret', 'tenant_id' (Entra ID)" >&2
            return 1
        fi
        # Read endpoint/model/api_version from secret files when present (azure-openai secret),
        # otherwise fall back to env vars or the hardcoded defaults for azureopenai-apitoken
        # and azureopenai-entra-id secrets which contain only auth credentials.
        if [ -z "${AZURE_OPENAI_ENDPOINT:-}" ] && [ -f "${CRED_DIR}/endpoint" ]; then
            export AZURE_OPENAI_ENDPOINT
            AZURE_OPENAI_ENDPOINT="$(tr -d '[:space:]' < "${CRED_DIR}/endpoint")"
        fi
        export AZURE_OPENAI_ENDPOINT="${AZURE_OPENAI_ENDPOINT:-https://ols-test.openai.azure.com/}"
        if [ -z "${AZURE_OPENAI_MODEL:-}" ] && [ -f "${CRED_DIR}/model" ]; then
            export AZURE_OPENAI_MODEL
            AZURE_OPENAI_MODEL="$(tr -d '[:space:]' < "${CRED_DIR}/model")"
        fi
        export AZURE_OPENAI_MODEL="${AZURE_OPENAI_MODEL:-gpt-6-luna}"
        if [ -z "${LIGHTSPEED_PROVIDER_API_VERSION:-}" ] && [ -f "${CRED_DIR}/api_version" ]; then
            export LIGHTSPEED_PROVIDER_API_VERSION
            LIGHTSPEED_PROVIDER_API_VERSION="$(tr -d '[:space:]' < "${CRED_DIR}/api_version")"
        fi
        export LIGHTSPEED_PROVIDER_API_VERSION="${LIGHTSPEED_PROVIDER_API_VERSION:-2025-04-01-preview}"
        export LIGHTSPEED_PROVIDER_URL="${AZURE_OPENAI_ENDPOINT}"
        ;;
      *)
        echo "error: unknown provider: ${1}" >&2
        return 1
        ;;
    esac
}
