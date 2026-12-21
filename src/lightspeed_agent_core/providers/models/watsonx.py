"""Native Watsonx chat model construction for DeepAgents."""

from __future__ import annotations

import asyncio
import inspect
from contextlib import suppress
from threading import Thread
from typing import TYPE_CHECKING, Any, cast

from lightspeed_agent_core.providers.model_config import (
    WatsonxCredentialSource,
    WatsonxProviderParameters,
)

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

    from lightspeed_agent_core.inspection.inspector import ClassifierClient
    from lightspeed_agent_core.providers.model_config import ModelParameters


def _watsonx_params(
    parameters: ModelParameters, reasoning_config: dict[str, Any] | None
) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if reasoning_config:
        if "effort" in reasoning_config:
            params["reasoning_effort"] = reasoning_config["effort"]
        for key in ("chat_template_kwargs", "include_reasoning", "reasoning_effort"):
            if key in reasoning_config:
                params[key] = reasoning_config[key]
    if parameters.max_output_tokens is not None:
        params["max_completion_tokens"] = parameters.max_output_tokens
    if parameters.temperature is not None:
        params["temperature"] = parameters.temperature
    return params


def _run_awaitable_from_sync(awaitable: Any) -> None:
    """Run async cleanup from a synchronous constructor failure path."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(awaitable)
        return

    thread = Thread(target=lambda: asyncio.run(awaitable), daemon=True)
    thread.start()
    thread.join()


def _close_watsonx_http_clients_after_failure(sync_client: Any, async_client: Any) -> None:
    """Best-effort cleanup that never masks the original constructor error."""
    with suppress(Exception):
        close = getattr(sync_client, "close", None)
        if close is not None:
            result = close()
            if inspect.isawaitable(result):
                _run_awaitable_from_sync(result)
    with suppress(Exception):
        async_close = getattr(async_client, "aclose", None)
        if async_close is not None:
            result = async_close()
            if inspect.isawaitable(result):
                _run_awaitable_from_sync(result)


class _WatsonxOwnedHttpClients:
    """Close Watsonx HTTP pools created by this provider constructor."""

    def __init__(self, sync_client: Any, async_client: Any) -> None:
        self._sync_client = sync_client
        self._async_client = async_client

    async def aclose(self) -> None:
        close = getattr(self._sync_client, "close", None)
        if close is not None:
            result = close()
            if inspect.isawaitable(result):
                await result
        async_close = getattr(self._async_client, "aclose", None)
        if async_close is not None:
            result = async_close()
            if inspect.isawaitable(result):
                await result


def create_watsonx_classifier_client(model: BaseChatModel) -> ClassifierClient:
    """Create a Watsonx classifier client using native JSON-schema steering."""
    from lightspeed_agent_core.inspection.client import (
        LangChainClassifierClient,
        _precheck_explicit_attack,
    )
    from lightspeed_agent_core.inspection.models import ClassifierDecision, ClassifierRequest

    class WatsonxClassifierClient(LangChainClassifierClient):
        async def classify(
            self,
            request: ClassifierRequest,
            *,
            deadline: float | None = None,
        ) -> ClassifierDecision:
            if decision := _precheck_explicit_attack(request):
                return decision
            return await super().classify(request, deadline=deadline)

    return WatsonxClassifierClient(model, method="json_schema")


def create_watsonx_model(
    parameters: ModelParameters,
    reasoning_config: dict[str, Any] | None = None,
) -> BaseChatModel:
    """Construct a native Watsonx chat model from explicit route settings."""
    if not parameters.base_url or not parameters.base_url.strip():
        raise ValueError("Watsonx requires a resolved endpoint URL")
    provider = parameters.provider
    if not isinstance(provider, WatsonxProviderParameters) or not provider.project_id:
        raise ValueError("Watsonx requires resolved project settings")
    credentials = parameters.credentials
    if not isinstance(credentials, WatsonxCredentialSource) or not credentials.api_key:
        raise ValueError("Watsonx requires resolved API-key credentials")

    from ibm_watsonx_ai import APIClient, Credentials
    from ibm_watsonx_ai.foundation_models.schema import TextChatParameters
    from langchain_ibm import ChatWatsonx

    from lightspeed_agent_core.connectivity.tls import (
        create_async_http_client,
        create_http_client,
    )

    params = _watsonx_params(parameters, reasoning_config)
    chat_params = TextChatParameters(**params) if params else None
    proxy_options = parameters.proxy_routing.httpx_options() if parameters.proxy_routing else {}
    sync_http_client = create_http_client(**proxy_options)
    async_http_client = create_async_http_client(**proxy_options)
    try:
        api_client = APIClient(
            credentials=Credentials(url=parameters.base_url, api_key=credentials.api_key),
            project_id=provider.project_id,
            httpx_client=sync_http_client,
            async_httpx_client=async_http_client,
        )
        kwargs: dict[str, Any] = {
            "model_id": parameters.model,
            "project_id": provider.project_id,
            "watsonx_client": api_client,
            "params": chat_params,
            "validate_model": False,
        }
        model = ChatWatsonx(**kwargs)
    except Exception:
        _close_watsonx_http_clients_after_failure(sync_http_client, async_http_client)
        raise
    model.__dict__["_lightspeed_owned_resources"] = (
        _WatsonxOwnedHttpClients(sync_http_client, async_http_client),
    )
    return cast("BaseChatModel", model)
