"""Offline contracts for incremental model routing to DeepAgents."""

from __future__ import annotations

import pytest

from lightspeed_agent_core.providers.models import anthropic


def test_model_route_has_typed_construction_inputs_without_legacy_sdk() -> None:
    from lightspeed_agent_core.providers.model_config import VertexProviderParameters
    from lightspeed_agent_core.providers.model_router import ModelParameters, ResolvedModelRoute

    route = ResolvedModelRoute(
        route="vertex/anthropic",
        model="test-model",
        create_model=anthropic.create_vertex_model,
        model_parameters=ModelParameters(
            model="test-model",
            provider=VertexProviderParameters(project="test-project", region="us-east5"),
        ),
        telemetry_provider="gcp.vertex_ai",
        structured_output_method="json_schema",
    )

    assert route.route == "vertex/anthropic"
    assert route.telemetry_provider == "gcp.vertex_ai"
    assert route.model_parameters.provider.project == "test-project"


@pytest.mark.parametrize(
    ("name", "hosting", "base_url"),
    [
        ("anthropic", "anthropic", "https://gateway.example.test"),
        ("anthropic", "bedrock", None),
        ("anthropic", "vertex", None),
        ("google", "vertex", None),
        ("openai", "openai", "https://llm.example.test/v1"),
    ],
)
@pytest.mark.parametrize("max_output_tokens", [16384, None])
def test_route_passes_family_max_output_tokens_to_model_parameters(
    name: str, hosting: str, base_url: str | None, max_output_tokens: int | None
) -> None:
    from lightspeed_agent_core.providers.model_config import ResolvedModelFamily
    from lightspeed_agent_core.providers.model_router import resolve_model_route

    route = resolve_model_route(
        model_family=ResolvedModelFamily(
            name,  # type: ignore[arg-type]
            (),
            hosting=hosting,  # type: ignore[arg-type]
            model="test-model",
            base_url=base_url,
            max_output_tokens=max_output_tokens,
        )
    )

    assert route.model_parameters.max_output_tokens == max_output_tokens
