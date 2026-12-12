"""RHOKP MCP client for OpenShift documentation search."""

import json
import logging
import re
from collections.abc import Iterator
from typing import Any, TypedDict

from langchain_core.tools import BaseTool
from langchain_core.tools.structured import StructuredTool

from lightspeed_agent_core.execution_types import RHOKPCitation as RHOKPCitation

logger = logging.getLogger(__name__)


class ProductFilter(TypedDict):
    """RHOKP search product filter input."""

    product: str
    versions: list[str]


_VERSION_PATTERN = re.compile(r"\s*(\d+)\.(\d+)(?:\.\d+)?\s*")
_OPENSHIFT_PRODUCT = "openshift_container_platform"
_RHOKP_TOOL_NAME = "search"


def _product_filters(*, cluster_version: str, rosa_product: str) -> list[ProductFilter] | None:
    """Build RHOKP product/version filters from host-supplied settings."""
    match = _VERSION_PATTERN.fullmatch(cluster_version)
    if match is None:
        return None

    major_minor = f"{match.group(1)}.{match.group(2)}"
    products: list[ProductFilter] = [{"product": _OPENSHIFT_PRODUCT, "versions": [major_minor]}]
    rosa_product = rosa_product.strip()
    if rosa_product:
        products.append({"product": rosa_product, "versions": [major_minor]})
    return products


def _normalize_result_for_model(value: Any) -> Any:
    """Add the documented ``docs_url`` alias to RHOKP citation URLs."""
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return value
        normalized = _normalize_result_for_model(decoded)
        if normalized != decoded:
            return json.dumps(normalized, ensure_ascii=False, default=str)
        return value
    if isinstance(value, dict):
        normalized = {key: _normalize_result_for_model(nested) for key, nested in value.items()}
        online_source_url = normalized.get("online_source_url")
        if "docs_url" not in normalized and isinstance(online_source_url, str):
            normalized["docs_url"] = online_source_url
        return normalized
    if isinstance(value, (list, tuple)):
        return [_normalize_result_for_model(item) for item in value]
    return value


def _serialize_result(result: Any) -> str:
    """Serialize normalized MCP search output for the model and result processor."""
    normalized = _normalize_result_for_model(result)
    if isinstance(normalized, str):
        return normalized
    return json.dumps(normalized, ensure_ascii=False, default=str)


def _iter_json_values(value: Any) -> Iterator[dict[str, Any]]:
    """Yield nested JSON values, decoding JSON strings where possible."""
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return
        yield from _iter_json_values(decoded)
    elif isinstance(value, dict):
        yield value
        for nested in value.values():
            yield from _iter_json_values(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            yield from _iter_json_values(nested)


def _referenced_documents(result: Any) -> list[RHOKPCitation]:
    """Extract citation URLs and titles from RHOKP search results."""
    references: list[RHOKPCitation] = []
    seen_urls: set[str] = set()
    for item in _iter_json_values(result):
        url = item.get("online_source_url") or item.get("docs_url")
        if not isinstance(url, str) or not url or url in seen_urls:
            continue
        title = item.get("title") or item.get("doc_title") or ""
        references.append(RHOKPCitation(text="", doc_url=url, doc_title=str(title)))
        seen_urls.add(url)
    return references


def get_openshift_docs_tool(
    *, search_tool: BaseTool, cluster_version: str, max_results: int, rosa_product: str = ""
) -> StructuredTool:
    """Wrap an already-admitted RHOKP search tool with cluster filtering and citations."""

    def _error(detail: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
        return [
            {
                "type": "text",
                "text": json.dumps({"error": "documentation_search_failed", "detail": detail}),
            }
        ], {}

    async def _search(query: str) -> tuple[list[dict[str, str]], dict[str, Any]]:
        """Call RHOKP search with code-enforced cluster filters."""
        products = _product_filters(cluster_version=cluster_version, rosa_product=rosa_product)
        if products is None:
            return _error("cluster_version_unavailable")

        try:
            result = await search_tool.ainvoke(
                {"query": query, "products": products, "rows": max_results}
            )
        except Exception:
            logger.exception("OpenShift docs tool: RHOKP MCP search failed")
            return _error("mcp_search_failed")

        references = _referenced_documents(result)
        output = [{"type": "text", "text": _serialize_result(result)}]
        return output, {"referenced_documents": references}

    return StructuredTool.from_function(
        coroutine=_search,
        response_format="content_and_artifact",
        name=_RHOKP_TOOL_NAME,
        description=(
            "Search published Red Hat OpenShift documentation through RHOKP. "
            "Returns documentation results and citations; cite source URLs from results."
        ),
        metadata={
            "annotations": {"readOnlyHint": True},
        },
    )
