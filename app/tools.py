"""External tools exposed to the graph.

Currently one tool: a DuckDuckGo web search used *only* as a fallback when the
PDF genuinely has no relevant content and `ENABLE_WEB_FALLBACK=true`. It is
declared with the `@tool` decorator so it can also be bound to a tool-calling
model if the workflow is extended to an agent later.
"""

from __future__ import annotations

import logging

from langchain_core.tools import tool

from app.config import get_settings

logger = logging.getLogger(__name__)


@tool("web_search")
def web_search(query: str) -> str:
    """Search the public web and return short titled snippets with source URLs.

    Use only when the indexed document cannot answer the question.
    """
    s = get_settings()
    try:
        from langchain_community.tools import DuckDuckGoSearchResults
    except ImportError:  # pragma: no cover
        return ""

    try:
        results = DuckDuckGoSearchResults(
            num_results=s.web_results, output_format="list"
        ).invoke(query)
    except Exception as exc:  # pragma: no cover - network dependent
        logger.warning("Web search failed: %s", exc)
        return ""

    if isinstance(results, str):
        return results

    lines = []
    for item in results:
        title = item.get("title", "")
        snippet = item.get("snippet", "")
        link = item.get("link", "")
        lines.append(f"- {title}: {snippet} (source: {link})")
    return "\n".join(lines)
