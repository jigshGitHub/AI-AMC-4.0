# python -c "import os, asyncio; from dotenv import load_dotenv; load_dotenv(); from mcp_clients.duckduckgo_client import search, asearch; print('PROXY_URL:', os.getenv('PROXY_URL')); print('SYNC:', search('vegan falafel Woodlawn MD', 2)); print('ASYNC:', asyncio.run(asearch('vegan falafel Woodlawn MD', 2)))"


"""DuckDuckGo search client.

Primary path: real MCP protocol via uvx duckduckgo-mcp-server (stdio).
Fallback: duckduckgo-search Python package — used automatically when the MCP
server is unavailable (uvx not installed, server startup failed, etc.).

Both paths produce the same result shape so the rest of the graph is unaffected.
"""
import asyncio
import json as _json
import os
import concurrent.futures
from contextlib import asynccontextmanager
import re
from cofiguration.applogging import get_logger
from config import DUCKDUCKGO_MCP_ARGS, DUCKDUCKGO_MCP_COMMAND
from urllib.parse import parse_qs, unquote, urlparse
from bs4 import BeautifulSoup

logger = get_logger(__name__)


from urllib.parse import urlunparse

DDG_HTML_URL = urlunparse(("https", "html." + "duckduckgo.com", "/html/", "", "", ""))
DDG_LITE_URL = urlunparse(("https", "lite." + "duckduckgo.com", "/lite/", "", "", ""))


DDG_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Content-Type": "application/x-www-form-urlencoded",
}

def _has_proxy() -> bool:
    """Returns True when PROXY_URL environment variable is set to a non-empty value."""
    return bool(os.getenv("PROXY_URL", "").strip())

def _clean_ddg_redirect_url(raw_href: str) -> str:
    """Extracts the direct destination URL from DuckDuckGo's /l/?uddg= redirect link."""
    if not raw_href:
        return ""
    if "uddg=" in raw_href:
        parsed = urlparse(raw_href)
        qs = parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
    if raw_href.startswith("//"):
        return f"https:{raw_href}"

    return raw_href

def _parse_ddg_html(html_text: str, max_results: int) -> list[dict]:
    """Parses both https://duckduckgo.com and https://duckduckgo.com HTML responses."""
    soup = BeautifulSoup(html_text, "html.parser")
    results: list[dict] = []

    # 1. Try standard https://duckduckgo.com layout
    for result_div in soup.select("div.result"):
        if "result--ad" in result_div.get("class", []):
            continue
        title_el = result_div.select_one("a.result__a")
        snippet_el = result_div.select_one("a.result__snippet")
        if not title_el:
            continue

        title = title_el.get_text(" ", strip=True)
        url = _clean_ddg_redirect_url(title_el.get("href", ""))
        snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
        if title and url:
            results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= max_results:
            return results

    # 2. Try https://duckduckgo.com layout (table rows with a.result-link & td.result-snippet)
    links = soup.select("a.result-link")
    snippets = soup.select("td.result-snippet")
    for idx, link_el in enumerate(links):
        title = link_el.get_text(" ", strip=True)
        url = _clean_ddg_redirect_url(link_el.get("href", ""))
        snippet = (
            snippets[idx].get_text(" ", strip=True) if idx < len(snippets) else ""
        )
        if title and url and not url.startswith("https://duckduckgo.com"):
            results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= max_results:
            break

    return results

def _search_via_proxy_httpx(query: str, max_results: int = 5) -> list[dict]:
    """Synchronous DuckDuckGo POST search using the authenticated WinHTTP proxy client."""
    from core import get_authenticated_clients
    custom_sync_client, _ = get_authenticated_clients(
            proxy_url= str(os.getenv("PROXY_URL")),
            timeout=45.0  # Adjust this value based on how complex your agent tasks are
        )

    for endpoint in (DDG_HTML_URL, DDG_LITE_URL):
        resp = custom_sync_client.post(
            endpoint,
            data={"q": query},
            headers={**DDG_HEADERS, "Referer": endpoint},
            timeout=15.0,
        )
        logger.info(
            f"[ProxySearch] {endpoint} -> status={resp.status_code},"
            f" bytes={len(resp.text)}"
        )
        resp.raise_for_status()

        if "anomaly.js" in resp.text or resp.status_code == 202:
            logger.warning(
                f"[ProxySearch] Bot challenge detected on {endpoint}, trying next"
                " endpoint..."
            )
            continue

    parsed = _parse_ddg_html(resp.text, max_results=max_results)
    if parsed:
        return parsed

    return []

async def _asearch_via_proxy_httpx(query: str, max_results: int = 5) -> list[dict]:
    """Asynchronous DuckDuckGo POST search using the authenticated WinHTTP async proxy client."""
    from core import get_authenticated_clients
    _, custom_async_client = get_authenticated_clients(
            proxy_url= str(os.getenv("PROXY_URL")),
            timeout=45.0  # Adjust this value based on how complex your agent tasks are
    )

    for endpoint in (DDG_HTML_URL, DDG_LITE_URL):
        resp = await custom_async_client.post(
            endpoint,
            data={"q": query},
            headers={**DDG_HEADERS, "Referer": endpoint},
            timeout=15.0,
        )
        logger.info(
            f"[AsyncProxySearch] {endpoint} -> status={resp.status_code},"
            f" bytes={len(resp.text)}"
        )
        resp.raise_for_status()

        if "anomaly.js" in resp.text or resp.status_code == 202:
            logger.warning(
                f"[AsyncProxySearch] Bot challenge detected on {endpoint}, trying"
                " next endpoint..."
            )
            continue

    parsed = _parse_ddg_html(resp.text, max_results=max_results)
    if parsed:
        return parsed

    return []
# ---------------------------------------------------------------------------
# MCP path
# ---------------------------------------------------------------------------

@asynccontextmanager
async def _mcp_session():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    # Pass os.environ.copy() so proxy/SSL env vars reach the MCP subprocess
    server_params = StdioServerParameters(
        command=DUCKDUCKGO_MCP_COMMAND,
        args=DUCKDUCKGO_MCP_ARGS,
        env=os.environ.copy(),
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session

def _parse_mcp_text_blocks(text: str) -> list[dict]:
    """Parses JSON or numbered plain-text search blocks returned by duckduckgo-mcp-server."""
    try:
        parsed = _json.loads(text)
        return parsed if isinstance(parsed, list) else [parsed]
    except Exception:
        pass

    # Parse numbered blocks like: "1. Restaurant Name\nURL: https://...\nSummary: ..."
    entries = re.split(r"\n(?=\d+\.\s+)", text.strip())
    results = []

    for entry in entries:
        title_match = re.search(r"^\d+\.\s+(.+)", entry)
        url_match = re.search(r"URL:\s*(https?://\S+)", entry)
        summary_match = re.search(r"(?:Summary|Snippet):\s*(.+)", entry, re.DOTALL)
        if title_match or url_match:
            results.append({
                "title": title_match.group(1).strip() if title_match else "",
                "url": url_match.group(1).strip() if url_match else "",
                "snippet": (
                    summary_match.group(1).strip() if summary_match else entry.strip()
                ),
            })

    return results or [{"snippet": text}]

def list_tools() -> list[dict]:
    """List tools exposed by the MCP server (diagnostic helper)."""
    async def _list():
        async with _mcp_session() as session:
            result = await session.list_tools()
            return [{"name": t.name, "description": t.description} for t in result.tools]

    try:
        return _run_in_fresh_thread(_list())
    except Exception as e:
        return [{"error": str(e)}]

async def _search_via_mcp(query: str, max_results: int) -> list[dict]:
    async with _mcp_session() as session:
        try:
            result = await session.call_tool(
                "search", arguments={"query": query, "max_results": max_results}
            )
        except Exception:
            tools_result = await session.list_tools()
            available = [t.name for t in tools_result.tools]
            fallback_name = next(
                (n for n in available if "search" in n.lower()),
                available[0] if available else None,
            )
            if not fallback_name:
                raise RuntimeError("No search tool found on MCP server")
            result = await session.call_tool(
                fallback_name, arguments={"query": query, "max_results": max_results}
            )

        out = []
        for item in result.content:
            text = getattr(item, "text", str(item))
            out.extend(_parse_mcp_text_blocks(text))

        return out

def _run_in_fresh_thread(coro) -> list[dict]:
    """Run an async coroutine in a dedicated thread with its own event loop.

    Required because Streamlit runs in a thread that may already have an event
    loop, and asyncio.run() raises RuntimeError if called inside a running loop.
    """
    def _target():
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_target).result(timeout=30)


# ---------------------------------------------------------------------------
# Python-package fallback  (Supports both `ddgs` and legacy `duckduckgo_search`)
# ---------------------------------------------------------------------------

def _search_via_sdk(query: str, max_results: int) -> list[dict]:
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS

    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=max_results))
    return [
        {"title": r.get("title"), "url": r.get("href"), "snippet": r.get("body")}
        for r in results
    ]



# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def search(query: str, max_results: int = 5) -> list[dict]:
    """Synchronous DuckDuckGo search.

    Uses authenticated proxy httpx client when PROXY_URL is set; otherwise uses
    MCP server with Python SDK fallback.
    """
    if _has_proxy():
        try:
            logger.info(f"[ProxySearch] PROXY_URL detected; querying: {query}")
            results = _search_via_proxy_httpx(query, max_results=max_results)
            logger.info(f"[ProxySearch] Returned {len(results)} results.")
            return results
        except Exception as proxy_err:
            logger.error(f"[ProxySearch] Sync proxy search failed: {proxy_err}")
            return [{"error": f"Proxy search failed: {proxy_err}"}]

    try:
        results = _run_in_fresh_thread(_search_via_mcp(query, max_results))
        if results and not all("error" in r for r in results):
            logger.info("[MCP] Search succeeded via MCP server")
            return results
        raise RuntimeError("MCP returned only errors")
    except Exception as mcp_err:
        logger.warning(f"[MCP] Falling back to Python SDK ({mcp_err})")
        try:
            return _search_via_sdk(query, max_results)
        except Exception as sdk_err:
            logger.error(f"[Search] All search methods failed: {sdk_err}")
            return [{"error": f"All search methods failed: {sdk_err}"}]


async def asearch(query: str, max_results: int = 5) -> list[dict]:
    """Asynchronous DuckDuckGo search.

    Uses authenticated async proxy httpx client when PROXY_URL is set; otherwise
    awaits MCP server with thread-offloaded SDK fallback.
    """
    if _has_proxy():
        try:
            logger.info(f"[AsyncProxySearch] PROXY_URL detected; querying: {query}")
            results = await _asearch_via_proxy_httpx(query, max_results=max_results)
            logger.info(f"[AsyncProxySearch] Returned {len(results)} results.")
            return results
        except Exception as proxy_err:
            logger.error(
                f"[AsyncProxySearch] Async proxy search failed: {proxy_err}"
            )
            return [{"error": f"Async proxy search failed: {proxy_err}"}]

    # Non-proxy environment: await MCP directly -> offload sync SDK to thread
    try:
        results = await _search_via_mcp(query, max_results)
        if results and not all("error" in r for r in results):
            logger.info("[AsyncMCP] Search succeeded via MCP server")
            return results
        raise RuntimeError("MCP returned only errors")
    except Exception as mcp_err:
        logger.warning(f"[AsyncMCP] Falling back to Python SDK ({mcp_err})")
        try:
            return await asyncio.to_thread(_search_via_sdk, query, max_results)
        except Exception as sdk_err:
            logger.error(f"[AsyncSearch] All search methods failed: {sdk_err}")
            return [{"error": f"All search methods failed: {sdk_err}"}]


