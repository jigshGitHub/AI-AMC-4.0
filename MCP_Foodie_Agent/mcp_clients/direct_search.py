"""Direct (non-proxy) search backend: MCP stdio server -> DDGS SDK -> Direct Overpass."""

from __future__ import annotations

import asyncio
import concurrent.futures
from contextlib import asynccontextmanager
import os
from pathlib import Path
from cofiguration.applogging import get_logger
from config import DUCKDUCKGO_MCP_ARGS, DUCKDUCKGO_MCP_COMMAND
import httpx
from mcp_clients.search_utils import (
    NOMINATIM_URL,
    OVERPASS_MIRRORS,
    build_bbox_overpass_ql,
    format_overpass_elements,
    is_valid_search_results,
    parse_mcp_text_blocks,
    resolve_search_params,
)

logger = get_logger(__name__)

DIRECT_HEADERS = {"User-Agent": "FoodieAgent_v2/1.0 (contact@foodieagent.local)"}

@asynccontextmanager
async def _mcp_session():
  from mcp import ClientSession, StdioServerParameters
  from mcp.client.stdio import stdio_client

  agent_root = str(Path(__file__).resolve().parents[1])
  env = os.environ.copy()
  existing_pp = env.get("PYTHONPATH", "")
  env["PYTHONPATH"] = (
      f"{agent_root};{existing_pp}" if existing_pp else agent_root
  )

  server_params = StdioServerParameters(
      command=DUCKDUCKGO_MCP_COMMAND,
      args=DUCKDUCKGO_MCP_ARGS,
      env=env,
  )
  async with stdio_client(server_params) as (read, write):
    async with ClientSession(read, write) as session:
      await session.initialize()
      yield session

async def _search_via_mcp(query: str, max_results: int) -> list[dict]:
  async with _mcp_session() as session:
    try:
      result = await session.call_tool(
          "search", arguments={"query": query, "max_results": max_results}
      )
      if getattr(result, "isError", False):
        raise RuntimeError("MCP primary tool returned isError=True")
    except Exception as primary_err:
      logger.warning(f"[_search_via_mcp] primary tool failed: {primary_err}")
      tools_result = await session.list_tools()
      available = [t.name for t in tools_result.tools]
      fallback_name = next(
          (n for n in available if "search" in n.lower() and n != "search"),
          None,
      )
      if not fallback_name:
        raise RuntimeError(f"MCP search failed: {primary_err}")
      result = await session.call_tool(
          fallback_name, arguments={"query": query, "max_results": max_results}
      )
      if getattr(result, "isError", False):
        raise RuntimeError("Fallback MCP tool returned isError=True")

    out: list[dict] = []
    for item in result.content:
      text = getattr(item, "text", str(item))
      out.extend(parse_mcp_text_blocks(text))
    return out

def _run_in_fresh_thread(coro) -> list[dict]:
  def _ignore_win_pipe_reset(loop, context):
    if isinstance(context.get("exception"), ConnectionResetError):
      return
    loop.default_exception_handler(context)

  def _target():
    loop = asyncio.new_event_loop()
    loop.set_exception_handler(_ignore_win_pipe_reset)
    asyncio.set_event_loop(loop)
    try:
      return loop.run_until_complete(coro)
    finally:
      loop.close()

  with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
    return pool.submit(_target).result(timeout=30)

def _search_via_sdk(query: str, max_results: int) -> list[dict]:
  try:
    from ddgs import DDGS
  except ImportError:
    from duckduckgo_search import DDGS

  with DDGS() as ddgs:
    results = list(ddgs.text(query, max_results=max_results))

  normalized: list[dict] = []
  for r in results:
    href = r.get("href", "") or ""
    if href.startswith("/"):
      href = f"https://duckduckgo.com{href}"
    normalized.append({
        "title": r.get("title", ""),
        "url": href,
        "snippet": r.get("body", ""),
    })
  return normalized

def _search_via_overpass_direct(
    query: str,
    max_results: int = 5,
    location: str | None = None,
    cuisine_or_dish: str | None = None,
) -> list[dict]:
  resolved_loc, keywords, _ = resolve_search_params(
      query, location=location, cuisine_or_dish=cuisine_or_dish
  )
  if not resolved_loc:
    return []

  with httpx.Client(timeout=15.0, headers=DIRECT_HEADERS) as client:
    geo_resp = client.get(
        NOMINATIM_URL,
        params={"q": resolved_loc, "format": "json", "limit": 1},
    )
    geo_resp.raise_for_status()
    geo_data = geo_resp.json()
    if not geo_data or "boundingbox" not in geo_data[0]:
      return []

    ql = build_bbox_overpass_ql(
        geo_data[0]["boundingbox"], keywords, max_results=max_results
    )
    for mirror_url in OVERPASS_MIRRORS:
      try:
        op_resp = client.get(mirror_url, params={"data": ql})
        op_resp.raise_for_status()
        results = format_overpass_elements(
            op_resp.json().get("elements", []), resolved_loc, max_results
        )
        if results:
          return results
      except Exception as err:
        logger.warning(f"[OverpassDirect] Mirror {mirror_url} failed: {err}")
  return []

async def _asearch_via_overpass_direct(
    query: str,
    max_results: int = 5,
    location: str | None = None,
    cuisine_or_dish: str | None = None,
) -> list[dict]:
  resolved_loc, keywords, _ = resolve_search_params(
      query, location=location, cuisine_or_dish=cuisine_or_dish
  )
  if not resolved_loc:
    return []

  async with httpx.AsyncClient(timeout=15.0, headers=DIRECT_HEADERS) as client:
    geo_resp = await client.get(
        NOMINATIM_URL,
        params={"q": resolved_loc, "format": "json", "limit": 1},
    )
    geo_resp.raise_for_status()
    geo_data = geo_resp.json()
    if not geo_data or "boundingbox" not in geo_data[0]:
      return []

    ql = build_bbox_overpass_ql(
        geo_data[0]["boundingbox"], keywords, max_results=max_results
    )
    for mirror_url in OVERPASS_MIRRORS:
      try:
        op_resp = await client.get(mirror_url, params={"data": ql})
        op_resp.raise_for_status()
        results = format_overpass_elements(
            op_resp.json().get("elements", []), resolved_loc, max_results
        )
        if results:
          return results
      except Exception as err:
        logger.warning(
            f"[AsyncOverpassDirect] Mirror {mirror_url} failed: {err}"
        )
  return []

def search_direct(
    query: str,
    max_results: int = 5,
    location: str | None = None,
    cuisine_or_dish: str | None = None,
) -> list[dict]:
  """Synchronous direct search: MCP stdio server -> DDGS SDK -> Overpass BBox."""
  try:
    results = _run_in_fresh_thread(_search_via_mcp(query, max_results))
    if is_valid_search_results(results):
      logger.info("[MCP] Search succeeded via MCP server")
      return results
    raise RuntimeError("MCP returned bot-block or empty results")
  except Exception as mcp_err:
    logger.warning(f"[MCP] Falling back to Python SDK ({mcp_err})")

  try:
    sdk_results = _search_via_sdk(query, max_results)
    if is_valid_search_results(sdk_results):
      return sdk_results
  except Exception as sdk_err:
    logger.warning(f"[DDGS] SDK failed ({sdk_err}); trying Overpass fallback")

  try:
    osm_results = _search_via_overpass_direct(
        query,
        max_results=max_results,
        location=location,
        cuisine_or_dish=cuisine_or_dish,
    )
    if osm_results:
      return osm_results
  except Exception as osm_err:
    logger.error(f"[DirectSearch] All search methods failed: {osm_err}")

  return [{"error": "All direct search methods failed: No results found."}]

async def asearch_direct(
    query: str,
    max_results: int = 5,
    location: str | None = None,
    cuisine_or_dish: str | None = None,
) -> list[dict]:
  """Asynchronous direct search: MCP stdio server -> DDGS SDK -> Async Overpass BBox."""
  try:
    results = await _search_via_mcp(query, max_results)
    if is_valid_search_results(results):
      logger.info("[AsyncMCP] Search succeeded via MCP server")
      return results
    raise RuntimeError("MCP returned bot-block or empty results")
  except Exception as mcp_err:
    logger.warning(f"[AsyncMCP] Falling back to Python SDK ({mcp_err})")

  try:
    sdk_results = await asyncio.to_thread(_search_via_sdk, query, max_results)
    if is_valid_search_results(sdk_results):
      return sdk_results
  except Exception as sdk_err:
    logger.warning(
        f"[AsyncDDGS] SDK failed ({sdk_err}); trying Overpass fallback"
    )

  try:
    osm_results = await _asearch_via_overpass_direct(
        query,
        max_results=max_results,
        location=location,
        cuisine_or_dish=cuisine_or_dish,
    )
    if osm_results:
      return osm_results
  except Exception as osm_err:
    logger.error(f"[AsyncDirectSearch] All search methods failed: {osm_err}")

  return [{"error": "All direct search methods failed: No results found."}]

def list_tools() -> list[dict]:
  """Diagnostic helper listing tools exposed by the configured MCP server."""

  async def _list():
    async with _mcp_session() as session:
      result = await session.list_tools()
      return [
          {"name": t.name, "description": t.description} for t in result.tools
      ]

  try:
    return _run_in_fresh_thread(_list())
  except Exception as e:
    return [{"error": str(e)}]
