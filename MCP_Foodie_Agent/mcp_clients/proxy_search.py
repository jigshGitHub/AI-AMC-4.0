"""Proxy-authenticated search backend using WinHTTP httpx clients."""

from __future__ import annotations

import os
from urllib.parse import urlunparse
from cofiguration.applogging import get_logger
from mcp_clients.search_utils import (
    NOMINATIM_URL,
    OVERPASS_MIRRORS,
    WIKI_API_URL,
    build_bbox_overpass_ql,
    format_overpass_elements,
    parse_wiki_search_json,
    resolve_search_params,
)

logger = get_logger(__name__)

TAVILY_SEARCH_URL = urlunparse(
    ("https", "https://tavily.com", "/search", "", "", "")
)
PROXY_HEADERS = {"User-Agent": "FoodieAgent_v2/1.0 (contact@foodieagent.local)"}

def _search_tavily_sync(
    client, query: str, max_results: int, api_key: str
) -> list[dict]:
  resp = client.post(
      TAVILY_SEARCH_URL,
      json={
          "api_key": api_key,
          "query": query,
          "max_results": max_results,
      },
      timeout=15.0,
  )
  resp.raise_for_status()
  return [
      {
          "title": r.get("title", ""),
          "url": r.get("url", ""),
          "snippet": r.get("content", ""),
      }
      for r in resp.json().get("results", [])
  ]

async def _asearch_tavily(
    client, query: str, max_results: int, api_key: str
) -> list[dict]:
  resp = await client.post(
      TAVILY_SEARCH_URL,
      json={
          "api_key": api_key,
          "query": query,
          "max_results": max_results,
      },
      timeout=15.0,
  )
  resp.raise_for_status()
  return [
      {
          "title": r.get("title", ""),
          "url": r.get("url", ""),
          "snippet": r.get("content", ""),
      }
      for r in resp.json().get("results", [])
  ]

def search_with_proxy(
    query: str,
    max_results: int = 5,
    location: str | None = None,
    cuisine_or_dish: str | None = None,
) -> list[dict]:
  """Synchronous search routed through the authenticated corporate proxy client."""
  from core import get_authenticated_clients

  sync_client, _ = get_authenticated_clients(
      proxy_url=str(os.getenv("PROXY_URL")),
      timeout=30.0,
  )

  # 1. Optional Tavily Search API (if TAVILY_API_KEY is configured)
  tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
  if tavily_key:
    try:
      results = _search_tavily_sync(sync_client, query, max_results, tavily_key)
      if results:
        logger.info(f"[ProxySearch] Tavily returned {len(results)} results.")
        return results
    except Exception as tav_err:
      logger.warning(f"[ProxySearch] Tavily step skipped: {tav_err}")

  resolved_loc, keywords, _ = resolve_search_params(
      query, location=location, cuisine_or_dish=cuisine_or_dish
  )

  # 2. Generic Spatial Restaurant Search: Nominatim City BBox -> Overpass Spatial Index
  if resolved_loc:
    try:
      geo_resp = sync_client.request(
          "GET",
          NOMINATIM_URL,
          params={"q": resolved_loc, "format": "json", "limit": 1},
          headers=PROXY_HEADERS,
          content=b"",
          timeout=10.0,
      )
      geo_resp.raise_for_status()
      geo_data = geo_resp.json()

      if geo_data and "boundingbox" in geo_data[0]:
        ql = build_bbox_overpass_ql(
            geo_data[0]["boundingbox"], keywords, max_results=max_results
        )
        for mirror_url in OVERPASS_MIRRORS:
          try:
            op_resp = sync_client.request(
                "GET",
                mirror_url,
                params={"data": ql},
                headers=PROXY_HEADERS,
                content=b"",
                timeout=12.0,
            )
            op_resp.raise_for_status()
            elements = op_resp.json().get("elements", [])
            results = format_overpass_elements(
                elements, resolved_loc, max_results
            )
            if results:
              logger.info(
                  f"[ProxySearch] Overpass ({mirror_url}) returned"
                  f" {len(results)} venues."
              )
              return results
          except Exception as mirror_err:
            logger.warning(
                f"[ProxySearch] Overpass mirror {mirror_url} failed:"
                f" {mirror_err}"
            )
    except Exception as geo_err:
      logger.warning(f"[ProxySearch] Spatial venue step skipped: {geo_err}")

  # 3. Fallback: Wikipedia Search API with full snippets
  try:
    wiki_resp = sync_client.request(
        "GET",
        WIKI_API_URL,
        params={
            "action": "query",
            "list": "search",
            "srsearch": " ".join(keywords) or query,
            "srlimit": max_results,
            "format": "json",
        },
        headers=PROXY_HEADERS,
        content=b"",
        timeout=10.0,
    )
    wiki_resp.raise_for_status()
    return parse_wiki_search_json(wiki_resp.json())
  except Exception as wiki_err:
    logger.error(f"[ProxySearch] All proxy search steps failed: {wiki_err}")
    return [{"error": f"Proxy search failed: {wiki_err}"}]

async def asearch_with_proxy(
    query: str,
    max_results: int = 5,
    location: str | None = None,
    cuisine_or_dish: str | None = None,
) -> list[dict]:
  """Asynchronous search routed through the authenticated corporate proxy client."""
  from core import get_authenticated_clients

  _, async_client = get_authenticated_clients(
      proxy_url=str(os.getenv("PROXY_URL")),
      timeout=30.0,
  )

  tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
  if tavily_key:
    try:
      results = await _asearch_tavily(
          async_client, query, max_results, tavily_key
      )
      if results:
        logger.info(
            f"[AsyncProxySearch] Tavily returned {len(results)} results."
        )
        return results
    except Exception as tav_err:
      logger.warning(f"[AsyncProxySearch] Tavily step skipped: {tav_err}")

  resolved_loc, keywords, _ = resolve_search_params(
      query, location=location, cuisine_or_dish=cuisine_or_dish
  )

  if resolved_loc:
    try:
      geo_resp = await async_client.request(
          "GET",
          NOMINATIM_URL,
          params={"q": resolved_loc, "format": "json", "limit": 1},
          headers=PROXY_HEADERS,
          content=b"",
          timeout=10.0,
      )
      geo_resp.raise_for_status()
      geo_data = geo_resp.json()

      if geo_data and "boundingbox" in geo_data[0]:
        ql = build_bbox_overpass_ql(
            geo_data[0]["boundingbox"], keywords, max_results=max_results
        )
        for mirror_url in OVERPASS_MIRRORS:
          try:
            op_resp = await async_client.request(
                "GET",
                mirror_url,
                params={"data": ql},
                headers=PROXY_HEADERS,
                content=b"",
                timeout=12.0,
            )
            op_resp.raise_for_status()
            elements = op_resp.json().get("elements", [])
            results = format_overpass_elements(
                elements, resolved_loc, max_results
            )
            if results:
              logger.info(
                  f"[AsyncProxySearch] Overpass ({mirror_url}) returned"
                  f" {len(results)} venues."
              )
              return results
          except Exception as mirror_err:
            logger.warning(
                f"[AsyncProxySearch] Overpass mirror {mirror_url} failed:"
                f" {mirror_err}"
            )
    except Exception as geo_err:
      logger.warning(
          f"[AsyncProxySearch] Spatial venue step skipped: {geo_err}"
      )

  try:
    wiki_resp = await async_client.request(
        "GET",
        WIKI_API_URL,
        params={
            "action": "query",
            "list": "search",
            "srsearch": " ".join(keywords) or query,
            "srlimit": max_results,
            "format": "json",
        },
        headers=PROXY_HEADERS,
        content=b"",
        timeout=10.0,
    )
    wiki_resp.raise_for_status()
    return parse_wiki_search_json(wiki_resp.json())
  except Exception as wiki_err:
    logger.error(
        f"[AsyncProxySearch] All proxy search steps failed: {wiki_err}"
    )
    return [{"error": f"Async proxy search failed: {wiki_err}"}]
