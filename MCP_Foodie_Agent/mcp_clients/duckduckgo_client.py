"""Unified search facade routing between proxy_search and direct_search."""

from __future__ import annotations

import os
from mcp_clients.direct_search import asearch_direct, list_tools, search_direct
from mcp_clients.proxy_search import asearch_with_proxy, search_with_proxy

def _has_proxy() -> bool:
  return bool(os.getenv("PROXY_URL", "").strip())

def search(
    query: str,
    max_results: int = 5,
    location: str | None = None,
    cuisine_or_dish: str | None = None,
) -> list[dict]:
  if _has_proxy():
    return search_with_proxy(
        query,
        max_results=max_results,
        location=location,
        cuisine_or_dish=cuisine_or_dish,
    )
  return search_direct(
      query,
      max_results=max_results,
      location=location,
      cuisine_or_dish=cuisine_or_dish,
  )

async def asearch(
    query: str,
    max_results: int = 5,
    location: str | None = None,
    cuisine_or_dish: str | None = None,
) -> list[dict]:
  if _has_proxy():
    return await asearch_with_proxy(
        query,
        max_results=max_results,
        location=location,
        cuisine_or_dish=cuisine_or_dish,
    )
  return await asearch_direct(
      query,
      max_results=max_results,
      location=location,
      cuisine_or_dish=cuisine_or_dish,
  )

# # python -c "import os, asyncio; from dotenv import load_dotenv; load_dotenv(); from mcp_clients.duckduckgo_client import search, asearch; print('PROXY_URL:', os.getenv('PROXY_URL')); print('SYNC:', search('vegan falafel Woodlawn MD', 2)); print('ASYNC:', asyncio.run(asearch('vegan falafel Woodlawn MD', 2)))"


# """DuckDuckGo search client.

# Primary path: real MCP protocol via uvx duckduckgo-mcp-server (stdio).
# Fallback: duckduckgo-search Python package — used automatically when the MCP
# server is unavailable (uvx not installed, server startup failed, etc.).

# Both paths produce the same result shape so the rest of the graph is unaffected.
# """
# import asyncio
# import json as _json
# import os
# import concurrent.futures
# from contextlib import asynccontextmanager
# import re
# from cofiguration.applogging import get_logger
# from config import DUCKDUCKGO_MCP_ARGS, DUCKDUCKGO_MCP_COMMAND
# from urllib.parse import parse_qs, unquote, urlparse
# from bs4 import BeautifulSoup

# logger = get_logger(__name__)


# from urllib.parse import urlunparse

# def _has_proxy() -> bool:
#     """Returns True when PROXY_URL environment variable is set to a non-empty value."""
#     return bool(os.getenv("PROXY_URL", "").strip())

# OVERPASS_URL = urlunparse(
#     ("https", "overpass-api.de", "/api/interpreter", "", "", "")
# )
# NOMINATIM_URL = urlunparse(
#     ("https", "nominatim.openstreetmap.org", "/search", "", "", "")
# )
# WIKI_API_URL = urlunparse(
#     ("https", "en.wikipedia.org", "/w/api.php", "", "", "")
# )

# def _extract_location_and_keywords(query: str) -> tuple[str, list[str], bool]:
#     """Extracts city/state location and food keywords from a search query."""
#     # Match patterns like "Woodlawn MD", "Woodlawn, Maryland", "in Mumbai", or 5-digit zip
#     loc_match = re.search(
#         r"(?:\bin\s+)?([A-Z][a-zA-Z\s]+(?:,\s*[A-Z][a-zA-Z\s]+|\s+[A-Z]{2}))\b|\b(\d{5})\b",
#         query,
#     )
#     location = ""
#     clean_query = query
#     if loc_match:
#         location = (loc_match.group(1) or loc_match.group(2) or "").strip()
#         clean_query = query.replace(loc_match.group(0), " ")

#     is_vegan = "vegan" in query.lower()
#     stop_words = {
#         "best",
#         "top",
#         "good",
#         "restaurants",
#         "restaurant",
#         "food",
#         "places",
#         "reviews",
#         "recommended",
#         "find",
#         "the",
#         "in",
#         "near",
#         "me",
#         "vegan",
#         "vegetarian",
#         "gluten-free",
#         "halal",
#         "2025",
#         "2026",
#     }
#     keywords = [
#         w.lower()
#         for w in re.findall(r"[a-zA-Z]+", clean_query)
#         if w.lower() not in stop_words and len(w) > 2
#     ]
#     return location, keywords, is_vegan

# _DISH_TO_OSM_CUISINE = {
#     "falafel": ["middle_eastern", "mediterranean", "lebanese", "greek"],
#     "biryani": ["indian", "pakistani"],
#     "sushi": ["japanese", "sushi"],
#     "ramen": ["japanese", "ramen"],
#     "tacos": ["mexican"],
#     "pad": ["thai"],
#     "pho": ["vietnamese"],
# }

# def _build_overpass_query(
#     lat: float, lon: float, keywords: list[str], is_vegan: bool, radius_m: int = 8000
# ) -> str:
#     """Builds a resilient Overpass QL query matching cuisine tags, dish-to-cuisine aliases, and venue names."""
#     expanded_kws = list(keywords)
#     for kw in keywords:
#         expanded_kws.extend(_DISH_TO_OSM_CUISINE.get(kw, []))
#     expanded_kws = list(dict.fromkeys(expanded_kws))

#     # Avoid strict ["diet:vegan"] filter on OSM because most suburban restaurants omit that tag
#     if expanded_kws:
#         kw_regex = "|".join(re.escape(k) for k in expanded_kws)
#         query_body = f"""
#             nwr["amenity"~"restaurant|cafe|fast_food"]["cuisine"~"{kw_regex}",i](around:{radius_m},{lat},{lon});
#             nwr["amenity"~"restaurant|cafe|fast_food"]["name"~"{kw_regex}",i](around:{radius_m},{lat},{lon});
#             """
#     else:
#         query_body = f'nwr["amenity"~"restaurant|cafe"](around:{radius_m},{lat},{lon});'

#     return f"""[out:json][timeout:12];
#         (
#         {query_body}
#         );
#         out center 15;"""


# def _format_overpass_elements(
#     elements: list[dict], location_label: str, max_results: int
# ) -> list[dict]:
#     """Converts OpenStreetMap Overpass JSON nodes/ways into normalized search result dicts."""
#     results: list[dict] = []
#     seen_names = set()

#     for el in elements:
#         tags = el.get("tags", {})
#         name = tags.get("name", "").strip()
#         if not name or name.lower() in seen_names:
#             continue
#         seen_names.add(name.lower())

#         cuisine = tags.get("cuisine", "").replace(";", ", ")
#         street = " ".join(
#             filter(None, [tags.get("addr:housenumber"), tags.get("addr:street")])
#         )
#         city = tags.get("addr:city") or location_label
#         hours = tags.get("opening_hours", "")
#         phone = tags.get("phone") or tags.get("contact:phone", "")
#         vegan = tags.get("diet:vegan", "")
#         website = (
#             tags.get("website")
#             or tags.get("contact:website")
#             or f"https://openstreetmap.org{el.get('type', 'node')}/{el.get('id')}"
#         )

#         details = []
#         if cuisine:
#             details.append(f"Cuisine: {cuisine}")
#         if street or city:
#             details.append(f"Address: {', '.join(filter(None, [street, city]))}")
#         if vegan:
#             details.append(f"Vegan options: {vegan}")
#         if hours:
#             details.append(f"Hours: {hours}")
#         if phone:
#             details.append(f"Phone: {phone}")

#         results.append({
#             "title": f"{name} ({city})" if city else name,
#             "url": website,
#             "snippet": " | ".join(details) or f"Restaurant in {city}",
#         })
#         if len(results) >= max_results:
#             break

#     return results

# DDG_HTML_URL = urlunparse(("https", "html." + "duckduckgo.com", "/html/", "", "", ""))
# DDG_LITE_URL = urlunparse(("https", "lite." + "duckduckgo.com", "/lite/", "", "", ""))

# OVERPASS_MIRRORS = (
#     urlunparse(("https", "overpass-api.de", "/api/interpreter", "", "", "")),
#     urlunparse(
#         ("https", "overpass.kumi.systems", "/api/interpreter", "", "", "")
#     ),
# )
# async def _asearch_via_overpass_direct(query: str, max_results: int = 5, location: str | None = None, cuisine_or_dish: str | None = None,) -> list[dict]:
#   """Async Nominatim + Overpass venue lookup when DuckDuckGo rate-limits without a proxy."""
#   import httpx

#   headers = {"User-Agent": "FoodieAgent_v2/1.0 (contact@foodieagent.local)"}
#   location, keywords, is_vegan = _resolve_search_params(
#       query, location=location, cuisine_or_dish=cuisine_or_dish
#   )
#   if not location:
#     return []

#   async with httpx.AsyncClient(timeout=15.0, headers=headers) as client:
#     geo_resp = await client.get(
#         NOMINATIM_URL, params={"q": location, "format": "json", "limit": 1}
#     )
#     geo_resp.raise_for_status()
#     geo_data = geo_resp.json()
#     if not geo_data:
#       return []

#     lat, lon = float(geo_data[0]["lat"]), float(geo_data[0]["lon"])
#     ql = _build_overpass_query(lat, lon, keywords, is_vegan)

#     for mirror_url in OVERPASS_MIRRORS:
#       try:
#         op_resp = await client.post(mirror_url, data={"data": ql})
#         op_resp.raise_for_status()
#         elements = op_resp.json().get("elements", [])
#         results = _format_overpass_elements(elements, location, max_results)
#         if results:
#           return results
#       except Exception as err:
#         logger.warning(
#             f"[AsyncOverpassDirect] Mirror {mirror_url} failed: {err}"
#         )
#   return []

# def _search_via_overpass_direct(query: str, max_results: int = 5, location: str | None = None, cuisine_or_dish: str | None = None,) -> list[dict]:
#   """Direct Nominatim + Overpass venue lookup when DuckDuckGo rate-limits without a proxy."""
#   import httpx

#   headers = {"User-Agent": "FoodieAgent_v2/1.0 (contact@foodieagent.local)"}
#   location, keywords, is_vegan = _resolve_search_params(
#       query, location=location, cuisine_or_dish=cuisine_or_dish
#   )
#   if not location:
#     return []

#   with httpx.Client(timeout=15.0, headers=headers) as client:
#     geo_resp = client.get(
#         NOMINATIM_URL, params={"q": location, "format": "json", "limit": 1}
#     )
#     geo_resp.raise_for_status()
#     geo_data = geo_resp.json()
#     if not geo_data:
#       return []

#     lat, lon = float(geo_data[0]["lat"]), float(geo_data[0]["lon"])
#     ql = _build_overpass_query(lat, lon, keywords, is_vegan)

#     for mirror_url in OVERPASS_MIRRORS:
#       try:
#         op_resp = client.post(mirror_url, data={"data": ql})
#         op_resp.raise_for_status()
#         elements = op_resp.json().get("elements", [])
#         results = _format_overpass_elements(elements, location, max_results)
#         if results:
#           return results
#       except Exception as err:
#         logger.warning(f"[OverpassDirect] Mirror {mirror_url} failed: {err}")
#   return []

# DDG_HEADERS = {
#     "User-Agent": (
#         "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
#         "AppleWebKit/537.36 (KHTML, like Gecko) "
#         "Chrome/131.0.0.0 Safari/537.36"
#     ),
#     "Accept": (
#         "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
#     ),
#     "Accept-Language": "en-US,en;q=0.9",
#     "Content-Type": "application/x-www-form-urlencoded",
# }


# def _resolve_search_params(
#     query: str,
#     location: str | None = None,
#     cuisine_or_dish: str | None = None,
# ) -> tuple[str, list[str], bool]:
#   """Uses explicit structured slots when provided; otherwise falls back to regex extraction."""
#   parsed_loc, parsed_kws, is_vegan = _extract_location_and_keywords(query)

#   final_location = (location or "").strip() or parsed_loc
#   if cuisine_or_dish and cuisine_or_dish.strip():
#     final_keywords = [
#         w.lower()
#         for w in re.findall(r"[a-zA-Z]+", cuisine_or_dish)
#         if len(w) > 2
#     ]
#   else:
#     final_keywords = parsed_kws

#   return final_location, final_keywords, is_vegan

# def _clean_ddg_redirect_url(raw_href: str) -> str:
#     """Extracts the direct destination URL from DuckDuckGo's /l/?uddg= redirect link."""
#     if not raw_href:
#         return ""
#     if "uddg=" in raw_href:
#         parsed = urlparse(raw_href)
#         qs = parse_qs(parsed.query)
#         if "uddg" in qs and qs["uddg"]:
#             return unquote(qs["uddg"][0])
#     if raw_href.startswith("//"):
#         return f"https:{raw_href}"

#     return raw_href

# def _parse_ddg_html(html_text: str, max_results: int) -> list[dict]:
#     """Parses both https://duckduckgo.com and https://duckduckgo.com HTML responses."""
#     soup = BeautifulSoup(html_text, "html.parser")
#     results: list[dict] = []

#     # 1. Try standard https://duckduckgo.com layout
#     for result_div in soup.select("div.result"):
#         if "result--ad" in result_div.get("class", []):
#             continue
#         title_el = result_div.select_one("a.result__a")
#         snippet_el = result_div.select_one("a.result__snippet")
#         if not title_el:
#             continue

#         title = title_el.get_text(" ", strip=True)
#         url = _clean_ddg_redirect_url(title_el.get("href", ""))
#         snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
#         if title and url:
#             results.append({"title": title, "url": url, "snippet": snippet})
#         if len(results) >= max_results:
#             return results

#     # 2. Try https://duckduckgo.com layout (table rows with a.result-link & td.result-snippet)
#     links = soup.select("a.result-link")
#     snippets = soup.select("td.result-snippet")
#     for idx, link_el in enumerate(links):
#         title = link_el.get_text(" ", strip=True)
#         url = _clean_ddg_redirect_url(link_el.get("href", ""))
#         snippet = (
#             snippets[idx].get_text(" ", strip=True) if idx < len(snippets) else ""
#         )
#         if title and url and not url.startswith("https://duckduckgo.com"):
#             results.append({"title": title, "url": url, "snippet": snippet})
#         if len(results) >= max_results:
#             break

#     return results

# def _parse_wiki_search_json(data: dict) -> list[dict]:
#   """Parses Wikipedia action=query&list=search JSON into normalized title/url/snippet dicts."""
#   if isinstance(data, list) and len(data) >= 4:
#     titles, descriptions, urls = data[1], data[2], data[3]
#     return [
#         {"title": t, "url": u, "snippet": d}
#         for t, d, u in zip(titles, descriptions, urls)
#     ]

#   hits = data.get("query", {}).get("search", []) if isinstance(data, dict) else []
#   results = []
#   for item in hits:
#     title = item.get("title", "").strip()
#     raw_snippet = item.get("snippet", "")
#     clean_snippet = BeautifulSoup(raw_snippet, "html.parser").get_text(
#         " ", strip=True
#     )
#     slug = title.replace(" ", "_")
#     article_url = urlunparse(
#         ("https", "en.wikipedia.org", f"/wiki/{slug}", "", "", "")
#     )
#     results.append({
#         "title": title,
#         "url": article_url,
#         "snippet": clean_snippet,
#     })
#   return results

# def _format_nominatim_places(
#     places: list[dict], location: str, max_results: int
# ) -> list[dict]:
#   """Converts Nominatim place search hits into normalized restaurant result dicts."""
#   results = []
#   for p in places:
#     display = p.get("display_name", "")
#     name = p.get("name") or display.split(",")[0].strip()
#     if not name:
#       continue
#     lat, lon = p.get("lat", ""), p.get("lon", "")
#     osm_type = p.get("osm_type", "node")
#     osm_id = p.get("osm_id", "")
#     url = (
#         urlunparse(
#             ("https", "www.openstreetmap.org", f"/{osm_type}/{osm_id}", "", "", "")
#         )
#         if osm_id
#         else urlunparse((
#             "https",
#             "https://google.com",
#             "/maps/search/",
#             "",
#             f"api=1&query={lat},{lon}",
#             "",
#         ))
#     )
#     results.append({
#         "title": f"{name} ({location})" if location else name,
#         "url": url,
#         "snippet": f"Address: {display}",
#     })
#     if len(results) >= max_results:
#       break
#   return results

# def _build_nominatim_poi_query(keywords: list[str], location: str, is_vegan: bool = False) -> str:
#   """Maps dish keywords to OSM-searchable restaurant queries (e.g. 'falafel' -> 'Mediterranean restaurant Woodlawn MD')."""
#   mapped = []
#   for kw in keywords:
#     aliases = _DISH_TO_OSM_CUISINE.get(kw)
#     if aliases:
#       mapped.append(aliases[0].replace("_", " "))
#     else:
#       mapped.append(kw)
#   term = " ".join(dict.fromkeys(mapped)) if mapped else "restaurant"
#   if is_vegan and "vegan" not in term.lower():
#     term = f"vegan {term}"
#   if "restaurant" not in term.lower():
#     term = f"{term} restaurant"
#   return f"{term} near {location}".strip()

# def _search_via_proxy_httpx(query: str, max_results: int = 5, location: str | None = None, cuisine_or_dish: str | None = None,) -> list[dict]:
#     """Synchronous DuckDuckGo POST search using the authenticated WinHTTP proxy client."""
#     from core import get_authenticated_clients
#     custom_sync_client, _ = get_authenticated_clients(
#             proxy_url= str(os.getenv("PROXY_URL")),
#             timeout=45.0  # Adjust this value based on how complex your agent tasks are
#         )

#     headers = {"User-Agent": "FoodieAgent_v2/1.0 (contact@foodieagent.local)"}
#     location, keywords, is_vegan = _resolve_search_params(
#        query, location=location, cuisine_or_dish=cuisine_or_dish
#     )

#     if location:
#         # Step 1: Fast Nominatim POI search (returns in <0.5s, never blocks WinHTTP)
#         try:
#             poi_q = _build_nominatim_poi_query(keywords, location,is_vegan)
#             poi_resp = custom_sync_client.request(
#                 "GET",
#                 NOMINATIM_URL,
#                 params={
#                     "q": poi_q,
#                     "format": "json",
#                     "limit": max_results,
#                     "countrycodes": "us",# Remove countrycodes="us" So International Cities Work
#                 },
#                 headers=headers,
#                 content=b"",
#                 timeout=10.0,
#             )
#             poi_resp.raise_for_status()
#             poi_results = _format_nominatim_places(
#                 poi_resp.json(), location, max_results
#             )
#             if poi_results:
#                 logger.info(
#                     f"[ProxySearch] Nominatim POI returned {len(poi_results)} venues"
#                     f" for '{poi_q}'"
#                 )
#                 return poi_results

#             if not poi_results and poi_q.lower() != f"restaurant {location}".lower():
#                 fallback_resp = custom_sync_client.request(
#                     "GET",
#                     NOMINATIM_URL,
#                     params={
#                         "q": f"restaurant {location}",
#                         "format": "json",
#                         "limit": max_results,
#                         "countrycodes": "us", # Remove countrycodes="us" So International Cities Work
#                     },
#                     headers=headers,
#                     content=b"",
#                     timeout=10.0,
#                 )
#                 fallback_resp.raise_for_status()
#                 poi_results = _format_nominatim_places(
#                     fallback_resp.json(), location, max_results
#                 )
#                 return poi_results
#         except Exception as poi_err:
#             logger.warning(f"[ProxySearch] Nominatim POI step failed: {poi_err}")

#     # Step 2: Wikipedia Search API with full snippets
#     wiki_resp = custom_sync_client.request(
#         "GET",
#         WIKI_API_URL,
#         params={
#             "action": "query",
#             "list": "search",
#             "srsearch": " ".join(keywords) or query,
#             "srlimit": max_results,
#             "format": "json",
#         },
#         headers=headers,
#         content=b"",
#         timeout=10.0,
#     )
#     wiki_resp.raise_for_status()
#     return _parse_wiki_search_json(wiki_resp.json())

# async def _asearch_via_proxy_httpx(query: str, max_results: int = 5, location: str | None = None, cuisine_or_dish: str | None = None,) -> list[dict]:
#     """Asynchronous DuckDuckGo POST search using the authenticated WinHTTP async proxy client."""
#     from core import get_authenticated_clients
#     _, custom_async_client = get_authenticated_clients(
#             proxy_url= str(os.getenv("PROXY_URL")),
#             timeout=45.0  # Adjust this value based on how complex your agent tasks are
#     )

#     headers = {"User-Agent": "FoodieAgent_v2/1.0 (contact@foodieagent.local)"}
#     location, keywords, is_vegan = _resolve_search_params(
#        query, location=location, cuisine_or_dish=cuisine_or_dish
#     )

#     if location:
#         try:
#             poi_q = _build_nominatim_poi_query(keywords, location,is_vegan)
#             poi_resp = await custom_async_client.request(
#                 "GET",
#                 NOMINATIM_URL,
#                 params={
#                     "q": poi_q,
#                     "format": "json",
#                     "limit": max_results,
#                     "countrycodes": "us", # Remove countrycodes="us" So International Cities Work
#                 },
#                 headers=headers,
#                 content=b"",
#                 timeout=10.0,
#             )
#             poi_resp.raise_for_status()
#             poi_results = _format_nominatim_places(
#                 poi_resp.json(), location, max_results
#             )
#             if poi_results:
#                 logger.info(
#                     f"[AsyncProxySearch] Nominatim POI returned {len(poi_results)}"
#                     f" venues for '{poi_q}'"
#                 )
#                 return poi_results

#             if not poi_results and poi_q.lower() != f"restaurant {location}".lower():
#                 fallback_resp = await custom_async_client.request(
#                     "GET",
#                     NOMINATIM_URL,
#                     params={
#                         "q": f"restaurant {location}",
#                         "format": "json",
#                         "limit": max_results,
#                         "countrycodes": "us", # Remove countrycodes="us" So International Cities Work
#                     },
#                     headers=headers,
#                     content=b"",
#                     timeout=10.0,
#                 )
#                 fallback_resp.raise_for_status()
#                 poi_results = _format_nominatim_places(
#                     fallback_resp.json(), location, max_results
#                 )
#                 return poi_results
#         except Exception as poi_err:
#             logger.warning(
#                 f"[AsyncProxySearch] Nominatim POI step failed: {poi_err}"
#             )

#     wiki_resp = await custom_async_client.request(
#         "GET",
#         WIKI_API_URL,
#         params={
#             "action": "query",
#             "list": "search",
#             "srsearch": " ".join(keywords) or query,
#             "srlimit": max_results,
#             "format": "json",
#         },
#         headers=headers,
#         content=b"",
#         timeout=10.0,
#     )
#     wiki_resp.raise_for_status()
#     return _parse_wiki_search_json(wiki_resp.json())
# # ---------------------------------------------------------------------------
# # MCP path
# # ---------------------------------------------------------------------------

# def _is_valid_mcp_results(results: list[dict]) -> bool:
#     """Returns True only when MCP results contain real search hits rather than soft bot-block notices."""
#     if not results:
#         return False
#     for r in results:
#         if "error" in r:
#             return False
#         snippet = r.get("snippet", "").lower()
#         if "bot detection" in snippet or "no results were found" in snippet:
#             return False
#     # Ensure at least one item has an actual URL or title
#     return any(r.get("url") or r.get("title") for r in results)

# @asynccontextmanager
# async def _mcp_session():
#     from mcp import ClientSession, StdioServerParameters
#     from mcp.client.stdio import stdio_client

#     # Pass os.environ.copy() so proxy/SSL env vars reach the MCP subprocess
#     # Configures the Subprocess (StdioServerParameters) to define the executable (DUCKDUCKGO_MCP_COMMAND), CLI flags (DUCKDUCKGO_MCP_ARGS), and
#     # environment variables (os.environ.copy()) needed to launch the MCP server process.
#     server_params = StdioServerParameters(
#         command=DUCKDUCKGO_MCP_COMMAND,
#         args=DUCKDUCKGO_MCP_ARGS,
#         env=os.environ.copy(),
#     )

#     # Starts the server as a child process and wires up asynchronous read and write streams over standard input/output.
#     async with stdio_client(server_params) as (read, write):
#         async with ClientSession(read, write) as session:
#             await session.initialize() # Negotiates protocol capabilities with the server and yields an active session object
#             yield session

# def _parse_mcp_text_blocks(text: str) -> list[dict]:
#     """Parses JSON or numbered plain-text search blocks returned by duckduckgo-mcp-server."""
#     try:
#         parsed = _json.loads(text)
#         return parsed if isinstance(parsed, list) else [parsed]
#     except Exception:
#         pass

#     # Parse numbered blocks like: "1. Restaurant Name\nURL: https://...\nSummary: ..."
#     entries = re.split(r"\n(?=\d+\.\s+)", text.strip())
#     results = []

#     for entry in entries:
#         title_match = re.search(r"^\d+\.\s+(.+)", entry)
#         url_match = re.search(r"URL:\s*(https?://\S+)", entry)
#         summary_match = re.search(r"(?:Summary|Snippet):\s*(.+)", entry, re.DOTALL)
#         if title_match or url_match:
#             results.append({
#                 "title": title_match.group(1).strip() if title_match else "",
#                 "url": url_match.group(1).strip() if url_match else "",
#                 "snippet": (
#                     summary_match.group(1).strip() if summary_match else entry.strip()
#                 ),
#             })

#     return results or [{"snippet": text}]

# def list_tools() -> list[dict]:
#     """List tools exposed by the MCP server (diagnostic helper)."""
#     async def _list():
#         async with _mcp_session() as session:
#             result = await session.list_tools()
#             return [{"name": t.name, "description": t.description} for t in result.tools]

#     try:
#         return _run_in_fresh_thread(_list())
#     except Exception as e:
#         return [{"error": str(e)}]

# async def _search_via_mcp(query: str, max_results: int) -> list[dict]:
#     async with _mcp_session() as session:
#         try:
#             logger.info(f"[_search_via_mcp]: {query}")
#             result = await session.call_tool(
#                 "search", arguments={"query": query, "max_results": max_results}
#             )
#             logger.info(f"[_search_via_mcp] result: {result}")
#             if getattr(result, "isError", False):
#                 err_text = (
#                     getattr(result.content[0], "text", "MCP tool error")
#                     if result.content
#                     else "MCP tool error"
#                 )
#                 raise RuntimeError(err_text)
#         except Exception as mcp_tool_err:
#             logger.warning(f"[_search_via_mcp] primary tool failed: {mcp_tool_err}")
#             tools_result = await session.list_tools()
#             available = [t.name for t in tools_result.tools]
#             fallback_name = next(
#                 (n for n in available if "search" in n.lower()),
#                 available[0] if available else None,
#             )
#             if not fallback_name:
#                 raise RuntimeError("No search tool found on MCP server")
#             result = await session.call_tool(
#                 fallback_name, arguments={"query": query, "max_results": max_results}
#             )
#             if getattr(result, "isError", False):
#                 raise RuntimeError("Fallback MCP search tool returned isError=True")

#             logger.info(f"[_search_via_mcp] result: {result}")

#         out = []
#         for item in result.content:
#             text = getattr(item, "text", str(item))
#             out.extend(_parse_mcp_text_blocks(text))

#         logger.info(f"[_search_via_mcp] out: {out}")
#         return out

# def _run_in_fresh_thread(coro) -> list[dict]:
#     """Run an async coroutine in a dedicated thread with its own event loop.

#     Required because Streamlit runs in a thread that may already have an event
#     loop, and asyncio.run() raises RuntimeError if called inside a running loop.
#     """
#     def _ignore_win_pipe_reset(loop, context):
#         exc = context.get("exception")
#         if isinstance(exc, ConnectionResetError):
#             return
#         loop.default_exception_handler(context)

#     def _target():
#         loop = asyncio.new_event_loop()
#         loop.set_exception_handler(_ignore_win_pipe_reset)
#         asyncio.set_event_loop(loop)
#         try:
#             return loop.run_until_complete(coro)
#         finally:
#             loop.close()

#     with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
#         return pool.submit(_target).result(timeout=30)


# # ---------------------------------------------------------------------------
# # Python-package fallback  (Supports both `ddgs` and legacy `duckduckgo_search`)
# # ---------------------------------------------------------------------------

# def _search_via_sdk(query: str, max_results: int) -> list[dict]:
#     try:
#         from ddgs import DDGS
#     except ImportError:
#         from duckduckgo_search import DDGS

#     with DDGS() as ddgs:
#         results = list(ddgs.text(query, max_results=max_results))
#     normalized = []
#     for r in results:
#         href = r.get("href", "") or ""
#         if href.startswith("/"):
#             href = f"https://duckduckgo.com{href}"
#         normalized.append({
#             "title": r.get("title", ""),
#             "url": href,
#             "snippet": r.get("body", ""),
#         })
#     return normalized

# # ---------------------------------------------------------------------------
# # Public API
# # ---------------------------------------------------------------------------

# async def _fallback_search_async(query: str, max_results: int, location: str | None = None, cuisine_or_dish: str | None = None,) -> list[dict]:
#   """Async fallback chain: Proxy path -> DDGS SDK (in thread) -> Async Overpass lookup."""
#   if _has_proxy():
#     try:
#       return await _asearch_via_proxy_httpx(query, max_results,location,cuisine_or_dish)
#     except Exception as proxy_err:
#       logger.error(f"[AsyncSearch] Proxy fallback failed: {proxy_err}")
#       return [{"error": f"All search methods failed: {proxy_err}"}]

#   try:
#     sdk_results = await asyncio.to_thread(_search_via_sdk, query, max_results)
#     if sdk_results and _is_valid_mcp_results(sdk_results):
#       return sdk_results
#   except Exception as sdk_err:
#     logger.warning(
#         f"[AsyncDDGS] SDK failed ({sdk_err}); trying Overpass fallback"
#     )

#   try:
#     osm_results = await _asearch_via_overpass_direct(query, max_results,location,cuisine_or_dish )
#     if osm_results:
#       logger.info(
#           f"[AsyncOverpassDirect] Returned {len(osm_results)} venues"
#       )
#       return osm_results
#   except Exception as osm_err:
#     logger.error(f"[AsyncSearch] All search methods failed: {osm_err}")

#   return [{"error": "All search methods failed: No results found."}]

# def _fallback_search_sync(query: str, max_results: int, location: str | None = None, cuisine_or_dish: str | None = None,) -> list[dict]:
#     """Runs the proxy path or chains Python DDGS SDK -> direct Overpass lookup."""
#     if _has_proxy():
#         try:
#             logger.info(f"[ProxySearch] PROXY_URL detected; querying: {query}")
#             results =  _search_via_proxy_httpx(query, max_results,location,cuisine_or_dish )
#             logger.info(f"[ProxySearch] Returned {len(results)} results.")
#             return results
#         except Exception as proxy_err:
#             logger.error(f"[Search] Proxy fallback failed: {proxy_err}")
#             return [{"error": f"All search methods failed: {proxy_err}"}]

#     try:
#         sdk_results = _search_via_sdk(query, max_results)
#         if sdk_results and _is_valid_mcp_results(sdk_results):
#             return sdk_results
#     except Exception as sdk_err:
#         logger.warning(
#         f"[DDGS] SDK failed ({sdk_err}); trying Overpass direct fallback..."
#         )

#     try:
#         osm_results = _search_via_overpass_direct(query, max_results,location,cuisine_or_dish)
#         if osm_results:
#             logger.info(
#                 f"[OverpassDirect] Returned {len(osm_results)} venues for:"
#                 f" {query}"
#             )
#             return osm_results
#     except Exception as osm_err:
#         logger.error(f"[Search] All search methods failed: {osm_err}")

#     return [{"error": "All search methods failed: No results found."}]

# def search(query: str, max_results: int = 5, location: str | None = None, cuisine_or_dish: str | None = None,) -> list[dict]:
#     """Synchronous DuckDuckGo search.

#     Uses authenticated proxy httpx client when PROXY_URL is set; otherwise uses
#     MCP server with Python SDK fallback.
#     """
#     if _has_proxy():
#         return _fallback_search_sync(query, max_results,location,cuisine_or_dish)

#     try:
#         results = _run_in_fresh_thread(_search_via_mcp(query, max_results))
#         if results and not all("error" in r for r in results):
#             if _is_valid_mcp_results(results):
#                 logger.info("[MCP] Search succeeded via MCP server")
#                 return results
#             raise RuntimeError("MCP returned bot-block or empty results")
#         raise RuntimeError("MCP returned only errors")
#     except Exception as mcp_err:
#         logger.warning(f"[MCP] Falling back to Python SDK ({mcp_err})")
#         return _fallback_search_sync(query, max_results,location,cuisine_or_dish)

# async def asearch(query: str, max_results: int = 5, location: str | None = None, cuisine_or_dish: str | None = None,) -> list[dict]:
#     """Asynchronous DuckDuckGo search.

#     Uses authenticated async proxy httpx client when PROXY_URL is set; otherwise
#     awaits MCP server with thread-offloaded SDK fallback.
#     """
#     if _has_proxy():
#         return await _fallback_search_async(query, max_results,location,cuisine_or_dish)

#     # Non-proxy environment: await MCP directly -> offload sync SDK to thread
#     try:
#         results = await _search_via_mcp(query, max_results)
#         if results and not all("error" in r for r in results):
#             if _is_valid_mcp_results(results):
#                 logger.info("[AsyncMCP] Search succeeded via MCP server")
#                 return results
#             raise RuntimeError("MCP returned bot-block or empty results")
#         raise RuntimeError("MCP returned only errors")
#     except Exception as mcp_err:
#         logger.warning(f"[MCP] Falling back to Python SDK ({mcp_err})")
#         return await _fallback_search_async(query, max_results,location,cuisine_or_dish)

