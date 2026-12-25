"""Shared query parsing, parameter resolution, and response formatters."""

from __future__ import annotations

import json as _json
import re
from urllib.parse import urlunparse
from bs4 import BeautifulSoup

OVERPASS_MIRRORS = (
    urlunparse(("https", "overpass-api.de", "/api/interpreter", "", "", "")),
    urlunparse(
        ("https", "overpass.kumi.systems", "/api/interpreter", "", "", "")
    ),
)
NOMINATIM_URL = urlunparse(
    ("https", "nominatim.openstreetmap.org", "/search", "", "", "")
)
WIKI_API_URL = urlunparse(
    ("https", "en.wikipedia.org", "/w/api.php", "", "", "")
)

_STOP_WORDS = {
    "best",
    "top",
    "good",
    "restaurants",
    "restaurant",
    "food",
    "places",
    "reviews",
    "recommended",
    "find",
    "the",
    "in",
    "near",
    "me",
    "vegan",
    "vegetarian",
    "gluten-free",
    "halal",
    "2025",
    "2026",
}

def extract_location_and_keywords(query: str) -> tuple[str, list[str], bool]:
  """Extracts city/state location and food keywords from a raw search string."""
  loc_match = re.search(
      r"(?:\bin\s+|\bnear\s+)?([A-Z][a-zA-Z\s]+(?:,\s*[A-Z][a-zA-Z\s]+|\s+[A-Z]{2}))\b|\b(\d{5})\b",
      query,
  )
  location = ""
  clean_query = query
  if loc_match:
    location = (loc_match.group(1) or loc_match.group(2) or "").strip()
    clean_query = query.replace(loc_match.group(0), " ")

  is_vegan = "vegan" in query.lower()
  keywords = [
      w.lower()
      for w in re.findall(r"[a-zA-Z]+", clean_query)
      if w.lower() not in _STOP_WORDS and len(w) > 2
  ]
  return location, keywords, is_vegan

def resolve_search_params(
    query: str,
    location: str | None = None,
    cuisine_or_dish: str | None = None,
) -> tuple[str, list[str], bool]:
  """Prioritizes structured location/cuisine slots; falls back to regex extraction."""
  parsed_loc, parsed_kws, is_vegan = extract_location_and_keywords(query)

  final_location = (location or "").strip() or parsed_loc
  if cuisine_or_dish and cuisine_or_dish.strip():
    final_keywords = [
        w.lower()
        for w in re.findall(r"[a-zA-Z]+", cuisine_or_dish)
        if w.lower() not in _STOP_WORDS and len(w) > 2
    ]
  else:
    final_keywords = parsed_kws

  return final_location, final_keywords, is_vegan

def build_bbox_overpass_ql(
    boundingbox: list[str], keywords: list[str], max_results: int = 5
) -> str:
  """Builds a fast spatial Overpass QL query using Nominatim's [south, north, west, east] bbox."""
  s, n, w, e = boundingbox
  bbox = f"{s},{w},{n},{e}"
  kw_pattern = "|".join(re.escape(k) for k in keywords) if keywords else ""

  if kw_pattern:
    return (
        f"[out:json][timeout:10];("
        f'nwr["amenity"~"restaurant|cafe"]["cuisine"~"{kw_pattern}",i]({bbox});'
        f'nwr["amenity"~"restaurant|cafe"]["name"~"{kw_pattern}",i]({bbox});'
        f");out center {max_results * 3};"
    )
  return f'[out:json][timeout:10];nwr["amenity"="restaurant"]({bbox});out center {max_results * 3};'

def format_overpass_elements(
    elements: list[dict], location_label: str, max_results: int
) -> list[dict]:
  """Converts OpenStreetMap Overpass JSON nodes/ways into normalized result dicts."""
  results: list[dict] = []
  seen_names: set[str] = set()

  for el in elements:
    tags = el.get("tags", {})
    name = tags.get("name", "").strip()
    if not name or name.lower() in seen_names:
      continue
    seen_names.add(name.lower())

    cuisine = tags.get("cuisine", "").replace(";", ", ")
    street = " ".join(
        filter(None, [tags.get("addr:housenumber"), tags.get("addr:street")])
    )
    city = tags.get("addr:city") or location_label
    hours = tags.get("opening_hours", "")
    phone = tags.get("phone") or tags.get("contact:phone", "")
    vegan = tags.get("diet:vegan", "")
    osm_type = el.get("type", "node")
    osm_id = el.get("id", "")

    website = (
        tags.get("website")
        or tags.get("contact:website")
        or urlunparse(
            (
                "https",
                "www.openstreetmap.org",
                f"/{osm_type}/{osm_id}",
                "",
                "",
                "",
            )
        )
    )

    details = []
    if cuisine:
      details.append(f"Cuisine: {cuisine}")
    if street or city:
      details.append(f"Address: {', '.join(filter(None, [street, city]))}")
    if vegan:
      details.append(f"Vegan options: {vegan}")
    if hours:
      details.append(f"Hours: {hours}")
    if phone:
      details.append(f"Phone: {phone}")

    results.append({
        "title": f"{name} ({city})" if city else name,
        "url": website,
        "snippet": " | ".join(details) or f"Restaurant in {city}",
    })
    if len(results) >= max_results:
      break

  return results

def format_nominatim_places(
    places: list[dict], location_label: str, max_results: int
) -> list[dict]:
  """Converts Nominatim place hits into normalized result dicts."""
  results: list[dict] = []
  for p in places:
    display = p.get("display_name", "")
    name = (p.get("name") or display.split(",")[0]).strip()
    if not name:
      continue

    lat, lon = p.get("lat", ""), p.get("lon", "")
    osm_type = p.get("osm_type", "node")
    osm_id = p.get("osm_id", "")

    url = (
        urlunparse(
            (
                "https",
                "www.openstreetmap.org",
                f"/{osm_type}/{osm_id}",
                "",
                "",
                "",
            )
        )
        if osm_id
        else urlunparse((
            "https",
            "https://google.com",
            "/maps/search/",
            "",
            f"api=1&query={lat},{lon}",
            "",
        ))
    )

    extratags = p.get("extratags") or {}
    cuisine = str(extratags.get("cuisine", "")).replace(";", ", ")
    snippet_parts = [f"Address: {display}"]
    if cuisine:
      snippet_parts.insert(0, f"Cuisine: {cuisine}")

    results.append({
        "title": f"{name} ({location_label})" if location_label else name,
        "url": url,
        "snippet": " | ".join(snippet_parts),
    })
    if len(results) >= max_results:
      break
  return results

def parse_wiki_search_json(data: dict | list) -> list[dict]:
  """Parses Wikipedia action=query&list=search JSON into normalized dicts."""
  if isinstance(data, list) and len(data) >= 4:
    titles, descriptions, urls = data[1], data[2], data[3]
    return [
        {"title": t, "url": u, "snippet": d}
        for t, d, u in zip(titles, descriptions, urls)
    ]

  hits = (
      data.get("query", {}).get("search", []) if isinstance(data, dict) else []
  )
  results: list[dict] = []
  for item in hits:
    title = item.get("title", "").strip()
    raw_snippet = item.get("snippet", "")
    clean_snippet = BeautifulSoup(raw_snippet, "html.parser").get_text(
        " ", strip=True
    )
    slug = title.replace(" ", "_")
    article_url = urlunparse(
        ("https", "en.wikipedia.org", f"/wiki/{slug}", "", "", "")
    )
    results.append({
        "title": title,
        "url": article_url,
        "snippet": clean_snippet,
    })
  return results

def parse_mcp_text_blocks(text: str) -> list[dict]:
  """Parses JSON or numbered plain-text blocks returned by an MCP search tool."""
  try:
    parsed = _json.loads(text)
    return parsed if isinstance(parsed, list) else [parsed]
  except Exception:
    pass

  entries = re.split(r"\n(?=\d+\.\s+)", text.strip())
  results: list[dict] = []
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

def is_valid_search_results(results: list[dict]) -> bool:
  """Returns True only when results contain real hits rather than errors or soft bot blocks."""
  if not results:
    return False
  for r in results:
    if "error" in r:
      return False
    snippet = str(r.get("snippet", "")).lower()
    if "bot detection" in snippet or "no results were found" in snippet:
      return False
  return any(r.get("url") or r.get("title") for r in results)
