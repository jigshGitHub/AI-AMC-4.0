from __future__ import annotations

import json
import os
from mcp_clients.duckduckgo_client import _search_via_proxy_httpx, _search_via_sdk

try:
  from mcp.server.mcpserver import MCPServer
except ImportError:
  from mcp.server.fastmcp import FastMCP as MCPServer

mcp = MCPServer("search_server")

@mcp.tool()
def search(query: str, max_results: int = 5) -> str:
    """Search for restaurants, menus, and culinary info (proxy-aware)."""
    if os.getenv("PROXY_URL", "").strip():
        results = _search_via_proxy_httpx(query, max_results=max_results)
    else:
        results = _search_via_sdk(query, max_results=max_results)
    return json.dumps(results)

if __name__ == "__main__":
    mcp.run(transport="stdio")
