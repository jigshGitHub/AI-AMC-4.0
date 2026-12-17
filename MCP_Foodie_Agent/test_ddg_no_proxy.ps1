#################################################################################
# Run from root folder like this .\MCP_Foodie_Agent\tests\test_ddg_no_proxy.ps1 #
#################################################################################
$ErrorActionPreference = "Stop"

Write-Host "=== Testing DuckDuckGo Client WITHOUT PROXY_URL ===" -ForegroundColor Yellow

# Resolve project root and MCP_Foodie_Agent folder dynamically relative to this script
$AgentRoot = Split-Path -Parent $PSScriptRoot
$RepoRoot  = Split-Path -Parent $AgentRoot
$env:PYTHONPATH = "$AgentRoot;$RepoRoot;$env:PYTHONPATH"

# Clear PROXY_URL for this script session only
Remove-Item Env:PROXY_URL -ErrorAction SilentlyContinue

$pythonCode = @"
import os
import json
import asyncio

os.environ.pop('PROXY_URL', None)
print('Active PROXY_URL:', os.getenv('PROXY_URL'))

from mcp_clients.duckduckgo_client import search, asearch

print('\n--- SYNC search() ---')
sync_res = search('best vegan falafel Woodlawn MD', max_results=2)
print(json.dumps(sync_res, indent=2))

print('\n--- ASYNC asearch() ---')
async_res = asyncio.run(asearch('best vegan falafel Woodlawn MD', max_results=2))
print(json.dumps(async_res, indent=2))
"@

python -c $pythonCode
