#############################################################################################
# Run from root folder like this                                                            #
# powershell -ExecutionPolicy Bypass -File .\MCP_Foodie_Agent\tests\test_ddg_with_proxy.ps1 #
# .\MCP_Foodie_Agent\tests\test_ddg_with_proxy.ps1                                          #
#############################################################################################
$ErrorActionPreference = "Stop"

Write-Host "=== Testing DuckDuckGo Client WITH PROXY_URL ===" -ForegroundColor Cyan

# Resolve project root and MCP_Foodie_Agent folder dynamically relative to this script
$AgentRoot = Split-Path -Parent $PSScriptRoot
$RepoRoot  = Split-Path -Parent $AgentRoot
$env:PYTHONPATH = "$AgentRoot;$RepoRoot;$env:PYTHONPATH"

$pythonCode = @"
import os
import json
import asyncio
from dotenv import load_dotenv

load_dotenv()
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
