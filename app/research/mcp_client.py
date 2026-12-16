"""Start the MCP server `papers` and load its tools for the agents."""

from __future__ import annotations

import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@asynccontextmanager
async def open_paper_tools() -> AsyncIterator[list[BaseTool]]:
    """One server process and one session for the life of the app.

    Without an open session the adapter would start a new server for every tool
    call, and the arXiv pacing, kept in the server's memory, would be lost.
    """

    client = MultiServerMCPClient(
        {
            "papers": {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-m", "app.mcp_server"],
                "cwd": str(PROJECT_ROOT),
                "env": dict(os.environ),
            }
        }
    )
    async with client.session("papers") as session:
        yield await load_mcp_tools(session)
