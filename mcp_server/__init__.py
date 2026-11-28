"""
Dual-mode dispatch for MCP tools.

  USE_MCP_TRANSPORT=true  → pipeline calls tools via langchain_mcp_adapters
                            (spawns industrial_tools.py as a subprocess)
  USE_MCP_TRANSPORT=false → pipeline calls _impl functions directly (default,
                            required for Streamlit Community Cloud)

Usage in graph nodes:
    from mcp_server import get_tools
    tools = await get_tools()          # returns dict[str, callable]
    result = await tools["parse_tag_metadata"](tag_name="101_TI_401A.PV")
"""

import os
from typing import Any

# Direct imports — always available regardless of transport mode
from mcp_server.industrial_tools import (
    _parse_tag_metadata_impl,
    _validate_measurement_compatibility_impl,
    _check_telemetry_quality_impl,
)

_USE_MCP = os.getenv("USE_MCP_TRANSPORT", "false").lower() == "true"


# ── Direct-call wrappers (async-compatible, same interface as MCP tools) ──

async def _call(fn, **kwargs) -> dict:
    """Thin async wrapper so callers use `await` uniformly."""
    return fn(**kwargs)


class _DirectTools:
    """Dict-like object that wraps impl functions as async callables."""

    _registry = {
        "parse_tag_metadata":               _parse_tag_metadata_impl,
        "validate_measurement_compatibility": _validate_measurement_compatibility_impl,
        "check_telemetry_quality":          _check_telemetry_quality_impl,
    }

    def __getitem__(self, name: str):
        fn = self._registry[name]
        async def _wrapper(**kwargs) -> Any:
            return fn(**kwargs)
        return _wrapper

    # Convenience: also support .ainvoke({"key": val}) to match LangChain tool API
    def get_langchain_style(self) -> dict:
        """
        Returns tools as objects with an .ainvoke(input_dict) method,
        matching the interface used by langchain_mcp_adapters tools.
        This keeps node code identical regardless of transport mode.
        """
        class _Tool:
            def __init__(self, fn):
                self._fn = fn
            async def ainvoke(self, inputs: dict) -> Any:
                return self._fn(**inputs)

        return {name: _Tool(fn) for name, fn in self._registry.items()}


async def get_tools() -> dict:
    """
    Return MCP tools as a dict of objects with .ainvoke(input_dict).

    In direct mode: wraps _impl functions with an .ainvoke shim.
    In MCP mode:    returns real LangChain MCP tools via MultiServerMCPClient.

    Graph nodes call tools uniformly:
        result = await tools["parse_tag_metadata"].ainvoke({"tag_name": t})
    """
    if not _USE_MCP:
        return _DirectTools().get_langchain_style()

    # MCP transport — only used locally when USE_MCP_TRANSPORT=true
    from langchain_mcp_adapters.client import MultiServerMCPClient
    client = MultiServerMCPClient({
        "industrial": {
            "command": "python",
            "args":    ["mcp_server/industrial_tools.py"],
            "transport": "stdio",
        }
    })
    tool_list = await client.get_tools()
    return {t.name: t for t in tool_list}