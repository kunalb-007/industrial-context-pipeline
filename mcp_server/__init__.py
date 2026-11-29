"""
mcp_server/__init__.py

Returns the three validation tools as async-callable objects.

Interface is identical to what graph/nodes.py expects:
    tools = await get_tools()
    result = await tools["parse_tag_metadata"].ainvoke({"tag_name": "..."})

No FastMCP. No subprocess. Direct Python calls only.
"""

from typing import Any

from mcp_server.industrial_tools import (
    _parse_tag_metadata_impl,
    _validate_measurement_compatibility_impl,
    _check_telemetry_quality_impl,
)

_REGISTRY = {
    "parse_tag_metadata":                _parse_tag_metadata_impl,
    "validate_measurement_compatibility": _validate_measurement_compatibility_impl,
    "check_telemetry_quality":           _check_telemetry_quality_impl,
}


class _Tool:
    """Wraps a plain Python function as an async .ainvoke(dict) callable."""

    def __init__(self, fn):
        """Store the wrapped function."""
        self._fn = fn

    async def ainvoke(self, inputs: dict) -> Any:
        """Call the wrapped function with keyword arguments from inputs dict."""
        return self._fn(**inputs)


async def get_tools() -> dict[str, _Tool]:
    """Return all three validation tools as async-callable _Tool objects."""
    return {name: _Tool(fn) for name, fn in _REGISTRY.items()}