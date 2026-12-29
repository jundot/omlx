# SPDX-License-Identifier: Apache-2.0
"""
MCP (Model Context Protocol) client support for oMLX.

This module provides integration with MCP servers, allowing the omlx server
to discover and execute tools from external MCP servers.

Example usage:
    from omlx.mcp import MCPClientManager, load_mcp_config

    config = load_mcp_config("./mcp.json")
    manager = MCPClientManager(config)
    await manager.start()

    # Get all available tools in OpenAI format
    tools = manager.get_all_tools()

    # Execute a tool call
    result = await manager.execute_tool("filesystem__read_file", {"path": "/tmp/test.txt"})
"""

from .types import (
    MCPServerConfig,
    MCPConfig,
    MCPTool,
    MCPToolResult,
    MCPServerStatus,
)
from .config import load_mcp_config, validate_config
from .client import MCPClient
from .manager import MCPClientManager
from .tools import mcp_tool_to_openai, openai_call_to_mcp, format_tool_result

__all__ = [
    # Types
    "MCPServerConfig",
    "MCPConfig",
    "MCPTool",
    "MCPToolResult",
    "MCPServerStatus",
    # Config
    "load_mcp_config",
    "validate_config",
    # Client
    "MCPClient",
    "MCPClientManager",
    # Tools
    "mcp_tool_to_openai",
    "openai_call_to_mcp",
    "format_tool_result",
]
