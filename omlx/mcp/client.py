# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-mlx (https://github.com/vllm-project/vllm-mlx).
"""
MCP client for connecting to individual MCP servers.
"""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

from .types import (
    MCPServerConfig,
    MCPServerState,
    MCPServerStatus,
    MCPTool,
    MCPToolResult,
    MCPTransport,
)

logger = logging.getLogger(__name__)

_MISSING = object()


def _streamable_http_read_timeout(config: MCPServerConfig) -> float:
    # The SDK's own streamable-http defaults (30s, read 300s) never apply
    # once a caller-supplied http_client is passed, and httpx's bare
    # default read timeout is 5s. Keep the read bound at the SDK's 300s
    # floor and never below the server's configured call budget, so the
    # wait_for budget in call_tool expires first.
    return max(300.0, float(config.timeout or 0.0))


def _is_transport_dead(exc: BaseException) -> bool:
    """True when ``exc`` means the transport under the session is gone.

    Tool-level failures (an ``is_error`` result, a RuntimeError from the
    tool itself) are not transport death and must not trigger reconnect.
    """
    if isinstance(exc, BaseExceptionGroup):
        return any(_is_transport_dead(inner) for inner in exc.exceptions)
    if isinstance(exc, ConnectionError):
        return True
    try:
        import httpx

        if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
            return True
    except ImportError:
        pass
    try:
        import anyio

        if isinstance(
            exc,
            (anyio.ClosedResourceError, anyio.BrokenResourceError, anyio.EndOfStream),
        ):
            return True
    except ImportError:
        pass
    return "connection closed" in str(exc).lower()


def _sdk_attr(obj: Any, *names: str, default: Any = None) -> Any:
    """Read the first present attribute among ``names``.

    The mcp SDK renamed its result fields from camelCase to snake_case in
    2.0 (protocol revision 2026-07-28). Accepting both spellings keeps the
    client working across SDK versions instead of raising AttributeError
    (or silently falling back) on one of them.
    """
    for name in names:
        value = getattr(obj, name, _MISSING)
        if value is not _MISSING:
            return value
    return default


class MCPClient:
    """
    Client for connecting to a single MCP server.

    Supports both stdio and SSE transports.
    """

    def __init__(self, config: MCPServerConfig):
        """
        Initialize MCP client.

        Args:
            config: Server configuration
        """
        self.config = config
        self._session = None
        self._read = None
        self._write = None
        self._tools: List[MCPTool] = []
        self._state = MCPServerState.DISCONNECTED
        self._error: Optional[str] = None
        self._last_connected: Optional[float] = None
        self._lock = asyncio.Lock()

    @property
    def name(self) -> str:
        """Get server name."""
        return self.config.name

    @property
    def state(self) -> MCPServerState:
        """Get current connection state."""
        return self._state

    @property
    def is_connected(self) -> bool:
        """Check if connected to server."""
        return self._state == MCPServerState.CONNECTED

    @property
    def tools(self) -> List[MCPTool]:
        """Get discovered tools."""
        return self._tools

    def get_status(self) -> MCPServerStatus:
        """Get server status."""
        return MCPServerStatus(
            name=self.name,
            state=self._state,
            transport=self.config.transport,
            tools_count=len(self._tools),
            error=self._error,
            last_connected=self._last_connected,
        )

    async def connect(self) -> bool:
        """
        Connect to the MCP server.

        Returns:
            True if connection successful, False otherwise
        """
        async with self._lock:
            if self._state == MCPServerState.CONNECTED:
                return True

            if not self.config.enabled:
                logger.info(f"MCP server '{self.name}' is disabled")
                return False

            self._state = MCPServerState.CONNECTING
            self._error = None

            try:
                if self.config.transport == MCPTransport.STDIO:
                    await self._connect_stdio()
                elif self.config.transport == MCPTransport.SSE:
                    await self._connect_sse()
                elif self.config.transport == MCPTransport.STREAMABLE_HTTP:
                    await self._connect_streamable_http()
                else:
                    raise ValueError(f"Unknown transport: {self.config.transport}")

                # Initialize session
                await self._initialize_session()

                # Discover tools
                await self._discover_tools()

                self._state = MCPServerState.CONNECTED
                self._last_connected = time.time()
                logger.info(
                    f"Connected to MCP server '{self.name}' "
                    f"({len(self._tools)} tools available)"
                )
                return True

            except Exception as e:
                self._state = MCPServerState.ERROR
                self._error = str(e)
                logger.error(f"Failed to connect to MCP server '{self.name}': {e}")
                await self._cleanup_resources()
                return False

    async def _connect_stdio(self):
        """Connect via stdio transport."""
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError:
            raise ImportError(
                "MCP SDK required for MCP support. Install with: pip install mcp"
            )

        server_params = StdioServerParameters(
            command=self.config.command,
            args=self.config.args or [],
            env=self.config.env,
            cwd=self.config.cwd,
        )

        # Create stdio client context
        self._stdio_client = stdio_client(server_params)
        self._read, self._write = await self._stdio_client.__aenter__()

        try:
            self._session = ClientSession(self._read, self._write)
            await self._session.__aenter__()
        except Exception:
            await self._stdio_client.__aexit__(None, None, None)
            self._stdio_client = None
            raise

    async def _connect_sse(self):
        """Connect via SSE transport."""
        try:
            from mcp import ClientSession
            from mcp.client.sse import sse_client
        except ImportError:
            raise ImportError(
                "MCP SDK required for MCP support. Install with: pip install mcp"
            )

        # Create SSE client context
        self._sse_client = sse_client(self.config.url, headers=self.config.headers)
        self._read, self._write = await self._sse_client.__aenter__()

        try:
            self._session = ClientSession(self._read, self._write)
            await self._session.__aenter__()
        except Exception:
            await self._sse_client.__aexit__(None, None, None)
            self._sse_client = None
            raise

    async def _connect_streamable_http(self):
        """Connect via streamable_http transport."""
        try:
            from mcp import ClientSession
            from mcp.client.streamable_http import streamable_http_client
            import httpx
        except ImportError:
            raise ImportError(
                "MCP SDK required for MCP support. Install with: pip install mcp"
            )

        headers = self.config.headers or {}
        self._http_client = httpx.AsyncClient(
            headers=headers,
            timeout=httpx.Timeout(
                30.0, read=_streamable_http_read_timeout(self.config)
            ),
        )
        await self._http_client.__aenter__()

        try:
            self._streamable_http_client = streamable_http_client(
                url=self.config.url, http_client=self._http_client
            )
            self._read, self._write = await self._streamable_http_client.__aenter__()
            self._session = ClientSession(self._read, self._write)
            await self._session.__aenter__()
        except Exception:
            if (
                hasattr(self, "_streamable_http_client")
                and self._streamable_http_client
            ):
                await self._streamable_http_client.__aexit__(None, None, None)
                self._streamable_http_client = None
            await self._http_client.__aexit__(None, None, None)
            self._http_client = None
            raise

    async def _initialize_session(self):
        """Initialize the MCP session."""
        if self._session is None:
            raise RuntimeError("Session not created")

        # Initialize with capabilities
        result = await self._session.initialize()
        protocol = _sdk_attr(
            result, "protocol_version", "protocolVersion", default="unknown"
        )
        server_info = _sdk_attr(result, "server_info", "serverInfo")
        logger.debug(
            f"MCP server '{self.name}' initialized: "
            f"protocol={protocol}, "
            f"server={server_info.name if server_info else 'unknown'}"
        )

    async def _discover_tools(self):
        """Discover available tools from the server."""
        if self._session is None:
            raise RuntimeError("Session not initialized")

        try:
            result = await self._session.list_tools()
            self._tools = []

            for tool in result.tools:
                mcp_tool = MCPTool(
                    server_name=self.name,
                    name=tool.name,
                    description=tool.description or "",
                    input_schema=_sdk_attr(
                        tool, "input_schema", "inputSchema", default={}
                    ),
                )
                self._tools.append(mcp_tool)
                logger.debug(f"Discovered tool: {mcp_tool.full_name}")

        except Exception as e:
            logger.warning(f"Failed to discover tools from '{self.name}': {e}")
            self._tools = []

    async def _cleanup_resources(self):
        """Clean up connection resources without acquiring lock."""
        try:
            if self._session:
                await self._session.__aexit__(None, None, None)
                self._session = None

            if hasattr(self, "_stdio_client") and self._stdio_client:
                await self._stdio_client.__aexit__(None, None, None)
                self._stdio_client = None

            if hasattr(self, "_sse_client") and self._sse_client:
                await self._sse_client.__aexit__(None, None, None)
                self._sse_client = None

            if (
                hasattr(self, "_streamable_http_client")
                and self._streamable_http_client
            ):
                await self._streamable_http_client.__aexit__(None, None, None)
                self._streamable_http_client = None

            if hasattr(self, "_http_client") and self._http_client:
                await self._http_client.__aexit__(None, None, None)
                self._http_client = None

        except Exception as e:
            logger.warning(f"Error cleaning up resources for '{self.name}': {e}")

    async def disconnect(self):
        """Disconnect from the MCP server."""
        async with self._lock:
            if self._state == MCPServerState.DISCONNECTED:
                return

            try:
                await self._cleanup_resources()
            finally:
                self._state = MCPServerState.DISCONNECTED
                self._tools = []
                logger.info(f"Disconnected from MCP server '{self.name}'")

    async def call_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        timeout: Optional[float] = None,
    ) -> MCPToolResult:
        """
        Call a tool on the MCP server.

        Args:
            tool_name: Name of the tool (without server prefix)
            arguments: Tool arguments
            timeout: Optional timeout in seconds

        Returns:
            MCPToolResult with the result or error
        """
        if not self.is_connected:
            # One reconnect attempt for a server whose transport died (or
            # whose last connect failed). A DISCONNECTED client was never
            # started or was disconnected on purpose; leave it down.
            if self._state == MCPServerState.ERROR and self.config.enabled:
                await self.connect()
            if not self.is_connected:
                return MCPToolResult(
                    tool_name=tool_name,
                    content=None,
                    is_error=True,
                    error_message=f"Not connected to server '{self.name}'",
                )

        if self._session is None:
            return MCPToolResult(
                tool_name=tool_name,
                content=None,
                is_error=True,
                error_message="Session not initialized",
            )

        session = self._session
        try:
            # Call with timeout
            # Direct callers without a manager still get the historical
            # 30s budget when the server sets none of its own.
            timeout = timeout or self.config.timeout or 30.0

            result = await asyncio.wait_for(
                session.call_tool(tool_name, arguments),
                timeout=timeout,
            )

            # Extract content from result
            content = self._extract_content(result)

            return MCPToolResult(
                tool_name=tool_name,
                content=content,
                is_error=bool(
                    _sdk_attr(result, "is_error", "isError", default=False)
                ),
            )

        except asyncio.TimeoutError:
            # The wait_for budget expired; the session usually survives
            # (the SDK sends a cancellation), so only log it.
            logger.warning(
                f"MCP tool call timed out: server='{self.name}' "
                f"tool='{tool_name}' after {timeout}s"
            )
            return MCPToolResult(
                tool_name=tool_name,
                content=None,
                is_error=True,
                error_message=f"Tool call timed out after {timeout}s",
            )
        except Exception as e:
            if _is_transport_dead(e):
                logger.error(
                    f"MCP transport died: server='{self.name}' "
                    f"tool='{tool_name}': {e}"
                )
                await self._mark_transport_dead(session, e)
            return MCPToolResult(
                tool_name=tool_name,
                content=None,
                is_error=True,
                error_message=str(e),
            )

    async def _mark_transport_dead(self, session, exc: BaseException) -> None:
        """Move a client whose transport died to ERROR so it can reconnect.

        The identity guard keeps concurrent failures from cleaning up
        twice and from tearing down a session that already reconnected.
        The failed call itself is never retried: the tool may already
        have run on the server.
        """
        async with self._lock:
            if self._state != MCPServerState.CONNECTED or self._session is not session:
                return
            await self._cleanup_resources()
            self._tools = []
            self._state = MCPServerState.ERROR
            self._error = str(exc)

    def _extract_content(self, result) -> Any:
        """Extract content from MCP tool result."""
        if not hasattr(result, "content") or not result.content:
            # Fall back to structured content if available
            structured = _sdk_attr(
                result, "structured_content", "structuredContent"
            )
            if structured:
                return structured
            return None

        # Handle list of content items
        contents = []
        for item in result.content:
            if hasattr(item, "text"):
                contents.append(item.text)
            elif hasattr(item, "data"):
                # Image/audio blocks: keep the media type next to the payload.
                # Flattened to a bare base64 string it is indistinguishable
                # from text, so a caller has no way to render it -- and ends up
                # handing ~1MB of base64 to the model instead of an image.
                mime = _sdk_attr(item, "mime_type", "mimeType")
                if mime:
                    contents.append(
                        {
                            "type": _sdk_attr(item, "type", default="image"),
                            "mime_type": mime,
                            "data": item.data,
                        }
                    )
                else:
                    contents.append(item.data)
            else:
                contents.append(str(item))

        # Return single item or list
        if len(contents) == 1:
            return contents[0]
        return contents

    async def refresh_tools(self):
        """Refresh the list of available tools."""
        if not self.is_connected:
            return

        await self._discover_tools()
