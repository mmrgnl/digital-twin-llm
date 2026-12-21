"""Общий MCP-клиент: подключение к серверу задачи по stdio и среда каркаса поверх него."""

from .client import McpConnection, ServerCommand, SyncMcpClient, ToolInfo, ToolResult, tool_kind
from .environment import McpEnvironment
from .kinds import KIND_META_KEY

__all__ = [
    "KIND_META_KEY", "McpConnection", "McpEnvironment", "ServerCommand", "SyncMcpClient",
    "ToolInfo", "ToolResult", "tool_kind",
]
