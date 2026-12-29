"""Запуск MCP-сервера SALBP-1: `python -m dtllm.tasks.salbp.mcp_server --canon PATH ...`.

Сервер на `MCPServer` из пакета `mcp` v2, транспорт stdio. Список инструментов и их вызов переопределены:
проверка аргументов идёт внутри эпизода, чтобы неверный вызов `evaluate` списывал бюджет. Вид инструмента
(`read`/`evaluate`/`finish`) лежит в `_meta` под ключом `KIND_META_KEY`.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from mcp import types
from mcp.server import MCPServer

from dtllm.core.mcp.kinds import KIND_META_KEY

from .episode import Episode, load_episode
from .journal import Journal


class LineServer(MCPServer):
    def __init__(self, episode: Episode) -> None:
        super().__init__("dtllm-salbp", instructions="Инструменты балансировки сборочной линии; начни с get_summary.",
                         log_level="WARNING")
        self._episode = episode

    async def list_tools(self) -> list[types.Tool]:
        return [
            types.Tool(
                name=t.name, description=t.description, input_schema=t.schema,
                annotations=types.ToolAnnotations(read_only_hint=t.kind == "read"),
                _meta={KIND_META_KEY: t.kind},
            )
            for t in self._episode.tool_defs
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any], context: Any = None) -> types.CallToolResult:
        payload, is_error = self._episode.call(name, arguments)
        text = json.dumps(payload, ensure_ascii=False)
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=is_error)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MCP-сервер SALBP-1 (stdio).")
    p.add_argument("--canon", required=True, type=Path, help="Файл канона экземпляра (оригинал canon/B или копия).")
    p.add_argument("--feedback", choices=["on", "off"], default="on")
    p.add_argument("--tools", choices=["graph", "flat"], default="graph")
    p.add_argument("--budget", type=int, required=True, help="K: число вызовов evaluate/evaluate_patch.")
    p.add_argument("--log", type=Path, default=None, help="Журнал эпизода JSONL (новый файл).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    journal = Journal(args.log)
    try:
        episode = load_episode(args.canon, feedback=args.feedback == "on", tools=args.tools,
                               budget=args.budget, journal=journal)
    except (OSError, ValueError) as exc:
        print(f"mcp_server: {exc}", file=sys.stderr)
        journal.close()
        return 1
    try:
        LineServer(episode).run("stdio")
    finally:
        episode.finish("closed")
        journal.close()
    return 0
