"""Игрушечный MCP-сервер без предметной области: угадать число (для тестов core/mcp и core/episodes)."""

import json
import sys

from mcp.server import MCPServer

from dtllm.core.mcp.kinds import KIND_META_KEY

server = MCPServer("toy", log_level="WARNING")
state = {"guesses": 0, "best": None, "done": False}


@server.tool(meta={KIND_META_KEY: "read"})
def look() -> str:
    """Подсказка."""
    return json.dumps({"hint": "число от 0 до 10"})


@server.tool(meta={KIND_META_KEY: "evaluate"})
def guess(x: int) -> str:
    """Оценить число x: score = |x - 3|."""
    state["guesses"] += 1
    score = abs(x - 3)
    if state["best"] is None or score < state["best"]:
        state["best"] = score
    return json.dumps({"score": score})


@server.tool(meta={KIND_META_KEY: "read"})
def best_so_far() -> str:
    return json.dumps({"cost": state["best"]})


@server.tool(meta={KIND_META_KEY: "finish"})
def submit(note: str = "") -> str:
    """Сдать результат."""
    if state["best"] is None:
        raise ValueError("нечего сдавать")
    state["done"] = True
    return json.dumps({"submitted": True, "note": note})


if __name__ == "__main__":
    server.run("stdio")
    sys.exit(0)
