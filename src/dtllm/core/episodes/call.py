"""Команда агента: единственный способ работать с инструментами эпизода.

    python -m dtllm.core.episodes.call TOKEN tools
    python -m dtllm.core.episodes.call TOKEN <tool> '<json-аргументы>'

Печатает JSON-ответ инструмента (с отступами; при `DTLLM_EPISODES_COMPACT=1` одной строкой без пробелов).
Ошибка инструмента или демона: `{"error": ...}` и код 1.
Знает только токен и сокет (путь из `DTLLM_EPISODES_SOCKET` или `/tmp/dtllm-episodes.sock`).
"""

import json
import os
import sys

from .protocol import request, socket_path


COMPACT_ENV = "DTLLM_EPISODES_COMPACT"


def _print(obj: object) -> None:
    if os.environ.get(COMPACT_ENV) == "1":
        print(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))
    else:
        print(json.dumps(obj, ensure_ascii=False, indent=2))


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2 or len(args) > 3:
        print(__doc__, file=sys.stderr)
        return 2
    token, tool = args[0], args[1]
    try:
        if tool == "tools" and len(args) == 2:
            resp = request(socket_path(), {"op": "tools", "token": token})
            if resp.get("ok"):
                _print(resp["tools"])
                return 0
        else:
            raw = args[2] if len(args) == 3 else "{}"
            try:
                arguments = json.loads(raw)
            except ValueError as exc:
                _print({"error": f"Аргументы не JSON: {exc}"})
                return 2
            if not isinstance(arguments, dict):
                _print({"error": "Аргументы должны быть JSON-объектом."})
                return 2
            resp = request(socket_path(), {"op": "call", "token": token, "tool": tool, "arguments": arguments})
            if resp.get("ok"):
                if resp.get("is_error"):
                    result = resp["result"]
                    _print(result if isinstance(result, dict) and "error" in result else {"error": result})
                    return 1
                _print(resp["result"])
                return 0
    except OSError as exc:
        _print({"error": f"Демон эпизодов недоступен: {exc}"})
        return 1
    _print({"error": resp.get("error", "отказ")})
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
