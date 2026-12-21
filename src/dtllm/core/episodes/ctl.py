"""Управление демоном эпизодов (для оркестратора, не для агента).

    python -m dtllm.core.episodes.ctl register --socket PATH --server-cmd '<команда>' [--log PATH]
    python -m dtllm.core.episodes.ctl close TOKEN [--socket PATH]
    python -m dtllm.core.episodes.ctl status [--socket PATH]
    python -m dtllm.core.episodes.ctl ping|shutdown [--socket PATH]

`register` печатает непрозрачный токен. `--log` — журнал трафика драйвера (JSONL, новый файл);
журнал самого сервера задаётся в его команде.
"""

import argparse
import json
import sys
from pathlib import Path

from .protocol import request, socket_path


def register(socket: str | Path | None, server_cmd: str | list[str], log: str | Path | None = None,
             *, lazy: bool = False) -> str:
    """Зарегистрировать эпизод; вернуть токен. `lazy`: сервер стартует при первом обращении агента."""
    payload = {"op": "register", "server_cmd": server_cmd, "log": str(log) if log else None}
    if lazy:
        payload["lazy"] = True
    resp = request(socket_path(socket), payload)
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error", "register: отказ"))
    return resp["token"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("register", "close", "status", "ping", "shutdown"):
        p = sub.add_parser(name)
        p.add_argument("--socket", default=None)
        if name == "register":
            p.add_argument("--server-cmd", required=True)
            p.add_argument("--log", default=None)
        if name == "close":
            p.add_argument("token")
    args = parser.parse_args(argv)
    path = socket_path(args.socket)
    try:
        if args.cmd == "register":
            print(register(path, args.server_cmd, args.log))
            return 0
        payload = {"op": args.cmd}
        if args.cmd == "close":
            payload["token"] = args.token
        resp = request(path, payload)
    except (OSError, RuntimeError) as exc:
        print(f"ctl: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(resp, ensure_ascii=False))
    return 0 if resp.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
