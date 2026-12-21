"""Регистрация эпизода цепи в демоне эпизодов: печатает токен для агента.

    .venv/bin/python -m dtllm.tasks.gsm.episode_register --canon canon/A/chain_01.yaml \\
        --model moncayo --feedback on --tools graph --budget 50 --log derived/episodes/ep1.jsonl

Журнал сервера: `--log`; журнал трафика драйвера: `<log без расширения>.driver.jsonl`.
Демон должен быть запущен (`python -m dtllm.core.episodes.daemon --socket PATH`).
"""

import argparse
import sys
from pathlib import Path

from dtllm.core.episodes.ctl import register

from .mcp_command import server_argv


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--canon", required=True, type=Path)
    p.add_argument("--model", choices=["moncayo", "corrected"], default="moncayo")
    p.add_argument("--feedback", choices=["on", "off"], default="on")
    p.add_argument("--tools", choices=["graph", "flat"], default="graph")
    p.add_argument("--cost-info", choices=["full", "form", "hidden"], default="full")
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--log", type=Path, default=None)
    p.add_argument("--socket", default=None, help="Сокет демона (по умолчанию из окружения или /tmp).")
    args = p.parse_args(argv)
    command = server_argv(args.canon, model=args.model, feedback=args.feedback, tools=args.tools,
                          budget=args.budget, log=args.log, cost_info=args.cost_info)
    driver_log = args.log.with_suffix(".driver.jsonl") if args.log else None
    try:
        print(register(args.socket, command, driver_log))
    except (OSError, RuntimeError) as exc:
        print(f"episode_register: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
