"""Промпт субагента C (только shell): шаблоны `tasks/ihtc/prompts/agent_shell_c1.txt` и `agent_shell_c2.txt`.

    .venv/bin/python -m dtllm.tasks.ihtc.runs.prompt --run-id ID --token TOKEN [--call-prefix КОМАНДА]

Структура и правила доступа те же, что у `agent_shell_b1` (проверяются тем же аудитом v3). Шаблон не содержит
чисел, имён наборов, путей и значений эталонов; бюджет, команду с токеном и (в c2) минимум оценок перед сдачей
подставляет `render_agent_prompt`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from dtllm.tasks.gsm.runs.prompt import DEFAULT_PYTHON, call_command

from .units import RunContext

TEMPLATE_NAME = "agent_shell_c1"
TEMPLATES = {name: Path(__file__).resolve().parents[1] / "prompts" / f"{name}.txt"
             for name in (TEMPLATE_NAME, "agent_shell_c2")}


def template_path(template: str | None = None) -> Path:
    name = template or TEMPLATE_NAME
    if name not in TEMPLATES:
        raise ValueError(f"неизвестный шаблон {name!r}; известные: {sorted(TEMPLATES)}")
    return TEMPLATES[name]


def template_text(template: str | None = None) -> str:
    return template_path(template).read_text(encoding="utf-8")


def template_sha256(template: str | None = None) -> str:
    return hashlib.sha256(template_path(template).read_bytes()).hexdigest()


def render_agent_prompt(token: str, budget: int, *, python_cmd: str = DEFAULT_PYTHON, socket: str | None = None,
                        template: str | None = None, call_prefix: str | None = None, min_evaluations: int = 0) -> str:
    call = f"{call_prefix} {token}" if call_prefix else call_command(token, python_cmd=python_cmd, socket=socket)
    return template_text(template).format(call=call, budget=budget, min_evaluations=min_evaluations)


def main(argv: list[str] | None = None, ctx: RunContext | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--python", default=DEFAULT_PYTHON)
    ap.add_argument("--call-prefix", default=None,
                    help="готовая команда без токена (нейтральная обёртка); перекрывает --python и сокет")
    argv = list(sys.argv[1:] if argv is None else argv)
    # токен может начинаться с "-": argparse принимает такое значение только в форме --token=ЗНАЧЕНИЕ
    for i in range(len(argv) - 1):
        if argv[i] == "--token":
            argv[i:i + 2] = [f"--token={argv[i + 1]}"]
            break
    args = ap.parse_args(argv)
    ctx = ctx or RunContext.default()
    try:
        manifest = json.loads((ctx.run_dir(args.run_id) / "episodes.json").read_text(encoding="utf-8"))
        for ep in manifest["episodes"]:
            if ep["token"] == args.token:
                print(render_agent_prompt(args.token, ep["budget"], python_cmd=args.python, socket=manifest.get("socket"),
                                          call_prefix=args.call_prefix, template=manifest.get("prompt_template"),
                                          min_evaluations=ep.get("min_evaluations", 0)))
                return 0
    except (OSError, ValueError, KeyError) as exc:
        print(f"prompt: {exc}", file=sys.stderr)
        return 1
    print("prompt: токен не найден в манифесте прогона.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
