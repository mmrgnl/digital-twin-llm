"""Промпт агента-субагента (только shell): шаблон `prompts/agent_shell_v1.txt`.

    .venv/bin/python -m dtllm.tasks.gsm.runs.prompt --run-id ID --token TOKEN

Шаблон не содержит чисел и имён конкретных цепей; число (бюджет) и токен подставляет
`render_agent_prompt`. Хэш шаблона записывается в манифест прогона и в предрегистрацию.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from dtllm.core.episodes.protocol import DEFAULT_SOCKET
from dtllm.tasks.gsm.paths import REPO_ROOT
from dtllm.tasks.gsm.split.layout import Layout

from .variants import VARIANTS

TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "prompts" / "agent_shell_v1.txt"
TEMPLATE_NAME = "agent_shell_v1"
MAX_TEMPLATE_CHARS = 4000
DEFAULT_PYTHON = str(REPO_ROOT / ".venv" / "bin" / "python")


def template_text(path: Path | None = None) -> str:
    return Path(path or TEMPLATE_PATH).read_text(encoding="utf-8")


def template_sha256(path: Path | None = None) -> str:
    return hashlib.sha256(Path(path or TEMPLATE_PATH).read_bytes()).hexdigest()


def call_command(token: str, *, python_cmd: str = DEFAULT_PYTHON, socket: str | None = None) -> str:
    prefix = f"DTLLM_EPISODES_SOCKET={socket} " if socket and socket != DEFAULT_SOCKET else ""
    return f"{prefix}{python_cmd} -m dtllm.core.episodes.call {token}"


def render_agent_prompt(token: str, variant: str, budget: int, *, python_cmd: str = DEFAULT_PYTHON,
                        socket: str | None = None, template: Path | None = None) -> str:
    v = VARIANTS[variant]
    if v.tools == "graph":
        tools_line = "Данные цепи читай инструментами list_stages, get_stage, get_neighbors, get_subgraph (чтение бесплатно)."
    else:
        tools_line = "Данные цепи отдаёт инструмент get_instance страницами: сначала все стадии, затем все дуги (чтение бесплатно)."
    if v.one_shot:
        budget_line = ("У тебя ровно одна попытка оценки: подготовь лучшее, по твоему расчёту, допустимое "
                       "решение, оцени его один раз и сдай.")
    else:
        budget_line = f"Бюджет этого эпизода: {budget} вызовов evaluate и evaluate_patch вместе."
    if v.feedback == "on":
        feedback_line = ("Для допустимого решения сервер возвращает стоимость, для недопустимого список нарушений; "
                         "используй их, чтобы улучшать решение.")
    else:
        feedback_line = ("Сервер сообщает только, допустимо ли решение; стоимость и нарушения не возвращаются, "
                         "поэтому считай стоимость сам по формулам из сводки.")
    return template_text(template).format(
        call=call_command(token, python_cmd=python_cmd, socket=socket), tools_line=tools_line,
        budget_line=budget_line, feedback_line=feedback_line,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--python", default=DEFAULT_PYTHON)
    args = ap.parse_args(argv)
    manifest_path = Layout.default().derived / "experiments" / "gsm" / args.run_id / "episodes.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except OSError as exc:
        print(f"prompt: {exc}", file=sys.stderr)
        return 1
    for ep in manifest["episodes"]:
        if ep["token"] == args.token:
            print(render_agent_prompt(args.token, ep["variant"], ep["budget"], python_cmd=args.python,
                                      socket=manifest.get("socket")))
            return 0
    print("prompt: токен не найден в манифесте прогона.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
