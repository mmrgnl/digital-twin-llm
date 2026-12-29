"""Промпт субагента B (только shell): шаблон `tasks/salbp/prompts/agent_shell_b1.txt`.

    .venv/bin/python -m dtllm.tasks.salbp.runs.prompt --run-id ID --token TOKEN [--call-prefix КОМАНДА]

Структура и правила те же, что у `agent_shell_v3` семейства A: одна команда драйвера, бюджет оценок как главный
ресурс, сервер как источник истины, простые команды, никаких посторонних инструментов. Шаблон не содержит чисел,
имён графов и наборов, путей, названия задачи по аббревиатуре; число (бюджет) и токен подставляет
`render_agent_prompt`. Абзацы по вариантам собирает `search_line` (у V1 нет призыва продолжать поиск).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from dtllm.tasks.gsm.runs.prompt import DEFAULT_PYTHON, MAX_TEMPLATE_CHARS, call_command
from dtllm.tasks.gsm.runs.variants import VARIANTS

from .units import RunContext

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
TEMPLATE_NAME = "agent_shell_b1"
TEMPLATES = {n: PROMPTS_DIR / f"{n}.txt" for n in ("agent_shell_b1",)}
__all__ = ["TEMPLATE_NAME", "TEMPLATES", "MAX_TEMPLATE_CHARS", "template_path", "template_text", "template_sha256",
           "search_line", "render_agent_prompt", "main"]


def template_path(template: "Path | str | None" = None) -> Path:
    if template is None:
        return TEMPLATES[TEMPLATE_NAME]
    if isinstance(template, str) and template in TEMPLATES:
        return TEMPLATES[template]
    if isinstance(template, str) and not Path(template).exists():
        raise ValueError(f"неизвестный шаблон {template!r}; известные: {sorted(TEMPLATES)}")
    return Path(template)


def template_text(template: "Path | str | None" = None) -> str:
    return template_path(template).read_text(encoding="utf-8")


def template_sha256(template: "Path | str | None" = None) -> str:
    return hashlib.sha256(template_path(template).read_bytes()).hexdigest()


def search_line(variant: str) -> str:
    """Абзац о бюджете и поиске. Зависит от варианта: у варианта с одной оценкой нет призыва продолжать поиск
    (противоречие V1 устранено), у вариантов с обратной связью оценки названы источником истины, без обратной
    связи сервер говорит только о допустимости."""
    v = VARIANTS[variant]
    if v.one_shot:
        return ("- Оценка у тебя одна, поэтому до неё внимательно проверь решение собственным расчётом "
                "(допустимость и число станций), оцени его один раз и сдай.")
    if v.feedback == "on":
        return ("- Оценки сервера — источник истины: твой собственный расчёт может ошибаться, поэтому проверяй его "
                "оценкой, а не полагайся на него. Бюджет оценок — главный ресурс: получив первое допустимое решение, "
                "не сдавай его сразу, а используй оценки для проверки улучшений (переноси задачи так, чтобы освободить "
                "последнюю станцию, оценивай, оставляй изменение, только если число станций не выросло). Для крупного "
                "экземпляра работай частями: правь часть назначений и оценивай изменение через evaluate_patch, а не "
                "пересчитывай решение целиком. Нижняя граница числа станций считается по сводке (суммарное время задач, "
                "делённое на такт, с округлением вверх): если число станций равно ей, улучшить решение нельзя. "
                "Сдавай лучшее из оценённых допустимых решений.")
    return ("- Сервер сообщает только допустимость, поэтому число станций считай сам. Бюджет оценок — главный ресурс: "
            "используй его, чтобы проверять допустимость вариантов, в которых по твоему расчёту станций меньше; первое "
            "допустимое решение не сдавай сразу. Для крупного экземпляра работай частями через evaluate_patch. "
            "Нижняя граница числа станций считается по сводке (суммарное время задач, делённое на такт, с округлением "
            "вверх). Сдавай лучшее по твоему расчёту из оценённых допустимых решений.")


def render_agent_prompt(token: str, variant: str, budget: int, *, python_cmd: str = DEFAULT_PYTHON,
                        socket: str | None = None, template: "Path | str | None" = None,
                        call_prefix: str | None = None) -> str:
    v = VARIANTS[variant]
    if v.tools == "graph":
        tools_line = ("Данные читай инструментами list_tasks, get_task, get_neighbors, get_subgraph "
                      "(чтение бесплатно); текущее рабочее решение показывает get_current, к общему старту возвращает reset.")
    else:
        tools_line = ("Данные экземпляра отдаёт инструмент get_instance страницами: сначала все задачи, затем все "
                      "рёбра (чтение бесплатно); текущее рабочее решение показывает get_current.")
    if v.one_shot:
        budget_line = ("У тебя ровно одна попытка оценки: подготовь лучшее, по твоему расчёту, допустимое "
                       "решение, оцени его один раз и сдай.")
    else:
        budget_line = f"Бюджет этого эпизода: {budget} вызовов evaluate и evaluate_patch вместе."
    if v.feedback == "on":
        feedback_line = ("Для допустимого решения сервер возвращает число станций, загрузки станций и простой, для "
                         "недопустимого список нарушений; используй их, чтобы улучшать решение.")
    else:
        feedback_line = ("Сервер сообщает только, допустимо ли решение; число станций и нарушения не возвращаются, "
                         "поэтому считай число станций сам.")
    return template_text(template).format(
        call=f"{call_prefix} {token}" if call_prefix else call_command(token, python_cmd=python_cmd, socket=socket),
        tools_line=tools_line, budget_line=budget_line, feedback_line=feedback_line, search_line=search_line(variant),
    )


def main(argv: list[str] | None = None, ctx: RunContext | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--python", default=DEFAULT_PYTHON)
    ap.add_argument("--call-prefix", default=None,
                    help="готовая команда без токена (нейтральная обёртка); перекрывает --python и сокет")
    ap.add_argument("--template", default=None, help="по умолчанию шаблон из манифеста; несовпадение с манифестом — ошибка")
    args = ap.parse_args(argv)
    ctx = ctx or RunContext.default()
    manifest_path = ctx.derived / "experiments" / "salbp" / args.run_id / "episodes.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except OSError as exc:
        print(f"prompt: {exc}", file=sys.stderr)
        return 1
    in_manifest = manifest.get("prompt_template", TEMPLATE_NAME)
    template = args.template or in_manifest
    if template != in_manifest:
        print(f"prompt: шаблон {template} не совпадает с шаблоном манифеста {in_manifest}.", file=sys.stderr)
        return 1
    for ep in manifest["episodes"]:
        if ep["token"] == args.token:
            print(render_agent_prompt(args.token, ep["variant"], ep["budget"], python_cmd=args.python,
                                      socket=manifest.get("socket"), call_prefix=args.call_prefix, template=template))
            return 0
    print("prompt: токен не найден в манифесте прогона.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
