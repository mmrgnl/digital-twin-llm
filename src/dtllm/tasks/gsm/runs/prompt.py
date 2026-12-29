"""Промпт агента-субагента (только shell): шаблон `prompts/agent_shell_v2.txt` (по умолчанию, каркас A-v1, заморожен;
v1 оставлен для истории пилота), `prompts/agent_shell_v3.txt` (каркас A-v2, выбирается явно), `prompts/agent_shell_v4.txt` (A-v2, скрытая стоимость: режимы
cost_info form и hidden; без формул стоимости).

    .venv/bin/python -m dtllm.tasks.gsm.runs.prompt --run-id ID --token TOKEN [--template agent_shell_v3]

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

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
TEMPLATE_V1_PATH = PROMPTS_DIR / "agent_shell_v1.txt"   # пилот 2026-12-21, только для истории
TEMPLATE_PATH = PROMPTS_DIR / "agent_shell_v2.txt"
TEMPLATE_NAME = "agent_shell_v2"   # по умолчанию (каркас A-v1, заморожен); A-v2 выбирает agent_shell_v3 явно
TEMPLATES = {n: PROMPTS_DIR / f"{n}.txt" for n in ("agent_shell_v1", "agent_shell_v2", "agent_shell_v3", "agent_shell_v4")}
HIDDEN_COST_TEMPLATES = ("agent_shell_v4",)   # шаблоны для режимов cost_info form/hidden (стоимость известна только серверу)
MAX_TEMPLATE_CHARS = 4000
DEFAULT_PYTHON = str(REPO_ROOT / ".venv" / "bin" / "python")


def template_path(template: "Path | str | None" = None) -> Path:
    """Путь шаблона: None -> v2 (по умолчанию), имя из TEMPLATES (`agent_shell_v3`) или путь к файлу."""
    if template is None:
        return TEMPLATE_PATH
    if isinstance(template, str) and template in TEMPLATES:
        return TEMPLATES[template]
    if isinstance(template, str) and not Path(template).exists():
        raise ValueError(f"неизвестный шаблон {template!r}; известные: {sorted(TEMPLATES)}")
    return Path(template)


def template_name(template: "Path | str | None" = None) -> str:
    return template_path(template).stem


def template_text(path: "Path | str | None" = None) -> str:
    return template_path(path).read_text(encoding="utf-8")


def template_sha256(path: "Path | str | None" = None) -> str:
    return hashlib.sha256(template_path(path).read_bytes()).hexdigest()


def call_command(token: str, *, python_cmd: str = DEFAULT_PYTHON, socket: str | None = None) -> str:
    prefix = f"DTLLM_EPISODES_SOCKET={socket} " if socket and socket != DEFAULT_SOCKET else ""
    return f"{prefix}{python_cmd} -m dtllm.core.episodes.call {token}"


def search_line(variant: str) -> str:
    """Абзац о бюджете и поиске для шаблонов v3 (у v2 этого плейсхолдера нет). Зависит от варианта:
    у варианта с одной оценкой нет призыва продолжать поиск (устранено противоречие V1 в A-v1)."""
    v = VARIANTS[variant]
    if v.one_shot:
        return ("- Оценка у тебя одна, поэтому до неё внимательно проверь решение собственным расчётом "
                "(допустимость и стоимость), оцени его один раз и сдай.")
    if v.feedback == "on":
        return ("- Оценки сервера — источник истины: твой собственный расчёт по формулам может ошибаться, поэтому "
                "проверяй его оценкой, а не полагайся на него. Бюджет оценок — главный ресурс: получив первое допустимое "
                "решение, не сдавай его сразу, а используй оценки для проверки улучшений (меняй сроки стадий, оценивай, "
                "оставляй изменение, только если стоимость снизилась). Для крупной цепи работай частями: правь часть "
                "стадий и оценивай изменение через evaluate_patch, а не пересчитывай решение целиком. Сдавай лучшее "
                "из оценённых допустимых решений.")
    return ("- Сервер сообщает только допустимость, поэтому качество решения зависит от твоего расчёта. Бюджет оценок — "
            "главный ресурс: используй его, чтобы проверять допустимость вариантов, которые по твоему расчёту дешевле; "
            "первое допустимое решение не сдавай сразу. Для крупной цепи работай частями через evaluate_patch. "
            "Сдавай лучшее по твоему расчёту из оценённых допустимых решений.")


def search_line_hidden(variant: str) -> str:
    """Абзац о бюджете и поиске для шаблонов со скрытой стоимостью (v4): нет формул и собственных расчётов
    стоимости; только варианты с обратной связью и бюджетом K."""
    v = VARIANTS[variant]
    if v.one_shot or v.feedback != "on":
        raise ValueError(f"шаблон со скрытой стоимостью требует варианта с обратной связью и бюджетом K, а не {variant}")
    return ("- Стоимость узнаётся только оценкой сервера, поэтому бюджет оценок — главный ресурс. Получив первое "
            "допустимое решение, не сдавай его сразу: меняй сроки стадий, оценивай изменение и оставляй его, только "
            "если стоимость снизилась; по ответам сервера можно судить, какие стадии дают выигрыш. Для крупной цепи "
            "работай частями: правь часть стадий и оценивай изменение через evaluate_patch, а не пересчитывай решение "
            "целиком. Сдавай лучшее из оценённых допустимых решений.")


def render_agent_prompt(token: str, variant: str, budget: int, *, python_cmd: str = DEFAULT_PYTHON,
                        socket: str | None = None, template: "Path | str | None" = None,
                        call_prefix: str | None = None, cost_info: str = "full") -> str:
    v = VARIANTS[variant]
    hidden_template = template_name(template) in HIDDEN_COST_TEMPLATES
    if hidden_template != (cost_info != "full"):
        raise ValueError(f"шаблон {template_name(template)} несовместим с cost_info {cost_info}: скрытая стоимость "
                         f"(form, hidden) требует шаблона из {HIDDEN_COST_TEMPLATES}, и наоборот")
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
        call=f"{call_prefix} {token}" if call_prefix else call_command(token, python_cmd=python_cmd, socket=socket),
        tools_line=tools_line,
        budget_line=budget_line, feedback_line=feedback_line,
        search_line=search_line_hidden(variant) if hidden_template else search_line(variant),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--python", default=DEFAULT_PYTHON)
    ap.add_argument("--call-prefix", default=None,
                    help="готовая команда без токена (нейтральная обёртка); перекрывает --python и сокет")
    ap.add_argument("--template", default=None,
                    help="имя шаблона (agent_shell_v2 | agent_shell_v3 | agent_shell_v4); по умолчанию шаблон из манифеста прогона "
                         "(у манифестов A-v1 это agent_shell_v2, байты прежние); несовпадение с манифестом — ошибка")
    args = ap.parse_args(argv)
    manifest_path = Layout.default().derived / "experiments" / "gsm" / args.run_id / "episodes.json"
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
                                      socket=manifest.get("socket"), call_prefix=args.call_prefix, template=template,
                                      cost_info=ep.get("cost_info", "full")))
            return 0
    print("prompt: токен не найден в манифесте прогона.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
